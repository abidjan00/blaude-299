from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from threading import Thread

import pytest

pytest.importorskip("torch")
from blaude.data import write_jsonl
from blaude.ingest import ingest
from blaude.studio import Studio, StudioHandler
from blaude.studio_workspace import StudioWorkspace
from blaude.train import run_training


@pytest.fixture
def studio(tmp_path):
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [{"text": text, "split": split, "group": split} for split, text in (
        ("train", "A little fox found a red book."), ("validation", "A big fox read a book."),
        ("test", "A quick fox read a red book."),
    )])
    data = tmp_path / "data"
    ingest(source, None, data, "Story sample", vocab_size=300, min_words=1)
    output = tmp_path / "trained"
    run_training(data, output, steps=1, threads=1)
    return StudioWorkspace(Studio, data, output / "best.pt", None, 1, root=tmp_path)


def test_step_and_attention_use_the_loaded_model(studio):
    active = studio.active
    prompt = "A little fox found a red book."
    result = active.step(prompt, [], 0.7, 299)
    assert result == {**active.step(prompt, [], 0.7, 299), "latency_ms": result["latency_ms"]}
    assert sum(token["probability"] for token in result["next_tokens"]) <= 1
    with pytest.raises(ValueError, match="valid continuation tokens"):
        active.step(prompt, [-1], 0.7, 299)

    attention = active.attention(prompt, 0, 1)
    assert len(attention["labels"]) == len(attention["weights"])
    for query, row in enumerate(attention["weights"]):
        assert sum(row) == pytest.approx(1)
        assert all(weight == 0 for weight in row[query + 1:])
    measured = active.benchmark(prompt, 0.7, 2, 299)
    assert len(measured["forward_samples_ms"]) == 3 and measured["forward_ms"] > 0
    assert measured["new_tokens"] <= 2 and measured["tokens_per_second"] >= 0


def test_chat_uses_template_and_returns_only_answer(studio, monkeypatch):
    import torch
    from unittest.mock import Mock
    from blaude.studio import PreviewStreamer

    active = studio.active
    chat = Mock()
    chat.apply_chat_template.return_value = [4, 5, 6]
    monkeypatch.setattr(active, "chat", chat)
    model = Mock()
    monkeypatch.setattr(active, "model", model)
    answer = active.tokenizer.encode("fox", add_special_tokens=False).ids
    model.generate.return_value = torch.tensor([[4, 5, 6, *answer, min(active.eos_ids)]])
    active.context_length = 256
    result = active.complete_pretrained("What animal?", 0.3, 128, 299)
    chat.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": "What animal?"}], tokenize=True, add_generation_prompt=True)
    assert "min_new_tokens" not in model.generate.call_args.kwargs
    assert result == {"text": "fox", "new_tokens": len(answer)}
    records = []
    preview = PreviewStreamer(active.tokenizer, records.append, skip_prompt=True)
    preview.put(torch.tensor([[4, 5, 6]]))
    assert not records
    for token in answer:
        preview.put(torch.tensor([token]))
    assert records[-1]["preview"] == result["text"]


def test_pretrained_preview_precedes_final_response(studio, monkeypatch):
    import torch

    active = studio.active
    monkeypatch.setattr(active, "pretrained", True)
    ids = active.tokenizer.encode("A little fox").ids

    def complete(prompt, temperature, length, seed, streamer):
        streamer.put(torch.tensor([ids[:-1]]))
        streamer.put(torch.tensor(ids[-1:]))
        streamer.end()
        return {"text": active.tokenizer.decode(ids), "new_tokens": 1}

    monkeypatch.setattr(active, "complete", complete)
    with ThreadingHTTPServer(("127.0.0.1", 0), StudioHandler) as server:
        server.workspace = studio
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        client = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        try:
            client.request("POST", "/api/generate", json.dumps({"prompt": "A little", "stream": True}),
                           {"Content-Type": "application/json"})
            response = client.getresponse()
            assert response.status == 200
            preview, final = map(json.loads, response)
            assert preview["preview"] == final["text"]
        finally:
            client.close()
            thread.join(timeout=2)


def test_local_api_imports_text_and_keeps_registered_model(studio):
    paragraphs = "\n\n".join(f"The student reads book number {i} every day." for i in range(24))
    with ThreadingHTTPServer(("127.0.0.1", 0), StudioHandler) as server:
        server.workspace = studio
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def request(path, payload=None):
                with_response = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                try:
                    data = json.dumps(payload) if payload is not None else None
                    with_response.request("POST" if data else "GET", path, data, {"Content-Type": "application/json"})
                    response = with_response.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    with_response.close()

            status, dataset = request("/api/import", {"name": "Reading", "filename": "local.txt", "content": paragraphs})
            assert status == 200 and dataset["splits"]["test"]["stories"] == 1
            status, library = request("/api/library")
            assert status == 200 and library["active"] == "startup"
            assert any(entry["id"] == dataset["id"] for entry in library["datasets"])
            assert request("/api/model", {"id": "../../other.pt"})[0] == 400
            assert request("/api/step", {"prompt": "A little fox", "model_id": "stale"})[0] == 400
            assert request("/api/attention", {"prompt": "A little fox", "layer": 30})[0] == 400
        finally:
            server.shutdown()
            thread.join()
