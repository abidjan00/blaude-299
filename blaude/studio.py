"""Serve the Blaude Studio on this computer using a local CPU checkpoint."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from statistics import median
from threading import Lock
from time import perf_counter

import torch
import numpy as np
from tokenizers import Tokenizer

from .bigram import BigramModel
from .compare import BigramForGeneration
from .data import DELIMITER, SPECIAL_TOKENS, file_hash
from .generate import generate, load_model
from .studio_workspace import StudioWorkspace, UPLOAD_LIMIT


ASSET_DIR = Path(__file__).with_name("studio_assets")
STATIC_ROUTES = {"/": ("index.html", "text/html"), "/studio.css": ("studio.css", "text/css"),
                 "/studio.js": ("studio.js", "text/javascript")}
MAX_REQUEST = 8192
MAX_NEW_TOKENS = 256
MAX_ATTENTION_TOKENS = 24


class PreviewStreamer:
    """Transformers sends the prompt first, then one sampled token at a time."""

    def __init__(self, tokenizer, send, skip_prompt=False):
        self.tokenizer = tokenizer
        self.send = send
        self.ids = []
        self.skip_prompt = skip_prompt
        self.first = True

    def put(self, tokens):
        first, self.first = self.first, False
        if first and self.skip_prompt:
            return
        self.ids.extend(tokens.flatten().tolist())
        if not first:
            self.send({"preview": self.tokenizer.decode(self.ids).rstrip("\ufffd")})

    def end(self):
        pass  # The handler sends the final text and timing together.


class Studio:
    def __init__(self, data, checkpoint, pretrained):
        self.lock = Lock()
        manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
        self.pretrained = checkpoint is None
        self.chat = None
        self.bigram = checkpoint is not None and checkpoint.suffix == ".npz"
        if self.pretrained:
            from transformers import AutoModelForCausalLM

            self.tokenizer = Tokenizer.from_file(str(pretrained / "tokenizer.json"))
            config = pretrained / "tokenizer_config.json"
            if config.exists() and json.loads(config.read_text(encoding="utf-8")).get("chat_template"):
                from transformers import AutoTokenizer
                self.chat = AutoTokenizer.from_pretrained(pretrained, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                pretrained, local_files_only=True, use_safetensors=True, dtype=torch.float32,
            ).eval()
            eos = self.model.generation_config.eos_token_id
            self.eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
            if not self.eos_ids:
                raise ValueError("The pretrained model is missing an end-of-text token")
            self.special_ids = {i for i, token in self.tokenizer.get_added_tokens_decoder().items() if token.special}
            self.special_ids.update(self.eos_ids)
            self.context_length = self.model.config.max_position_embeddings
            model_name = "SmolLM2-360M" if pretrained.name == "smollm2-360m" else pretrained.name
            checkpoint_step = None
        else:
            if self.bigram:
                state = json.loads(checkpoint.with_name("metrics.json").read_text(encoding="utf-8"))
                hashes = state["source_data_sha256"]
                self.tokenizer = Tokenizer.from_file(str(data / "tokenizer.json"))
                vocab_size = self.tokenizer.get_vocab_size()
                with np.load(checkpoint, allow_pickle=False) as saved:
                    baseline = BigramModel(vocab_size, float(saved["alpha"]), counts=saved["counts"])
                self.model = BigramForGeneration(baseline).eval()
                model_name, checkpoint_step = "Blaude Bigram", None
            else:
                self.model, self.tokenizer, state = load_model(checkpoint, data)
                hashes = state["settings"]["source_data_sha256"]
                model_name, checkpoint_step = "Blaude Transformer", state["step"]
            for filename, digest in hashes.items():
                if manifest["files"].get(filename) != digest or file_hash(data / filename) != digest:
                    raise ValueError(f"Checkpoint training data does not match {filename}")
            self.special_ids = {self.tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
            self.eos_ids = {self.tokenizer.token_to_id(DELIMITER)}
            self.context_length = self.model.config.context_length

        self.details = {
            "dataset": manifest.get("domain", "TinyStories"),
            "collection": manifest.get("source", {}).get("collection", ""),
            "splits": {name: {"passages": split["stories"], "tokens": split["tokens_including_eos"],
                              "groups": len(split.get("source_groups", []))} for name, split in manifest["splits"].items()},
            "model": model_name, "pretrained": self.pretrained, "checkpoint_step": checkpoint_step,
            "chat": self.chat is not None,
            "parameters": sum(parameter.numel() for parameter in self.model.parameters()),
            "context_length": self.context_length, "vocabulary": self.tokenizer.get_vocab_size(),
            "layers": 0 if self.bigram else (self.model.config.num_hidden_layers if self.pretrained else self.model.config.n_layers),
            "heads": 0 if self.bigram else (self.model.config.num_attention_heads if self.pretrained else self.model.config.n_heads),
        }

    def token_label(self, token_id):
        if token_id in self.eos_ids:
            return "End of passage"
        decoded = self.tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in decoded:
            return self.tokenizer.id_to_token(token_id)
        return decoded.replace(" ", "␣").replace("\n", "↵").replace("\r", "␍").replace("\t", "⇥")

    def encode_prompt(self, prompt):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids or self.special_ids.intersection(ids):
            raise ValueError("Enter ordinary prompt text without reserved tokens.")
        if self.chat is not None:
            return self.chat.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
        return ids

    def next_logits(self, ids):
        inputs = torch.tensor([ids[-self.context_length:]], dtype=torch.long)
        logits = self.model(inputs)["logits"][0, -1].clone()
        logits[sorted(self.special_ids - self.eos_ids)] = -torch.inf
        return logits

    def predictions(self, logits):
        probabilities = logits.softmax(dim=-1)
        values, indices = torch.topk(probabilities, min(5, len(probabilities) - len(self.special_ids - self.eos_ids)))
        return [{"id": i, "label": self.token_label(i), "probability": p}
                for i, p in zip(indices.tolist(), values.tolist())]

    def inspect(self, prompt):
        ids = self.encode_prompt(prompt)
        context = ids[-self.context_length:]
        with self.lock, torch.inference_mode():
            started = perf_counter()
            logits = self.next_logits(context)
            latency = (perf_counter() - started) * 1000
            return {"tokens": [{"id": i, "label": self.token_label(i)} for i in ids],
                    "next_tokens": self.predictions(logits), "context_tokens": len(context), "latency_ms": latency}

    def step(self, prompt, history, temperature, seed):
        vocab = self.details["vocabulary"]
        if (not isinstance(history, list) or len(history) >= MAX_NEW_TOKENS
                or any(type(i) is not int or not 0 <= i < vocab or i in self.special_ids for i in history)):
            raise ValueError("Start a new step sequence or use valid continuation tokens.")
        ids = self.encode_prompt(prompt) + history
        with self.lock, torch.inference_mode():
            started = perf_counter()
            logits = self.next_logits(ids)
            values, choices = torch.topk(logits, min(40, vocab))
            probabilities = (values / temperature).softmax(dim=-1)
            rng = torch.Generator().manual_seed(seed + len(history))
            selected = torch.multinomial(probabilities, 1, generator=rng).item()
            token_id = choices[selected].item()
            stopped = token_id in self.eos_ids
            return {"token": {"id": token_id, "label": self.token_label(token_id),
                              "probability": probabilities[selected].item()},
                    "next_tokens": self.predictions(logits), "stopped": stopped,
                    "text": self.tokenizer.decode((history if self.chat is not None else ids)
                                                  + ([] if stopped else [token_id])),
                    "new_tokens": len(history) + int(not stopped),
                    "latency_ms": (perf_counter() - started) * 1000}

    def attention(self, prompt, layer, head):
        if not (type(layer) is int and 0 <= layer < self.details["layers"]
                and type(head) is int and 0 <= head < self.details["heads"]):
            raise ValueError("Select a valid Transformer layer and attention head.")
        ids = self.encode_prompt(prompt)
        context = ids[-min(self.context_length, MAX_ATTENTION_TOKENS):]
        inputs = torch.tensor([context], dtype=torch.long)
        with self.lock, torch.inference_mode():
            if self.pretrained:
                previous = self.model.config._attn_implementation
                self.model.set_attn_implementation("eager")
                try:
                    weights = self.model(inputs, output_attentions=True, use_cache=False).attentions[layer]
                finally:
                    self.model.set_attn_implementation(previous)
            else:
                captured = []
                block = self.model.blocks[layer]
                handle = block.attention.attention_dropout.register_forward_hook(
                    lambda _module, _inputs, output: captured.append(output))
                try:
                    self.model(inputs)
                    weights = captured[0]
                finally:
                    handle.remove()
            return {"labels": [self.token_label(i) for i in context], "prompt_tokens": len(ids),
                    "layer": layer, "head": head, "weights": weights[0, head].tolist()}

    def benchmark(self, prompt, temperature, length, seed):
        ids = self.encode_prompt(prompt)
        context = ids[-self.context_length:]
        with self.lock, torch.inference_mode():
            self.next_logits(context)
            forwards = []
            for _ in range(3):
                started = perf_counter()
                self.next_logits(context)
                forwards.append((perf_counter() - started) * 1000)
        result = self.complete(prompt, temperature, length, seed)
        return {"context_tokens": len(context), "forward_ms": median(forwards), "forward_samples_ms": forwards,
                "generation_ms": result["latency_ms"], "new_tokens": result["new_tokens"], "max_new_tokens": length,
                "tokens_per_second": 1000 * result["new_tokens"] / max(result["latency_ms"], 0.001),
                "threads": torch.get_num_threads(), "model": self.details["model"],
                "parameters": self.details["parameters"]}

    def complete(self, prompt, temperature, max_new_tokens, seed, streamer=None):
        with self.lock:
            started = perf_counter()
            if self.pretrained:
                result = self.complete_pretrained(prompt, temperature, max_new_tokens, seed, streamer)
            else:
                result = generate(self.model, self.tokenizer, prompt, max_new_tokens, seed,
                                  temperature=temperature, top_k=40)
            return {"text": result["text"], "new_tokens": result["new_tokens"], "latency_ms": (perf_counter() - started) * 1000}

    def complete_pretrained(self, prompt, temperature, max_new_tokens, seed, streamer=None):
        ids = self.encode_prompt(prompt)
        if len(ids) + max_new_tokens > self.context_length:
            raise ValueError("The prompt and continuation exceed the model's context window.")
        inputs = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            output = self.model.generate(
                inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=max_new_tokens,
                do_sample=True, temperature=temperature,
                top_p=0.92, top_k=40, repetition_penalty=1.05 if self.chat is not None else 1.1,
                no_repeat_ngram_size=0 if self.chat is not None else 5,
                suppress_tokens=sorted(self.special_ids - self.eos_ids), pad_token_id=min(self.eos_ids),
                use_cache=True, streamer=streamer,
            )[0].tolist()
        new_ids = output[len(ids):]
        if new_ids and new_ids[-1] in self.eos_ids:
            new_ids.pop()
        text = self.tokenizer.decode(new_ids if self.chat is not None else ids + new_ids)
        return {"text": text, "new_tokens": len(new_ids)}


class StudioHandler(BaseHTTPRequestHandler):
    def send_content(self, code, content, content_type):
        self.send_response(code)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, code, data):
        self.send_content(code, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                          "application/json")

    def local_host(self):
        host = self.headers.get("Host", "").partition(":")[0].lower()
        if host not in {"127.0.0.1", "localhost"}:
            self.send_json(403, {"error": "Open the Studio from its local address."})
            return False
        return True

    def do_GET(self):
        if not self.local_host():
            return
        if self.path == "/api/studio":
            self.send_json(200, self.server.workspace.active.details)
        elif self.path == "/api/library":
            self.send_json(200, self.server.workspace.library())
        elif self.path == "/api/reports":
            self.send_json(200, self.server.workspace.reports())
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        elif self.path in STATIC_ROUTES:
            name, content_type = STATIC_ROUTES[self.path]
            self.send_content(200, (ASSET_DIR / name).read_bytes(), content_type)
        else:
            self.send_json(404, {"error": "Page not found."})

    def stream_completion(self, studio, prompt, temperature, length, seed):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

        def send(record):
            self.wfile.write((json.dumps(record) + "\n").encode())

        try:
            try:
                send(studio.complete(prompt, temperature, length, seed,
                                     PreviewStreamer(studio.tokenizer, send, studio.chat is not None)))
            except (ValueError, RuntimeError) as error:
                send({"error": str(error)})
        except OSError:
            return  # Client disconnected during generation.

    def do_POST(self):
        if not self.local_host():
            return
        if self.path not in {"/api/inspect", "/api/generate", "/api/step", "/api/attention", "/api/benchmark",
                             "/api/model", "/api/import", "/api/train", "/api/job"}:
            self.send_json(404, {"error": "Page not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Send the input as JSON."})
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            limit = UPLOAD_LIMIT * 6 + 1024 if self.path == "/api/import" else MAX_REQUEST
            if not 0 < size <= limit:
                raise ValueError("Input is empty or too large.")
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Send a JSON object.")
            result = self.post_result(data)
        except (ValueError, OSError) as error:
            self.send_json(400, {"error": str(error)})
        except (ImportError, RuntimeError) as error:
            self.log_error("Studio request failed: %s", error)
            self.send_json(500, {"error": "The Studio could not complete this request. Check the server log."})
        else:
            if result is not None:
                self.send_json(200, result)

    def post_result(self, data):
        workspace = self.server.workspace
        if self.path == "/api/model":
            return workspace.select(data.get("id"))
        if self.path == "/api/import":
            return workspace.import_dataset(data.get("name"), data.get("filename"), data.get("content"))
        if self.path == "/api/train":
            return workspace.start_training(data.get("dataset"), data.get("architecture"), data.get("preset"),
                                            data.get("steps"), data.get("batch_size"), data.get("learning_rate"))
        if self.path == "/api/job":
            return workspace.job(data.get("id"))
        prompt = data.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1000:
            raise ValueError("Enter a prompt with 1 to 1,000 characters.")
        prompt.encode("utf-8")
        studio = workspace.inference_model(data.get("model_id"))
        if self.path == "/api/inspect":
            return studio.inspect(prompt)
        if self.path == "/api/attention":
            return studio.attention(prompt, data.get("layer", 0), data.get("head", 0))

        temperature = data.get("temperature", 0.7)
        length, seed = data.get("max_new_tokens", 128), data.get("seed", 299)
        if type(temperature) not in (int, float) or not 0.2 <= temperature <= 1.5:
            raise ValueError("Temperature must be between 0.2 and 1.5.")
        if type(length) is not int or not 1 <= length <= MAX_NEW_TOKENS:
            raise ValueError(f"Choose 1 to {MAX_NEW_TOKENS} new tokens.")
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("Choose a seed from 0 to 4,294,967,295.")
        if self.path == "/api/step":
            return studio.step(prompt, data.get("history", []), temperature, seed)
        if self.path == "/api/benchmark":
            return studio.benchmark(prompt, temperature, length, seed)
        if data.get("stream") is True and studio.pretrained:
            return self.stream_completion(studio, prompt, temperature, length, seed)
        return studio.complete(prompt, temperature, length, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="prepared dataset (TinyStories by default, WikiText-2 for pretrained)")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--checkpoint", type=Path, help="Blaude checkpoint trained on the selected dataset")
    model.add_argument("--pretrained", type=Path, help="folder containing a local pretrained model and tokenizer")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.threads < 1:
        parser.error("Use a port between 1 and 65535 and at least one thread")
    data = args.data or Path("data/wikitext-2" if args.pretrained else "data/week1")
    checkpoint = args.checkpoint or (None if args.pretrained else Path("artifacts/week4-full/best.pt"))
    try:
        torch.set_num_threads(args.threads)
        workspace = StudioWorkspace(Studio, data, checkpoint, args.pretrained, args.threads)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), StudioHandler)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    with server:
        server.workspace = workspace
        print(f"Blaude Studio is running at http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
