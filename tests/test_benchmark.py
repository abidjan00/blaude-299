import json

import pytest

pytest.importorskip("torch", reason="Install requirements-week2.txt to run benchmark tests")
from blaude.benchmark import run_benchmark
from blaude.data import file_hash, write_jsonl
from blaude.ingest import ingest
from blaude.loader import TokenDataset
from blaude.replay_study import TargetStream, batch_for, run_study
from blaude.tokenizer import train_tokenizer
from blaude.train import run_training


@pytest.fixture
def study_inputs(tmp_path):
    source = tmp_path / "source.jsonl"
    tokenizer = tmp_path / "tokenizer.json"
    write_jsonl(source, [{"text": "A small story uses simple words."}])
    train_tokenizer(source, tokenizer, vocab_size=270)

    stories, technical = tmp_path / "stories", tmp_path / "technical"
    for domain, documents in (
        (stories, ("A rabbit ran.", "A squirrel slept.", "An owl watched the stars.")),
        (technical, ("Variables have names.", "A loop repeats.", "Functions accept arguments.")),
    ):
        write_jsonl(source, [{"text": text, "group": split, "split": split}
                             for split, text in zip(("train", "validation", "test"), documents)])
        ingest(source, tokenizer, domain, domain.name, min_words=1)

    base_run = tmp_path / "base"
    run_training(stories, base_run, steps=1, threads=1)
    return base_run / "last.pt", stories, technical


def test_cross_domain_benchmark_scores_same_test_targets_and_checks_files(tmp_path, study_inputs):
    original, stories, technical = study_inputs
    adapted_run = tmp_path / "adapted"
    adapted = adapted_run / "last.pt"
    run_training(technical, adapted_run, steps=1, threads=1, init_from=original)
    output = tmp_path / "benchmark"
    report = run_benchmark(original, adapted, stories, technical, output,
                           batch_size=1, threads=1, repeats=2)
    assert json.loads((output / "report.json").read_text(encoding="utf-8")) == report
    assert (output / "comparison.png").read_bytes().startswith(b"\x89PNG")
    assert report["models"]["Adapted"]["initialization"]["checkpoint_sha256"] == file_hash(original)
    for domain, scores in report["matrix"].items():
        assert scores["Original"]["tokens"] == scores["Adapted"]["tokens"] > 0
        assert report["samples"][domain]["Original"]["prompt"] == report["samples"][domain]["Adapted"]["prompt"]
        for metrics in scores.values():
            assert metrics["full_split"] and metrics["evaluation_seconds"] > 0
            assert metrics["targets_per_second"] == pytest.approx(metrics["tokens"] / metrics["evaluation_seconds"])
            assert len(metrics["timing_samples_seconds"]) == 2

    with (technical / "test.offsets.npy").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="Evaluation data checksum mismatch"):
        run_benchmark(original, adapted, stories, technical, tmp_path / "invalid", threads=1)


def test_replay_study_uses_equal_target_budgets_and_shared_test_sets(tmp_path, study_inputs):
    original, stories, technical = study_inputs
    output = tmp_path / "replay"
    report = run_study(original, stories, technical, output, steps=3, targets_per_step=7,
                       replay_percents=[20], seeds=[299, 300], threads=1, repeats=1, story_batches=0)
    assert json.loads((output / "report.json").read_text(encoding="utf-8")) == report
    assert (output / "comparison.png").read_bytes().startswith(b"\x89PNG")
    assert len(report["runs"]) == 4
    for run in report["runs"]:
        stories_expected = 4 if run["story_replay_percent"] else 0
        assert run["training_targets"] == 21
        assert run["targets_by_domain"] == {"TinyStories": stories_expected, "Technical text": 21 - stories_expected}
        assert file_hash(run["checkpoint"]) == run["checkpoint_sha256"]
        for domain, baseline in report["original"]["test_scores"].items():
            assert run["test_scores"][domain]["tokens"] == baseline["tokens"] > 0


def test_target_stream_keeps_the_suffix_of_a_partially_consumed_window(study_inputs):
    _, stories, _ = study_inputs
    dataset = TokenDataset(stories, context_length=64)
    stream = TargetStream(dataset, seed=299)
    first = stream.take(2)
    second = stream.take(3)
    assert len(first[0]) == 3 and len(second[0]) == 4
    assert first[0][-1] == second[0][0]
    batch = batch_for(first + second, pad_id=0)
    assert batch["attention_mask"].sum().item() == 5
    assert batch["labels"][0, 2].item() == -100
