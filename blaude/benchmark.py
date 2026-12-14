"""Run or replay the Week 7 cross-domain adaptation demonstration."""

import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

import torch

from .data import file_hash, read_jsonl, write_json
from .generate import generate, load_model
from .loader import TokenDataset
from .train import evaluate

PROMPTS = {
    "TinyStories": "Once upon a time, a little fox",
    "Technical text": "When a Python function receives an argument,",
}
SAMPLING = {"seed": 299, "temperature": 0.7, "top_k": 20, "max_new_tokens": 35}


def evaluation_data(directory, training_hashes, config):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    filenames = set(training_hashes) | {
        "train.jsonl", "validation.jsonl", "test.jsonl", "test.tokens.npy", "test.offsets.npy",
    }
    hashes = {name: file_hash(directory / name) for name in sorted(filenames)}
    for name, digest in hashes.items():
        if digest != manifest["files"].get(name):
            raise ValueError(f"Evaluation data checksum mismatch: {directory / name}")
    if any(hashes[name] != digest for name, digest in training_hashes.items()):
        raise ValueError(f"Checkpoint training data does not match {directory}")

    ids = {}
    for split in ("train", "validation", "test"):
        rows = [row["id"] for row in read_jsonl(directory / f"{split}.jsonl")]
        ids[split] = set(rows)
        if len(ids[split]) != len(rows):
            raise ValueError(f"Duplicate document IDs in {directory / (split + '.jsonl')}")
    dataset = TokenDataset(directory, "test", context_length=config.context_length, pad_id=config.pad_id)
    if len(dataset.offsets) - 1 != len(ids["test"]):
        raise ValueError(f"Test documents and offsets disagree in {directory}")
    details = {
        "directory": str(directory), "domain": manifest.get("domain", "TinyStories"),
        "split": "test", "documents_available": len(ids["test"]),
        "manifest_sha256": file_hash(manifest_path),
        "test_file_sha256": {name: digest for name, digest in hashes.items() if name.startswith("test.")},
    }
    return dataset, ids, details


def cross_domain_test_data(stories, technical, story_hashes, tech_hashes, config):
    """Verify both held-out sets and reject exact cross-split duplicates."""
    story_data, story_ids, story_details = evaluation_data(stories, story_hashes, config)
    tech_data, tech_ids, tech_details = evaluation_data(technical, tech_hashes, config)
    used_ids = set().union(story_ids["train"], story_ids["validation"], tech_ids["train"], tech_ids["validation"])
    if ((story_ids["test"] | tech_ids["test"]) & used_ids) or (story_ids["test"] & tech_ids["test"]):
        raise ValueError("An exact normalized test document ID appears in another dataset split")
    return {"TinyStories": story_data, "Technical text": tech_data}, {
        "TinyStories": story_details, "Technical text": tech_details,
    }


def timed_evaluation(model, dataset, batch_size, max_batches, repeats):
    evaluate(model, dataset, batch_size, max_batches=1)
    durations, reference = [], None
    for _ in range(repeats):
        start = perf_counter()
        metrics = evaluate(model, dataset, batch_size, max_batches=max_batches)
        durations.append(perf_counter() - start)
        if reference is not None and metrics != reference:
            raise RuntimeError("Repeated evaluation produced inconsistent scores")
        reference = metrics
    seconds = median(durations)
    return {**reference, "evaluation_seconds": seconds, "targets_per_second": reference["tokens"] / seconds,
            "timing_samples_seconds": durations}


def model_details(path, state):
    settings = state["settings"]
    return {
        "checkpoint": str(path), "checkpoint_sha256": state["loaded_checkpoint_sha256"],
        "checkpoint_step": state["step"], "config": settings["model"],
        "parameters": settings["parameters"], "training_targets": state["total_training_targets"],
        "initialization": settings.get("initialization"),
    }


def run_benchmark(original, adapted, stories, technical, output, *, batch_size=8,
                  story_batches=16, threads=4, repeats=3):
    if min(batch_size, threads, repeats) < 1 or story_batches < 0:
        raise ValueError("Batch size, threads, and repeats must be positive; story batches must be nonnegative")
    output = Path(output)
    if output.exists():
        raise ValueError("Output already exists; choose a new benchmark folder")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    stories, technical = Path(stories), Path(technical)
    base_model, tokenizer, base_state = load_model(original, stories)
    adapted_model, _, adapted_state = load_model(adapted, technical)
    base_hash = base_state["loaded_checkpoint_sha256"]
    init = adapted_state["settings"].get("initialization", {})
    if init.get("mode") != "weights_only" or init.get("checkpoint_sha256") != base_hash or adapted_state["step"] < 1:
        raise ValueError("The adapted checkpoint must contain training updates initialized from the original checkpoint")
    tokenizer_hash = base_state["settings"]["source_data_sha256"]["tokenizer.json"]
    if (base_model.config != adapted_model.config
            or adapted_state["settings"]["source_data_sha256"]["tokenizer.json"] != tokenizer_hash):
        raise ValueError("Use the same architecture and tokenizer for both models")

    datasets, dataset_details = cross_domain_test_data(
        stories, technical, base_state["settings"]["source_data_sha256"],
        adapted_state["settings"]["source_data_sha256"], base_model.config,
    )
    batch_caps = {"TinyStories": story_batches, "Technical text": 0}
    models = {"Original": base_model, "Adapted": adapted_model}
    matrix = {}
    for domain, dataset in datasets.items():
        matrix[domain] = {}
        for label, model in models.items():
            print(f"Scoring {label} on {domain}...", flush=True)
            matrix[domain][label] = timed_evaluation(model, dataset, batch_size, batch_caps[domain], repeats)
        if matrix[domain]["Original"]["tokens"] != matrix[domain]["Adapted"]["tokens"]:
            raise RuntimeError(f"Models scored different numbers of targets on {domain}")

    changes = {}
    for domain, scores in matrix.items():
        before, after = (scores[label]["perplexity"] for label in models)
        if before is None or after is None:
            raise RuntimeError(f"Perplexity exceeded the reporting range on {domain}")
        changes[domain] = {"absolute": after - before, "percent": 100 * (after / before - 1)}
    samples = {domain: {label: generate(model, tokenizer, prompt, **SAMPLING) for label, model in models.items()}
               for domain, prompt in PROMPTS.items()}
    report = {
        "models": {"Original": model_details(original, base_state),
                   "Adapted": model_details(adapted, adapted_state)},
        "datasets": dataset_details,
        "tokenizer_sha256": tokenizer_hash,
        "protocol": {"batch_size": batch_size, "context_length": base_model.config.context_length,
                     "story_test_batch_cap": story_batches, "technical_test_batch_cap": 0,
                     "sampling_order": "fixed dataset order, no shuffle; zero cap means full split",
                     "repeats": repeats, "warmup_batches_per_cell": 1,
                     "timing": "median evaluation wall time including batching and scoring; excludes checkpoint loading",
                     "exact_test_id_overlap_with_train_or_validation": 0},
        "environment": {"device": "CPU", "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                        "threads": threads, "platform": platform.platform(), "python": platform.python_version(),
                        "torch": str(torch.__version__)},
        "matrix": matrix, "perplexity_change": changes, "generation_settings": SAMPLING, "samples": samples,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "report.json", report)
    write_chart(report, output / "comparison.png")
    return report


def write_chart(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.1), layout="constrained")
    fig.suptitle("Blaude before and after domain adaptation")
    labels = ("Original", "Adapted")
    for axis, (domain, scores) in zip(axes, report["matrix"].items()):
        values = [scores[label]["perplexity"] for label in labels]
        bars = axis.bar(labels, values, width=0.63, color=("#42699a", "#d87932"))
        axis.bar_label(bars, fmt="%.2f", padding=3)
        axis.set(title=domain, ylim=(0, 1.24 * max(values)))
    axes[0].set_ylabel("Test perplexity (lower is better)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def print_report(report):
    print(f"\nBlaude Week 7 | Domain adaptation to {report['datasets']['Technical text']['domain']}\n")
    for label, model in report["models"].items():
        print(f"{label}: {model['parameters']:,} parameters, step {model['checkpoint_step']:,}, "
              f"{model['training_targets']:,} training targets | {model['checkpoint']}")
    print(f"Shared tokenizer SHA-256: {report['tokenizer_sha256']}")
    print("\nHeld-out test evaluation (lower loss and perplexity are better)")
    print(f"{'Dataset':<17} {'Model':<10} {'Loss':>8} {'PPL':>9} {'Targets':>9} {'Seconds':>9} {'Targets/s':>11}")
    for domain, results in report["matrix"].items():
        for label, values in results.items():
            print(f"{domain:<17} {label:<10} {values['loss']:>8.3f} {values['perplexity']:>9.2f} "
                  f"{values['tokens']:>9,} {values['evaluation_seconds']:>9.3f} {values['targets_per_second']:>11,.0f}")
    print(f"CPU threads: {report['environment']['threads']} | "
          f"Median of {report['protocol']['repeats']} timed runs per cell")
    for domain, change in report["perplexity_change"].items():
        print(f"{domain} perplexity change: {change['absolute']:+.2f} ({change['percent']:+.1f}%)")
    sampling = report["generation_settings"]
    print(f"\nShared generation settings | seed {sampling['seed']} | temperature {sampling['temperature']} | "
          f"top-k {sampling['top_k']} | token limit {sampling['max_new_tokens']}")
    for domain, results in report["samples"].items():
        print(f"\n{domain} prompt: {results['Original']['prompt']}")
        for label, sample in results.items():
            print(f"  {label}: {sample['text']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="new folder for the measured report and chart")
    mode.add_argument("--replay", type=Path, help="display a saved report without running models")
    parser.add_argument("--original", type=Path, default=Path("artifacts/week4-full/best.pt"))
    parser.add_argument("--adapted", type=Path)
    parser.add_argument("--stories", type=Path, default=Path("data/week1"))
    parser.add_argument("--technical", type=Path, default=Path("data/week7-python"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--story-batches", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.output and not args.adapted:
        parser.error("--output requires --adapted")
    try:
        if args.replay:
            report = json.loads(args.replay.read_text(encoding="utf-8"))
        else:
            report = run_benchmark(args.original, args.adapted, args.stories, args.technical, args.output,
                                   batch_size=args.batch_size, story_batches=args.story_batches,
                                   threads=args.threads, repeats=args.repeats)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print_report(report)
    if args.output:
        print(f"\nSaved report.json and comparison.png in {args.output}")


if __name__ == "__main__":
    main()
