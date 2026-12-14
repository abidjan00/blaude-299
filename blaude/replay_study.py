"""Measure the specialization and retention trade-off of training with TinyStories replay."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from .benchmark import cross_domain_test_data, model_details, timed_evaluation
from .checkpoint import save_checkpoint
from .data import file_hash, write_json
from .generate import load_model
from .model import BlaudeModel
from .torch_data import to_torch_batch
from .train import load_data


def shuffled_windows(dataset, seed):
    rng = np.random.default_rng(seed)
    while True:
        for index in rng.permutation(len(dataset)):
            start, length = dataset.windows[index]
            yield dataset.tokens[start:start + length + 1]


class TargetStream:
    """Consume exact next-token budgets without skipping or crossing documents."""

    def __init__(self, dataset, seed):
        self.windows = shuffled_windows(dataset, seed)
        self.remaining = next(self.windows)

    def take(self, targets):
        rows = []
        while targets:
            count = min(targets, len(self.remaining) - 1)
            rows.append(self.remaining[:count + 1])
            self.remaining = self.remaining[count:]
            targets -= count
            if len(self.remaining) == 1:
                self.remaining = next(self.windows)
        return rows


def batch_for(rows, pad_id):
    shape = (len(rows), max(map(len, rows)) - 1)
    inputs = np.full(shape, pad_id, dtype=np.int64)
    labels = np.full(shape, -100, dtype=np.int64)
    mask = np.zeros(shape, dtype=np.bool_)
    for index, tokens in enumerate(rows):
        length = len(tokens) - 1
        inputs[index, :length] = tokens[:-1]
        labels[index, :length] = tokens[1:]
        mask[index, :length] = True
    return to_torch_batch({"input_ids": inputs, "labels": labels, "attention_mask": mask})


def train_arm(base_model, training_data, settings, checkpoint):
    seed, percent = settings["seed"], settings["story_replay_percent"]
    steps, budget = settings["steps"], settings["targets_per_step"]
    torch.manual_seed(seed)
    model = BlaudeModel(base_model.config)
    model.load_state_dict(base_model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=0.01)
    story_stream = TargetStream(training_data["TinyStories"], seed)
    tech_stream = TargetStream(training_data["Technical text"], seed)

    story_targets = 0
    started = perf_counter()
    for step in range(1, steps + 1):
        cumulative_story = step * budget * percent // 100
        replay = cumulative_story - story_targets
        rows = tech_stream.take(budget - replay) + story_stream.take(replay)
        batch = batch_for(rows, model.config.pad_id)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch)["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}, seed {seed}, replay {percent}%")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        story_targets = cumulative_story

    seconds = perf_counter() - started
    total = steps * budget
    settings["targets_by_domain"] = {"TinyStories": story_targets, "Technical text": total - story_targets}
    save_checkpoint(checkpoint, model, optimizer, settings, steps, total)
    return {"seed": seed, "story_replay_percent": percent, "checkpoint": str(checkpoint),
            "training_targets": total, "targets_by_domain": settings["targets_by_domain"],
            "training_seconds": seconds, "training_targets_per_second": total / seconds}


def score(model, datasets, protocol):
    scores = {}
    for domain, dataset in datasets.items():
        metrics = timed_evaluation(model, dataset, protocol["eval_batch_size"],
                                   protocol["test_batch_caps"][domain], protocol["timing_repeats"])
        if metrics["perplexity"] is None:
            raise RuntimeError(f"Perplexity exceeded the reporting range on {domain}")
        scores[domain] = metrics
    return scores


def summarize(runs, baseline_scores):
    summary = []
    for percent in sorted({run["story_replay_percent"] for run in runs}):
        arms = [run for run in runs if run["story_replay_percent"] == percent]
        domains = {}
        for domain, baseline in baseline_scores.items():
            values = [run["test_scores"][domain]["perplexity"] for run in arms]
            domains[domain] = {"mean": mean(values), "min": min(values), "max": max(values),
                               "change_from_original_percent": 100 * (mean(values) / baseline["perplexity"] - 1)}
        summary.append({"story_replay_percent": percent, "test_perplexity": domains,
                        "mean_training_seconds": mean(run["training_seconds"] for run in arms)})
    return summary


def run_study(original, stories, technical, output, *, steps=20, targets_per_step=256,
              replay_percents=(20,), seeds=(299, 300, 301), learning_rate=0.0001,
              threads=4, eval_batch_size=8, story_batches=16, repeats=3):
    output, stories, technical = Path(output), Path(stories), Path(technical)
    replay_percents, seeds = tuple(replay_percents), tuple(seeds)
    if output.exists():
        raise ValueError("Output already exists; choose a new study folder")
    if min(steps, targets_per_step, threads, eval_batch_size, repeats) < 1 or story_batches < 0:
        raise ValueError("Budgets, threads, batch size, and repeats must be positive; story batches must be nonnegative")
    if (not replay_percents or len(set(replay_percents)) != len(replay_percents)
            or any(not 1 <= p <= 99 or steps * targets_per_step * p < 100 for p in replay_percents)):
        raise ValueError("Use distinct replay percentages from 1 to 99 that yield at least one story target")
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**63 for seed in seeds):
        raise ValueError("Use distinct nonnegative seeds below 2**63")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")

    import matplotlib  # noqa: F401

    threads_before = torch.get_num_threads()
    deterministic_before = torch.are_deterministic_algorithms_enabled()
    warn_only_before = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            return _run_study(original, stories, technical, output, {
                "steps": steps, "targets_per_step": targets_per_step, "learning_rate": learning_rate,
                "seeds": list(seeds), "story_replay_percents": [0, *sorted(replay_percents)],
                "cpu_threads": threads, "eval_batch_size": eval_batch_size, "timing_repeats": repeats,
                "test_batch_caps": {"TinyStories": story_batches, "Technical text": 0},
                "checkpoint_selection": "final update for every arm",
            })
    finally:
        torch.use_deterministic_algorithms(deterministic_before, warn_only=warn_only_before)
        torch.set_num_threads(threads_before)


def _run_study(original, stories, technical, output, protocol):
    base_model, _, base_state = load_model(original, stories)
    config = base_model.config
    story_train, _, _, _, story_hashes = load_data(stories, config.context_length)
    tech_train, _, _, _, tech_hashes = load_data(technical, config.context_length)
    base_hashes = base_state["settings"]["source_data_sha256"]
    if tech_hashes["tokenizer.json"] != base_hashes["tokenizer.json"]:
        raise ValueError("Both training corpora must use the original checkpoint's tokenizer")
    datasets, dataset_details = cross_domain_test_data(stories, technical, base_hashes, tech_hashes, config)
    output.mkdir(parents=True, exist_ok=False)
    base_details = model_details(original, base_state)
    settings = {"stage": "Replay study", "model": base_details["config"], "parameters": base_details["parameters"],
                "initialization": {"checkpoint": str(original), "checkpoint_sha256": base_details["checkpoint_sha256"],
                                   "checkpoint_step": base_details["checkpoint_step"], "mode": "weights_only"},
                "source_data_sha256": tech_hashes, "story_data_sha256": story_hashes,
                "steps": protocol["steps"], "targets_per_step": protocol["targets_per_step"],
                "learning_rate": protocol["learning_rate"], "weight_decay": 0.01, "gradient_clip": 1.0,
                "threads": protocol["cpu_threads"], "torch_version": str(torch.__version__),
                "source_code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in
                                       ("replay_study.py", "benchmark.py", "model.py", "loader.py", "train.py")},
                "batch_size": None, "weights_saved": True, "resumable": False}
    del base_state
    training_data = {"TinyStories": story_train, "Technical text": tech_train}
    runs = []
    for seed in protocol["seeds"]:
        for percent in protocol["story_replay_percents"]:
            print(f"Training seed {seed} with {percent}% TinyStories replay...", flush=True)
            checkpoint = output / f"seed-{seed}-replay-{percent}.pt"
            runs.append(train_arm(base_model, training_data, dict(settings, seed=seed, story_replay_percent=percent),
                                  checkpoint))

    print("Scoring the original checkpoint on both held-out sets...", flush=True)
    baseline_scores = score(base_model, datasets, protocol)
    for run in runs:
        print(f"Scoring seed {run['seed']} with {run['story_replay_percent']}% replay...", flush=True)
        model, _, state = load_model(run["checkpoint"], technical)
        run["checkpoint_sha256"] = state["loaded_checkpoint_sha256"]
        run["test_scores"] = score(model, datasets, protocol)
        for domain, metrics in run["test_scores"].items():
            if metrics["tokens"] != baseline_scores[domain]["tokens"]:
                raise RuntimeError(f"Models scored different numbers of targets on {domain}")

    report = {"protocol": protocol, "original": {**base_details, "test_scores": baseline_scores},
              "datasets": dataset_details, "training_data_sha256": {"TinyStories": story_hashes, "Technical text": tech_hashes},
              "source_code_sha256": settings["source_code_sha256"], "torch_version": settings["torch_version"],
              "runs": runs, "summary": summarize(runs, baseline_scores)}
    write_chart(report, output / "comparison.png")
    write_json(output / "report.json", report)
    return report


def write_chart(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    fig.suptitle("Blaude domain adaptation with TinyStories replay")
    baseline = report["original"]["test_scores"]
    for axis, domain in zip(axes, baseline):
        axis.axhline(baseline[domain]["perplexity"], ls="--", color="#656565", label="Original checkpoint")
        for position, row in enumerate(report["summary"]):
            percent = row["story_replay_percent"]
            values = [run["test_scores"][domain]["perplexity"] for run in report["runs"]
                      if run["story_replay_percent"] == percent]
            axis.scatter([position] * len(values), values, color="#5498b5", alpha=0.65, zorder=3)
            axis.scatter(position, row["test_perplexity"][domain]["mean"], marker="_", s=500,
                         color="#143f5d", linewidths=2, zorder=4, label="Seed mean" if position == 0 else None)
        axis.set(title=domain, ylabel="Test perplexity (lower is better)")
        axis.set_xticks(range(len(report["summary"])), [f"{row['story_replay_percent']}%" for row in report["summary"]])
        axis.set_xlabel("TinyStories share of adaptation targets")
        axis.set_xlim(-0.45, len(report["summary"]) - 0.55)
        axis.grid(axis="y", alpha=0.2)
        axis.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def print_report(report):
    protocol = report["protocol"]
    print(f"\nBlaude replay study | {len(protocol['seeds'])} seed(s) | "
          f"{protocol['steps'] * protocol['targets_per_step']:,} training targets per run")
    print("Held-out perplexity, lower is better. Values in parentheses are changes from the original.\n")
    print(f"{'TinyStories replay':<21} {'TinyStories':>19} {'Technical text':>19} {'Training seconds':>17}")
    scores = report["original"]["test_scores"]
    print(f"{'Original checkpoint':<21} {scores['TinyStories']['perplexity']:>19.2f} "
          f"{scores['Technical text']['perplexity']:>19.2f} {'-':>17}")
    for row in report["summary"]:
        label = f"{row['story_replay_percent']}%"
        values = [f"{v['mean']:.2f} ({v['change_from_original_percent']:+.1f}%)"
                  for v in row["test_perplexity"].values()]
        print(f"{label:<21} {values[0]:>19} {values[1]:>19} {row['mean_training_seconds']:>17.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="new folder for checkpoints, report and chart")
    mode.add_argument("--replay", type=Path, help="display a saved study report without training")
    parser.add_argument("--original", type=Path, default=Path("artifacts/week4-full/best.pt"))
    parser.add_argument("--stories", type=Path, default=Path("data/week1"))
    parser.add_argument("--technical", type=Path, default=Path("data/week7-python"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--targets-per-step", type=int, default=256)
    parser.add_argument("--replay-percents", type=int, nargs="+", default=[20], help="story target percentages, in addition to the 0%% control")
    parser.add_argument("--seeds", type=int, nargs="+", default=[299, 300, 301])
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--story-batches", type=int, default=16, help="0 evaluates the full story test split")
    parser.add_argument("--repeats", type=int, default=3, help="timed evaluations per checkpoint and domain")
    args = vars(parser.parse_args())
    replay = args.pop("replay")
    try:
        report = json.loads(replay.read_text(encoding="utf-8")) if replay else run_study(**args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print_report(report)
    if args["output"]:
        print(f"\nSaved checkpoints, report.json and comparison.png in {args['output']}")


if __name__ == "__main__":
    main()
