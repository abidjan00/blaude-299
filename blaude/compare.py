

import argparse
from itertools import zip_longest
import json
from pathlib import Path
import shutil
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import torch

from .bigram import BigramModel
from .data import file_hash
from .generate import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, generate, load_model
from .loader import TokenDataset


class BigramForGeneration(torch.nn.Module):
    """Expose smoothed bigram counts as logits for the shared sampler."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = SimpleNamespace(context_length=1)

    def forward(self, input_ids):
        counts = self.model.counts[input_ids.numpy()]
        # Dividing by the row total would add the same log constant to each score.
        return {"logits": torch.from_numpy(np.log(counts + self.model.alpha))}


def compare_models(checkpoint, data_dir, prompt, *, max_new_tokens=80, seed=299,
                   temperature=DEFAULT_TEMPERATURE, top_k=DEFAULT_TOP_K):
    transformer, tokenizer, state = load_model(checkpoint, data_dir)
    settings = {"max_new_tokens": max_new_tokens, "seed": seed,
                "temperature": temperature, "top_k": top_k}
    transformer_sample = generate(transformer, tokenizer, prompt, **settings)

    data_dir = Path(data_dir)
    checkpoint_hashes = state["settings"]["source_data_sha256"]
    train_files = ("train.tokens.npy", "train.offsets.npy")
    for name in train_files:
        if file_hash(data_dir / name) != checkpoint_hashes[name]:
            raise ValueError(f"Training data does not match the checkpoint: {name}")
    train = TokenDataset(data_dir, context_length=transformer.config.context_length)
    bigram = BigramModel(tokenizer.get_vocab_size()).fit(train)
    for name in train_files:
        if file_hash(data_dir / name) != checkpoint_hashes[name]:
            raise ValueError(f"Training data changed while fitting the Bigram: {name}")
    bigram_sample = generate(BigramForGeneration(bigram), tokenizer, prompt, **settings)

    return {
        "prompt": prompt,
        "settings": settings,
        "bigram": {**bigram_sample, "alpha": bigram.alpha},
        "transformer": {**transformer_sample, "checkpoint_step": state["step"],
                        "checkpoint_sha256": state["loaded_checkpoint_sha256"]},
        "source_data_sha256": {name: checkpoint_hashes[name]
                               for name in ("tokenizer.json", *train_files)},
    }


def format_comparison(report, width):
    samples = [("Bigram", report["bigram"]), ("Transformer", report["transformer"])]
    side_by_side = width >= 64
    column_width = (width - 3) // 2 if side_by_side else width
    columns = []
    statuses = []
    for title, sample in samples:
        reason = "end of story" if sample["stopped_on_eos"] else "token limit"
        count = sample["new_tokens"]
        unit = "token" if count == 1 else "tokens"
        statuses.append(f"{count} {unit} ({reason})")
        printable = "".join(char for char in sample["text"] if char.isprintable() or char in "\r\n\t")
        lines = textwrap.wrap(printable, width=column_width)
        columns.append([title, *lines])
    if side_by_side:
        rows = list(zip_longest(*columns, fillvalue=""))
        rows.append(statuses)
        return "\n".join(f"{left:<{column_width}} | {right}".rstrip() for left, right in rows)
    return "\n\n".join("\n".join([*column, status]) for column, status in zip(columns, statuses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="trained Transformer checkpoint")
    parser.add_argument("--data", type=Path, default=Path("data/week1"), help="prepared training data directory")
    parser.add_argument("--prompt", required=True, help="shared opening text for both models")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--seed", type=int, default=299)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, help="save both samples and settings to a new JSON file")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.output and args.output.exists():
        parser.error("Output exists; choose a new comparison filename")

    try:
        torch.set_num_threads(args.threads)
        report = compare_models(args.checkpoint, args.data, args.prompt, max_new_tokens=args.max_new_tokens,
                                seed=args.seed, temperature=args.temperature, top_k=args.top_k)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    except FileExistsError:
        parser.error("Output exists; choose a new comparison filename")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(format_comparison(report, width=min(120, shutil.get_terminal_size((100, 24)).columns)))


if __name__ == "__main__":
    main()
