"""Prepare a local JSONL corpus with an existing or freshly fitted Blaude tokenizer."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from .data import SPECIAL_TOKENS, file_hash, prepare_records, read_jsonl, split_records, write_json, write_jsonl
from .loader import TokenDataset
from .tokenizer import encode_split, train_tokenizer

SPLITS = ("train", "validation", "test")


def assign_splits(rows, records, seed):
    if not any("split" in row or "group" in row for row in rows):
        return split_records(records, seed)

    group_splits = {}
    for row in rows:
        group, split = row.get("group"), row.get("split")
        if split not in SPLITS or not isinstance(group, str) or not group.strip():
            raise ValueError("Grouped JSONL requires a group and a valid split on every row")
        if group_splits.setdefault(group, split) != split:
            raise ValueError(f"Source group appears in multiple splits: {group}")

    splits = {split: [] for split in SPLITS}
    for record in records:
        row = rows[record["source_index"]]
        splits[row["split"]].append({**record, "group": row["group"]})
    return splits


def ingest(input_path, tokenizer_path, output, domain, *, source_metadata=None,
           license_file=None, seed=299, min_words=15, max_words=1000, vocab_size=4096):
    input_path, output = Path(input_path), Path(output)
    if not domain.strip():
        raise ValueError("Provide a nonempty domain name")
    if output.exists():
        raise ValueError("Output already exists; choose a new dataset folder")
    input_hash = file_hash(input_path)
    rows = list(read_jsonl(input_path))
    if any(not isinstance(row, dict) or not isinstance(row.get("text"), str) for row in rows):
        raise ValueError("Every JSONL row must contain a text string")
    if file_hash(input_path) != input_hash:
        raise ValueError("Input changed while reading")
    records, cleaning, _ = prepare_records((row["text"] for row in rows), min_words, max_words)
    splits = assign_splits(rows, records, seed)
    if any(not split for split in splits.values()):
        raise ValueError("Train, validation, and test must each retain at least one document")
    provenance = (json.loads(Path(source_metadata).read_text(encoding="utf-8"))
                  if source_metadata else {})
    if not isinstance(provenance, dict):
        raise ValueError("Source metadata must be a JSON object")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ingest-", dir=output.parent) as temporary:
        prepared = Path(temporary) / "prepared"
        prepared.mkdir()
        for split, documents in splits.items():
            write_jsonl(prepared / f"{split}.jsonl", documents)
        local_tokenizer = prepared / "tokenizer.json"
        if tokenizer_path is None:
            tokenizer = train_tokenizer(prepared / "train.jsonl", local_tokenizer, vocab_size)
            tokenizer_policy = "byte-level BPE fitted on the training split only"
        else:
            shutil.copyfile(tokenizer_path, local_tokenizer)
            tokenizer = Tokenizer.from_file(str(local_tokenizer))
            tokenizer_policy = "existing tokenizer copied byte-for-byte"
        special_ids = {name: tokenizer.token_to_id(name) for name in SPECIAL_TOKENS}
        if any(token_id is None for token_id in special_ids.values()):
            raise ValueError("Tokenizer is missing required Blaude special tokens")
        if license_file:
            shutil.copyfile(license_file, prepared / "LICENSE.txt")

        split_stats = {}
        for split, documents in splits.items():
            path = prepared / f"{split}.jsonl"
            stats = encode_split(tokenizer, path, prepared / split)
            stats["training_windows_at_context_256"] = len(
                TokenDataset(prepared, split, pad_id=special_ids["<|pad|>"]))
            stats["source_groups"] = sorted({row["group"] for row in documents if "group" in row})
            split_stats[split] = stats

        manifest = {
            "domain": domain, "source": provenance, "input_file": input_path.name,
            "input_sha256": input_hash, "seed": seed, "cleaning": cleaning,
            "split_method": ("explicit whole source groups" if "group" in splits["train"][0]
                             else "seeded hash order of normalized document IDs; 90/5/5"),
            "preprocessing": "NFKC and whitespace normalization, quality filtering, global exact deduplication, and token encoding",
            "filter_settings": {"min_words": min_words, "max_words": max_words,
                                "min_ascii_letter_fraction": 0.95},
            "tokenizer_policy": tokenizer_policy,
            "vocab_size": tokenizer.get_vocab_size(), "special_token_ids": special_ids,
            "context_length": 256, "splits": split_stats,
            "files": {path.name: file_hash(path) for path in sorted(prepared.iterdir())},
        }
        write_json(prepared / "manifest.json", manifest)
        if output.exists():
            raise ValueError("Output already exists; choose a new dataset folder")
        prepared.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="input_path", type=Path, required=True)
    tokenizer_mode = parser.add_mutually_exclusive_group()
    tokenizer_mode.add_argument("--tokenizer", dest="tokenizer_path", type=Path,
                                default=Path("data/week1/tokenizer.json"))
    tokenizer_mode.add_argument("--train-tokenizer", action="store_true", help="fit a new byte-level BPE on train only")
    parser.add_argument("--vocab-size", type=int, default=4096, help="maximum vocabulary size with --train-tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--source-metadata", type=Path)
    parser.add_argument("--license-file", type=Path)
    parser.add_argument("--seed", type=int, default=299)
    parser.add_argument("--min-words", type=int, default=15)
    parser.add_argument("--max-words", type=int, default=1000)
    args = vars(parser.parse_args())
    if args.pop("train_tokenizer"):
        args["tokenizer_path"] = None
    try:
        manifest = ingest(**args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(manifest["splits"], indent=2))


if __name__ == "__main__":
    main()
