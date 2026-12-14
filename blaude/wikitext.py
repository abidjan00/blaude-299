"""Prepare the modern-English WikiText-2 raw corpus for Blaude training."""

import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .data import file_hash, write_json, write_jsonl
from .ingest import SPLITS, ingest


SOURCE = "https://huggingface.co/datasets/Salesforce/wikitext"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SUBSET = "wikitext-2-raw-v1"
ARTICLE = re.compile(r"=\s+([^\s=].*?)\s+=")


def passages(lines, split):
    article = None
    for line in lines:
        text = line.strip()
        heading = ARTICLE.fullmatch(text)
        if heading:
            article = heading[1]
        elif article and text and not text.startswith("="):
            for marker, punctuation in ((" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", ".")):
                text = text.replace(marker, punctuation)
            text = re.sub(r"\s+([,.;:!?])", r"\1", text)
            text = re.sub(r"\s+(['’](?:s|re|ve|d|ll|m|t))\b", r"\1", text, flags=re.I)
            yield {"text": text, "group": article, "split": split}


def download(url, path):
    limit = 12 * 1024 * 1024
    with urlopen(url, timeout=45) as response:
        content = response.read(limit + 1)
    if not 8 <= len(content) <= limit or content[:4] != b"PAR1" or content[-4:] != b"PAR1":
        raise ValueError(f"Invalid WikiText Parquet download for {path.name}")
    try:
        with path.open("xb") as handle:
            handle.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError(f"The local source changed while downloading {path.name}") from None


def prepare(output, raw_dir, *, vocab_size=4096):
    from pyarrow.parquet import ParquetFile

    output, raw_dir = Path(output), Path(raw_dir)
    if output.exists():
        raise ValueError("Output already exists; choose a new dataset folder")
    raw_dir.mkdir(parents=True, exist_ok=True)
    records, sources = [], {}
    for split in SPLITS:
        name = f"{split}-00000-of-00001.parquet"
        url = f"{SOURCE}/resolve/{REVISION}/{SUBSET}/{name}"
        path = raw_dir / name
        if not path.is_file():
            download(url, path)
        batches = ParquetFile(path).iter_batches(columns=["text"])
        lines = (line for batch in batches for line in batch.column(0).to_pylist())
        records.extend(passages(lines, split))
        sources[split] = {"url": url, "sha256": file_hash(path)}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wikitext-", dir=output.parent) as temporary:
        documents = Path(temporary) / "documents.jsonl"
        provenance = Path(temporary) / "source.json"
        write_jsonl(documents, records)
        write_json(provenance, {"title": "WikiText-2 (raw)", "collection": "English Wikipedia", "url": SOURCE,
                                "revision": REVISION, "subset": SUBSET, "license": "CC BY-SA 3.0 / GFDL",
                                "changes": "Removed headings, cleaned tokenization artifacts, and retained the published article splits.",
                                "files": sources})
        return ingest(documents, None, output, "WikiText-2", source_metadata=provenance, vocab_size=vocab_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/wikitext-2"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/wikitext-2-raw-v1"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    try:
        manifest = prepare(**vars(parser.parse_args()))
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))
    for split, stats in manifest["splits"].items():
        print(f"{split}: {stats['stories']:,} paragraphs from {len(stats['source_groups']):,} articles")


if __name__ == "__main__":
    main()
