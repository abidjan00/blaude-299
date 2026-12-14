"""Prepare a corpus of Shakespeare plays with held-out whole plays."""

import argparse
import hashlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from .data import write_json, write_jsonl
from .ingest import ingest


SOURCE = "https://www.gutenberg.org/help/shakespeare.html"
PLAY_SPLITS = {
    "train": {1513: "Romeo and Juliet", 1514: "A Midsummer Night's Dream", 1522: "Julius Caesar",
              1524: "Hamlet", 1533: "Macbeth", 1540: "The Tempest"},
    "validation": {1519: "Much Ado About Nothing"},
    "test": {1531: "Othello"},
}


def play_windows(content):
    text = content.decode("utf-8-sig").replace("\r\n", "\n")
    start = re.search(r"^\*\*\* START OF THE PROJECT GUTENBERG EBOOK[^\n]*\n", text, re.M)
    end = re.search(r"^\*\*\* END OF THE PROJECT GUTENBERG EBOOK[^\n]*", text, re.M)
    if not start or not end or end.start() <= start.end():
        raise ValueError("Could not locate the Project Gutenberg text boundaries")
    body = text[start.end():end.start()]
    act = re.search(r"^ACT[ \t]+I\.?[ \t]*\n(?:[ \t]*\n)*SCENE[ \t]+I\b", body, re.M | re.I)
    if not act:
        raise ValueError("Could not locate the opening act and scene")
    words = body[act.start():].split()
    if len(words) < 1_000:
        raise ValueError("The play text is unexpectedly short")
    for start in range(0, len(words), 160):
        yield " ".join(words[start:start + 160])


def fetch_play(url):
    request = Request(url, headers={"User-Agent": "Blaude-course299/0.1"})
    with urlopen(request, timeout=30) as response:
        content = response.read(1_000_001)
    if not content or len(content) > 1_000_000:
        raise ValueError("Unexpected download size")
    return content


def prepare(output, raw_dir=None, vocab_size=2048):
    output = Path(output)
    if output.exists():
        raise ValueError("Output already exists; choose a new dataset folder")
    raw_dir = Path(raw_dir) if raw_dir else output.parent / "raw" / "shakespeare"
    raw_dir.mkdir(parents=True, exist_ok=True)
    records, sources = [], []
    for split, plays in PLAY_SPLITS.items():
        for ebook, title in plays.items():
            url = f"https://www.gutenberg.org/cache/epub/{ebook}/pg{ebook}.txt"
            path = raw_dir / f"pg{ebook}.txt"
            try:
                cached = path.exists()
                content = path.read_bytes() if cached else fetch_play(url)
                windows = list(play_windows(content))
            except (OSError, ValueError) as error:
                raise ValueError(f"{title} ({ebook}): {error}") from error
            if not cached:
                try:
                    with path.open("xb") as handle:
                        handle.write(content)
                except FileExistsError:
                    if path.read_bytes() != content:
                        raise ValueError(f"The local source changed while downloading {title}") from None
            records.extend({"text": window, "group": title, "split": split} for window in windows)
            sources.append({"title": title, "split": split, "ebook": ebook, "url": url,
                            "sha256": hashlib.sha256(content).hexdigest()})
            print(f"{title}: {len(windows)} passages ({split})", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".shakespeare-", dir=output.parent) as temporary:
        documents = Path(temporary) / "documents.jsonl"
        provenance = Path(temporary) / "source.json"
        write_jsonl(documents, records)
        write_json(provenance, {"title": "Selected plays by William Shakespeare", "collection": "Project Gutenberg",
                                "url": SOURCE, "license": "Public domain in the United States",
                                "changes": "Removed edition front and back matter and grouped contiguous words into passages.",
                                "plays": sources})
        return ingest(documents, None, output, "Shakespeare plays", source_metadata=provenance,
                      vocab_size=vocab_size, min_words=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/shakespeare"))
    parser.add_argument("--raw-dir", type=Path, help="folder containing or caching the original Gutenberg texts")
    parser.add_argument("--vocab-size", type=int, default=2048)
    try:
        args = parser.parse_args()
        manifest = prepare(**vars(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Prepared {manifest['cleaning']['kept']:,} passages in {args.output}", flush=True)


if __name__ == "__main__":
    main()
