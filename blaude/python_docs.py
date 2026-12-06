"""Build the Week 7 corpus from selected CPython 3.12.10 tutorial chapters."""

import argparse
import hashlib
from pathlib import Path
import re
from urllib.request import urlopen

from .data import write_json, write_jsonl

REVISION = "0cc81280367df838c4b199f8f0378837165071c2"
REPOSITORY = "https://github.com/python/cpython"
RAW_URL = f"https://raw.githubusercontent.com/python/cpython/{REVISION}"
CHAPTERS = {
    "train": ("introduction", "controlflow", "datastructures", "modules", "classes", "stdlib", "interpreter"),
    "validation": ("inputoutput", "errors"),
    "test": ("stdlib2", "floatingpoint", "venv"),
}


def link_text(match):
    label = match.group(1).lstrip("!~")
    return label.split(" <", 1)[0]


def prose_paragraphs(rst):
    """Keep top-level prose paragraphs and remove common inline RST markup."""
    for block in re.split(r"\n[ \t]*\n+", rst.strip("\n")):
        lines = block.splitlines()
        if (not lines or lines[0].startswith(("..", ">>>", "- ", "* ", "#."))
                or any(line[0].isspace() or re.fullmatch(r"[=~*^_\"'+-]{2,}", line) for line in lines if line)):
            continue
        prose = " ".join(lines)
        prose = re.sub(r":[\w:-]+:`([^`]+)`", link_text, prose)
        prose = re.sub(r"`([^`]+)`_{1,2}", link_text, prose)
        prose = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", prose).replace("``", "")
        yield prose[:-1] if prose.endswith("::") else prose


def fetch_source(path):
    with urlopen(f"{RAW_URL}/{path}", timeout=30) as handle:
        content = handle.read(2_000_001)
    if not content or len(content) > 2_000_000:
        raise ValueError(f"Invalid download size for {path}")
    return content


def collect(output):
    output = Path(output)
    if output.exists():
        raise ValueError("Output already exists; choose a new source folder")
    license_text = fetch_source("LICENSE")
    copyright_text = fetch_source("Doc/copyright.rst")
    sources = {"LICENSE": license_text, "Doc/copyright.rst": copyright_text}
    records = []
    for split, chapters in CHAPTERS.items():
        for chapter in chapters:
            path = f"Doc/tutorial/{chapter}.rst"
            sources[path] = fetch_source(path)
            records.extend({"text": paragraph, "group": path, "split": split}
                           for paragraph in prose_paragraphs(sources[path].decode("utf-8")))

    output.mkdir(parents=True, exist_ok=False)
    for path, content in sources.items():
        destination = output / "upstream" / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    (output / "LICENSE.txt").write_bytes(license_text + b"\n\n" + copyright_text)
    write_jsonl(output / "documents.jsonl", records)
    write_json(output / "source.json", {
        "title": "The Python Tutorial (Python 3.12.10)", "repository": REPOSITORY,
        "release": "v3.12.10", "revision": REVISION,
        "license": "Python Software Foundation License Version 2",
        "license_url": f"{REPOSITORY}/blob/{REVISION}/LICENSE",
        "copyright": "Python Software Foundation and historical copyright holders (see LICENSE.txt)",
        "changes": "Selected chapters, extracted top-level prose paragraphs, and stripped common reStructuredText markup. Blaude ingestion subsequently filters, deduplicates, and tokenizes the paragraphs.",
        "files": {path: {"url": f"{RAW_URL}/{path}", "sha256": hashlib.sha256(content).hexdigest()}
                  for path, content in sources.items()},
        "chapter_splits": CHAPTERS,
    })
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = collect(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Extracted {count:,} paragraphs from Python 3.12.10 into {args.output}")


if __name__ == "__main__":
    main()
