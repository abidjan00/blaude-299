import pytest

from blaude.check import check
from blaude.data import read_jsonl, write_jsonl
from blaude.ingest import ingest
from blaude.python_docs import prose_paragraphs
from blaude.tokenizer import train_tokenizer


def test_grouped_local_ingest_reuses_tokenizer_and_removes_cross_split_duplicates(tmp_path):
    input_path = tmp_path / "source.jsonl"
    output = tmp_path / "prepared"
    tokenizer_path = tmp_path / "tokenizer.json"
    rows = [
        {"text": "Train paragraph.", "group": "chapter-a", "split": "train"},
        {"text": "Validation paragraph.", "group": "chapter-b", "split": "validation"},
        {"text": "Test paragraph.", "group": "chapter-c", "split": "test"},
        {"text": "  TRAIN paragraph. ", "group": "chapter-c", "split": "test"},
    ]
    write_jsonl(input_path, rows[:1])
    train_tokenizer(input_path, tokenizer_path, 280)
    write_jsonl(input_path, rows)

    manifest = ingest(input_path, tokenizer_path, output, "technical", min_words=1)
    assert (output / "tokenizer.json").read_bytes() == tokenizer_path.read_bytes()
    assert manifest["cleaning"]["removed"] == {"duplicate": 1}
    assert manifest["splits"]["test"]["source_groups"] == ["chapter-c"]
    assert [row["text"] for row in read_jsonl(output / "test.jsonl")] == ["Test paragraph."]
    assert check(output)["status"] == "passed"

    rows[1]["group"] = "chapter-a"
    write_jsonl(input_path, rows)
    failed_output = tmp_path / "bad-split"
    with pytest.raises(ValueError, match="group appears in multiple splits"):
        ingest(input_path, tokenizer_path, failed_output, "technical", min_words=1)
    assert not failed_output.exists()


def test_python_docs_extracts_prose_and_skips_code_and_headings():
    rst = "Title\n=====\n\nA :func:`!print` example::\n\n   >>> print(1)\n\nSee `the guide <url>`_."
    assert list(prose_paragraphs(rst)) == ["A print example:", "See the guide."]
