import pytest
from tokenizers import Tokenizer

from blaude.check import check
from blaude.data import read_jsonl, write_jsonl
from blaude.ingest import ingest
from blaude.python_docs import prose_paragraphs
from blaude.shakespeare import play_windows
from blaude.tokenizer import train_tokenizer
from blaude.wikitext import passages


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


def test_local_ingest_fits_new_tokenizer_on_train_only(tmp_path):
    source, output = tmp_path / "source.jsonl", tmp_path / "prepared"
    write_jsonl(source, [
        {"text": "A quokka " * 12 + ".", "group": "training play", "split": "train"},
        {"text": "A xylophone " * 12 + ".", "group": "validation play", "split": "validation"},
        {"text": "A zucchini " * 12 + ".", "group": "test play", "split": "test"},
    ])
    manifest = ingest(source, None, output, "plays", min_words=1, vocab_size=300)
    tokenizer = Tokenizer.from_file(str(output / "tokenizer.json"))
    assert tokenizer.encode(" quokka").tokens == ["Ġquokka"]
    assert len(tokenizer.encode(" xylophone").ids) > 1
    assert len(tokenizer.encode(" zucchini").ids) > 1
    assert manifest["tokenizer_policy"] == "byte-level BPE fitted on the training split only"
    assert check(output)["status"] == "passed"


def test_shakespeare_passages_exclude_gutenberg_metadata_and_play_contents():
    source = ("*** START OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***\n"
              "Contents\n ACT I\n Scene I. An old listing.\n"
              "ACT I\n\nSCENE I. A room.\n" + "Dialogue " * 1_000 + "\n"
              "*** END OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***\nLicense text.")
    passages = list(play_windows(source.encode()))
    assert passages[0].startswith("ACT I SCENE I. A room.")
    assert len(passages) == 7
    assert passages[-1].endswith("Dialogue")


def test_wikitext_keeps_article_groups_and_restores_punctuation():
    lines = ["", " = City parks = ", " = = History = = ", " The park is well @-@ known , and it 's near town . ",
             " = Local trains = ", " The station is within 1 @,@ 250 metres of town . "]
    assert list(passages(lines, "validation")) == [
        {"text": "The park is well-known, and it's near town.", "group": "City parks", "split": "validation"},
        {"text": "The station is within 1,250 metres of town.", "group": "Local trains", "split": "validation"},
    ]
