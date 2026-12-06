# Week 7 · Domain adaptation and benchmarking

Blaude can now take an existing small language model, train it briefly on a
second kind of text, and measure what changed on both domains. The experiment
adapts the 5,322,240-parameter Week 4 TinyStories Transformer to English prose
from the Python Tutorial. This is a test of next-token prediction on a small
sample of one technical domain.

## Replay the showcase

From the repository root in PowerShell, run the command below. It prints the
checkpoints, the evaluation table and perplexity changes, and two pairs of
generated continuations from the saved result file.

```powershell
.\.venv\Scripts\python.exe -B -m blaude.benchmark --replay artifacts/week7-showcase/report.json
```

Open `artifacts/week7-showcase/comparison.png` to show the perplexity chart.
The report includes the unrounded scores, individual timing runs, checkpoint
and data fingerprints, and generation settings. `data/` and `artifacts/`
are local, ignored directories.

## What changed

- `blaude.python_docs` downloads a fixed selection of Python Tutorial chapters
  and extracts prose paragraphs. The source is CPython 3.12.10 at commit
  `0cc81280367df838c4b199f8f0378837165071c2`. It saves each upstream URL and
  SHA-256 hash, the copyright notices, and the license text. The documentation
  uses the Python Software Foundation License Version 2.
  [Pinned tutorial sources](https://github.com/python/cpython/tree/0cc81280367df838c4b199f8f0378837165071c2/Doc/tutorial) ·
  [Upstream license](https://github.com/python/cpython/blob/0cc81280367df838c4b199f8f0378837165071c2/LICENSE)
- `blaude.ingest` supports local UTF-8 JSONL with one `text` field per line. For
  related records, add `group` and `split` to every line and assign each group
  entirely to train, validation, or test. Ungrouped input uses a seeded 90/5/5
  split and requires at least 20 retained records. The importer normalizes and
  deduplicates the text, then copies the existing 4,096-token tokenizer and
  encodes each split. For a sourced corpus, pass provenance JSON and the license
  file so both travel with the prepared data.
- `blaude.train --init-from` copies the model weights into a fresh run. The
  tokenizer fingerprint and model preset must match. The optimizer, random seed,
  step count, and data order start from the new run's configuration. Use
  `--resume` to continue an interrupted run with its saved training state.
- `blaude.benchmark` scores the same prepared test inputs with both models and
  writes the terminal demo, JSON report, and comparison chart.

The tutorial input consists of extracted paragraphs with common markup and
indented code blocks removed. It retains **315 train, 89 validation, and 85
test** paragraphs. Whole chapters define the splits. Text from `stdlib2`,
`floatingpoint`, and `venv` is reserved for the technical test. The benchmark
also checks for exact normalized document IDs shared between the test sets and
either training or validation set.

## What the experiment measures

Fine-tuning starts with weights the model has already learned. For each batch
of tutorial prose, the model predicts the next token. The trainer measures the
error and uses it to update the weights. This run used 20 updates and compared
checkpoints on the technical validation chapters. The test chapters were scored
after selecting the checkpoint.

**Specialization** means the model makes better predictions on the target
domain. **Cross-domain generalization** asks how it predicts on held-out text
from each domain, including technical chapters outside its training chapters.
**Catastrophic forgetting** is a large loss of a model's earlier ability after
it learns a new task or domain. A rise in TinyStories perplexity is evidence of
forgetting on the measured sample. The size and repeatability of that rise
determine how much the experiment establishes.

Loss is the average next-token cross-entropy over scored targets. Perplexity
is `exp(loss)`, so lower is better. Compare the original and adapted models
within a domain. The same tokenizer, test records, context, batch size, and
padding rules apply to both models. The TinyStories test score uses a fixed
prefix of 16 batches. The technical score uses its entire test split. Generated
continuations use the same prompt, seed, and settings for both checkpoints and
provide qualitative examples.

The CPU benchmark warms up with one batch per cell, then records the median of
three runs at four CPU threads. Seconds include batching and calculating loss.
Targets per second counts real scored positions, including document-end tokens.
Checkpoint loading and the separate text generation are outside the timed
interval. Because both models have the same architecture, this measures the
cost of delivering the quality changes on this machine. Timing varies with
the machine, workload, and run conditions.

## Measured results

| Held-out text | Model | Loss | Perplexity | Targets scored | Median seconds | Targets/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TinyStories | Original | 3.198 | 24.49 | 22,921 | 7.114 | 3,222 |
| TinyStories | Adapted | 3.338 | 28.16 | 22,921 | 7.229 | 3,170 |
| Python Tutorial | Original | 6.880 | 972.91 | 6,907 | 5.201 | 1,328 |
| Python Tutorial | Adapted | 6.098 | 445.00 | 6,907 | 4.579 | 1,508 |

Twenty updates improved technical perplexity by **54.3%**, while TinyStories
perplexity increased by **15.0%**. This is a measurable specialization and
retention trade-off. The evidence comes from one checkpoint pair, one training
seed, and limited test samples, so it supports a finding of forgetting on the
measured story sample. Establishing catastrophic forgetting would require a
stronger result across broader tests and independent runs.

Technical perplexity remains high, and the adapted model still drifts into
story language on the technical prompt. Better next-token predictions on
held-out prose can precede useful technical generation. The speed measurements
describe this run. Both checkpoints use the same architecture and evaluation
code, and the observed timing differences alone cannot establish a speedup.

## Reproduce the experiment

Use the prepared TinyStories data in `data/week1` and the saved Week 4
`artifacts/week4-full/best.pt`. The [Week 4 guide](week_4.md) explains how to
train the baseline or transfer its files to another computer. The commands
below write to fresh directories so you can keep the saved showcase.

```powershell
$blaudePython = '.\.venv\Scripts\python.exe'
& $blaudePython -B -m blaude.python_docs --output data/raw/python-tutorial-3.12.10-repro
& $blaudePython -B -m blaude.ingest --input data/raw/python-tutorial-3.12.10-repro/documents.jsonl --source-metadata data/raw/python-tutorial-3.12.10-repro/source.json --license-file data/raw/python-tutorial-3.12.10-repro/LICENSE.txt --tokenizer data/week1/tokenizer.json --domain python-tutorial --output data/week7-python-repro
& $blaudePython -B -m blaude.check data/week7-python-repro
& $blaudePython -B -m blaude.train --data data/week7-python-repro --output artifacts/week7-adapted-repro --init-from artifacts/week4-full/best.pt --preset full --steps 20 --batch-size 4 --eval-every 10 --validation-batches 0 --learning-rate 0.0001 --threads 4 --seed 299
& $blaudePython -B -m blaude.benchmark --original artifacts/week4-full/best.pt --adapted artifacts/week7-adapted-repro/best.pt --stories data/week1 --technical data/week7-python-repro --output artifacts/week7-showcase-repro --batch-size 8 --story-batches 16 --threads 4 --repeats 3
```

To run the checks with an isolated test directory:

```powershell
$blaudeTestFolder = 'artifacts/week7-tests-' + [guid]::NewGuid().ToString('N')
& $blaudePython -B -m pytest -q -p no:cacheprovider --basetemp $blaudeTestFolder
```
