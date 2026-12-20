# Blaude

Blaude Studio is a local playground for training and inspecting small language
models. It starts with the course-trained TinyStories Transformer. The model
library also lists the local SmolLM2-360M checkpoint when available, along with
prepared course checkpoints and models trained in the Studio.

## Start Blaude Studio

On Windows, double-click `Start-Studio.cmd` to use the installed SmolLM2-360M
Instruct model for questions and instructions. The launcher falls back to the
base model for text completion and then to the course checkpoint. The model
selector lets you switch between installed models. Each chat prompt stands alone.

To install the instruction model after preparing WikiText-2 and the Studio
dependencies below, run this from the project folder.

```powershell
.\.venv\Scripts\hf.exe download HuggingFaceTB/SmolLM2-360M-Instruct config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors --revision a10cc1512eabd3dde888204e902eca88bddb4951 --local-dir artifacts/smollm2-360m-instruct
```

From the project folder in PowerShell, with `data/week1` and the Week 4 checkpoint:

```powershell
.\.venv\Scripts\python.exe -B -m blaude.studio
```

Open [Blaude Studio](http://127.0.0.1:8765/) and see the
[Studio guide](docs/studio.md) for token stepping, attention, dataset import,
training, checkpoint loading, and benchmarks. Use `--port` to change the port.
`--data` and `--checkpoint` select another matching dataset and Blaude checkpoint.

### Prepare the Studio dataset and model

[WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) contains
modern English Wikipedia articles. Preparation keeps the published article
splits and fits a Blaude tokenizer only on the training split. The manifest
records the source revision and file hashes. The separate
[SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) checkpoint
generates text locally and uses its own tokenizer.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[studio]'
.\.venv\Scripts\python.exe -B -m blaude.wikitext
.\.venv\Scripts\python.exe -B -m blaude.check data/wikitext-2
.\.venv\Scripts\hf.exe download HuggingFaceTB/SmolLM2-360M config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors README.md --revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49 --local-dir artifacts/smollm2-360m
```

To train a Blaude Transformer from scratch on WikiText-2, run `blaude.train`
with `--data data/wikitext-2` and a fresh output directory. Use
`blaude.ingest --train-tokenizer` to prepare another local JSONL corpus.

To start the Studio directly with the downloaded pretrained model:

```powershell
.\.venv\Scripts\python.exe -B -m blaude.studio --pretrained artifacts/smollm2-360m
```

## Course experiments

Blaude is a Course 299 project for building a small English language model from
scratch and studying how it adapts to new domains on a CPU.
Weeks 1 and 2 are implemented: prepare stories, train a tokenizer, load batches,
and build a decoder-only Transformer. A tiny-batch experiment checks that it can
learn. Week 3 adds training, validation, resumable checkpoints, a bigram baseline,
and loss charts. Week 4 adds saved-model text samples and full-validation evaluation.
Week 5 adds prompt experiments with adjustable sampling and output length.
Week 6 compares the Bigram and Transformer on the same prompt.
Week 7 adds local corpora, adapts a saved Transformer to Python documentation,
and measures both checkpoints on held-out text from both domains.
The replay study compares technical-only training with training that mixes in
TinyStories at the same target budget. It measures how much the new domain
improves and how much performance the model retains on its original domain.

## Run the replay study

With the Week 7 data and the Week 4 checkpoint in place, run the technical-only
control and a 20% TinyStories replay arm across three seeds:

```powershell
.\.venv\Scripts\python.exe -B -m blaude.replay_study --output artifacts/replay-study-new
```

The experiment saves each final checkpoint, a JSON report, and a comparison
chart. Choose another output folder to test additional ratios with
`--replay-percents 10 20 40`. The [replay study guide](docs/replay_study.md)
shows the measured results, explains the controls, and gives a replay command.

## Run the Week 7 showcase

If the showcase artifacts are already on this machine, replay the measured
results and the saved generation samples in the terminal.

```powershell
.\.venv\Scripts\python.exe -B -m blaude.benchmark --replay artifacts/week7-showcase/report.json
```

The [Week 7 guide](docs/week_7.md) explains the experiment, its results, and
how to reproduce the corpus, adaptation, and benchmark.

## Run Week 6 model comparison

With the project Python environment active, run this from the project folder.
The command displays both story continuations side by side in the terminal.

```powershell
python -m blaude.compare --checkpoint artifacts/week4-full/best.pt --prompt "Once upon a time, there was a little" --temperature 0.7 --top-k 20 --max-new-tokens 35
```

See the [Week 6 guide](docs/week_6.md) for the required files, a sample run,
and instructions for saving comparisons.

## Run Week 5 generation

From the project folder in PowerShell, continue a story using the trained
Transformer and its matching tokenizer.

```powershell
.\.venv\Scripts\python.exe -m blaude.generate --checkpoint artifacts/week4-full/best.pt --prompt "Once upon a time, there was a little" --temperature 0.7 --top-k 20 --max-new-tokens 35
```

See the [Week 5 guide](docs/week_5.md) for a short experiment and instructions
for saving your results.

## Run Week 4: training and early text samples

After the setup below, install `requirements-week3.txt`. These examples use an
active Python environment. A full CPU training pass can take a while:

```powershell
python -m blaude.train --preset full --steps 1367 --batch-size 16 --eval-every 100 --validation-batches 20 --threads 4 --output artifacts/week4-full
python -m blaude.generate --checkpoint artifacts/week4-full/best.pt --prompt "Once upon a time, there was a little"
python -m blaude.evaluate --checkpoint artifacts/week4-full/best.pt --output artifacts/week4-full/full-validation.json
```

With the original 20,000-story preparation, 1,367 steps cover one complete pass
of the training split. Checkpoints and charts stay local; she must train on her
device or copy a checkpoint and its matching tokenizer from this device.
The code in GitHub alone does not include trained weights. Early samples can
be repetitive or incoherent. Read [the Week 4 guide](docs/week_4.md) for recovery,
demonstration commands, and what the evaluation means.

## Run the completed Week 3 work

After completing the Week 1 setup and installing `requirements-week2.txt`, run:

```powershell
.\.venv\Scripts\python.exe -m blaude.train
```

First install the chart dependency with
`.\.venv\Scripts\python.exe -m pip install -r requirements-week3.txt`.
The command above runs 50 CPU steps with a smaller model, using different batches.
It saves `last.pt`, `best.pt`, settings, logs, and `loss.png` in `artifacts/week3/`.
The default checks a fixed validation sample; `--validation-batches 0` checks all.
To repeat, choose a fresh folder with `--output artifacts/week3-repeat`.

Continue that run to a total of 100 steps, or fit the comparison model:

```powershell
.\.venv\Scripts\python.exe -m blaude.train --resume artifacts/week3/last.pt --steps 100 --output artifacts/week3-continued
.\.venv\Scripts\python.exe -m blaude.bigram
```

See [the complete Week 3 guide](docs/week_3.md) for checkpoints, comparison, and
charts. The earlier [part 1 guide](docs/week_3_part_1.md) describes the historical
version before checkpoint support. The Week 2 diagnostic remains available below.

## Run Week 2 in VS Code

Open **Terminal > New Terminal** in this project folder. Install CPU-only PyTorch
once (internet required), then run the model checks and tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-week2.txt
.\.venv\Scripts\python.exe -m blaude.week2
.\.venv\Scripts\python.exe -m pytest -q
```

If the environment is already active (`(.venv)` appears at the prompt), you can
use `python -m blaude.week2` and `python -m pytest -q` instead. On a new computer,
complete the Week 1 setup and data preparation below first. Week 2 uses only the
training split and runs on a CPU without an API key or pretrained weights.

The terminal shows the full model's parameter count and output shape, a causal
attention check, and the small model's decreasing loss. Results are saved under
`artifacts/week2/`. To repeat without overwriting an earlier run:

```powershell
.\.venv\Scripts\python.exe -m blaude.week2 --output artifacts/week2-repeat
```

The full model has four Transformer blocks, four attention heads, 256-wide
embeddings, and context length 256. The diagnostic uses a smaller version with
two blocks, width 64, context 64, and no dropout. It must reduce its initial loss
by more than 90% and reach at least 95% next-token accuracy on the same fixed batch.
This intentionally tests memorization, not general language ability. There is no
chat interface. Week 4's separate generation command uses training checkpoints;
this Week 2 diagnostic still checks only fixed-batch memorization.

See [the model guide](docs/week_2_model.md) for explanations of the code and masks.

## Run the completed Week 1 work

Open PowerShell in this folder. The local Python environment and prepared data
already exist on this computer. These commands do not download or retrain anything:

```powershell
.\.venv\Scripts\python.exe -m blaude.demo
.\.venv\Scripts\python.exe -m blaude.check data/week1
.\.venv\Scripts\python.exe -m pytest -q
```

The demo shows a short sentence, its cleaned version, its token IDs, and a
training batch. It does not generate new text yet. Read
[the weekly update](reports/week_1_update.md) for the results and a short class update.

## Set up on another computer

Use Python 3.11. From the project folder, run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m blaude.prepare --stories 20000
.\.venv\Scripts\python.exe -m blaude.check data/week1
.\.venv\Scripts\python.exe -m blaude.demo
.\.venv\Scripts\python.exe -m pytest -q
```

On macOS/Linux, use `python3.11 -m venv .venv` and `.venv/bin/python` instead.
The lock file records the exact packages used for this run. `pyproject.toml`
also supports installing the project with `pip install -e ".[dev]"`.
No API key, GPU, PyTorch installation, or pretrained model is needed for Week 1.

## Prepare a new run

The downloader stops after the requested number of complete stories. The default
20,000-story sample uses about 18 MB of raw text. It comes from the start of a
fixed TinyStories source version, rather than a random sample of the full dataset.

```powershell
.\.venv\Scripts\python.exe -m blaude.prepare --stories 20000 --output data/my-run
.\.venv\Scripts\python.exe -m blaude.check data/my-run
.\.venv\Scripts\python.exe -m blaude.demo --data data/my-run
```

Use a new output folder for each run. Existing output folders are protected from
overwriting. An interrupted run may leave an incomplete output folder; use another
folder to retry. Raw downloads are cached and verified by SHA-256 before reuse.
The preparation command supports `--stories`, `--vocab-size`, `--seed`,
`--raw-dir`, and `--output`; see `python -m blaude.prepare --help`.

## How the pipeline works

1. Download complete stories from a pinned TinyStories revision.
2. Normalize Unicode and whitespace. Reject empty text, unexpected control
   characters, reserved tokens, links/emails, unsuitable lengths, and text with
   less than 95% ASCII letters among its alphabetic characters.
3. Remove duplicates after whitespace normalization and case folding.
4. Sort story IDs by a seeded hash and make disjoint 90%/5%/5% splits.
5. Train a byte-level BPE tokenizer on the **training split only**. Its vocabulary
   and merge rules are newly learned using the Hugging Face Tokenizers library;
   the BPE algorithm itself is supplied by that library.
6. Encode each split using the same tokenizer and append an end-of-story token.
7. Save arrays, examples, source information, counts, settings, and checksums.

The quality filters are simple checks, not a full language detector or a content
safety review. They do not remove paraphrases or near duplicates. The scripts
keep validation and test data out of tokenizer fitting. The original source's
training file is split locally; these are not the official TinyStories splits.

## Training batches

```python
from blaude.loader import TokenDataset

dataset = TokenDataset("data/week1", split="train", context_length=256)
for batch in dataset.batches(batch_size=8, shuffle=True, seed=299):
    inputs = batch["input_ids"]       # int64: [batch, context]
    targets = batch["labels"]         # the next token at each position
    padding_mask = batch["attention_mask"]
    break
```

Each story is divided into chunks of at most 256 input tokens. Targets are shifted
one token forward. Chunks never cross story boundaries, and short final chunks are
padded. Padding targets use `-100`, which the model's loss function ignores.
The boolean attention mask marks padding; Week 2's model adds a causal mask.
The first token of a story is context, with no prediction target before it.
`blaude.torch_data.to_torch_batch` converts these arrays to PyTorch tensors.

## Files

| Location | Purpose |
|---|---|
| `blaude/data.py` | Downloading, cleaning, duplicate checks, and splitting |
| `blaude/tokenizer.py` | Training the tokenizer and saving token arrays |
| `blaude/loader.py` | Input/target batches for the future model |
| `blaude/prepare.py` | Run the complete preparation pipeline |
| `blaude/check.py` | Verify checksums, splits, encodings, and batch padding |
| `blaude/demo.py` | A small demonstration for the weekly update |
| `blaude/model.py` | Embeddings, causal attention, and Transformer blocks |
| `blaude/torch_data.py` | Convert Week 1 batches to PyTorch tensors |
| `blaude/week2.py` | Architecture checks and the tiny-batch learning experiment |
| `blaude/train.py` | Training across batches, validation, and loss logs (Week 3 part 1) |
| `tests/` | Offline tests for data handling and training batches |
| `data/raw/` | Download cache and source metadata |
| `data/week1/` | Prepared splits, tokenizer, arrays, examples, and manifest |
| `reports/` | Weekly updates, experiment results, and recorded checks |
| `artifacts/week2/` | Local diagnostic weights, metrics, and loss history |

Data, the local environment, and temporary document files are excluded from Git.
The source code and scripts recreate the data artifacts.

## Data source

TinyStories is provided by Ronen Eldan and Yuanzhi Li and contains synthetic short
English stories. Its dataset card lists **CDLA-Sharing-1.0**. Each prepared folder
contains a notice describing our changes, the provider, source, and license link.
Keep this attribution and notice with any shared dataset files.

- [Dataset card](https://huggingface.co/datasets/roneneldan/TinyStories)
- [TinyStories paper](https://arxiv.org/abs/2305.07759)
- [Dataset license](https://cdla.dev/sharing-1-0/)
- [Tokenizers documentation](https://huggingface.co/docs/tokenizers/quicktour)
