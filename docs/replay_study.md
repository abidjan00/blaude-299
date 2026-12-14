# Domain adaptation with TinyStories replay

The Week 7 experiment found that a Blaude checkpoint adapted on Python Tutorial
prose predicted technical text better and TinyStories worse. This follow-up asks
whether including some of the original training data during adaptation preserves
story performance, and how much technical improvement it costs.

## Run the experiment

Use the TinyStories data, the prepared Python Tutorial data, and the Week 4
checkpoint from the [Week 7 guide](week_7.md). From the repository root in
PowerShell, start a fresh run.

```powershell
.\.venv\Scripts\python.exe -B -m blaude.replay_study --output artifacts/replay-study-new
```

The defaults train a technical-only control and a 20% TinyStories replay arm
at seeds 299, 300, and 301. Change `--replay-percents` to compare more mixtures,
or use `--seeds 299 --repeats 1` for a shorter pilot. Each run requires a fresh
output folder. Run the command below with your saved report to display the
summary again without loading the models.

```powershell
.\.venv\Scripts\python.exe -B -m blaude.replay_study --replay artifacts/replay-study-new/report.json
```

## Measured results

The initial run saved its report and chart under `artifacts/replay-study/`.
The adapted rows show mean held-out perplexity across seeds 299, 300, and 301.

| Training condition | TinyStories | Python Tutorial |
| --- | ---: | ---: |
| Original checkpoint | 24.49 | 972.91 |
| Python only | 28.05 | 468.52 |
| Python with 20% TinyStories | 26.07 | 485.56 |

Across all three seeds, the 20% mix preserved more story performance and gave
up some technical improvement relative to Python-only training. Relative to
the original checkpoint, the story perplexity increase fell from 14.5% to 6.4%,
while technical perplexity still fell by 50.1%. Every model scored the same
22,921 story targets and 6,907 technical targets. The study measured
next-token prediction on these two corpora.

```powershell
.\.venv\Scripts\python.exe -B -m blaude.replay_study --replay artifacts/replay-study/report.json
```

## Experimental controls

- Every arm starts with the same original weights and tokenizer, a fresh AdamW
  optimizer, and the same learning rate and number of updates. Each update has
  exactly 256 scored targets by default. Over 20 updates that is 5,120 targets
  per arm. At 20% replay, there are 1,024 story targets and 4,096 technical
  targets. A replay ratio is a share of next-token targets.
- The technical stream uses the same seeded order in both arms. Replay
  replaces some of the technical targets, so the control sees more technical
  text. The same number of targets can take different wall time because window
  lengths and padding vary. When a training budget splits a window, the next
  update starts with the remaining segment and fresh positional context.
- Training streams use the train split only. The final checkpoint from every
  arm is evaluated on identical held-out inputs. By default, this means the
  first 16 fixed TinyStories test batches and the full technical test split.
  The data and checkpoint hashes are recorded. Exact normalized test document
  overlap with the other splits is rejected.

## Read the results

- `report.json` records each run's training time, exact target counts, and
  held-out loss, perplexity, evaluation time, and throughput. The summary
  reports the mean and range of perplexity across training seeds.
- `comparison.png` shows the original checkpoint as a dashed line and the
  per-seed results and their means for each replay percentage.
- `seed-*-replay-*.pt` files are final checkpoints. Use them with
  `blaude.generate` and either of the study's shared-tokenizer data directories.

Lower perplexity means the checkpoint predicts the held-out next tokens better.
Compare replay and control within each domain. A lower story score for replay
indicates better retention. Its technical score shows what happened to target
domain performance at the same total budget. This experiment evaluates one
architecture, two corpora, and a small set of training seeds.
