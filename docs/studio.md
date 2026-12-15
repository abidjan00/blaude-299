# Blaude Studio

The Studio combines the course model, its tokenizer, local training, and the
Week 7 experiments in one browser interface. The TinyStories Transformer is the
startup model. Models run on the CPU, and the server listens on this computer.

## Start and demonstrate the Studio

From the repository root in PowerShell, with the prepared TinyStories files and
the Week 4 checkpoint in place:

```powershell
.\.venv\Scripts\python.exe -B -m blaude.studio
```

Open [Blaude Studio](http://127.0.0.1:8765/). If setting up a fresh Python
environment, install the Studio and development extras with
`.\.venv\Scripts\python.exe -m pip install -e '.[studio,dev]'`. The
[Week 4 guide](week_4.md) covers recreating the startup checkpoint.

1. Use **Inspect prompt** to see the prompt pieces, vocabulary IDs, and five
   most likely next tokens. `␣` marks a space included in a token.
2. Use **Next token** to sample one token at a time. Its percentage is the
   probability after temperature and top-k sampling. The side panel shows the
   model's unscaled candidate probabilities *before* each choice. **Generate**
   runs a full continuation with the active model's generation settings.
3. Pick a layer and head and use **Show attention**. A row is a token asking
   for information and a column is a token it can attend to. Future columns are
   masked. The heatmap runs on the last 24 prompt tokens at most, and the query
   selector lists their strongest attention weights. These weights show how a
   head distributes attention and do not establish why the model chose a word.
4. Use **Measure CPU latency** to time one prompt forward pass and one
   continuation. Switch checkpoints in the library, keep the prompt and
   settings fixed, and measure again. Read the saved evaluation tables below
   alongside the live timing results.

The model library includes available course checkpoints. An installed
SmolLM2-360M model can be selected there, or started directly with
`--pretrained artifacts/smollm2-360m`. A pretrained model uses its own
tokenizer. The Bigram uses one prior token, so it has no attention layers.

## Import a dataset and train

Upload UTF-8 plain text with blank lines between passages, or JSONL with a
`text` field on each line. For a preassigned split, include `group` and
`split` (`train`, `validation`, or `test`) on every row, and keep whole source
groups together. Ungrouped input needs at least 20 retained unique passages.
Uploads are limited to 2 MiB. Cleaning deduplicates passages before splitting.
The new byte-level BPE tokenizer is fit on the training split only. Imported
datasets are saved in `data/studio-imports/`.

Select a prepared dataset and choose a count-based **Bigram** or a **Transformer**.
The Transformer offers the existing small and full architecture presets, with
configurable updates, batch size, and learning rate. The Bigram fits in one pass
over the training data. The progress table displays measured train and
validation loss as the run produces them. Studio validation uses up to eight
fixed batches. Use the held-out scripts for a full controlled experiment.

The browser starts a separate local process and saves results under
`artifacts/studio-training/`. After a run completes, choose **Load this
checkpoint** to use it in the playground. The model library lists completed
runs on later sessions. Existing datasets and checkpoints remain available.

## Benchmark protocol

- **Live CPU timing** uses one warm-up, reports the median of three next-token
  forwards, and measures one full continuation. It shows the number of tokens
  generated and tokens per second. Checkpoint loading is outside those timings.
  Model size, actual token count, and early stopping can change the result.
- **Domain adaptation** compares the original and Python-adapted checkpoints
  on identical held-out inputs per domain. Technical perplexity fell from
  972.91 to 445.00 and TinyStories perplexity rose from 24.49 to 28.16.
  See the [adaptation guide](week_7.md) for the exact commands and counts.
- **Replay** compares technical-only adaptation with a 20% TinyStories mix at
  equal target budgets over three seeds. Replay improved mean story retention
  with a modest reduction in technical improvement.
  See the [replay study](replay_study.md) for the measured results and controls.

The dashboard reads these saved research reports when present. Run the guides'
evaluation commands to recreate the reports, and choose a fresh output folder
for each new experiment.

### Recorded browser demonstration

The timing check used the prompt `Once upon a time, a little fox found`, seed
299, temperature 0.7, a 16-token limit, and four CPU threads. Each checkpoint
saw the same nine prompt tokens and generated 16 tokens.

| Checkpoint | Median forward (ms) | Continuation (ms) | Tokens/s |
| --- | ---: | ---: | ---: |
| Original TinyStories Transformer | 26.17 | 405.79 | 39.43 |
| Python-adapted Transformer | 14.52 | 266.34 | 60.07 |

The raw measurements are in `artifacts/studio-completion/inference-timing.json`.
The models have the same architecture. The timed forward samples varied within
this short run, and each continuation was timed once, so further repeated runs
would be needed to establish a speed difference.

The browser check imported a 24-passage verification file, trained a two-update
Transformer and a Bigram, and loaded both results from the library. These runs
verified the application workflow. The quality comparisons above come from the
separate course experiments and their held-out data.
