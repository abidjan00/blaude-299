# Week 6 model comparison

Enter one story opening and read the Bigram and Transformer continuations
side by side. Both use the same tokenizer, temperature, top-k, token limit,
and seed. The Bigram scores what can follow the most recent token from counts
in the training stories. The Transformer scores each token using the saved
weights and up to 256 preceding tokens with the full model.

## Run a comparison

Run this from the project folder with the Week 3 Python environment active.
The example uses the Week 4 `best.pt` checkpoint and `data/week1/`. The data
folder must contain its matching `tokenizer.json`, `train.tokens.npy`, and
`train.offsets.npy`. Use `--data` to point to a different prepared directory.
The command verifies the files against the checkpoint and fits the Bigram
from the training split each time. It needs only these three data files.

```powershell
python -m blaude.compare --checkpoint artifacts/week4-full/best.pt `
  --prompt "Once upon a time, there was a little" `
  --temperature 0.7 --top-k 20 --max-new-tokens 35 --seed 299
```

Use a terminal at least 64 columns wide for the two-column view. Narrower
terminals show the stories in order. Add
`--output artifacts/week6-comparison/my-comparison.json` with a new filename
to keep both full texts, token IDs, stopping reasons, settings, and the
checkpoint fingerprint in JSON.

## Explain what you see

With the original Week 4 checkpoint and the settings above, both models
introduced a girl. The Bigram moved from `Lily's mom` to `he got a beautiful
song` and predicted the end of the story after 21 tokens. The Transformer
introduced Lily, described her playing in the park, and hit the 35-token
limit mid-sentence. The token count includes the end token when sampled.

Try `One day, a little fox found a red ball.` with the same settings and save
it as `fox.json`. In this run, the Bigram immediately sampled the end token.
The Transformer added `He was very happy.` and then drifted to `He wanted to
be a big tree.` Repeat with several openings to see which patterns recur.
