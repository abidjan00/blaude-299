# Week 5 · Improving text generation

Use the trained Transformer to continue different story openings. Start in the
`blaude-299` project folder. Generation uses `artifacts/week4-full/best.pt` and
checks it against the matching `data/week1/tokenizer.json`.

```powershell
.\.venv\Scripts\python.exe -m blaude.generate --checkpoint artifacts/week4-full/best.pt --prompt "Once upon a time, there was a little" --temperature 0.7 --top-k 20 --max-new-tokens 35
```

- `--prompt` sets the opening text. Put the text in quotes if it contains spaces.
- `--temperature` sets how strongly the sampler favors high-scoring tokens.
  Try `0.7` and `1.0` with the same prompt and seed. Lower values favor more
  likely tokens, which can also lead to repetition.
- `--max-new-tokens` caps the number of tokens added to the prompt, from 1 to
  512. Generation can stop earlier when the model predicts the end of a story.
  A token can be a whole word, a word fragment, or a piece of punctuation.
- `--top-k` limits the candidates at each step. `--seed` lets you repeat an
  experiment in the same environment. The default seed is `299`.

## Try one change at a time

1. Run the example, then increase the temperature to `1.0` with everything
   else held fixed. Look for changes in word choice and repetition.
2. Try `--max-new-tokens 15` and compare with the 35-token run. Check where
   each output stops.
3. Change the opening to `One day, a little fox found a red ball.` and check
   whether the continuation stays on topic.

Add `--output artifacts/week5-generation/my-sample.json` to save the prompt,
text, sampling settings, token count, and checkpoint information. Use a new
filename for each saved run. If you are running on another computer, copy
`best.pt` and `tokenizer.json` into the same relative locations in that checkout.

The one-epoch checkpoint can produce readable openings and still drift or repeat
phrases. Record those examples when you describe the results.
