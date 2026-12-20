"use strict";

const get = (id) => document.getElementById(id);
const promptInput = get("prompt");
const temperatureInput = get("temperature");
const generateButton = get("generate");
const inspectButton = get("inspect");
const continuation = get("continuation");
const predictions = get("predictions");
const status = get("request-status");
const examples = [promptInput.defaultValue,
  "When Maya moved to a new neighborhood, she decided to introduce herself to the people next door.",
  "The coffee shop was usually quiet in the morning. Today, a line stretched out the door because",
  "A bicycle is a simple machine that helps people travel short distances. The wheels and gears work together to"];
const number = new Intl.NumberFormat();
const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 });
let exampleIndex = 0;
const chatExamples = [
  "Write a short story about a little fox who finds a red ball.",
  "Why does ice float on water? Explain in two sentences.",
  "Give me three ideas for a rainy afternoon.",
];
let ready = false;
let busy = false;
let details;
let storyModel;
let history = [];
let ended = false;
let attention;
let training = false;
let datasets = [];
const liveBenchmarks = [];

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function request(path, input, onPreview) {
  const payload = input && "prompt" in input ? { ...input, model_id: get("model-select").value } : input;
  const options = input === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  };
  const response = await fetch(path, options);
  if (response.headers.get("Content-Type")?.startsWith("application/x-ndjson")) {
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw new Error("Generation stopped before completion.");
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        const record = JSON.parse(line);
        if (record.error) throw new Error(record.error);
        if ("text" in record) return record;
        if (onPreview) onPreview(record.preview);
        else if (promptInput.value === input.prompt) continuation.textContent = record.preview;
      }
    }
  }
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

function setStatus(message, isError = false) {
  status.textContent = message;
  status.toggleAttribute("data-error", isError);
}

function updateButtons() {
  const disabled = !ready || busy || !promptInput.value.trim();
  inspectButton.disabled = disabled;
  generateButton.disabled = disabled;
  get("story").disabled = disabled || !storyModel;
  get("step").disabled = disabled || ended || history.length >= Number(get("length").value);
  get("attention").disabled = disabled || !details?.heads;
  get("benchmark").disabled = disabled;
  get("model-select").disabled = !ready || busy;
}

function resetSteps() {
  ended = false;
  history = [];
  get("generation-steps").replaceChildren();
  get("generation-steps").hidden = true;
  get("reset-step").hidden = true;
  updateButtons();
}

function clearOutput() {
  resetSteps();
  get("attention-view").hidden = true;
  get("prediction-context").textContent = "";
  predictions.hidden = true;
  get("token-details").hidden = true;
  get("prediction-placeholder").hidden = false;
  get("inspect-metrics").textContent = "";
  get("generation-metrics").textContent = "";
  continuation.replaceChildren(element("span", "Your generated text will appear here.", "placeholder"));
  setStatus("");
  updateButtons();
}

function showPredictions(tokens, context) {
  predictions.replaceChildren(...tokens.map((token) => {
    const row = element("li");
    const value = percent.format(token.probability);
    const bar = element("meter");
    bar.min = 0;
    bar.max = 1;
    bar.value = token.probability;
    bar.setAttribute("aria-label", `${token.label} probability`);
    row.append(element("code", token.label), element("span", value), bar);
    return row;
  }));
  get("prediction-placeholder").hidden = true;
  predictions.hidden = false;
  get("prediction-context").textContent = context;
}

function showInspection(result) {
  showPredictions(result.next_tokens, "After the prompt");
  get("tokens").replaceChildren(...result.tokens.map((token) => {
    const item = element("li", token.label);
    item.append(element("small", `#${token.id}`));
    return item;
  }));
  get("token-count").textContent = `${result.context_tokens} of ${result.tokens.length} in context`;
  get("inspect-metrics").textContent = `${result.latency_ms.toFixed(1)} ms`;
  get("token-details").hidden = false;
}

function showContinuation(result, prompt) {
  if (result.text.startsWith(prompt)) {
    const ending = result.text.slice(prompt.length);
    continuation.replaceChildren(element("span", prompt, "prompt-prefix"));
    continuation.append(ending || element("span", "\nThe model ended the passage here.", "placeholder"));
  } else {
    continuation.textContent = result.text;
  }
  get("generation-metrics").textContent = `${result.new_tokens} tokens · ${Math.round(result.latency_ms)} ms`;
}

function storyText(opening, answer) {
  const text = answer.trim();
  if (text.toLowerCase().startsWith(opening.toLowerCase())) return opening + text.slice(opening.length);
  if (opening.toLowerCase().startsWith(text.toLowerCase())) return opening;
  return opening + " " + text;
}

async function continueStory() {
  if (busy || !ready || !storyModel || !get("prompt-form").reportValidity()) return;
  const original = promptInput.value;
  const opening = original.trim();
  if (!opening) return;
  const prompt = 'Write a short, realistic paragraph starting with the exact sentence below. Keep the same narrator and tense. Describe how the narrator solves the problem, step by step, with a clear ending. Use simple language. Output only the paragraph.\n\n' + opening;
  if (prompt.length > 1000) {
    setStatus("Shorten the opening to leave room for the story instructions.", true);
    return;
  }
  busy = true;
  clearOutput();
  updateButtons();
  try {
    if (get("model-select").value !== storyModel || !details.chat) {
      setStatus("Loading SmolLM2 Instruct…");
      const model = await request("/api/model", { id: storyModel });
      const current = promptInput.value;
      renderModel(model);
      promptInput.value = current;
      get("model-select").value = storyModel;
    }
    if (promptInput.value !== original) return;
    setStatus("Continuing your story…");
    const result = await request("/api/generate", {
      prompt, stream: true, temperature: Number(temperatureInput.value),
      seed: Number(get("seed").value), max_new_tokens: Number(get("length").value),
    }, (preview) => {
      if (promptInput.value === original) continuation.textContent = storyText(opening, preview);
    });
    if (promptInput.value === original) {
      showContinuation({ ...result, text: storyText(opening, result.text) }, opening);
    }
    setStatus("");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    busy = false;
    updateButtons();
  }
}

async function run(action) {
  if (busy || !ready || !promptInput.reportValidity() || !promptInput.value.trim()) return;
  const prompt = promptInput.value;
  busy = true;
  updateButtons();
  setStatus(action === "generate" ? "Generating…" : "Inspecting…");
  try {
    if (action === "generate") resetSteps();
    const inspection = await request("/api/inspect", { prompt });
    if (promptInput.value === prompt) showInspection(inspection);
    if (action === "generate" && promptInput.value === prompt) {
      const completion = await request("/api/generate", {
        stream: true,
        prompt, temperature: Number(temperatureInput.value), max_new_tokens: Number(get("length").value),
        seed: Number(get("seed").value),
      });
      if (promptInput.value === prompt) showContinuation(completion, prompt);
    }
    setStatus("");
  } catch (error) {
    if (promptInput.value === prompt) setStatus(error.message || "The local request failed.", true);
  } finally {
    busy = false;
    updateButtons();
  }
}

function renderModel(model) {
    if (Boolean(details?.chat) !== Boolean(model.chat)) {
      const previous = details?.chat ? chatExamples : examples;
      if (previous.includes(promptInput.value)) {
        exampleIndex = 0;
        promptInput.value = (model.chat ? chatExamples : examples)[0];
      }
      temperatureInput.value = model.chat ? "0.2" : "0.7";
      get("temperature-value").value = temperatureInput.value;
    }
    details = model;
    get("dataset-name").textContent = details.dataset;
    get("dataset-source").textContent = details.collection ? `${details.collection} · passages by split` : "Passages by split";
    const labels = { train: "Train", validation: "Validation", test: "Test" };
    get("dataset-splits").replaceChildren();
    for (const [name, split] of Object.entries(details.splits)) {
      const column = document.createElement("div");
      column.append(element("dt", labels[name] || name), element("dd", number.format(split.passages)));
      if (split.groups) column.title = `${number.format(split.groups)} source groups`;
      get("dataset-splits").append(column);
    }
    get("model-name").textContent = `Active model: ${details.model}${details.pretrained ? " (pretrained)" : ""}`;
    get("model-spec").textContent = details.heads
      ? `${number.format(details.parameters)} parameters · ${number.format(details.context_length)}-token context`
      : "One-token context · frequency-based Bigram";
    options(get("attention-layer"), Array.from({ length: details.layers }, (_, i) => ({ id: i, label: `Layer ${i + 1}` })), 0);
    options(get("attention-head"), Array.from({ length: details.heads }, (_, i) => ({ id: i, label: `Head ${i + 1}` })), 0);
    get("attention-status").textContent = details.heads ? "View where each prompt token attends in the active Transformer." : "The Bigram uses one prior token and has no attention layers.";
}

function options(select, values, selected, placeholder) {
  const entries = values.map((value) => new Option(value.label, value.id));
  if (placeholder) entries.unshift(new Option(placeholder, ""));
  select.replaceChildren(...entries);
  if (entries.some((option) => option.value === String(selected))) select.value = selected;
}

async function refreshLibrary() {
  const library = await request("/api/library");
  options(get("model-select"), library.models, library.active);
  storyModel = library.models.find((model) => model.label.startsWith("SmolLM2-360M Instruct"))?.id;
  get("story").hidden = get("story-hint").hidden = !storyModel;
  updateButtons();
  datasets = library.datasets;
  options(get("train-dataset"), datasets, get("train-dataset").value || "stories");
  showDataset();
  const jobs = library.jobs.map((job) => ({ id: job.id, label: `${job.architecture} · ${job.status} · ${job.id}` }));
  options(get("run-select"), jobs, get("run-select").value, "Choose a run");
  training = library.jobs.some((job) => job.status === "running");
  get("train-submit").disabled = training || !library.datasets.length;
  return library;
}

function showDataset() {
  const dataset = datasets.find((row) => row.id === get("train-dataset").value);
  get("train-dataset-details").textContent = dataset ? `${number.format(dataset.vocabulary)} vocabulary · ${Object.entries(dataset.splits).map(([name, count]) => `${number.format(count)} ${name} passages`).join(" · ")}` : "";
}

async function selectModel(id) {
  if (busy) return;
  busy = true;
  updateButtons();
  get("model-status").textContent = "Loading checkpoint…";
  try {
    renderModel(await request("/api/model", { id }));
    get("model-select").value = id;
    clearOutput();
    get("model-status").textContent = "";
  } catch (error) {
    get("model-status").textContent = error.message;
    await refreshLibrary();
  } finally {
    busy = false;
    updateButtons();
  }
}

async function nextToken() {
  if (busy || get("step").disabled || !get("prompt-form").reportValidity()) return;
  const prompt = promptInput.value;
  const previous = history;
  busy = true;
  updateButtons();
  try {
    const result = await request("/api/step", { prompt, history: previous,
      temperature: Number(temperatureInput.value), seed: Number(get("seed").value) });
    if (history !== previous) return;
    ended = result.stopped;
    if (!ended) history.push(result.token.id);
    showPredictions(result.next_tokens, `Candidates before step ${get("generation-steps").children.length + 1}`);
    const item = element("li", `${result.token.label} · ${percent.format(result.token.probability)}`);
    item.title = `Token ID ${result.token.id}. Probability after temperature and top-k sampling.`;
    get("generation-steps").append(item);
    get("generation-steps").hidden = false;
    get("reset-step").hidden = false;
    showContinuation(result, prompt);
    get("inspect-metrics").textContent = "";
    get("generation-metrics").textContent = `${result.new_tokens} tokens · last step ${Math.round(result.latency_ms)} ms`;
    setStatus(ended ? "The model reached the end of the passage." : "");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    busy = false;
    updateButtons();
  }
}

function showQuery(index) {
  const keys = attention.weights[index].map((weight, key) => ({ weight, key }));
  keys.sort((a, b) => b.weight - a.weight);
  get("attention-detail").textContent = `Query ${index + 1} ${attention.labels[index]} · ` + keys.slice(0, Math.min(index + 1, 4))
    .map(({ key, weight }) => `${key + 1} ${attention.labels[key]} ${percent.format(weight)}`).join(" · ");
}

function showAttention(result) {
  attention = result;
  get("attention-view").hidden = false;
  get("attention-status").textContent = `Computed on the last ${result.labels.length} of ${result.prompt_tokens} prompt tokens. Rows are queries, columns are keys. Darker cells mean more attention weight.`;
  const canvas = get("attention-plot");
  const ctx = canvas.getContext("2d");
  const padding = 46;
  const size = (canvas.width - padding - 8) / result.labels.length;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = "14px system-ui";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  result.weights.forEach((weights, row) => {
    weights.forEach((weight, column) => {
      ctx.fillStyle = column > row ? "#e9eee9" : `rgb(${244 - 211 * weight}, ${249 - 164 * weight}, ${242 - 187 * weight})`;
      ctx.fillRect(padding + column * size, padding + row * size, size - 1, size - 1);
    });
    ctx.fillStyle = "#263e30";
    ctx.fillText(String(row + 1), padding + (row + .5) * size, 30);
    ctx.fillText(String(row + 1), 27, padding + (row + .5) * size);
  });
  const rows = result.labels.map((token, index) => ({ id: index, label: `${index + 1} ${token}` }));
  options(get("attention-query"), rows, rows.length - 1);
  showQuery(rows.length - 1);
}

async function inspectAttention() {
  const prompt = promptInput.value;
  const layer = Number(get("attention-layer").value);
  const head = Number(get("attention-head").value);
  busy = true;
  updateButtons();
  get("attention-status").textContent = "Measuring attention…";
  try {
    const result = await request("/api/attention", { prompt, layer, head });
    if (promptInput.value === prompt) showAttention(result);
  } catch (error) {
    get("attention-status").textContent = error.message;
  } finally {
    busy = false;
    updateButtons();
  }
}

function table(headers, rows) {
  const result = element("table");
  const head = result.createTHead().insertRow();
  headers.forEach((label) => { const cell = element("th", label); cell.scope = "col"; head.append(cell); });
  const body = result.createTBody();
  rows.forEach((values) => {
    const row = body.insertRow();
    values.forEach((value) => row.append(element("td", String(value))));
  });
  return result;
}

function showJob(job) {
  const latest = job.history.at(-1);
  const losses = job.history.map((row) => [row.step, row.train_loss ? Number(row.train_loss).toFixed(3) : "–",
    Number(row.validation_loss).toFixed(3), Number(row.validation_perplexity).toFixed(2)]);
  if (job.validation) losses.push([1, "–", job.validation.loss.toFixed(3), job.validation.perplexity.toFixed(2)]);
  get("train-history").replaceChildren(table(["Update", "Train loss", "Validation loss", "Validation PPL"], losses));
  get("train-history").hidden = !losses.length;
  get("train-status").textContent = `${job.architecture} · ${job.status}${latest ? ` · update ${latest.step} of ${job.steps}` : ""}`;
  get("train-log-text").textContent = job.message;
  get("train-log").hidden = !job.message;
  get("load-run").hidden = job.status !== "complete";
}

async function pollJob(id) {
  try {
    const job = await request("/api/job", { id });
    if (get("run-select").value === id) showJob(job);
    if (job.status === "running") window.setTimeout(() => pollJob(id), 1000);
    else await refreshLibrary();
  } catch (error) {
    get("train-status").textContent = error.message;
  }
}

async function importDataset(event) {
  event.preventDefault();
  const file = get("import-file").files[0];
  const status = get("import-status");
  get("import-submit").disabled = true;
  status.textContent = "Preparing dataset…";
  try {
    if (file.size > 2 * 1024 * 1024) throw new Error("Choose a dataset file no larger than 2 MiB.");
    const content = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
    const result = await request("/api/import", { name: get("import-name").value, filename: file.name, content });
    await refreshLibrary();
    get("train-dataset").value = result.id;
    showDataset();
    status.textContent = `${result.label} is ready for training.`;
  } catch (error) {
    status.textContent = error.message;
  } finally {
    get("import-submit").disabled = false;
  }
}

async function train(event) {
  event.preventDefault();
  get("train-submit").disabled = true;
  get("train-status").textContent = "Starting training…";
  try {
    const job = await request("/api/train", { dataset: get("train-dataset").value, architecture: get("train-architecture").value,
      preset: get("train-preset").value, steps: Number(get("train-steps").value), batch_size: Number(get("train-batch").value),
      learning_rate: Number(get("train-rate").value) });
    await refreshLibrary();
    get("run-select").value = job.id;
    showJob(job);
    await pollJob(job.id);
  } catch (error) {
    get("train-status").textContent = error.message;
    get("train-submit").disabled = training;
  }
}

async function benchmark() {
  if (!get("bench-length").reportValidity() || !get("prompt-form").reportValidity()) return;
  const prompt = promptInput.value;
  const model = get("model-select").selectedOptions[0]?.text || details.model;
  busy = true;
  updateButtons();
  get("bench-status").textContent = "Running one warm-up, three timed forwards, and one continuation…";
  try {
    const length = Number(get("bench-length").value);
    const temperature = Number(temperatureInput.value);
    const seed = Number(get("seed").value);
    const result = await request("/api/benchmark", { prompt, temperature, seed, max_new_tokens: length });
    liveBenchmarks.push([model, prompt, `${length} max · ${temperature} temp · ${seed} seed`, result.context_tokens,
      result.forward_ms.toFixed(1), result.generation_ms.toFixed(1), result.new_tokens,
      result.tokens_per_second.toFixed(1), result.threads]);
    get("live-benchmarks").replaceChildren(table(["Checkpoint", "Prompt", "Settings", "Context", "Forward ms", "Generation ms", "Tokens", "Tokens/s", "Threads"], liveBenchmarks));
    get("live-benchmarks").hidden = false;
    get("bench-status").textContent = "Forward latency is a median. Continuation timing excludes loading the model.";
  } catch (error) {
    get("bench-status").textContent = error.message;
  } finally {
    busy = false;
    updateButtons();
  }
}

async function showReports() {
  const root = get("saved-reports");
  const reports = await request("/api/reports");
  if (reports.adaptation) {
    const rows = Object.entries(reports.adaptation.matrix).flatMap(([domain, models]) => Object.entries(models)
      .map(([model, score]) => [domain, model, score.loss.toFixed(3), score.perplexity.toFixed(2), number.format(score.tokens), score.evaluation_seconds.toFixed(2), score.targets_per_second.toFixed(0)]));
    const card = element("section", undefined, "card");
    const wrapper = element("div", undefined, "table-scroll");
    wrapper.append(table(["Held-out text", "Checkpoint", "Loss", "PPL", "Targets", "Seconds", "Targets/s"], rows));
    card.append(element("h3", "Domain adaptation"), wrapper);
    root.append(card);
  }
  if (reports.replay) {
    const rows = reports.replay.summary.map((row) => [`${row.story_replay_percent}%`, row.test_perplexity.TinyStories.mean.toFixed(2), row.test_perplexity["Technical text"].mean.toFixed(2), row.mean_training_seconds.toFixed(2)]);
    const card = element("section", undefined, "card");
    const wrapper = element("div", undefined, "table-scroll");
    wrapper.append(table(["TinyStories replay", "TinyStories PPL", "Python PPL", "Train seconds"], rows));
    card.append(element("h3", "Replay study · means across seeds"), wrapper);
    root.append(card);
  }
  if (!root.children.length) root.append(element("p", "Saved adaptation and replay reports will appear here when available.", "muted small"));
}

async function start() {
  try {
    renderModel(await request("/api/studio"));
    const library = await refreshLibrary();
    get("server-status").dataset.status = "ready";
    get("server-label").textContent = "Local CPU";
    ready = true;
    updateButtons();
    library.jobs.filter((job) => job.status === "running").forEach((job) => pollJob(job.id));
    showReports().catch((error) => { get("saved-reports").textContent = error.message; });
    await run("inspect");
  } catch (error) {
    get("server-status").dataset.status = "error";
    get("server-label").textContent = "Disconnected";
    get("dataset-name").textContent = "Dataset unavailable";
    setStatus(error.message || "The local Studio is unavailable.", true);
  }
}

get("example").addEventListener("click", () => {
  const choices = details?.chat ? chatExamples : examples;
  exampleIndex = (exampleIndex + 1) % choices.length;
  promptInput.value = choices[exampleIndex];
  clearOutput();
  promptInput.focus();
});
get("prompt-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run("generate");
});
inspectButton.addEventListener("click", () => run("inspect"));
get("story").addEventListener("click", continueStory);
promptInput.addEventListener("input", clearOutput);
temperatureInput.addEventListener("input", () => { get("temperature-value").value = temperatureInput.value; clearOutput(); });
get("seed").addEventListener("input", clearOutput);
get("length").addEventListener("input", updateButtons);
get("step").addEventListener("click", nextToken);
get("reset-step").addEventListener("click", clearOutput);
get("attention").addEventListener("click", inspectAttention);
get("attention-query").addEventListener("change", (event) => showQuery(Number(event.target.value)));
get("model-select").addEventListener("change", (event) => selectModel(event.target.value));
get("train-dataset").addEventListener("change", showDataset);
get("import-form").addEventListener("submit", importDataset);
get("train-form").addEventListener("submit", train);
get("train-architecture").addEventListener("change", (event) => { get("transformer-options").hidden = event.target.value === "bigram"; });
get("run-select").addEventListener("change", (event) => {
  if (event.target.value) request("/api/job", { id: event.target.value }).then(showJob).catch((error) => { get("train-status").textContent = error.message; });
});
get("load-run").addEventListener("click", () => selectModel(get("run-select").value));
get("benchmark").addEventListener("click", benchmark);
start();
