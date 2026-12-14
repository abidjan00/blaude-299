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
  "A bicycle is a simple machine that helps people travel short distances. The wheels and gears work together to"];
const number = new Intl.NumberFormat();
let exampleIndex = 0;
let ready = false;
let busy = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function request(path, input) {
  const options = input === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(input),
  };
  const response = await fetch(path, options);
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
}

function clearOutput() {
  predictions.hidden = true;
  get("token-details").hidden = true;
  get("prediction-placeholder").hidden = false;
  get("inspect-metrics").textContent = "";
  get("generation-metrics").textContent = "";
  continuation.replaceChildren(element("span", "Your generated text will appear here.", "placeholder"));
  setStatus("");
  updateButtons();
}

function showInspection(result) {
  predictions.replaceChildren(...result.next_tokens.map((token) => {
    const row = element("li");
    const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 });
    const value = percent.format(token.probability);
    const bar = element("meter");
    bar.min = 0;
    bar.max = 1;
    bar.value = token.probability;
    bar.setAttribute("aria-label", `${token.label} probability`);
    row.append(element("code", token.label), element("span", value), bar);
    return row;
  }));
  get("tokens").replaceChildren(...result.tokens.map((token) => {
    const item = element("li", token.label);
    item.append(element("small", `#${token.id}`));
    return item;
  }));
  get("token-count").textContent = `${result.context_tokens} of ${result.tokens.length} in context`;
  get("inspect-metrics").textContent = `${result.latency_ms.toFixed(1)} ms`;
  get("prediction-placeholder").hidden = true;
  predictions.hidden = false;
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

async function run(action) {
  if (busy || !ready || !promptInput.reportValidity() || !promptInput.value.trim()) return;
  const prompt = promptInput.value;
  busy = true;
  updateButtons();
  setStatus(action === "generate" ? "Generating…" : "Inspecting…");
  try {
    const inspection = await request("/api/inspect", { prompt });
    if (promptInput.value === prompt) showInspection(inspection);
    if (action === "generate" && promptInput.value === prompt) {
      const completion = await request("/api/generate", {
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

async function start() {
  try {
    const details = await request("/api/studio");
    get("dataset-name").textContent = details.dataset;
    get("dataset-source").textContent = details.collection ? `${details.collection} · passages by split` : "Passages by split";
    const labels = { train: "Train", validation: "Validation", test: "Test" };
    for (const [name, split] of Object.entries(details.splits)) {
      const column = document.createElement("div");
      column.append(element("dt", labels[name] || name), element("dd", number.format(split.passages)));
      if (split.groups) column.title = `${number.format(split.groups)} source groups`;
      get("dataset-splits").append(column);
    }
    get("model-name").textContent = `Active model: ${details.model}${details.pretrained ? " (pretrained)" : ""}`;
    get("model-spec").textContent = `${number.format(details.parameters)} parameters · ${number.format(details.context_length)}-token context`;
    get("server-status").dataset.status = "ready";
    get("server-label").textContent = "Local CPU";
    ready = true;
    updateButtons();
    await run("inspect");
  } catch (error) {
    get("server-status").dataset.status = "error";
    get("server-label").textContent = "Disconnected";
    get("dataset-name").textContent = "Dataset unavailable";
    setStatus(error.message || "The local Studio is unavailable.", true);
  }
}

get("example").addEventListener("click", () => {
  exampleIndex = (exampleIndex + 1) % examples.length;
  promptInput.value = examples[exampleIndex];
  clearOutput();
  promptInput.focus();
});
get("prompt-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run("generate");
});
inspectButton.addEventListener("click", () => run("inspect"));
promptInput.addEventListener("input", clearOutput);
temperatureInput.addEventListener("input", () => { get("temperature-value").value = temperatureInput.value; });
start();
