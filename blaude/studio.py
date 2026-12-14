"""Serve the Blaude Studio on this computer using a local CPU checkpoint."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from time import perf_counter

import torch
from tokenizers import Tokenizer

from .data import DELIMITER, SPECIAL_TOKENS, file_hash
from .generate import generate, load_model


ASSET_DIR = Path(__file__).with_name("studio_assets")
STATIC_ROUTES = {"/": ("index.html", "text/html"), "/studio.css": ("studio.css", "text/css"),
                 "/studio.js": ("studio.js", "text/javascript")}
MAX_REQUEST = 8192
MAX_NEW_TOKENS = 256


class Studio:
    def __init__(self, data, checkpoint, pretrained):
        self.lock = Lock()
        manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
        self.pretrained = checkpoint is None
        if self.pretrained:
            from transformers import AutoModelForCausalLM

            self.tokenizer = Tokenizer.from_file(str(pretrained / "tokenizer.json"))
            self.model = AutoModelForCausalLM.from_pretrained(
                pretrained, local_files_only=True, use_safetensors=True, dtype=torch.float32,
            ).eval()
            eos = self.model.generation_config.eos_token_id
            self.eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
            if not self.eos_ids:
                raise ValueError("The pretrained model is missing an end-of-text token")
            self.special_ids = {i for i, token in self.tokenizer.get_added_tokens_decoder().items() if token.special}
            self.special_ids.update(self.eos_ids)
            self.context_length = self.model.config.max_position_embeddings
            model_name = "SmolLM2-360M" if pretrained.name == "smollm2-360m" else pretrained.name
            checkpoint_step = None
        else:
            self.model, self.tokenizer, state = load_model(checkpoint, data)
            for filename, digest in state["settings"]["source_data_sha256"].items():
                if manifest["files"].get(filename) != digest or file_hash(data / filename) != digest:
                    raise ValueError(f"Checkpoint training data does not match {filename}")
            self.special_ids = {self.tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
            self.eos_ids = {self.tokenizer.token_to_id(DELIMITER)}
            self.context_length = self.model.config.context_length
            model_name, checkpoint_step = "Blaude Transformer", state["step"]

        self.details = {
            "dataset": manifest.get("domain", "TinyStories"),
            "collection": manifest.get("source", {}).get("collection", ""),
            "splits": {name: {"passages": split["stories"], "tokens": split["tokens_including_eos"],
                              "groups": len(split.get("source_groups", []))} for name, split in manifest["splits"].items()},
            "model": model_name, "pretrained": self.pretrained, "checkpoint_step": checkpoint_step,
            "parameters": sum(parameter.numel() for parameter in self.model.parameters()),
            "context_length": self.context_length, "vocabulary": self.tokenizer.get_vocab_size(),
        }

    def token_label(self, token_id):
        if token_id in self.eos_ids:
            return "End of passage"
        decoded = self.tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in decoded:
            return self.tokenizer.id_to_token(token_id)
        return decoded.replace(" ", "␣").replace("\n", "↵").replace("\r", "␍").replace("\t", "⇥")

    def encode_prompt(self, prompt):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids or self.special_ids.intersection(ids):
            raise ValueError("Enter ordinary prompt text without reserved tokens.")
        return ids

    def inspect(self, prompt):
        ids = self.encode_prompt(prompt)
        context = ids[-self.context_length:]
        with self.lock, torch.inference_mode():
            started = perf_counter()
            inputs = torch.tensor([context], dtype=torch.long)
            logits = self.model(inputs)["logits"][0, -1]
            blocked = sorted(self.special_ids - self.eos_ids)
            logits[blocked] = -torch.inf
            probabilities = logits.softmax(dim=-1)
            values, indices = torch.topk(probabilities, min(5, len(probabilities) - len(blocked)))
            latency = (perf_counter() - started) * 1000
        return {
            "tokens": [{"id": i, "label": self.token_label(i)} for i in ids],
            "next_tokens": [{"id": i, "label": self.token_label(i), "probability": p}
                            for i, p in zip(indices.tolist(), values.tolist())],
            "context_tokens": len(context), "latency_ms": latency,
        }

    def complete(self, prompt, temperature, max_new_tokens, seed):
        with self.lock:
            started = perf_counter()
            if self.pretrained:
                result = self.complete_pretrained(prompt, temperature, max_new_tokens, seed)
            else:
                result = generate(self.model, self.tokenizer, prompt, max_new_tokens, seed,
                                  temperature=temperature, top_k=40)
            return {"text": result["text"], "new_tokens": result["new_tokens"], "latency_ms": (perf_counter() - started) * 1000}

    def complete_pretrained(self, prompt, temperature, max_new_tokens, seed):
        ids = self.encode_prompt(prompt)
        if len(ids) + max_new_tokens > self.context_length:
            raise ValueError("The prompt and continuation exceed the model's context window.")
        inputs = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            output = self.model.generate(
                inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=max_new_tokens,
                min_new_tokens=100 if max_new_tokens >= 100 else 0, do_sample=True, temperature=temperature,
                top_p=0.92, top_k=40, repetition_penalty=1.1, no_repeat_ngram_size=5,
                suppress_tokens=sorted(self.special_ids - self.eos_ids), pad_token_id=min(self.eos_ids),
                use_cache=True,
            )[0].tolist()
        new_ids = output[len(ids):]
        if new_ids and new_ids[-1] in self.eos_ids:
            new_ids.pop()
        return {"text": self.tokenizer.decode(ids + new_ids), "new_tokens": len(new_ids)}


class StudioHandler(BaseHTTPRequestHandler):
    def send_content(self, code, content, content_type):
        self.send_response(code)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, code, data):
        self.send_content(code, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                          "application/json")

    def local_host(self):
        host = self.headers.get("Host", "").partition(":")[0].lower()
        if host not in {"127.0.0.1", "localhost"}:
            self.send_json(403, {"error": "Open the Studio from its local address."})
            return False
        return True

    def do_GET(self):
        if not self.local_host():
            return
        if self.path == "/api/studio":
            self.send_json(200, self.server.studio.details)
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        elif self.path in STATIC_ROUTES:
            name, content_type = STATIC_ROUTES[self.path]
            self.send_content(200, (ASSET_DIR / name).read_bytes(), content_type)
        else:
            self.send_json(404, {"error": "Page not found."})

    def do_POST(self):
        if not self.local_host():
            return
        if self.path not in {"/api/inspect", "/api/generate"}:
            self.send_json(404, {"error": "Page not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Send the input as JSON."})
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_REQUEST:
                raise ValueError("Input is empty or too large.")
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            prompt = data.get("prompt") if isinstance(data, dict) else None
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1000:
                raise ValueError("Enter a prompt with 1 to 1,000 characters.")
            prompt.encode("utf-8")
            if self.path == "/api/inspect":
                result = self.server.studio.inspect(prompt)
            else:
                temperature = data.get("temperature", 0.7)
                length, seed = data.get("max_new_tokens", 128), data.get("seed", 299)
                if type(temperature) not in (int, float) or not 0.2 <= temperature <= 1.5:
                    raise ValueError("Temperature must be between 0.2 and 1.5.")
                if type(length) is not int or not 1 <= length <= MAX_NEW_TOKENS:
                    raise ValueError(f"Choose 1 to {MAX_NEW_TOKENS} new tokens.")
                if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
                    raise ValueError("Choose a seed from 0 to 4,294,967,295.")
                result = self.server.studio.complete(prompt, temperature, length, seed)
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
        except RuntimeError as error:
            self.log_error("Inference failed: %s", error)
            self.send_json(500, {"error": "The local model could not complete this request."})
        else:
            self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/wikitext-2"))
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--checkpoint", type=Path, help="Blaude checkpoint trained on the selected dataset")
    model.add_argument("--pretrained", type=Path, default=Path("artifacts/smollm2-360m"),
                       help="folder containing a local pretrained model and tokenizer")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.threads < 1:
        parser.error("Use a port between 1 and 65535 and at least one thread")
    try:
        torch.set_num_threads(args.threads)
        studio = Studio(args.data, args.checkpoint, args.pretrained)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), StudioHandler)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    with server:
        server.studio = studio
        print(f"Blaude Studio is running at http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
