"""Local datasets, registered checkpoints, and isolated Studio training jobs."""

import csv
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

from .data import write_json, write_jsonl
from .ingest import ingest


DATASETS = {"stories": ("TinyStories", "data/week1"), "python": ("Python Tutorial", "data/week7-python"),
            "wikitext": ("WikiText-2", "data/wikitext-2"), "shakespeare": ("Shakespeare", "data/shakespeare")}
CHECKPOINTS = {
    "stories": ("TinyStories · original Transformer", "stories", "artifacts/week4-full/best.pt"),
    "python": ("Python Tutorial · adapted Transformer", "python", "artifacts/week7-adapted-20/best.pt"),
    "replay": ("Python Tutorial · 20% story replay", "python", "artifacts/replay-study/seed-299-replay-20.pt"),
    "shakespeare": ("Shakespeare · Transformer", "shakespeare", "artifacts/shakespeare-studio/best.pt"),
}
REPORTS = {"adaptation": "artifacts/week7-showcase/report.json", "replay": "artifacts/replay-study/report.json"}
UPLOAD_LIMIT = 2 * 1024 * 1024


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class StudioWorkspace:
    def __init__(self, factory, data, checkpoint, pretrained, threads, root=Path(".")):
        self.factory, self.root, self.threads = factory, root.resolve(), threads
        self.data_root = self.root / "data/studio-imports"
        self.run_root = self.root / "artifacts/studio-training"
        self.initial = ("Startup model", data.resolve(), checkpoint.resolve() if checkpoint else None,
                        pretrained.resolve() if pretrained else None)
        self.active = factory(*self.initial[1:])
        self.active_id = "startup"
        self.lock = Lock()
        self.jobs = {}

    def datasets(self):
        items = {key: (label, self.root / path) for key, (label, path) in DATASETS.items()}
        items["startup"] = ("Startup dataset", self.initial[1])
        for folder in sorted(self.data_root.glob("import-*")):
            if (folder / "manifest.json").is_file():
                items[folder.name] = (read_json(folder / "manifest.json")["domain"], folder)
        return {key: (label, path) for key, (label, path) in items.items() if (path / "manifest.json").is_file()}

    def run_folders(self):
        folders = [folder for folder in self.run_root.glob("run-*") if (folder / "job.json").is_file()]
        return sorted(folders, key=lambda folder: (folder / "job.json").stat().st_mtime, reverse=True)

    def models(self):
        datasets = self.datasets()
        models = {"startup": self.initial}
        for key, (label, dataset, relative) in CHECKPOINTS.items():
            checkpoint = self.root / relative
            if dataset in datasets and checkpoint.is_file():
                model = (label, datasets[dataset][1], checkpoint, None)
                models["startup" if model[1:] == self.initial[1:] else key] = model
        instruct = self.root / "artifacts/smollm2-360m-instruct"
        if "wikitext" in datasets and all((instruct / file).is_file() for file in
                                         ("model.safetensors", "tokenizer.json", "config.json", "tokenizer_config.json")):
            model = ("SmolLM2-360M Instruct · questions and instructions", datasets["wikitext"][1], None, instruct)
            models["startup" if model[1:] == self.initial[1:] else "smollm2-instruct"] = model
        pretrained = self.root / "artifacts/smollm2-360m"
        if "wikitext" in datasets and all((pretrained / file).is_file()
                                          for file in ("model.safetensors", "tokenizer.json", "config.json")):
            model = ("SmolLM2-360M · pretrained", datasets["wikitext"][1], None, pretrained)
            models["startup" if model[1:] == self.initial[1:] else "smollm2"] = model
        for folder in self.run_folders():
            job = read_json(folder / "job.json")
            checkpoint = folder / "output" / ("bigram.npz" if job["architecture"] == "bigram" else "best.pt")
            completed = folder / "output" / ("metrics.json" if job["architecture"] == "bigram" else "summary.json")
            if job["dataset"] in datasets and completed.is_file() and checkpoint.is_file():
                dataset, path = datasets[job["dataset"]]
                models[folder.name] = (f"{job['architecture'].title()} · {dataset} · {folder.name}", path, checkpoint, None)
        return models

    def library(self):
        datasets = []
        for key, (label, path) in self.datasets().items():
            manifest = read_json(path / "manifest.json")
            datasets.append({"id": key, "label": label, "vocabulary": manifest["vocab_size"],
                             "splits": {name: item["stories"] for name, item in manifest["splits"].items()}})
        return {"active": self.active_id,
                "models": [{"id": key, "label": model[0]} for key, model in self.models().items()],
                "datasets": datasets,
                "jobs": [self.job(folder.name) for folder in self.run_folders()]}

    def select(self, key):
        model = self.models().get(key) if isinstance(key, str) else None
        if model is None:
            raise ValueError("Choose a model from the local library.")
        with self.lock:
            if key != self.active_id:
                self.active = self.factory(*model[1:])
                self.active_id = key
            return self.active.details

    def inference_model(self, key):
        with self.lock:
            if key is not None and key != self.active_id:
                raise ValueError("The active model changed in another window. Reload the Studio to continue.")
            return self.active

    def import_dataset(self, name, filename, content):
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60:
            raise ValueError("Enter a dataset name from 1 to 60 characters.")
        suffix = Path(filename).suffix.lower() if isinstance(filename, str) else ""
        if suffix not in {".txt", ".jsonl"} or not isinstance(content, str) or not content.strip():
            raise ValueError("Choose a UTF-8 .txt or .jsonl file with text.")
        encoded = content.encode("utf-8")
        if len(encoded) > UPLOAD_LIMIT:
            raise ValueError("Choose a dataset file no larger than 2 MiB.")
        self.data_root.mkdir(parents=True, exist_ok=True)
        dataset_id = "import-" + uuid4().hex[:12]
        with TemporaryDirectory(prefix=".upload-", dir=self.data_root) as temporary:
            source = Path(temporary) / "upload.jsonl"
            if suffix == ".txt":
                paragraphs = re.split(r"\n[ \t]*\n", content.replace("\r\n", "\n"))
                write_jsonl(source, ({"text": p} for p in paragraphs if p.strip()))
            else:
                source.write_bytes(encoded)
            manifest = ingest(source, None, self.data_root / dataset_id, name.strip(), min_words=4, vocab_size=1024)
        return {"id": dataset_id, "label": manifest["domain"], "splits": manifest["splits"],
                "vocabulary": manifest["vocab_size"]}

    def start_training(self, dataset, architecture, preset, steps, batch_size, learning_rate):
        datasets = self.datasets()
        if not isinstance(dataset, str) or dataset not in datasets:
            raise ValueError("Choose a local dataset.")
        if architecture not in ("transformer", "bigram") or preset not in ("small", "full"):
            raise ValueError("Choose Bigram or a Transformer preset.")
        if not (type(steps) is int and 1 <= steps <= 200 and type(batch_size) is int and 1 <= batch_size <= 16
                and type(learning_rate) in (int, float) and 0 < learning_rate <= 0.1):
            raise ValueError("Use 1–200 updates, a batch size of 1–16, and a learning rate above zero up to 0.1.")
        with self.lock:
            if any(process.poll() is None for process in self.jobs.values()):
                raise ValueError("Wait for the current training run to finish.")
            folder = self.run_root / ("run-" + uuid4().hex[:12])
            folder.mkdir(parents=True)
            command = [sys.executable, "-B", "-m", "blaude.train" if architecture == "transformer" else "blaude.bigram",
                       "--data", str(datasets[dataset][1]), "--output", str(folder / "output"),
                       "--batch-size", str(batch_size), "--validation-batches", "8"]
            if architecture == "transformer":
                command += ["--preset", preset, "--steps", str(steps), "--eval-every", str(min(10, steps)),
                            "--learning-rate", str(learning_rate), "--threads", str(self.threads)]
            write_json(folder / "job.json", {"dataset": dataset, "architecture": architecture,
                                             "preset": preset, "steps": steps if architecture == "transformer" else 1})
            with (folder / "train.log").open("wb") as log:
                self.jobs[folder.name] = subprocess.Popen(command, cwd=self.root, stdout=log, stderr=subprocess.STDOUT,
                                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return self.job(folder.name)

    def job(self, key):
        if not isinstance(key, str) or not re.fullmatch(r"run-[a-f0-9]{12}", key):
            raise ValueError("Choose a valid training run.")
        folder = self.run_root / key
        if not (folder / "job.json").is_file():
            raise ValueError("Training run was not found.")
        job = read_json(folder / "job.json")
        output = folder / "output"
        process = self.jobs.get(key)
        if process is not None and process.poll() is None:
            status = "running"
        elif (output / "summary.json").is_file() or (output / "metrics.json").is_file():
            status = "complete"
        else:
            status = "failed"
        history_path = output / "history.csv"
        history = []
        if history_path.is_file():
            with history_path.open(encoding="utf-8", newline="") as handle:
                history = [row for row in csv.DictReader(handle) if row.get("elapsed_seconds")]
        metrics_path = output / "metrics.json"
        metrics = read_json(metrics_path)["validation"] if metrics_path.is_file() and status == "complete" else None
        log = folder / "train.log"
        return {**job, "id": key, "status": status, "history": history, "validation": metrics,
                "message": log.read_text(encoding="utf-8", errors="replace")[-1800:] if log.exists() else ""}

    def reports(self):
        return {name: read_json(self.root / path) for name, path in REPORTS.items() if (self.root / path).is_file()}
