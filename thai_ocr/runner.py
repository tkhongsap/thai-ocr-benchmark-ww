"""Execute one explicitly capped comparison. Only page PDFs enter the reader."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from . import live
from .datasets import _directory, _present, _write
from .metrics import accuracy, reliability


class Stopped(Exception):
    pass


class Budget:
    def __init__(self, cap):
        if cap <= 0:
            raise ValueError("Set a positive total call cap.")
        self.lock = Lock()
        self.cap = cap
        self.used = 0
        self.reason = None

    def reserve(self):
        with self.lock:
            if self.used >= self.cap:
                self.reason = self.reason or "call cap exhausted"
            if self.reason:
                raise Stopped(self.reason)
            self.used += 1

    def stop(self, reason):
        with self.lock:
            self.reason = self.reason or reason


def configure(path, systems, direct):
    values = {}
    if _present(path):
        for line in path.read_text(encoding="utf-8-sig").splitlines():  # Notepad may add a byte-order mark
            name, sep, value = line.partition("=")
            if sep and not name.startswith("#"):
                values[name.strip()] = value.strip().strip("'\"")

    def setting(name):
        value = os.environ.get(name) or values.get(name, "")
        if not value or not value.isascii() or not value.isprintable() or " " in value:
            raise ValueError(f"Set {name} in the environment or owner-only .env")
        return value

    keys = {}
    for system in systems:
        if system == "flash-lite":
            keys[system] = setting("GEMINI_API_KEY" if direct else "OPENROUTER_API_KEY")
        else:
            url = setting("TOKEN_FACTORY_ENDPOINT")
            parts = urlsplit(url)
            if (parts.scheme != "https" or not parts.hostname or parts.username is not None or
                    parts.query or parts.fragment or not parts.path.endswith("/chat/completions")
                    or "\\" in url or parts.hostname.endswith(".invalid")):
                raise ValueError("Use the full HTTPS Token Factory chat completions endpoint.")
            live.ROUTE["endpoint"] = url
            keys[system] = setting("TOKEN_FACTORY_API_KEY")
    return keys


def save(path, obj):
    _write(path, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode())


def batch(pages, folder, system, name, key, direct, workers, budget, measure):
    _directory(folder)

    def process(item):
        pid, pdf, _ = item
        if budget.reason:
            return None
        attempts = []
        text = ""
        try:
            text, _ = live.recognize(pdf, system, key, budget.reserve, direct=direct, attempts=attempts)
            if any(a["state"] == "stop" for a in attempts):
                budget.stop("provider or route error, check receipt status and model access")
        except Stopped:
            pass
        except Exception:
            budget.stop("rendering or reader error")
            raise
        finally:
            record = dict(page=pid, ok=bool(text.strip()), attempts=attempts,
                          input_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
                          output_sha256=hashlib.sha256(text.encode()).hexdigest())
            if text:
                _write(folder / f"{pid}.txt", text.encode())
            save(folder / f"{pid}.json", record)
        return record, text

    start = monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(process, pages))
    seconds = round(monotonic() - start, 3)
    if budget.reason:
        raise Stopped(budget.reason)
    records, texts = zip(*results)
    summary = reliability(name, records, seconds)
    if measure == "accuracy":
        scores = accuracy(name, ((page[2], text) for page, text in zip(pages, texts)))
        scores.update({k: summary[k] for k in ("calls", "seconds", "cost_usd")})
        return scores
    return summary


def route_name(system, direct):
    if system == "flash-lite":
        return "Gemini Developer API" if direct else "OpenRouter (Google only)"
    return "Token Factory"


def execute(measure, pages, jobs, run, keys, direct, workers, cap):
    if not pages or len(set(row[0] for row in pages)) != len(pages):
        raise ValueError("Empty input or duplicate page IDs.")
    budget = Budget(cap)
    routes = [route_name(system, direct) for system, _ in jobs]
    data = dict(title="Thai OCR benchmark", source=f"Live {measure} · {', '.join(dict.fromkeys(routes))}"
                f" · {workers} workers · {len(pages)} pages", reliability=[], accuracy=[])
    save(run / "plan.json", dict(measure=measure, jobs=jobs, workers=workers,
                                 pages=len(pages), cap=cap, routes=routes))
    for i, (system, name) in enumerate(jobs, 1):
        row = batch(pages, run / f"{i}-{system}", system, name, keys[system], direct, workers, budget, measure)
        data[measure].append(row)
        save(run / f"{i}-{system}.json", row)
    return data
