"""Run from a clean checkout with Python 3.9+."""
import argparse
import glob
import json
import os
from pathlib import Path
import sys
import tempfile

from . import datasets, runner
from .metrics import NAMES
from .report import render
from .replay import replay

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "reports/baseline.json"
DEFAULT_SYSTEMS = {"accuracy": ("registered", "optimized", "flash-lite"),
                   "reliability": ("typhoon", "flash-lite")}
CALLS_PER_PAGE = {"typhoon": (1, 6), "registered": (2, 7), "optimized": (2, 4),
                  "optimized-qwen4": (2, 4), "flash-lite": (1, 2)}


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive number")
    return n


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path.home() / ".thai-ocr-benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo")
    sub.add_parser("download")
    sub.add_parser("replay").add_argument("evidence", type=Path)
    sub.add_parser("report").add_argument("summaries", nargs="+", type=Path)
    for measure, options in DEFAULT_SYSTEMS.items():
        p = sub.add_parser(measure)
        if measure == "reliability":
            p.add_argument("pdfs", type=Path, nargs="+")
            p.add_argument("--rounds", type=positive, default=2, help="Typhoon repetitions")
        else:
            options += ("optimized-qwen4",)
        p.add_argument("--system", choices=options)
        p.add_argument("--gemini", choices=("direct", "openrouter"), default="direct")
        p.add_argument("--limit", type=positive)
        p.add_argument("--workers", type=positive, default=16)
        p.add_argument("--send", action="store_true")
        p.add_argument("--cap", type=positive, help="total requests across all selected systems")
    return parser.parse_args()


def pdf_files(inputs):
    """PDF paths from files, folders and wildcards. cmd.exe and PowerShell do not expand *.pdf themselves."""
    found = []
    for item in inputs:
        path = item.expanduser()
        if path.is_dir():
            matches = sorted(entry for entry in path.iterdir() if entry.suffix.lower() == ".pdf")
        elif path.exists() or not any(mark in str(path) for mark in "*?["):
            matches = [path]  # a real file, even one with brackets in its name
        else:
            matches = sorted(Path(match) for match in glob.glob(str(path)))
        if not matches:
            raise ValueError(f"No PDF files found for {item}")
        found.extend(matches)
    return list(dict.fromkeys(found))


def combine(paths):
    data = dict(title="Thai OCR benchmark", reliability=[], accuracy=[])
    sources = []
    for path in paths:
        part = json.loads(path.read_bytes())
        sources.append(part["source"])
        for key in DEFAULT_SYSTEMS:
            if part.get(key):
                if data[key]:
                    raise ValueError("Supply at most one summary per measure.")
                data[key] = part[key]
    data["source"] = " / ".join(sources)
    return data


def main():
    os.umask(0o077)
    for stream in (sys.stdout, sys.stderr):  # a Thai or Western Windows console cannot print every character
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = arguments()
    cmd = args.command
    if cmd == "demo":
        data = json.loads(BASELINE.read_bytes())
    elif cmd == "replay":
        data = replay(args.evidence)
        if data != json.loads((ROOT / "reports/uc0129.json").read_bytes()):
            raise ValueError("Recalculation differs from the saved baseline.")
        print("Recalculated both tables from evidence. All counts and rates match.")
    elif cmd == "report":
        data = combine(args.summaries)
    home = Path(os.path.abspath(args.home.expanduser()))
    if home.resolve() == ROOT or ROOT in home.resolve().parents:
        raise ValueError("Use a private data directory outside the checkout.")
    cache = home / "thaiocrbench"
    if cmd == "download":
        print("Verified public pages:", datasets.download(cache))
        return
    if cmd in DEFAULT_SYSTEMS:
        if args.workers > 16 or (args.send and not args.cap):
            raise ValueError("Use 1–16 workers and set --cap for live requests.")
        systems = (args.system,) if args.system else DEFAULT_SYSTEMS[cmd]
        jobs = []
        for s in systems:
            if s == "typhoon":
                jobs.extend((s, f"Typhoon R{i + 1}") for i in range(args.rounds))
            else:
                jobs.append((s, NAMES[s]))
        pages = (datasets.public_pages(cache) if cmd == "accuracy" else
                 [page for pdf in pdf_files(args.pdfs) for page in datasets.pdf_pages(pdf, home / "pdfs")])
        pages = pages[:args.limit]
        low = sum(CALLS_PER_PAGE[s][0] for s, _ in jobs) * len(pages)
        high = sum(CALLS_PER_PAGE[s][1] for s, _ in jobs) * len(pages)
        print(f"{len(pages)} pages · {', '.join(n for _, n in jobs)} · {args.workers} workers")
        direct = args.gemini == "direct"
        routes = dict.fromkeys(runner.route_name(system, direct) for system in systems)
        print("OCR route:", ", ".join(routes))
        print(f"First-pass plan {low} calls, upper bound {high}.", flush=True)
        if not args.send:
            print("Preview only. No OCR requests.")
            return
        if args.cap < low:
            raise ValueError("Cap below first-pass plan. Reduce --limit or select one system.")
        keys = runner.configure(ROOT / ".env", systems, direct)
    runs = datasets._directory(home / "runs")
    run = Path(tempfile.mkdtemp(prefix=cmd + "-", dir=runs))
    print("Output directory:", run, flush=True)
    if cmd in DEFAULT_SYSTEMS:
        data = runner.execute(cmd, pages, jobs, run, keys, direct, args.workers, args.cap)
    html = render(data)
    runner.save(run / "summary.json", data)
    datasets._write(run / "report.html", html.encode())
    for r in data["reliability"]:
        print(f'{r["name"]}: {r["success"]}/{r["pages"]} returned · {r["calls"]} calls · {r["seconds"]} s')
    for r in data["accuracy"]:
        print(f'{r["name"]}: {1-r["cer"]:.2%} text accuracy · {r["missed"]}/{r["numbers"]} numbers missed')
    print(run / "report.html")


if __name__ == "__main__":
    try:
        main()
    except runner.Stopped as error:
        sys.exit(f"Incomplete run: {error}. Partial receipts retained. No comparison issued.")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        if type(error) is ValueError:
            sys.exit(str(error))
        sys.exit(f"Input or storage failure ({type(error).__name__}). Check paths, permissions and file format.")
