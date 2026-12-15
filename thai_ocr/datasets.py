"""Prepare one-page PDFs. Only download() needs the network. References stay local."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from urllib.parse import urlencode, urlsplit

from . import portable

REGISTRY = Path(__file__).resolve().parents[1] / "configs" / "thaibench.jsonl"
REGISTRY_SHA = "c21ef5dbd6eedcebd5e63244d5e0b91eb3d18847e8a4e6fcf4d5643ea94d7a88"
REVISION = "ca610d1ab33059e721251137ab1f19f936b87648"
VIEWER = "datasets-server.huggingface.co"
Page = tuple[str, Path, str]


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _rows():
    data = REGISTRY.read_bytes()
    if _digest(data) != REGISTRY_SHA:
        raise ValueError("ThaiOCRBench registry differs from the pinned 197-page release.")
    return sorted(map(json.loads, data.splitlines()), key=lambda p: p["row"])


def _posix():
    """Owner and mode checks apply on macOS and Linux. Windows protects the user profile with ACLs instead."""
    return os.name != "nt"


def _real(path):
    """The path with `..` and `.` folded away, refused on macOS and Linux when it passes through a symlink.
    Windows paths are resolved instead: short names and drive mappings would otherwise look like symlinks."""
    path = Path(os.path.abspath(path))
    if not _posix():
        return path.resolve()
    if path != path.resolve():
        raise ValueError(f"Use a real path without symlinks: {path}")
    return path


def _directory(path):
    path = _real(path)
    if not path.exists():
        if not path.parent.exists():
            _directory(path.parent)
        path.mkdir(mode=0o700)
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Expected a directory: {path}")
    if _posix() and (st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) != 0o700):
        raise ValueError("Dataset directories must be owner-only (0700).")
    return path


def _present(path):
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Expected a regular file: {path}")
    if _posix() and (st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) != 0o600):
        raise ValueError("Dataset files must be owner-only regular files (0600).")
    return True


def _write(path, data):
    # Publish only complete files. A competing writer cannot replace an existing cache entry.
    # The temporary file is closed before it is linked: Windows cannot link a file that is still open.
    handle, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        try:
            os.link(name, path)
        except FileExistsError:
            raise
        except OSError:  # a volume without hard links, such as exFAT
            with open(path, "xb") as out:
                out.write(data)
    finally:
        os.unlink(name)


class Busy(ValueError):
    """The dataset host asked for a pause (HTTP 429)."""


def _get(url, limit):
    # Keep signed image URLs out of process arguments and exceptions.
    if any(ord(c) < 32 or c in '"\\' for c in url):
        raise ValueError("Invalid dataset URL.")
    if not shutil.which("curl"):
        return _get_python(url, limit)
    result = subprocess.run(
        ["curl", "-q", "--config", "-", "--fail", "--silent", "--location",
         "--proto", "=https", "--proto-redir", "=https", "--retry", "2",
         "--connect-timeout", "15", "--max-time", "90", "--max-filesize", str(limit),
         "--write-out", "\\n%{http_code}"],
        input=f'url = "{url}"\n'.encode(), capture_output=True)
    data, _, status = result.stdout.rpartition(b"\n")
    if status.strip() == b"429":
        raise Busy("ThaiOCRBench download paused by the host.")
    if result.returncode or not status.startswith(b"2") or len(data) > limit:
        raise ValueError("ThaiOCRBench download failed. Retry to resume verified pages.")
    return data


def _get_python(url, limit):
    """The same download without curl, for machines that do not have it. HTTPS only."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=90) as response:
            if not response.geturl().startswith("https://"):
                raise ValueError("ThaiOCRBench download failed. Retry to resume verified pages.")
            data = response.read(limit + 1)
    except urllib.error.HTTPError as error:
        code = error.code
        error.close()
        if code == 429:
            raise Busy("ThaiOCRBench download paused by the host.") from None
        raise ValueError("ThaiOCRBench download failed. Retry to resume verified pages.") from None
    except OSError:
        raise ValueError("ThaiOCRBench download failed. Retry to resume verified pages.") from None
    if len(data) > limit:
        raise ValueError("ThaiOCRBench download failed. Retry to resume verified pages.")
    return data


PAUSE_SECONDS = 60
PAUSES = 15


def _patient(page, done, total):
    """Fetch one page. The public host allows a few dozen pages a minute, so wait and continue when it says so."""
    for _ in range(PAUSES):
        try:
            return _fetch(page)
        except Busy:
            print(f"{done}/{total} pages downloaded. The dataset host asked for a pause; "
                  f"continuing in {PAUSE_SECONDS} seconds.", flush=True)
            time.sleep(PAUSE_SECONDS)
    raise ValueError("ThaiOCRBench download failed. Retry to resume verified pages.")


def _fetch(page):
    query = urlencode(dict(dataset="typhoon-ai/ThaiOCRBench", config="default",
                           split="test", offset=page["row"], length=1))
    item = json.loads(_get(f"https://{VIEWER}/rows?{query}", 3_000_000))["rows"][0]
    row = item["row"]
    url = row["image"]["src"]
    loc = urlsplit(url)
    if (item["row_idx"] != page["row"] or row["Id"] != page["id"] or row["Task"] != "Full-page OCR"
            or loc.scheme != "https" or loc.netloc != VIEWER or f"/--/{REVISION}/--/" not in loc.path):
        raise ValueError("Unexpected ThaiOCRBench revision, page or image host.")
    return _get(url, 30_000_000), row["answer"].encode("utf-8")


def _validated(root, fetch=False):
    root = _directory(root)
    images = _directory(root / "images")
    keys = _directory(root / "references")
    rows = _rows()
    for done, page in enumerate(rows):
        ident = page["id"]
        image, key = images / f"{ident}.jpg", keys / f"{ident}.txt"
        has_image, has_key = _present(image), _present(key)
        if has_image and has_key:
            blob, text = image.read_bytes(), key.read_bytes()
        elif fetch:
            blob, text = _patient(page, done, len(rows))
            if has_image:
                blob = image.read_bytes()
            if has_key:
                text = key.read_bytes()
        else:
            raise ValueError("ThaiOCRBench cache incomplete. Download the dataset first.")
        if _digest(blob) != page["image_sha256"] or _digest(text) != page["gold_sha256"]:
            raise ValueError(f"ThaiOCRBench checksum mismatch for {ident}.")
        if not has_image:
            _write(image, blob)
        if not has_key:
            _write(key, text)
        yield f"tocr-{ident.lower()}", image, text.decode("utf-8")


def download(root: Path):
    """Resume the pinned full-page task, verifying existing images and keys."""
    return sum(1 for _ in _validated(root, fetch=True))


def _convert(command):
    if sys.platform != "darwin":
        raise ValueError("The macOS page tools need a Mac. Leave THAI_OCR_RENDERER unset on Windows and Linux.")
    try:
        done = subprocess.run(command, capture_output=True, timeout=600)
    except subprocess.TimeoutExpired:
        raise ValueError("macOS page conversion timed out.") from None
    if done.returncode:
        raise ValueError("Page conversion failed. Check the input file on macOS.")
    return done.stdout.strip()


def _pages(root, name, generate):
    """Keep identical PDFs across runs even when macOS embeds creation dates."""
    folder = _directory(root) / name
    if not folder.exists() and not folder.is_symlink():
        with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
            stage = Path(temp)
            manifest = {}
            for ident in generate(stage):
                pdf = stage / f"{ident}.pdf"
                if pdf.is_symlink() or not pdf.is_file():
                    raise ValueError("Page conversion did not produce a regular file.")
                pdf.chmod(0o600)
                data = pdf.read_bytes()
                if not data.startswith(b"%PDF-"):
                    raise ValueError("Page conversion did not produce a PDF.")
                manifest[ident] = _digest(data)
            _write(stage / "checksums.json", json.dumps(manifest).encode())
            stage.rename(folder)
    _directory(folder)
    index = folder / "checksums.json"
    if not _present(index):
        raise ValueError("Missing PDF checksums.")
    checksums = json.loads(index.read_bytes())
    if not isinstance(checksums, dict) or not checksums:
        raise ValueError("Invalid PDF checksums.")
    return folder, checksums


def _checked(folder, checksums, ids):
    if list(checksums) != ids:
        raise ValueError("Unexpected PDF page IDs.")
    for ident in ids:
        pdf = folder / f"{ident}.pdf"
        if not _present(pdf) or _digest(pdf.read_bytes()) != checksums[ident]:
            raise ValueError("Missing or modified PDF page.")
        yield ident, pdf


def public_pages(root: Path) -> list[Page]:
    """Verify the cache offline and return the 197 pages in original row order."""
    rows = list(_validated(root))

    def convert(stage):
        for ident, image, _ in rows:
            if portable.active():
                portable.image_pdf(image, stage / f"{ident}.pdf")
            else:
                _convert(["/usr/bin/sips", "-s", "format", "pdf", str(image),
                          "--out", str(stage / f"{ident}.pdf")])
            yield ident

    folder, checksums = _pages(root, "pages", convert)
    keys = {ident: key for ident, _, key in rows}
    return [(i, path, keys[i]) for i, path in _checked(folder, checksums, list(keys))]


PDFKIT = """ObjC.import("PDFKit");
function run(argv) {
  const doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(argv[0]));
  if (doc.isNil() || doc.isLocked) throw new Error("unreadable PDF");
  const n = Number(doc.pageCount);
  for (let i = 0; i < n; i++) {
    const out = $.PDFDocument.alloc.init;
    out.insertPageAtIndex(doc.pageAtIndex(i), 0);
    if (Number(out.pageCount) !== 1 || !out.writeToFile(argv[1] + "/" + (i + 1) + ".pdf"))
      throw new Error("page not written");
  }
  return String(n);
}"""


def pdf_pages(pdf: Path, root: Path) -> list[Page]:
    """Split a private PDF with PDFKit. Never extract the document's text layer."""
    pdf = _real(pdf)
    if not pdf.is_file():
        raise ValueError(f"Expected a PDF file: {pdf}")
    digest = hashlib.sha256()
    with pdf.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    name = digest.hexdigest()

    def page_id(number):
        return f"{name[:12]}-{number:04d}"

    def split(stage):
        if portable.active():
            count = str(portable.split(pdf, stage)).encode()
        else:
            count = _convert(["/usr/bin/osascript", "-l", "JavaScript", "-e", PDFKIT, str(pdf), str(stage)])
        if not count.isdigit() or int(count) <= 0:
            raise ValueError("Expected a PDF with at least one page.")
        for n in range(1, int(count) + 1):
            ident = page_id(n)
            (stage / f"{n}.pdf").rename(stage / f"{ident}.pdf")
            yield ident

    folder, checksums = _pages(root, name, split)
    ids = [page_id(n) for n in range(1, len(checksums) + 1)]
    return [(i, path, "") for i, path in _checked(folder, checksums, ids)]
