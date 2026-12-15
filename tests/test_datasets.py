"""Offline tests. Synthetic payloads, no credentials or requests."""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from thai_ocr import datasets as ds


class Datasets(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        # These tests replace the macOS converter with a fake, so they take the macOS route on every platform.
        route = patch.object(ds.portable, "active", return_value=False)
        route.start()
        self.addCleanup(route.stop)
        self.image = b"synthetic-jpeg"
        self.answer = "หนึ่ง 1"
        self.row = {"id": "1234ABCD", "row": 9,
                    "image_sha256": hashlib.sha256(self.image).hexdigest(),
                    "gold_sha256": hashlib.sha256(self.answer.encode()).hexdigest()}
        self.item = {"row_idx": 9, "row": {"Id": "1234ABCD", "Task": "Full-page OCR",
                     "answer": self.answer, "image": {"src": f"https://{ds.VIEWER}/--/{ds.REVISION}/--/p.jpg"}}}

    def test_registry(self):
        rows = ds._rows()
        self.assertEqual(len(rows), 197)
        self.assertEqual(len({r["id"] for r in rows}), 197)
        self.assertEqual([r["row"] for r in rows], sorted({r["row"] for r in rows}))

    def test_download_and_reuse_verified_public_pages(self):
        def convert(command):
            self.assertEqual(command[0], "/usr/bin/sips")
            Path(command[-1]).write_bytes(b"%PDF-1.4 synthetic")

        with patch.object(ds, "_rows", return_value=[self.row]), \
                patch.object(ds, "_get", side_effect=[json.dumps({"rows": [self.item]}), self.image]) as get, \
                patch.object(ds, "_convert", side_effect=convert) as sips:
            self.assertEqual(ds.download(self.root), 1)
            self.assertEqual(ds.download(self.root), 1)
            self.assertEqual(get.call_count, 2)
            [(ident, path, key)] = ds.public_pages(self.root)
            self.assertEqual((ident, key), ("tocr-1234abcd", self.answer))
            self.assertEqual(ds.public_pages(self.root), [(ident, path, key)])
            sips.assert_called_once()
            for p in self.root.rglob("*") if os.name != "nt" else ():
                self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o700 if p.is_dir() else 0o600)
            path.write_bytes(b"%PDF-1.4 modified")
            with self.assertRaisesRegex(ValueError, "modified"):
                ds.public_pages(self.root)
            (self.root / "references" / "1234ABCD.txt").write_text("wrong")
            with self.assertRaisesRegex(ValueError, "checksum"):
                ds.download(self.root)

    def test_signed_url_stays_off_command_line_and_out_of_errors(self):
        url = "https://datasets-server.huggingface.co/image?signature=synthetic"
        with patch.object(ds.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = b"jpeg\n200"
            self.assertEqual(ds._get(url, 4), b"jpeg")
            self.assertNotIn(url, " ".join(run.call_args.args[0]))
            self.assertIn(url.encode(), run.call_args.kwargs["input"])
            run.return_value.stdout = b"not an image\n404"
            with self.assertRaises(ValueError) as exc:
                ds._get(url, 100)
            self.assertNotIn(url, str(exc.exception))

    def test_unexpected_image_host_and_modified_payload_rejected(self):
        with patch.object(ds, "_rows", return_value=[self.row]), \
                patch.object(ds, "_get", side_effect=[json.dumps({"rows": [self.item]}), b"corrupt"]):
            with self.assertRaisesRegex(ValueError, "checksum"):
                ds.download(self.root)
            self.assertFalse(list((self.root / "images").iterdir()))
        self.item["row"]["image"]["src"] = "https://elsewhere.invalid/page"
        with patch.object(ds, "_get", return_value=json.dumps({"rows": [self.item]})) as get:
            with self.assertRaisesRegex(ValueError, "host"):
                ds._fetch(self.row)
            get.assert_called_once()

    def test_private_pdf_split_once_without_keys(self):
        def split(command):
            self.assertEqual(command[0], "/usr/bin/osascript")
            for n in (1, 2):
                (Path(command[-1]) / f"{n}.pdf").write_bytes(f"%PDF-{n}".encode())
            return b"2"

        source = self.root / "private name.pdf"
        source.write_bytes(b"%PDF-synthetic")
        with patch.object(ds, "_convert", side_effect=split) as pdfkit:
            result = ds.pdf_pages(source, self.root)
            self.assertEqual(ds.pdf_pages(source, self.root), result)
            pdfkit.assert_called_once()
            self.assertEqual([ident[-4:] for ident, _, _ in result], ["0001", "0002"])
            self.assertEqual([key for _, _, key in result], ["", ""])
            self.assertEqual([p.read_bytes() for _, p, _ in result], [b"%PDF-1", b"%PDF-2"])

    @unittest.skipIf(os.name == "nt", "Windows relies on profile ACLs, not Unix modes and symlink checks")
    def test_refuses_symlinks_and_open_directories(self):
        target = self.root / "source"
        target.write_bytes(b"%PDF-")
        link = self.root / "link"
        link.symlink_to(target)
        with self.assertRaises(ValueError):
            ds.pdf_pages(link, self.root)
        (self.root / "images").symlink_to(self.root)
        with self.assertRaises(ValueError):
            ds.public_pages(self.root)
        self.root.chmod(0o755)
        with self.assertRaises(ValueError):
            ds.public_pages(self.root)

    def test_download_waits_when_the_host_asks_for_a_pause(self):
        with patch.object(ds, "_rows", return_value=[self.row]), \
                patch.object(ds, "_fetch", side_effect=[ds.Busy("pause"), (self.image, self.answer.encode())]) as fetch, \
                patch.object(ds.time, "sleep") as sleep, patch("builtins.print") as said:
            self.assertEqual(ds.download(self.root), 1)
            self.assertEqual(fetch.call_count, 2)
            sleep.assert_called_once_with(ds.PAUSE_SECONDS)
            self.assertIn("pause", said.call_args.args[0])

    def test_rate_limit_is_told_apart_from_other_failures(self):
        with patch.object(ds.shutil, "which", return_value="curl"), patch.object(ds.subprocess, "run") as run:
            run.return_value.returncode = 22
            run.return_value.stdout = b"\n429"
            with self.assertRaises(ds.Busy):
                ds._get("https://datasets-server.huggingface.co/rows", 100)
            run.return_value.stdout = b"\n500"
            with self.assertRaises(ValueError) as exc:
                ds._get("https://datasets-server.huggingface.co/rows", 100)
            self.assertNotIsInstance(exc.exception, ds.Busy)

    def test_paths_with_parent_steps_are_accepted(self):
        folder = ds._directory(self.root / "a")
        self.assertEqual(ds._directory(self.root / "a" / ".." / "a"), folder)

    def test_windows_skips_unix_owner_and_mode_checks(self):
        folder = self.root / "open"
        folder.mkdir(mode=0o755)
        folder.chmod(0o755)
        note = folder / "note.txt"
        note.write_bytes(b"x")
        note.chmod(0o644)
        with patch.object(ds, "_posix", return_value=False):
            self.assertEqual(ds._directory(folder), folder)
            self.assertTrue(ds._present(note))
        if os.name != "nt":
            with self.assertRaises(ValueError):
                ds._present(note)

    def test_write_never_replaces_an_existing_file(self):
        target = self.root / "once.txt"
        ds._write(target, b"first")
        with self.assertRaises(FileExistsError):
            ds._write(target, b"second")
        self.assertEqual(target.read_bytes(), b"first")
        self.assertEqual([p.name for p in self.root.iterdir()], ["once.txt"])
