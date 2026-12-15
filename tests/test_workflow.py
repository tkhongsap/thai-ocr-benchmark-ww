import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

from thai_ocr import datasets, live, metrics, portable, runner
from thai_ocr.__main__ import BASELINE, main, pdf_files
from thai_ocr.report import render
from tests.test_live import reply, stream, layout

try:
    HAS_PYMUPDF = bool(portable._fitz())
except ValueError:
    HAS_PYMUPDF = False


def google_reply():
    data = dict(modelVersion="gemini-3.5-flash-lite", candidates=[{
        "finishReason": "STOP", "content": {"parts": [
            {"text": "ignore", "thought": True}, {"text": "ยอด 42"}]}}])
    response = io.BytesIO(json.dumps(data).encode())
    response.status = 200
    return response


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        self.pdf = self.folder / "example.pdf"
        self.pdf.write_bytes(b"mock")
        self.pages = [("sample", self.pdf, "ยอด 42")]
        self.env = self.folder / ".env"

    def test_handled_credentials(self):
        self.env.write_text("GEMINI_API_KEY=placeholder\nTOKEN_FACTORY_API_KEY=sample\n"
                            "TOKEN_FACTORY_ENDPOINT=http://example.com/v1/chat/completions")
        self.env.chmod(0o644)
        with patch.dict(os.environ, {}, clear=True):
            if os.name != "nt":  # Windows protects the file with profile ACLs instead of a Unix mode
                with self.assertRaises(ValueError):
                    runner.configure(self.env, ["flash-lite"], True)
            self.env.chmod(0o600)
            self.assertEqual(runner.configure(self.env, ["flash-lite"], True), {"flash-lite": "placeholder"})
            with self.assertRaises(ValueError):
                runner.configure(self.env, ["flash-lite"], False)
            with self.assertRaises(ValueError):
                runner.configure(self.env, ["optimized"], True)

    def test_aggregate_and_static_report_match(self):
        data = json.loads(BASELINE.read_bytes())
        self.assertEqual(render(data), (BASELINE.parent / "benchmark.html").read_text(encoding="utf-8"))
        for row in data["accuracy"]:
            self.assertAlmostEqual(row["cer"], row["edits"] / row["characters"])
            self.assertEqual(row["pages"], 197)
        self.assertNotIn("failed_ids", str(data))
        summary = render(data).split("Document reliability")[0]
        for expected in ["99.85%", "99.71%", "93.73%", "91.80%", "93.31%", "92.83%", "Qwen4"]:
            self.assertIn(expected, summary)

    def test_historical_replay_reference(self):
        data = json.loads((BASELINE.parent / "uc0129.json").read_bytes())
        for expected in ["99.93%", "2.24×", "95.41%", "93.06%", "91.95%", "92.76%", "90.12%"]:
            self.assertIn(expected, render(data))

    def test_order_numbers_and_failure_denominator(self):
        row = metrics.accuracy("sample", [("alpha ๑๒\nbeta 9", "beta 9\nalpha 12")])
        self.assertEqual((row["cer"], row["missed"]), (0, 0))
        self.assertGreater(row["ordered_cer"], 0)
        row = metrics.accuracy("sample", [("a 42", "a 42"), ("b 43", "")])
        self.assertEqual((row["cer"], row["numbers"], row["missed"], row["success"]), (.5, 2, 1, 1))

    def test_preview_without_secrets(self):
        with patch.object(sys, "argv", ["bench", "--home", str(self.folder), "accuracy"]), \
                patch.object(datasets, "public_pages", return_value=self.pages), \
                patch.object(runner, "configure") as config, patch.object(live, "recognize") as read, \
                patch("sys.stdout", io.StringIO()) as output:
            main()
            self.assertIn("5 calls, upper bound 13", output.getvalue())
            self.assertNotIn("Qwen4", output.getvalue())
            config.assert_not_called()
            read.assert_not_called()

    def test_preview_identifies_the_selected_ocr_route(self):
        cases = [
            (["--system", "flash-lite"], "Gemini Developer API"),
            (["--system", "flash-lite", "--gemini", "openrouter"], "OpenRouter (Google only)"),
            (["--system", "optimized-qwen4"], "Token Factory"),
            ([], "Token Factory, Gemini Developer API"),
        ]
        for flags, expected in cases:
            args = ["bench", "--home", str(self.folder), "accuracy", *flags]
            with self.subTest(flags=flags), patch.object(sys, "argv", args), \
                    patch.object(datasets, "public_pages", return_value=self.pages), \
                    patch("sys.stdout", io.StringIO()) as output, patch.object(runner, "configure") as config:
                main()
                self.assertIn(f"OCR route: {expected}", output.getvalue().splitlines())
                config.assert_not_called()

    def test_qwen4_accuracy_preview_and_minimum_budget(self):
        args = ["bench", "--home", str(self.folder), "accuracy", "--system", "optimized-qwen4"]
        with patch.object(sys, "argv", args), patch.object(datasets, "public_pages", return_value=self.pages), \
                patch("sys.stdout", io.StringIO()) as output, patch.object(runner, "configure") as config:
            main()
            self.assertIn("Qwen4", output.getvalue())
            self.assertIn("2 calls, upper bound 4", output.getvalue())
            args.extend(["--send", "--cap", "1"])
            with self.assertRaisesRegex(ValueError, "Cap below"):
                main()
            config.assert_not_called()

    def test_cap_under_concurrency(self):
        budget = runner.Budget(3)
        def reserve(_):
            try:
                budget.reserve()
                return 1
            except runner.Stopped:
                return 0
        with runner.ThreadPoolExecutor(max_workers=16) as pool:
            self.assertEqual(sum(pool.map(reserve, range(200))), 3)

    def test_exhaustion_keeps_partial_receipt(self):
        opener = Mock()
        opener.open.return_value = reply("", model=live.MODEL, provider="Google")
        with patch.object(live.http, "opener_for", return_value=opener), \
                patch.object(live, "_hard", return_value=False), \
                patch.object(live.render, "image_for", return_value=b"sample"), self.assertRaises(runner.Stopped):
            runner.execute("accuracy", self.pages, [("flash-lite", metrics.GEMINI)], self.folder,
                           {"flash-lite": "fake"}, False, 1, 1)
        self.assertEqual(opener.open.call_count, 1)
        self.assertTrue((self.folder / "1-flash-lite/sample.json").exists())
        self.assertFalse((self.folder / "1-flash-lite.json").exists())

    def test_both_measurements_with_own_keys(self):
        self.run_comparison(self.pages, False)

    def run_comparison(self, pages, real_render):
        def respond(request, timeout):
            data = json.loads(request.data)
            self.assertNotIn("human gold", str(data))
            if "contents" in data:
                self.assertEqual(request.get_header("X-goog-api-key"), "demo-google")
                self.assertNotIn("demo-google", request.full_url)
                self.assertIsNone(request.get_header("Authorization"))
                return google_reply()
            self.assertEqual(request.get_header("Authorization"), "Bearer demo-token")
            typhoon = data["model"].startswith("typhoon")
            text = layout("ยอด 42") if typhoon else "ยอด 42"
            return stream(text) if data["stream"] else reply(text, model=data["model"])

        opener = Mock()
        opener.open.side_effect = respond
        with patch.object(live.http, "opener_for", return_value=opener):
            if not real_render:
                for obj, attr, value in [(live, "_hard", False), (live.render, "image_for", b"sample")]:
                    p = patch.object(obj, attr, return_value=value)
                    p.start()
                    self.addCleanup(p.stop)
            for mode, systems in [("accuracy", ["registered", "optimized", "flash-lite"]),
                                  ("reliability", ["typhoon", "flash-lite"])]:
                jobs = [(s, metrics.NAMES[s]) for s in systems]
                keys = {s: "demo-google" if s == "flash-lite" else "demo-token" for s in systems}
                root = datasets._directory(self.folder / mode)
                data = runner.execute(mode, pages, jobs, root, keys, True, 2, 100)
                self.assertTrue(all(row["success"] == len(pages) for row in data[mode]))
                self.assertNotIn("demo-", render(data))
                if mode == "accuracy":
                    self.assertTrue(all(row["cer"] == 0 for row in data[mode]))
                for receipt in root.glob("*/*.json"):
                    if os.name != "nt":
                        self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)
                    self.assertNotIn("demo-", receipt.read_text(encoding="utf-8"))

    def synthetic_pdf(self):
        objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
                b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 360 480]/Resources<<>>/Contents 4 0 R>>",
                b"<</Length 18>>\nstream\n10 20 30 40 re f\nendstream"]
        pdf = b"%PDF-1.4\n"
        xref = b"xref\n0 5\n0000000000 65535 f \n"
        for i, body in enumerate(objs, 1):
            xref += f"{len(pdf):010} 00000 n \n".encode()
            pdf += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
        self.pdf.write_bytes(pdf + xref + b"trailer\n<</Size 5/Root 1 0 R>>\nstartxref\n"
                             + str(len(pdf)).encode() + b"\n%%EOF\n")

    @unittest.skipUnless(sys.platform == "darwin", "PDFKit and sips need macOS")
    def test_synthetic_pdf_through_mac_render_and_both_workflows(self):
        self.synthetic_pdf()
        with patch.dict(os.environ, {"THAI_OCR_RENDERER": "macos"}):
            pages = datasets.pdf_pages(self.pdf, self.folder / "data")
            self.assertEqual(len(pages), 1)
            self.run_comparison([(pid, pdf, "ยอด 42") for pid, pdf, _ in pages], True)

    @unittest.skipUnless(HAS_PYMUPDF, "the Windows and Linux renderer needs PyMuPDF")
    def test_synthetic_pdf_through_portable_render_and_both_workflows(self):
        self.synthetic_pdf()
        with patch.dict(os.environ, {"THAI_OCR_RENDERER": "portable"}):
            pages = datasets.pdf_pages(self.pdf, self.folder / "data")
            self.assertEqual(len(pages), 1)
            self.run_comparison([(pid, pdf, "ยอด 42") for pid, pdf, _ in pages], True)

    def test_env_file_saved_by_notepad_with_a_byte_order_mark(self):
        self.env.write_bytes(b"\xef\xbb\xbfGEMINI_API_KEY=placeholder\r\n")
        self.env.chmod(0o600)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(runner.configure(self.env, ["flash-lite"], True), {"flash-lite": "placeholder"})

    def test_pdf_inputs_accept_folders_and_wildcards(self):
        for name in ("b.pdf", "a.PDF", "note.txt"):
            (self.folder / name).write_bytes(b"x")
        expected = [self.folder / "a.PDF", self.folder / "b.pdf", self.pdf]
        self.assertEqual(pdf_files([self.folder]), sorted(expected))
        wildcard = [self.folder / "b.pdf", self.pdf]
        if os.name == "nt":  # Windows wildcards ignore case
            wildcard = sorted(wildcard + [self.folder / "a.PDF"])
        self.assertEqual(pdf_files([self.folder / "*.pdf"]), wildcard)
        self.assertEqual(pdf_files([self.pdf, self.folder / "b.pdf", self.pdf]), [self.pdf, self.folder / "b.pdf"])
        with self.assertRaisesRegex(ValueError, "No PDF files"):
            pdf_files([self.folder / "*.docx"])
        bracket = self.folder / "report [final].pdf"
        bracket.write_bytes(b"x")
        self.assertEqual(pdf_files([bracket]), [bracket])
