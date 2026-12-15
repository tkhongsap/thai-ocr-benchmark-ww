# Thai OCR benchmark

Compare Token Factory and Gemini Flash-Lite in four runs. **Reliability** measures how often you get text back from your PDFs. **Accuracy** compares OCR output with human transcriptions of 197 public ThaiOCRBench pages.

## One-time setup

You’ll need Python 3.9+. The steps below are for macOS and Linux. **On Windows, follow the [Windows quick start](#windows-quick-start) instead.**

To view the saved results without any key, run `make demo`. To run fresh OCR, follow the steps below.

1. On Linux, install the page renderer. macOS uses its built-in PDFKit and sips and needs nothing extra.

   ```sh
   python3 -m pip install "pymupdf>=1.24,<2"
   ```

2. Create a private `.env` file from [the example](.env.example). These commands preserve an existing file.

   ```sh
   test -e .env || (umask 077 && cp .env.example .env)
   chmod 600 .env
   ```

3. Open `.env` in a text editor and save these settings.
   - **Token Factory** requires `TOKEN_FACTORY_API_KEY` and `TOKEN_FACTORY_ENDPOINT`. Replace the example URL with your team's full HTTPS URL ending in `/chat/completions`.
   - **Gemini via OpenRouter** requires `OPENROUTER_API_KEY`. You can leave `GEMINI_API_KEY` blank.
4. Put PDFs approved for both services in `~/Documents/ww/` or replace that path in runs 1 and 2. Use the same set of `.pdf` files for both runs. A folder path reads every `.pdf` inside it.
5. Run `make setup download` to check Python and download the accuracy dataset. Wait for `Verified public pages: 197`. The public dataset host limits how fast pages can be fetched, so the download pauses a few times and continues by itself. It takes about 10 minutes.

## Windows quick start

Open PowerShell in the repository folder. You need [Python 3.9+](https://www.python.org/downloads/windows/). Make is not needed. If `py` is not found, use `python` in its place.

1. Install the page renderer.

   ```powershell
   py -m pip install "pymupdf>=1.24,<2"
   ```

2. Create `.env`, then fill in the same settings as step 3 above and save.

   ```powershell
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   notepad .env
   ```

3. Check the install and download the accuracy dataset. Wait for `Verified public pages: 197`.

   ```powershell
   py -m thai_ocr demo
   py -m thai_ocr download
   ```

4. Run the [four commands](#run-the-four-commands) with `py` in place of `python3` and your PDF folder in place of `~/Documents/ww/*.pdf`. For example, run 1 becomes:

   ```powershell
   py -m thai_ocr reliability C:\ww --system typhoon --rounds 1 --workers 16 --send --cap 4074
   ```

Results are saved under `%USERPROFILE%\.thai-ocr-benchmark\runs\`. Windows and Linux draw pages with PyMuPDF, macOS with PDFKit, so scores can differ slightly between platforms. To compare a Mac with a Windows machine on identical page images, install PyMuPDF on the Mac and set `THAI_OCR_RENDERER=portable` there.

## Run the four commands

Run one at a time. **`--send` submits page images and can incur charges.** Remove it to preview the route and request count. The PDF examples allow for 679 pages. For other sizes, check the [request limits](configs/README.md#request-limits).

### 1. Reliability with Typhoon

```sh
python3 -m thai_ocr reliability ~/Documents/ww/*.pdf --system typhoon --rounds 1 --workers 16 --send --cap 4074
```

### 2. Reliability with Gemini Flash-Lite

```sh
python3 -m thai_ocr reliability ~/Documents/ww/*.pdf --system flash-lite --gemini openrouter --workers 16 --send --cap 1358
```

### 3. Accuracy with Typhoon and Qwen4

```sh
python3 -m thai_ocr accuracy --system optimized-qwen4 --workers 16 --send --cap 788
```

### 4. Accuracy with Gemini Flash-Lite

```sh
python3 -m thai_ocr accuracy --system flash-lite --gemini openrouter --workers 16 --send --cap 394
```

## Read your results

After each run, open the printed `report.html` path to see a table. The same folder contains `summary.json` for comparing runs. Each run has its own folder under `~/.thai-ocr-benchmark/runs/`.

| Run | What to look for | Example from 14 Dec 2026 |
| --- | --- | --- |
| 1 · Typhoon | Pages that returned text | 678/679 (99.85%) |
| 2 · Gemini | Pages that returned text | 677/679 (99.71%) |
| 3 · Typhoon + Qwen4 | Text accuracy and missed numbers | 93.73%, 194 of 2,900 missed |
| 4 · Gemini | Text accuracy and missed numbers | 91.80%, 208 of 2,900 missed |

[How to turn the JSON into a comparison table](reports/README.md)
