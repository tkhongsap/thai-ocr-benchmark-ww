PYTHON ?= python3
BENCH = $(PYTHON) -B -m thai_ocr
export PDF EVIDENCE RELIABILITY ACCURACY
.PHONY: setup demo test download accuracy reliability report replay help
setup:
	@$(PYTHON) -B -c 'import sys; assert sys.version_info >= (3,9), "Python 3.9+ required"; from thai_ocr import runner; print("Ready. Live OCR uses PDFKit on macOS and PyMuPDF on Windows and Linux.")'
demo:
	$(BENCH) demo
test:
	$(PYTHON) -B -m unittest discover -v
download:
	$(BENCH) download
accuracy:
	$(BENCH) accuracy
reliability:
	@test -n "$$PDF" || { echo "Supply PDF=/path/to/file.pdf"; exit 1; }
	$(BENCH) reliability "$$PDF"
report:
	@test -n "$$RELIABILITY" && test -n "$$ACCURACY" || { echo "Supply RELIABILITY and ACCURACY summary.json paths"; exit 1; }
	$(BENCH) report "$$RELIABILITY" "$$ACCURACY"
replay:
	@test -n "$$EVIDENCE" || { echo "Supply EVIDENCE=/private/archive/root (see README)"; exit 1; }
	$(BENCH) replay "$$EVIDENCE"

help:
	@echo "make setup test demo   Check Python, run offline tests and render saved results"
	@echo "make download          Fetch and verify public ThaiOCRBench data"
	@echo "make accuracy          Preview the default accuracy comparison"
	@echo "make reliability PDF=/path/to/file.pdf   Preview OCR on a PDF"
	@echo "make report RELIABILITY=... ACCURACY=... Combine two local summaries"
	@echo "make replay EVIDENCE=...                 Verify the historical archive"
	@echo "See README.md for live commands and provider settings."
