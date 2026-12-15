"""PDF splitting and page images on Windows and Linux, using PyMuPDF.

macOS keeps PDFKit and sips, so recorded runs stay reproducible. Set THAI_OCR_RENDERER=portable to use
this module on a Mac too, for example to compare a Mac run with a Windows run on identical images.
"""
import math
import os
import struct
import sys
from threading import Lock

LOCK = Lock()  # MuPDF is not safe to call from several threads at once.
CHOICES = ("", "macos", "portable")


def active():
    """True when page work goes through PyMuPDF instead of the macOS tools."""
    choice = os.environ.get("THAI_OCR_RENDERER", "").strip().lower()
    if choice not in CHOICES:
        raise ValueError("Set THAI_OCR_RENDERER to macos or portable, or leave it unset.")
    if choice == "macos" and sys.platform != "darwin":
        raise ValueError("THAI_OCR_RENDERER=macos needs a Mac. Leave it unset on Windows and Linux.")
    return choice == "portable" or (not choice and sys.platform != "darwin")


def _fitz():
    try:
        import pymupdf
        return pymupdf
    except ImportError:
        pass
    try:
        import fitz
        return fitz
    except ImportError:
        raise ValueError("PyMuPDF is missing. Install it with: python -m pip install pymupdf") from None


def _open(fitz, pdf):
    doc = fitz.open(str(pdf))
    if doc.needs_pass or doc.page_count < 1:
        doc.close()
        raise ValueError("Expected a readable PDF with at least one page.")
    return doc


def split(pdf, folder):
    """Write each page of `pdf` as folder/<number>.pdf and return the page count. No text is extracted."""
    fitz = _fitz()
    with LOCK:
        doc = _open(fitz, pdf)
        try:
            for index in range(doc.page_count):
                page = fitz.open()
                page.insert_pdf(doc, from_page=index, to_page=index)
                page.save(str(folder / f"{index + 1}.pdf"))
                page.close()
            return doc.page_count
        finally:
            doc.close()


def image_pdf(image, target):
    """Wrap one image file in a one-page PDF."""
    fitz = _fitz()
    with LOCK:
        picture = fitz.open(str(image))
        try:
            data = picture.convert_to_pdf()
        finally:
            picture.close()
    target.write_bytes(data)


def bmp(width, height, samples):
    """An uncompressed 24-bit BMP from top-down RGB bytes, the form live_render.bmp_rows reads."""
    stride = (width * 3 + 3) // 4 * 4
    pad = bytes(stride - width * 3)
    body = bytearray()
    for row in range(height - 1, -1, -1):  # a positive height stores the bottom row first
        line = bytearray(samples[row * width * 3:(row + 1) * width * 3])
        line[0::3], line[2::3] = line[2::3], line[0::3]  # RGB to BGR
        body += line + pad
    head = struct.pack("<2sIHHI", b"BM", 54 + len(body), 0, 0, 54)
    info = struct.pack("<IiiHHIIiiII", 40, width, height, 1, 24, 0, len(body), 2835, 2835, 0, 0)
    return head + info + bytes(body)


def _pixmap(fitz, page, scale, rotate=0):
    """The page on white paper. `rotate` turns it that many degrees clockwise, like sips -r."""
    return page.get_pixmap(matrix=fitz.Matrix(scale, scale).prerotate(rotate), colorspace=fitz.csRGB, alpha=False)


def thumbnails(pdf, total, numbers, width, height):
    """{page number: BMP bytes}. Each page is scaled to fit inside width x height, as a PDFKit thumbnail is."""
    fitz = _fitz()
    found = {}
    with LOCK:
        doc = _open(fitz, pdf)
        try:
            if doc.page_count != total:
                raise ValueError("Unexpected page count.")
            for number in numbers:
                page = doc[number - 1]
                scale = min(width / page.rect.width, height / page.rect.height)
                pix = _pixmap(fitz, page, scale)
                found[number] = bmp(pix.width, pix.height, pix.samples)
        finally:
            doc.close()
    return found


# sips "formatOptions" is not the usual JPEG quality scale: its 88 writes much finer images than quality 88
# elsewhere. These pairs (sips value, matching standard quality) were measured on macOS by comparing the
# quantisation tables of both encoders, so that a page weighs the same for the OCR model on every platform.
SIPS_QUALITY = ((50, 79), (60, 86), (70, 91), (80, 94), (88, 95), (95, 96), (100, 100))


def jpeg_quality(sips):
    """The standard JPEG quality that matches a sips formatOptions value."""
    low = SIPS_QUALITY[0]
    if sips <= low[0]:
        return max(1, round(sips + low[1] - low[0]))
    for high in SIPS_QUALITY[1:]:
        if sips <= high[0]:
            return round(low[1] + (high[1] - low[1]) * (sips - low[0]) / (high[0] - low[0]))
        low = high
    return 100


def _render(fitz, pdf, long_side, rotate):
    """The first page with its longer side exactly `long_side` pixels and the other side rounded to the nearest
    pixel, which is the size sips gives. The two sides are scaled separately to land on whole pixels."""
    doc = _open(fitz, pdf)
    try:
        page = doc[0]
        wide, tall = page.rect.width, page.rect.height
        scale = long_side / max(wide, tall)
        width = long_side if wide >= tall else max(1, math.floor(wide * scale + 0.5))
        height = long_side if tall > wide else max(1, math.floor(tall * scale + 0.5))
        matrix = fitz.Matrix(width / wide, height / tall) * fitz.Matrix(rotate)  # scale, then turn clockwise
        return page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB, alpha=False)
    finally:
        doc.close()


def page_jpeg(pdf, long_side, quality, rotate=0):
    """The first page as JPEG bytes with its longer side `long_side` pixels. `quality` is a sips value."""
    fitz = _fitz()
    with LOCK:
        return _render(fitz, pdf, long_side, rotate).tobytes("jpeg", jpg_quality=jpeg_quality(quality))


def half_jpeg(pdf, part, long_side, quality, rotate, rows):
    """The top or bottom of the turned page. rows(height) returns (rows in one half, first row of the bottom)."""
    fitz = _fitz()
    with LOCK:
        pix = _render(fitz, pdf, long_side, rotate)
        tall, offset = rows(pix.height)
        first = 0 if part == "top" else offset
        box = fitz.IRect(pix.x, pix.y + first, pix.x + pix.width, pix.y + first + tall)
        half = fitz.Pixmap(pix.colorspace, box, False)
        half.copy(pix, box)
        return half.tobytes("jpeg", jpg_quality=jpeg_quality(quality))
