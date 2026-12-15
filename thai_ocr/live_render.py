"""The UC012 renderer and thumbnail classifiers. macOS uses PDFKit and sips; Windows and Linux use PyMuPDF."""
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from . import portable

ROTATIONS = (0, 90, 180, 270)


IMAGE_LIMIT = 18 * 1024 * 1024


THUMBS = """ObjC.import("PDFKit");
ObjC.import("AppKit");
function run(argv) {
  const doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(argv[0]));
  if (doc.isNil() || Number(doc.pageCount) !== Number(argv[1])) throw new Error("unexpected page count");
  const size = $.NSMakeSize(Number(argv[3]), Number(argv[4]));
  for (let i = 5; i < argv.length; i++) {
    const image = doc.pageAtIndex(Number(argv[i]) - 1).thumbnailOfSizeForBox(size, $.kPDFDisplayBoxMediaBox);
    const rep = $.NSBitmapImageRep.imageRepWithData(image.TIFFRepresentation);
    const data = rep.representationUsingTypeProperties($.NSBitmapImageFileTypeBMP, $.NSDictionary.dictionary);
    if (!data.writeToFileAtomically(argv[2] + "/" + argv[i] + ".bmp", true)) throw new Error("not written");
  }
  return String(argv.length - 5);
}"""


def bmp_rows(data):
    """(width, rows) of an uncompressed BMP, top row first. Each row is a list of (red, green, blue, alpha)."""
    if data[:2] != b"BM" or len(data) < 54:
        raise ValueError("The thumbnail is not a BMP.")
    start, header = struct.unpack_from("<I", data, 10)[0], struct.unpack_from("<I", data, 14)[0]
    width, height = struct.unpack_from("<ii", data, 18)
    bits, compression = struct.unpack_from("<H", data, 28)[0], struct.unpack_from("<I", data, 30)[0]
    if header < 40 or width <= 0 or height == 0 or bits not in (8, 24, 32) or compression not in (0, 3):
        raise ValueError("The thumbnail is a BMP form this tool does not read.")
    stride, size = (width * bits + 31) // 32 * 4, bits // 8
    if start + stride * abs(height) > len(data):
        raise ValueError("The thumbnail BMP is cut short.")
    palette, where = None, (2, 1, 0, None)  # byte position of red, green, blue, alpha in a pixel
    if bits == 8:
        palette = [struct.unpack_from("<BBBx", data, 14 + header + 4 * i) for i in range((start - 14 - header) // 4)]
    elif compression == 3:
        if bits != 32 or len(data) < 70:
            raise ValueError("The thumbnail is a BMP form this tool does not read.")
        masks = struct.unpack_from("<4I", data, 54)
        shifts = {0xFF: 0, 0xFF00: 1, 0xFF0000: 2, 0xFF000000: 3}
        if any(m not in shifts for m in masks[:3]) or (header >= 56 and masks[3] not in (0, *shifts)):
            raise ValueError("The thumbnail is a BMP form this tool does not read.")
        where = tuple(shifts[m] for m in masks[:3]) + ((shifts[masks[3]],) if header >= 56 and masks[3] else (None,))
    rows = []
    for index in range(abs(height)):
        line = data[start + index * stride:start + index * stride + width * size]
        if palette is not None:
            if max(line) >= len(palette):
                raise ValueError("The thumbnail BMP names a colour outside its palette.")
            rows.append([(palette[v][2], palette[v][1], palette[v][0], 255) for v in line])
        else:
            red, green, blue = (line[where[k]::size] for k in range(3))
            alpha = line[where[3]::size] if where[3] is not None else bytes([255]) * width
            rows.append(list(zip(red, green, blue, alpha)))
    return width, rows if height < 0 else rows[::-1]


def ink_share(data, settings):
    """Share of pixel rows that hold ink. A row counts when more than ink_columns_over of per_columns columns
    are darker than dark_below. Transparent pixels count as white paper."""
    width, rows = bmp_rows(data)
    dark, over, per = settings["dark_below"], settings["ink_columns_over"], settings["per_columns"]
    inked = 0
    for row in rows:
        count = sum((299 * r + 587 * g + 114 * b) * a + 255000 * (255 - a) < dark * 255000 for r, g, b, a in row)
        inked += count * per > over * width
    return round(inked / len(rows), 4)


def line_direction(data, settings):
    """How much more the ink varies down the page than across it. Upright text makes rows alternate between
    ink and paper, so the figure is well above 1; text printed sideways makes the columns alternate instead.
    Each profile's figure is the mean step between neighbouring rows (or columns), relative to its mean."""
    width, rows = bmp_rows(data)
    dark = settings["dark_below"]
    down, across = [0] * len(rows), [0] * width
    for y, row in enumerate(rows):
        for x, (r, g, b, a) in enumerate(row):
            if (299 * r + 587 * g + 114 * b) * a + 255000 * (255 - a) < dark * 255000:
                down[y] += 1
                across[x] += 1

    def rough(profile):
        mean = sum(profile) / len(profile)
        return sum(abs(profile[i] - profile[i - 1]) for i in range(1, len(profile))) / len(profile) / mean if mean else 0

    return round(rough(down) / rough(across), 3) if rough(across) else 0.0


def direction_pages(pdf, total, numbers, settings):
    """{page number: line direction} from larger thumbnails. Used only when page_type has upright settings."""
    sized = dict(settings, thumb_width=settings["upright"]["thumb_width"],
                 thumb_height=settings["upright"]["thumb_height"])
    return measure_pages(pdf, total, numbers, sized, line_direction)


def measure_pages(pdf, total, numbers, settings, reader=ink_share):
    """{page number: ink share} for pages of one PDF, from PDFKit thumbnails written to a private temporary
    folder that is removed after. The same function measures a whole document and a single-page PDF."""
    if portable.active():
        images = portable.thumbnails(pdf, total, numbers, settings["thumb_width"], settings["thumb_height"])
        return {number: reader(image, settings) for number, image in images.items()}
    if sys.platform != "darwin":
        raise ValueError("The page-type measure needs macOS PDFKit (osascript).")
    found = {}
    with tempfile.TemporaryDirectory(prefix="uc012-thumbs-") as folder:
        os.chmod(folder, 0o700)
        for first in range(0, len(numbers), 100):
            batch = [str(n) for n in numbers[first:first + 100]]
            done = subprocess.run(["/usr/bin/osascript", "-l", "JavaScript", "-e", THUMBS, str(pdf), str(total),
                                   folder, str(settings["thumb_width"]), str(settings["thumb_height"])] + batch,
                                  capture_output=True, text=True, timeout=600)
            if done.returncode or done.stdout.strip() != str(len(batch)):
                raise ValueError(f"PDFKit could not make the thumbnails (exit {done.returncode}).")
            for name in batch:
                path = Path(folder) / f"{name}.bmp"
                found[int(name)] = reader(path.read_bytes(), settings)
                path.unlink()
    return found


def turn(rotate):
    """The sips arguments that turn the page `rotate` degrees clockwise. Empty for 0, so the command is unchanged."""
    if rotate not in ROTATIONS:
        raise ValueError("A page can only be turned 0, 90, 180 or 270 degrees.")
    return ["-r", str(rotate)] if rotate else []


def render_page(pdf, long_side, settings, rotate=0):
    """The page as JPEG bytes, made with macOS sips in a private temporary folder that is removed after. With
    rotate the whole page is turned that many degrees clockwise; the long side stays `long_side`."""
    if portable.active():
        turn(rotate)
        return portable.page_jpeg(pdf, long_side, settings["quality"], rotate)
    with tempfile.TemporaryDirectory(prefix="uc012-pipe-") as folder:
        os.chmod(folder, 0o700)
        target = Path(folder) / "page.jpg"
        done = subprocess.run([settings["tool"], "-s", "format", settings["format"], "-s", "formatOptions",
                               str(settings["quality"]), "-Z", str(long_side)] + turn(rotate)
                              + [str(pdf), "--out", str(target)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        if done.returncode or not target.is_file():
            raise ValueError("The page could not be turned into an image.")
        return target.read_bytes()


def half_rows(height, overlap):
    """(rows in one half, first row of the bottom half) for a page `height` pixels tall."""
    tall = min(height, math.ceil(height * (0.5 + overlap / 2)))
    return tall, height - tall


def crop_bmp(data, first, count):
    """Rows first..first+count of an uncompressed BMP, counted from the top, as a new BMP of the same form."""
    if data[:2] != b"BM" or len(data) < 54:
        raise ValueError("The page image is not a BMP.")
    start = struct.unpack_from("<I", data, 10)[0]
    width, height = struct.unpack_from("<ii", data, 18)
    bits, compression = struct.unpack_from("<H", data, 28)[0], struct.unpack_from("<I", data, 30)[0]
    stride, rows = (width * bits + 31) // 32 * 4, abs(height)
    if width <= 0 or bits not in (8, 24, 32) or compression not in (0, 3) or start + stride * rows > len(data) \
            or first < 0 or count < 1 or first + count > rows:
        raise ValueError("The page image is a BMP form this tool does not split.")
    skip = first if height < 0 else rows - first - count  # a positive height stores the bottom row first
    body = data[start + skip * stride:start + (skip + count) * stride]
    head = bytearray(data[:start])
    struct.pack_into("<I", head, 2, start + len(body))
    struct.pack_into("<i", head, 22, count if height > 0 else -count)
    struct.pack_into("<I", head, 34, len(body))
    return bytes(head) + body


def render_half(pdf, part, long_side, overlap, settings, rotate=0):
    """The top or bottom of the page as JPEG bytes. The page is rendered to an uncompressed BMP, the rows are
    cut here, and sips compresses the half once. Both halves hold the middle strip: `overlap` is its share of
    the page height. (sips --cropOffset ignores an offset of 0, so the cut is not left to it.) With rotate the
    page is turned first and then cut, so top and bottom are those of the turned page."""
    if portable.active():
        turn(rotate)
        return portable.half_jpeg(pdf, part, long_side, settings["quality"], rotate,
                                  lambda height: half_rows(height, overlap))
    with tempfile.TemporaryDirectory(prefix="uc012-pipe-") as folder:
        os.chmod(folder, 0o700)
        full, half, target = (Path(folder) / name for name in ("page.bmp", "half.bmp", "half.jpg"))
        done = subprocess.run([settings["tool"], "-s", "format", "bmp", "-Z", str(long_side)] + turn(rotate)
                              + [str(pdf), "--out", str(full)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        if done.returncode or not full.is_file():
            raise ValueError("The page could not be turned into an image.")
        data = full.read_bytes()
        tall, offset = half_rows(abs(struct.unpack_from("<i", data, 22)[0]) if len(data) >= 26 else 0, overlap)
        half.write_bytes(crop_bmp(data, 0 if part == "top" else offset, tall))
        done = subprocess.run([settings["tool"], "-s", "format", settings["format"], "-s", "formatOptions",
                               str(settings["quality"]), str(half), "--out", str(target)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        if done.returncode or not target.is_file():
            raise ValueError("The page could not be split into halves.")
        return target.read_bytes()


def jpeg_size(data):
    """(width, height) from the first JPEG frame header."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("The page image is not a JPEG.")
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            i += 2
            continue
        length = int.from_bytes(data[i + 2:i + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        i += 2 + length
    raise ValueError("The page image has no readable size.")


def image_for(pdf, step, settings, part="whole"):
    size, rotate = step["long_side"], step.get("rotate", 0)
    if part == "whole":
        image = render_page(pdf, size, settings, rotate)
    else:
        image = render_half(pdf, part, size, step["overlap"], settings, rotate)
    if len(image) > IMAGE_LIMIT:
        raise ValueError("Page exceeds the image size limit.")
    jpeg_size(image)
    return image
