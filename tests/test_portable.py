"""Offline tests of the Windows and Linux page renderer. Synthetic pages only."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from thai_ocr import live_render, portable

try:
    fitz = portable._fitz()
except ValueError:
    fitz = None


class Choice(unittest.TestCase):
    def test_default_follows_the_platform_and_can_be_forced(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(portable.active(), sys.platform != "darwin")
        with patch.dict(os.environ, {"THAI_OCR_RENDERER": "portable"}):
            self.assertTrue(portable.active())
        with patch.dict(os.environ, {"THAI_OCR_RENDERER": "sips"}), self.assertRaises(ValueError):
            portable.active()
        with patch.dict(os.environ, {"THAI_OCR_RENDERER": "macos"}), patch.object(portable.sys, "platform", "win32"), \
                self.assertRaisesRegex(ValueError, "needs a Mac"):
            portable.active()

    def test_sips_quality_maps_to_the_standard_scale(self):
        self.assertEqual(portable.jpeg_quality(88), 95)
        self.assertEqual([portable.jpeg_quality(q) for q in (0, 50, 55, 100, 120)], [29, 79, 82, 100, 100])
        values = [portable.jpeg_quality(q) for q in range(0, 101)]
        self.assertEqual(values, sorted(values))

    def test_bmp_is_read_back_pixel_for_pixel(self):
        samples = bytes([255, 0, 0, 0, 255, 0, 0, 0, 255,   10, 20, 30, 40, 50, 60, 70, 80, 90])
        width, rows = live_render.bmp_rows(portable.bmp(3, 2, samples))
        self.assertEqual(width, 3)
        self.assertEqual(rows[0], [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)])
        self.assertEqual(rows[1], [(10, 20, 30, 255), (40, 50, 60, 255), (70, 80, 90, 255)])


@unittest.skipUnless(fitz, "the Windows and Linux renderer needs PyMuPDF")
class Pages(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        doc = fitz.open()
        for mark in ((0, 0, 0), (1, 0, 0)):
            page = doc.new_page(width=300, height=600)
            page.draw_rect(fitz.Rect(0, 0, 300, 150), color=mark, fill=mark)  # ink in the top quarter only
        self.pdf = self.folder / "two pages.pdf"
        doc.save(str(self.pdf))
        doc.close()

    def pixel(self, jpeg, x, y):
        pix = fitz.Pixmap(jpeg)
        return pix.pixel(x, y)

    def test_split_keeps_page_order(self):
        self.assertEqual(portable.split(self.pdf, self.folder), 2)
        for number, dark in ((1, True), (2, False)):
            page = self.folder / f"{number}.pdf"
            self.assertTrue(page.read_bytes().startswith(b"%PDF-"))
            red = self.pixel(portable.page_jpeg(page, 600, 88), 10, 10)[0]
            self.assertEqual(red < 128, dark)

    def test_long_side_and_clockwise_rotation(self):
        portable.split(self.pdf, self.folder)
        page = self.folder / "1.pdf"
        upright = portable.page_jpeg(page, 600, 88)
        self.assertEqual(live_render.jpeg_size(upright), (300, 600))
        self.assertLess(self.pixel(upright, 150, 50)[0], 60)     # ink at the top
        self.assertGreater(self.pixel(upright, 150, 550)[0], 200)
        turned = portable.page_jpeg(page, 600, 88, 90)             # clockwise: the top moves to the right
        self.assertEqual(live_render.jpeg_size(turned), (600, 300))
        self.assertLess(self.pixel(turned, 550, 150)[0], 60)
        self.assertGreater(self.pixel(turned, 50, 150)[0], 200)
        flipped = portable.page_jpeg(page, 600, 88, 180)
        self.assertLess(self.pixel(flipped, 150, 550)[0], 60)

    def test_short_side_rounds_to_the_nearest_pixel(self):
        doc = fitz.open()
        doc.new_page(width=595.2, height=841.68)   # 1188.02 wide at 1680 tall
        doc.new_page(width=1284, height=721)       # 943.36 tall at 1680 wide
        doc.new_page(width=1414, height=2000)      # 1187.76 wide at 1680 tall
        whole = self.folder / "sizes.pdf"
        doc.save(str(whole))
        doc.close()
        portable.split(whole, self.folder)
        sizes = [live_render.jpeg_size(portable.page_jpeg(self.folder / f"{n}.pdf", 1680, 88)) for n in (1, 2, 3)]
        self.assertEqual(sizes, [(1188, 1680), (1680, 943), (1188, 1680)])
        turned = live_render.jpeg_size(portable.page_jpeg(self.folder / "1.pdf", 1680, 88, 270))
        self.assertEqual(turned, (1680, 1188))

    def test_halves_share_the_middle_strip(self):
        portable.split(self.pdf, self.folder)
        page = self.folder / "1.pdf"
        settings = {"quality": 88, "tool": "unused", "format": "jpeg"}
        with patch.dict(os.environ, {"THAI_OCR_RENDERER": "portable"}):
            top = live_render.render_half(page, "top", 600, 0.1, settings)
            bottom = live_render.render_half(page, "bottom", 600, 0.1, settings)
            whole = live_render.render_page(page, 600, settings)
        self.assertEqual(live_render.jpeg_size(whole), (300, 600))
        self.assertEqual(live_render.jpeg_size(top), (300, 330))
        self.assertEqual(live_render.jpeg_size(bottom), (300, 330))
        self.assertLess(self.pixel(top, 150, 50)[0], 60)
        self.assertGreater(self.pixel(bottom, 150, 50)[0], 200)

    def test_thumbnail_measures_match_the_page(self):
        settings = {"thumb_width": 200, "thumb_height": 283, "dark_below": 160, "ink_columns_over": 2,
                    "per_columns": 200}
        with patch.dict(os.environ, {"THAI_OCR_RENDERER": "portable"}):
            share = live_render.measure_pages(self.pdf, 2, [1, 2], settings)
        self.assertAlmostEqual(share[1], 0.25, delta=0.02)   # the black quarter
        self.assertAlmostEqual(share[2], 0.25, delta=0.02)   # pure red is darker than the threshold too
        with self.assertRaisesRegex(ValueError, "page count"):
            portable.thumbnails(self.pdf, 3, [1], 200, 283)

    def test_image_becomes_a_one_page_pdf(self):
        portable.split(self.pdf, self.folder)
        picture = self.folder / "scan.jpg"
        picture.write_bytes(portable.page_jpeg(self.folder / "1.pdf", 600, 88))
        target = self.folder / "scan.pdf"
        portable.image_pdf(picture, target)
        self.assertEqual(live_render.jpeg_size(portable.page_jpeg(target, 600, 88)), (300, 600))
        self.assertLess(self.pixel(portable.page_jpeg(target, 600, 88), 150, 50)[0], 60)
