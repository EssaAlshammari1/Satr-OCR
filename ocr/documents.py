"""Opens anything you drop on the website: pictures and PDF files, one page at a time."""
import io
import threading
import uuid
from collections import OrderedDict

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

from .image import load_colour

KEEP = 6             # how many opened documents to remember
DOTS_PER_INCH = 200  # sharp enough to read, small enough to be quick
LONGEST_SIDE = 2600
_pdf_lock = threading.Lock()  # the PDF library can only do one thing at a time


class Document:
    """Pages from one or more files, turned into pictures only when they are needed."""

    def __init__(self, files):
        self.pages = []  # (file name, file content, page number inside a PDF or None)
        for name, content in files:
            if content[:1024].find(b"%PDF-") >= 0:
                self.pages += [(name, content, n) for n in range(self._count(name, content))]
            else:
                try:
                    Image.open(io.BytesIO(content)).verify()
                except Exception:
                    raise ValueError(f"{name} can't be opened. Use a PDF or a picture (PNG, JPG, WebP, BMP, TIFF).") from None
                self.pages.append((name, content, None))
        if not self.pages:
            raise ValueError("This file has no pages.")

    @staticmethod
    def _count(name, content):
        with _pdf_lock:
            try:
                pdf = pdfium.PdfDocument(content)
            except pdfium.PdfiumError as e:
                if "password" in str(e).lower():
                    raise ValueError(f"{name} is locked with a password. Save a copy without the password first.") from None
                raise ValueError(f"{name} is damaged and can't be opened as a PDF.") from None
            try:
                return len(pdf)
            finally:
                pdf.close()

    def picture(self, n):
        """Page n as an RGB picture."""
        _, content, page_number = self.pages[n]
        if page_number is None:
            return load_colour(io.BytesIO(content))
        with _pdf_lock:
            pdf = pdfium.PdfDocument(content)
            try:
                page = pdf[page_number]
                scale = min(DOTS_PER_INCH / 72, LONGEST_SIDE / max(page.get_size()))
                bitmap = page.render(scale=scale, may_draw_forms=True)
                picture = np.array(bitmap.to_pil().convert("RGB"))
                bitmap.close()
                page.close()
                return picture
            finally:
                pdf.close()


class Shelf:
    """The last few opened documents."""

    def __init__(self):
        self.items, self.lock = OrderedDict(), threading.Lock()

    def add(self, document):
        key = uuid.uuid4().hex
        with self.lock:
            self.items[key] = document
            while len(self.items) > KEEP:
                self.items.popitem(last=False)
        return key

    def get(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
            return self.items.get(key)
