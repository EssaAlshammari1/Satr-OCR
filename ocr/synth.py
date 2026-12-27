"""Draws Arabic and English text lines with real fonts, to train on printed text."""
import os
import random
import re

import cv2
import freetype
import numpy as np
import uharfbuzz as hb

from .config import DATASETS, MAX_WIDTH
from .image import fit_line, to_ink
from .text import ARABIC, ARABIC_DIGITS, DIGITS, LATIN, clean, segments

WINDOWS = """arial arialbd times timesbd calibri calibrib calibril cour courbd tahoma tahomabd micross segoeui segoeuib
 segoeuil seguisb andlso trado tradbdo simpo simpbdo simpfxo majalla majallab arabtype DTNASKH0
 OLDANBLD PTBLDHAD DUBAI-REGULAR DUBAI-BOLD DUBAI-LIGHT DUBAI-MEDIUM DIWANLTR DTHULUTH segoeuisl
 georgia georgiab verdana verdanab trebuc trebucbd consola consolab cambriab constan corbel candara comic comicbd pala
 palab BOOKOS GARA GOTHIC GOTHICB CENTURY framd impact Inkfree segoepr segoesc ariali timesi georgiai calibrii lucon""".split()
# Whole font families kept out of training, to measure how well unseen fonts are read.
UNSEEN = ("majalla", "segoeuisl", "dubai", "dtnaskh0", "almarai", "harmattan", "georgia", "lora", "kalam")
JOINS = set("بتثجحخسشصضطظعغفقكلمنهيئ")
SYMBOLS = "%&+*=@#_$"


class Font:
    """Draws text the way browsers and Word do: HarfBuzz joins the letters, FreeType draws them."""

    def __init__(self, path, weight=None):
        self.name = os.path.basename(path)
        self.shaper = hb.Font(hb.Face(hb.Blob.from_file_path(path)))
        self.face = freetype.Face(path)
        self.glyphs = {}
        if weight:  # one variable font file holds every weight
            axes = self.face.get_variation_info().axes
            self.face.set_var_design_coords([weight if a.tag == "wght" else a.default for a in axes])
            self.shaper.set_variations({"wght": weight})

    def can_draw(self, text):
        return all(self.shaper.get_nominal_glyph(ord(c)) for c in text)

    def glyph(self, gid, size):
        key = gid, size
        if key not in self.glyphs:
            self.face.set_pixel_sizes(0, size)
            self.face.load_glyph(gid, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
            slot = self.face.glyph
            bm = slot.bitmap
            pixels = np.array(bm.buffer, np.uint8).reshape(bm.rows, bm.pitch)[:, :bm.width] if bm.rows else None
            self.glyphs[key] = pixels, slot.bitmap_left, slot.bitmap_top
        return self.glyphs[key]

    def draw(self, text, size):
        """Ink picture of the text, or None if the font lacks a character."""
        self.shaper.scale = size * 64, size * 64
        x, placed = 0.0, []
        for start, end, ltr in segments(text):
            piece = text[start:end]
            buf = hb.Buffer()
            buf.add_str(piece)
            latin = ltr and not re.search("[٠-٩]", piece)
            buf.direction, buf.script, buf.language = "ltr" if ltr else "rtl", "Latn" if latin else "Arab", "en" if latin else "ar"
            hb.shape(self.shaper, buf)
            for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
                if info.codepoint == 0:
                    return None
                pixels, left, top = self.glyph(info.codepoint, size)
                if pixels is not None:
                    placed.append((pixels, round(x + pos.x_offset / 64) + left, -round(pos.y_offset / 64) - top))
                x += pos.x_advance / 64
        if not placed:
            return None
        m = size // 2
        x0, y0 = min(p[1] for p in placed) - m, min(p[2] for p in placed) - m
        x1 = max(p[1] + p[0].shape[1] for p in placed) + m
        y1 = max(p[2] + p[0].shape[0] for p in placed) + m
        out = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for pixels, px, py in placed:
            spot = out[py - y0:py - y0 + pixels.shape[0], px - x0:px - x0 + pixels.shape[1]]
            np.maximum(spot, pixels, out=spot)
        return out


def all_fonts(unseen):
    paths = [f"C:/Windows/Fonts/{n}.ttf" for n in WINDOWS] + sorted(str(p) for p in (DATASETS / "fonts").glob("*/*.ttf"))
    out = []
    for path in paths:
        if os.path.exists(path) and os.path.basename(path).lower().startswith(UNSEEN) == unseen:
            for weight in (400, 700) if "wght" in os.path.basename(path) else (None,):
                try:
                    out.append(Font(path, weight))
                except Exception as e:
                    print("Font skipped:", os.path.basename(path), e, flush=True)
    return out


def load_words(language, test):
    allowed = set(ARABIC) if language == "ar" else set(LATIN + "'")
    words = []
    for line in (DATASETS / "word_lists" / f"{language}_50k.txt").read_text(encoding="utf-8").splitlines():
        w = clean(line.split(" ")[0])
        if len(w) <= 14 and w.strip("'") and all(c in allowed for c in w) and (len(w) > 1 or w in ("a", "I", "i", "و")):
            words.append(w)
    words = list(dict.fromkeys(words))
    return [w for i, w in enumerate(words) if (i % 12 == 7) == test]


class LineMaker:
    def __init__(self, seed, test=False, language=None):
        self.rng = random.Random(seed)
        self.np = np.random.default_rng(seed)
        self.words = {k: load_words(k, test) for k in ("ar", "en")}
        self.language = language
        fonts = all_fonts(unseen=test)
        self.fonts = {"ar": [f for f in fonts if f.can_draw(ARABIC + ARABIC_DIGITS)], "en": [f for f in fonts if f.can_draw(LATIN + DIGITS)]}
        self.fonts["mix"] = [f for f in self.fonts["ar"] if f.can_draw(LATIN + DIGITS)]
        if not self.fonts["ar"] or not self.fonts["en"]:
            raise RuntimeError("No fonts found. Run get_data.py first.")

    def number(self, digits):
        r = self.rng
        some = lambda n: "".join(r.choice(digits) for _ in range(n))
        kind = r.random()
        if kind < 0.68:
            return some(r.choice([1, 1, 2, 2, 3, 4, 4, 5, 7, 10]))
        if kind < 0.80:
            return some(r.randint(1, 4)) + "." + some(r.randint(1, 2))
        if kind < 0.88:
            return some(r.randint(1, 2)) + "/" + some(r.randint(1, 2)) + "/" + some(r.choice([2, 4]))
        if kind < 0.94:
            return some(r.randint(1, 2)) + ":" + some(2)
        return some(r.randint(1, 3)) + "," + some(3)

    def word(self, lang, digits):
        r, words = self.rng, self.words[lang]
        k = r.random()
        if k < 0.45:
            return r.choice(words[:len(words) // 12])
        if k < 0.80:
            return r.choice(words)
        if k < 0.90:  # made-up words stop the CNN from only guessing common ones
            return "".join(r.choice(ARABIC if lang == "ar" else LATIN[:26]) for _ in range(r.randint(2, 7)))
        return self.number(digits)

    def sentence(self, lang, digits, count):
        r, out = self.rng, []
        style = r.random()
        for n in range(count):
            w = self.word(lang, digits)
            if lang == "en" and (style < 0.12 or w == "i"):
                w = w.upper()
            elif lang == "en" and (style < 0.27 or (style < 0.8 and n == 0) or r.random() < 0.05):
                w = w[:1].upper() + w[1:]
            k = r.random()
            if k < 0.10:
                w += r.choice("..,,,?!:;")
            elif k < 0.125:
                w = "(" + w + ")"
            elif k < 0.14:
                w = '"' + w + '"'
            elif k < 0.155:
                w += "-" + self.word(lang, digits)
            elif k < 0.17:
                w += r.choice(SYMBOLS) + (self.word("en", digits) if lang == "en" and r.random() < 0.5 else "")
            elif k < 0.178:
                w = "- " + w
            out.append(w)
        return " ".join(out)

    def text(self):
        """(text, which fonts suit it)"""
        r = self.rng
        lang = self.language or ("ar" if r.random() < 0.6 else "en")
        digits = ARABIC_DIGITS if lang == "ar" and r.random() < 0.65 else DIGITS
        letters = (ARABIC if lang == "ar" else LATIN) + digits
        fonts = "mix" if lang == "ar" and digits == DIGITS else lang
        kind = r.random()
        if kind < 0.05:
            return r.choice(letters), fonts
        if kind < 0.10:  # unjoined characters
            return " ".join(r.choice(letters) for _ in range(r.randint(2, 8))), fonts
        if kind < 0.18:
            return " ".join(self.number(digits) for _ in range(r.randint(1, 3))), fonts
        count = r.choice([1, 1, 2, 2, 3, 4, 5, 6, 7, 8])
        if kind < 0.27 and not self.language:  # Arabic and English in one line
            parts = [self.sentence("ar", digits, r.randint(1, 4)), self.sentence("en", DIGITS, r.randint(1, 3))]
            r.shuffle(parts)
            return clean(" ".join(parts)), "mix"
        return clean(self.sentence(lang, digits, count)), fonts

    def draw(self, text, fonts):
        r = self.rng
        drawn = text
        if r.random() < 0.04:  # stretched words: مـــرحبا
            drawn = re.sub("(.)(?=[%s])" % ARABIC, lambda m: m[1] + ("ـ" * r.randint(1, 3)
                           if m[1] in JOINS and r.random() < 0.3 else ""), text)
        size = r.choice([30, 40, 52, 64])
        for _ in range(12):
            ink = r.choice(self.fonts[fonts]).draw(drawn, size)
            if ink is not None:
                return ink
        return None

    def distort(self, ink):
        """Small camera and print imperfections."""
        r = self.rng
        h, w = ink.shape
        if r.random() < 0.6:
            ang = np.radians(r.gauss(0, 0.9 if w > 4 * h else 2.5))
            m = np.array([[1, r.gauss(0, 0.10), 0], [np.tan(ang), 1, 0]], np.float32)
            m[0, 2] = -m[0, 1] * h / 2 + 8
            m[1, 2] = -m[1, 0] * w / 2 + abs(m[1, 0]) * w / 2 + 4
            ink = cv2.warpAffine(ink, m, (w + 16, int(h + abs(m[1, 0]) * w + 8)))
        if r.random() < 0.25:
            k = np.ones((2, 2), np.uint8)
            ink = cv2.dilate(ink, k) if r.random() < 0.6 or h < 45 else cv2.erode(ink, k)
        if r.random() < 0.35:  # low-resolution scan
            s = r.uniform(21, 38) / h
            if s < 1:
                ink = cv2.resize(ink, None, fx=s * r.uniform(0.9, 1.1), fy=s, interpolation=cv2.INTER_AREA)
        if r.random() < 0.3:
            ink = cv2.GaussianBlur(ink, (0, 0), r.uniform(0.4, 1.0) * max(1, ink.shape[0] / 50))
        if r.random() < 0.35:  # printed on uneven paper, then cleaned up like a real photo
            ink = cv2.copyMakeBorder(ink, 12, 12, 16, 16, cv2.BORDER_CONSTANT, value=0)
            h, w = ink.shape
            paper = r.uniform(150, 250) + np.linspace(-1, 1, w) * r.uniform(0, 35) + np.linspace(-1, 1, h)[:, None] * r.uniform(0, 12)
            paper = np.minimum(paper, 250)  # brighter than white would erase the text
            page = paper - ink / 255.0 * r.uniform(60, 140) + self.np.normal(0, r.uniform(0, 7), ink.shape)
            page = cv2.imencode(".jpg", np.clip(page, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, r.randint(35, 95)])[1]
            ink = to_ink(cv2.imdecode(page, cv2.IMREAD_GRAYSCALE))
        top = ink.max()
        return (ink.astype(np.float32) * (255 / max(1, top))).astype(np.uint8)

    def sample(self):
        while True:
            text, fonts = self.text()
            ink = self.draw(text, fonts)
            if ink is None:
                continue
            line = fit_line(self.distort(ink), pad=self.rng.uniform(0.03, 0.16))
            if line is None or line.shape[1] > MAX_WIDTH:
                continue
            repeats = sum(a == b for a, b in zip(text, text[1:]))
            if line.shape[1] // 4 < len(text) + repeats + 1:
                continue
            return line, text
