"""The handwritten pages dataset (sedra-hugface/arabic-handwritten-ocr-eval).

Each page is a scanned form with one handwritten paragraph, and one label for the
whole paragraph. The CNN learns from single lines, so this file
  1. cuts out the writing area and its lines,
  2. repairs labels where "لا" was scrambled into "ال",
  3. works out which words are on which line (align), using the current model.
"""
import multiprocessing as mp
import re

import cv2
import numpy as np

from .config import DATASETS, MAX_WIDTH
from .image import find_lines, fit_line
from .text import clean

FOLDER = DATASETS / "arabic_handwriting_pages"
SPLITS = ("train", "validation", "test")


# ---------- labels ----------
class LabelFixer:
    def __init__(self, texts):
        self.known = {clean(l.split(" ")[0]) for l in (DATASETS / "word_lists" / "ar_50k.txt").read_text(encoding="utf-8").splitlines()}
        counts = {}
        for t in texts:
            for w in re.findall("[ء-ي]+", clean(t)):
                counts[w] = counts.get(w, 0) + 1
        self.counts = counts

    def _seen(self, w):
        """Is this a real word, also without a common prefix?"""
        if w in self.known:
            return True
        return any(w.startswith(p) and len(w) - len(p) >= 3 and w[len(p):] in self.known
                   for p in ("ال", "وال", "بال", "لل", "و", "ب", "ل", "ف", "ولل", "كال", "فال"))

    def word(self, w):
        if w == "ال":
            return "لا"
        if w.startswith(("اإل", "األ", "اآل")):       # اإلنترنت -> الإنترنت
            w = "ال" + w[1] + w[3:]
        w = re.sub("^([وبفك]|)ا([إأآ])ل", r"\1ال\2", w)  # واألفراد -> والأفراد
        w = re.sub("^(و|)ل([إأآ])ل", r"\1لل\2", w) if not self._seen(w) else w  # لألفراد -> للأفراد
        if self._seen(w):
            return w
        # Try turning each inner "ال" back into "لا", and accept only real words.
        spots = [m.start() for m in re.finditer("(?=[اأإآ]ل)", w)]
        for i in spots:
            if i == 0 and len(w) < 6:  # short words such as الري are fine as they are
                continue
            fixed = w[:i] + "ل" + w[i] + w[i + 2:]
            if self._seen(fixed) or self.counts.get(fixed, 0) > self.counts.get(w, 0):
                return fixed
        return w

    def text(self, t):
        # Parts of some paragraphs were stored backwards, letter by letter: ىلع -> على
        out, run = [], []

        def close():
            backwards = sum(self._backwards(w) for w in run)
            out.extend(" ".join(run)[::-1].split() if backwards >= 2 else run)
            run.clear()

        for w in clean(t).split():
            core = re.sub("[^ء-ي]", "", w)
            if len(core) >= 3 and self._seen(self.word(core)) and not self._backwards(w):
                close()
                out.append(w)
            else:
                run.append(w)
        close()
        return re.sub("[ء-ي]+", lambda m: self.word(m[0]), " ".join(out))

    def _backwards(self, w):
        w = re.sub("[^ء-ي]", "", w)
        return len(w) >= 3 and not self._seen(self.word(w)) and self._seen(self.word(w[::-1]))


# ---------- pages ----------
def writing_area(gray):
    """Crop away the printed header, the dotted line and the side bars."""
    h, w = gray.shape
    f = 1240 / w
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    local = cv2.GaussianBlur(small, (0, 0), 25)
    dark = (small.astype(np.int16) < local.astype(np.int16) - 14).astype(np.uint8)
    # side bars: long, nearly vertical strokes
    tall = cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((25, 3), np.uint8)),
                            cv2.MORPH_OPEN, np.ones((120, 1), np.uint8))
    n, _, stats, mid = cv2.connectedComponentsWithStats(tall)
    left, right = int(sw * 0.02), int(sw * 0.98)
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if bh > sh * 0.3 and bw < sw * 0.12:
            if mid[i][0] < sw * 0.35:
                left = max(left, x + bw + 4)
            elif mid[i][0] > sw * 0.65:
                right = min(right, x - 4)
    # dotted line under the header: a wide flat row of dots
    band = dark[:int(sh * 0.42), left:right]
    flat = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((3, 21), np.uint8))
    flat = cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((1, 120), np.uint8))
    flat = cv2.dilate(flat, np.ones((9, 41), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(flat)
    lines = [(s[1] + s[3], s) for s in stats[1:] if s[2] > sw * 0.28 and s[3] < sh * 0.05]
    if not lines:
        return None
    top = min(lines, key=lambda s: s[0])[0] - 2
    bottom = int(sh * 0.93)
    return gray[int(top / f):int(bottom / f), int(left / f):int(right / f)]


def page_lines(gray):
    """Ink pictures of the lines, from top to bottom."""
    area = writing_area(gray)
    if area is None or min(area.shape) < 100:
        return []
    f = min(1.0, 1500 / area.shape[1])
    area = cv2.resize(area, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    _, ink, boxes = find_lines(area)
    if not boxes:
        return []
    # Pieces side by side belong to one handwritten line.
    rows = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        mid = (b[1] + b[3]) / 2
        if rows and rows[-1][1] < mid < rows[-1][3] and (b[0] >= rows[-1][2] or b[2] <= rows[-1][0]):
            r = rows[-1]
            rows[-1] = [min(r[0], b[0]), min(r[1], b[1]), max(r[2], b[2]), max(r[3], b[3])]
        else:
            rows.append(list(b))
    out = []
    for x0, y0, x1, y1 in rows:
        if y1 - y0 < 14 or x1 - x0 < 30:
            continue
        out.append(ink[y0:y1, x0:x1])
    return out


def align(model, chars, pictures, text, strict):
    """Decide which words belong to which line.

    Tries every sensible run of words on every line, asks the CNN how well each one fits,
    and picks the best way to spread the whole paragraph over the page (dynamic programming).
    Returns [(ink picture, text, misfit)] for lines that fit well; `strict` is the worst allowed misfit per character.
    """
    import torch
    import torch.nn.functional as F
    from .text import flip
    words = text.split()
    pairs = [(p, fit_line(p, height=model.shape["height"])) for p in pictures]
    pictures, lines = [p for p, l in pairs if l is not None], [l for _, l in pairs if l is not None]
    if not lines or not words:
        return []
    device = next(model.parameters()).device
    ids = {c: i + 1 for i, c in enumerate(chars)}
    n_words = len(words)
    ends = np.cumsum([len(w) + 1 for w in words])
    size = lambda a, b: int(ends[b - 1] - (ends[a - 1] if a else 0) - 1)  # characters in words[a:b]
    density = len(text) / sum(l.shape[1] for l in lines)
    skip_word = [5.0 * (len(w) + 1) for w in words]
    best = np.concatenate([[0], np.cumsum(skip_word)])
    back = []
    for line in lines:
        x = torch.from_numpy(line).to(device).float()[None, None] / 255
        x = F.pad(x, (0, -x.shape[3] % 8))
        with torch.no_grad():
            logp = model(x).float().log_softmax(1).permute(2, 0, 1)
        expect = density * line.shape[1]
        spans = [(a, b) for a in range(n_words) for b in range(a + 1, n_words + 1) if 0.45 * expect <= size(a, b) <= 2.2 * expect]
        costs = {}
        for k in range(0, len(spans), 512):
            part = spans[k:k + 512]
            targets = [[ids[c] for c in flip(" ".join(words[a:b])) if c in ids] for a, b in part]
            nll = F.ctc_loss(logp.expand(-1, len(part), -1), torch.tensor([c for t in targets for c in t], device=device),
                             torch.full((len(part),), logp.shape[0]), torch.tensor([len(t) for t in targets]),
                             reduction="none", zero_infinity=False).cpu().numpy()
            for (a, b), v in zip(part, nll):
                if np.isfinite(v):
                    costs[a, b] = float(v), float(v) + 3 * ((size(a, b) - expect) / (0.25 * expect)) ** 2
        new = best + 2.2 * expect  # leave this line out (header, page number, scribble)
        choice = [None] * (n_words + 1)
        for (a, b), (_, c) in costs.items():
            if best[a] + c < new[b]:
                new[b], choice[b] = best[a] + c, a
        skipped = [False] * (n_words + 1)
        for b in range(1, n_words + 1):
            if new[b - 1] + skip_word[b - 1] < new[b]:
                new[b], skipped[b] = new[b - 1] + skip_word[b - 1], True
        back.append((choice, skipped, costs))
        best = new
    out, b = [], n_words
    for picture, (choice, skipped, costs) in zip(pictures[::-1], back[::-1]):
        while b > 0 and skipped[b]:
            b -= 1
        if choice[b] is not None:
            a = choice[b]
            if costs[a, b][0] / size(a, b) <= strict:
                out.append((picture, " ".join(words[a:b]), costs[a, b][0] / size(a, b)))
            b = a
    return out[::-1]


def _job(args):
    raw, text = args
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    return page_lines(gray), text


def read_pages(progress=lambda f: None):
    """{split: [(lines, repaired paragraph)]}"""
    import pyarrow.parquet as pq
    from .data import WORKERS
    texts = [t for s in SPLITS for t in pq.read_table(FOLDER / f"{s}.parquet", columns=["text"])["text"].to_pylist()]
    fixer = LabelFixer(texts)
    out = {}
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for n, s in enumerate(SPLITS):
            rows = pq.read_table(FOLDER / f"{s}.parquet").to_pylist()
            out[s] = pool.map(_job, [(r["image"]["bytes"], fixer.text(r["text"])) for r in rows], chunksize=4)
            progress((n + 1) / len(SPLITS))
    return out


def labelled_lines(model, chars, progress=lambda f: None):
    """(training lines, test lines), each [(line, text)]. The dataset's test pages are never trained on."""
    pages = read_pages(progress)

    def match(split):
        found = [(fit_line(p), t) for pictures, text in pages[split] for p, t, _ in align(model, chars, pictures, text, strict=5.0)]
        return [(line, t) for line, t in found if line is not None and line.shape[1] <= MAX_WIDTH]

    return match("train") + match("validation"), match("test")
