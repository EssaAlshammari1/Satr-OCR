"""Gets every dataset ready for training.

    python get_data.py        download what is missing and prepare everything

The datasets themselves, and where they come from, are listed in download.py.

Originals are in  essa-ocr/datasets/<name>,  prepared copies in  essa-ocr/cache.
"""
import json
import multiprocessing as mp
import os
import sys

import cv2
import numpy as np

from .config import CACHE, DATASETS, HEIGHT, MAX_WIDTH, MODEL_FILE
from .download import download_all, download_documents
from .image import crop_to_line, fit_line
from .synth import LineMaker
from .text import BASE_CHARS, tidy
from .zipdata import read_unique

WORKERS = max(1, min(4, (os.cpu_count() or 2) - 2))  # leave room for other apps
CHUNK = 1000
VERSION = 4  # raise this when lines are prepared differently, so they are made again
DRAWN_LINES = 160_000

# name: (what people see, lines per training pass, lines per quick update, is it real handwriting)
SOURCES = {
    "drawn_ar": ("Printed Arabic", 36_000, 7_000, False),
    "drawn_en": ("Printed English", 24_000, 5_000, False),
    "kaggle": ("Kaggle letters and digits", 8_000, 3_500, False),
    "iam": ("English handwriting (IAM)", 13_000, 3_000, True),
    "khatt": ("Arabic handwriting (KHATT)", 10_000, 2_500, True),
    "muharaf": ("Arabic letters and manuscripts (Muharaf)", 22_000, 4_000, True),
    "pages": ("Arabic handwritten pages", 3_000, 1_500, True),
}
FOLDERS = {"iam": "english_handwriting_iam", "khatt": "arabic_handwriting_khatt", "muharaf": "arabic_handwriting_muharaf"}


class Lines:
    """Many variable-width line pictures stored in one flat file."""

    def __init__(self, pixels, widths, texts, starts=None):
        self.pixels, self.widths, self.texts = pixels, np.asarray(widths, np.int64), texts
        self.starts = np.concatenate([[0], np.cumsum(self.widths * HEIGHT)[:-1]]).astype(np.int64) if starts is None else np.asarray(starts, np.int64)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        s, w = self.starts[i], self.widths[i]
        return self.pixels[s:s + w * HEIGHT].reshape(HEIGHT, w)

    def pick(self, idx):
        """Only these lines, without copying the pictures."""
        idx = np.asarray(idx, np.int64)
        return Lines(self.pixels, self.widths[idx], [self.texts[i] for i in idx], self.starts[idx])

    @classmethod
    def of(cls, items):
        pixels = np.concatenate([im.ravel() for im, _ in items]) if items else np.zeros(0, np.uint8)
        return cls(pixels, [im.shape[1] for im, _ in items], [t for _, t in items])


def _file(name, part, kind):
    return CACHE / f"v{VERSION}_{name}_{part}.{kind}"


def ready(name, part="test"):
    return _file(name, part, "json").exists()


def load(name, part):
    meta = json.loads(_file(name, part, "json").read_text(encoding="utf-8"))
    return Lines(np.memmap(_file(name, part, "bin"), np.uint8, "r"), meta["widths"], meta["texts"])


def save(name, part, chunks):
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = _file(name, part, f"{os.getpid()}.tmp")
    widths, texts = [], []
    with open(tmp, "wb") as f:
        for c in chunks:
            f.write(c.pixels.tobytes())
            widths += c.widths.tolist()
            texts += c.texts
    if not texts:
        tmp.unlink()
        raise RuntimeError(f"No usable lines found for {name}")
    tmp.replace(_file(name, part, "bin"))
    _file(name, part, "json").write_text(json.dumps({"widths": widths, "texts": texts}, ensure_ascii=False), encoding="utf-8")
    return len(texts)


# ---------- drawn text ----------
def _draw(job):
    seed, count, test, language = job
    maker = LineMaker(seed, test, language)
    return Lines.of([maker.sample() for _ in range(count)])


def draw_lines(count, seed=0, test=False, language=None, progress=None):
    """Draw `count` lines on several CPU cores, yielding chunks."""
    jobs = [(seed + i, min(CHUNK, count - i * CHUNK), test, language) for i in range(-(-count // CHUNK))]
    with mp.get_context("spawn").Pool(min(WORKERS, len(jobs))) as pool:
        for n, part in enumerate(pool.imap_unordered(_draw, jobs)):
            if progress:
                progress((n + 1) / len(jobs))
            yield part


# ---------- real data ----------
def fits(line, text):
    """Is the picture wide enough for the CNN to output this text?"""
    repeats = sum(a == b for a, b in zip(text, text[1:]))
    return line is not None and line.shape[1] <= MAX_WIDTH and line.shape[1] // 4 >= len(text) + repeats + 1


def _crop(job):
    raw, text = job
    foreign = any("\u00c0" <= c <= "\u024f" for c in text or "")  # accented letters: French and others
    text = tidy(text or "")
    # Only Arabic and English. "#" marks crossed-out words in KHATT.
    if not text or foreign or "#" in text or any(c not in BASE_CHARS for c in text):
        return None
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    line = crop_to_line(gray) if gray is not None and min(gray.shape) >= 3 else None
    return (line, text) if fits(line, text) else None


def _line_dataset(name, pool, progress):
    import pyarrow.parquet as pq
    files = sorted((DATASETS / FOLDERS[name]).glob("*.parquet"))
    for part in ("train", "test"):
        chosen = [f for f in files if f.name.startswith("test") == (part == "test")]

        def chunks():
            for n, f in enumerate(chosen):
                for batch in pq.ParquetFile(f).iter_batches(batch_size=1000):
                    rows = [(r["image"]["bytes"], r["text"]) for r in batch.to_pylist()]
                    yield Lines.of([x for x in pool.map(_crop, rows, chunksize=25) if x])
                progress((n + 1) / len(chosen))
        count = save(name, part, chunks())
        print(f"  {name} {part}: {count} lines", flush=True)


def _kaggle():
    train, test = [], []
    # Splitting by content hash keeps copies of a picture out of the test set.
    for key, label, gray in read_unique(DATASETS / "kaggle_letters_digits" / "dataset.zip"):
        line = fit_line(gray if np.median(np.concatenate([gray[0], gray[-1]])) < 128 else 255 - gray)
        if line is not None and line.shape[1] <= 500 and fits(line, label):
            (test if int(key[:8], 16) % 10 == 0 else train).append((line, label))
    save("kaggle", "train", [Lines.of(train)])
    save("kaggle", "test", [Lines.of(test)])


def _pages(progress):
    """The full-page dataset needs a trained model to work out which words are on which line."""
    if not MODEL_FILE.exists():
        print("  Handwritten pages are left out for now: they need a trained model.", flush=True)
        return
    import torch
    from .handwriting import labelled_lines
    from .model import load_model
    model, chars, _ = load_model(MODEL_FILE, "cuda" if torch.cuda.is_available() else "cpu")
    train, test = labelled_lines(model, chars, progress)
    for part, lines in (("train", train), ("test", test)):
        print(f"  pages {part}:", save("pages", part, [Lines.of([(im, tidy(t)) for im, t in lines if fits(im, tidy(t))])]), "lines", flush=True)


def prepare(progress=lambda name, f: None):
    """Create whatever is missing from the cache. Safe to run again."""
    download_all(progress)
    for name, (label, *_) in SOURCES.items():
        if ready(name) and ready(name, "train"):
            continue
        step = lambda f, label=label: progress(f"Preparing: {label}", f)
        step(0)
        print("Preparing", label, flush=True)
        if name.startswith("drawn"):
            lang = name[-2:]
            seed = {"ar": 1, "en": 5_000_000}[lang]
            save(name, "train", draw_lines(DRAWN_LINES * 6 // 10 if lang == "ar" else DRAWN_LINES * 4 // 10, seed, progress=step,
                                           language=None if lang == "ar" else "en"))
            save(name, "test", draw_lines(1500, seed + 10_000_000, test=True, language=lang))
        elif name == "kaggle":
            _kaggle()
        elif name == "pages":
            _pages(step)
        else:
            with mp.get_context("spawn").Pool(WORKERS) as pool:
                _line_dataset(name, pool, step)
    for old in CACHE.iterdir():  # leftovers from earlier versions
        if not old.name.startswith(f"v{VERSION}_"):
            old.unlink(missing_ok=True)


def books():
    """Cut the book pages into lines and put them under "Your data", ready for "Teach the model"."""
    from . import add, mydata, train
    folder = download_documents()
    if not any(d["from"] == str(folder.resolve()) for d in mydata.datasets()):
        print("Adding Arabic book pages", flush=True)
        lock = train.only_one()
        message = add.add(folder, "Arabic book pages")[1]
        train.report("Finished", 1, "done", message=message)
        print("  " + message, flush=True)
        lock.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    prepare(lambda name, f: print(f"{name}  {f:.0%}", end="   \r", flush=True))
    print()
    books()
    print("\nEverything is ready:")
    for name, (label, *_) in SOURCES.items():
        if ready(name):
            print(f"  {label}: {len(load(name, 'train').texts):,} lines to learn from, {len(load(name, 'test').texts):,} to test on")
