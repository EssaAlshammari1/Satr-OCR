"""Your own training data: pictures you label on the website, and whole datasets you add.

Datasets are prepared once, when they are added. The model remembers which examples it was
taught, so the next training only has to teach it the new ones.
"""
import csv
import hashlib
import json
import multiprocessing as mp
import re
import shutil
import tempfile
import threading
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import sources
from .config import DATA_HOME, HEIGHT, MY_DATA
from .data import WORKERS, Lines, fits
from .image import middle_line, picture_to_line
from .text import BASE_CHARS, clean, tidy

IMAGES, TABLE = MY_DATA / "images", MY_DATA / "labels.csv"
ADDED = DATA_HOME / "added"
MANY_LINES = "showed more than one line of text"
_lock = threading.Lock()


def _key(*parts):
    """A short name for one example. It changes when you correct the text."""
    return hashlib.md5(b"\0".join(parts)).hexdigest()[:12]


# ---------- single pictures ----------
def _rows():
    if not TABLE.exists():
        return []
    with open(TABLE, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("file") and clean(r.get("text") or "")]


def _write(rows):
    MY_DATA.mkdir(exist_ok=True)
    tmp = TABLE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel shows Arabic correctly
        w = csv.DictWriter(f, ["file", "text", "added"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(TABLE)


def add_picture(gray, text):
    """Save one picture of one text line with its correct text."""
    text = clean(text)
    if not text:
        raise ValueError("Type the text that is in the picture first.")
    unknown = " ".join(sorted(set(text) - set(BASE_CHARS)))
    if unknown:
        raise ValueError(f"Only Arabic and English text can be used. Remove these characters: {unknown}")
    line, rows = picture_to_line(gray)
    if line is None:
        raise ValueError("No text was found in this picture.")
    if rows > 1:
        raise ValueError(f"This picture has {rows} lines of text. Open it under Read and save each line there.")
    if not fits(line, text):
        raise ValueError("This text is too long for the picture. Check that the picture shows all of it.")
    IMAGES.mkdir(parents=True, exist_ok=True)
    png = cv2.imencode(".png", gray)[1].tobytes()
    name = hashlib.md5(png).hexdigest()[:16] + ".png"
    with _lock:
        (IMAGES / name).write_bytes(png)
        rows = [r for r in _rows() if r["file"] != name]
        rows.append({"file": name, "text": text, "added": time.strftime("%Y-%m-%d %H:%M")})
        _write(rows)
    return name


def remove_picture(name):
    with _lock:
        rows = _rows()
        if name not in {r["file"] for r in rows}:
            return False
        _write([r for r in rows if r["file"] != name])
        (IMAGES / name).unlink(missing_ok=True)
        return True


# ---------- whole datasets ----------
def _prepare(job):
    """One picture -> (line, text, key), or the reason it can't be used."""
    raw, label = job
    text = tidy(label)
    if not text:
        return "had no text"
    if "\n" in label.strip():
        return MANY_LINES
    if any(c not in BASE_CHARS for c in text) or any("\u00c0" <= c <= "\u024f" for c in label):
        return "had characters that are not Arabic or English"
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or min(gray.shape) < 3:
        return "could not be opened"
    if max(gray.shape) > 2600:
        f = 2600 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    if isinstance(label, sources.MachineText):  # a rough cut from a page
        gray = middle_line(gray)
        if gray is None or min(gray.shape) < 8:
            return "could not be cut out"
    line, rows = picture_to_line(gray)
    if rows > 1:
        return MANY_LINES
    if not fits(line, text):
        return "did not match the length of their text"
    return line, text, _key(raw, text.encode())


def add_dataset(source, progress=lambda stage, f: None, title=None):
    """Read, check and prepare a dataset. Adding the same one again replaces it. Returns its summary."""
    kind, where = sources.recognise(source)
    title = title or (where if isinstance(where, str) else where.name)
    if kind == "zip":
        with open(where, "rb") as f:
            identity = hashlib.file_digest(f, "md5").hexdigest()
    else:
        identity = f"{kind}:{where}"
    slug = re.sub(r"[^\w-]+", "-", title)[:50].strip("-") + "-" + _key(identity.encode())[:6]
    ADDED.mkdir(parents=True, exist_ok=True)
    for left in ADDED.glob(".unfinished*"):  # from an import that was stopped
        shutil.rmtree(left, ignore_errors=True)
    skipped, seen = Counter(), {}  # seen: picture -> its text, to drop repeats and contradictions
    widths, texts, keys, pictures, starts, at = [], [], [], [], [], 0
    with tempfile.TemporaryDirectory(dir=ADDED, prefix=".unfinished", ignore_cleanup_errors=True) as work:
        work = Path(work)
        (work / "new").mkdir()
        progress("Looking at the data", 0)
        with mp.get_context("spawn").Pool(WORKERS) as pool, open(work / "new" / "lines.bin", "wb") as out:
            batch, far, machine = [], 0.0, False

            def flush():
                nonlocal at
                for (picture, _), result in zip(batch, pool.map(_prepare, [b for _, b in batch], chunksize=10)):
                    if isinstance(result, str):
                        skipped[result] += 1
                        continue
                    line, text, key = result
                    out.write(line.tobytes())
                    widths.append(line.shape[1]), texts.append(text), keys.append(key), pictures.append(picture), starts.append(at)
                    at += line.size
                batch.clear()

            for far, raw, text in sources.read(kind, where, work, progress):
                picture = _key(raw)
                machine = machine or isinstance(text, sources.MachineText)
                if picture in seen:
                    skipped["were repeated"] += 1
                    if seen[picture] != text:
                        seen[picture] = None
                    continue
                seen[picture] = text
                batch.append((picture, (raw, text)))
                if len(batch) == 200:
                    flush()
                    progress(f"Preparing pictures, {len(texts):,} ready", far)
                    if len(texts) >= sources.MAX_LINES:
                        break
            flush()
        keep = [i for i, p in enumerate(pictures) if seen[p] is not None]
        skipped["had two different texts for the same picture"] += len(pictures) - len(keep)
        if not keep:
            reason = skipped.most_common(1)[0][0] if skipped.total() else "were missing"
            raise ValueError(f"Nothing in it could be used, because the pictures {reason}. " + (
                "The model learns from pictures of single lines or words, not whole pages." if reason == MANY_LINES else sources.HOW))
        about = {"slug": slug, "title": title, "from": str(where), "kind": kind, "count": len(keep), "added": time.strftime("%Y-%m-%d %H:%M"),
                 "skipped": {k: v for k, v in skipped.most_common() if v}, "limited": len(texts) >= sources.MAX_LINES, "machine": machine}
        pick = lambda values: [values[i] for i in keep]
        (work / "new" / "lines.json").write_text(json.dumps({"widths": pick(widths), "texts": pick(texts), "keys": pick(keys), "starts": pick(starts)},
                                                            ensure_ascii=False), encoding="utf-8")
        (work / "new" / "about.json").write_text(json.dumps(about, ensure_ascii=False), encoding="utf-8")
        shutil.rmtree(ADDED / slug, ignore_errors=True)
        (work / "new").replace(ADDED / slug)
    return about


def keep_only(slug, idx, reason):
    """Drop every line of a dataset that is not in idx."""
    path = ADDED / slug / "lines.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    about = json.loads((ADDED / slug / "about.json").read_text(encoding="utf-8"))
    about["skipped"][reason] = len(m["texts"]) - len(idx)
    about["count"] = len(idx)
    path.write_text(json.dumps({k: [v[i] for i in idx] for k, v in m.items()}, ensure_ascii=False), encoding="utf-8")
    (ADDED / slug / "about.json").write_text(json.dumps(about, ensure_ascii=False), encoding="utf-8")
    return about


def datasets():
    out = [json.loads(p.read_text(encoding="utf-8")) for p in ADDED.glob("*/about.json")] if ADDED.exists() else []
    return sorted(out, key=lambda d: d["added"], reverse=True)


def remove_dataset(slug):
    folder = ADDED / slug
    if folder.parent != ADDED or not (folder / "about.json").is_file():
        return False
    shutil.rmtree(folder)
    return True


@lru_cache(8)
def _meta(slug, stamp):
    return json.loads((ADDED / slug / "lines.json").read_text(encoding="utf-8"))


def dataset_lines(slug):
    """(Lines, [key of each])"""
    m = _meta(slug, (ADDED / slug / "lines.json").stat().st_mtime_ns)
    return Lines(np.fromfile(ADDED / slug / "lines.bin", np.uint8), m["widths"], m["texts"], m["starts"]), m["keys"]


def example(slug, n):
    """The n-th picture and text of a dataset, to show what the model will learn from it."""
    m = _meta(slug, (ADDED / slug / "lines.json").stat().st_mtime_ns)
    n = n % len(m["texts"])
    raw = np.fromfile(ADDED / slug / "lines.bin", np.uint8, m["widths"][n] * HEIGHT, offset=m["starts"][n])
    return raw.reshape(HEIGHT, -1), m["texts"][n]


# ---------- everything together ----------
def _picture_key(row):
    return _key(row["file"].encode(), clean(row["text"]).encode())


def groups():
    """[(title, Lines, [key of each])] of everything you added"""
    items, keys = [], []
    for r in _rows():
        p = IMAGES / r["file"]
        if p.parent == IMAGES and p.is_file():
            gray = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            line = picture_to_line(gray)[0] if gray is not None else None
            if fits(line, clean(r["text"])):
                items.append((line, clean(r["text"])))
                keys.append(_picture_key(r))
    out = [("Your pictures", Lines.of(items), keys)] if items else []
    return out + [(d["title"], *dataset_lines(d["slug"])) for d in datasets()]


def summary(learned=()):
    """What the website shows. `learned` holds the keys the current model was taught."""
    learned = set(learned)
    pictures = [{**r, "new": _picture_key(r) not in learned} for r in reversed(_rows())]
    sets = []
    for d in datasets():
        keys = _meta(d["slug"], (ADDED / d["slug"] / "lines.json").stat().st_mtime_ns)["keys"]
        sets.append({**d, "new": len(set(keys) - learned), "examples": [example(d["slug"], n)[1] for n in range(6)][:d["count"]]})
    new = sum(p["new"] for p in pictures) + sum(s["new"] for s in sets)
    return {"pictures": pictures, "sets": sets, "new": new, "minutes": minutes(new) if new else 0}


def plan(new):
    """How many lines one training goes through: (new ones, old ones)."""
    study = max(new, min(max(new * 4, 1200), 24_000))
    return study, max(study, 4_000)  # with less old data than new, it starts to forget


def minutes(new):
    return round(0.7 + sum(plan(new)) / 110 / 60, 1)
