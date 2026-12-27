"""Reads labelled pictures straight from a zip, without unpacking it.

Unpacking is risky on Windows: the Kaggle zip has garbled folder names that differ
only by upper/lower case, so ٤ and ٥ would end up mixed together in one folder.

Two layouts work:
  * one folder per label:  ب/1.png   ب/2.png   مرحبا/photo.jpg
  * a labels.csv file:     file,text  (one row per picture)
"""
import csv
import hashlib
import io
import zipfile

import cv2
import numpy as np

from .text import clean

PICTURES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def entry_name(info):
    if not info.flag_bits & 0x800:  # the name was not marked as UTF-8
        try:
            return info.filename.encode("cp437").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return info.filename


def list_labels(z):
    """[(zip entry, label)] for every labelled picture."""
    infos = [(i, entry_name(i).replace("\\", "/")) for i in z.infolist() if not i.is_dir() and "__MACOSX" not in i.filename]
    table = next((i for i, n in infos if n.lower().rsplit("/", 1)[-1] == "labels.csv"), None)
    pictures = [(i, n) for i, n in infos if n.lower().endswith(PICTURES)]
    if table:
        rows = csv.reader(io.StringIO(z.read(table).decode("utf-8-sig")))
        labels = {r[0].strip().replace("\\", "/").rsplit("/", 1)[-1]: r[1] for r in rows if len(r) >= 2}
        found = [(i, clean(labels.get(n.rsplit("/", 1)[-1], ""))) for i, n in pictures]
    else:
        found = [(i, clean(n.split("/")[-2]) if "/" in n else "") for i, n in pictures]
    return [(i, t) for i, t in found if t]


def read_unique(path):
    """[(content hash, label, grayscale picture)], dropping repeats and pictures with conflicting labels."""
    seen = {}
    with zipfile.ZipFile(path) as z:
        for info, label in list_labels(z):
            raw = z.read(info)
            key = hashlib.md5(raw).hexdigest()
            if key not in seen:
                seen[key] = [label, raw]
            elif seen[key][0] != label:
                seen[key][0] = None
    out = []
    for key, (label, raw) in seen.items():
        if label:
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                out.append((key, label, im))
    return out
