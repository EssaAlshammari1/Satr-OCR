"""Finds labelled pictures in whatever you add: a Kaggle or Hugging Face dataset, a folder or a zip.

The text of each picture can come from (the first that is found is used):
  * a table: csv, tsv, txt, json or jsonl with a column of picture names and a column of texts
  * a text file next to each picture:  1.jpg + 1.txt
  * the name of its folder:  ب/1.png   مرحبا/photo.jpg
Hugging Face tables (parquet) with a picture column and a text column work too.
"""
import csv
import io
import json
import random
import re
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from .zipdata import PICTURES, entry_name

MAX_LINES = 40_000        # from one dataset; more would make teaching slow again
MAX_DOWNLOAD = 12 * 2**30
TEXT_COLUMNS = ["text", "transcription", "transcript", "ground_truth", "groundtruth", "gt", "sentence", "label", "labels", "word",
                "words", "line", "content", "caption", "target", "value", "character", "letter", "class", "class_name", "name"]
NOT_LABELS = {"train", "test", "val", "valid", "validation", "training", "testing", "images", "image", "img", "imgs", "pictures",
              "photos", "data", "dataset", "datasets", "raw", "files", "lines", "words", "letters", "characters", "samples"}
HAS_LINES = "lines"  # a parquet column with the text and position of every line on a page
HOW = ("Put each picture in a folder named after its text, or add a labels.csv file with two columns: file,text.")


class MachineText(str):
    """Text that another OCR program read, so it can be wrong."""


def recognise(source):
    """What did the user give us? -> (kind, name or path)"""
    s = str(source).strip().strip("\"'").strip()
    for kind, pattern in (("kaggle", r"kaggle\.com/(?:datasets/)?([\w-]+/[\w-]+)"),
                          ("kaggle", r"dataset_download\(\s*[\"']([\w-]+/[\w-]+)"),
                          ("kaggle", r"datasets download (?:-d )?([\w-]+/[\w-]+)"),
                          ("hugging face", r"(?:huggingface\.co|hf\.co)/datasets/([\w.-]+(?:/(?!tree|viewer|blob|resolve|discussions)[\w.-]+)?)"),
                          ("hugging face", r"load_dataset\(\s*[\"']([\w.-]+(?:/[\w.-]+)?)")):
        if m := re.search(pattern, s):
            return kind, m[1]
    if "://" in s or s.startswith("www."):
        raise ValueError("Only links from Kaggle or Hugging Face datasets work here.")
    path = Path(s)
    if s and path.is_dir():
        return "folder", path.resolve()
    if s and path.is_file():
        if path.suffix.lower() != ".zip":
            raise ValueError("Give the location of a folder or a zip, not a single file.")
        return "zip", path.resolve()
    raise ValueError(f"Nothing was found at: {s[:200]}" if s else "Paste a link or the location of a folder or zip first.")


def read(kind, where, work, progress):
    """Yields (how far, picture file content, text). `work` is a temporary folder for downloads."""
    if kind == "kaggle":
        path = work / "kaggle.zip"
        _download(f"https://www.kaggle.com/api/v1/datasets/download/{where}", path, lambda f: progress("Downloading from Kaggle", f))
        yield from _from_files(_zip_files(path))
    elif kind == "hugging face":
        yield from _hugging_face(where, work, progress)
    elif kind == "zip":
        yield from _from_files(_zip_files(where))
    else:
        yield from _from_files(_folder_files(where))


# ---------- downloads ----------
def _room(size):
    if size > MAX_DOWNLOAD:
        raise ValueError(f"This dataset is {size / 2**30:.0f} GB. The limit is {MAX_DOWNLOAD / 2**30:.0f} GB.")


def _download(url, path, progress):
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(path, "wb") as f:
            size, done = int(r.headers.get("Content-Length") or 0), 0
            _room(size)
            if shutil.disk_usage(path.parent).free < size + 3 * 2**30:
                raise ValueError(f"There is not enough free space for this dataset ({size / 2**30:.1f} GB).")
            while block := r.read(1 << 20):
                f.write(block)
                done += len(block)
                progress(done / size if size else 0)
            if size and done < size:
                raise ValueError("The download was cut off. Try again.")
    except urllib.error.HTTPError as e:
        raise ValueError("Kaggle doesn't let this dataset be downloaded without an account, or the link is wrong. "
                         "Download the zip in your browser and add that instead.") from e
    except OSError as e:
        raise ValueError(f"The download failed. Check the internet connection and try again. ({e})") from e


def _hugging_face(name, work, progress):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError
    api = HfApi()

    def listing(revision):
        return [(f.path, f.size) for f in api.list_repo_tree(name, repo_type="dataset", revision=revision, recursive=True) if hasattr(f, "size")]

    def fetch(file, revision, n, count):
        progress(f"Downloading from Hugging Face, file {n + 1:,} of {count:,}", n / count)
        return Path(hf_hub_download(name, file, repo_type="dataset", revision=revision, local_dir=work / "hf"))

    try:
        files = listing("main")
        # Hugging Face makes a parquet copy of most datasets, whatever their original format.
        for revision in ("main", "refs/convert/parquet"):
            try:
                tables = files if revision == "main" else listing(revision)
            except HfHubHTTPError:
                continue
            tables = [p for p, _ in tables if p.endswith(".parquet")]
            tables.sort(key=lambda p: ("train" not in p.lower(), p))
            for n, p in enumerate(tables):
                path = fetch(p, revision, n, len(tables))
                columns = _parquet_columns(path)
                if columns is None:
                    path.unlink()
                    break
                for f, raw, text in _parquet_rows(path, *columns):
                    yield (n + f) / len(tables), raw, text
                path.unlink()
                if n == len(tables) - 1:
                    return
        _room(sum(size or 0 for _, size in files))
        progress("Downloading from Hugging Face", 0)
        kinds = PICTURES + TABLES + (".zip",)
        snapshot_download(name, repo_type="dataset", local_dir=work / "hf", max_workers=8,
                          allow_patterns=[f"*{k}" for e in kinds for k in (e, e.upper())])
    except HfHubHTTPError as e:
        code = e.response.status_code if e.response is not None else 0
        raise ValueError("This Hugging Face dataset is private or needs permission." if code in (401, 403) else
                         "This dataset was not found on Hugging Face. Check the link." if code == 404 else
                         "Hugging Face did not answer. Try again in a few minutes.") from e
    yield from _from_files(_folder_files(work / "hf"))


# ---------- parquet ----------
def _parquet_columns(source):
    """(picture column, text column, class names) or None"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pq.ParquetFile(source).schema_arrow
    picture = next((f.name for f in schema if (pa.types.is_struct(f.type) and f.type.get_field_index("bytes") >= 0) or
                    (pa.types.is_binary(f.type) and f.name.lower() in ("image", "img", "picture", "bytes"))), None)
    if picture is None:
        return None
    try:
        features = json.loads(schema.metadata[b"huggingface"])["info"]["features"]
    except (KeyError, TypeError, ValueError):
        features = {}
    classes = {n: f["names"] for n, f in features.items() if isinstance(f, dict) and f.get("_type") == "ClassLabel" and f.get("names")}
    usable = [f.name for f in schema if f.name in classes or pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
    column = _best_column(usable)
    return (picture, column, classes.get(column)) if column else None


def _best_column(names):
    lower = {n.lower().strip(): n for n in names}
    return next((lower[c] for c in TEXT_COLUMNS if c in lower), names[0] if len(names) == 1 else None)


def _has_lines(source):
    """Whole pages, with a list of lines that each have a text and a box"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pq.ParquetFile(source).schema_arrow
    if HAS_LINES not in schema.names or "image" not in schema.names:
        return False
    t = schema.field(HAS_LINES).type
    return pa.types.is_list(t) and pa.types.is_struct(t.value_type) and {"text", "bbox"} <= {f.name for f in t.value_type}


def _parquet_pages(source, wanted):
    """Cut single lines out of whole pages. Takes pages from all over the file until there are enough lines."""
    import cv2
    import numpy as np
    import pyarrow.parquet as pq
    f = pq.ParquetFile(source)
    good = ["curated_eligible"] if "curated_eligible" in f.schema_arrow.names else []
    groups = list(range(f.num_row_groups))
    random.Random(0).shuffle(groups)
    done = 0
    for g in groups:
        for batch in f.iter_batches(batch_size=8, row_groups=[g], columns=["image", HAS_LINES, *good]):
            for row in batch.to_pylist():
                if not all(row[c] for c in good):
                    continue
                page = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
                if page is None:
                    continue
                for line in row[HAS_LINES]:
                    x0, y0, x1, y1 = line["bbox"]
                    m = round((y1 - y0) * 0.1)
                    crop = page[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
                    if min(crop.shape, default=0) >= 8:
                        done += 1
                        yield min(1, done / wanted), cv2.imencode(".png", crop)[1].tobytes(), MachineText(line["text"])
                if done >= wanted:
                    return


def _parquet_rows(source, picture, column, classes):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(source)
    done, total = 0, max(1, f.metadata.num_rows)
    for batch in f.iter_batches(batch_size=200, columns=[picture, column]):
        for row in batch.to_pylist():
            done += 1
            raw, text = row[picture], row[column]
            raw = raw.get("bytes") if isinstance(raw, dict) else raw
            if classes and isinstance(text, int):
                text = classes[text] if 0 <= text < len(classes) else None
            if raw and text is not None:
                yield done / total, raw, str(text)


# ---------- folders and zips ----------
TABLES = (".csv", ".tsv", ".txt", ".json", ".jsonl", ".parquet")


def _folder_files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes for p in sorted(root.rglob("*"))
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)}


def _zip_files(source):
    """Read straight from the zip. Unpacking can mix up folders on Windows, see zipdata.py."""
    try:
        z = zipfile.ZipFile(source)
    except zipfile.BadZipFile:
        raise ValueError("This file is not a working zip.") from None
    return {entry_name(i).replace("\\", "/"): (lambda i=i: z.read(i)) for i in z.infolist()
            if not i.is_dir() and "__MACOSX" not in i.filename}


def _from_files(files):
    """files: {path: function that returns the content}"""
    inner = [n for n in files if n.lower().endswith(".zip")]
    for n in inner:  # a zip inside a dataset
        try:
            files.update({f"{n[:-4]}/{k}": v for k, v in _zip_files(io.BytesIO(files.pop(n)())).items()})
        except ValueError:
            pass
    tables = [n for n in files if n.lower().endswith(".parquet")]
    used = 0
    for k, n in enumerate(tables):
        content = io.BytesIO(files[n]())
        if _has_lines(content):
            rows = _parquet_pages(content, MAX_LINES // len(tables) + 1)
        elif columns := _parquet_columns(content):
            rows = _parquet_rows(content, *columns)
        else:
            continue
        for f, raw, text in rows:
            used += 1
            yield (k + f) / len(tables), raw, text
    if used:
        return
    pictures = [n for n in files if n.lower().endswith(PICTURES)]
    if not pictures:
        raise ValueError("No pictures were found in it.")
    found = _from_tables(files, pictures)
    if len(found) < 0.3 * len(pictures):
        beside = {n: t for n in pictures for t in (n.rsplit(".", 1)[0] + ".txt", n.rsplit(".", 1)[0] + ".gt.txt") if t in files}
        if len(beside) > len(found):
            found = {n: _decode(files[t]()).strip() for n, t in beside.items()}
    if len(found) < 0.3 * len(pictures):
        folders = {n: n.split("/")[-2].strip() for n in pictures if "/" in n}
        folders = {n: t for n, t in folders.items() if t.lower() not in NOT_LABELS}
        found = max(found, folders, key=len)
    if not found:
        raise ValueError("The pictures were found, but not what they say. " + HOW)
    items = sorted(found.items())
    random.Random(0).shuffle(items)  # so that a limit still leaves some of everything
    for k, (n, text) in enumerate(items):
        yield (k + 1) / len(items), files[n](), text


def _decode(raw):
    for code in ("utf-8-sig", "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "cp1256"):
        try:
            return raw.decode(code)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", "replace")


def _table(name, raw):
    """(column names or None, rows)"""
    text = _decode(raw)
    if name.lower().endswith((".json", ".jsonl")):
        try:
            data = json.loads(text)
        except ValueError:
            try:
                data = [json.loads(l) for l in text.splitlines() if l.strip()]
            except ValueError:
                return None, []
        if isinstance(data, dict):
            inner = max((v for v in data.values() if isinstance(v, list)), key=len, default=None)
            data = inner if inner and isinstance(inner[0], dict) else [{"file": k, "text": v} for k, v in data.items() if isinstance(v, str)]
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            return None, []
        names = [k for k, v in data[0].items() if isinstance(v, (str, int))]
        return names, [[str(d.get(k, "")) for k in names] for d in data if isinstance(d, dict)]
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return None, []
    mark = max("\t,;|", key=lambda c: sum(c in l for l in lines[:50]))
    if not any(mark in l for l in lines[:50]):
        return None, [l.split(None, 1) for l in lines]  # "1.png some text"
    rows = list(csv.reader(lines, delimiter=mark))
    # The first row holds column names if it says so.
    head = [c.strip().lower() for c in rows[0]]
    known = {"file", "filename", "file_name", "image", "img", "path", "image_path", "id", "image_name", "image_id", *TEXT_COLUMNS}
    return (rows[0], rows[1:]) if any(h in known for h in head) else (None, rows)


def _from_tables(files, pictures):
    """{picture: text} from every table that mentions pictures by name"""
    by_name = {}
    for p in pictures:
        base = p.rsplit("/", 1)[-1].lower()
        by_name.setdefault(base, []).append(p)
        by_name.setdefault(base.rsplit(".", 1)[0], []).append(p)

    def match(value, folder):
        value = value.strip().replace("\\", "/").lower()
        options = by_name.get(value.rsplit("/", 1)[-1], [])
        if len(options) > 1 and "/" in value:
            options = [p for p in options if ("/" + p.lower()).endswith("/" + value.lstrip("./"))] or options
        if len(options) > 1:
            options = [p for p in options if p.startswith(folder)] or options
        return options[0] if len(options) == 1 else None

    found = {}
    pairs = {p.rsplit(".", 1)[0] for p in pictures}
    for n in files:
        if not n.lower().endswith(TABLES[:-1]) or n.rsplit(".", 1)[0].removesuffix(".gt") in pairs:
            continue
        folder = n.rsplit("/", 1)[0] + "/" if "/" in n else ""
        names, rows = _table(n, files[n]())
        rows = [r for r in rows if len(r) >= 2]
        if not rows:
            continue
        some, width = rows[:300], max(map(len, rows[:300]))
        hits = [sum(len(r) > c and match(r[c], folder) is not None for r in some) for c in range(width)]
        file_column = hits.index(max(hits))
        if hits[file_column] < 0.3 * len(some):
            continue
        others = [c for c in range(width) if c != file_column]
        if names and (best := _best_column([names[c] for c in others if c < len(names)])):
            text_column = next(c for c in others if c < len(names) and names[c] == best)
        else:
            text_column = file_column + 1 if file_column + 1 < width else others[0]
        for r in rows:
            if len(r) > max(file_column, text_column) and (p := match(r[file_column], folder)):
                found[p] = r[text_column]
    return found
