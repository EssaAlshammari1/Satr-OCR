"""The website. Start it with start_website.bat, then open http://127.0.0.1:5000"""
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from flask import Flask, Request, jsonify, request, send_file, send_from_directory
from PIL import Image

from ocr import mydata, sheets, sources
from ocr.config import DATA_HOME, HEIGHT, PROJECT, STATUS_FILE
from ocr.documents import Document, Shelf
from ocr.image import load_gray
from ocr.read import Reader

PORT = 5000
Image.MAX_IMAGE_PIXELS = 80_000_000
Request.max_form_parts = 200_000  # a dropped folder can hold many pictures
app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024
reader = Reader()
shelf = Shelf()
job = {"process": None, "stopped": False, "temporary": None}
job_lock = threading.Lock()


@app.before_request
def only_this_computer():
    """Other websites open in the browser must not be able to use this one."""
    if urlsplit("//" + request.host).hostname not in ("127.0.0.1", "localhost"):
        return problem("Open this site at http://127.0.0.1:%d" % PORT, 403)
    origin = request.headers.get("Origin")
    if request.method != "GET" and origin and urlsplit(origin).netloc != request.host:
        return problem("Request from another website was blocked.", 403)


def problem(text, code=400):
    return jsonify(error=text), code


def open_picture(source):
    try:
        return load_gray(source)
    except Exception:
        raise ValueError("This file can't be opened as a picture. Use PNG, JPG, WebP or BMP.") from None


@app.errorhandler(ValueError)
def bad_input(e):
    return problem(str(e))


@app.errorhandler(413)
def too_big(_):
    return problem("This is larger than 1 GB. Paste its location on this PC instead.", 413)


@app.get("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/api/documents")
def open_document():
    """Take in PDFs and pictures. Their pages are read one at a time afterwards."""
    files = [(Path(f.filename or "file").name, f.read()) for f in request.files.getlist("files")]
    if not files:
        return problem("Choose a picture or a PDF first.")
    document = Document(files)
    return jsonify(id=shelf.add(document), pages=len(document.pages), name=files[0][0], files=len(files))


@app.post("/api/documents/<key>/pages/<int:n>")
def read_page(key, n):
    document = shelf.get(key)
    if document is None or not 0 <= n < len(document.pages):
        return problem("This file is no longer open. Drop it on the page again.", 404)
    try:
        return jsonify(reader.read(document.picture(n)))
    except RuntimeError as e:
        return problem(str(e), 503)


@app.post("/api/sheet")
def sheet():
    """Tables as an Excel file."""
    tables = (request.get_json(silent=True) or {}).get("tables")
    try:
        return send_file(io.BytesIO(sheets.workbook(tables)), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except (KeyError, TypeError, IndexError, AttributeError):
        return problem("The table is missing.")


@app.post("/api/examples")
def add_example():
    """One labelled line: an uploaded file, or a crop the reader produced."""
    if "picture" in request.files:
        source, text = request.files["picture"].stream, request.form.get("text", "")
    else:
        body = request.get_json(silent=True) or {}
        text = str(body.get("text", ""))
        try:
            source = io.BytesIO(base64.b64decode(str(body.get("picture", "")).split(",", 1)[1]))
        except (IndexError, ValueError):
            return problem("The picture is missing.")
    return jsonify(name=mydata.add_picture(open_picture(source), text))


@app.delete("/api/examples/<name>")
def delete_example(name):
    return jsonify(ok=True) if mydata.remove_picture(name) else problem("Already removed.", 404)


@app.get("/api/examples/<name>")
def example_picture(name):
    return send_from_directory(mydata.IMAGES, name)


@app.post("/api/guess")
def guess():
    if "picture" not in request.files:
        return problem("The picture is missing.")
    return jsonify(text=reader.guess(open_picture(request.files["picture"].stream)))


@app.post("/api/datasets")
def add_dataset():
    """A link or location to read from, or files that were dropped on the page (a zip, or a whole folder)."""
    files = request.files.getlist("files")
    if not files:
        source = str((request.get_json(silent=True) or {}).get("source", ""))
        sources.recognise(source)  # explains what is wrong with it, if anything
        return start(["ocr.add", source])
    mydata.ADDED.mkdir(parents=True, exist_ok=True)
    handle, path = tempfile.mkstemp(".zip", "upload-", mydata.ADDED)
    os.close(handle)
    try:
        if len(files) == 1 and (files[0].filename or "").lower().endswith(".zip"):
            files[0].save(path)
            title = Path(files[0].filename).stem
        else:
            title = str(request.form.get("title") or "Folder")
            with zipfile.ZipFile(path, "w") as z:
                for f in sorted(files, key=lambda f: f.filename or ""):
                    if f.filename:
                        z.writestr(zipfile.ZipInfo(f.filename), f.read())  # no dates, so the same folder gives the same zip
        return start(["ocr.add", path, "--temporary", "--title", title.lstrip("-") or "Data"], path)
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise


@app.delete("/api/datasets/<slug>")
def delete_dataset(slug):
    return jsonify(ok=True) if mydata.remove_dataset(slug) else problem("Already removed.", 404)


@app.get("/api/datasets/<slug>/<int:n>.png")
def dataset_picture(slug, n):
    if not any(d["slug"] == slug for d in mydata.datasets()):
        return problem("This dataset was removed.", 404)
    return send_file(io.BytesIO(cv2.imencode(".png", 255 - mydata.example(slug, n)[0])[1].tobytes()), "image/png")


def training():
    try:
        status = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        fresh = time.time() - STATUS_FILE.stat().st_mtime < 90
    except (OSError, ValueError):
        status, fresh = {"state": "idle"}, False
    ours = job["process"] is not None and job["process"].poll() is None
    if job["stopped"]:
        return {"state": "idle"}
    if status["state"] == "running" and not ours and not fresh:
        return {"state": "failed", "message": "Training stopped before it finished."}
    if ours and status["state"] != "running":
        return {"state": "running", "stage": "Starting", "fraction": 0, "can_stop": True}
    return {**status, "can_stop": ours}


@app.get("/api/status")
def status():
    ready = reader.refresh()
    return jsonify(model={k: v for k, v in reader.info.items() if k != "learned"} if ready else None,
                   teachable=ready and reader.model.shape["height"] == HEIGHT,
                   data=mydata.summary(reader.info.get("learned", []) if ready else []), training=training())


def start(command, temporary=None):
    """Run a long job (adding data or training) next to the website, one at a time."""
    with job_lock:
        if training()["state"] == "running":
            if temporary:
                Path(temporary).unlink(missing_ok=True)
            return problem("Wait until the current job is finished.", 409)
        STATUS_FILE.unlink(missing_ok=True)
        log = open(DATA_HOME / "website_job.log", "w", encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        job["process"] = subprocess.Popen([sys.executable, "-u", "-m", *command], cwd=PROJECT, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        job["stopped"], job["temporary"] = False, temporary
        log.close()
    return jsonify(ok=True)


@app.post("/api/train")
def train():
    if not reader.refresh() or reader.model.shape["height"] != HEIGHT:
        return problem("Run train_from_scratch.bat once first. The current model is an older kind.")
    if not mydata.summary(reader.info.get("learned", []))["new"]:
        return problem("There is nothing new to learn. Add new data first.")
    return start(["ocr.train"])


@app.post("/api/train/stop")
def stop():
    with job_lock:
        p = job["process"]
        if p is None or p.poll() is not None:
            return problem("Nothing started from this page is running.", 409)
        # /T also ends the helper processes this training started.
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        p.wait(10)
        job["stopped"] = True
        if job["temporary"]:
            Path(job["temporary"]).unlink(missing_ok=True)
    return jsonify(ok=True)


if __name__ == "__main__":
    print(f"\n  Open http://127.0.0.1:{PORT}  (close this window to stop the website)\n", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{PORT}"]).start()
    app.run("127.0.0.1", PORT, threaded=True)
