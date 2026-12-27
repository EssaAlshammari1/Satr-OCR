"""Reads all the text on a page with the current model."""
import base64
import threading

import cv2
import numpy as np
import torch

from .charts import read_chart
from .config import MODEL_FILE
from .image import fit_line, picture_to_line, text_lines
from .layout import Page
from .model import decode, load_model
from .text import flip_with_order, right_to_left

torch.set_num_threads(4)


class Reader:
    """Runs on the CPU so reading still works while the GPU is training."""

    def __init__(self):
        self.lock, self.stamp = threading.Lock(), None
        self.model = self.chars = self.info = None

    def refresh(self):
        """Load the model, or reload it if training has replaced it."""
        if not MODEL_FILE.exists():
            return False
        stamp = MODEL_FILE.stat().st_mtime_ns
        if stamp != self.stamp:
            self.model, self.chars, self.info = load_model(MODEL_FILE)
            self.stamp = stamp
        return True

    def read_line(self, ink):
        """(text, [confidence of each character])"""
        line = fit_line(ink, height=self.model.shape["height"])
        if line is None:
            return "", []
        width = (line.shape[1] + 7) // 8 * 8
        x = torch.zeros(1, 1, line.shape[0], width)
        x[0, 0, :, :line.shape[1]] = torch.from_numpy(line).float() / 255
        with torch.inference_mode():
            seen, sure = decode(self.model(x), self.chars)[0]
        text, order = flip_with_order(seen)
        sure = [sure[i] for i in order]
        start, end = len(text) - len(text.lstrip()), len(text.rstrip())
        return text[start:end], sure[start:end]

    def guess(self, gray):
        """The text of a picture that shows one line, to save you typing it."""
        with self.lock:
            line = picture_to_line(gray)[0] if self.refresh() else None
            return self.read_line(line)[0] if line is not None else ""

    def read_boxes(self, page, boxes):
        """[(text, [confidence])] of many boxes at once"""
        out = [("", [])] * len(boxes)
        lines = []
        for k, (x0, y0, x1, y1) in enumerate(boxes):
            line = fit_line(page.ink[y0:y1, x0:x1], height=self.model.shape["height"])
            if line is not None:
                lines.append((line.shape[1], k, line))
        lines.sort(key=lambda l: l[0])
        while lines:
            width = (lines[0][0] + 7) // 8 * 8
            many = [l for l in lines[:32] if l[0] <= max(width * 1.35, width + 40)]
            lines = lines[len(many):]
            x = torch.zeros(len(many), 1, many[0][2].shape[0], (many[-1][0] + 7) // 8 * 8)
            for i, (w, _, line) in enumerate(many):
                x[i, 0, :, :w] = torch.from_numpy(line).float() / 255
            with torch.inference_mode():
                for (_, k, _), (seen, sure) in zip(many, decode(self.model(x), self.chars)):
                    text, order = flip_with_order(seen)
                    start, end = len(text) - len(text.lstrip()), len(text.rstrip())
                    out[k] = text[start:end], [round(sure[i], 3) for i in order][start:end]
        return out

    def read(self, colour):
        """Everything on a page: {"picture", "width", "height", "rtl", "blocks"}. Blocks are lines of text, tables, charts and pictures."""
        with self.lock:
            if not self.refresh():
                raise RuntimeError("There is no trained model yet. Run train_from_scratch.bat first.")
            if colour.ndim == 2:
                colour = cv2.cvtColor(colour, cv2.COLOR_GRAY2RGB)
            page = Page(colour)
            boxes = []
            collect(page.blocks, boxes)
            texts = dict(zip(boxes, self.read_boxes(page, boxes)))
            rtl = right_to_left(" ".join(t for t, _ in texts.values()))
            blocks = self._blocks(page, page.blocks, texts, rtl)
            return {"picture": as_url(page.colour, ".jpg"), "width": page.gray.shape[1], "height": page.gray.shape[0], "rtl": rtl, "blocks": blocks}

    def _blocks(self, page, found, texts, rtl):
        out, row = [], []

        def close():
            out.extend(in_order(row, rtl))
            row.clear()
        for b in found:
            if b.kind == "line":
                if texts[b.box][0]:
                    row.append(line_of(page, [b.box], texts))
                continue
            close()
            if b.kind == "columns":
                for c in b.columns[::-1] if rtl else b.columns:
                    out += self._blocks(page, c, texts, rtl)
            elif b.kind == "table":
                out.append(self._table(page, b, texts))
            else:
                x0, y0, x1, y1 = b.box
                within = []
                block = {"kind": "picture", "box": [x0, y0, x1 - x0, y1 - y0], "picture": as_url(page.colour[y0:y1, x0:x1])}
                if min(x1 - x0, y1 - y0) > 5 * page.letter:
                    chart = read_chart(page, b.box, lambda boxes: [t for t, _ in self.read_boxes(page, boxes)])
                    if chart:
                        block.update(chart, kind="chart", rtl=right_to_left(" ".join([chart["title"], *(str(r[0]) for r in chart["rows"])])))
                    else:
                        within = self._text_within(page, b.box, rtl)
                if len(within) < 3 or (x1 - x0) * (y1 - y0) < 0.4 * page.gray.size:  # otherwise it is a decorated page, such as a certificate
                    out.append(block)
                out += within
        close()
        return out

    def _text_within(self, page, box, rtl):
        """Lines of text in a picture, such as an ID card or a stamp. Only those that the model is sure about."""
        x0, y0, x1, y1 = box
        ink = page.ink[y0:y1, x0:x1].copy()
        n, labels, s, _ = cv2.connectedComponentsWithStats((ink > 60).astype(np.uint8), connectivity=8)
        ink[np.isin(labels, np.flatnonzero((s[:, 3] > 3.5 * page.letter) | (s[:, 2] > 20 * page.letter)))] = 0
        boxes = [(a + x0, b + y0, c + x0, d + y0) for a, b, c, d in text_lines(ink) if d - b > 0.35 * page.letter]
        texts = {b: t for b, t in zip(boxes, self.read_boxes(page, boxes)) if len(t[0]) > 1 and sum(t[1]) / len(t[1]) > 0.8}
        return in_order([line_of(page, [b], texts) for b in boxes if b in texts], rtl)

    def _table(self, page, b, texts):
        rtl = right_to_left(" ".join(texts[l][0] for c in b.cells for l in c[4]))
        cells = []
        for r, c, rows, cols, lines in b.cells:
            cell = {"row": r, "column": b.shape[1] - c - cols if rtl else c, "rows": rows, "columns": cols}
            cells.append({**cell, **(line_of(page, lines, texts) if lines else {"text": "", "sure": [], "rtl": rtl})})
        cells.sort(key=lambda c: (c["row"], c["column"]))
        x0, y0, x1, y1 = b.box
        return {"kind": "table", "box": [x0, y0, x1 - x0, y1 - y0], "rows": b.shape[0], "columns": b.shape[1], "rtl": rtl, "cells": cells}


def collect(blocks, out):
    """Every text box in a list of blocks"""
    for b in blocks:
        if b.kind == "line":
            out.append(b.box)
        for c in b.cells:
            out.extend(c[4])
        for c in b.columns:
            collect(c, out)


def line_of(page, boxes, texts):
    """One line of text (or the lines of one table cell), with its picture"""
    boxes = [b for b in boxes if texts[b][0]] or boxes[:1]
    text, sure = "", []
    for b in boxes:
        t, s = texts[b]
        sure += ([1.0] if text else []) + s
        text += (" " if text else "") + t
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    m = max(3, round((y1 - y0) / len(boxes) * 0.12))
    crop = page.gray[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
    return {"kind": "line", "text": text, "sure": sure, "rtl": right_to_left(text), "single": len(boxes) == 1,
            "box": [x0, y0, x1 - x0, y1 - y0], "picture": as_url(crop)}


def in_order(lines, rtl):
    """Pieces that share a row come right to left. On an English page, turn them around."""
    if rtl:
        return list(lines)
    out, row = [], []
    for l in lines:
        x, y, w, h = l["box"]
        if row:
            px, py, _, ph = row[-1]["box"]
            overlap = min(y + h, py + ph) - max(y, py)
            if not (overlap > 0.4 * min(h, ph) and x + w <= px + 2):
                out += row[::-1]
                row = []
        row.append(l)
    return out + row[::-1]


def as_url(picture, kind=".png"):
    if picture.ndim == 3:
        picture = cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)
    data = base64.b64encode(cv2.imencode(kind, picture)[1]).decode()
    return f"data:image/{'jpeg' if kind == '.jpg' else 'png'};base64,{data}"
