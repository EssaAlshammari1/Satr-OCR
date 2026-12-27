"""Works out what is where on a page: text, columns, tables, charts and pictures.

There is no training here. Tables and charts are found from their lines, filled areas and gaps,
and the CNN only reads the text inside each part.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .image import deskew_angle, is_dark, page_paper, see, text_lines, to_ink, turn


@dataclass
class Block:
    kind: str                 # "line", "table", "figure" or "columns"
    box: tuple                # x0, y0, x1, y1
    cells: list = field(default_factory=list)    # table: [(row, column, rows, columns, [line boxes])]
    shape: tuple = (0, 0)                        # table: rows, columns
    columns: list = field(default_factory=list)  # columns: [[Block]] from left to right


class Page:
    def __init__(self, colour):
        flat = flatten_photo(colour)
        photo, colour = flat is not colour, whiten(flat)
        gray = see(colour)
        if gray.shape[0] < 60:
            f = 60 / gray.shape[0]
            colour = cv2.resize(colour, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            gray = see(colour)
        ink = to_ink(gray)
        if np.ptp(np.percentile(cv2.blur(gray, (3, 3)), (0.03, 99.97))) < 25:  # an empty page
            ink[:] = 0
        small = letter_height(ink)
        if small < 15 and gray.shape[0] > 6 * small:  # tiny text: thin lines and small gaps need more pixels
            f = min(3.0, 22 / small, 2600 / max(gray.shape))
            if f > 1.2:
                colour = cv2.resize(colour, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
                gray = see(colour)
                ink = to_ink(gray)
        angle = deskew_angle((ink > 110).astype(np.uint8) * 255)
        if angle:
            colour = turn(colour, angle)
            gray, ink = see(colour), turn(ink, angle, 0)
        if photo:  # shadows and the table along the edges of the paper
            _, labels, _, _ = cv2.connectedComponentsWithStats((ink > 60).astype(np.uint8), connectivity=8)
            edge = np.unique(np.concatenate([labels[:3].ravel(), labels[-3:].ravel(), labels[:, :3].ravel(), labels[:, -3:].ravel()]))
            ink[np.isin(labels, edge[edge > 0])] = 0
        self.colour, self.gray, self.ink = colour, gray, ink
        self.letter = letter_height(ink)
        self.solids = []      # filled shapes without text inside, such as the bars of a chart: (box, mask)
        self.outline = np.zeros_like(ink)
        self._open_filled_areas()
        self.blocks = self._find_blocks()

    # ---------- filled areas ----------
    def _open_filled_areas(self):
        """Turn text on a coloured background into normal ink, and set real filled shapes apart."""
        lh = self.letter
        if self.ink.shape[0] < 6 * lh:  # a single line, not a page
            self.marks = self.ink
            return
        low = (255 - self.colour if is_dark(self.gray) else self.colour).min(2).astype(np.float32)  # colours show up better here than in gray
        light = page_paper(low) - low
        self.marks = np.where(light > 40, 255, 0).astype(np.uint8) if self.ink.any() else np.zeros_like(self.ink)
        k = max(7, int(lh * 0.55))
        core = cv2.morphologyEx(self.marks, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
        shapes = []
        for i in range(1, n):
            x, y, w, h, area = stats[i].tolist()
            if area < 1.3 * lh * lh or min(w, h) < 0.6 * lh:
                continue
            mine = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
            if w > 5 * lh and h > 3 * lh and area < 0.5 * w * h and not cv2.erode(mine, np.ones((int(1.2 * lh), int(1.2 * lh)), np.uint8), borderValue=0).any():
                continue  # the thick lines of a table
            whole = _fill_holes(cv2.copyMakeBorder(mine, 1, 1, 1, 1, cv2.BORDER_CONSTANT))[1:-1, 1:-1]
            part = self.gray[y:y + h, x:x + w].astype(np.float32)
            base = np.median(part[mine > 0])
            m = max(2, int(lh * 0.12))
            inner = np.zeros_like(mine)
            inner[m:-m, m:-m] = cv2.erode(whole, np.ones((3, 3), np.uint8))[m:-m, m:-m]
            text = None
            if whole.sum() > 0.85 * w * h and h > 0.9 * lh:
                for sign in (1, -1):
                    d = np.clip(sign * (part - base), 0, None) * inner
                    top = np.percentile(d, 99.5)
                    if top < 45:
                        continue
                    t = np.clip((d / top - 0.25) / 0.6 * 255, 0, 255).astype(np.uint8)
                    if 0.004 < (t > 110).mean() < 0.4 and (text is None or t.sum() > text.sum()) and _has_letters(t, lh):
                        text = t
            shapes.append(((int(x), int(y), int(x + w), int(y + h)), whole, text))
        bars = _bars_among([s[0] for s in shapes], lh)
        for k, ((x0, y0, x1, y1), whole, text) in enumerate(shapes):
            if text is not None and y1 - y0 < 0.5 * self.ink.shape[0] and k not in bars:
                self.ink[y0:y1, x0:x1] = text
                self.marks[y0:y1, x0:x1] = np.where(text > 60, 255, 0)
                cv2.rectangle(self.outline, (x0, y0), (x1 - 1, y1 - 1), 255, 2)
            else:
                shape = np.zeros_like(self.ink)
                shape[y0:y1, x0:x1] = whole * 255
                self.solids.append(((x0, y0, x1, y1), whole))
                self.ink[cv2.dilate(shape, np.ones((9, 9), np.uint8)) > 0] = 0
                if text is not None:  # a number printed on a bar
                    self.ink[y0:y1, x0:x1] = text

    # ---------- lines of tables and charts ----------
    def _rules(self):
        """Masks of long straight horizontal and vertical lines"""
        dark = ((self.ink > 60) | (self.outline > 0)).astype(np.uint8) * 255
        lh = self.letter
        across = cv2.morphologyEx(cv2.dilate(dark, np.ones((3, 1), np.uint8)), cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
        across = cv2.morphologyEx(across, cv2.MORPH_OPEN, np.ones((1, max(30, int(lh * 2.6))), np.uint8))
        down = cv2.morphologyEx(cv2.dilate(dark, np.ones((1, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8))
        down = cv2.morphologyEx(down, cv2.MORPH_OPEN, np.ones((max(24, int(lh * 1.7)), 1), np.uint8))
        text = (self.ink > 60).astype(np.uint8)
        return _alone(_thin(across, lh, 12 * lh), text, lh), _alone(_thin(down.T, lh, 4 * lh), text.T, lh).T

    def _find_blocks(self):
        lh = self.letter
        if self.ink.shape[0] < 4 * lh or self.ink.shape[1] < 4 * lh or not self.ink.any():
            return [Block("line", b) for b in text_lines(self.ink)]
        across, down = self._rules()
        blocks = []
        axes = []
        both = cv2.dilate(cv2.max(across, down), np.ones((5, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(both)
        erase = np.zeros_like(self.ink)
        self.long_rules = []
        for i in sorted(range(1, n), key=lambda i: -stats[i][2] * stats[i][3]):
            x, y, w, h, _ = stats[i].tolist()
            mine = labels[y:y + h, x:x + w] == i
            a, d = across[y:y + h, x:x + w] * mine, down[y:y + h, x:x + w] * mine
            is_rule = (w > 5 * lh or h > 5 * lh) and (a.any() or d.any())
            if not is_rule or not d.any() and w < 12 * lh and self._is_stretch(x, y, w, h):
                continue
            table = None
            if not any(_overlap((x, y, x + w, y + h), b.box) > 0.5 for b in blocks):
                table = self._grid(x, y, a, d)
            if table:
                blocks.append(table)
                erase[y:y + h, x:x + w] |= mine.astype(np.uint8) * 255
            elif w > 5 * lh and h > 4 * lh and a.any() and d.any() and not _closed(mine):
                axes.append((x, y, x + w, y + h))
                erase[y:y + h, x:x + w] |= cv2.max(a, d)
            else:
                self.long_rules.append((x, y, x + w, y + h))
                erase[y:y + h, x:x + w] |= cv2.max(a, d)
        self.rules = erase
        clean = self.ink.copy()
        clean[erase > 0] = 0
        n, labels, stats, _ = cv2.connectedComponentsWithStats((clean > 60).astype(np.uint8), connectivity=8)
        for i in range(1, n):  # what is left of a frame around text
            x, y, w, h, area = stats[i].tolist()
            mine = labels[y:y + h, x:x + w] == i if w > 5 * lh and h > 1.8 * lh and area < 0.35 * w * h else None
            page_frame = w > 0.5 * clean.shape[1] and h > 0.4 * clean.shape[0]  # often decorated
            if mine is not None and (area < 0.2 * w * h and _closed(mine) or page_frame and _closed(mine, 0.6, 8)):
                clean[y:y + h, x:x + w][mine] = 0
        self.ink = clean
        for b in blocks:
            b.cells = [(r, c, rs, cs, self._lines_in(cell)) for r, c, rs, cs, cell in b.cells]
        charts = [b for b in blocks if self._looks_like_chart(b)]
        axes += [b.box for b in charts]
        blocks = [b for b in blocks if b not in charts and not self._is_frame(b)]
        rest = self.ink.copy()
        for b in blocks:
            x0, y0, x1, y1 = b.box
            rest[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = 0
        blocks += self._figures(rest, axes, blocks)
        for b in blocks:
            x0, y0, x1, y1 = b.box
            rest[max(0, y0):y1, max(0, x0):x1] = 0
        self.rest = rest
        return self._flow((0, 0, rest.shape[1], rest.shape[0]), blocks)

    def _is_stretch(self, x, y, w, h):
        """Arabic letters can be stretched into a long line, which then has a letter growing out of it at both ends."""
        lh = int(self.letter)
        x0, y0 = max(0, x - lh // 2), max(0, y - lh)
        _, labels, _, _ = cv2.connectedComponentsWithStats((self.ink[y0:y + h + lh, x0:x + w + lh // 2] > 60).astype(np.uint8), connectivity=8)
        middle = labels[y - y0:y - y0 + h, labels.shape[1] // 2]
        if not middle.any():
            return False
        letters = labels == np.bincount(middle[middle > 0]).argmax()
        letters[max(0, y - y0 - lh // 4):y - y0 + h + lh // 4] = False
        return bool(letters[:, :2 * lh].any() and letters[:, -2 * lh:].any())

    def _lines_in(self, box):
        x0, y0, x1, y1 = box
        m = 2
        part = self.ink[y0 + m:y1 - m, x0 + m:x1 - m].copy()
        if min(part.shape, default=0) < 6 or (part > 110).sum() < 8:
            return []
        lines = [(a + x0 + m, b + y0 + m, c + x0 + m, d + y0 + m) for a, b, c, d in text_lines(part)]
        # leftovers of the table's own lines
        return [l for l in lines if l[3] - l[1] > 0.2 * self.letter or l[2] - l[0] > 0.5 * self.letter]

    def _grid(self, x, y, across, down):
        """Rows, columns and merged cells of a table drawn with lines"""
        lh = self.letter
        ys, xs = _positions(across, 1, lh), _positions(down, 0, lh)
        if not ys or not xs or len(ys) + len(xs) < 3:
            return None
        h, w = across.shape
        # Many tables have no line on the outside.
        cols, rows = np.flatnonzero(across.any(0)), np.flatnonzero(down.any(1))
        if xs[0] - cols[0] > 1.2 * lh:
            xs.insert(0, int(cols[0]))
        if cols[-1] - xs[-1] > 1.2 * lh:
            xs.append(int(cols[-1]))
        if ys[0] - rows[0] > 1.0 * lh:
            ys.insert(0, int(rows[0]))
        if rows[-1] - ys[-1] > 1.0 * lh:
            ys.append(int(rows[-1]))
        nr, nc = len(ys) - 1, len(xs) - 1
        if nr < 1 or nc < 1 or nr * nc < 2:
            return None
        wide_a = cv2.dilate(across, np.ones((max(3, int(lh * 0.35)), 1), np.uint8)) > 0
        wide_d = cv2.dilate(down, np.ones((1, max(3, int(lh * 0.35))), np.uint8)) > 0
        group = np.arange(nr * nc).reshape(nr, nc)

        def join(a, b):
            group[group == group[b]] = group[a]

        for r in range(nr):
            for c in range(nc):
                y0, y1, x0, x1 = ys[r] + 3, ys[r + 1] - 3, xs[c] + 3, xs[c + 1] - 3
                if c + 1 < nc and y1 > y0 and wide_d[y0:y1, min(w - 1, xs[c + 1])].mean() < 0.5:
                    join((r, c), (r, c + 1))
                if r + 1 < nr and x1 > x0 and wide_a[min(h - 1, ys[r + 1]), x0:x1].mean() < 0.5:
                    join((r, c), (r + 1, c))
        cells, taken = [], np.zeros((nr, nc), bool)
        for r in range(nr):
            for c in range(nc):
                if taken[r, c]:
                    continue
                rr, cc = np.where(group == group[r, c])
                r1, c1 = int(rr.max()) + 1, int(cc.max()) + 1
                while taken[r:r1, c:c1].any():  # not a rectangle: keep the part that is free
                    c1 -= 1
                taken[r:r1, c:c1] = True
                cells.append((r, c, r1 - r, c1 - c, (x + xs[c], y + ys[r], x + xs[c1], y + ys[r1])))
        if len(cells) < 2:
            return None
        return Block("table", (x + xs[0], y + ys[0], x + xs[-1], y + ys[-1]), cells, (nr, nc))

    def _is_frame(self, b):
        """A border around the whole page or around paragraphs, not a table"""
        full = [len(c[4]) for c in b.cells if c[4]]
        return bool(full) and max(full) > 9 and len(full) < 6

    def _looks_like_chart(self, b):
        """Lines behind a chart also make a grid, but there is no text in it."""
        x0, y0, x1, y1 = b.box
        inside = [s for s, _ in self.solids if s[0] >= x0 - 5 and s[2] <= x1 + 5 and s[1] >= y0 - 5 and s[3] <= y1 + 5]
        full = sum(bool(c[4]) for c in b.cells)
        if len(inside) >= 2 and len(_bars_among(inside, self.letter)) >= 2:
            return True
        if len(inside) >= 2 and full < 0.5 * len(b.cells):
            return True
        if len(b.cells) < 6 or full > 0.6 * len(b.cells):
            return False
        # one long curve running through many cells
        n, _, stats, _ = cv2.connectedComponentsWithStats((self.ink[y0:y1, x0:x1] > 60).astype(np.uint8))
        return any(s[2] > 0.35 * (x1 - x0) and s[3] > 0.1 * (y1 - y0) for s in stats[1:])

    # ---------- charts and pictures ----------
    def _figures(self, rest, axes, tables):
        lh = self.letter
        inside = lambda s: any(_overlap(s, t.box) > 0.5 for t in tables)
        seeds = [(s, 2) for s, _ in self.solids if not inside(s)] + [(a, 3) for a in axes]
        n, _, stats, _ = cv2.connectedComponentsWithStats((rest > 60).astype(np.uint8), connectivity=8)
        for x, y, w, h, area in stats[1:].tolist():
            if h > 4.5 * lh and w > 2 * lh:
                seeds.append(((x, y, x + w, y + h), 2))
        # Bars standing on the same axis belong together, also when they are far apart.
        solids = [s for s, _ in self.solids if not inside(s) and _area(s) > 4 * lh * lh]
        near = max(5, 0.35 * lh)
        aligned = lambda a, b: a in solids and b in solids and (
            (abs(a[3] - b[3]) < near and _gap(a, b, 0) < max(9 * lh, 3.5 * (a[2] - a[0]))) or ((abs(a[0] - b[0]) < near or abs(a[2] - b[2]) < near) and _gap(a, b, 1) < max(9 * lh, 3.5 * (a[3] - a[1]))))
        single = [s for s, _ in seeds]
        for k, (s, reach) in enumerate(seeds):
            for o in single:
                if o is not s and aligned(s, o):
                    seeds[k] = (_union(seeds[k][0], o), reach)
        groups = []
        for s, reach in seeds:
            box, touching = s, True
            while touching:
                touching = [g for g in groups if _near(box, g, reach * lh)]
                for g in touching:
                    groups.remove(g)
                    box = _union(box, g)
            groups.append(box)
        groups = [g for g in groups if g[2] - g[0] > 3 * lh and g[3] - g[1] > 2.2 * lh]
        for k, g in enumerate(groups):  # axes and grid lines that cross it
            for q in self.long_rules:
                if _near(q, g, 0.7 * lh) and q[2] - q[0] < 1.6 * (g[2] - g[0]) and q[3] - q[1] < 2.5 * (g[3] - g[1]):
                    g = _union(g, q)
            groups[k] = g
        if not groups:
            return []
        rest = rest.copy()
        for g in groups:
            rest[g[1]:g[3], g[0]:g[2]] = 0
        words = labels_in(rest, lh)
        rows = []  # words at the same height
        for w in sorted(words, key=lambda w: w[1] + w[3]):
            if rows and rows[-1][-1][1] < (w[1] + w[3]) / 2 < rows[-1][-1][3]:
                rows[-1].append(w)
            else:
                rows.append([w])
        small = [s for s, _ in self.solids if _area(s) < 6 * lh * lh]
        out = []
        for core in groups:
            g = core
            width, height = core[2] - core[0], core[3] - core[1]
            if min(width, height) > 6 * lh:  # labels, title and legend around a chart
                for _ in range(3):
                    side = [w for w in words if _overlap(w, g) > 0.9 and (w[2] <= core[0] + lh or w[0] >= core[2] - lh)]
                    for w in words + small:  # beside it, also when the numbers go on above the highest bar
                        mid = (w[1] + w[3]) / 2
                        same = any(min(w[2], o[2]) > max(w[0], o[0]) for o in side)
                        reach = 4 * lh if same else lh
                        if g[1] - reach < mid < g[3] + (reach if same else 0.3 * lh) and mid < core[3] + 3 * lh and w[2] - w[0] < 0.7 * width \
                                and (-lh < core[0] - w[2] < 5 * lh or -lh < w[0] - core[2] < 10 * lh):
                            g = _union(g, w)
                near = [[w for w in row if core[0] - 9 * lh < (w[0] + w[2]) / 2 < core[2] + 9 * lh] for row in rows]
                near = [(min(w[0] for w in row), min(w[1] for w in row), max(w[2] for w in row), max(w[3] for w in row), len(row)) for row in near if row]
                off = lambda b: abs((b[0] + b[2]) / 2 - (g[0] + g[2]) / 2) / (g[2] - g[0])
                for b in near:  # under it: labels first, then an axis title or legend in the middle
                    gap, wide, labels = b[1] - g[3], b[2] - b[0], b[4] >= 3
                    if gap < -lh or b[3] > core[3] + 9 * lh:
                        continue
                    if labels and gap < 3.5 * lh and wide < 1.7 * width and b[1] - core[3] < 4.5 * lh or gap < 2.4 * lh and off(b) < 0.13 and wide < 1.1 * width:
                        g = _union(g, b[:4])
                for b in sorted(near, key=lambda b: -b[3]):  # above it: a title in the middle
                    if b[3] <= g[1] + lh and g[1] - b[3] < 3.6 * lh and b[1] > core[1] - 9 * lh and min(off(b), abs((b[0] + b[2] - core[0] - core[2]) / 2) / width) < 0.14 and b[2] - b[0] < 0.9 * width:
                        g = _union(g, b[:4])
                for q in small:  # the coloured squares of a legend
                    if _near(q, g, 1.5 * lh):
                        g = _union(g, q)
            m = int(0.25 * lh)
            out.append(Block("figure", (max(0, int(g[0]) - m), max(0, int(g[1]) - m), min(self.ink.shape[1], int(g[2]) + m), min(self.ink.shape[0], int(g[3]) + m))))
        return [b for b in out if not any(o is not b and _overlap(b.box, o.box) > 0.8 and _area(o.box) > _area(b.box) for o in out)]

    # ---------- text ----------
    def _flow(self, area, blocks):
        """Blocks of one part of the page from top to bottom, with columns and tables without lines set apart"""
        x0, y0, x1, y1 = area
        lh = self.letter
        parts = self._parts(area)
        solid = [b.box for b in blocks]
        out, top = [], y0
        for band in self._bands(parts, solid, area):
            if band.box[1] > top:
                out += self._plain((x0, top, x1, band.box[1]), blocks)
            if band.kind == "columns":
                band.columns = [self._flow(c, blocks) for c in band.columns]
            out.append(band)
            top = band.box[3]
        return out + self._plain((x0, top, x1, y1), blocks) if y1 - top > 0.3 * lh else out

    def _parts(self, area):
        x0, y0, x1, y1 = area
        n, _, s, _ = cv2.connectedComponentsWithStats((self.rest[y0:y1, x0:x1] > 90).astype(np.uint8), connectivity=8)
        s = s[1:]
        s = s[s[:, 4] >= max(5, (self.letter * 0.1) ** 2)]
        return np.stack([s[:, 0] + x0, s[:, 1] + y0, s[:, 0] + s[:, 2] + x0, s[:, 1] + s[:, 3] + y0], 1) if len(s) else np.zeros((0, 4), int)

    def _plain(self, area, blocks):
        x0, y0, x1, y1 = area
        if y1 - y0 < 3:
            return []
        lines = []
        for top, bottom in _pieces(self.rest[y0:y1, x0:x1], self.letter):  # a lonely page number is lost next to full lines
            for a, b, c, d in text_lines(self.rest[y0 + top:y0 + bottom, x0:x1].copy()):
                if d - b > 0.15 * self.letter:  # not the end of a ruled line
                    lines.append(Block("line", (a + x0, b + y0 + top, c + x0, d + y0 + top)))
        mid = lambda b: (b.box[1] + b.box[3]) / 2
        inside = [b for b in blocks if y0 <= mid(b) < y1 and x0 <= (b.box[0] + b.box[2]) / 2 < x1]
        out = lines
        for b in sorted(inside, key=lambda b: b.box[1]):  # keep the order of the lines and put the block between them
            at = next((i for i, l in enumerate(out) if mid(l) > b.box[1] and l.kind == "line"), len(out))
            out = out[:at] + [b] + out[at:]
        return out

    def _bands(self, parts, solid, area):
        """Stretches of the page with a clear gap running down through them: columns, or a table without lines"""
        lh = self.letter
        x0, y0, x1, y1 = area
        if len(parts) < 6 or x1 - x0 < 8 * lh:
            return []
        step, cell = max(2, lh * 0.5), max(2.0, lh / 4)
        rows, cols = int((y1 - y0) / step) + 1, int((x1 - x0) / cell) + 1
        used = np.zeros((rows, cols), bool)
        for a, b, c, d in [*parts.tolist(), *solid]:
            used[max(0, int((b - y0) / step)):int((d - 1 - y0) / step) + 1, max(0, int((a - x0) / cell)):int((c - 1 - x0) / cell) + 1] = True
        blank = ~used.any(1)
        need = int(np.ceil(1.35 * lh / cell))
        out, i = [], 0
        while i < rows:
            if blank[i]:
                i += 1
                continue
            seen, best, empty = np.zeros(cols, bool), None, 0
            for j in range(i, rows):
                seen |= used[j]
                empty = empty + 1 if blank[j] else 0
                if empty * step > 3.5 * lh:
                    break
                gaps = _free(seen, need)
                if not gaps:
                    break
                if j + 1 == rows or blank[j]:
                    best = (j, gaps)
            band = self._band(parts, solid, area, y0 + i * step, y0 + (best[0] + 1) * step,
                              [(x0 + a * cell, x0 + b * cell) for a, b in best[1]]) if best and (best[0] - i) * step > 2.2 * lh else None
            if band:
                out.append(band)
                i = int((band.box[3] - y0) / step) + 1
            else:  # go to the next row of text
                while i < rows and not blank[i]:
                    i += 1
        return out

    def _band(self, parts, solid, area, top, bottom, gaps):
        lh = self.letter
        x0, _, x1, _ = area
        mid = (parts[:, 1] + parts[:, 3]) / 2
        mine = parts[(mid >= top) & (mid < bottom)]
        blocks = [s for s in solid if top <= (s[1] + s[3]) / 2 < bottom and s[0] >= x0 and s[2] <= x1]
        # a long line from top to bottom between two columns of text
        upright = [q for q in self.long_rules if q[2] - q[0] < 1.5 * lh and q[3] > top and q[1] < bottom and x0 + 5 * lh < q[0] < x1 - 5 * lh]
        split = []
        for q in sorted(upright):
            x = int((q[0] + q[2]) / 2)
            pieces = sum(min(bottom, o[3]) - max(top, o[1]) for o in upright if abs(o[0] - q[0]) < 1.5 * lh)
            if pieces > max(8 * lh, 0.6 * (bottom - top)) and (not split or x - split[-1] > 5 * lh):
                split.append(x)
        split = [x for x in split if any(a - 0.5 * lh < x < b + 0.5 * lh for a, b in gaps)]
        if split and len(mine):
            band = Block("columns", (int(mine[:, 0].min()), int(mine[:, 1].min()), int(mine[:, 2].max()), int(mine[:, 3].max())))
            band.columns = [(a, band.box[1] - 1, b, band.box[3] + 1) for a, b in zip([x0, *split], [*split, x1])]
            return band
        edges = [x0, *[int((a + b) / 2) for a, b in gaps], x1]
        n = len(edges) - 1
        columns = []
        for a, b in zip(edges, edges[1:]):
            c = mine[(mine[:, 0] >= a - 2) & (mine[:, 2] <= b + 2)]
            if len(c) == 0:
                columns.append([])
                continue
            t, d = int(c[:, 1].min()), int(c[:, 3].max())
            columns.append([(p + a, q + t, r + a, s + t) for p, q, r, s in text_lines(self.rest[t:d, a:b].copy())])
        has_block = [any(a <= (s[0] + s[2]) / 2 < b for s in blocks) for a, b in zip(edges, edges[1:])]
        # rows: lines at the same height
        rows = []
        for y0, y1, c in sorted((l[1], l[3], c) for c, ls in enumerate(columns) for l in ls):
            m = (y0 + y1) / 2
            row = next((r for r in rows if r[0] < m < r[1] or y0 < (r[0] + r[1]) / 2 < y1), None)
            if row:
                row[2].add(c)
                row[0], row[1] = min(row[0], y0), max(row[1], y1)
            else:
                rows.append([y0, y1, {c}])
        rows.sort(key=lambda r: r[0])
        if any(has_block) and sum(bool(c) or h for c, h in zip(columns, has_block)) > 1:
            kind = "columns"
        else:
            while rows and len(rows[0][2]) < 2:  # a title above or a sentence below
                rows.pop(0)
            while rows and len(rows[-1][2]) < 2:
                rows.pop()
            if not rows:
                return None
            every, t, d = columns, rows[0][0], rows[-1][1]
            columns = [[l for l in c if l[1] >= t - 2 and l[3] <= d + 2] for c in columns]
            keep = [k for k in range(n) if columns[k]]
            if len(keep) < 2:
                return None
            spans = [(min(l[0] for l in columns[k]), max(l[2] for l in columns[k])) for k in keep]
            widths = [b - a for a, b in spans]
            filled = [np.median([l[2] - l[0] for l in columns[k]]) / w for k, w in zip(keep, widths)]
            counts = [len(columns[k]) for k in keep]
            paragraphs = [f > 0.78 and w > 9 * lh and c >= 3 for f, w, c in zip(filled, widths, counts)]
            if len(keep) <= 3 and all(paragraphs):
                kind, columns = "columns", every
            else:
                if len(keep) == 2 and any(w < 2.6 * lh for w in widths) and max(f if w >= 2.6 * lh else 0 for f, w in zip(filled, widths)) > 0.55:
                    return None  # a numbered list
                together = sum(len(r[2]) >= 2 for r in rows)
                if len(rows) < (2 if len(keep) > 2 else 3) or together < 0.55 * len(rows):
                    return None
                kind = "table"
        boxes = [l for c in columns for l in c] + (blocks if kind == "columns" else [])
        box = tuple(int(f(b[k] for b in boxes)) for k, f in enumerate((min, min, max, max)))
        if kind == "columns":
            band = Block("columns", box)
            band.columns = [(a, box[1] - 1, b, box[3] + 1) for a, b in zip(edges, edges[1:])]
            return band
        keep = {k: n for n, k in enumerate(k for k in range(n) if columns[k])}
        cells = {}
        for k, at in keep.items():
            for l in columns[k]:
                m = (l[1] + l[3]) / 2
                r = min(range(len(rows)), key=lambda r: abs((rows[r][0] + rows[r][1]) / 2 - m))
                cells.setdefault((r, at), []).append(l)
        return Block("table", box, [(r, c, 1, 1, cells.get((r, c), [])) for r in range(len(rows)) for c in range(len(keep))], (len(rows), len(keep)))


# ---------- helpers ----------
def letter_height(ink):
    """Typical height of the (joined) letters of the main text"""
    n, _, s, _ = cv2.connectedComponentsWithStats((ink > 100).astype(np.uint8), connectivity=8)
    s = s[1:]
    box = (s[:, 2] > 25) & (s[:, 3] > 14) & (s[:, 4] < 0.4 * s[:, 2] * s[:, 3])
    box[box] = [ink[y, x + 3:x + w - 3].mean() > 90 and ink[y + h - 1, x + 3:x + w - 3].mean() > 90 for x, y, w, h, _ in s[box]]
    s = s[~box]  # the cells of a table
    s = s[(s[:, 3] >= 6) & (s[:, 3] < max(40, 0.05 * max(ink.shape))) & (s[:, 2] < 0.3 * ink.shape[1]) & (s[:, 4] < 0.85 * s[:, 2] * s[:, 3])]
    if len(s) == 0:
        return max(8.0, ink.shape[0] * 0.6 if ink.shape[0] < 100 else 24.0)
    order = np.argsort(s[:, 3])
    return max(8.0, float(s[order, 3][np.searchsorted(np.cumsum(s[order, 4]), s[:, 4].sum() / 2)]))


def labels_in(ink, lh):
    """Boxes of short pieces of text that stand on their own, such as the numbers next to an axis"""
    joined = cv2.morphologyEx((ink > 90).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((max(3, int(lh * 0.35)), max(3, int(lh * 0.85))), np.uint8))
    n, labels, s, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, a in s[1:] if h > 0.35 * lh and w > 0.15 * lh and a > 0.08 * lh * lh]


def _pieces(ink, lh):
    """Split an area where it is empty from side to side."""
    rows = np.flatnonzero((ink > 90).sum(1) > 1)
    if len(rows) == 0:
        return []
    cuts = np.flatnonzero(np.diff(rows) > 0.55 * lh)
    out = [[int(a), int(b) + 1] for a, b in zip(rows[np.r_[0, cuts + 1]], rows[np.r_[cuts, len(rows) - 1]])]
    k = 0
    while len(out) > 1 and k < len(out):  # dots and marks belong to the nearest line
        a, b = out[k]
        if b - a >= 0.45 * lh:
            k += 1
            continue
        above, below = a - out[k - 1][1] if k else 1e9, out[k + 1][0] - b if k + 1 < len(out) else 1e9
        if min(above, below) > 1.2 * lh:
            k += 1
        elif above < below:
            out[k - 1][1] = b
            del out[k]
        else:
            out[k + 1][0] = a
            del out[k]
    return [(max(0, a - 2), b + 2) for a, b in out]


def _thin(lines, lh, long):
    """Leave out what is too thick for a line. Only long lines may be thick or double, since a row of words is thick too."""
    fine = cv2.subtract(lines, cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((max(7, int(lh * 0.45)), 1), np.uint8)))
    bold = cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((1, int(long)), np.uint8))
    bold = cv2.morphologyEx(bold, cv2.MORPH_CLOSE, np.ones((max(5, int(lh * 0.45)), 1), np.uint8))
    bold = cv2.subtract(bold, cv2.morphologyEx(bold, cv2.MORPH_OPEN, np.ones((max(9, int(lh * 1.1)), 1), np.uint8)))
    return cv2.max(fine, bold)


def _alone(lines, dark, lh):
    """Keep only horizontal lines with empty space along both sides. The tops of letters can look like a line too."""
    n, labels, s, _ = cv2.connectedComponentsWithStats(lines)
    out = np.zeros_like(lines)
    h = lines.shape[0]
    for i in range(1, n):
        x, y, w, t, _ = s[i].tolist()
        mine = labels[y:y + t, x:x + w] == i
        top, bottom = y + mine.argmax(0), y + t - mine[::-1].argmax(0)  # follows lines that are not quite level
        at = x + np.arange(w)
        thick = np.percentile(bottom - top, (10, 50, 90))
        if w < 12 * lh and thick[2] - thick[0] > max(2, 0.4 * thick[1]):  # small print, not a line of even thickness
            continue
        busy = max(np.mean([dark[np.clip(top - d, 0, h - 1), at].mean() for d in (3, 4, 5)]),
                   np.mean([dark[np.clip(bottom + d, 0, h - 1), at].mean() for d in (2, 3, 4)]))
        if busy < (0.2 if w < 12 * lh else 0.35):
            out[y:y + t, x:x + w][mine] = 255
    return out


def _has_letters(ink, lh):
    """Are there separate marks the size of letters? Lines, dots and patterns don't count."""
    h, w = ink.shape
    _, _, s, _ = cv2.connectedComponentsWithStats((ink > 110).astype(np.uint8), connectivity=8)
    s = s[1:]
    free = (s[:, 0] > 1) & (s[:, 1] > 1) & (s[:, 0] + s[:, 2] < w - 1) & (s[:, 1] + s[:, 3] < h - 1)
    size = (s[:, 3] > 0.35 * lh) & (s[:, 3] < 2.5 * lh) & (s[:, 2] > 2) & (s[:, 4] < 0.9 * s[:, 2] * s[:, 3])
    letters = free & size & ((s[:, 2] < 1.8 * s[:, 3]) | (s[:, 3] > 0.5 * lh))
    return bool(letters.any()) and (letters.sum() >= 8 or s[letters, 4].sum() > 0.4 * s[:, 4].sum())


def _bars_among(boxes, lh):
    """Numbers of the boxes that stand side by side on one line and reach to different heights"""
    out = set()
    for q in ([(a, b, c, d) for a, b, c, d in boxes], [(b, -c, d, -a) for a, b, c, d in boxes]):  # upright, then lying down
        for foot in {b[3] for b in q}:
            on = [k for k, b in enumerate(q) if abs(b[3] - foot) <= 0.25 * lh]
            wide = np.median([q[k][2] - q[k][0] for k in on])
            on = [k for k in on if 0.7 * wide <= q[k][2] - q[k][0] <= 1.4 * wide]
            tops = sorted(q[k][1] for k in on)
            if len(on) >= 3 and sum(b - a > 0.25 * lh for a, b in zip(tops, tops[1:])) >= 0.5 * (len(on) - 1):
                out.update(on)
    return out


def _closed(mask, need=0.85, part=12):
    """A rectangle around something: there is a line along all four sides."""
    m = max(3, min(mask.shape) // part)
    sides = mask[:m].any(0).mean(), mask[-m:].any(0).mean(), mask[:, :m].any(1).mean(), mask[:, -m:].any(1).mean()
    return min(sides) > need


def _fill_holes(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros_like(mask), contours, -1, 1, -1)


def _positions(mask, axis, lh):
    """Where the lines are: y of horizontal lines (axis 1) or x of vertical ones (axis 0)"""
    n, _, s, mid = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((3, 3), np.uint8)))
    length, at = (2, 1) if axis == 1 else (3, 0)
    found = sorted((mid[i][at], s[i][length]) for i in range(1, n) if s[i][length] > 1.5 * lh)
    out = []
    for p, l in found:
        if out and p - out[-1][-1][0] < 0.6 * lh:
            out[-1].append((p, l))
        else:
            out.append([(p, l)])
    return [int(round(sum(p * l for p, l in g) / sum(l for _, l in g))) for g in out]


def _free(seen, need):
    """Gaps of at least `need` between the first and last used place"""
    at = np.flatnonzero(seen)
    if len(at) < 2:
        return []
    return [(int(a) + 1, int(b)) for a, b in zip(at, at[1:]) if b - a - 1 >= need]


def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _union(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _overlap(a, b):
    """How much of a is inside b"""
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))) / max(1, _area(a))


def _gap(a, b, axis):
    """Empty space between two boxes, sideways (axis 0) or up and down (axis 1)"""
    return max(a[axis], b[axis]) - min(a[axis + 2], b[axis + 2])


def _near(a, b, reach):
    return a[0] - reach < b[2] and b[0] - reach < a[2] and a[1] - reach < b[3] and b[1] - reach < a[3]


def whiten(colour):
    """Make a light, perfectly even background colour white (tinted tables and charts made on a computer)."""
    codes = (colour >> 3).astype(np.int32) @ np.array([1024, 32, 1])
    count = np.bincount(codes.ravel(), minlength=1 << 15)
    for code in np.argsort(-count)[:5]:
        if count[code] < 0.02 * codes.size:
            break
        c = np.median(colour[codes == code], 0)
        if c.min() > 246 or c.mean() < 140:
            continue
        off = np.abs(colour.astype(np.int16) - c).max(2)
        mine = off <= 10
        if (off <= 3).sum() < 0.9 * mine.sum():  # uneven, so it is paper in a photo or scan
            continue
        inside = _fill_holes(cv2.morphologyEx(mine.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
        n, labels, s, _ = cv2.connectedComponentsWithStats(inside, connectivity=4)
        share = np.bincount(labels[~mine], minlength=n) / np.maximum(1, s[:, 4])  # writing on this colour
        written = (share > 0.01) & (s[:, 4] > 400)
        if s[1:][written[1:], 4].sum() < 0.5 * s[1:, 4].sum() and mine.mean() < 0.3:  # the bars of a chart are not a background
            continue
        inside = cv2.dilate(inside, np.ones((3, 3), np.uint8)) > 0
        colour = colour.copy()
        colour[inside] = np.clip(colour[inside] * (255 / np.maximum(c, 1)), 0, 255)
    return colour


def flatten_photo(colour):
    """If this is a photo of a sheet of paper lying on something, cut out the sheet and make it straight."""
    h, w = colour.shape[:2]
    f = 600 / max(h, w)
    if f > 1:
        return colour
    small = cv2.resize(colour, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    light = cv2.GaussianBlur(small.min(2), (5, 5), 0)  # paper is bright in every colour
    level, _ = cv2.threshold(light, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best = None
    for t in (level, level + 20, level - 20, level + 40):
        mask = cv2.morphologyEx((light > t).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(cv2.copyMakeBorder(mask, 20, 20, 20, 20, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))[20:-20, 20:-20]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        sheet = max(contours, key=cv2.contourArea)
        if not 0.12 < cv2.contourArea(sheet) / mask.size < 0.93:
            continue
        corners = _four_corners(cv2.convexHull(sheet))
        shape, own = np.zeros_like(mask), np.zeros_like(mask)
        cv2.fillPoly(shape, [corners.astype(np.int32)], 1)
        cv2.drawContours(own, [sheet], -1, 1, -1)
        fits = (shape & own).sum() / max(1, (shape | own).sum())
        contrast = np.median(light[shape > 0]) - np.median(light[shape == 0]) if (shape == 0).any() else 0
        if fits > 0.86 and contrast > 35 and (best is None or fits > best[0] + 0.01):
            best = (fits, corners, shape)
    if not best:
        return colour
    _, corners, shape = best
    around = cv2.erode(1 - shape, np.ones((7, 7), np.uint8), borderValue=1) > 0
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    detail = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    if around.any() and (detail[around] == 0).mean() > 0.6 and (detail[around] > 40).mean() > 0.002:
        return colour  # made on a computer, with something outside of the white part
    within = cv2.erode(shape, np.ones((15, 15), np.uint8), borderValue=0) > 0
    if (detail[within] > 40).mean() < 0.0015:
        return colour  # nothing is written on it, so it is not the document
    sides = shape[:, 8].mean(), shape[:, -8].mean(), shape[8].mean(), shape[-8].mean()
    if sum(x > 0.5 for x in sides) >= 3:
        return colour
    q = corners / f
    q = q + (q.mean(0) - q) * 0.012  # leave the edge of the paper out
    a, b, c, d = q
    side = lambda p, r: float(np.hypot(*(p - r)))
    width, height = int(max(side(a, b), side(d, c))), int(max(side(a, d), side(b, c)))
    m = cv2.getPerspectiveTransform(q.astype(np.float32), np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32))
    return cv2.warpPerspective(colour, m, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _four_corners(hull):
    """The corners of a sheet: top left, top right, bottom right, bottom left"""
    around = cv2.arcLength(hull, True)
    for e in np.arange(0.01, 0.12, 0.005):
        q = cv2.approxPolyDP(hull, e * around, True)
        if len(q) <= 4:
            break
    q = q.reshape(-1, 2).astype(np.float32) if len(q) == 4 else cv2.boxPoints(cv2.minAreaRect(hull))
    mid = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - mid[1], q[:, 0] - mid[0]))]  # clockwise
    tilt = [abs(np.arctan2(b[1] - a[1], b[0] - a[0])) for a, b in zip(q, np.roll(q, -1, 0))]
    return np.roll(q, -int(np.argmin(tilt)), 0)  # start with the edge that runs from left to right
