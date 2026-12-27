"""Turns a chart back into numbers.

The CNN reads the words and numbers. The values come from measuring: how high a bar is compared
with the numbers on the axis, or how big a slice of a pie is. So they are estimates, unless the
values are printed in the chart.
"""
import math
import re

import cv2
import numpy as np

from .layout import labels_in

_TO_LATIN = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬،", "0123456789.,,")
_NUMBER = re.compile(r"^[^\d\-+]{0,2}([-+]?\d[\d,]*(?:\.\d+)?|[-+]?\.\d+)\s*(%|[kKmMbB](?:n)?)?[^\d]{0,2}$")


def number(text):
    text = text.translate(_TO_LATIN).replace(" ", "")
    if text.startswith("%"):
        text = text[1:]
    if text.count(",") == 1 and "." not in text and not re.search(r",\d{3}(?!\d)", text):
        text = text.replace(",", ".")  # 1,5 is one and a half, 1,500 is fifteen hundred
    m = _NUMBER.match(text)
    if not m:
        return None
    try:
        return float(m[1].replace(",", "")) * {"k": 1e3, "m": 1e6, "b": 1e9}.get((m[2] or "")[:1].lower(), 1)
    except ValueError:
        return None


class Word:
    def __init__(self, box, text):
        self.box, self.text, self.value = box, text, number(text)
        self.x, self.y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def read_chart(page, box, read):
    """{"type", "title", "columns", "rows", "exact"} or None. `read` turns boxes on the page into texts."""
    x0, y0, x1, y1 = box
    lh = page.letter
    colour = page.colour[y0:y1, x0:x1].astype(np.int16)
    shapes, palette = _coloured_shapes(page, box)
    ink = page.ink[y0:y1, x0:x1].copy()
    n, labels, s, _ = cv2.connectedComponentsWithStats((ink > 60).astype(np.uint8), connectivity=8)
    curves = [i for i in range(1, n) if s[i][3] > 3.2 * lh or s[i][2] > 9 * lh]
    curve_mask = np.isin(labels, curves)
    ink[curve_mask] = 0
    boxes = [b for b in labels_in(ink, lh) if b[3] - b[1] < 3.5 * lh]
    texts = read([(a + x0, b + y0, c + x0, d + y0) for a, b, c, d in boxes])
    words = [Word(b, t) for b, t in zip(boxes, texts) if t]
    size = (x1 - x0, y1 - y0)

    found = _pie(shapes, palette, words, lh, size)
    if not found:
        found = _bars(shapes, palette, words, lh)
    if not found:
        found = _lines(colour, page.marks[y0:y1, x0:x1], page.rules[y0:y1, x0:x1], words, lh)
    if not found:
        return None
    used = found.pop("used")
    top = min((b[1] for b in found.pop("area")), default=0)
    title = [w for w in words if w not in used and w.y < top + lh and w.value is None]
    title.sort(key=lambda w: (round(w.y / lh), w.x))
    found["title"] = max(title, key=lambda w: (w.box[3] - w.box[1]) * (w.box[2] - w.box[0])).text if title else ""
    return found


# ---------- pieces ----------
def _coloured_shapes(page, box):
    """Filled areas split by colour: [(x0, y0, x1, y1, pixels, colour number)], [colour]"""
    x0, y0, x1, y1 = box
    lh = page.letter
    solid = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for (a, b, c, d), mask in page.solids:
        if a >= x0 - 3 and c <= x1 + 3 and b >= y0 - 3 and d <= y1 + 3:
            u, v = max(0, a - x0), max(0, b - y0)
            part = mask[v - (b - y0):, u - (a - x0):][:solid.shape[0] - v, :solid.shape[1] - u]
            solid[v:v + part.shape[0], u:u + part.shape[1]] |= part
    if not solid.any():
        return [], []
    colour = cv2.medianBlur(page.colour[y0:y1, x0:x1], 3).astype(np.int32)
    inner = cv2.erode(solid, np.ones((3, 3), np.uint8)) > 0
    pixels = colour[inner]
    if len(pixels) == 0:
        return [], []
    codes, count = np.unique((pixels // 12) @ np.array([10000, 100, 1]), return_counts=True)
    palette = []
    for k in np.argsort(-count):
        if count[k] < max(12, 0.002 * len(pixels)) or len(palette) >= 14:
            break
        c = np.array([codes[k] // 10000, codes[k] // 100 % 100, codes[k] % 100]) * 12 + 6
        if all(np.abs(c - p).sum() > 54 for p in palette):
            palette.append(c)
    if not palette:
        return [], []
    distance = np.stack([np.abs(colour - p).sum(2) for p in palette])
    nearest = distance.argmin(0)
    nearest[(solid == 0) | (distance.min(0) > 90)] = -1
    k = max(3, int(lh * 0.3))
    shapes = []
    for c in range(len(palette)):
        m = cv2.morphologyEx((nearest == c).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n, _, s, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        shapes += [(int(a), int(b), int(a + w), int(b + h), int(q), c) for a, b, w, h, q in s[1:] if q > 0.12 * lh * lh]
    return shapes, palette


def _legend(squares, words, lh):
    """{colour number: name}, and the words used for it"""
    names, used = {}, []
    for q in squares:
        y = (q[1] + q[3]) / 2
        near = [w for w in words if abs(w.y - y) < 0.8 * lh and w not in used]
        right = [w for w in near if -2 < w.box[0] - q[2] < 2.2 * lh]
        left = [w for w in near if -2 < q[0] - w.box[2] < 2.2 * lh]
        best = min(right or left, key=lambda w: min(abs(w.box[0] - q[2]), abs(q[0] - w.box[2])), default=None)
        if best is not None and q[5] not in names:
            names[q[5]] = best.text
            used.append(best)
    return names, used


def _axis(words, lh, vertical):
    """The scale: (value per pixel, value at pixel 0, words) from numbers that stand in a row"""
    numbers = [w for w in words if w.value is not None]
    best = None
    for key in ((lambda w: w.box[2]), (lambda w: w.x), (lambda w: w.box[0])) if vertical else ((lambda w: w.y),):
        for w in numbers:
            row = [o for o in numbers if abs(key(o) - key(w)) < 0.45 * lh]
            at = (lambda o: o.y) if vertical else (lambda o: o.x)
            for i, a in enumerate(row):
                for b in row[i + 1:]:
                    if abs(at(a) - at(b)) < 0.8 * lh or a.value == b.value:
                        continue
                    m = (a.value - b.value) / (at(a) - at(b))
                    if vertical and m > 0:
                        continue
                    q = a.value - m * at(a)
                    good = [o for o in row if abs(m * at(o) + q - o.value) < abs(m) * 0.35 * lh]
                    if len(good) >= 3 and (best is None or len(good) > len(best[2])):
                        fit = np.polyfit([at(o) for o in good], [o.value for o in good], 1)
                        best = (float(fit[0]), float(fit[1]), good)
    return best


def _settle(scale, zero, lh):
    """Numbers are not printed exactly at the height of their line. The foot of the bars is zero, if it is close to it."""
    m, q, words = scale
    off = m * zero + q
    step = min((abs(a.value - b.value) for a in words for b in words if a.value != b.value), default=0)
    nearest = round(off / step) * step if step else off
    return (m, q - (off - nearest), words) if abs(off - nearest) < abs(m) * 0.6 * lh else scale


def _nice(v, per_pixel):
    """Round to what can really be measured."""
    step = 10.0 ** math.ceil(math.log10(max(abs(per_pixel), 1e-12)))
    if abs(v) < 8 * step:
        step /= 10
    v = round(round(v / step) * step, 10)
    return int(v) if v == int(v) else v


def _tidy(rows):
    return [[("" if c is None else c) for c in r] for r in rows]


# ---------- bars ----------
def _bars(shapes, palette, words, lh):
    rects = [q for q in shapes if q[4] > 0.8 * (q[2] - q[0]) * (q[3] - q[1])]
    square = lambda q: max(q[2] - q[0], q[3] - q[1]) < 1.9 * lh and 0.6 < (q[2] - q[0]) / max(1, q[3] - q[1]) < 3.2
    best = None
    for vertical in (True, False):
        # Look at horizontal bars as if they were vertical ones.
        t = (lambda q: q) if vertical else (lambda q: (q[1], -q[2], q[3], -q[0], *q[4:]))
        r = [(t(q), q) for q in rects]
        bases = [b[0][3] for b in r if not square(b[1])]
        if len(bases) < 2:
            continue
        base = max(bases, key=lambda b: (sum(abs(b - o) <= 0.25 * lh for o in bases), b))
        on = [b for b in r if abs(b[0][3] - base) <= 0.3 * lh or abs(b[0][1] - base) <= 0.3 * lh]
        grew = True  # pieces stacked on top of others
        while grew:
            more = [b for b in r if b not in on and any(abs(b[0][3] - o[0][1]) <= 0.35 * lh and abs(b[0][0] - o[0][0]) < 0.35 * lh
                                                       and abs(b[0][2] - o[0][2]) < 0.35 * lh for o in on)]
            on += more
            grew = bool(more)
        widths = [b[0][2] - b[0][0] for b in on]
        same = np.median(widths)
        on = [b for b, w in zip(on, widths) if 0.6 * same < w < 1.6 * same]
        if len(on) < 2:
            continue
        scale = _axis(words, lh, vertical)
        if scale:
            scale = _settle(scale, base if vertical else -base, lh)
        score = len(on) + (3 if scale else 0) + (0 if vertical else -0.5)
        if best is None or score > best[0]:
            best = (score, vertical, base, on, scale)
    if not best:
        return None
    _, vertical, base, on, scale = best
    on = sorted((b for b in on), key=lambda b: b[0][0])
    plot = [q for _, q in on]
    names, used = _legend([q for q in shapes if q not in plot and square(q)], words, lh)
    free = [w for w in words if w not in used and not (scale and w in scale[2])]
    # printed values at the end of the bars or inside them
    printed = {}
    for k, (b, q) in enumerate(on):
        near = []
        for w in free:
            if w.value is None:
                continue
            along, across = (w.x, w.y) if vertical else (w.y, w.x)
            low, high = (q[0], q[2]) if vertical else (q[1], q[3])
            tip = q[1] if vertical else q[2]
            away = (tip - w.box[3]) if vertical else (w.box[0] - tip)
            inside = q[0] <= w.x <= q[2] and q[1] <= w.y <= q[3]
            if low - 0.35 * lh <= along <= high + 0.35 * lh and (-0.4 * lh < away < 1.3 * lh or inside):
                near.append((0 if inside else abs(away), w))
        if near:
            printed[k] = min(near, key=lambda n: n[0])[1]
    exact = len(printed) >= 0.7 * len(on)
    if not exact and not scale:
        return None
    length = [b[3] - b[1] for b, _ in on]
    ratio = None
    if exact:  # printed values must grow with the bars
        v = [abs(printed[k].value) / max(1, length[k]) for k in printed]
        ratio = float(np.median(v))
        if scale and np.mean([abs(x - ratio) < 0.25 * ratio for x in v]) < 0.6:
            exact = False
    # which bars belong to one label
    names_at = [w for w in free if w not in printed.values()]
    if vertical:
        if scale:  # a number of the scale that touches the axis line is not a name
            a, b = min(w.box[0] for w in scale[2]), max(w.box[2] for w in scale[2])
            names_at = [w for w in names_at if w.box[2] < a or w.box[0] > b or (w.value is None and w.y > base + 0.6 * lh)]
        under = [w for w in names_at if w.box[1] > base - 0.5 * lh]
        first = min((w.y for w in under), default=0)
        labels = [w for w in under if abs(w.y - first) < 0.7 * lh]
        middle = lambda w: w.x
    else:
        left = min(q[0] for q in plot)
        right = max(q[2] for q in plot)
        a, b = [w for w in names_at if w.box[2] < left + 0.5 * lh], [w for w in names_at if w.box[0] > right - 0.5 * lh]
        labels = a if len(a) >= len(b) else b
        lo, hi = min(q[1] for q in plot) - lh, max(q[3] for q in plot) + lh
        labels = [w for w in labels if lo < w.y < hi]
        middle = lambda w: w.y
    colours = list(dict.fromkeys(q[5] for q in plot))
    repeated = [c for c in colours if sum(q[5] == c for q in plot) >= 2]
    several = len(repeated) >= 2 and len(repeated) >= 0.6 * len(colours)
    centres = [((b[0] + b[2]) / 2) for b, _ in on]
    if several:
        slots = _groups(centres, [q[5] for _, q in on], [middle(w) for w in labels])
    else:
        slots = _columns(centres, 0.4 * float(np.median([b[2] - b[0] for b, _ in on])))
        colours = [None]
    rows = []
    for slot in slots:
        c = float(np.mean([centres[k] for k in slot]))
        w = min(labels, key=lambda w: abs(middle(w) - c), default=None)
        spread = (max(centres) - min(centres)) / max(1, len(slots) - 1) if len(slots) > 1 else 1e9
        w = w if w is not None and abs(middle(w) - c) < 0.6 * spread else None
        cells = []
        for colour in colours:
            mine = [k for k in slot if colour is None or on[k][1][5] == colour]
            if not mine:
                cells.append(None)
                continue
            k = max(mine, key=lambda k: length[k])
            b = on[k][0]
            if k in printed and exact:
                v = printed[k].value  # the minus may be a piece of an error bar
                cells.append(_plain(v if v >= 0 or abs(b[3] - base) > 0.3 * lh else -v))
            elif scale:
                m, q, _ = scale
                tip, foot = (b[1], b[3]) if vertical else (-b[1], -b[3])
                stacked = abs(b[3] - base) > 0.3 * lh and abs(b[1] - base) > 0.3 * lh
                if stacked:
                    v = abs(m) * abs(b[3] - b[1])
                elif abs(b[3] - base) > 0.3 * lh:  # hangs below the axis
                    v = m * foot + q
                else:
                    v = m * tip + q
                cells.append(_nice(v, m))
            else:
                cells.append(_nice(length[k] * ratio, ratio))
        rows.append([w.text if w else "", *cells])
        if w:
            used.append(w)
    if len(rows) < 2:
        return None
    head = [names.get(c, f"Series {k + 1}") if c is not None else "Value" for k, c in enumerate(colours)]
    used += [*printed.values(), *(scale[2] if scale else [])]
    return {"type": "bar", "columns": ["", *head], "rows": _tidy(rows), "exact": exact, "used": used, "area": plot}


def _plain(v):
    return int(v) if v == int(v) else v


def _columns(centres, width):
    """Bars at the same place (stacked) belong together."""
    out = []
    for k in np.argsort(centres):
        if out and centres[k] - centres[out[-1][-1]] < width:
            out[-1].append(int(k))
        else:
            out.append([int(k)])
    return out


def _groups(centres, colours, labels):
    """Bars next to each other in different colours form one group per label."""
    order = [int(k) for k in np.argsort(centres)]
    if len(labels) >= 2:
        slots = {}
        for k in order:
            slots.setdefault(int(np.argmin([abs(l - centres[k]) for l in labels])), []).append(k)
        if all(len({colours[k] for k in s}) == len(s) for s in slots.values()):
            return [slots[k] for k in sorted(slots, key=lambda k: labels[k])]
    out = []
    for k in order:
        if out and colours[k] not in {colours[o] for o in out[-1]}:
            out[-1].append(k)
        else:
            out.append([k])
    return out


# ---------- pies ----------
def _pie(shapes, palette, words, lh, size):
    big = [q for q in shapes if min(q[2] - q[0], q[3] - q[1]) > 0.8 * lh and q[4] > 1.5 * lh * lh]
    if not big:
        return None
    lead = max(big, key=lambda q: q[4])
    group, grew = [lead], True
    while grew:
        box = [f(q[k] for q in group) for k, f in enumerate((min, min, max, max))]
        more = [q for q in big if q not in group and q[0] < box[2] + 0.5 * lh and box[0] - 0.5 * lh < q[2] and q[1] < box[3] + 0.5 * lh and box[1] - 0.5 * lh < q[3]]
        group += more
        grew = bool(more)
    w, h = box[2] - box[0], box[3] - box[1]
    area = sum(q[4] for q in group)
    round_ = area / (math.pi / 4 * w * h)
    rectangular = sum(q[4] > 0.9 * (q[2] - q[0]) * (q[3] - q[1]) for q in group)
    if len(group) < 2 or min(w, h) < 5 * lh or not 0.82 < w / h < 1.22 or not 0.35 < round_ < 1.06 or rectangular > 0.3 * len(group):
        return None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    rest = [q for q in shapes if q not in group]
    names, used = _legend(rest, words, lh)
    by_colour = {}
    for q in group:
        by_colour.setdefault(q[5], []).append(q)
    percent = [x for x in words if x.value is not None and x not in used]
    direction = lambda x, y: math.atan2(y - cy, x - cx)
    rows, exact = [], 0
    for c, pieces in by_colour.items():
        share = 100 * sum(q[4] for q in pieces) / area
        q = max(pieces, key=lambda q: q[4])
        px, py = (q[0] + q[2]) / 2, (q[1] + q[3]) / 2
        a = direction(px, py)
        apart = lambda x: abs((direction(x.x, x.y) - a + math.pi) % (2 * math.pi) - math.pi)
        reach = max(0.35, share / 100 * math.pi)
        value = min((x for x in percent if apart(x) < reach and abs(x.value - share) < max(4, 0.25 * share)), key=apart, default=None)
        if value:
            percent.remove(value)
            used.append(value)
            exact += 1
        name = names.get(c)
        if name is None:
            free = [x for x in words if x.value is None and x not in used and x.y > box[1] - 3 * lh and math.hypot(x.x - cx, x.y - cy) < 0.95 * w]
            x = min((x for x in free if apart(x) < reach), key=apart, default=None)
            if x:
                name = x.text
                used.append(x)
        rows.append((a, [name or "", _plain(value.value) if value else round(share, 1 if share < 10 else 0)]))
    if sum(bool(r[1][0]) for r in rows) < 0.5 * len(rows) and exact < 0.5 * len(rows):  # a photo or a logo
        return None
    rows.sort(key=lambda r: (r[0] + math.pi / 2) % (2 * math.pi))  # clockwise from the top
    return {"type": "pie", "columns": ["", "%"], "rows": _tidy([[r[0], _plain(r[1])] for _, r in rows]), "exact": exact == len(rows), "used": used, "area": [tuple(box)]}


# ---------- lines ----------
def _lines(colour, marks, rules, words, lh):
    scale = _axis(words, lh, True)
    if not scale:
        return None
    lowest = max(scale[2], key=lambda w: w.y).y  # the horizontal axis
    level = [y for y in np.flatnonzero((rules > 0).sum(1) > 0.4 * rules.shape[1]) if abs(y - lowest) < 0.6 * lh]
    if level:
        scale = _settle(scale, float(np.mean(level)), lh)
    m, q, numbers = scale
    top, bottom = min(w.y for w in numbers) - 0.5 * lh, max(w.y for w in numbers) + 0.5 * lh
    floor = [y for y in np.flatnonzero((rules > 0).sum(1) > 0.4 * rules.shape[1]) if bottom < y < bottom + 5 * lh]
    if floor:  # the lowest numbers may be unreadable
        bottom = float(floor[-1])
    left_side = np.mean([w.x for w in numbers]) < colour.shape[1] / 2
    x0 = int(max(w.box[2] for w in numbers) + 0.3 * lh) if left_side else 0
    x1 = colour.shape[1] if left_side else int(min(w.box[0] for w in numbers) - 0.3 * lh)
    under = [w for w in words if w.box[1] > bottom - 0.6 * lh and w not in numbers and x0 - 2 * lh < w.x < x1 + lh]
    rows = [sorted((w for w in under if abs(w.y - o.y) < 0.7 * lh), key=lambda w: w.x) for o in sorted(under, key=lambda w: w.y)]
    labels = next((r for r in rows if len(r) >= 2), [])  # the first row under the axis
    if len(labels) < 2 or x1 - x0 < 5 * lh:
        return None
    area = marks[int(max(0, top)):int(bottom) + 1, x0:x1] > 0
    part = colour[int(max(0, top)):int(bottom) + 1, x0:x1]
    # axes and grid lines run straight from one side to the other
    area = area & ~(area.mean(1) > 0.85)[:, None] & ~(area.mean(0) > 0.85)[None]
    for w in words:
        a, b, c, d = w.box
        area[max(0, int(b - max(0, top))):max(0, int(d - max(0, top))), max(0, a - x0):max(0, c - x0)] = False
    pixels = part[area].astype(np.int32)
    if len(pixels) < 3 * lh:
        return None
    codes, count = np.unique((pixels // 24) @ np.array([10000, 100, 1]), return_counts=True)
    palette = []
    for k in np.argsort(-count)[:60]:
        c = np.array([codes[k] // 10000, codes[k] // 100 % 100, codes[k] % 100]) * 24 + 12
        if count[k] >= 0.02 * len(pixels) and all(np.abs(c - p).sum() > 110 for p in palette) and len(palette) < 8:
            palette.append(c)
    distance = np.stack([np.abs(part - p).sum(2) for p in palette])
    nearest = distance.argmin(0)
    series = []
    for k in range(len(palette)):
        mask = area & (nearest == k) & (distance[k] < 130)
        columns = np.flatnonzero(mask.any(0))
        if len(columns) < 0.4 * (labels[-1].x - labels[0].x) or np.median(mask.sum(0)[columns]) > 1.6 * lh:
            continue
        ys = np.array([np.median(np.flatnonzero(mask[:, c])) for c in columns])
        jumps = np.abs(np.diff(ys)) / np.maximum(1, np.diff(columns))
        if np.percentile(jumps, 80) > 6:  # scattered dots, not a line
            continue
        near = lambda o: np.interp(columns, o[1], o[2])
        if any(np.median(np.abs(near(o) - ys)) < 0.25 * lh and np.percentile(np.abs(near(o) - ys), 80) < 0.4 * lh for o in series):
            continue  # the soft edge of a line that we already have
        series.append((k, columns, ys))
    if not series:
        return None
    squares = []
    for k, _, _ in series:  # the same colours in the legend
        away = np.abs(colour - palette[k]).sum(2) < 90
        away[int(max(0, top)):int(bottom) + 1, x0:x1] &= ~area
        n, _, s, _ = cv2.connectedComponentsWithStats(cv2.dilate((away & (marks > 0)).astype(np.uint8), np.ones((3, 3), np.uint8)))
        squares += [(int(a), int(b), int(a + w), int(b + h), int(p), k) for a, b, w, h, p in s[1:] if w < 4 * lh and h < 1.5 * lh and p > 0.1 * lh * lh]
    names, used = _legend(squares, [w for w in words if w not in labels and w not in numbers], lh)
    rows = []
    for w in labels:
        row = [w.text]
        for k, columns, ys in series:
            near = np.abs(columns + x0 - w.x) <= max(2, 0.1 * lh)
            if not near.any():
                j = int(np.argmin(np.abs(columns + x0 - w.x)))
                near = np.arange(len(columns)) == j if abs(columns[j] + x0 - w.x) < 0.8 * lh else near
            row.append(_nice(m * (float(np.median(ys[near])) + max(0, int(top))) + q, m) if near.any() else None)
        rows.append(row)
    if sum(v is not None for r in rows for v in r[1:]) < 0.5 * len(rows) * len(series):
        return None
    head = [names.get(k, "Value" if len(series) == 1 else f"Series {i + 1}") for i, (k, _, _) in enumerate(series)]
    return {"type": "line", "columns": ["", *head], "rows": _tidy(rows), "exact": False, "used": [*used, *labels, *numbers],
            "area": [(x0, int(top), x1, int(bottom))]}
