"""Turning pictures into clean text lines. Training and the website share this code,
so the model always sees the same kind of image it was trained on."""
import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import HEIGHT


def load_colour(source):
    """Open a picture (path or file object) as an RGB array."""
    return np.asarray(_open(source).convert("RGB"))


def load_gray(source):
    """Open a picture (path or file object) as a grayscale array."""
    return np.asarray(_open(source).convert("L"))


def _open(source):
    im = ImageOps.exif_transpose(Image.open(source))
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    if im.mode not in ("L", "RGB"):
        im = im.convert("L" if im.mode in ("1", "I", "I;16", "F") else "RGB")
    if max(im.size) > 2600:
        im.thumbnail((2600, 2600), Image.LANCZOS)
    return im


def see(colour):
    """Grayscale, but with coloured letters (yellow, light blue, pink) as dark as they look to the eye."""
    gray, low = cv2.cvtColor(colour, cv2.COLOR_RGB2GRAY), colour.min(2)
    strength = colour.max(2).astype(np.int16) - low
    strong = np.clip((strength - np.median(strength) - 30) / 60, 0, 1).astype(np.float32)
    return np.round(gray * (1 - strong) + low * strong).astype(np.uint8) if strong.any() else gray


def _flat_paper(g):
    """Paper brightness of a small crop: a tilted plane fitted to the pixels that are not ink."""
    h, w = g.shape
    ys, xs = np.mgrid[0:h, 0:w]
    a = np.stack([np.ones(h * w), xs.ravel() / w - 0.5, ys.ravel() / h - 0.5], 1).astype(np.float32)
    v = g.ravel()
    t, _ = cv2.threshold(np.clip(g, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    some = np.arange(0, v.size, max(1, v.size // 3000))  # a sample of pixels is enough
    full, a, v = a, a[some], v[some]
    keep = v > t
    span = np.percentile(v, 99.5) - np.percentile(v, 0.5)
    c, fit = np.array([np.percentile(v, 95), 0, 0], np.float32), None
    for _ in range(4):
        if keep.sum() < 0.04 * v.size:
            break
        c = np.linalg.lstsq(a[keep], v[keep], rcond=None)[0]
        fit = a @ c
        keep = v > fit - 0.22 * span
    return (full @ c).astype(np.float32).reshape(h, w)


def page_paper(g):
    """Paper brightness around each spot of a page, so shadows can be removed."""
    h, w = g.shape
    s = min(1.0, 400 / max(h, w))
    small = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    k = min(max(3, int(min(small.shape) * 0.5) | 1), 81)
    padded = cv2.copyMakeBorder(small, k, k, k, k, cv2.BORDER_REPLICATE)
    paper = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    paper = cv2.GaussianBlur(paper, (0, 0), k / 6)[k:-k, k:-k]
    return cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR)


def is_dark(gray):
    """Light letters on a dark background?"""
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    dark_part, dark_border = (gray <= t).mean(), (border <= t).mean()
    return dark_part > 0.65 or (dark_part > 0.4 and dark_border > 0.6)


def to_ink(gray):
    """0 = paper, 255 = ink. Handles dark backgrounds, shadows and faint print."""
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, 0.5), np.percentile(g, 99.5)
    if hi - lo < 12 and (min(g.shape) < 150 or np.ptp(np.percentile(g, (0.03, 99.97))) < 40):
        return np.zeros(gray.shape, np.uint8)
    if is_dark(gray):
        g = 255 - g
    paper = _flat_paper(g) if min(g.shape) < 150 else page_paper(g)
    ink = np.clip(paper - g, 0, None)
    top = np.percentile(ink, 99.7)
    if min(g.shape) >= 150:  # a page with only a few words on it
        few = np.percentile(ink, 99.97)
        top = max(top, 0.6 * few) if few > 40 else top
    if top < 10:
        return np.zeros(gray.shape, np.uint8)
    noise = 1.48 * np.median(np.abs(g - paper)[ink < 0.3 * top]) if (ink < 0.3 * top).any() else 0
    low = min(0.3, max(0.08, 2.5 * noise / top))  # ignore paper grain
    return np.clip((ink / top - low) / (0.92 - low) * 255, 0, 255).astype(np.uint8)


def tight_box(ink, threshold=80):
    ys, xs = np.where(ink > threshold)
    if len(ys) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def fit_line(ink, pad=0.08, height=HEIGHT):
    """Crop to the ink, add a small margin, and scale to the model's height."""
    box = tight_box(ink)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    crop = ink[y0:y1, x0:x1]
    h, w = crop.shape
    if h < w * 0.02:
        return None
    p = max(1, round(h * pad))
    crop = cv2.copyMakeBorder(crop, p, p, p + 2, p + 2, cv2.BORDER_CONSTANT, value=0)
    new_w = max(12, round(crop.shape[1] * height / crop.shape[0]))
    interp = cv2.INTER_AREA if crop.shape[0] > height else cv2.INTER_LINEAR
    return cv2.resize(crop, (new_w, height), interpolation=interp)


def deskew_angle(mask):
    h, w = mask.shape
    s = min(1.0, 700 / max(h, w))
    small = cv2.resize(mask, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    if sw < 60:
        return 0.0

    def score(a):
        m = cv2.getRotationMatrix2D((sw / 2, sh / 2), a, 1)
        p = cv2.warpAffine(small, m, (sw, sh)).sum(1, dtype=np.float64)
        return ((p[1:] - p[:-1]) ** 2).sum()

    best = max(np.arange(-10, 10.1, 1.0), key=score)
    best = max(np.arange(best - 0.8, best + 0.81, 0.2), key=score)
    return float(best) if abs(best) >= 0.3 and score(best) > 1.08 * score(0) else 0.0


def turn(picture, angle, paper=None):
    """Rotate a picture by a small angle, keeping all of it. Without `paper` the edges are repeated."""
    h, w = picture.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    grow = int(abs(np.sin(np.radians(angle))) * max(h, w) / 2) + 2
    m[:, 2] += grow
    size = (w + 2 * grow, h + 2 * grow)
    if paper is None:
        return cv2.warpAffine(picture, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpAffine(picture, m, size, flags=cv2.INTER_LINEAR, borderValue=paper)


def find_lines(gray):
    """Return (straightened gray picture, ink map, [line boxes]) in reading order."""
    if min(gray.shape) < 3:
        return gray, np.zeros_like(gray), []
    if gray.shape[0] < 60:  # tiny crops: enlarge so shapes survive
        f = 60 / gray.shape[0]
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    ink = to_ink(gray)
    angle = deskew_angle((ink > 110).astype(np.uint8) * 255)
    if angle:
        gray, ink = turn(gray, angle), turn(ink, angle, 0)
    return gray, ink, text_lines(ink)


def text_lines(ink):
    """Boxes of the lines of text in an ink map. Ruled lines and frames are erased from it."""
    H, W = ink.shape
    n, labels, stats, centers = cv2.connectedComponentsWithStats((ink > 100).astype(np.uint8), connectivity=8)
    parts = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        rule = (w > 12 * h and w > 0.3 * W and h < 0.03 * H + 3) or (h > 12 * w and h > 0.4 * H and w < 0.02 * W + 3)
        frame = w > 0.6 * W and h > 0.6 * H and area < 0.15 * w * h and n > 4
        if rule or frame:
            ink[labels == i] = 0
        elif area >= 4:
            parts.append((x, y, w, h, area))
    if not parts:
        return []
    parts = np.array(parts)
    heights, areas = parts[:, 3], parts[:, 4]
    order = np.argsort(heights)
    letter_h = heights[order][np.searchsorted(np.cumsum(areas[order]), areas.sum() / 2)]  # typical joined-letter height
    letter_h = max(8, letter_h)
    big_enough = areas >= max(4, (letter_h * 0.07) ** 2)
    parts = parts[big_enough]
    if len(parts) == 0:
        return []

    # Rows of text are peaks in the amount of ink per pixel row.
    profile = np.zeros(H)
    for x, y, w, h, a in parts:
        profile[y:y + h] += a / h
    smooth = cv2.GaussianBlur(profile.reshape(-1, 1), (1, int(letter_h * 1.2) | 1), letter_h * 0.22,
                              borderType=cv2.BORDER_CONSTANT).ravel()
    peaks = [i for i in range(H) if smooth[i] > 0.08 * smooth.max()
             and smooth[i] == smooth[max(0, i - int(letter_h * 0.7)):i + int(letter_h * 0.7) + 1].max()]
    rows = []
    for p in peaks:
        if rows and p - rows[-1] < letter_h * 0.7:
            continue
        if rows:
            valley = smooth[rows[-1]:p + 1].min()
            if valley > 0.55 * min(smooth[rows[-1]], smooth[p]):  # same row, no real gap
                if smooth[p] > smooth[rows[-1]]:
                    rows[-1] = p
                continue
        rows.append(p)
    if not rows:
        rows = [int(np.argmax(smooth))]
    cuts = [0] + [a + int(np.argmin(smooth[a:b + 1])) for a, b in zip(rows, rows[1:])] + [H]

    lines = []
    for top, bottom in zip(cuts, cuts[1:]):
        cy = parts[:, 1] + parts[:, 3] / 2
        row = parts[(cy >= top) & (cy < bottom)]
        if len(row) == 0:
            continue
        row_h = np.percentile(row[:, 3], 90)
        if row_h < letter_h * 0.3 and len(rows) > 1:
            continue
        # Split far-apart pieces (columns, labels), read from right to left.
        row = row[np.argsort(-(row[:, 0] + row[:, 2]))]
        groups, left = [[row[0]]], row[0][0]
        for r in row[1:]:
            if left - (r[0] + r[2]) > 3.0 * max(row_h, letter_h):
                groups.append([r])
            else:
                groups[-1].append(r)
            left = min(left, r[0])
        for g in groups:
            g = np.array(g)
            x0, y0 = g[:, 0].min(), g[:, 1].min()
            x1, y1 = (g[:, 0] + g[:, 2]).max(), (g[:, 1] + g[:, 3]).max()
            if g[:, 4].sum() < 0.02 * letter_h ** 2:
                continue
            lines.append((int(x0), int(max(y0, 0)), int(x1), int(y1)))
    return lines


def count_rows(boxes):
    """How many separate lines of text these boxes are (specks and dots don't count)."""
    tall = max((b[3] - b[1] for b in boxes), default=0)
    rows = 0
    bottom = -1
    for _, y0, _, y1 in sorted(boxes, key=lambda b: b[1]):
        if y1 - y0 > 0.45 * tall and y0 >= bottom - 0.25 * (y1 - y0):
            rows, bottom = rows + 1, y1
    return rows


def crop_to_line(gray):
    """For datasets whose pictures are already cut to one line: clean up and scale."""
    if gray.shape[0] < 60:
        gray = cv2.resize(gray, None, fx=60 / gray.shape[0], fy=60 / gray.shape[0], interpolation=cv2.INTER_CUBIC)
    ink = to_ink(gray)
    h, w = ink.shape
    edge = max(2, int(min(w * 0.06, h * 0.8)))
    full = (ink > 100).mean(0) > 0.75  # black page edges left over from scanning
    for side in (slice(0, edge), slice(w - edge, w)):
        if full[side].any():
            ink[:, side] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ink > 80).astype(np.uint8), connectivity=8)
    if n > 1:
        # Judge size by the writing itself, not the picture, or the dots of small letters look like dirt.
        heights, areas = stats[1:, 3], stats[1:, 4]
        order = np.argsort(heights)
        letter_h = heights[order][np.searchsorted(np.cumsum(areas[order]), areas.sum() / 2)]
        specks = 1 + np.flatnonzero(areas < max(3, (letter_h * 0.05) ** 2))
        ink[np.isin(labels, specks)] = 0
    return fit_line(ink)


def middle_line(gray):
    """Cut a rough crop down to the line in its middle, without the bits of the lines above and below."""
    page, _, boxes = find_lines(gray)
    middle = page.shape[0] / 2
    b = np.array([b for b in boxes if b[1] < middle < b[3]])
    if len(b) == 0:
        return None
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    m = max(2, round((y1 - y0) * 0.04))
    return page[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]


def picture_to_line(gray):
    """Treat a whole picture as one line of text (used for your own examples).
    Returns (line, how many lines of text the picture really has)."""
    gray, ink, boxes = find_lines(gray)
    if not boxes:
        return None, 0
    b = np.array(boxes)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    return fit_line(ink[y0:y1, x0:x1]), count_rows(boxes)
