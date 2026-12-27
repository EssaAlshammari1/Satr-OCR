"""Alphabet (Arabic and English only), text clean-up, and the order the CNN reads characters in.

The CNN scans a picture from left to right. English is written that way, Arabic is
not, and one line can mix both. So labels are changed to "visual" order (as seen from
left to right) for training, and the model's output is changed back afterwards.
"""
import re
import unicodedata

ARABIC = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي" + "ءآأؤإئةى"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
LATIN = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
PUNCTUATION = " .,،:;؛!?؟'\"()-/%&+*=@#_$"
BASE_CHARS = PUNCTUATION + DIGITS + LATIN + ARABIC_DIGITS + ARABIC

_AR = "\u0620-\u064a\u0671-\u06d3"
_ALNUM = "0-9A-Za-z٠-٩"
_MARKS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_SAME = str.maketrans({"ی": "ي", "ک": "ك", "٪": "%", "’": "'", "‘": "'", "`": "'", "“": '"', "”": '"', "„": '"', "«": '"',
                       "»": '"', "–": "-", "—": "-", "‐": "-", "‑": "-", "⸗": "-", "٫": ".", "٬": ",",
                       **{chr(0x6f0 + i): d for i, d in enumerate(ARABIC_DIGITS)}})
_TO_ARABIC, _TO_LATIN = str.maketrans("?,;", "؟،؛"), str.maketrans("؟،؛", "?,;")
_MIRROR = str.maketrans("()[]<>", ")(][><")

_ATOM = rf"[{_ALNUM}]+(?:[.,:/،][{_ALNUM}]+)*"           # a number, date or Latin word
_ATOMS = re.compile(rf"{_ATOM}(?:[^{_AR}{_ALNUM}]+{_ATOM})*")
_ONE_ATOM = re.compile(_ATOM)
_ARABIC_RUN = re.compile(rf"[{_AR}](?:[^A-Za-z]*[{_AR}])?")


def right_to_left(text):
    """Is this line mainly Arabic?"""
    arabic, latin = len(re.findall(f"[{_AR}]", text)), len(re.findall("[A-Za-z]", text))
    if arabic or latin:
        return arabic >= latin
    return bool(re.search("[٠-٩]", text)) or not re.search("[0-9]", text)


def clean(text):
    """Normalise a label: no vowel marks, no stretching, single spaces, one style of punctuation."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(unicodedata.normalize("NFD", c)[0] if "\u00c0" <= c <= "\u024f" else c for c in text)  # é -> e
    text = " ".join(_MARKS.sub("", unicodedata.normalize("NFC", text)).translate(_SAME).split())
    if right_to_left(text):
        return re.sub(r"(?<![0-9])[,]|[,](?![0-9])|[?;]", lambda m: m[0].translate(_TO_ARABIC), text)
    return text.translate(_TO_LATIN)


def tidy(text):
    """Dataset labels often put a space before punctuation: "hello ." -> "hello." """
    text = re.sub(r"\s+([.,،:;؛!?؟)])", r"\1", clean(text))
    if text.count('"') == 2:
        text = re.sub(r'"\s*(.*?)\s*"', r'"\1"', text)
    return re.sub(r"\(\s+", "(", text).strip()


def _rtl_segments(text, start, end):
    """Pieces of a right-to-left stretch, in the order seen from left to right."""
    out, at = [], start
    for m in _ATOMS.finditer(text, start, end):
        # Latin words next to each other form one left-to-right piece; separate numbers don't.
        spans = [m.span()] if re.search("[A-Za-z]", m[0]) else [a.span() for a in _ONE_ATOM.finditer(text, *m.span())]
        for s, e in spans:
            out += [(at, s, False), (s, e, True)]
            at = e
    out.append((at, end, False))
    return [p for p in reversed(out) if p[0] < p[1]]


def segments(text):
    """[(start, end, is it left-to-right)] in the order seen from left to right."""
    if right_to_left(text):
        return _rtl_segments(text, 0, len(text))
    out, at = [], 0
    for m in _ARABIC_RUN.finditer(text):
        out.append((at, m.start(), True))
        out += _rtl_segments(text, *m.span())
        at = m.end()
    out.append((at, len(text), True))
    return [p for p in out if p[0] < p[1]]


def flip_with_order(text):
    """(text in the other order, where each character came from)"""
    chars, order = [], []
    for s, e, ltr in segments(text):
        idx = range(s, e) if ltr else range(e - 1, s - 1, -1)
        order += idx
        chars += [text[i] if ltr else text[i].translate(_MIRROR) for i in idx]
    return "".join(chars), order


def flip(text):
    """Written order <-> visual order. Applying it twice gives the text back."""
    return flip_with_order(text)[0]
