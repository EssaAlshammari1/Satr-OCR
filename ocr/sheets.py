"""Writes tables to an Excel file (.xlsx)."""
import io
import re
import zipfile
from xml.sax.saxutils import escape

_LATIN = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
_NOT_ALLOWED = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
_HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_RELS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def workbook(tables):
    """`tables` is a list of {"cells": [{row, column, rows, columns, text}], "rtl"}. Each one gets its own sheet."""
    out = io.BytesIO()
    many = range(1, len(tables) + 1)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _HEAD + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   + "".join(f'<Override PartName="/xl/worksheets/sheet{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for n in many)
                   + "</Types>")
        z.writestr("_rels/.rels", _HEAD + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{_RELS}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", _HEAD + f'<workbook xmlns="{_MAIN}" xmlns:r="{_RELS}"><sheets>'
                   + "".join(f'<sheet name="Table {n}" sheetId="{n}" r:id="rId{n}"/>' for n in many) + "</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels", _HEAD + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(f'<Relationship Id="rId{n}" Type="{_RELS}/worksheet" Target="worksheets/sheet{n}.xml"/>' for n in many) + "</Relationships>")
        for n, table in zip(many, tables):
            z.writestr(f"xl/worksheets/sheet{n}.xml", _sheet(table))
    return out.getvalue()


def _sheet(table):
    rows, merged, widths = {}, [], {}
    for c in table["cells"]:
        r, k, text = int(c["row"]), int(c["column"]), _NOT_ALLOWED.sub("", str(c["text"]))[:32000]
        if not (0 <= r < 1_048_576 and 0 <= k < 16_384):
            raise ValueError("This table is too big for Excel.")
        rows.setdefault(r, {})[k] = text
        down, across = int(c.get("rows", 1)), int(c.get("columns", 1))
        if down * across > 1:
            merged.append(f"{_name(k)}{r + 1}:{_name(k + across - 1)}{r + down}")
        else:
            widths[k] = max(widths.get(k, 8), min(60, len(text) + 3))
    data = "".join(f'<row r="{r + 1}">' + "".join(_cell(r, k, t) for k, t in sorted(cells.items()) if t) + "</row>" for r, cells in sorted(rows.items()))
    columns = "".join(f'<col min="{k + 1}" max="{k + 1}" width="{w}" customWidth="1"/>' for k, w in sorted(widths.items()))
    return (_HEAD + f'<worksheet xmlns="{_MAIN}"><sheetViews><sheetView workbookViewId="0"{" rightToLeft=" + chr(34) + "1" + chr(34) if table.get("rtl") else ""}/></sheetViews>'
            + (f"<cols>{columns}</cols>" if columns else "") + f"<sheetData>{data}</sheetData>"
            + (f'<mergeCells count="{len(merged)}">' + "".join(f'<mergeCell ref="{m}"/>' for m in merged) + "</mergeCells>" if merged else "") + "</worksheet>")


def _cell(r, k, text):
    value = _number(text)
    if value is not None:
        return f'<c r="{_name(k)}{r + 1}"><v>{value}</v></c>'
    return f'<c r="{_name(k)}{r + 1}" t="inlineStr"><is><t xml:space="preserve">{escape(text)}</t></is></c>'


def _number(text):
    """Plain numbers, so Excel can add them up. Phone numbers, codes and dates stay as they are written."""
    t = text.translate(_LATIN).strip()
    if not re.fullmatch(r"-?(\d{1,3}(,\d{3})+|0|[1-9]\d*)(\.\d+)?", t) or len(re.sub(r"\D", "", t)) > 15:
        return None
    return t.replace(",", "")


def _name(k):
    letters = ""
    k += 1
    while k:
        k, rest = divmod(k - 1, 26)
        letters = chr(65 + rest) + letters
    return letters
