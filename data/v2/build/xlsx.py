"""A minimal .xlsx writer and reader (standard library only): one sheet of text cells."""
import re
import zipfile
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr

NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006"
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _col(n):
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def write(path, df, widths, choices=None):
    """Text cells, wrapped and top-aligned; frozen bold header with a filter. `widths` is {column: width} and
    `choices` {column: [allowed values]} gives drop-down lists."""
    def cell(r, c, value, style):
        value = ILLEGAL.sub("", str(value))
        return f'<c r="{_col(c)}{r}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(value)}</t></is></c>' if value \
            else f'<c r="{_col(c)}{r}" s="{style}"/>'
    cols = list(df.columns)
    last = f"{_col(len(cols))}{len(df) + 1}"
    lines = ["".join(cell(1, c, name, 1) for c, name in enumerate(cols, 1))]
    lines += ["".join(cell(r, c, v, 2) for c, v in enumerate(rec, 1)) for r, rec in enumerate(df.itertuples(index=False), 2)]
    rules = "".join(
        f'<dataValidation type="list" allowBlank="1" showErrorMessage="1" sqref="{_col(cols.index(k) + 1)}2:{_col(cols.index(k) + 1)}{len(df) + 1}">'
        f'<formula1>{escape(chr(34) + ",".join(v) + chr(34))}</formula1></dataValidation>' for k, v in (choices or {}).items())
    sheet = (f'{HEAD}<worksheet xmlns="{NS}"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" '
             'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols>'
             + "".join(f'<col min="{i}" max="{i}" width="{widths.get(c, 14)}" customWidth="1"/>' for i, c in enumerate(cols, 1))
             + "</cols><sheetData>" + "".join(f'<row r="{i}">{x}</row>' for i, x in enumerate(lines, 1)) + "</sheetData>"
             + f'<autoFilter ref="A1:{last}"/>'
             + (f'<dataValidations count="{len(choices)}">{rules}</dataValidations>' if choices else "") + "</worksheet>")
    styles = (f'{HEAD}<styleSheet xmlns="{NS}"><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/>'
              '<name val="Calibri"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill '
              'patternType="gray125"/></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs>'
              '<cellXfs count="3"><xf xfId="0"/><xf xfId="0" fontId="1" applyFont="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>'
              '<xf xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf></cellXfs></styleSheet>')
    book = (f'{HEAD}<workbook xmlns="{NS}" xmlns:r="{REL}"><sheets><sheet name="check" sheetId="1" r:id="rId1"/></sheets></workbook>')
    rel = lambda items: (f'{HEAD}<Relationships xmlns="{PKG}/relationships">' + "".join(
        f'<Relationship Id="rId{i}" Type={quoteattr(f"{REL}/{t}")} Target="{x}"/>' for i, (t, x) in enumerate(items, 1)) + "</Relationships>")
    main = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    types = (f'{HEAD}<Types xmlns="{PKG}/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
             f'relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" '
             f'ContentType="{main}.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="{main}.worksheet+xml"/>'
             f'<Override PartName="/xl/styles.xml" ContentType="{main}.styles+xml"/></Types>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in {"[Content_Types].xml": types, "_rels/.rels": rel([("officeDocument", "xl/workbook.xml")]),
                           "xl/workbook.xml": book, "xl/_rels/workbook.xml.rels": rel([("worksheet", "worksheets/sheet1.xml"), ("styles", "styles.xml")]),
                           "xl/styles.xml": styles, "xl/worksheets/sheet1.xml": sheet}.items():
            z.writestr(zipfile.ZipInfo(name), text, zipfile.ZIP_DEFLATED)      # a fixed date: the same sheet gives the same file


def read(path):
    """The first sheet as a DataFrame of strings, also after Excel or Numbers has saved the file."""
    import pandas as pd
    q = lambda t: f"{{{NS}}}{t}"
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(q("t"))) for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        name = min(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
        rows = []
        for row in ET.fromstring(z.read(name)).iter(q("row")):
            values = {}
            for c in row.iter(q("c")):
                col = 0
                for ch in re.match(r"[A-Z]+", c.get("r")).group(0):
                    col = col * 26 + ord(ch) - 64
                v = c.find(q("v"))
                if c.get("t") == "inlineStr": text = "".join(t.text or "" for t in c.iter(q("t")))
                elif v is None: text = ""
                elif c.get("t") == "s": text = shared[int(v.text)]
                elif c.get("t") == "b": text = "True" if v.text == "1" else "False"
                else: text = v.text or ""
                values[col] = text
            rows.append(values)
    head = rows[0]
    return pd.DataFrame([{head[c]: r.get(c, "") for c in sorted(head)} for r in rows[1:] if any(r.values())])
