"""Build docs/submission/Card_vs_Reality_design.docx from docs/DESIGN.md, compact enough for four pages.

Usage: pip install python-docx && python scripts/build_design_docx.py
Upload the .docx to Google Drive and open it with Google Docs to get the Google Doc for submission.
Supports what DESIGN.md uses: headings, paragraphs, a blockquote, bullet lists (2 levels), numbered lists,
pipe tables, one image, and inline **bold**, *italic* and `code`.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

SRC = Path("docs/DESIGN.md")
OUT = Path("docs/submission/Card_vs_Reality_design.docx")
BODY_PT, TABLE_PT, CODE_FONT = 10, 8.5, "Consolas"
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")


def add_inline(par, text: str, size: float, bold_all: bool = False) -> None:
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = CODE_FONT
            run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = par.add_run(part[1:-1])
            run.italic = True
        else:
            run = par.add_run(part)
        run.font.size = Pt(size)
        if bold_all:
            run.bold = True


def tight(par, after: float = 3) -> None:
    fmt = par.paragraph_format
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(after)
    fmt.line_spacing = 1.0


def shade(cell, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def add_table(doc, rows: list[list[str]]) -> None:
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=len(rows), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r, row in enumerate([header] + body):
        for c, text in enumerate(row):
            cell = table.cell(r, c)
            par = cell.paragraphs[0]
            tight(par, 0)
            add_inline(par, text, TABLE_PT, bold_all=(r == 0))
            if r == 0:
                shade(cell, "EDEDED")
    spacer = doc.add_paragraph()
    tight(spacer, 2)


def build() -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.75)
    sec.top_margin = sec.bottom_margin = Inches(0.7)
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(BODY_PT)
    for name, size in (("Title", 16), ("Heading 2", 12)):
        st = doc.styles[name]
        st.font.name = "Arial"
        st.font.size = Pt(size)
        st.font.color.rgb = RGBColor(0x11, 0x11, 0x11)

    lines = SRC.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("# "):
            par = doc.add_paragraph(style="Title")
            add_inline(par, line[2:], 16, bold_all=True)
            tight(par, 2)
        elif line.startswith("## "):
            par = doc.add_paragraph(style="Heading 2")
            add_inline(par, line[3:], 12, bold_all=True)
            par.paragraph_format.space_before = Pt(8)
            par.paragraph_format.space_after = Pt(3)
        elif line.startswith("> "):
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Inches(0.3)
            add_inline(par, line[2:], BODY_PT)
            tight(par, 4)
        elif line.startswith("!["):
            path = re.search(r"\(([^)]+)\)", line).group(1)
            doc.add_picture(str(SRC.parent / path), width=Inches(5.0))
            tight(doc.paragraphs[-1], 2)
            caption = re.search(r"!\[([^\]]*)\]", line).group(1)
            par = doc.add_paragraph()
            add_inline(par, caption, 8.5)
            par.runs[0].italic = True
            tight(par, 4)
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"-+", c) for c in cells):
                    rows.append(cells)
                i += 1
            add_table(doc, rows)
            continue
        elif re.match(r"^( {4})?- ", line):
            level2 = line.startswith("    ")
            par = doc.add_paragraph(style="List Bullet 2" if level2 else "List Bullet")
            add_inline(par, line.strip()[2:], BODY_PT)
            tight(par, 1)
        elif re.match(r"^\d+\. ", line):
            par = doc.add_paragraph(style="List Number")
            add_inline(par, re.sub(r"^\d+\. ", "", line), BODY_PT)
            tight(par, 1)
        else:
            par = doc.add_paragraph()
            add_inline(par, line, BODY_PT)
            tight(par, 4)
        i += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    words = len(re.sub(r"[|*`#>-]", " ", SRC.read_text(encoding="utf-8")).split())
    print(f"wrote {OUT} ({words} words in the source)")


if __name__ == "__main__":
    build()
