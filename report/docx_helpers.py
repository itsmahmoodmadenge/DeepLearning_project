"""python-docx helpers for filling the course templates."""
import copy
import re

from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


class Writer:
    """Appends formatted content before an anchor element of the document body."""

    def __init__(self, doc, anchor, font="Times New Roman", body_pt=12, line=1.5,
                 indent=0.5, h1_pt=14, h2_pt=12, caption_pt=10, table_pt=10, width_in=6.5,
                 heading_styles=("Heading 1", "Heading 2", "Heading 3"), justify=False,
                 no_heading_numbering=True):
        self.no_heading_numbering = no_heading_numbering
        self.doc, self.anchor = doc, anchor
        self.font, self.body_pt, self.line, self.indent = font, body_pt, line, indent
        self.h1_pt, self.h2_pt, self.caption_pt, self.table_pt = h1_pt, h2_pt, caption_pt, table_pt
        self.width_in, self.heading_styles, self.justify = width_in, heading_styles, justify
        self.fig_n = self.tab_n = 0

    # ------------------------------------------------------------------ primitives
    def _new_par(self, style=None):
        p = self.doc.add_paragraph(style=style)
        self.anchor.addprevious(p._p)
        return p

    def _fmt(self, p, size, bold=False, italic=False, color=None):
        for r in p.runs:
            r.font.name = self.font
            r._element.rPr.rFonts.set(qn("w:eastAsia"), self.font)
            r.font.size = Pt(size)
            if bold:
                r.font.bold = True
            if italic:
                r.font.italic = True
            if color:
                r.font.color.rgb = RGBColor.from_string(color)

    def _add_runs(self, p, text, size):
        """Supports **bold** and *italic* inline markup."""
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not part:
                continue
            if part.startswith("**"):
                r = p.add_run(part[2:-2]); r.bold = True
            elif part.startswith("*"):
                r = p.add_run(part[1:-1]); r.italic = True
            else:
                r = p.add_run(part)
            r.font.name = self.font
            r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), self.font)
            r.font.size = Pt(size)

    # ------------------------------------------------------------------ blocks
    def heading(self, text, level=1, center=False):
        p = self._new_par(self.heading_styles[level - 1])
        p.add_run(text)
        if self.no_heading_numbering:          # template styles carry their own list numbering
            numPr = OxmlElement("w:numPr")
            numId = OxmlElement("w:numId"); numId.set(qn("w:val"), "0")
            numPr.append(numId)
            p._p.get_or_add_pPr().append(numPr)
            p.paragraph_format.left_indent = Inches(0)
            p.paragraph_format.first_line_indent = Inches(0)
        self._fmt(p, self.h1_pt if level == 1 else self.h2_pt, bold=True, color="000000")
        pf = p.paragraph_format
        pf.space_before, pf.space_after, pf.keep_with_next = Pt(12 if level == 1 else 8), Pt(6), True
        if center:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return p

    def para(self, text, indent=True, size=None, align=None, space_after=8):
        p = self._new_par()
        self._add_runs(p, text, size or self.body_pt)
        pf = p.paragraph_format
        pf.line_spacing = self.line
        pf.space_after = Pt(space_after)
        if indent and self.indent:
            pf.first_line_indent = Inches(self.indent)
        if align is not None:
            p.alignment = align
        elif self.justify:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return p

    def bullets(self, items, size=None):
        for it in items:
            p = self._new_par()
            self._add_runs(p, "â€¢\t" + it, size or self.body_pt)
            pf = p.paragraph_format
            pf.left_indent, pf.first_line_indent = Inches(0.5), Inches(-0.25)
            pf.tab_stops.add_tab_stop(Inches(0.5))
            pf.line_spacing, pf.space_after = self.line, Pt(2)
            if self.justify:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        self._new_par().paragraph_format.space_after = Pt(2)

    def code(self, text, size=8.5):
        for i, line in enumerate(text.strip("\n").split("\n")):
            p = self._new_par()
            r = p.add_run(line if line else " ")
            r.font.name = "Consolas"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
            r.font.size = Pt(size)
            pf = p.paragraph_format
            pf.space_after, pf.space_before, pf.line_spacing = Pt(0), Pt(0), 1.0
            pf.left_indent = Inches(0.2)
            _shade(p, "F2F2F2")
        self._new_par().paragraph_format.space_after = Pt(4)

    def figure(self, path, caption, width=None):
        self.fig_n += 1
        p = self._new_par()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Inches(width or self.width_in))
        c = self._new_par()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._add_runs(c, f"Figure {self.fig_n}. {caption}", self.caption_pt)
        for r in c.runs[:1]:
            r.bold = True
        c.paragraph_format.space_after = Pt(10)
        return self.fig_n

    def table(self, header, rows, caption, col_widths=None, size=None):
        self.tab_n += 1
        c = self._new_par()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.keep_with_next = True
        self._add_runs(c, f"Table {self.tab_n}. {caption}", self.caption_pt)
        c.runs[0].bold = True
        size = size or self.table_pt
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = self.doc.styles["Table Grid"] if "Table Grid" in [s.name for s in self.doc.styles] else None
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(header):
            cell = t.rows[0].cells[j]
            cell.text = ""
            self._add_runs(cell.paragraphs[0], str(h), size)
            cell.paragraphs[0].runs[0].bold = True
            _shade_cell(cell, "D9E2F3")
        for i, row in enumerate(rows, 1):
            for j, v in enumerate(row):
                cell = t.rows[i].cells[j]
                cell.text = ""
                self._add_runs(cell.paragraphs[0], str(v), size)
        last = len(t.rows) - 1
        for ri, row in enumerate(t.rows):
            trPr = row._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit"); trPr.append(cs)
            if ri == 0:
                th = OxmlElement("w:tblHeader"); trPr.append(th)
            for j, cell in enumerate(row.cells):
                for p in cell.paragraphs:
                    # keep short tables on one page; long ones repeat the header row
                    p.paragraph_format.keep_with_next = (ri < last and (last < 15 or ri == 0))
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.0
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
                if col_widths:
                    cell.width = Inches(col_widths[j])
        _table_borders(t)
        self.anchor.addprevious(t._tbl)
        sp = self._new_par()
        sp.paragraph_format.space_after = Pt(6)
        return self.tab_n

    def page_break(self):
        p = self._new_par()
        p.add_run().add_break(WD_BREAK.PAGE)


def _shade(p, hexcolor):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hexcolor)
    pPr.append(shd)


def _shade_cell(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def _table_borders(t):
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single"); el.set(qn("w:sz"), "4"); el.set(qn("w:color"), "808080")
        borders.append(el)
    tblPr.append(borders)


def set_par_text(p, text, keep_format=True):
    """Replace a paragraph's text but keep the formatting of its first run."""
    runs = p.runs
    if not runs:
        p.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r._element.getparent().remove(r._element)
