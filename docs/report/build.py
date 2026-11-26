"""Build the project report (A4 Word document) from docs/report/src/*.md.

Format (institute's NBA report structure): A4; Times New Roman 12 pt body, 14 pt sub-headings, 16 pt chapter titles;
1.5 line spacing; margins left 1.5", right 1.0", top/bottom 1.0"; page numbers bottom-centre, Roman for the
preliminary pages and Arabic for the chapters. Word then updates the TOC/LoF/LoT fields and exports the PDF
(finalize.ps1). Run: python docs/report/build.py"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import latex2mathml.converter
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Emu, Inches, Pt, RGBColor
from lxml import etree

ROOT = Path(__file__).parent
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT))
from refs import KIND, REFS  # noqa: E402

TITLE = "TRANSFORMER-BASED PREDICTIVE BEAM MANAGEMENT FOR 5G-ADVANCED mmWAVE MIMO NETWORKS"
FONT = "Times New Roman"
TEXT_W = 8.27 - 1.5 - 1.0  # inches
MML2OMML = etree.XSLT(etree.parse(r"C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL"))

# ----------------------------------------------------------------------------------------------- parsing


def blocks(text: str):
    """Yield (kind, payload) blocks from the mini-markup."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):
            j = i + 1
            code = []
            while not lines[j].strip().startswith("```"):
                code.append(lines[j])
                j += 1
            yield ("code", code)
            i = j + 1
            continue
        if s.startswith("@@ "):
            yield ("prelim", s[3:])
        elif s.startswith("### "):
            yield ("h3", s[4:])
        elif s.startswith("## "):
            yield ("h2", s[3:])
        elif s.startswith("# "):
            yield ("h1", s[2:])
        elif s.startswith("FIG "):
            fid, path, cap, w = [x.strip() for x in s[4:].split("|")]
            yield ("fig", (fid, path, cap, float(w)))
        elif s.startswith("EQ "):
            eid, tex = s[3:].split("|", 1)
            yield ("eq", (eid.strip(), tex.strip()))
        elif s.startswith("TAB "):
            tid, cap = [x.strip() for x in s[4:].split("|", 1)]
            rows = []
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            yield ("tab", (tid, cap, rows))
            i = j
            continue
        elif s.startswith("POBOX "):
            yield ("pobox", [x.strip() for x in s[6:].split(";;")])
        elif s.startswith("SIGN "):
            yield ("sign", [x.strip() for x in s[5:].split("||")])
        elif s.startswith("FIELD "):
            parts = [x.strip() for x in s[6:].split("|", 1)]
            yield ("field", (parts[0], parts[1] if len(parts) > 1 else ""))
        elif s.startswith("INDENT "):
            items = []
            j = i
            while j < len(lines) and (lines[j].strip().startswith("INDENT ") or not lines[j].strip()):
                if lines[j].strip():
                    items.append(lines[j].strip()[7:].strip())
                j += 1
            yield ("indent", items)
            i = j
            continue
        elif s.strip() == "SPACE":
            yield ("space", None)
        elif s.startswith("ABBR "):
            rows = []
            j = i
            while j < len(lines) and lines[j].strip().startswith("ABBR "):
                a, b = lines[j].strip()[5:].split("|", 1)
                rows.append((a.strip(), b.strip()))
                j += 1
            yield ("abbr", rows)
            i = j
            continue
        elif re.match(r"^\s*- ", ln):
            items = []
            j = i
            while j < len(lines) and re.match(r"^\s*- ", lines[j]):
                lvl = 1 if lines[j].startswith("  ") else 0
                item = lines[j].strip()[2:]
                j += 1
                # continuation lines (indented, not a new bullet)
                while j < len(lines) and lines[j].startswith("    ") and not re.match(r"^\s*- ", lines[j]):
                    item += " " + lines[j].strip()
                    j += 1
                while j < len(lines) and lines[j].startswith("  ") and not re.match(r"^\s*- ", lines[j]) and lines[j].strip():
                    item += " " + lines[j].strip()
                    j += 1
                items.append((lvl, item))
                if j < len(lines) and not lines[j].strip() and j + 1 < len(lines) and re.match(r"^\s+- |^\s{2,}\S", lines[j + 1]):
                    j += 1
            yield ("bullets", items)
            i = j
            continue
        elif re.match(r"^\d+\) ", s):
            items = []
            j = i
            while j < len(lines) and re.match(r"^\d+\) ", lines[j].strip()):
                m = re.match(r"^(\d+)\) (.*)", lines[j].strip())
                items.append((m.group(1), m.group(2)))
                j += 1
            yield ("numbered", items)
            i = j
            continue
        else:
            para = [s]
            j = i + 1
            while j < len(lines) and lines[j].strip() and not re.match(r"^(#|FIG |TAB |EQ |POBOX |SIGN |FIELD |INDENT |SPACE|ABBR |@@ |- |\d+\) |```)", lines[j].strip()):
                para.append(lines[j].strip())
                j += 1
            yield ("p", " ".join(para))
            i = j
            continue
        i += 1


# ----------------------------------------------------------------------------------------------- numbering pass

FILES = ["ch1.md", "ch2.md", "ch3.md", "ch4.md", "ch5.md", "ch6.md", "back.md"]
labels: dict[str, str] = {}
cite_order: list[str] = []


def chapter_label(kind, text, cur):
    if kind == "h1":
        m = re.match(r"CHAPTER (\d+)", text)
        return m.group(1) if m else cur
    if kind == "h2":
        m = re.match(r"(Appendix|Annexure) ([A-Z]+):", text)
        if m:
            return m.group(2)
    return cur


def number_pass():
    for f in FILES:
        cur = "?"
        counts = {"fig": 0, "tab": 0, "eq": 0}
        text = (SRC / f).read_text(encoding="utf-8")
        for m in re.finditer(r"\[@([^\]]+)\]", text):
            for key in [k.strip().lstrip("@") for k in m.group(1).split(";")]:
                if key not in REFS:
                    raise KeyError(f"unknown reference {key} in {f}")
                if key not in cite_order:
                    cite_order.append(key)
        for kind, payload in blocks(text):
            new = chapter_label(kind, payload if isinstance(payload, str) else "", cur)
            if new != cur:
                cur = new
                counts = {"fig": 0, "tab": 0, "eq": 0}
            if kind in ("fig", "tab", "eq"):
                counts[kind] += 1
                labels[f"{kind}:{payload[0]}"] = f"{cur}.{counts[kind]}"


def fmt_cites(keys):
    nums = sorted(cite_order.index(k) + 1 for k in keys)
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            out.append(f"[{nums[i]}]–[{nums[j]}]")
        else:
            out.extend(f"[{n}]" for n in nums[i:j + 1])
        i = j + 1
    return ", ".join(out)


def resolve(text: str) -> str:
    def ref(m):
        kind, rid = m.group(1), m.group(2)
        lab = labels.get(f"{kind}:{rid}")
        if lab is None:
            raise KeyError(f"unresolved {kind}:{rid}")
        return {"fig": "Figure ", "tab": "Table ", "eq": "Eq. ("}[kind] + lab + (")" if kind == "eq" else "")

    text = re.sub(r"\{(fig|tab|eq):([\w-]+)\}", ref, text)
    text = re.sub(r"\[@([^\]]+)\]", lambda m: fmt_cites([k.strip().lstrip("@") for k in m.group(1).split(";")]), text)
    return text


# ----------------------------------------------------------------------------------------------- docx helpers

INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*|~[^~\s][^~]*?~|\^[^^\s][^^]*?\^)")


def add_runs(par, text, size=None, bold=None, italic=None, color=None):
    text = resolve(text)
    for part in INLINE.split(text):
        if not part:
            continue
        b, it, sub, sup = bold, italic, False, False
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, b = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, it = part[1:-1], True
        elif part.startswith("~") and part.endswith("~") and len(part) > 2:
            part, sub = part[1:-1], True
        elif part.startswith("^") and part.endswith("^") and len(part) > 2:
            part, sup = part[1:-1], True
        # nested italics inside bold, e.g. **... *x* ...**
        for sub_part in re.split(r"(\*[^*\s][^*]*?\*)", part) if b else [part]:
            if not sub_part:
                continue
            it2 = it
            if b and sub_part.startswith("*") and sub_part.endswith("*") and len(sub_part) > 2:
                sub_part, it2 = sub_part[1:-1], True
            r = par.add_run(sub_part)
            r.font.name = FONT
            if size:
                r.font.size = Pt(size)
            if b:
                r.bold = True
            if it2:
                r.italic = True
            if sub:
                r.font.subscript = True
            if sup:
                r.font.superscript = True
            if color:
                r.font.color.rgb = RGBColor.from_string(color)
    return par


def set_cell_shading(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{hex_fill}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for k, v in (("top", top), ("bottom", bottom), ("start", left), ("end", right)):
        e = OxmlElement(f"w:{k}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tcPr.append(mar)


def para_fmt(p, align=None, before=0, after=6, spacing=1.5, keep_next=False, indent=None, first=None):
    pf = p.paragraph_format
    if align is not None:
        p.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = spacing
    pf.keep_with_next = keep_next
    if indent is not None:
        pf.left_indent = Inches(indent)
    if first is not None:
        pf.first_line_indent = Inches(first)
    return p


def add_field(par, instr, placeholder=""):
    """A complex field (PAGE, TOC ...). Word fills it in on update."""
    def fc(t):
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), t)
        if t == "begin":
            e.set(qn("w:dirty"), "true")
        return e

    r1 = par.add_run()
    r1._r.append(fc("begin"))
    r2 = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r2._r.append(it)
    r3 = par.add_run()
    r3._r.append(fc("separate"))
    r4 = par.add_run(placeholder)
    r4.font.name = FONT
    r5 = par.add_run()
    r5._r.append(fc("end"))
    return par


def omml(tex: str):
    mml = latex2mathml.converter.convert(tex, display="block")
    mml = mml.replace("<mover>", "<mover accent=\"true\">").replace("&#x0007E;", "&#x002DC;")  # true accent: centred tilde
    om = MML2OMML(etree.fromstring(mml.encode("utf-8")))
    return parse_xml(etree.tostring(om.getroot()))


def page_number_footer(section, fmt, start):
    section.footer.is_linked_to_previous = False
    fp = section.footer.paragraphs[0]
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(fp, "PAGE", "1")
    for r in fp.runs:
        r.font.name = FONT
        r.font.size = Pt(11)
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))


def setup_section(section):
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.left_margin, section.right_margin = Inches(1.5), Inches(1.0)
    section.top_margin, section.bottom_margin = Inches(1.0), Inches(1.0)
    section.header_distance, section.footer_distance = Inches(0.5), Inches(0.5)


# ----------------------------------------------------------------------------------------------- document


def make_styles(doc):
    st = doc.styles
    normal = st["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    for name, size, align, before, after in (("Heading 1", 16, WD_ALIGN_PARAGRAPH.CENTER, 0, 18),
                                             ("Heading 2", 14, WD_ALIGN_PARAGRAPH.LEFT, 14, 6),
                                             ("Heading 3", 12, WD_ALIGN_PARAGRAPH.LEFT, 10, 4)):
        s = st[name]
        s.font.name = FONT
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.italic = False
        s.font.color.rgb = RGBColor(0, 0, 0)
        rpr = s.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), FONT)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
        pf = s.paragraph_format
        pf.alignment = align
        pf.space_before, pf.space_after = Pt(before), Pt(after)
        pf.keep_with_next = True
        pf.line_spacing = 1.5
    for name in ("Figure Caption", "Table Caption"):
        s = st.add_style(name, 1)
        s.base_style = st["Normal"]
        s.font.size = Pt(11)
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        s.paragraph_format.line_spacing = 1.15
        s.paragraph_format.space_before = Pt(4)
        s.paragraph_format.space_after = Pt(10)
    st["Table Caption"].paragraph_format.keep_with_next = True
    toc_h = st.add_style("Front Heading", 1)
    toc_h.base_style = st["Normal"]
    toc_h.font.size = Pt(16)
    toc_h.font.bold = True
    toc_h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    toc_h.paragraph_format.space_after = Pt(18)
    for lvl in (1, 2, 3):
        try:
            s = st[f"TOC {lvl}"]
        except KeyError:
            s = st.add_style(f"TOC {lvl}", 1)
        s.font.name = FONT
        s.font.size = Pt(12)
        s.paragraph_format.left_indent = Inches(0.3 * (lvl - 1))
        s.paragraph_format.space_after = Pt(2)
        s.paragraph_format.line_spacing = 1.15
        if lvl == 1:
            s.font.bold = True
    try:
        tof = st["Table of Figures"]
    except KeyError:
        tof = st.add_style("Table of Figures", 1)
    tof.font.name = FONT
    tof.font.size = Pt(12)
    tof.paragraph_format.space_after = Pt(2)
    tof.paragraph_format.line_spacing = 1.15


def heading(doc, text, level, page_break=False):
    h = doc.add_heading(level=level)
    if page_break:
        h.paragraph_format.page_break_before = True
    add_runs(h, text)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)
    return h


def add_table(doc, rows, widths=None, header=True, font=10, borders=True, bold_first_col=False):
    ncol = len(rows[0])
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    if borders:
        t.style = doc.styles["Table Grid"]
    if widths is None:
        cw = font * 0.52 / 72  # average character width in inches
        clean = [[re.sub(r"[*~^]", "", r[c]) if c < len(r) else "" for c in range(ncol)] for r in rows]
        word = [max(max((len(w) for w in row[c].split()), default=1) for row in clean) for c in range(ncol)]
        longest = [max(min(len(row[c]), 70) for row in clean) for c in range(ncol)]
        minw = [(w + 1.5) * cw + 0.15 for w in word]
        weight = [max(w + 2, L * 0.6) for w, L in zip(word, longest)]
        widths = [TEXT_W * w / sum(weight) for w in weight]
        # raise columns below their minimum, taking the width from the widest columns
        for _ in range(20):
            short = [i for i in range(ncol) if widths[i] < minw[i] - 1e-6]
            if not short:
                break
            need = sum(minw[i] - widths[i] for i in short)
            for i in short:
                widths[i] = minw[i]
            donors = [i for i in range(ncol) if i not in short]
            pool = sum(widths[i] - minw[i] for i in donors)
            for i in donors:
                widths[i] -= need * (widths[i] - minw[i]) / pool if pool > 0 else 0
    for ri, row in enumerate(rows):
        for ci in range(ncol):
            cell = t.cell(ri, ci)
            cell.width = Inches(widths[ci])
            set_cell_margins(cell)
            p = cell.paragraphs[0]
            para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, after=0, spacing=1.0)
            txt = row[ci] if ci < len(row) else ""
            add_runs(p, txt, size=font, bold=True if (header and ri == 0) or (bold_first_col and ci == 0) else None)
            if header and ri == 0:
                set_cell_shading(cell, "D9E2F3")
                p.paragraph_format.keep_with_next = True
    if len(rows) <= 6:  # short tables stay on one page: keep every row with the next
        for row in list(t.rows)[:-1]:
            for c in row.cells:
                for p_ in c.paragraphs:
                    p_.paragraph_format.keep_with_next = True
    for row in t.rows:  # never split a row across pages
        cs = OxmlElement("w:cantSplit")
        cs.set(qn("w:val"), "true")
        row._tr.get_or_add_trPr().append(cs)
    if header:
        trPr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        trPr.append(th)
    if sum(widths) > TEXT_W:  # minimum widths overflowed: scale everything to the text width
        f = TEXT_W / sum(widths)
        widths = [w * f for w in widths]
    # fixed layout at the full text width (otherwise Word autofits to the content)
    t.autofit = False
    tblPr = t._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    tw = OxmlElement("w:tblW")
    tw.set(qn("w:w"), str(int(sum(widths) * 1440)))
    tw.set(qn("w:type"), "dxa")
    tblPr.append(tw)
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)
    # widths on the grid too (Word honours tblGrid)
    grid = t._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w * 1440)))
    return t


def fix_width(t, widths):
    t.autofit = False
    tblPr = t._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    tw = OxmlElement("w:tblW")
    tw.set(qn("w:w"), str(int(sum(widths) * 1440)))
    tw.set(qn("w:type"), "dxa")
    tblPr.append(tw)
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)
    for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w * 1440)))


def caption(doc, style, label, text):
    p = doc.add_paragraph(style=style)
    add_runs(p, f"**{label}:** {text}", size=11)
    return p


def render(doc, kind, payload, ctx):
    if kind == "h1":
        heading(doc, payload, 1, page_break=True)
    elif kind == "h2":
        brk = payload.startswith(("Appendix", "Annexure")) and ctx.get("newpage_h2", False) and not ctx.get("after_h1")
        heading(doc, payload, 2, page_break=brk)
    elif kind == "h3":
        heading(doc, payload, 3)
    elif kind == "p":
        p = doc.add_paragraph()
        para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        add_runs(p, payload)
    elif kind == "bullets":
        for lvl, it in payload:
            p = doc.add_paragraph(style="List Bullet" if lvl == 0 else "List Bullet 2")
            para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=3)
            add_runs(p, it)
    elif kind == "numbered":
        for n, it in payload:
            p = doc.add_paragraph()
            para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=4, indent=0.35, first=-0.3)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.35))
            add_runs(p, f"{n})\t{it}")
    elif kind == "fig":
        fid, path, cap, w = payload
        img = (ROOT / path).resolve()
        p = doc.add_paragraph()
        para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=0, spacing=1.0, keep_next=True)
        p.add_run().add_picture(str(img), width=Inches(min(w, TEXT_W)))
        caption(doc, "Figure Caption", f"Figure {labels['fig:' + fid]}", cap)
    elif kind == "tab":
        tid, cap, rows = payload
        caption(doc, "Table Caption", f"Table {labels['tab:' + tid]}", cap)
        add_table(doc, rows, font=9 if len(rows[0]) >= 7 else 10)
        sp = doc.add_paragraph()
        para_fmt(sp, after=4, spacing=1.0)
    elif kind == "eq":
        eid, tex = payload
        t = doc.add_table(rows=1, cols=3)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        ws = [0.7, TEXT_W - 1.5, 0.8]
        fix_width(t, ws)
        for ci, w in enumerate(ws):
            t.cell(0, ci).width = Inches(w)
        mid = t.cell(0, 1).paragraphs[0]
        para_fmt(mid, align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=10, spacing=1.0)
        mid._p.append(omml(tex))
        num = t.cell(0, 2).paragraphs[0]
        para_fmt(num, align=WD_ALIGN_PARAGRAPH.RIGHT, before=4, after=10, spacing=1.0)
        r = num.add_run(f"({labels['eq:' + eid]})")
        r.font.name = FONT
        for c in t.rows[0].cells:
            c.vertical_alignment = 1  # centre
    elif kind == "code":
        t = doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = t.cell(0, 0)
        cell.width = Inches(TEXT_W)
        set_cell_shading(cell, "F3F3F3")
        set_cell_margins(cell, 80, 80, 120, 120)
        fix_width(t, [TEXT_W])
        first = True
        for ln in payload:
            p = cell.paragraphs[0] if first else cell.add_paragraph()
            first = False
            para_fmt(p, after=0, spacing=1.0)
            r = p.add_run(ln if ln else " ")
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
        sp = doc.add_paragraph()
        para_fmt(sp, after=4, spacing=1.0)
    elif kind == "pobox":
        t = doc.add_table(rows=1, cols=1)
        t.style = doc.styles["Table Grid"]
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = t.cell(0, 0)
        cell.width = Inches(TEXT_W)
        set_cell_shading(cell, "EEF3FA")
        set_cell_margins(cell, 100, 100, 140, 140)
        fix_width(t, [TEXT_W])
        p = cell.paragraphs[0]
        para_fmt(p, after=4, spacing=1.15, keep_next=True)
        add_runs(p, "**Mapped Programme Outcomes (POs)**", size=12)
        for item in payload:
            m = re.match(r"^(PO\d+)\s+([^:]+):\s*(.*)$", item)
            p = cell.add_paragraph()
            para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=3, spacing=1.15)
            add_runs(p, f"**{m.group(1)} – {m.group(2)}:** {m.group(3)}", size=12)
    elif kind == "sign":
        # "Date: ____" on the left; on the right a left-aligned block with a line to sign on
        has_date = payload[-1].strip().lower().startswith("date")
        lines = payload[:-1] if has_date else payload
        left_w, right_w = 2.4, TEXT_W - 2.4
        t = doc.add_table(rows=1, cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        fix_width(t, [left_w, right_w])
        lc, rc = t.cell(0, 0), t.cell(0, 1)
        lc.width, rc.width = Inches(left_w), Inches(right_w)
        from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
        lc.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.BOTTOM
        lp = lc.paragraphs[0]
        para_fmt(lp, before=0, after=0, spacing=1.15)
        if has_date:
            add_runs(lp, "Date: ____________________", size=12)
        rp = rc.paragraphs[0]
        para_fmt(rp, align=WD_ALIGN_PARAGRAPH.LEFT, before=40, after=0, spacing=1.3)
        add_runs(rp, "______________________________", size=12)
        for i, ln in enumerate(lines):
            rp.add_run().add_break()
            add_runs(rp, f"**{ln}**" if i == 0 else ln, size=12)
        cs = OxmlElement("w:cantSplit")
        cs.set(qn("w:val"), "true")
        t.rows[0]._tr.get_or_add_trPr().append(cs)
        sp = doc.add_paragraph()
        para_fmt(sp, after=6, spacing=1.0)
    elif kind == "field":
        label, value = payload
        p = doc.add_paragraph()
        para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=14, after=0, spacing=1.15)
        add_runs(p, f"**{label}**", size=12)
        add_runs(p, "  " + (value if value else "……………………………………"), size=12)
    elif kind == "space":
        p = doc.add_paragraph()
        para_fmt(p, before=0, after=0, spacing=1.0)
        p.paragraph_format.space_after = Pt(22)
    elif kind == "indent":
        # a block of lines set flush against the right margin, lines left-aligned with each other
        from PIL import ImageFont  # measure the longest line in Times New Roman 12 pt
        font = ImageFont.truetype("C:/Windows/Fonts/times.ttf", 1200)
        width = max(font.getlength(x) for x in payload) / 1200 * 12 / 72 + 0.04  # inches
        t = doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.RIGHT
        fix_width(t, [width])
        cell = t.cell(0, 0)
        cell.width = Inches(width)
        set_cell_margins(cell, 0, 0, 0, 0)
        for k, line in enumerate(payload):
            p = cell.paragraphs[0] if k == 0 else cell.add_paragraph()
            para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=6, spacing=1.15)
            add_runs(p, line, size=12)
    elif kind == "abbr":
        t = add_table(doc, [list(r) for r in payload], widths=[1.6, TEXT_W - 1.6], header=False, font=12, borders=False,
                      bold_first_col=True)
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.line_spacing = 1.3


def cover(doc, inner=False):
    """JIIT report cover (department template): centred lines, no border."""
    def line(text, size=12, bold=False, before=0, after=10):
        p = doc.add_paragraph()
        para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=before, after=after, spacing=1.15)
        add_runs(p, text, size=size, bold=bold)
        return p

    line(TITLE, 16, True, before=6, after=22)
    line("Enrolment No. – 23119041", 12.5)
    line("Name of Student – Dakksh Gupta", 12.5)
    line("Name of Supervisor – Prof. Vijay Khare", 12.5, after=16)
    logo = doc.add_paragraph()
    para_fmt(logo, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=14, spacing=1.0)
    logo.add_run().add_picture(str(ROOT / "figs" / "jiit_logo.jpg"), height=Inches(1.75))
    line("Nov 2026", 12.5, after=18)
    line("Submitted in Partial Fulfilment of the degree of Bachelor of Technology", 12.5, after=6)
    line("In", 12.5, after=6)
    line("Electronics & Communication Engineering (Advanced Communication Technology)", 12.5, after=30)
    line("DEPARTMENT OF ELECTRONICS & COMMUNICATION ENGINEERING", 12.5, bold=True, after=8)
    line("JAYPEE INSTITUTE OF INFORMATION TECHNOLOGY, NOIDA", 12.5, bold=True, after=0)


def build(out: Path):
    number_pass()
    doc = Document()
    make_styles(doc)
    s0 = doc.sections[0]
    setup_section(s0)
    # cover (no page number) and inner first page
    cover(doc)
    p = doc.add_paragraph()
    r = p.add_run()
    r.font.size = Pt(1)
    r.add_break(WD_BREAK.PAGE)
    para_fmt(p, after=0, spacing=1.0)
    cover(doc, inner=True)
    # prelims: new section, Roman numerals
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    setup_section(sec)
    page_number_footer(sec, "lowerRoman", 1)
    prelim = (SRC / "prelims.md").read_text(encoding="utf-8")
    first = True
    for kind, payload in blocks(prelim):
        if kind == "prelim":
            if payload == "LIST OF ABBREVIATIONS":
                # institute order: ... Abstract, Table of Contents, List of Figures, List of Tables, Abbreviations
                for title, instr in (("TABLE OF CONTENTS", 'TOC \\o "1-3" \\h \\z \\u'),
                                     ("LIST OF FIGURES", 'TOC \\h \\z \\t "Figure Caption,1"'),
                                     ("LIST OF TABLES", 'TOC \\h \\z \\t "Table Caption,1"')):
                    if title == "TABLE OF CONTENTS":
                        hp = doc.add_paragraph(style="Front Heading")
                        hp.paragraph_format.page_break_before = True
                        add_runs(hp, title, size=16, bold=True)
                    else:
                        heading(doc, title, 1, page_break=True)
                    fp = doc.add_paragraph()
                    add_field(fp, instr, "Right-click and choose Update Field to build this list.")
            h = heading(doc, payload, 1, page_break=not first)
            if payload in ("CERTIFICATE", "DECLARATION OF ORIGINALITY"):
                for r in h.runs:
                    r.font.underline = True
            first = False
            continue
        render(doc, kind, payload, {})
    # chapters: new section, Arabic from 1
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    setup_section(sec)
    page_number_footer(sec, "decimal", 1)
    first_chapter = True
    for f in FILES:
        text = (SRC / f).read_text(encoding="utf-8")
        if f == "back.md":
            # references before the appendices
            h = heading(doc, "REFERENCES", 1, page_break=True)
            for n, key in enumerate(cite_order, 1):
                p = doc.add_paragraph()
                para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, after=4, spacing=1.15, indent=0.45, first=-0.45)
                p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
                r = p.add_run(f"[{n}]\t")
                r.font.name = FONT
                add_runs(p, REFS[key].replace("[", "\u005b"), size=12)
        prev_kind = None
        for kind, payload in blocks(text):
            if kind == "h1" and first_chapter:
                h = heading(doc, payload, 1, page_break=False)
                first_chapter = False
                prev_kind = "h1"
                continue
            render(doc, kind, payload, {"newpage_h2": f == "back.md", "after_h1": prev_kind == "h1"})
            prev_kind = kind
    doc.core_properties.title = "Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO Networks"
    doc.core_properties.author = "[STUDENT NAME]"
    doc.save(out)
    # reference statistics
    recent = [k for k in cite_order if KIND[k][1] >= 2021]
    recent_j = [k for k in cite_order if KIND[k][1] >= 2021 and KIND[k][0] == "journal"]
    print(f"saved {out}")
    print(f"references: {len(cite_order)} cited; {len(recent)} from 2021 or later; {len(recent_j)} of them journals "
          f"({100 * len(recent_j) / len(cite_order):.0f}% of all)")
    print("figures:", sum(1 for k in labels if k.startswith("fig:")), "tables:", sum(1 for k in labels if k.startswith("tab:")),
          "equations:", sum(1 for k in labels if k.startswith("eq:")))


if __name__ == "__main__":
    build(ROOT / "Project_Report_5G_Beam_Management.docx")
