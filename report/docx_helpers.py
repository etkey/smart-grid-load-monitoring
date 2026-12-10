"""Formatting helpers for building the report into the faculty Word template.

Adapted from the interim-report builder (multi rapor/analysis/report/build_report.py) so that the
final report uses the same typography and table style. Call init(doc) before using figure()/ref_para().
"""
import copy, re
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm
from xml.sax.saxutils import escape

doc = None
W = nsdecls("w")
FONT = '<w:rFonts w:ascii="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman" w:hAnsi="Times New Roman"/>'


def init(d):
    global doc
    doc = d

def rpr(b=False, i=False, sz=None, font=FONT, sub=False):
    s = font + ('<w:b w:val="1"/><w:bCs w:val="1"/>' if b else "") + ('<w:i w:val="1"/><w:iCs w:val="1"/>' if i else "")
    if sz: s += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    if sub: s += '<w:vertAlign w:val="subscript"/>'
    return f"<w:rPr>{s}</w:rPr>"


def runs(text, b=False, sz=None, font=FONT):
    """*italic* markup and _{subscript} markup -> runs; \t -> tab."""
    out = []
    for k, seg in enumerate(re.split(r"\*", text)):
        if not seg: continue
        it = k % 2 == 1
        for m_idx, chunk in enumerate(re.split(r"_\{([^}]+)\}", seg)):
            if not chunk: continue
            is_sub = m_idx % 2 == 1
            for j, part in enumerate(chunk.split("\t")):
                if j: out.append(f"<w:r>{rpr(b, it, sz, font)}<w:tab/></w:r>")
                if part:
                    out.append(f'<w:r>{rpr(b, it, sz, font, sub=is_sub)}<w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(out)


def P(ppr, content):
    return parse_xml(f"<w:p {W}><w:pPr>{ppr}</w:pPr>{content}</w:p>")


def h1(text):
    return P('<w:keepNext/><w:pageBreakBefore/><w:spacing w:line="240" w:lineRule="auto"/>', runs(text, b=True))


def h2(text):
    return P('<w:keepNext/><w:spacing w:before="120" w:line="240" w:lineRule="auto"/>', runs(text, b=True))


def para(text):
    return P('<w:spacing w:line="276" w:lineRule="auto"/><w:jc w:val="both"/>', runs("\t" + text))


def bullet(text):
    return P('<w:tabs><w:tab w:val="left" w:pos="1068"/></w:tabs><w:spacing w:after="60" w:line="276" w:lineRule="auto"/>'
             '<w:ind w:left="1068" w:hanging="360"/><w:jc w:val="both"/>', runs("•\t" + text))


def lead(text):
    return P('<w:keepNext/><w:spacing w:after="60" w:line="276" w:lineRule="auto"/><w:jc w:val="left"/>', runs("\t" + text))


def caption(text, keep=False):
    return P(('<w:keepNext/>' if keep else "") + '<w:spacing w:before="60" w:line="276" w:lineRule="auto"/><w:jc w:val="center"/>',
             runs(text.replace("*", ""), sz=None).replace("<w:rPr>", '<w:rPr><w:i w:val="1"/><w:iCs w:val="1"/>', ))


def eq(text, num):
    return P('<w:tabs><w:tab w:val="center" w:pos="4536"/><w:tab w:val="right" w:pos="9072"/></w:tabs>'
             '<w:spacing w:after="80" w:line="276" w:lineRule="auto"/>', runs("\t" + text + "\t(" + num + ")"))


def figure(path, width_cm=16):
    p = doc.add_paragraph()
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    el = p._p
    el.insert(0, parse_xml(f'<w:pPr {W}><w:keepNext/><w:spacing w:before="120" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>'))
    el.getparent().remove(el)
    return el


BORDER = '<w:top w:val="single" w:sz="5" w:space="0" w:color="bfbfbf"/><w:left w:val="single" w:sz="5" w:space="0" w:color="bfbfbf"/>' \
         '<w:bottom w:val="single" w:sz="5" w:space="0" w:color="bfbfbf"/><w:right w:val="single" w:sz="5" w:space="0" w:color="bfbfbf"/>'


def table(header, rows, widths, align=None, sz=22, bold_first_col=False, keep_rows=10):
    align = align or ["left"] * len(widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)

    def cell(t, w, a, b, shade=False, keep=True):
        sh = '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>' if shade else ""
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:tcBorders>{BORDER}</w:tcBorders>{sh}'
                f'<w:tcMar><w:top w:w="20" w:type="dxa"/><w:left w:w="100" w:type="dxa"/><w:bottom w:w="20" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tcMar>'
                f'<w:vAlign w:val="center"/></w:tcPr><w:p><w:pPr>{'<w:keepNext/>' if keep else ''}<w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="{a}"/></w:pPr>'
                f'{runs(t, b=b, sz=sz)}</w:p></w:tc>')

    trs = ['<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>' +
           "".join(cell(h, w, "center", True, True) for h, w in zip(header, widths)) + "</w:tr>"]
    for ri, r in enumerate(rows):
        trs.append('<w:tr><w:trPr><w:cantSplit/></w:trPr>' +
                   "".join(cell(t, w, a, bold_first_col and j == 0, keep=ri < len(rows) - 1 and len(rows) <= keep_rows) for j, (t, w, a) in enumerate(zip(r, widths, align))) + "</w:tr>")
    return parse_xml(f'<w:tbl {W}><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="center"/>'
                     f'<w:tblLayout w:type="fixed"/><w:tblLook w:val="0600"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>')


def code_block(lines):
    mono = '<w:rFonts w:ascii="Courier New" w:cs="Courier New" w:eastAsia="Courier New" w:hAnsi="Courier New"/>'
    ps = "".join(f'<w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>{runs(l.replace("*", "∗"), sz=14, font=mono) if l.strip() else ""}</w:p>'
                 for l in lines)
    return parse_xml(f'<w:tbl {W}><w:tblPr><w:tblW w:w="9060" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/></w:tblPr>'
                     f'<w:tblGrid><w:gridCol w:w="9060"/></w:tblGrid><w:tr><w:tc><w:tcPr><w:tcW w:w="9060" w:type="dxa"/>'
                     f'<w:tcBorders>{BORDER}</w:tcBorders><w:shd w:val="clear" w:color="auto" w:fill="F7F7F7"/></w:tcPr>{ps}</w:tc></w:tr></w:tbl>')


def spacer():
    return P('<w:spacing w:after="0" w:line="240" w:lineRule="auto"/>', "")


def ppr_insert(p_el, tag):
    ppr = p_el.find(qn("w:pPr"))
    pos = 1 if ppr.find(qn("w:pStyle")) is not None else 0
    if tag == "w:pageBreakBefore" and ppr.find(qn("w:keepNext")) is not None: pos += 1
    ppr.insert(pos, parse_xml(f"<{tag} {W}/>"))


def set_text(p_el, text):
    """Replace a paragraph's text, keeping the first text run's formatting."""
    rs = p_el.findall(qn("w:r"))
    first = next(r for r in rs if r.find(qn("w:t")) is not None)
    for r in rs:
        if r is not first: r.getparent().remove(r)
    for ch in list(first):
        if ch.tag in (qn("w:t"), qn("w:tab"), qn("w:br")): first.remove(ch)
    t = parse_xml(f'<w:t {W} xml:space="preserve">{escape(text)}</w:t>')
    first.append(t)


def ptext(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def replace_in(el, old, new):
    for p in el.iter(qn("w:p")):
        tx = ptext(p)
        if old in tx: set_text(p, tx.replace(old, new))


def set_jc(p_el, val):
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = parse_xml(f"<w:pPr {W}/>"); p_el.insert(0, ppr)
    jc = ppr.find(qn("w:jc"))
    if jc is None:
        jc = parse_xml(f"<w:jc {W}/>")
        before = [ppr.find(qn(t)) for t in ("w:textDirection", "w:textAlignment", "w:outlineLvl", "w:rPr", "w:sectPr")]
        nxt = next((b for b in before if b is not None), None)
        nxt.addprevious(jc) if nxt is not None else ppr.append(jc)
    jc.set(qn("w:val"), val)


def set_spacing(p_el, before=0, after=0, line=240):
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = parse_xml(f"<w:pPr {W}/>"); p_el.insert(0, ppr)
    old = ppr.find(qn("w:spacing"))
    new = parse_xml(f'<w:spacing {W} w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="auto"/>')
    if old is not None:
        old.addprevious(new); ppr.remove(old)
    else:
        anchor = next((ppr.find(qn(t)) for t in ("w:ind", "w:jc", "w:rPr", "w:sectPr") if ppr.find(qn(t)) is not None), None)
        anchor.addprevious(new) if anchor is not None else ppr.append(new)


def set_widths(tbl, widths):
    grid = tbl.find(qn("w:tblGrid"))
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths): gc.set(qn("w:w"), str(w))
    ch = grid.find(qn("w:tblGridChange"))
    if ch is not None: grid.remove(ch)
    for tr in tbl.findall(qn("w:tr")):
        for tc, w in zip(tr.findall(qn("w:tc")), widths):
            tcpr = tc.find(qn("w:tcPr"))
            tw = tcpr.find(qn("w:tcW"))
            if tw is None:
                tw = parse_xml(f'<w:tcW {W} w:type="dxa"/>'); tcpr.insert(0, tw)
            tw.set(qn("w:w"), str(w)); tw.set(qn("w:type"), "dxa")


def table_from(tbl_el, align, sz=20, bold_first_col=False):
    """Rebuild a template table in the report's common table style (same text, same column proportions)."""
    rows = [[" ".join(ptext(p).strip() for p in tc.iter(qn("w:p")) if ptext(p).strip()) for tc in tr.findall(qn("w:tc"))]
            for tr in tbl_el.findall(qn("w:tr"))]
    grid = [float(g.get(qn("w:w"))) for g in tbl_el.find(qn("w:tblGrid")).findall(qn("w:gridCol"))]
    widths = [round(9060 * g / sum(grid)) for g in grid]; widths[-1] += 9060 - sum(widths)
    return table(rows[0], rows[1:], widths, align=align, sz=sz, bold_first_col=bold_first_col)


HYPERLINK = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"


def ref_para(text):
    """Reference entry: hanging indent, *italics*, and the trailing URL as a live link."""
    m = re.search(r"(https?://\S+)$", text)
    head, url = (text[:m.start()], m.group(1)) if m else (text, None)
    xml = runs(head)
    if url:
        rid = doc.part.relate_to(url, HYPERLINK, is_external=True)
        xml += (f'<w:hyperlink r:id="{rid}"><w:r><w:rPr>{FONT}<w:color w:val="1155CC"/><w:u w:val="single"/></w:rPr>'
                f'<w:t xml:space="preserve">{escape(url)}</w:t></w:r></w:hyperlink>')
    return parse_xml(f'<w:p {nsdecls("w", "r")}><w:pPr>{REF_PPR}</w:pPr>{xml}</w:p>')


REF_PPR = '<w:spacing w:line="276" w:lineRule="auto"/><w:ind w:left="708" w:hanging="708"/>'



def rebuild_two_col(tbl, keep_header, entries, tight=False, right_jc=None):
    """entries: list of (left, right, style) where style in {'main','sub','plain','label','sym'}; reuse existing row XML."""
    rows = tbl.findall(qn("w:tr"))
    proto_main = rows[1 if keep_header else 0]
    for r in rows[(1 if keep_header else 0):]: tbl.remove(r)
    for left, right, style in entries:
        r = copy.deepcopy(proto_main)
        cells = r.findall(qn("w:tc"))
        for c, txt in zip(cells, (left, right)):
            ps = c.findall(qn("w:p"))
            for extra in ps[1:]: c.remove(extra)
            p = ps[0]
            # rebuild runs
            for run in p.findall(qn("w:r")) + p.findall(qn("w:hyperlink")): p.remove(run)
            b = style == "main"
            if style == "label" and c is cells[0]:
                m = re.match(r"((?:Table|Figure) [A-Z0-9.]+\.)(.*)", txt)
                p.append(parse_xml(f"<w:r {W}>{rpr(b=True)}<w:t xml:space='preserve'>{escape(m.group(1))}</w:t></w:r>"))
                p.append(parse_xml(f"<w:r {W}>{rpr()}<w:t xml:space='preserve'>{escape(m.group(2))}</w:t></w:r>"))
            elif style == "sym" and c is cells[0]:
                for chunk_el in parse_xml(f"<w:p {W}>{runs(txt)}</w:p>"):
                    rp_ = chunk_el.find(qn("w:rPr"))
                    if rp_ is not None:
                        rp_.append(parse_xml(f'<w:i {W} w:val="1"/>'))
                        rp_.append(parse_xml(f'<w:iCs {W} w:val="1"/>'))
                    p.append(chunk_el)
            else:
                for chunk_el in parse_xml(f"<w:p {W}>{runs(txt, b=b)}</w:p>"):
                    p.append(chunk_el)
            ppr = p.find(qn("w:pPr"))
            if tight and ppr is not None:
                sp_ = ppr.find(qn("w:spacing"))
                if sp_ is not None: ppr.remove(sp_)
                ppr.insert(0, parse_xml(f'<w:spacing {W} w:before="0" w:after="40" w:line="240" w:lineRule="auto"/>'))
            if style == "main" and not keep_header and ppr is not None:
                if ppr.find(qn("w:keepNext")) is None:
                    ppr.insert(0, parse_xml(f"<w:keepNext {W}/>"))
            if ppr is not None and ppr.find(qn("w:rPr")) is not None:
                ppr.remove(ppr.find(qn("w:rPr")))
            if right_jc and c is cells[1]:
                set_jc(p, right_jc)
            if style == "sub" and c is cells[0] and ppr is not None:
                ind = ppr.find(qn("w:ind"))
                if ind is not None: ppr.remove(ind)
                ppr.append(parse_xml(f'<w:ind {W} w:left="{360 if left.count(".") <= 2 else 720}"/>'))
        tbl.append(r)



def clear_borders(tbl):
    """Remove all cell and table borders (no lines between rows), also those of the table style."""
    tblpr = tbl.find(qn("w:tblPr"))
    old = tblpr.find(qn("w:tblBorders"))
    if old is not None: tblpr.remove(old)
    nil = "".join(f'<w:{s} w:val="nil"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    anchor = next((tblpr.find(qn(t)) for t in ("w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook") if tblpr.find(qn(t)) is not None), None)
    el = parse_xml(f"<w:tblBorders {W}>{nil}</w:tblBorders>")
    anchor.addprevious(el) if anchor is not None else tblpr.append(el)
    for tag in ("w:tcBorders", "w:tblBorders"):
        for b in tbl.iter(qn(tag)):
            for side in list(b): side.set(qn("w:val"), "nil"); side.attrib.pop(qn("w:sz"), None)



PLACEHOLDER = re.compile(r"(\[TO FILL[^\]]*\])")


def highlight_placeholders(root):
    for r in list(root.iter(qn("w:r"))):
        t = r.find(qn("w:t"))
        if t is None or not t.text or not PLACEHOLDER.search(t.text):
            continue
        parts = [x for x in PLACEHOLDER.split(t.text) if x]
        for part in parts:
            nr = copy.deepcopy(r)
            for ch in list(nr):
                if ch.tag != qn("w:rPr"): nr.remove(ch)
            if nr.find(qn("w:rPr")) is None: nr.insert(0, parse_xml(f"<w:rPr {W}/>"))
            if PLACEHOLDER.fullmatch(part):
                rp = nr.find(qn("w:rPr"))
                hl = parse_xml(f'<w:highlight {W} w:val="yellow"/>')
                anchor = next((rp.find(qn(x)) for x in ("w:u", "w:effect", "w:bdr", "w:shd", "w:fitText", "w:vertAlign", "w:rtl",
                               "w:cs", "w:em", "w:lang", "w:eastAsianLayout", "w:specVanish", "w:oMath") if rp.find(qn(x)) is not None), None)
                anchor.addprevious(hl) if anchor is not None else rp.append(hl)
            nr.append(parse_xml(f'<w:t {W} xml:space="preserve">{escape(part)}</w:t>'))
            r.addprevious(nr)
        r.getparent().remove(r)


