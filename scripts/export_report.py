"""Export the Markdown submission report to A4 PDF and Word."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
from urllib.parse import urlsplit
from urllib.request import url2pathname

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree, html
from markdown import markdown
from PIL import Image
from playwright.sync_api import sync_playwright


STYLE = """
@page { size: A4; margin: 19mm 19mm 21mm; }
* { box-sizing: border-box; }
body { font: 10.2pt/1.35 'Segoe UI', Arial, sans-serif; color: #18263a; }
section { break-before: page; }
section:first-child { break-before: auto; padding-top: 36mm; }
section:first-child p { font-size: 13pt; line-height: 1.65; }
h1 { color: #13365a; font-size: 34pt; line-height: 1.1; max-width: 145mm; margin: 10mm 0 10mm; }
h2 { color: #13365a; font-size: 19pt; line-height: 1.12; margin: 0 0 4mm; border-bottom: 2px solid #65a49d; padding-bottom: 2mm; }
h3 { color: #204f68; font-size: 13pt; margin: 4mm 0 1mm; break-after: avoid; }
#contents + ul { columns: 2; padding-left: 6mm; }
#contents + ul li { margin: 0 0 2mm; break-inside: avoid; }
p { margin: 0 0 3mm; orphans: 2; widows: 2; }
a { color: #11568a; }
table { border-collapse: collapse; width: 100%; margin: 2mm 0 4mm; font-size: 8.4pt; }
th, td { padding: 1.1mm 1.7mm; border-bottom: 1px solid #d6e2ed; text-align: left; overflow-wrap: anywhere; }
thead { display: table-header-group; }
th { background: #173d61; color: white; }
tbody tr:nth-child(2n) { background: #f0f5f8; }
tr, figure { break-inside: avoid; }
figure { margin: 2mm 0 4mm; text-align: center; }
figure img { width: auto; height: auto; max-width: 100%; max-height: 78mm; object-fit: contain; }
figure img[src*="ui_"] { max-height: 58mm; }
section:has([id="3-exploratory-data-analysis-and-preprocessing"]) figure {
    display: inline-block; width: 48%; margin-right: 1%; vertical-align: top;
}
section:has([id="3-exploratory-data-analysis-and-preprocessing"]) figure img { max-height: 60mm; }
section:has([id^="14-"]) figure img, section:has([id^="15-"]) figure img { max-height: 60mm; }
section:has([id^="16-"]) figure img, section:has([id^="17-"]) figure img { max-height: 48mm; }
figcaption { text-align: left; color: #37566b; font-size: 9pt; margin-top: 1mm; }
pre { background: #f0f5f8; padding: 2mm; font-size: 8pt; white-space: pre-wrap; }
code { font-family: Consolas, monospace; font-size: .9em; }
blockquote { margin-left: 0; border-left: 3px solid #65a49d; padding-left: 3mm; }
"""


def heading_id(title, separator):
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", separator)


def content(source):
    body = html.fragment_fromstring(
        markdown(source.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "toc"],
                 extension_configs={"toc": {"slugify": heading_id}}), create_parent="main"
    )
    section = html.Element("section")
    sections = [section]
    for item in list(body):
        if item.tag == "h2":
            section = html.Element("section")
            sections.append(section)
        picture = item.find("img")
        if picture is not None:
            picture.set("src", (source.parent / picture.get("src")).resolve().as_uri())
            figure = html.Element("figure")
            figure.append(picture)
            etree.SubElement(figure, "figcaption").text = picture.get("alt")
            section.append(figure)
        else:
            section.append(item)
    return sections


def pdf(sections, path, executable):
    export = [html.fromstring(html.tostring(section)) for section in sections]
    for section in export:
        for link in section.iter("a"):
            if not link.get("href", "").startswith(("https://", "#")):
                link.drop_tag()
    body = "".join(html.tostring(section, encoding="unicode") for section in export)
    rendered = path.with_suffix(".print.html")
    rendered.write_text(f'<!doctype html><meta charset="utf-8"><style>{STYLE}</style>{body}', encoding="utf-8")
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=executable)
            page = browser.new_page()
            page.goto(rendered.resolve().as_uri())
            page.wait_for_function("Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)")
            page.pdf(path=path, print_background=True, prefer_css_page_size=True, display_header_footer=True,
                     header_template="<span></span>",
                     footer_template=('<div style="width:100%;margin:0 19mm;text-align:right;color:#37566b;'
                                      'font:8pt Arial">TEAM LARP &nbsp; / &nbsp; <span class="pageNumber"></span></div>'))
            browser.close()
    finally:
        rendered.unlink()


def bookmark_name(anchor):
    return f"section_{sha256(anchor.encode()).hexdigest()[:24]}"


def add_inline(paragraph, node):
    if node.text:
        paragraph.add_run(node.text)
    for item in node:
        run = paragraph.add_run(item.text_content())
        if item.tag == "strong":
            run.bold = True
        if item.tag == "em":
            run.italic = True
        if item.tag == "code":
            run.font.name = "Consolas"
        href = item.get("href", "")
        if item.tag == "a" and href.startswith(("https://", "#")):
            hyperlink = OxmlElement("w:hyperlink")
            if href.startswith("#"):
                hyperlink.set(qn("w:anchor"), bookmark_name(href[1:]))
            else:
                relationship = paragraph.part.relate_to(
                    href, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                    is_external=True)
                hyperlink.set(qn("r:id"), relationship)
            run.font.color.rgb = RGBColor.from_string("11568A")
            run.underline = True
            hyperlink.append(run._r)
            paragraph._p.append(hyperlink)
        if item.tail:
            paragraph.add_run(item.tail)


def word(sections, path):
    document = Document()
    document.core_properties.title = "Predicting Loan Defaults"
    document.core_properties.author = "Team Larp"
    page = document.sections[0]
    page.page_width, page.page_height = Inches(8.27), Inches(11.69)
    page.left_margin = page.right_margin = Inches(.75)
    page.top_margin = page.bottom_margin = Inches(.75)
    normal = document.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(10.5)
    normal.font.color.rgb = RGBColor.from_string("18263A")
    normal.paragraph_format.space_after = Pt(6)
    for name, size in (("Title", 35), ("Heading 1", 22), ("Heading 2", 14)):
        document.styles[name].font.color.rgb = RGBColor.from_string("13365A")
        document.styles[name].font.size = Pt(size)
    footer = page.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("TEAM LARP  /  ").font.size = Pt(8)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)

    bookmark_id = 0
    for index, section in enumerate(sections):
        if index:
            document.add_page_break()
        for item in section:
            tag = item.tag
            if tag in ("h1", "h2", "h3"):
                style = {"h1": "Title", "h2": "Heading 1", "h3": "Heading 2"}[tag]
                paragraph = document.add_paragraph(item.text_content(), style=style)
                if tag == "h1":
                    paragraph.paragraph_format.space_before = Pt(82)
                if anchor := item.get("id"):
                    bookmark_id += 1
                    start = OxmlElement("w:bookmarkStart")
                    start.set(qn("w:id"), str(bookmark_id))
                    start.set(qn("w:name"), bookmark_name(anchor))
                    end = OxmlElement("w:bookmarkEnd")
                    end.set(qn("w:id"), str(bookmark_id))
                    paragraph.runs[0]._r.addprevious(start)
                    paragraph._p.append(end)
            elif tag == "figure":
                file = Path(url2pathname(urlsplit(item[0].get("src")).path))
                with Image.open(file) as picture:
                    if file.name.startswith("ui_"):
                        max_height = 2.28
                    elif section[0].get("id", "").split("-")[0] in {"3", "5", "11", "12", "14", "15"}:
                        max_height = 2.35
                    else:
                        max_height = 3.0
                    width = min(6.65, max_height * picture.width / picture.height)
                document.add_picture(str(file), width=Inches(width))
                document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                document.paragraphs[-1].paragraph_format.keep_with_next = True
                document.add_paragraph(item[1].text_content(), style="Caption")
            elif tag == "table":
                rows = item.xpath(".//tr")
                table = document.add_table(rows=0, cols=len(rows[0]))
                table.style = "Light Shading Accent 1"
                for row in rows:
                    target = table.add_row()
                    if row[0].tag == "th":
                        target._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                    for value, cell in zip(row, target.cells):
                        par = cell.paragraphs[0]
                        add_inline(par, value)
                        par.paragraph_format.space_after = Pt(3)
                        for run in par.runs:
                            run.font.size = Pt(8.5)
            elif tag in ("ul", "ol"):
                for entry in item:
                    add_inline(document.add_paragraph(style="List Bullet" if tag == "ul" else "List Number"), entry)
            elif tag == "pre":
                run = document.add_paragraph().add_run(item.text_content().rstrip())
                run.font.name, run.font.size = "Consolas", Pt(8)
            else:
                add_inline(document.add_paragraph(), item)
    document.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--browser", type=Path)
    args = parser.parse_args()
    sections = content(args.source)
    pdf(sections, args.source.with_suffix(".pdf"), args.browser)
    word(sections, args.source.with_suffix(".docx"))


if __name__ == "__main__":
    main()
