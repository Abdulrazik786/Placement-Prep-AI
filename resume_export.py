import io

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable

# Common resume section headers we look for to apply heading styling.
# Matched case-insensitively against a line's stripped text.
KNOWN_SECTION_HEADERS = {
    "summary", "objective", "skills", "technical skills", "projects",
    "internships", "internship", "experience", "work experience",
    "certifications", "education", "achievements", "profile",
}

# Four ATS-friendly visual templates. All are single-column, plain-text-based (no tables,
# icons, or images) so they parse cleanly in real ATS systems - the difference is purely
# typography, color, spacing, and alignment.
TEMPLATES = {
    "modern": {
        "label": "Modern",
        "description": "Centered navy header, clean section rules",
        "docx_font": "Calibri",
        "pdf_font": "Helvetica",
        "pdf_font_bold": "Helvetica-Bold",
        "name_align": "center",
        "name_color": "#14213D",
        "heading_color": "#14213D",
        "contact_color": "#6B7280",
        "heading_rule": True,
        "margin_in": 0.75,
        "name_size": 20,
        "heading_size": 12,
        "body_size": 10.5,
        "line_spacing": 14,
    },
    "classic": {
        "label": "Classic",
        "description": "Traditional serif, left-aligned, black & white",
        "docx_font": "Times New Roman",
        "pdf_font": "Times-Roman",
        "pdf_font_bold": "Times-Bold",
        "name_align": "left",
        "name_color": "#000000",
        "heading_color": "#000000",
        "contact_color": "#333333",
        "heading_rule": True,
        "margin_in": 1.0,
        "name_size": 18,
        "heading_size": 12,
        "body_size": 11,
        "line_spacing": 15,
    },
    "minimal": {
        "label": "Minimal",
        "description": "Plain black & white, no colors or rules - maximum ATS safety",
        "docx_font": "Arial",
        "pdf_font": "Helvetica",
        "pdf_font_bold": "Helvetica-Bold",
        "name_align": "center",
        "name_color": "#000000",
        "heading_color": "#000000",
        "contact_color": "#000000",
        "heading_rule": False,
        "margin_in": 0.85,
        "name_size": 18,
        "heading_size": 11,
        "body_size": 10,
        "line_spacing": 13,
    },
    "compact": {
        "label": "Compact",
        "description": "Smaller fonts and tighter spacing - fits more on one page",
        "docx_font": "Calibri",
        "pdf_font": "Helvetica",
        "pdf_font_bold": "Helvetica-Bold",
        "name_align": "center",
        "name_color": "#14213D",
        "heading_color": "#14213D",
        "contact_color": "#6B7280",
        "heading_rule": True,
        "margin_in": 0.5,
        "name_size": 16,
        "heading_size": 10.5,
        "body_size": 9.5,
        "line_spacing": 11.5,
    },
}

DEFAULT_TEMPLATE = "modern"


def get_template(template: str) -> dict:
    return TEMPLATES.get(template, TEMPLATES[DEFAULT_TEMPLATE])


def _split_into_lines(resume_text: str) -> list:
    return [_normalize_unicode(line.strip()) for line in resume_text.split("\n")]


# Characters that commonly appear in AI-generated text but render as a missing-glyph box ("tofu")
# in PDF's base-14 fonts (Helvetica/Times), since those only support the WinAnsi character set.
# Map each to its plain-ASCII equivalent so nothing renders as a broken box.
_UNICODE_REPLACEMENTS = {
    "\u2010": "-",   # hyphen
    "\u2011": "-",   # non-breaking hyphen
    "\u2012": "-",   # figure dash
    "\u2013": "-",   # en dash
    "\u2014": "-",   # em dash
    "\u2212": "-",   # minus sign
    "\u2018": "'",   # left single quote
    "\u2019": "'",   # right single quote
    "\u201c": '"',   # left double quote
    "\u201d": '"',   # right double quote
    "\u2026": "...", # ellipsis
    "\u2022": "-",   # bullet (in case it appears inline rather than as a list marker)
    "\u00a0": " ",   # non-breaking space
}


def _normalize_unicode(text: str) -> str:
    if not text:
        return text
    for bad_char, replacement in _UNICODE_REPLACEMENTS.items():
        text = text.replace(bad_char, replacement)
    return text


def _is_header(line: str) -> bool:
    if not line:
        return False
    normalized = line.strip(":").lower()
    if normalized in KNOWN_SECTION_HEADERS:
        return True
    # Fallback: short, all-caps lines with no digits or colons are likely headers too
    # (e.g. "SKILLS", "PROJECTS") - but NOT data lines like "CGPA: 7.35" which are
    # technically "all uppercase" too since isupper() ignores digits/punctuation.
    if ":" in line or any(ch.isdigit() for ch in line):
        return False
    return line.isupper() and 2 <= len(line.split()) <= 4


def _hex_to_rgbcolor(hex_color: str) -> RGBColor:
    hex_color = hex_color.lstrip("#")
    return RGBColor(int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16))


def build_docx(resume_text: str, template: str = DEFAULT_TEMPLATE) -> io.BytesIO:
    t = get_template(template)
    doc = Document()

    # Apply template margins
    for section in doc.sections:
        section.left_margin = Inches(t["margin_in"])
        section.right_margin = Inches(t["margin_in"])
        section.top_margin = Inches(t["margin_in"])
        section.bottom_margin = Inches(t["margin_in"])

    style = doc.styles["Normal"]
    style.font.name = t["docx_font"]
    style.font.size = Pt(t["body_size"])

    lines = _split_into_lines(resume_text)
    non_empty = [(i, l) for i, l in enumerate(lines) if l]

    # First non-empty line = name (large, bold). Second, if not already a section header,
    # is treated as the contact/target-role line.
    name_idx = non_empty[0][0] if non_empty else None
    contact_idx = None
    if len(non_empty) > 1 and not _is_header(non_empty[1][1]):
        contact_idx = non_empty[1][0]

    name_alignment = WD_ALIGN_PARAGRAPH.CENTER if t["name_align"] == "center" else WD_ALIGN_PARAGRAPH.LEFT

    for i, line in enumerate(lines):
        if not line:
            doc.add_paragraph("")
            continue

        if i == name_idx:
            p = doc.add_paragraph()
            p.alignment = name_alignment
            run = p.add_run(line.upper())
            run.bold = True
            run.font.size = Pt(t["name_size"])
            run.font.name = t["docx_font"]
            run.font.color.rgb = _hex_to_rgbcolor(t["name_color"])
            continue

        if i == contact_idx:
            p = doc.add_paragraph()
            p.alignment = name_alignment
            run = p.add_run(line)
            run.font.size = Pt(t["body_size"] - 1)
            run.font.name = t["docx_font"]
            run.font.color.rgb = _hex_to_rgbcolor(t["contact_color"])
            continue

        if _is_header(line):
            p = doc.add_paragraph()
            run = p.add_run(line.upper())
            run.bold = True
            run.font.size = Pt(t["heading_size"])
            run.font.name = t["docx_font"]
            run.font.color.rgb = _hex_to_rgbcolor(t["heading_color"])
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(3)
            if t["heading_rule"]:
                # Add a bottom border under the heading paragraph for a rule-line effect
                pPr = p._p.get_or_add_pPr()
                pBdr = pPr.makeelement("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pBdr", {})
                bottom = pPr.makeelement(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}bottom",
                    {
                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val": "single",
                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}sz": "6",
                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}space": "1",
                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}color": "D1D5DB",
                    },
                )
                pBdr.append(bottom)
                pPr.append(pBdr)
        else:
            p = doc.add_paragraph(line)
            for run in p.runs:
                run.font.name = t["docx_font"]
                run.font.size = Pt(t["body_size"])

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


def build_pdf(resume_text: str, template: str = DEFAULT_TEMPLATE) -> io.BytesIO:
    t = get_template(template)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        leftMargin=t["margin_in"] * inch, rightMargin=t["margin_in"] * inch,
        topMargin=t["margin_in"] * inch, bottomMargin=t["margin_in"] * inch,
    )

    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName=t["pdf_font"],
        fontSize=t["body_size"], leading=t["line_spacing"], spaceAfter=4,
    )
    heading_style = ParagraphStyle(
        "SectionHeading", parent=styles["Heading2"], fontName=t["pdf_font_bold"],
        fontSize=t["heading_size"], spaceBefore=10, spaceAfter=2, textColor=t["heading_color"],
    )
    name_align = TA_CENTER if t["name_align"] == "center" else TA_LEFT
    name_style = ParagraphStyle(
        "Name", parent=styles["Normal"], fontName=t["pdf_font_bold"],
        fontSize=t["name_size"], leading=t["name_size"] + 4,
        alignment=name_align, textColor=t["name_color"], spaceAfter=2,
    )
    contact_style = ParagraphStyle(
        "Contact", parent=styles["Normal"], fontName=t["pdf_font"],
        fontSize=t["body_size"] - 1, alignment=name_align, textColor=t["contact_color"], spaceAfter=10,
    )

    lines = _split_into_lines(resume_text)
    non_empty = [(i, l) for i, l in enumerate(lines) if l]
    name_idx = non_empty[0][0] if non_empty else None
    contact_idx = None
    if len(non_empty) > 1 and not _is_header(non_empty[1][1]):
        contact_idx = non_empty[1][0]

    story = []
    for i, line in enumerate(lines):
        if not line:
            story.append(Spacer(1, 6))
            continue
        safe_line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        if i == name_idx:
            story.append(Paragraph(safe_line.upper(), name_style))
            continue
        if i == contact_idx:
            story.append(Paragraph(safe_line, contact_style))
            continue

        if _is_header(line):
            story.append(Paragraph(safe_line.upper(), heading_style))
            if t["heading_rule"]:
                story.append(HRFlowable(width="100%", thickness=0.75, color="#D1D5DB", spaceAfter=6))
        else:
            story.append(Paragraph(safe_line, body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer