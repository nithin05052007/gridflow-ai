"""
GridFlow-AI | Teammates Master Compendium PDF Compiler
Builds a publication-grade, human-readable PDF guide for teammates and external AIs.
"""

import sys
import os
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

PDF_OUT = r"D:\gridflow ai\GridFlow_AI_Teammates_Master_Compendium.pdf"

class AcademicNumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_decorations(self, page_count):
        self.saveState()
        if self._pageNumber > 1:
            self.setFont("Times-Roman", 8.5)
            self.setFillColor(colors.HexColor("#555555"))
            
            # Header
            self.drawString(54, 750, "GRIDFLOW-AI | TEAMMATES MASTER COMPENDIUM & AI EXPLAINER GUIDE")
            self.drawRightString(612 - 54, 750, "AMRITA SCHOOL OF AI")
            self.setStrokeColor(colors.HexColor("#B0B0B0"))
            self.setLineWidth(0.5)
            self.line(54, 744, 612 - 54, 744)
            
            # Footer
            page_str = f"Page {self._pageNumber} of {page_count}"
            self.drawRightString(612 - 54, 36, page_str)
            self.drawString(54, 36, "CONFIDENTIAL STUDY COMPENDIUM - CB.AI.U4AAR25034 (NITHIN)")
            self.setStrokeColor(colors.HexColor("#B0B0B0"))
            self.setLineWidth(0.5)
            self.line(54, 46, 612 - 54, 46)
            
        self.restoreState()

doc = SimpleDocTemplate(
    PDF_OUT,
    pagesize=letter,
    leftMargin=54,
    rightMargin=54,
    topMargin=54,
    bottomMargin=54
)

styles = getSampleStyleSheet()

t_title = ParagraphStyle('DocTitle', fontName='Times-Bold', fontSize=18, leading=22, alignment=1, textColor=colors.HexColor("#7B001C"), spaceAfter=6)
t_sub = ParagraphStyle('DocSub', fontName='Times-Roman', fontSize=10.5, leading=14.5, alignment=1, textColor=colors.HexColor("#333333"), spaceAfter=14)
h1_style = ParagraphStyle('ChapH1', fontName='Times-Bold', fontSize=13, leading=17, textColor=colors.HexColor("#7B001C"), spaceBefore=12, spaceAfter=5, keepWithNext=True)
h2_style = ParagraphStyle('ChapH2', fontName='Times-Bold', fontSize=10.5, leading=14, textColor=colors.HexColor("#222222"), spaceBefore=8, spaceAfter=3, keepWithNext=True)
h3_style = ParagraphStyle('ChapH3', fontName='Times-Bold', fontSize=9.5, leading=13, textColor=colors.HexColor("#333333"), spaceBefore=6, spaceAfter=2, keepWithNext=True)
body = ParagraphStyle('BodyDark', fontName='Times-Roman', fontSize=9, leading=13, alignment=4, textColor=colors.HexColor("#1A1A1A"), spaceAfter=4)
body_bold = ParagraphStyle('BodyDarkBold', parent=body, fontName='Times-Bold')
code_style = ParagraphStyle('CodeText', fontName='Courier', fontSize=7.5, leading=10, textColor=colors.HexColor("#1F2328"))

th_style = ParagraphStyle('TH', fontName='Times-Bold', fontSize=8, leading=10, alignment=1, textColor=colors.HexColor("#FFFFFF"))
td_style = ParagraphStyle('TD', fontName='Times-Roman', fontSize=8, leading=10, textColor=colors.HexColor("#1A1A1A"))
td_bold = ParagraphStyle('TDB', fontName='Times-Bold', fontSize=8, leading=10, textColor=colors.HexColor("#1A1A1A"))

def make_table(header_data, rows_data, col_widths):
    data = [[Paragraph(c, th_style) for c in header_data]]
    for r in rows_data:
        row_cells = []
        for i, c in enumerate(r):
            if i == 0:
                row_cells.append(Paragraph(str(c), td_bold))
            else:
                row_cells.append(Paragraph(str(c), td_style))
        data.append(row_cells)
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#7B001C")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#D3D3D3")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F9F9F9")]),
    ]))
    return t

story = []

# Title Banner
story.append(Spacer(1, 15))
story.append(Paragraph("GRIDFLOW-AI: COMPLETE TEAMMATES MASTER COMPENDIUM", t_title))
story.append(Paragraph("A Ground-Up Universal Explainer Guide for Teammates & External AIs | From Scratch to Viva Defense", t_sub))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=12))

# Read markdown source and format
with open(r"D:\gridflow ai\GridFlow_AI_Teammates_Master_Compendium.md", "r", encoding="utf-8") as f:
    lines = f.readlines()

in_code = False
code_lines = []
in_table = False
table_rows = []
skip_banner = True

for line in lines:
    raw = line.rstrip()
    s = raw.strip()
    
    if skip_banner:
        if s.startswith("## Chapter 1"):
            skip_banner = False
        else:
            continue
            
    if s.startswith("```"):
        if in_code:
            in_code = False
            code_text = "<br/>".join([c.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(" ", "&nbsp;") for c in code_lines])
            story.append(Paragraph(code_text, code_style))
            story.append(Spacer(1, 4))
            code_lines = []
        else:
            in_code = True
            code_lines = []
        continue
        
    if in_code:
        code_lines.append(raw)
        continue
        
    if s.startswith("|"):
        if "---" in s:
            continue
        in_table = True
        cells = [c.strip() for c in s.split("|")[1:-1]]
        table_rows.append(cells)
        continue
    else:
        if in_table and table_rows:
            # Render table
            n_cols = len(table_rows[0])
            w_each = 504.0 / n_cols
            t_obj = make_table(table_rows[0], table_rows[1:], [w_each]*n_cols)
            story.append(t_obj)
            story.append(Spacer(1, 6))
            in_table = False
            table_rows = []
            
    if not s:
        story.append(Spacer(1, 2))
        continue
        
    if s.startswith("## Chapter"):
        story.append(Spacer(1, 8))
        story.append(Paragraph(s[3:], h1_style))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#7B001C"), spaceAfter=6))
    elif s.startswith("### "):
        story.append(Paragraph(s[4:], h2_style))
    elif s.startswith("#### "):
        story.append(Paragraph(s[5:], h3_style))
    elif s.startswith("> "):
        quote_text = "<b>" + s[2:].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") + "</b>"
        story.append(Paragraph(quote_text, body))
    else:
        clean_text = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        # Replace simple bold
        import re
        clean_text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', clean_text)
        clean_text = re.sub(r'\*(.*?)\*', r'<i>\1</i>', clean_text)
        story.append(Paragraph(clean_text, body))

doc.build(story, canvasmaker=AcademicNumberedCanvas)
print("SUCCESS: Teammates Compendium PDF generated at:", PDF_OUT)
