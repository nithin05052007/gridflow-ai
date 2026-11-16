"""Render the audit's Markdown teaching guide as a polished, searchable PDF."""
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph,
    Spacer, PageBreak, Table, TableStyle, Image, Flowable, KeepTogether)

HERE=Path(__file__).resolve().parent
MD=HERE/'GridFlow_AI_Teaching_and_Integrity_Report.md'
PDF=HERE/'GridFlow_AI_Teaching_and_Integrity_Report.pdf'
EVIDENCE=Path(__file__).resolve().parents[2]/'runs/outage-physics-20261028/evidence'
FONT=Path('C:/Windows/Fonts')
pdfmetrics.registerFont(TTFont('Arial',str(FONT/'arial.ttf')))
pdfmetrics.registerFont(TTFont('Arial-Bold',str(FONT/'arialbd.ttf')))
pdfmetrics.registerFont(TTFont('Arial-Italic',str(FONT/'ariali.ttf')))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial-Italic',boldItalic='Arial-Bold')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':12,
                     'axes.labelsize':9,'figure.facecolor':'white','axes.facecolor':'white'})

metrics=pd.read_csv(EVIDENCE/'model_metrics.csv')
codes=[0,4,8,12,15,19]
names=[('Previous hybrid','Previous Ridge + GNN','#8796a5'),
       ('Linear AC approximation','Linear AC alone','#e4a93b'),
       ('Linear AC + residual GNN','Current physics + GNN','#27856b')]
fig,axs=plt.subplots(1,2,figsize=(11.2,4.0),constrained_layout=True)
for ax,(metric,title) in zip(axs,[('R2','Pooled R² by outage'),('mean_variable_bus_R2','Temporal R² by outage')]):
    for model,label,color in names:
        rows=metrics[(metrics.model==model)&(metrics.outage_code.isin(codes))].set_index('outage_code').loc[codes]
        ax.plot(range(6),rows[metric].to_numpy(),marker='o',markersize=5,lw=2,label=label,color=color)
    ax.set_title(title);ax.set_xticks(range(6),['Line\n1–2','Line\n2–5','Line\n6–12','Line\n10–11','Transformer\n4–7','Transformer\n7–9'])
    ax.set_ylim(-.03,1.04);ax.grid(axis='y',alpha=.25);ax.set_ylabel('R² (higher is better)')
axs[0].legend(loc='lower right',frameon=False,fontsize=8)
fig.suptitle('The difficult line 1–2 outage remains visible when results are shown by topology',fontsize=12)
chart=HERE/'figure_outage_models.png';fig.savefig(chart,dpi=190,bbox_inches='tight');plt.close(fig)

styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='CoverTitle',fontName='Arial-Bold',fontSize=25,leading=31,textColor=colors.HexColor('#14364b'),spaceAfter=11))
styles.add(ParagraphStyle(name='CoverSub',fontName='Arial',fontSize=13,leading=19,textColor=colors.HexColor('#28645b')))
styles.add(ParagraphStyle(name='H1x',fontName='Arial-Bold',fontSize=17,leading=21,textColor=colors.HexColor('#14364b'),spaceBefore=8,spaceAfter=10,keepWithNext=True))
styles.add(ParagraphStyle(name='H2x',fontName='Arial-Bold',fontSize=12.3,leading=15,textColor=colors.HexColor('#28645b'),spaceBefore=9,spaceAfter=5,keepWithNext=True))
styles.add(ParagraphStyle(name='Bodyx',fontName='Arial',fontSize=9.1,leading=13.3,spaceAfter=7,textColor=colors.HexColor('#273642')))
styles.add(ParagraphStyle(name='Bulletx',parent=styles['Bodyx'],leftIndent=14,firstLineIndent=-9,spaceAfter=3))
styles.add(ParagraphStyle(name='Smallx',fontName='Arial',fontSize=7.2,leading=9,textColor=colors.HexColor('#33434d')))
styles.add(ParagraphStyle(name='TableHeadx',fontName='Arial-Bold',fontSize=7.3,leading=9.2,textColor=colors.white))
styles.add(ParagraphStyle(name='TableCellx',fontName='Arial',fontSize=7.2,leading=9.1,textColor=colors.HexColor('#25323a')))
styles.add(ParagraphStyle(name='QuoteX',fontName='Arial-Italic',fontSize=9.1,leading=13.3,leftIndent=12,rightIndent=8,borderColor=colors.HexColor('#4d9181'),borderWidth=2,borderPadding=7,spaceBefore=5,spaceAfter=8,textColor=colors.HexColor('#24433c')))
styles.add(ParagraphStyle(name='Refx',parent=styles['Smallx'],textColor=colors.HexColor('#275f7c')))


def esc(s):
    s=s.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
    s=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',s)
    s=re.sub(r'\*(.+?)\*',r'<i>\1</i>',s)
    s=re.sub(r'`([^`]+)`',r'<font name="Courier">\1</font>',s)
    s=re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)',r'<link href="\2" color="#245c70">\1</link>',s)
    return s


class Pipeline(Flowable):
    def __init__(self):super().__init__();self.width=0;self.height=86*mm
    def wrap(self,aw,ah):self.width=aw;return aw,self.height
    def draw(self):
        c=self.canv; n=5;gap=5*mm;w=(self.width-4*gap)/5;h=25*mm;y=self.height/2-h/2
        labels=[('Charging data','Processed EV demand'),('Network model','IEEE 14 bus + settings'),('AC simulator','Reference voltage labels'),('Estimator','Electrical model + GNN'),('Evaluation','Later cases + metrics')]
        for i,(a,b) in enumerate(labels):
            x=i*(w+gap);c.setFillColor(colors.HexColor('#eef5f3' if i<3 else '#edf2f7'));c.setStrokeColor(colors.HexColor('#8bb6a9'));c.roundRect(x,y,w,h,5,fill=1,stroke=1)
            c.setFillColor(colors.HexColor('#14364b'));c.setFont('Arial-Bold',7.3);c.drawCentredString(x+w/2,y+h-8*mm,a)
            c.setFillColor(colors.HexColor('#354853'));c.setFont('Arial',6.5)
            for j,line in enumerate([b[k:k+24] for k in range(0,len(b),24)]):c.drawCentredString(x+w/2,y+9*mm-j*3.2*mm,line)
            if i<n-1:
                c.setStrokeColor(colors.HexColor('#4d9181'));c.setLineWidth(1.4);c.line(x+w+1*mm,y+h/2,x+w+gap-1.4*mm,y+h/2)
                c.setFillColor(colors.HexColor('#4d9181'));p=c.beginPath();p.moveTo(x+w+gap-1.3*mm,y+h/2);p.lineTo(x+w+gap-3.4*mm,y+h/2+1.3*mm);p.lineTo(x+w+gap-3.4*mm,y+h/2-1.3*mm);p.close();c.drawPath(p,fill=1,stroke=0)
        c.setFillColor(colors.HexColor('#52616a'));c.setFont('Arial-Italic',7.2);c.drawCentredString(self.width/2,5*mm,'The target voltages come from the AC simulator; a saved target is not available to the estimator at inference.')


class Report(BaseDocTemplate):
    def __init__(self,filename):
        super().__init__(str(filename),pagesize=A4,rightMargin=17*mm,leftMargin=17*mm,topMargin=18*mm,bottomMargin=17*mm,title='GridFlow-AI Beginner Teaching Guide and Integrity Audit',author='GridFlow-AI project review')
        frame=Frame(self.leftMargin,self.bottomMargin,self.width,self.height,id='normal')
        self.addPageTemplates(PageTemplate(id='pages',frames=frame,onPage=self.decorate))
    def decorate(self,c,doc):
        c.saveState();W,H=A4
        c.setStrokeColor(colors.HexColor('#d8e3e2'));c.line(17*mm,H-12*mm,W-17*mm,H-12*mm)
        c.setFont('Arial',7);c.setFillColor(colors.HexColor('#57706c'));c.drawString(17*mm,H-9*mm,'GRIDFLOW-AI  |  TEACHING GUIDE AND MODEL AUDIT')
        c.line(17*mm,11*mm,W-17*mm,11*mm);c.setFillColor(colors.HexColor('#607079'));c.drawString(17*mm,7*mm,'Independent review of the project workspace and saved evidence')
        c.drawRightString(W-17*mm,7*mm,str(doc.page));c.restoreState()


def make_table(lines):
    rows=[[z.strip() for z in line.strip().strip('|').split('|')] for line in lines]
    rows=[r for r in rows if not all(re.fullmatch(r':?-{2,}:?',z.strip()) for z in r)]
    if not rows:return Spacer(1,1)
    n=max(map(len,rows));rows=[r+['']*(n-len(r)) for r in rows]
    data=[]
    for ri,row in enumerate(rows):
        st=styles['TableHeadx'] if ri==0 else styles['TableCellx']
        data.append([Paragraph(esc(z.strip()),st) for z in row])
    available=A4[0]-34*mm
    ratios={2:[.34,.66],3:[.21,.4,.39],4:[.26,.25,.25,.24],5:[.25,.2,.2,.2,.15],6:[.24,.19,.17,.16,.14,.1]}.get(n,[1/n]*n)
    t=Table(data,colWidths=[available*x for x in ratios[:n]],repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#20556a')),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f1f6f5')]),
        ('GRID',(0,0),(-1,-1),.35,colors.HexColor('#cfdbd9')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),
        ('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
    return t


def build():
    raw=MD.read_text(encoding='utf-8').splitlines();story=[];i=0;first=True;in_code=False;code=[]
    while i<len(raw):
        line=raw[i].strip()
        if not line:i+=1;continue
        if line=='```':
            if not in_code:in_code=True;code=[]
            else:
                story.append(Paragraph(esc(' '.join(code)),styles['Smallx']));story.append(Spacer(1,4));in_code=False
            i+=1;continue
        if in_code:code.append(line);i+=1;continue
        if line=='---PAGEBREAK---':story.append(PageBreak());i+=1;continue
        if line.startswith('|'):
            block=[]
            while i<len(raw) and raw[i].strip().startswith('|'):block.append(raw[i].strip());i+=1
            story.extend([Spacer(1,3),make_table(block),Spacer(1,6)]);continue
        if line=='[[FLOW:WORKFLOW]]':story.extend([Pipeline(),Spacer(1,6)]);i+=1;continue
        if line=='[[FIGURE:OUTAGES]]':
            story.append(PageBreak())
            im=Image(str(chart));w=min(available_width(),166*mm);im.drawHeight=im.imageHeight*w/im.imageWidth;im.drawWidth=w
            story.extend([im,Paragraph('Figure 1. Pooled R² and variable-bus temporal R² for each of the six outage types. Line 1–2 remains the weakest case.',styles['Smallx']),Spacer(1,8)]);i+=1;continue
        if line.startswith('# '):
            if first:
                story.extend([Spacer(1,31*mm),Paragraph('GRIDFLOW-AI',styles['CoverSub']),Spacer(1,7*mm),Paragraph(esc(line[2:]),styles['CoverTitle']),Spacer(1,6*mm)])
                first=False
            else:story.extend([Paragraph(esc(line[2:]),styles['H1x'])])
            i+=1;continue
        if line.startswith('## '):
            if line.startswith('## 1.'):story.append(PageBreak())
            story.append(Paragraph(esc(line[3:]),styles['H1x']));i+=1;continue
        if line.startswith('### '):story.append(Paragraph(esc(line[4:]),styles['H2x']));i+=1;continue
        if line.startswith('> '):story.append(Paragraph(esc(line[2:]),styles['QuoteX']));i+=1;continue
        if line.startswith('- '):story.append(Paragraph('•  '+esc(line[2:]),styles['Bulletx']));i+=1;continue
        if re.match(r'^\d+\.\s',line):story.append(Paragraph(esc(line),styles['Bulletx']));i+=1;continue
        para=[line];i+=1
        while i<len(raw) and raw[i].strip() and not raw[i].lstrip().startswith(('#','|','> ','- ','```','[[','---PAGEBREAK---')) and not re.match(r'^\d+\.\s',raw[i].strip()):
            para.append(raw[i].strip());i+=1
        story.append(Paragraph(esc(' '.join(para)),styles['Bodyx']))
    report=Report(PDF);report.build(story)
    print(f'Wrote {PDF} ({PDF.stat().st_size:,} bytes)')


def available_width():return A4[0]-34*mm

if __name__=='__main__':build()
