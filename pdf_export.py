"""Render the generated Chinese report to PDF using a local CJK TrueType font."""
import argparse, html, pathlib, re
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,KeepTogether,PageBreak
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER,TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage

def export(mdfile,filename,font_path):
    mdfile=pathlib.Path(mdfile);pdfmetrics.registerFont(TTFont("ReportCJK",str(font_path)))
    accent=colors.HexColor("#314B4B");dark=colors.HexColor("#263638")
    styles={name:ParagraphStyle(name,fontName="ReportCJK",fontSize=fs,leading=lead,
             textColor=col,spaceBefore=before,spaceAfter=after,wordWrap="CJK",alignment=align,
             keepWithNext=keep) for name,fs,lead,col,before,after,align,keep in [
              ("title",20,29,accent,8,14,TA_CENTER,True),
              ("h2",14,20,accent,12,6,TA_LEFT,True),
              ("h3",11.5,16,accent,8,5,TA_LEFT,True),
              ("body",10.5,16,dark,2,6,TA_LEFT,False),
              ("caption",9,13,colors.HexColor("#536365"),2,10,TA_CENTER,False),
              ("cell",9,13,dark,0,0,TA_CENTER,False),
              ("head",9,13,colors.white,0,0,TA_CENTER,False)]}
    def para(x,style="body"):
        x=html.escape(x.strip().replace("ᵀ","^T").replace("Å","埃")).replace("**","").replace(" ↑"," (higher)").replace(" ↓"," (lower)")
        return Paragraph(x,styles[style])
    doc=SimpleDocTemplate(str(filename),pagesize=A4,rightMargin=44,leftMargin=44,topMargin=50,bottomMargin=46,
                          title="MP20 Crystal Structure Prediction",author="Course project")
    lines=mdfile.read_text(encoding="utf-8").splitlines();story=[];i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line:i+=1;continue
        if line.startswith("|"):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith("|"):
                values=lines[i].strip().strip("|").split("|")
                if not all(re.fullmatch(r"[:\-\s]+",v) for v in values): rows.append(values)
                i+=1
            cols=len(rows[0])
            body=[[para(v,"head" if k==0 else "cell") for v in row] for k,row in enumerate(rows)]
            widths=[doc.width/cols]*cols
            if cols==5:widths=[doc.width*.24]+[doc.width*.19]*4
            t=Table(body,colWidths=widths,repeatRows=1,hAlign="CENTER")
            t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),accent),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#EFF2EF")]),
                    ("BOTTOMPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),6),
                    ("LINEBELOW",(0,-1),(-1,-1),.6,accent)]))
            story.extend([Spacer(1,4),t,Spacer(1,4)]);continue
        if line.startswith("# "):story.append(para(line[2:],"title"))
        elif line.startswith("## "):
            if line.startswith("## 4."):story.append(PageBreak())
            story.append(para(line[3:],"h2"))
        elif line.startswith("### "):story.append(para(line[4:],"h3"))
        elif line.startswith("!["):
            m=re.search(r"\]\(([^)]+)\)",line)
            if m:
                path=mdfile.parent/m.group(1)
                with PILImage.open(path) as im:w,h=im.size
                width=min(doc.width,325 if "structure_compare" in path.name else doc.width)
                height=width*h/w
                if height>430:width*=430/height;height=430
                pic=Image(str(path),width=width,height=height);pic.hAlign="CENTER"
                j=i+1
                while j<len(lines) and not lines[j].strip():j+=1
                if j<len(lines) and lines[j].startswith("图 "):
                    story.append(KeepTogether([Spacer(1,5),pic,para(lines[j],"caption")]))
                    i=j
                else:story.extend([pic,Spacer(1,6)])
        elif line.startswith(("图 ","表 ")):story.append(para(line,"caption"))
        else:story.append(para(line))
        i+=1
    def page(canvas,doc):
        w,h=A4;canvas.setFont("ReportCJK",8);canvas.setFillColor(colors.HexColor("#536365"))
        canvas.drawString(44,h-29,"MP20  |  晶体结构预测课程考核")
        canvas.setStrokeColor(colors.HexColor("#A8B2AC"));canvas.setLineWidth(.6);canvas.line(44,h-36,w-44,h-36)
        canvas.drawRightString(w-44,27,str(doc.page));canvas.drawString(44,27,"实验结果与可复现性报告")
    doc.build(story,onFirstPage=page,onLaterPages=page)
    print("PDF:",filename)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--md",default="results/REPORT_CN.md");p.add_argument("--out",default="results/REPORT_CN.pdf")
    p.add_argument("--font",default=r"C:\Windows\Fonts\simhei.ttf")
    a=p.parse_args();export(a.md,a.out,a.font)
