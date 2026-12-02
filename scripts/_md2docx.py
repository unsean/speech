"""Convert TECHNICAL_REPORT.md to .docx with proper headings, tables, code blocks."""
import re
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

md = open('docs/TECHNICAL_REPORT.md', encoding='utf-8').read()
doc = Document()

# base style
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)

def add_rich(par, text):
    """add text with **bold** and `code` inline rendering"""
    parts = re.split(r'(\*\*[^*]+\*\*|`[^`]+`)', text)
    for part in parts:
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith('`') and part.endswith('`'):
            r = par.add_run(part[1:-1])
            r.font.name = 'Consolas'
            r.font.color.rgb = RGBColor(0x88, 0x30, 0x30)
        else:
            par.add_run(part)

lines = md.split('\n')
i = 0
in_code = False
code_buf = []

def flush_code():
    global code_buf
    if code_buf:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.3)
        r = p.add_run('\n'.join(code_buf))
        r.font.name = 'Consolas'
        r.font.size = Pt(8)
    code_buf = []

while i < len(lines):
    line = lines[i]

    # code fence
    if line.strip().startswith('```'):
        if in_code:
            flush_code()
            in_code = False
        else:
            in_code = True
            code_buf = []
        i += 1
        continue
    if in_code:
        code_buf.append(line)
        i += 1
        continue

    # headings
    m = re.match(r'^(#{1,4})\s+(.*)', line)
    if m:
        level = len(m.group(1))
        doc.add_heading(m.group(2).strip(), level=min(level, 4))
        i += 1
        continue

    # horizontal rule
    if line.strip() == '---':
        i += 1
        continue

    # table block
    if line.strip().startswith('|') and i + 1 < len(lines) and re.match(r'^\s*\|[\s:|-]+\|\s*$', lines[i+1] or ''):
        rows = []
        header = [c.strip() for c in line.strip().strip('|').split('|')]
        i += 2  # skip separator
        while i < len(lines) and lines[i].strip().startswith('|'):
            rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')])
            i += 1
        table = doc.add_table(rows=1 + len(rows), cols=len(header))
        table.style = 'Light Grid Accent 1'
        for j, h in enumerate(header):
            cell = table.rows[0].cells[j]
            cell.text = ''
            add_rich(cell.paragraphs[0], h)
            for r in cell.paragraphs[0].runs:
                r.bold = True
        for ri, row in enumerate(rows):
            for j in range(len(header)):
                cell = table.rows[ri+1].cells[j]
                cell.text = ''
                add_rich(cell.paragraphs[0], row[j] if j < len(row) else '')
        doc.add_paragraph()
        continue

    # blockquote
    if line.strip().startswith('>'):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.35)
        r0 = p.add_run('')
        add_rich(p, line.strip()[1:].strip())
        for r in p.runs:
            r.italic = True
        i += 1
        continue

    # bullets
    if re.match(r'^\s*[-*]\s+', line):
        p = doc.add_paragraph(style='List Bullet')
        add_rich(p, re.sub(r'^\s*[-*]\s+', '', line))
        i += 1
        continue

    # numbered list
    if re.match(r'^\s*\d+\.\s+', line):
        p = doc.add_paragraph(style='List Number')
        add_rich(p, re.sub(r'^\s*\d+\.\s+', '', line))
        i += 1
        continue

    # normal paragraph
    if line.strip():
        p = doc.add_paragraph()
        add_rich(p, line)
    i += 1

doc.save('docs/TECHNICAL_REPORT.docx')
print('docx written')
