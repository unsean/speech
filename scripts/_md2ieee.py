"""IEEE-style docx generator: two-column, Times New Roman, roman-numeral
sections, black-and-white only."""
import re
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn

md = open('docs/TECHNICAL_REPORT.md', encoding='utf-8').read()
doc = Document()

BLACK = RGBColor(0, 0, 0)

# ---- page setup: A4, IEEE-ish margins
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
sec.top_margin, sec.bottom_margin = Inches(0.75), Inches(1.0)
sec.left_margin, sec.right_margin = Inches(0.63), Inches(0.63)

st = doc.styles['Normal']
st.font.name = 'Times New Roman'
st.font.size = Pt(10)
st.font.color.rgb = BLACK
st.paragraph_format.space_after = Pt(0)
st.paragraph_format.space_before = Pt(0)
rpr = st.element.get_or_add_rPr()
rf = rpr.find(qn('w:rFonts'))
if rf is None:
    rf = rpr.makeelement(qn('w:rFonts'), {})
    rpr.append(rf)
rf.set(qn('w:ascii'), 'Times New Roman')
rf.set(qn('w:hAnsi'), 'Times New Roman')
rf.set(qn('w:cs'), 'Times New Roman')


def add_rich(par, text, base_bold=False, base_italic=False, size=None):
    parts = re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)', text)
    for part in parts:
        if not part:
            continue
        bold, ital, mono = base_bold, base_italic, False
        if part.startswith('**') and part.endswith('**'):
            part, bold = part[2:-2], True
        elif part.startswith('*') and part.endswith('*') and len(part) > 2:
            part, ital = part[1:-1], True
        elif part.startswith('`') and part.endswith('`'):
            part, mono = part[1:-1], True
        r = par.add_run(part)
        r.bold, r.italic = bold, ital
        r.font.color.rgb = BLACK
        r.font.name = 'Consolas' if mono else 'Times New Roman'
        if size:
            r.font.size = size
        elif mono:
            r.font.size = Pt(9)


def body_par(text, indent_first=True):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    if indent_first:
        p.paragraph_format.first_line_indent = Inches(0.18)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_rich(p, text)
    return p


# ---- parse markdown into blocks
lines = md.split('\n')
blocks = []
i = 0
while i < len(lines):
    line = lines[i]
    if line.strip().startswith('```'):
        buf = []
        i += 1
        while i < len(lines) and not lines[i].strip().startswith('```'):
            buf.append(lines[i])
            i += 1
        blocks.append(('code', '\n'.join(buf)))
        i += 1
        continue
    m = re.match(r'^(#{1,4})\s+(.*)', line)
    if m:
        blocks.append(('h' + str(len(m.group(1))), m.group(2).strip()))
        i += 1
        continue
    if (line.strip().startswith('|') and i + 1 < len(lines)
            and re.match(r'^\s*\|[\s:|-]+\|\s*$', lines[i + 1] or '')):
        header = [c.strip() for c in line.strip().strip('|').split('|')]
        rows = []
        i += 2
        while i < len(lines) and lines[i].strip().startswith('|'):
            rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')])
            i += 1
        blocks.append(('table', (header, rows)))
        continue
    if line.strip().startswith('<!-- figure:'):
        inner = line.strip()[len('<!-- figure:'):].strip()
        inner = re.sub(r'-+>\s*$', '', inner).strip()
        if '|' in inner:
            fpath, cap = [x.strip() for x in inner.split('|', 1)]
        else:
            fpath, cap = inner, ''
        blocks.append(('figure', (fpath, cap)))
        i += 1
        continue
    if line.strip().startswith('>'):
        blocks.append(('quote', line.strip()[1:].strip()))
        i += 1
        continue
    if re.match(r'^\s*[-*]\s+', line):
        items = []
        while i < len(lines) and re.match(r'^\s*[-*]\s+', lines[i]):
            items.append(re.sub(r'^\s*[-*]\s+', '', lines[i]).strip())
            i += 1
        blocks.append(('bullets', items))
        continue
    if re.match(r'^\s*\d+\.\s+', line):
        items = []
        while i < len(lines) and (re.match(r'^\s*\d+\.\s+', lines[i]) or
                                  (lines[i].startswith('  ') and lines[i].strip())):
            if re.match(r'^\s*\d+\.\s+', lines[i]):
                items.append(re.sub(r'^\s*\d+\.\s+', '', lines[i]).strip())
            elif items:
                items[-1] += ' ' + lines[i].strip()
            i += 1
        blocks.append(('numlist', items))
        continue
    if line.strip() and line.strip() != '---':
        buf = [line.strip()]
        while (i + 1 < len(lines) and lines[i + 1].strip()
               and not lines[i + 1].strip().startswith(('#', '|', '>', '-', '```'))
               and not re.match(r'^\s*\d+\.\s+', lines[i + 1])):
            i += 1
            buf.append(lines[i].strip())
        blocks.append(('text', ' '.join(buf)))
    i += 1

romans = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X']
sec_no = 0
sub_no = 0
mode = 'body'


def start_two_col():
    s2 = doc.add_section(WD_SECTION.CONTINUOUS)
    cols = s2._sectPr.xpath('./w:cols')[0]
    cols.set(qn('w:num'), '2')
    cols.set(qn('w:space'), '360')


def roman_heading(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text.upper())
    r.font.small_caps = True
    r.font.size = Pt(10)
    r.font.color.rgb = BLACK


def sub_heading(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(10)
    r.font.color.rgb = BLACK


two_col_started = False
abstract_open = False

for kind, payload in blocks:
    if kind == 'h1':
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10)
        r = p.add_run('Real-Time Bilingual Meeting Transcription with '
                      'Speaker Diarization Using Fully Local Inference')
        r.bold = True
        r.font.size = Pt(22)
        r.font.color.rgb = BLACK
        pa = doc.add_paragraph()
        pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ra = pa.add_run('Winko, [Author 2], [Author 3], [Author 4], [Author 5]\n'
                        'School of Computer Science, Bina Nusantara University\n'
                        'Jakarta, Indonesia\n'
                        '[NIM1], [NIM2], [NIM3], [NIM4], [NIM5]')
        ra.font.size = Pt(10)
        ra.font.color.rgb = BLACK
        pa.paragraph_format.space_after = Pt(12)
        continue

    if kind == 'h2':
        text = payload
        if text.startswith('Abstract'):
            if not two_col_started:
                start_two_col()
                two_col_started = True
            abstract_open = True
            continue
        if text.startswith('References'):
            roman_heading('References')
            mode = 'refs'
            continue
        if text.startswith('Appendix'):
            roman_heading(payload.replace('Appendix', 'Appendix', 1))
            mode = 'body'
            continue
        if text == 'AI Usage Declaration':
            sub_heading('AI Usage Declaration')
            continue
        m = re.match(r'^(\d+)\.\s+(.*)', text)
        if m:
            sec_no += 1
            sub_no = 0
            rn = romans[sec_no - 1] if sec_no <= len(romans) else str(sec_no)
            roman_heading(f'{rn}. {m.group(2)}')
            mode = 'body'
            continue

    if kind == 'h3':
        sub_no += 1
        clean = re.sub(r'^\d+\.\d+\s+', '', payload)
        letter = chr(ord('A') + sub_no - 1)
        sub_heading(f'{letter}. {clean}')
        continue

    if kind == 'h4':
        sub_heading(payload)
        continue

    if kind == 'code':
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(payload)
        r.font.name = 'Consolas'
        r.font.size = Pt(5.5)
        r.font.color.rgb = BLACK
        continue

    if kind == 'figure':
        fpath, caption = payload
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        run = p.add_run()
        run.add_picture('docs/figures/' + fpath, width=Inches(3.1))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(6)
        add_rich(cap, caption, size=Pt(8))
        continue

    if kind == 'table':
        header, rows = payload
        t = doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = 'Table Grid'
        for j, h in enumerate(header):
            cell = t.rows[0].cells[j]
            cell.text = ''
            pr = cell.paragraphs[0]
            add_rich(pr, h, base_bold=True)
            for r in pr.runs:
                r.font.size = Pt(9)
                r.font.color.rgb = BLACK
        for ri, row in enumerate(rows):
            for j in range(len(header)):
                cell = t.rows[ri + 1].cells[j]
                cell.text = ''
                pr = cell.paragraphs[0]
                add_rich(pr, row[j] if j < len(row) else '')
                for r in pr.runs:
                    r.font.size = Pt(9)
                    r.font.color.rgb = BLACK
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(2)
        continue

    if kind == 'quote':
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.2)
        add_rich(p, payload, base_italic=True)
        continue

    if kind == 'bullets':
        for item in payload:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.12)
            add_rich(p, '\u2022 ' + item)
        continue

    if kind == 'numlist':
        for n, item in enumerate(payload, 1):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.12)
            add_rich(p, f'{n}) ' + item)
        continue

    if kind == 'text':
        if abstract_open:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r0 = p.add_run('Abstract\u2014')
            r0.bold = True
            r0.italic = True
            r0.font.color.rgb = BLACK
            add_rich(p, payload)
            abstract_open = False
            continue
        if payload.startswith('**') and len(payload) < 140:
            # leftover meta lines from the markdown header block: skip
            continue
        if mode == 'refs':
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            p.paragraph_format.space_after = Pt(2)
            add_rich(p, payload, size=Pt(9))
        else:
            body_par(payload)
        continue

cp = doc.core_properties
cp.author = 'Winko'
cp.last_modified_by = 'Winko'
cp.title = ('Real-Time Bilingual Meeting Transcription with Speaker '
            'Diarization Using Fully Local Inference')
cp.subject = 'COMP6822001 Speech Recognition Final Project'
cp.comments = ''

doc.save('docs/TECHNICAL_REPORT.docx')
print('IEEE docx written')
