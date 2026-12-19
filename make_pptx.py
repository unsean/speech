# -*- coding: utf-8 -*-
"""One-shot generator for the defense slide deck. Deletable after use."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

DARK = RGBColor(0x1B, 0x2A, 0x4A)
ACCENT = RGBColor(0x2E, 0x86, 0xC1)
LIGHT = RGBColor(0xF4, 0xF6, 0xFA)
GREY = RGBColor(0x55, 0x5F, 0x6E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x1E, 0x8E, 0x5A)
RED = RGBColor(0xC0, 0x39, 0x2B)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height


def slide():
    return prs.slides.add_slide(BLANK)


def rect(s, x, y, w, h, color):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def textbox(s, x, y, w, h):
    tb = s.shapes.add_textbox(x, y, w, h)
    tb.text_frame.word_wrap = True
    return tb


def set_run(r, text, size, color, bold=False, italic=False):
    r.text = text
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    r.font.italic = italic
    r.font.name = 'Calibri'


def title_bar(s, text):
    rect(s, 0, 0, SW, Inches(1.0), DARK)
    rect(s, 0, Inches(1.0), SW, Inches(0.05), ACCENT)
    tb = textbox(s, Inches(0.5), Inches(0.12), SW - Inches(1.0), Inches(0.8))
    p = tb.text_frame.paragraphs[0]
    set_run(p.add_run(), text, 28, WHITE, bold=True)


def bullets(s, items, x=Inches(0.6), y=Inches(1.4), w=None, h=None, size=18, gap=6):
    w = w or (SW - Inches(1.2))
    h = h or (SH - y - Inches(0.4))
    tb = textbox(s, x, y, w, h)
    tf = tb.text_frame
    first = True
    for item in items:
        if isinstance(item, tuple):
            txt, lvl, bold, color = item
        else:
            txt, lvl, bold, color = item, 0, False, None
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = lvl
        p.space_after = Pt(gap)
        r = p.add_run()
        set_run(r, txt, size - lvl * 2, color or (DARK if bold else RGBColor(0x22, 0x2B, 0x38)), bold=bold)
    return tb


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


# ============ SLIDE 1 — TITLE ============
s = slide()
rect(s, 0, 0, SW, SH, DARK)
rect(s, 0, Inches(4.9), SW, Inches(0.06), ACCENT)
tb = textbox(s, Inches(0.8), Inches(1.9), SW - Inches(1.6), Inches(2.6))
tf = tb.text_frame
p = tf.paragraphs[0]
set_run(p.add_run(), 'Real-time Bilingual Meeting Transcription', 40, WHITE, bold=True)
p2 = tf.add_paragraph()
p2.space_before = Pt(6)
set_run(p2.add_run(), 'with Speaker Diarization', 40, WHITE, bold=True)
p3 = tf.add_paragraph()
p3.space_before = Pt(18)
set_run(p3.add_run(), 'Offline Indonesian-English code-switching transcription on consumer hardware', 18, RGBColor(0x9F, 0xC5, 0xE8), italic=True)
tb2 = textbox(s, Inches(0.8), Inches(5.3), SW - Inches(1.6), Inches(1.6))
tf2 = tb2.text_frame
p = tf2.paragraphs[0]
set_run(p.add_run(), 'Winko (2802388535)   |   Hans Marvel Lesmana (2802392715)   |   Farrel Putra Imanuel The (2802391883)', 15, WHITE)
p = tf2.add_paragraph()
set_run(p.add_run(), 'Jessen Lowira (2802394336)   |   Gilbert Arya Utama (2802389323)', 15, WHITE)
p = tf2.add_paragraph()
p.space_before = Pt(10)
set_run(p.add_run(), 'Speech Recognition - BINUS University', 13, RGBColor(0x8A, 0x97, 0xAD))
notes(s, 'Selamat pagi Pak. Project kami: sistem transkripsi meeting real-time untuk percakapan campuran Indonesia-Inggris, lengkap dengan identifikasi pembicara, offline di laptop consumer. 15-20 detik, jangan lama-lama.')

# ============ SLIDE 2 — PROBLEM ============
s = slide()
title_bar(s, 'The Problem: Code-Switched Meetings')
bullets(s, [
    ('Online lectures & meetings in Indonesia constantly mix Indonesian and English', 0, True, None),
    ('Existing tools fall short:', 0, False, None),
    ('Cloud captioning: data leaves the machine, per-minute cost, needs stable internet', 1, False, None),
    ('Weak on Indonesian + code-switching; no speaker attribution', 1, False, None),
    ('', 0, False, None),
    ('Our question:', 0, True, ACCENT),
    ('Can we transcribe in real time, accurately, with speaker labels - fully offline on student hardware?', 1, True, DARK),
], size=20)
notes(s, 'Konteks: kuliah/meeting di Indonesia campur dua bahasa. Caption bawaan Zoom sering salah di bahasa Indonesia, cloud-based (data keluar, berbayar), tidak tahu siapa bicara. Pertanyaan kami: bisakah real-time, akurat, ada speaker label, offline di hardware mahasiswa?')

# ============ SLIDE 3 — SYSTEM OVERVIEW ============
s = slide()
title_bar(s, 'System Overview: Three Specialists, Not One Giant Model')
stages = [
    ('Audio Capture', 'mic / system / per-app', GREY),
    ('VAD (Silero)', 'speech vs silence + endpointing', ACCENT),
    ('Whisper large-v3-turbo', 'streaming wrapper, partial -> final', DARK),
    ('ECAPA-TDNN', 'voice fingerprint clustering', ACCENT),
    ('Browser UI', 'live transcript per speaker', GREY),
]
y = Inches(2.2)
bw, bh = Inches(2.15), Inches(1.5)
gapx = Inches(0.42)
x = Inches(0.5)
for i, (t, sub, c) in enumerate(stages):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, bw, bh)
    box.fill.solid()
    box.fill.fore_color.rgb = c
    box.line.fill.background()
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    set_run(tf.paragraphs[0].add_run(), t, 14, WHITE, bold=True)
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    set_run(p2.add_run(), sub, 10.5, RGBColor(0xD5, 0xDD, 0xEA))
    if i < len(stages) - 1:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + bw + Inches(0.02), y + Inches(0.55), gapx - Inches(0.04), Inches(0.4))
        ar.fill.solid()
        ar.fill.fore_color.rgb = ACCENT
        ar.line.fill.background()
        ar.shadow.inherit = False
    x += bw + gapx
bullets(s, [
    ('Each stage independently evaluated and optimized - numbers in the evaluation section', 0, False, GREY),
    ('Audio internally: mono float32 @ 16 kHz', 0, False, GREY),
], y=Inches(4.6), size=15)
notes(s, 'Bukan satu model raksasa, tapi pipeline tiga spesialis. VAD menyaring suara dan endpointing, Whisper ubah jadi teks (kami buat streaming), ECAPA-TDNN sidik jari suara untuk label speaker. Kalau ditanya kenapa pipeline: tidak ada model end-to-end yang kuat untuk code-switching + diarization sekaligus; pipeline membuat tiap komponen bisa dievaluasi terpisah.')

# ============ SLIDE 4 — WHISPER ARCHITECTURE ============
s = slide()
title_bar(s, 'Inside Whisper: Encoder-Decoder Transformer')
bullets(s, [
    ('Audio (30 s window @ 16 kHz) -> log-Mel spectrogram (128 mel bins): "sound as an image"', 0, False, None),
    ('Conv stem downsamples to 1,500 frames x 1,280 dims', 0, False, None),
    ('ENCODER - 32 bidirectional self-attention layers', 0, True, ACCENT),
    ('Understands the audio: phonemes, intonation, context', 1, False, None),
    ('Runs ONCE per window', 1, True, GREEN),
    ('DECODER - autoregressive, generates text token by token', 0, True, ACCENT),
    ('Each token attends to previous tokens + encoder output (cross-attention)', 1, False, None),
    ('Runs once PER TOKEN - 100-300x per window', 1, True, RED),
], size=18, h=Inches(4.2))
box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(5.55), SW - Inches(1.2), Inches(1.35))
box.fill.solid()
box.fill.fore_color.rgb = LIGHT
box.line.color.rgb = ACCENT
box.shadow.inherit = False
tf = box.text_frame
tf.word_wrap = True
tf.margin_left = Inches(0.2)
tf.margin_top = Inches(0.1)
set_run(tf.paragraphs[0].add_run(), 'Key insight: the decoder is the speed bottleneck, not the encoder.', 17, DARK, bold=True)
p = tf.add_paragraph()
set_run(p.add_run(), 'Encoder = expensive understanding but runs 1x. Decoder = cheaper per step but runs hundreds of times. This fact drives our model choice.', 14, GREY)
notes(s, 'SLIDE PALING RAWAN - kuasai. Whisper encoder-decoder transformer. Audio jadi log-Mel spectrogram 128 bins. Encoder 32 layer bidirectional memahami audio, jalan SEKALI per window. Decoder autoregressive token per token, jalan RATUSAN KALI. Kunci: bottleneck kecepatan itu decoder, bukan encoder. Fakta ini dasar keputusan slide berikutnya.')

# ============ SLIDE 5 — WHY TURBO ============
s = slide()
title_bar(s, 'Why large-v3-turbo: Pruning + Our Own Benchmark')
bullets(s, [
    ('OpenAI pruned the decoder 32 -> 4 layers, then fine-tuned 2 epochs (NOT distillation)', 0, False, None),
    ('Encoder untouched; parameters 1,550M -> 809M; ~8x less work per token - exactly where the bottleneck is', 0, False, None),
], y=Inches(1.2), h=Inches(1.7), size=15)
rows, cols = 6, 3
tbl_shape = s.shapes.add_table(rows, cols, Inches(0.6), Inches(3.1), Inches(7.6), Inches(3.4))
tbl = tbl_shape.table
tbl.columns[0].width = Inches(2.5)
tbl.columns[1].width = Inches(2.6)
tbl.columns[2].width = Inches(2.5)
hdr = ['Model', 'WER (FLEURS Indonesian)', 'Verdict']
data = [
    ('tiny / base', '37-44%', 'unusable'),
    ('small', '17.4%', 'too error-prone'),
    ('medium', '10.9%', 'decent'),
    ('large-v3-turbo', '10.2% @ RTF 0.046', 'best accuracy AND fastest'),
    ('(large-v3)', 'similar accuracy', 'too heavy for real-time on 4 GB GPU'),
]
for ci, h in enumerate(hdr):
    c = tbl.cell(0, ci)
    c.text = h
    for pr_ in c.text_frame.paragraphs:
        for r in pr_.runs:
            r.font.bold = True
            r.font.size = Pt(13)
            r.font.color.rgb = WHITE
    c.fill.solid()
    c.fill.fore_color.rgb = DARK
for ri, row in enumerate(data, start=1):
    for ci, val in enumerate(row):
        c = tbl.cell(ri, ci)
        c.text = val
        c.text_frame.word_wrap = True
        for pr_ in c.text_frame.paragraphs:
            for r in pr_.runs:
                r.font.size = Pt(12)
                if ri == 4:
                    r.font.bold = True
                    r.font.color.rgb = GREEN
tb = textbox(s, Inches(8.5), Inches(3.3), Inches(4.3), Inches(3.1))
tf = tb.text_frame
tf.word_wrap = True
set_run(tf.paragraphs[0].add_run(), 'Not their claim - our measurement.', 16, DARK, bold=True)
p = tf.add_paragraph()
p.space_before = Pt(8)
set_run(p.add_run(), 'We benchmarked every model size on FLEURS Indonesian. Turbo won on accuracy AND speed. Data-driven choice, not vibes.', 13.5, GREY)
notes(s, 'Turbo = decoder DIPANGKAS 32->4 lalu fine-tune 2 epoch. BUKAN distillation - jangan salah sebut. Parameter 1550M->809M. Kami benchmark sendiri: tiny/base 37-44% dicoret, small 17.4%, medium 10.9%, turbo 10.2% DAN tercepat. Kalau ditanya kenapa bukan large-v3: akurasi beda tipis tapi tidak real-time di GPU 4GB. Requirement kami real-time di hardware mahasiswa.')

# ============ SLIDE 6 — STREAMING ============
s = slide()
title_bar(s, 'Making a Non-Streaming Model Stream - Our Core Engineering')
bullets(s, [
    ('Whisper is NOT streaming-native - it needs complete audio windows', 0, True, RED),
    ('We turned it into a streaming system with three techniques:', 0, False, None),
    ('1.  Growing sliding window - re-transcribe utterance start to "now" every 1.4 s of new speech; early words never cut', 0, False, None),
    ('2.  Partial -> final workflow - live draft while speaking; one full-context final pass when VAD closes the utterance', 0, False, None),
    ('3.  Local agreement - stable prefix visually locked, only the unstable tail rewrites (no jumping text)', 0, False, None),
    ('', 0, False, None),
    ('Result: first partial text ~1.5 s after speech onset; final < 1 s after speech end', 0, True, GREEN),
], size=18)
notes(s, 'Kontribusi utama kami. Whisper bukan streaming - butuh window lengkap. Tiga teknik: sliding window membesar tiap 1.4 detik, partial->final (draft abu-abu lalu final pass konteks lengkap lebih akurat), local agreement supaya teks tidak lompat. Hasil: partial 1.5 detik setelah bicara, final < 1 detik setelah selesai.')

# ============ SLIDE 7 — CODE-SWITCHING ============
s = slide()
title_bar(s, 'Code-Switching: The Bilingual Priming Fix')
bullets(s, [
    ('Failure found: when the decoder commits to Indonesian, English words get phonetically respelled', 0, True, None),
    ('"basically" -> "basikali"     "database" -> "data base"', 1, False, RED),
    ('Fix: bilingual initial prompt instructs the decoder to keep English terms in English', 0, False, None),
    ('', 0, False, None),
    ('Measured (12 synthetic code-switched sentences):', 0, True, ACCENT),
    ('Pre-penalty config:  WER 15.3% -> 10.6%   (~31% relative reduction)', 1, True, GREEN),
    ('Shipping config:       WER 18.5% -> 16.0%   (~13.5% relative reduction)', 1, False, None),
    ('', 0, False, None),
    ('Documented trade-off: the repetition penalty costs some code-switch accuracy,', 0, False, GREY),
    ('but loop-free live transcripts matter more than pretty synthetic numbers', 0, True, GREY),
], size=17)
notes(s, 'Masalah: decoder commit ke Indonesia -> kata Inggris dieja fonetis (basically->basikali). Fix: initial prompt bilingual. Terukur: 15.3->10.6% pre-penalty, 18.5->16.0% shipping. JUJUR soal trade-off: repetition penalty yang kami butuhkan untuk stop looping di meeting nyata mengorbankan sedikit akurasi code-switching. Kami keep karena transkrip looping tidak terbaca sama sekali. Kalau dosen gali: itu keputusan sadar, ada datanya, menunjukkan engineering maturity.')

# ============ SLIDE 8 — DIARIZATION ============
s = slide()
title_bar(s, 'Who Spoke: ECAPA-TDNN Voice Fingerprints + Online Clustering')
bullets(s, [
    ('Each finished utterance -> 192-dim speaker embedding ("voice fingerprint")', 0, False, None),
    ('Cosine similarity to per-speaker centroids; joins if >= 0.62, else candidate new speaker', 0, False, None),
    ('', 0, False, None),
    ('Three real problems we engineered away:', 0, True, ACCENT),
    ('Phantom speakers - noise/overlap spawned dozens of false clusters', 1, False, None),
    ('-> a new speaker requires two independent sightings', 1, True, GREEN),
    ('Same speaker, different tone -> split clusters (also reported by user U3)', 1, False, None),
    ('-> multi-centroid: up to 6 exemplars per speaker', 1, True, GREEN),
    ('Jumping labels -> momentum-updated centroids keep labels stable', 1, False, None),
    ('', 0, False, None),
    ('Why not pyannote: offline-designed (unstable labels in streaming) + gated model download', 0, False, GREY),
], size=16, gap=5)
notes(s, 'ECAPA-TDNN: suara -> vector 192 dimensi, sidik jari. Cosine similarity >= 0.62 = orang sama. Tiga masalah nyata: phantom speaker (fix: 2 sighting independen), same-speaker-different-tone (fix: multi-centroid 6 exemplar - dikeluhkan user U3, kami sudah anticipate), label lompat (fix: momentum centroid). Kenapa bukan pyannote: offline-designed, label tidak stabil di streaming, model gated.')

# ============ SLIDE 9 — DEPLOYMENT ============
s = slide()
title_bar(s, 'Deployment Reality: Student Hardware, Not a Server')
bullets(s, [
    ('Target machine: GTX 1650 Ti - 4 GB VRAM (a common student laptop GPU)', 0, True, None),
    ('int8_float16 quantization: most compute in 8-bit integers', 0, False, None),
    ('4x memory reduction + tensor-core acceleration', 1, False, None),
    ('Why accuracy survives: rounding errors almost never change the winning token', 1, False, None),
    ('', 0, False, None),
    ('Measured footprint: only 2.1 GB of 8 GB VRAM on the dev machine (RTX 4070)', 0, True, GREEN),
    ('Audio capture: WASAPI loopback (digital, no room noise), mic, or per-app', 0, False, None),
    ('Fully offline - no audio ever leaves the machine', 0, True, ACCENT),
], size=18)
notes(s, 'Target: GTX 1650 Ti 4GB VRAM laptop mahasiswa. int8_float16: 4x lebih hemat memori, tensor core. Kenapa akurasi tidak jatuh: pembulatan kecil hampir tidak pernah mengubah token pemenang. Footprint cuma 2.1GB dari 8GB. Capture via WASAPI loopback digital tanpa noise ruangan. Fully offline - data tidak keluar mesin.')

# ============ SLIDE 10 — EVALUATION ============
s = slide()
title_bar(s, 'Evaluation: Measured, Not Claimed')
rows, cols = 7, 3
tbl_shape = s.shapes.add_table(rows, cols, Inches(0.6), Inches(1.4), Inches(11.9), Inches(5.2))
tbl = tbl_shape.table
tbl.columns[0].width = Inches(3.4)
tbl.columns[1].width = Inches(4.4)
tbl.columns[2].width = Inches(4.1)
hdr = ['Metric', 'Result', 'Note']
data = [
    ('WER - FLEURS Indonesian', '10.2%  (large-v3-turbo)', 'Indonesian harder than English at every model size'),
    ('Speed', 'RTF 0.046 - 22x faster than real time', 'RTX 4070, fp16, beam-3'),
    ('Latency', 'partial ~1.5 s after speech onset; final < 1 s after speech end', 'acceptable for live captions'),
    ('Noise robustness', 'graceful to 10 dB SNR; 30.6% WER at 0 dB', 'no denoising front-end yet'),
    ('Overlapping speech', '85.3% WER - dominant failure mode', 'needs speech separation (future work)'),
    ('Speaker attribution', '3/3 boundaries detected, 0 false positives', 'boundary error 0.03-0.9 s'),
]
for ci, h in enumerate(hdr):
    c = tbl.cell(0, ci)
    c.text = h
    for pr_ in c.text_frame.paragraphs:
        for r in pr_.runs:
            r.font.bold = True
            r.font.size = Pt(14)
            r.font.color.rgb = WHITE
    c.fill.solid()
    c.fill.fore_color.rgb = DARK
for ri, row in enumerate(data, start=1):
    for ci, val in enumerate(row):
        c = tbl.cell(ri, ci)
        c.text = val
        c.text_frame.word_wrap = True
        for pr_ in c.text_frame.paragraphs:
            for r in pr_.runs:
                r.font.size = Pt(12)
                if ri == 5:
                    r.font.color.rgb = RED
notes(s, 'Semua terukur. WER 10.2% FLEURS Indonesia, RTF 0.046 = 22x real-time. Latency partial 1.5 detik, final < 1 detik. Noise graceful sampai 10dB, 0dB naik ke 30.6%. KELEMAHAN TERBESAR: overlap 85.3% WER - sebutkan SENDIRI sebelum dosen menemukannya, rebut narasinya: itu future work speech separation. Speaker attribution 3/3 terdeteksi tanpa false positive.')

# ============ SLIDE 11 — USER TESTING ============
s = slide()
title_bar(s, 'User Testing: 8 Real Students Tried It')
tb = textbox(s, Inches(0.6), Inches(1.7), Inches(4.3), Inches(3.4))
tf = tb.text_frame
set_run(tf.paragraphs[0].add_run(), '4.17 / 5', 54, ACCENT, bold=True)
p = tf.add_paragraph()
set_run(p.add_run(), 'overall mean across 11 Likert items', 15, GREY)
p = tf.add_paragraph()
p.space_before = Pt(14)
set_run(p.add_run(), '4.50 - usefulness (highest)', 16, GREEN, bold=True)
p = tf.add_paragraph()
set_run(p.add_run(), '3.88 - accuracy (lowest)', 14, RED)
p = tf.add_paragraph()
set_run(p.add_run(), 'consistent with the technical WER: users and measurements agree', 12, GREY)
bullets(s, [
    ('8 valid student participants (1 non-student response excluded)', 0, False, None),
    ('Praised: ease of use, word-for-word capture of meetings', 0, False, None),
    ('Accuracy rated lowest - honest evaluation, not marketing', 0, True, ACCENT),
    ('2 users independently asked for meeting summarization -> future work', 0, False, None),
    ('1 user hit the same-speaker-different-tone issue we had already documented', 0, False, None),
], x=Inches(5.2), y=Inches(1.7), w=Inches(7.6), size=16)
notes(s, 'Delapan mahasiswa target nyata, satu respon non-mahasiswa di-exclude. Mean 4.17/5. Usefulness tertinggi 4.50. Accuracy TERENDAH 3.88 - dan itu KONSISTEN dengan WER teknis: user dan measurement sepakat, evaluasi kami jujur. Dua user independen minta summarizer -> future work. Satu user menemukan masalah same-speaker-different-tone yang sudah kami dokumentasikan.')

# ============ SLIDE 12 — LIMITATIONS ============
s = slide()
title_bar(s, 'Limitations - We Know Them Before You Ask')
bullets(s, [
    ('Overlapping speech is the dominant failure mode (85.3% WER) - needs upstream speech separation (e.g. ConvTasNet)', 0, False, None),
    ('~10% residual transcription error on clean speech - accuracy is users\' lowest rating', 0, False, None),
    ('Hallucination on heavy noise is mitigated (VAD + repetition penalty), not eliminated', 0, False, None),
    ('Speaker attribution drifts when one speaker changes tone drastically', 0, False, None),
    ('1-2 s latency is inherent to windowed streaming - not zero-latency like native RNN-T', 0, False, None),
    ('Benchmarks used read speech + synthetic code-switching, not spontaneous meetings (stated openly in the report)', 0, False, None),
], size=17, gap=10)
notes(s, 'PENTING: sebutkan limitasi duluan. Kelompok yang dibantai adalah yang overclaim. Dengan menyebutkan sendiri, dosen tidak punya amunisi gotcha - dan ini menunjukkan engineering maturity. Kalau dosen tetap gali, jawab dengan mitigation plan, bukan defensif.')

# ============ SLIDE 13 — CLOSING ============
s = slide()
rect(s, 0, 0, SW, SH, DARK)
rect(s, 0, Inches(2.1), SW, Inches(0.05), ACCENT)
tb = textbox(s, Inches(0.8), Inches(0.9), SW - Inches(1.6), Inches(1.1))
set_run(tb.text_frame.paragraphs[0].add_run(), 'Summary', 34, WHITE, bold=True)
tb = textbox(s, Inches(0.8), Inches(2.5), SW - Inches(1.6), Inches(3.4))
tf = tb.text_frame
items = [
    'Real-time bilingual transcription + speaker diarization, fully offline on consumer hardware',
    'Streaming engineered on top of a non-streaming model - partial-to-final, stable text',
    'Every design choice backed by measurements: model sweep, WER, RTF, latency, user testing',
    'Future work: meeting summarization (requested by users), speech separation for overlap',
]
first = True
for it in items:
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    first = False
    p.space_after = Pt(12)
    set_run(p.add_run(), '-  ' + it, 17, RGBColor(0xD8, 0xE2, 0xF0))
tb = textbox(s, Inches(0.8), Inches(6.2), SW - Inches(1.6), Inches(1.0))
set_run(tb.text_frame.paragraphs[0].add_run(), 'Thank you - questions welcome.', 22, WHITE, bold=True)
notes(s, 'Penutup 30 detik: transkripsi real-time code-switching Indonesia-Inggris offline di hardware consumer, streaming di atas model non-streaming, semua keputusan berbasis pengukuran, future work jelas. Terima kasih - siap menjawab.')

prs.save('docs/Presentation_AOL_SR.pptx')
print('PPTX tersimpan:', len(prs.slides._sldIdLst), 'slides')
