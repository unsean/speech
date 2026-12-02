"""Generate IEEE-style black-and-white figures for the technical report.

Outputs into docs/figures/:
  fig1_architecture.png  -- system architecture block diagram
  fig2_benchmark.png     -- model comparison WER bar chart
  fig3_conditions.png    -- noise/overlap condition degradation chart
"""
import json
import glob
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = 'docs/figures'
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8,
    'axes.edgecolor': 'black',
    'text.color': 'black',
    'axes.labelcolor': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black',
})

# ---------------------------------------------------------------- Figure 1
fig, ax = plt.subplots(figsize=(3.4, 4.4), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 13)
ax.axis('off')


def box(x, y, w, h, lines, fontsize=6.3, bold_first=False):
    r = Rectangle((x, y), w, h, facecolor='white', edgecolor='black', linewidth=0.8)
    ax.add_patch(r)
    if isinstance(lines, str):
        lines = [lines]
    cy = y + h / 2 + (len(lines) - 1) * 0.28
    for k, ln in enumerate(lines):
        ax.text(x + w / 2, cy - k * 0.56, ln, ha='center', va='center',
                fontsize=fontsize, fontweight='bold' if (k == 0 and bold_first) else 'normal')
    return (x, y, w, h)


def arrow(x1, y1, x2, y2, label=None, lx_off=0.15):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=7,
                        linewidth=0.8, color='black')
    ax.add_patch(a)
    if label:
        ax.text((x1 + x2) / 2 + lx_off, (y1 + y2) / 2, label, fontsize=5.3,
                ha='left', va='center', style='italic')


# sources
box(0.4, 11.4, 4.2, 1.2, ['Microphone', '(sounddevice)'])
box(5.4, 11.4, 4.2, 1.2, ['Meeting audio', '(WASAPI loopback)'])
ax.text(5.0, 10.95, 'resampled to mono 16 kHz, 100 ms blocks', fontsize=5.3,
        ha='center', style='italic')

# shared front end
box(2.0, 9.3, 6.0, 1.1, ['Adaptive noise gate', 'RMS floor tracking per channel'])
arrow(2.5, 11.4, 3.6, 10.4)
arrow(7.5, 11.4, 6.4, 10.4)

box(2.0, 7.9, 6.0, 1.0, ['Silero VAD', 'utterance start / end events'])
arrow(5.0, 9.3, 5.0, 8.9)

box(0.8, 5.9, 8.4, 1.5, ['Streaming transcription layer',
                         'growing-window retranscription, partials each ~1.2 s',
                         'faster-whisper large-v3-turbo, GPU'])
arrow(5.0, 7.9, 5.0, 7.4)

box(0.8, 3.6, 8.4, 1.7, ['Speaker analysis',
                         'ECAPA-TDNN embeddings, speaker-change detection',
                         'inside long utterances, boundary snap to energy valley'])
arrow(5.0, 5.9, 5.0, 5.3)

box(0.8, 1.9, 8.4, 1.2, ['Noise-resistant online speaker clustering',
                         'join / instant / confirm / fallback tiers, cap 10'])
arrow(5.0, 3.6, 5.0, 3.1)

box(2.0, 0.3, 6.0, 1.0, ['FastAPI + WebSocket', 'browser UI, partial and final bubbles'])
arrow(5.0, 1.9, 5.0, 1.3)

fig.tight_layout(pad=0.2)
fig.savefig(f'{OUT}/fig1_architecture.png', dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
bench_file = sorted(glob.glob('experiments/results/benchmark_*.json'))[-1]
bench = json.load(open(bench_file, encoding='utf-8'))
id_rows, en_rows = bench['id'], bench['en']

models, id_wer, en_wer = [], [], []
for ri, re_ in zip(id_rows, en_rows):
    name = ri.get('model', '')
    models.append(name.replace('large-v3-turbo', 'turbo').replace('large-v3', 'large'))
    id_wer.append(ri['mean_wer'] * 100)
    en_wer.append(re_['mean_wer'] * 100)

fig, ax = plt.subplots(figsize=(3.4, 2.2), dpi=300)
x = range(len(models))
w = 0.38
b1 = ax.bar([i - w / 2 for i in x], id_wer, w, label='Indonesian',
            facecolor='white', edgecolor='black', linewidth=0.8)
b2 = ax.bar([i + w / 2 for i in x], en_wer, w, label='English',
            facecolor='black', edgecolor='black', linewidth=0.8)
ax.set_xticks(list(x))
ax.set_xticklabels(models, fontsize=7)
ax.set_ylabel('WER (%)', fontsize=7.5)
ax.legend(fontsize=6.5, frameon=False)
for rect in list(b1) + list(b2):
    ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8,
            f'{rect.get_height():.0f}', ha='center', fontsize=5.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(labelsize=6.5)
fig.tight_layout(pad=0.2)
fig.savefig(f'{OUT}/fig2_benchmark.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
cond_file = sorted(glob.glob('experiments/results/conditions_id_large-v3-turbo_*.json'))[-1]
cond = json.load(open(cond_file, encoding='utf-8'))
crows = cond if isinstance(cond, list) else cond.get('results') or cond.get('conditions')
if crows is None and isinstance(cond, dict):
    crows = list(cond.values())[0]

labels, wers = [], []
label_map = {'clean': 'clean', 'snr20': 'SNR 20 dB', 'snr10': 'SNR 10 dB',
             'snr0': 'SNR 0 dB', 'overlap': 'overlap'}
for row in crows:
    key = str(row.get('condition', row.get('name', ''))).lower()
    norm = key.replace('baseline_', '').replace('noise_', '').replace('_2speakers', '').replace('db', '')
    labels.append(label_map.get(norm, key))
    wers.append(row.get('mean_wer', row.get('wer', 0)) * 100)

fig, ax = plt.subplots(figsize=(3.4, 2.2), dpi=300)
bars = ax.bar(range(len(labels)), wers, 0.55, facecolor='white',
              edgecolor='black', linewidth=0.8)
bars[-1].set_facecolor('black')  # overlap emphasized
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=6.3)
ax.set_ylabel('WER (%)', fontsize=7.5)
for rect in bars:
    ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.2,
            f'{rect.get_height():.1f}', ha='center', fontsize=5.8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(labelsize=6.5)
fig.tight_layout(pad=0.2)
fig.savefig(f'{OUT}/fig3_conditions.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)

print('figures written:', sorted(os.listdir(OUT)))
print('fig2 data:', list(zip(models, id_wer, en_wer)))
print('fig3 data:', list(zip(labels, wers)))
