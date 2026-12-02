"""Speaker-change detection inside continuous speech.

The VAD segments audio at silence - but in real conversation the next speaker
often starts within a fraction of a second, so one VAD utterance can contain
several speakers. A single embedding over such an utterance is a voice blend
that matches nobody well (one root cause of phantom speakers and wrong
labels).

This module analyzes a long utterance as a sequence of overlapping embedding
windows and looks for the characteristic similarity dip of a speaker change.
Consecutive windows overlap 75%, so same-speaker window pairs are very
similar (cosine ~0.8+); a change point contaminates adjacent windows with
two voices and the similarity drops sharply.

Pure numpy/logic - no GPU work here, so it is cheap and unit-testable.
"""

from __future__ import annotations

import numpy as np

WINDOW_SECONDS = 2.0
HOP_SECONDS = 0.5
# thresholds depend on how much audio the compared pair shares, because
# embedding similarity is content-dependent as well as voice-dependent.
# Measured on FLEURS readers (scripts/_calib_distrib.py):
#   overlapping same-voice pairs (75% shared):  0.77-0.97
#   true speaker changes in overlapping pairs:  0.09-0.25
#   same voice, completely different content:   0.47-0.67
#   different voices, different content:        0.11-0.29
# hence: pairs sharing >=50% audio dip meaningfully below 0.5, while
# bridged pairs (across a silence gap, little/no shared audio) need 0.33 -
# same-voice different-content bottoms out ~0.47, well above it.
DIP_THRESHOLD_OVERLAP = 0.5
DIP_THRESHOLD_BRIDGED = 0.33
# a change smeared across adjacent window pairs counts as one event
MERGE_GAP_WINDOWS = 2
# subsegments shorter than this are merged into their neighbor - they carry
# too little voice for a reliable embedding anyway
MIN_SUBSEGMENT_SECONDS = 1.0


def sliding_windows(n_samples: int, rate: int = 16000,
                    win: float = WINDOW_SECONDS,
                    hop: float = HOP_SECONDS) -> list[tuple[int, int]]:
    """(start, end) sample offsets covering [0, n_samples) with overlap."""
    w, h = int(win * rate), int(hop * rate)
    if n_samples < w:
        return [(0, n_samples)]
    out = []
    pos = 0
    while pos + w <= n_samples:
        out.append((pos, pos + w))
        pos += h
    # cover the tail with a final full window anchored at the end
    if out and out[-1][1] < n_samples and n_samples - w > out[-1][0]:
        out.append((n_samples - w, n_samples))
    return out or [(0, n_samples)]


def detect_change_points(embeddings: list[np.ndarray | None],
                         win: float = WINDOW_SECONDS,
                         hop: float = HOP_SECONDS,
                         dip_threshold: float | None = None) -> list[float]:
    """Return estimated speaker-change times (seconds, relative to the
    utterance start) from sliding-window embeddings.

    embeddings[i] covers audio [i*hop, i*hop+win]; None entries are silent or
    unusable windows. Detection MUST bridge over them: embeddings of silence
    are numerical noise that correlate with nothing - including other silence
    - so naive consecutive-pair similarity produces false "changes" at every
    natural pause (calibration: same-voice audio dipped to 0.1 around pause
    windows, as deep as true speaker changes). Instead, similarity is computed
    between consecutive VALID windows in the compressed sequence, so voice is
    compared against voice across the gap.
    """
    valid = [(i, e) for i, e in enumerate(embeddings) if e is not None]
    if len(valid) < 2:
        return []

    centers = [i * hop + win / 2 for i, _ in valid]

    # A continuous (no-pause) speaker change does NOT produce a deep dip in
    # adjacent-window similarity: consecutive windows share 75% of their
    # audio, so the comparison is dominated by identical content and the
    # voice contrast is diluted (measured: adjacent sims only sag to
    # 0.6-0.7 across a true change, while same-voice speech can itself sag
    # to 0.64 - no separation). The robust signal lives in LOW-OVERLAP
    # pairs 1-2s apart: same voice different content bottoms out ~0.43,
    # a true change plunges to 0.09-0.25 (scripts/_dbg_sims.py). We therefore
    # test every pair of valid windows up to compressed distance 3 and
    # threshold by how much audio the pair actually shares.
    def overlap_ratio(oi, oj):
        shared = win - (oj - oi) * hop
        return max(0.0, shared / win)

    # (midpoint_time, sim) for every pair that looks like a voice change
    evidence: list[tuple[float, float]] = []
    for ka in range(len(valid)):
        for dist in (1, 2, 3):
            kb = ka + dist
            if kb >= len(valid):
                break
            ia, ib = valid[ka][0], valid[kb][0]
            ov = overlap_ratio(ia, ib)
            # pairs sharing half their audio carry mostly identical content;
            # the voice signal there is the diluted adjacent-pair case and
            # needs the higher threshold to mean anything
            thr = DIP_THRESHOLD_OVERLAP if ov >= 0.5 else DIP_THRESHOLD_BRIDGED
            sim = float(np.dot(valid[ka][1], valid[kb][1]))
            if sim < thr:
                mid = (centers[ka] + centers[kb]) / 2
                evidence.append((mid, sim))
    if not evidence:
        return []

    # cluster evidence points belonging to the same physical change - one
    # transition generates several low-sim pairs whose midpoints spread
    # across ~1.5s (the window length smear)
    evidence.sort()
    groups: list[list[tuple[float, float]]] = [[evidence[0]]]
    for pt in evidence[1:]:
        if pt[0] - groups[-1][-1][0] <= 1.75:
            groups[-1].append(pt)
        else:
            groups.append([pt])

    # one boundary per cluster, at the midpoint of the deepest pair
    return [min(g, key=lambda pt: pt[1])[0] for g in groups]


def split_words_by_boundaries(words: list[tuple[str, float, float]],
                              boundaries: list[float]) -> list[list]:
    """Assign words to subsegments by midpoint time. Returns one word list
    per subsegment (len(boundaries)+1 parts)."""
    parts: list[list] = [[] for _ in range(len(boundaries) + 1)]
    for w in words:
        mid = (w[1] + w[2]) / 2
        idx = 0
        for b in boundaries:
            if mid >= b:
                idx += 1
            else:
                break
        parts[idx].append(w)
    return parts


def merge_short_subsegments(times: list[tuple[float, float]],
                            min_seconds: float = MIN_SUBSEGMENT_SECONDS
                            ) -> list[tuple[float, float]]:
    """Merge subsegments shorter than min_seconds into the longer neighbor."""
    if len(times) <= 1:
        return times
    times = list(times)
    changed = True
    while changed and len(times) > 1:
        changed = False
        for i, (s, e) in enumerate(times):
            if e - s < min_seconds:
                if i == 0:
                    times[1] = (s, times[1][1])
                elif i == len(times) - 1:
                    times[i - 1] = (times[i - 1][0], e)
                else:
                    left_len = times[i - 1][1] - times[i - 1][0]
                    right_len = times[i + 1][1] - times[i + 1][0]
                    if left_len >= right_len:
                        times[i - 1] = (times[i - 1][0], e)
                    else:
                        times[i + 1] = (s, times[i + 1][1])
                del times[i]
                changed = True
                break
    return times
