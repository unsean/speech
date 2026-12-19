"""Session state: transcript store + speaker registry.

Thread-safe; mutated from the inference worker thread and read from the
asyncio web layer.
"""

from __future__ import annotations

import threading
import time


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.segments: list[dict] = []          # final segments, chronological
        self.partials: dict[int, dict] = {}     # segment_id -> live partial
        self.speaker_names: dict[str, str] = {}  # SPEAKER_00 -> "Lecturer"
        # merge aliases: source label -> target label. Finals already in
        # flight when a merge happens can still come out carrying the merged
        # source label (their speaker fallback is read before the merge
        # rewrites history) - resolving at insertion keeps them from
        # resurrecting the merged-away speaker in the transcript and export
        self._label_aliases: dict[str, str] = {}
        # deleted speakers: user removed them from the transcript, so finals
        # still in flight for those voices must be dropped rather than
        # re-adding a speaker the user just chose to erase
        self._deleted_labels: set[str] = set()
        self.last_speaker_by_channel: dict[str, str] = {}
        self.started_at: float | None = None
        self.metrics: dict = {
            "inference_ms": [], "finalization_latency_ms": [], "rtf": [],
        }

    def start(self) -> None:
        with self.lock:
            self.segments.clear()
            self.partials.clear()
            self.last_speaker_by_channel.clear()
            # cluster labels (SPEAKER_XX) are per-session ephemera: numbering
            # restarts every session, so a name given to last session's
            # SPEAKER_00 would otherwise mislabel whoever gets the label next
            self.speaker_names.clear()
            self._label_aliases.clear()
            self._deleted_labels.clear()
            self.metrics = {k: [] for k in self.metrics}
            self.started_at = time.time()

    # ------------------------------------------------------------ speakers

    def display_name(self, label: str) -> str:
        return self.speaker_names.get(label, label)

    def rename_speaker(self, label: str, name: str) -> None:
        with self.lock:
            if name.strip():
                self.speaker_names[label] = name.strip()
            else:
                self.speaker_names.pop(label, None)

    def _resolve_label(self, label: str | None) -> str | None:
        """Follow merge-alias chains (A->B, B->C means A is really C)."""
        seen = set()
        while label in self._label_aliases and label not in seen:
            seen.add(label)
            label = self._label_aliases[label]
        return label

    def merge_speakers(self, source_label: str, target_label: str) -> str:
        """Reassign all transcript segments from source_label to target_label."""
        with self.lock:
            target_display = self.speaker_names.get(target_label, target_label)
            for seg in self.segments:
                if seg.get("speaker_label") == source_label:
                    seg["speaker_label"] = target_label
                    seg["speaker_display"] = target_display
            for ch, spk in list(self.last_speaker_by_channel.items()):
                if spk == source_label:
                    self.last_speaker_by_channel[ch] = target_label
            self._label_aliases[source_label] = target_label
            self.speaker_names.pop(source_label, None)
            return target_display

    def delete_speaker(self, label: str) -> int:
        """Remove a speaker's transcript rows and forget the label. Returns
        the number of transcript rows removed. Finals still in flight for
        this voice are dropped on arrival (see add_final) instead of
        resurrecting a speaker the user just erased."""
        with self.lock:
            removed = sum(1 for s in self.segments
                          if s.get("speaker_label") == label)
            self.segments = [s for s in self.segments
                             if s.get("speaker_label") != label]
            self.speaker_names.pop(label, None)
            self._deleted_labels.add(label)
            for ch, spk in list(self.last_speaker_by_channel.items()):
                if spk == label:
                    del self.last_speaker_by_channel[ch]
            return removed

    def remember_speaker(self, channel: str, label: str) -> None:
        with self.lock:
            self.last_speaker_by_channel[channel] = self._resolve_label(label)

    def clear_last_speakers(self) -> None:
        with self.lock:
            self.last_speaker_by_channel.clear()

    def last_speaker(self, channel: str) -> str | None:
        with self.lock:
            return self._resolve_label(self.last_speaker_by_channel.get(channel))

    # ------------------------------------------------------------ transcript

    def update_partial(self, channel: str, segment_id: int, data: dict) -> None:
        # keyed by channel+id: both channels number segments from 1, so a
        # bare segment_id key would let mic and loopback partials overwrite
        # each other
        with self.lock:
            self.partials[f"{channel}:{segment_id}"] = data

    def drop_partial(self, channel: str, segment_id: int) -> None:
        with self.lock:
            self.partials.pop(f"{channel}:{segment_id}", None)

    def add_final(self, channel: str, segment_id: int, record: dict) -> bool:
        """Append a final record. Returns False when the record was dropped
        because its speaker was deleted mid-capture - the caller must then
        retract the partial instead of broadcasting the final."""
        with self.lock:
            # a final already in flight when its speaker was merged away
            # still carries the old label - rewrite it instead of letting
            # the merged speaker reappear in the transcript and export
            resolved = self._resolve_label(record.get("speaker_label"))
            if resolved and resolved != record.get("speaker_label"):
                record["speaker_label"] = resolved
                record["speaker_display"] = self.speaker_names.get(resolved, resolved)
            self.partials.pop(f"{channel}:{segment_id}", None)
            if record.get("speaker_label") in self._deleted_labels:
                return False
            self.segments.append(record)
            for key in ("inference_ms", "finalization_latency_ms"):
                if key in record and isinstance(record[key], (int, float)):
                    self.metrics[key].append(record[key])
            if "rtf" in record and isinstance(record["rtf"], (int, float)):
                self.metrics["rtf"].append(record["rtf"])
            return True

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "segments": list(self.segments),
                "partials": dict(self.partials),
                "speaker_names": dict(self.speaker_names),
                "started_at": self.started_at,
            }

    def latency_summary(self) -> dict:
        with self.lock:
            out = {}
            for key, vals in self.metrics.items():
                if vals:
                    out[key] = {
                        "mean": round(sum(vals) / len(vals), 1),
                        "max": round(max(vals), 1),
                        "count": len(vals),
                    }
            return out

    # -------------------------------------------------------------- export

    def export_txt(self) -> str:
        with self.lock:
            lines = []
            # completion order can deviate from speech order when channels
            # overlap - the exported transcript must follow the timeline
            for seg in sorted(self.segments,
                              key=lambda s: s.get("wallclock_start", 0.0)):
                ts = time.strftime("%H:%M:%S", time.localtime(seg["wallclock_start"]))
                # resolve the CURRENT display name so renames apply retroactively
                name = self.speaker_names.get(seg["speaker_label"],
                                              seg["speaker_display"])
                lines.append(f"[{ts}] {name}: {seg['text']}")
            return "\n".join(lines) + ("\n" if lines else "")

    # -------------------------------------------------------------- backup

    def save_backup(self, path) -> int:
        """Persist finals + speaker names so a backend restart does not lose
        a transcript nobody exported yet. Returns the segment count."""
        import json
        import os

        def plain(o):
            # numpy scalars from the inference path are not JSON-native
            return o.item() if hasattr(o, "item") else str(o)

        with self.lock:
            data = {"saved_at": time.time(),
                    "started_at": self.started_at,
                    "segments": list(self.segments),
                    "speaker_names": dict(self.speaker_names)}
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, default=plain)
        os.replace(tmp, path)
        return len(data["segments"])

    def restore_backup(self, path) -> int:
        """Load a backup written by save_backup and delete it (one-shot: a
        later ordinary launch must not resurrect an old meeting). Returns the
        number of restored segments."""
        import json
        import os

        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return 0
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
        segments = [s for s in data.get("segments") or []
                    if isinstance(s, dict) and "wallclock_start" in s
                    and "speaker_label" in s and isinstance(s.get("text"), str)]
        for s in segments:
            s.setdefault("speaker_display", s["speaker_label"])
        names = {str(k): str(v) for k, v in (data.get("speaker_names") or {}).items()}
        with self.lock:
            self.segments = segments
            self.speaker_names = names
            self.started_at = data.get("started_at")
        return len(segments)

    def known_labels(self) -> set[str]:
        """Every speaker label the transcript or rename table refers to."""
        with self.lock:
            labels = {s.get("speaker_label") for s in self.segments}
            labels.update(self.speaker_names)
        labels.discard(None)
        return labels
