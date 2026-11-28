"""
rr_features.py
Causal RR-interval feature extractor (zero future lookahead, zero extra latency).
Features per beat i (strictly using R-peaks <= i in the same record):
  0. rr_prev_norm:   (clip(rr_prev, 0.2, 2.5) - 0.80) / 0.25
  1. prematurity:    clip(rr_prev / mean(past K RR intervals), 0.25, 2.5) - 1.0
  2. rr_ratio_prev2: clip(rr_prev / rr_prev2, 0.25, 2.5) - 1.0

Defaults for initial beats of a record where history is unavailable:
  - Beat 0: rr_prev = 0.80 s (norm=0.0), prematurity = 1.0 (centered=0.0), ratio = 1.0 (centered=0.0)
  - Beat 1: rr_prev computed; prematurity = 1.0 (0.0), ratio = 1.0 (0.0)
  - Beat >= 2: uses up to K=8 preceding RR intervals [max(0, j-1-K) : j-1] (strictly causal).
"""
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np

RR_FEATURE_NAMES = ["rr_prev_norm", "prematurity_centered", "rr_ratio_prev2_centered"]
DEFAULT_RR_SEC = 0.80
RR_SCALE_SEC = 0.25
RR_CLIP = (0.20, 2.50)
RATIO_CLIP = (0.25, 2.50)


def _encode_rr_triple(rr_prev: float, mean_past_rr: Optional[float], rr_prev2: Optional[float]) -> Tuple[float, float, float]:
    rr_c = float(np.clip(rr_prev, RR_CLIP[0], RR_CLIP[1]))
    f0 = (rr_c - DEFAULT_RR_SEC) / RR_SCALE_SEC

    if mean_past_rr is not None and mean_past_rr > 1e-6:
        prem = float(np.clip(rr_c / mean_past_rr, RATIO_CLIP[0], RATIO_CLIP[1])) - 1.0
    else:
        prem = 0.0

    if rr_prev2 is not None and rr_prev2 > 1e-6:
        ratio2 = float(np.clip(rr_c / rr_prev2, RATIO_CLIP[0], RATIO_CLIP[1])) - 1.0
    else:
        ratio2 = 0.0

    return f0, prem, ratio2


def compute_causal_rr_features(
    record_ids: np.ndarray,
    beat_indices: np.ndarray,
    fs: float = 360.0,
    history_k: int = 8,
) -> np.ndarray:
    """
    Compute causal RR features of shape (N, 3) float32 for an array of beats
    grouped by record_id and ordered by beat_indices (sample positions).
    """
    n = len(beat_indices)
    feats = np.zeros((n, 3), dtype=np.float32)

    for rec_id in np.unique(record_ids):
        idx = np.where(record_ids == rec_id)[0]
        order = idx[np.argsort(beat_indices[idx])]
        pos = beat_indices[order].astype(np.float64)

        past_rrs: Deque[float] = deque(maxlen=history_k)
        prev_rr: Optional[float] = None

        for j in range(len(order)):
            if j == 0:
                feats[order[j]] = (0.0, 0.0, 0.0)
                continue

            cur_rr = float(pos[j] - pos[j - 1]) / fs
            cur_rr_clipped = float(np.clip(cur_rr, RR_CLIP[0], RR_CLIP[1]))
            mean_past = float(np.mean(past_rrs)) if len(past_rrs) > 0 else None

            feats[order[j]] = _encode_rr_triple(cur_rr_clipped, mean_past, prev_rr)

            past_rrs.append(cur_rr_clipped)
            prev_rr = cur_rr_clipped

    return feats


class StreamingRRTracker:
    """Stateful single-record causal RR tracker for online streaming (Phase C/E)."""

    def __init__(self, fs: float = 360.0, history_k: int = 8):
        self.fs = float(fs)
        self.history_k = int(history_k)
        self._last_r_pos: Optional[int] = None
        self._prev_rr: Optional[float] = None
        self._past_rrs: Deque[float] = deque(maxlen=self.history_k)

    def reset(self) -> None:
        self._last_r_pos = None
        self._prev_rr = None
        self._past_rrs.clear()

    def update(self, r_pos: int) -> np.ndarray:
        r_pos = int(r_pos)
        if self._last_r_pos is None:
            self._last_r_pos = r_pos
            return np.zeros((3,), dtype=np.float32)

        cur_rr = float(r_pos - self._last_r_pos) / self.fs
        cur_rr_clipped = float(np.clip(cur_rr, RR_CLIP[0], RR_CLIP[1]))
        mean_past = float(np.mean(self._past_rrs)) if len(self._past_rrs) > 0 else None

        f = np.array(_encode_rr_triple(cur_rr_clipped, mean_past, self._prev_rr), dtype=np.float32)

        self._past_rrs.append(cur_rr_clipped)
        self._prev_rr = cur_rr_clipped
        self._last_r_pos = r_pos
        return f
