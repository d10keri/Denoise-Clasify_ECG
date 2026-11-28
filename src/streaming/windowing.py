"""
windowing.py
Streaming beat windower with bounded rolling buffer and per-beat Z-score normalization.
"""
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional

import numpy as np

from src.streaming.detectors import RPeakEvent


@dataclass
class BeatWindow:
    r_pos: int
    detected_at: int
    emitted_at: int
    window: np.ndarray  # (before_r + after_r,) float32
    symbol: Optional[str] = None
    label_5class: Optional[int] = None


class StreamingWindower:
    """
    Buffers incoming filtered samples block-by-block, tracks pending R-peak events,
    and emits Z-score normalized windows as soon as `r_pos + after_r` samples are available.
    Matches src/data/segmentation.py boundary & Z-score rules exactly.
    """

    def __init__(
        self,
        before_r: int = 99,
        after_r: int = 161,
        zscore_eps: float = 1e-8,
        settle_samples: int = 0,
        max_lookback: int = 512,
    ):
        self.before_r = int(before_r)
        self.after_r = int(after_r)
        self.window_size = self.before_r + self.after_r
        self.zscore_eps = float(zscore_eps)
        self.settle_samples = int(settle_samples)
        self.max_lookback = int(max_lookback)

        self._buf = np.empty((0,), dtype=np.float64)
        self._buf_start = 0
        self._total_samples = 0
        self._pending: Deque[RPeakEvent] = deque()

    def reset(self) -> None:
        self._buf = np.empty((0,), dtype=np.float64)
        self._buf_start = 0
        self._total_samples = 0
        self._pending.clear()

    def push_block(
        self,
        filtered_block: np.ndarray,
        start_sample: int,
        new_events: List[RPeakEvent],
    ) -> List[BeatWindow]:
        if start_sample != self._total_samples:
            raise ValueError(
                f"Non-contiguous block: expected start_sample={self._total_samples}, got {start_sample}"
            )

        block = np.asarray(filtered_block, dtype=np.float64)
        if block.size > 0:
            self._buf = np.concatenate([self._buf, block])
            self._total_samples += block.size

        for ev in new_events:
            self._pending.append(ev)

        emitted: List[BeatWindow] = []
        still_pending: Deque[RPeakEvent] = deque()

        while self._pending:
            ev = self._pending.popleft()
            win_start = ev.r_pos - self.before_r
            win_end = ev.r_pos + self.after_r

            # Boundary & settling check
            if win_start < 0 or ev.r_pos < self.settle_samples:
                continue
            if win_start < self._buf_start:
                raise RuntimeError(
                    f"Buffer underflow for R-peak at {ev.r_pos}: "
                    f"need sample {win_start}, but buffer starts at {self._buf_start}. "
                    f"Increase max_lookback (currently {self.max_lookback})."
                )

            if win_end <= self._total_samples:
                rel_start = win_start - self._buf_start
                rel_end = win_end - self._buf_start
                raw_win = self._buf[rel_start:rel_end]

                mean = float(np.mean(raw_win))
                std = float(np.std(raw_win))
                norm_win = ((raw_win - mean) / (std + self.zscore_eps)).astype(np.float32)

                emitted.append(
                    BeatWindow(
                        r_pos=ev.r_pos,
                        detected_at=ev.detected_at,
                        emitted_at=win_end,
                        window=norm_win,
                        symbol=ev.symbol,
                        label_5class=ev.label_5class,
                    )
                )
            else:
                still_pending.append(ev)

        self._pending = still_pending
        self._prune_buffer()
        return emitted

    def _prune_buffer(self) -> None:
        keep_from = self._total_samples - self.before_r - self.max_lookback
        if self._pending:
            earliest_pending = min(ev.r_pos - self.before_r for ev in self._pending)
            keep_from = min(keep_from, earliest_pending)
        if keep_from > self._buf_start:
            drop = keep_from - self._buf_start
            self._buf = self._buf[drop:]
            self._buf_start = keep_from
