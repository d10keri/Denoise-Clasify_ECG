"""
detectors.py
Streaming R-peak detector interface and AnnotationOracleDetector.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from src.data.segmentation import AAMI_MAP


@dataclass(frozen=True)
class RPeakEvent:
    r_pos: int
    detected_at: int
    symbol: Optional[str] = None
    label_5class: Optional[int] = None


class RPeakDetector(ABC):
    @abstractmethod
    def reset(self) -> None:
        """Reset internal detector state."""

    @abstractmethod
    def process_block(
        self, filtered_block: np.ndarray, start_sample: int
    ) -> List[RPeakEvent]:
        """Process a block starting at sample index `start_sample` and return detected R-peaks."""


class AnnotationOracleDetector(RPeakDetector):
    """
    Oracle detector that emits ground-truth MIT-BIH R-peak annotations
    as the stream passes their sample index (+ optional group-delay offset).
    """

    def __init__(
        self,
        ann_samples: Sequence[int],
        ann_symbols: Sequence[str],
        offset_samples: int = 0,
        aami_only: bool = True,
    ):
        self.offset_samples = int(offset_samples)
        self.aami_only = aami_only
        self._events: List[RPeakEvent] = []
        for pos, sym in zip(ann_samples, ann_symbols):
            if aami_only and sym not in AAMI_MAP:
                continue
            r_pos = int(pos) + self.offset_samples
            self._events.append(
                RPeakEvent(
                    r_pos=r_pos,
                    detected_at=r_pos,
                    symbol=sym,
                    label_5class=AAMI_MAP.get(sym),
                )
            )
        self._events.sort(key=lambda e: e.detected_at)
        self._cursor = 0

    def reset(self) -> None:
        self._cursor = 0

    def process_block(
        self, filtered_block: np.ndarray, start_sample: int
    ) -> List[RPeakEvent]:
        end_sample = start_sample + len(filtered_block)
        out: List[RPeakEvent] = []
        # Advance past any negative/earlier events if stream starts at 0
        while self._cursor < len(self._events) and self._events[self._cursor].detected_at < start_sample:
            self._cursor += 1
        while self._cursor < len(self._events) and self._events[self._cursor].detected_at < end_sample:
            out.append(self._events[self._cursor])
            self._cursor += 1
        return out
