"""
filters.py
Stateful streaming filter interfaces and causal SOS Butterworth implementation.
"""
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from src.streaming.config import FilterConfig


class StreamFilter(ABC):
    @abstractmethod
    def reset(self, initial_sample: Optional[float] = None) -> None:
        """Reset internal filter state before starting a new record."""

    @abstractmethod
    def process_block(self, block: np.ndarray) -> np.ndarray:
        """Filter a 1D block of samples and carry state to the next block."""


class PassthroughFilter(StreamFilter):
    def reset(self, initial_sample: Optional[float] = None) -> None:
        pass

    def process_block(self, block: np.ndarray) -> np.ndarray:
        return np.asarray(block, dtype=np.float64).copy()


class CausalSOSFilter(StreamFilter):
    """
    Causal Butterworth bandpass filter implemented in Second-Order Sections (SOS).
    Carries filter state (zi -> zf) across consecutive blocks so output is
    invariant to block size.
    """

    def __init__(
        self,
        lowcut_hz: float = 0.5,
        highcut_hz: float = 60.0,
        fs: float = 360.0,
        order: int = 4,
        init_mode: str = "step",
    ):
        nyq = fs / 2.0
        self.lowcut_hz = lowcut_hz
        self.highcut_hz = highcut_hz
        self.fs = fs
        self.order = order
        self.init_mode = init_mode

        self.sos = butter(
            order,
            [lowcut_hz / nyq, highcut_hz / nyq],
            btype="band",
            analog=False,
            output="sos",
        )
        self._zi_unit = sosfilt_zi(self.sos)
        self._zi: Optional[np.ndarray] = None

    def reset(self, initial_sample: Optional[float] = None) -> None:
        if initial_sample is not None:
            if self.init_mode == "step":
                self._zi = self._zi_unit * float(initial_sample)
            elif self.init_mode == "zero":
                self._zi = np.zeros_like(self._zi_unit)
            else:
                raise ValueError(f"Unknown init_mode: {self.init_mode}")
        else:
            self._zi = None

    def process_block(self, block: np.ndarray) -> np.ndarray:
        x = np.asarray(block, dtype=np.float64)
        if x.size == 0:
            return np.empty((0,), dtype=np.float64)

        if self._zi is None:
            if self.init_mode == "step":
                self._zi = self._zi_unit * float(x[0])
            elif self.init_mode == "zero":
                self._zi = np.zeros_like(self._zi_unit)
            else:
                raise ValueError(f"Unknown init_mode: {self.init_mode}")

        y, self._zi = sosfilt(self.sos, x, zi=self._zi)
        return y.astype(np.float64)


def make_filter(cfg: FilterConfig) -> StreamFilter:
    if cfg.type == "causal_sos":
        return CausalSOSFilter(
            lowcut_hz=cfg.lowcut_hz,
            highcut_hz=cfg.highcut_hz,
            fs=cfg.fs,
            order=cfg.order,
            init_mode=cfg.init_mode,
        )
    if cfg.type == "passthrough":
        return PassthroughFilter()
    raise ValueError(
        f"Filter type '{cfg.type}' is not a streaming filter "
        "(use StreamingPipeline for offline 'filtfilt')."
    )
