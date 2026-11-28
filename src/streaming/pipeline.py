"""
pipeline.py
Block-by-block streaming ECG replay pipeline:
raw signal -> filter -> detector -> windower (Z-score) -> classifier.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from src.data.preprocessing import bandpass_butterworth
from src.streaming.classifier import BeatClassifier
from src.streaming.config import ExperimentConfig
from src.streaming.detectors import RPeakDetector, RPeakEvent
from src.streaming.filters import PassthroughFilter, StreamFilter, make_filter
from src.streaming.windowing import BeatWindow, StreamingWindower


@dataclass
class StreamRunResult:
    filtered_signal: np.ndarray
    events: List[RPeakEvent]
    beats: List[BeatWindow]
    X: np.ndarray  # (N, window_size) float32
    r_positions: np.ndarray  # (N,) int64
    labels_5class: Optional[np.ndarray]  # (N,) int32 if available
    symbols: List[Optional[str]]
    logits: Optional[np.ndarray] = None  # (N, 2) float32
    probs: Optional[np.ndarray] = None  # (N,) float32


class StreamingPipeline:
    def __init__(
        self,
        cfg: ExperimentConfig,
        detector: RPeakDetector,
        classifier: Optional[BeatClassifier] = None,
        stream_filter: Optional[StreamFilter] = None,
    ):
        self.cfg = cfg
        self.detector = detector
        self.classifier = classifier
        if stream_filter is not None:
            self.stream_filter = stream_filter
        elif cfg.filter.type == "filtfilt":
            self.stream_filter = PassthroughFilter()
        else:
            self.stream_filter = make_filter(cfg.filter)

        self.windower = StreamingWindower(
            before_r=cfg.window.before_r,
            after_r=cfg.window.after_r,
            zscore_eps=cfg.window.zscore_eps,
            settle_samples=cfg.window.settle_samples,
            max_lookback=cfg.window.max_lookback,
        )

    def run_record(
        self, raw_signal: np.ndarray, block_size: Optional[int] = None
    ) -> StreamRunResult:
        sig = np.asarray(raw_signal, dtype=np.float64)
        bs = int(block_size if block_size is not None else self.cfg.block_size)
        if bs <= 0:
            raise ValueError(f"block_size must be positive, got {bs}")

        if self.cfg.filter.type == "filtfilt":
            input_sig = bandpass_butterworth(
                sig,
                lowcut=self.cfg.filter.lowcut_hz,
                highcut=self.cfg.filter.highcut_hz,
                fs=self.cfg.filter.fs,
                order=self.cfg.filter.order,
            )
        else:
            input_sig = sig

        self.stream_filter.reset()
        self.detector.reset()
        self.windower.reset()

        filtered_chunks: List[np.ndarray] = []
        all_events: List[RPeakEvent] = []
        all_beats: List[BeatWindow] = []

        n = len(input_sig)
        for start in range(0, n, bs):
            chunk = input_sig[start : start + bs]
            f_chunk = self.stream_filter.process_block(chunk)
            events = self.detector.process_block(f_chunk, start_sample=start)
            beats = self.windower.push_block(f_chunk, start_sample=start, new_events=events)

            filtered_chunks.append(f_chunk)
            all_events.extend(events)
            all_beats.extend(beats)

        filtered_signal = (
            np.concatenate(filtered_chunks, axis=0)
            if filtered_chunks
            else np.empty((0,), dtype=np.float64)
        )

        win_size = self.cfg.window.before_r + self.cfg.window.after_r
        if all_beats:
            X = np.stack([b.window for b in all_beats], axis=0).astype(np.float32)
            r_positions = np.array([b.r_pos for b in all_beats], dtype=np.int64)
            symbols = [b.symbol for b in all_beats]
            if all(b.label_5class is not None for b in all_beats):
                labels_5class: Optional[np.ndarray] = np.array(
                    [b.label_5class for b in all_beats], dtype=np.int32
                )
            else:
                labels_5class = None
        else:
            X = np.empty((0, win_size), dtype=np.float32)
            r_positions = np.empty((0,), dtype=np.int64)
            symbols = []
            labels_5class = None

        logits = None
        probs = None
        if self.classifier is not None and len(X) > 0:
            logits = self.classifier.predict_logits(X)
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(shifted)
            probs = (exp_l[:, 1] / np.sum(exp_l, axis=1)).astype(np.float32)

        return StreamRunResult(
            filtered_signal=filtered_signal,
            events=all_events,
            beats=all_beats,
            X=X,
            r_positions=r_positions,
            labels_5class=labels_5class,
            symbols=symbols,
            logits=logits,
            probs=probs,
        )
