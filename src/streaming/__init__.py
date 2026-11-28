"""
Streaming ECG preprocessing & evaluation framework (Phase A5).
"""
from src.streaming.config import (
    DetectorConfig,
    ExperimentConfig,
    FilterConfig,
    ModelConfig,
    WindowConfig,
    load_experiment_config,
)
from src.streaming.filters import CausalSOSFilter, PassthroughFilter, StreamFilter, make_filter
from src.streaming.detectors import AnnotationOracleDetector, RPeakDetector, RPeakEvent
from src.streaming.windowing import BeatWindow, StreamingWindower
from src.streaming.classifier import BeatClassifier, TorchBinaryClassifier
from src.streaming.pipeline import StreamRunResult, StreamingPipeline

__all__ = [
    "FilterConfig",
    "DetectorConfig",
    "WindowConfig",
    "ModelConfig",
    "ExperimentConfig",
    "load_experiment_config",
    "StreamFilter",
    "PassthroughFilter",
    "CausalSOSFilter",
    "make_filter",
    "RPeakEvent",
    "RPeakDetector",
    "AnnotationOracleDetector",
    "BeatWindow",
    "StreamingWindower",
    "BeatClassifier",
    "TorchBinaryClassifier",
    "StreamRunResult",
    "StreamingPipeline",
]
