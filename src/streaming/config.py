"""
config.py
Dataclasses and YAML loader for streaming ECG experiments.
"""
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import yaml


@dataclass
class FilterConfig:
    type: str = "causal_sos"  # "filtfilt" | "causal_sos" | "passthrough"
    lowcut_hz: float = 0.5
    highcut_hz: float = 60.0
    fs: float = 360.0
    order: int = 4
    init_mode: str = "step"  # "step" (sosfilt_zi * x0) | "zero"


@dataclass
class DetectorConfig:
    type: str = "annotation"  # "annotation" | "pan_tompkins" (Phase C)
    offset_samples: int = 0
    aami_only: bool = True


@dataclass
class WindowConfig:
    before_r: int = 99
    after_r: int = 161
    zscore_eps: float = 1e-8
    settle_samples: int = 0
    max_lookback: int = 512


@dataclass
class ModelConfig:
    checkpoint_path: Optional[str] = None
    variant: str = "B"
    num_classes: int = 2
    threshold: float = 0.5


@dataclass
class ExperimentConfig:
    name: str = "streaming_exp"
    block_size: int = 360
    seed: int = 42
    split: str = "val"
    records: Optional[List[int]] = None
    filter: FilterConfig = field(default_factory=FilterConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


def load_experiment_config(path: Union[str, Path]) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return ExperimentConfig(
        name=raw.get("name", "streaming_exp"),
        block_size=int(raw.get("block_size", 360)),
        seed=int(raw.get("seed", 42)),
        split=raw.get("split", "val"),
        records=raw.get("records"),
        filter=FilterConfig(**raw.get("filter", {})),
        detector=DetectorConfig(**raw.get("detector", {})),
        window=WindowConfig(**raw.get("window", {})),
        model=ModelConfig(**raw.get("model", {})),
    )


def save_experiment_config(cfg: ExperimentConfig, path: Union[str, Path]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False, allow_unicode=True)
