"""
build_causal_dataset.py (Phase B6)
Build MIT-BIH causal-filtered dataset (data/processed_causal/{train,val,test}.npz)
using the exact same splits, channel_index, window (99+161), AAMI mapping, and
per-beat Z-score as scripts/build_dataset.py, changing ONLY:
  - filter: bandpass_causal_sos (order=4, 0.5-60 Hz, fs=360 Hz, init_mode='step')
  - R-peak window center: r_pos + offset_samples (+2 samples from B2 VAL analysis)

Compares beat counts per class against data/processed/{train,val,test}.npz and logs any differences.
"""
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import iter_records
from src.data.preprocessing import bandpass_causal_sos
from src.data.segmentation import AAMI_MAP, segment_record
from src.data.splits import get_split_records

OFFSET_SAMPLES = 2
SETTLE_SAMPLES = 1335


def build_split_causal(record_ids, cfg, offset_samples: int):
    X_all, y_all = [], []
    rec_ids_all, beat_idx_all = [], []

    source = cfg["database"]["source"]
    local_path = cfg["database"].get("local_path")
    ch_idx = int(cfg["signal"]["channel_index"])
    fs = float(cfg["signal"]["sampling_rate"])
    pp_cfg = cfg["preprocessing"]
    before_r = int(cfg["window"]["before_r"])
    after_r = int(cfg["window"]["after_r"])

    for rec_id, signal, ann_samples, ann_symbols in iter_records(
        record_ids, ch_idx, source, local_path
    ):
        filtered, _ = bandpass_causal_sos(
            signal,
            lowcut=float(pp_cfg.get("lowcut_hz", 0.5)),
            highcut=float(pp_cfg.get("highcut_hz", 60.0)),
            fs=fs,
            order=int(pp_cfg.get("butterworth_order", 4)),
            init_mode="step",
        )

        shifted_samples = np.asarray(ann_samples, dtype=np.int64) + int(offset_samples)
        X, y, meta = segment_record(
            filtered,
            shifted_samples,
            ann_symbols,
            record_id=rec_id,
            before_r=before_r,
            after_r=after_r,
        )

        # Store original (unshifted) annotation R index so E0 & E1 can be paired 1-to-1 by (record_id, beat_index)
        orig_beat_indices = meta["beat_indices"] - int(offset_samples)

        X_all.append(X)
        y_all.append(y)
        rec_ids_all.append(meta["record_ids"])
        beat_idx_all.append(orig_beat_indices)

    return (
        np.vstack(X_all).astype(np.float32),
        np.concatenate(y_all).astype(np.int32),
        np.concatenate(rec_ids_all).astype(np.int32),
        np.concatenate(beat_idx_all).astype(np.int64),
    )


def main():
    with open(ROOT / "configs" / "dataset_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    splits = get_split_records()
    orig_dir = ROOT / "data" / "processed"
    out_dir = ROOT / "data" / "processed_causal"
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison = {}
    for split_name in ("train", "val", "test"):
        X, y, rec_ids, beat_idx = build_split_causal(splits[split_name], cfg, OFFSET_SAMPLES)
        np.savez_compressed(
            out_dir / f"{split_name}.npz",
            X=X,
            y=y,
            record_ids=rec_ids,
            beat_indices=beat_idx,
        )

        orig = np.load(orig_dir / f"{split_name}.npz", allow_pickle=False)
        y_orig = orig["y"]
        c_orig = {int(k): int(v) for k, v in sorted(Counter(y_orig.tolist()).items())}
        c_new = {int(k): int(v) for k, v in sorted(Counter(y.tolist()).items())}

        # Check exact beat-set difference by (record_id, beat_index)
        orig_keys = set(zip(orig["record_ids"].tolist(), orig["beat_indices"].tolist()))
        new_keys = set(zip(rec_ids.tolist(), beat_idx.tolist()))
        only_in_orig = sorted(orig_keys - new_keys)
        only_in_new = sorted(new_keys - orig_keys)

        comparison[split_name] = {
            "n_orig": int(len(y_orig)),
            "n_causal": int(len(y)),
            "diff": int(len(y) - len(y_orig)),
            "class_counts_orig": c_orig,
            "class_counts_causal": c_new,
            "only_in_orig_boundary": only_in_orig,
            "only_in_causal_boundary": only_in_new,
        }
        print(
            f"[{split_name:5s}] orig={len(y_orig):6d}, causal={len(y):6d} (diff={len(y)-len(y_orig):+d}) | "
            f"only_orig={len(only_in_orig)}, only_causal={len(only_in_new)}"
        )

    info = {
        "created_at": datetime.now().isoformat(),
        "filter_type": "butterworth_causal_sos",
        "lowcut_hz": float(cfg["preprocessing"]["lowcut_hz"]),
        "highcut_hz": float(cfg["preprocessing"]["highcut_hz"]),
        "butterworth_order": int(cfg["preprocessing"]["butterworth_order"]),
        "init_mode": "step",
        "offset_samples": OFFSET_SAMPLES,
        "recommended_settle_samples": SETTLE_SAMPLES,
        "window_before_r": int(cfg["window"]["before_r"]),
        "window_after_r": int(cfg["window"]["after_r"]),
        "comparison_vs_offline": comparison,
    }
    with open(out_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"Saved causal dataset & info -> {out_dir}")


if __name__ == "__main__":
    main()
