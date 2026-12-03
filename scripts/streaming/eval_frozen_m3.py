"""Recompute the fixed FP32 and w8a16 reference from raw MIT-BIH on CPU."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.streaming.esp32_replay import compute_aami_metrics
from scripts.streaming.eval_e2_models import SPLIT_CFG, build_e2_dataset
from scripts.streaming.frozen_m3 import load_wave_executor, patient_test_records, verify_assets
from src.models.cnn1d_binary_ds_rr import CNN1DBinaryDSRR
from src.data.mitdb_loader import mitdb_directory
from src.streaming.pan_tompkins import PanTompkinsConfig

BASELINE = ROOT / "results/streaming/m3_freeze/host_reference.json"


def score_record(record, rules, model, executor, weights):
    data = build_e2_dataset([record], rules, PanTompkinsConfig())
    # Include spurious detections to count false alarms across the entire stream.
    windows = np.concatenate((data["X_matched"], data["X_fp"]))
    rr = np.concatenate((data["RR_matched"], data["RR_fp"]))
    differences = {"fp32": [], "w8a16": []}
    with torch.inference_mode():
        for start in range(0, len(rr), 256):
            wave = torch.from_numpy(windows[start:start+256]).unsqueeze(1)
            intervals = rr[start:start+256]
            logits = model(wave, torch.from_numpy(intervals)).numpy()
            quant = executor.forward(inputs=wave)[0].numpy() + intervals @ weights.T
            for key, out in (("fp32", logits), ("w8a16", quant)):
                if not np.isfinite(out).all():
                    raise ValueError(f"Non-finite {key} logits on record {record}")
                differences[key].append(out[:, 1] - out[:, 0])
    return {
        "y": data["y5_matched"], "missed": int((data["fn_y5"] > 0).sum()),
        "seconds": data["valid_seconds"][record],
        **{k: np.concatenate(v) for k, v in differences.items()},
    }


def summarize(scored, records, cutoff):
    gt = np.concatenate([scored[r]["y"] for r in records])
    record_ids = np.concatenate([np.full(len(scored[r]["y"]), r) for r in records])
    missed = sum(scored[r]["missed"] for r in records)
    hours = sum(scored[r]["seconds"] for r in records) / 3600
    results = {}
    labels = {}
    for key in ("fp32", "w8a16"):
        matched = [scored[r][key][:len(scored[r]["y"])] for r in records]
        diff = np.concatenate(matched)
        pred = diff >= cutoff
        labels[key] = pred
        extra = sum(int((scored[r][key][len(scored[r]["y"]):] >= cutoff).sum()) for r in records)
        m = compute_aami_metrics(gt, expit(diff.astype(np.float64)), pred, record_ids, int((gt > 0).sum()) + missed)
        false_alarms = m["fp"] + extra
        predicted = m["tp"] + false_alarms
        m.update(detector_fp_non_n=extra, detector_fn_non_n=missed,
                 false_alarms_per_hour=round(false_alarms / hours, 5),
                 precision_e2e=round(m["tp"] / predicted, 5) if predicted else None)
        results[key] = m
    results["matched_label_agreement"] = round(float(np.mean(labels["fp32"] == labels["w8a16"])), 6)
    return results


def evaluate():
    frozen = verify_assets()
    cfg = yaml.safe_load(SPLIT_CFG.read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "results/streaming/s1_m3_onnx_export.json").read_text(encoding="utf-8"))
    val, legacy = cfg["val_records"], cfg["test_records"]
    test = patient_test_records(cfg)
    train = cfg["calibration_records"] + cfg["train_remaining_records"]
    for folder in ("processed", "processed_causal"):
        for split, expected in (("train", train), ("val", val), ("test", legacy)):
            path = ROOT / "data" / folder / f"{split}.npz"
            if folder == "processed_causal" and not path.exists():
                continue  # Training cache is optional when evaluating a fixed checkpoint.
            with np.load(path) as data:
                if set(data["record_ids"].tolist()) != set(expected):
                    raise ValueError(f"Unexpected {folder}/{split} record IDs")
    th = frozen["threshold"]
    if th != meta["val_youden_j_th"] or frozen["seed"] != meta["seed"]:
        raise ValueError("Threshold or seed differs from the export")
    cutoff = math.log(th / (1 - th))
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    model = CNN1DBinaryDSRR(variant="B", num_classes=2, rr_dim=3).eval()
    model.load_state_dict(torch.load(ROOT / meta["ckpt_path"], map_location="cpu", weights_only=False)["model_state_dict"])
    weights = np.asarray(meta["w_rr"], dtype=np.float32)
    executor = load_wave_executor()
    scored = {}
    for r in val + legacy:
        digest = hashlib.sha256()
        for suffix in ("hea", "dat", "atr"):
            data = (mitdb_directory() / f"{r}.{suffix}").read_bytes()
            digest.update(data.replace(b"\r\n", b"\n") if suffix == "hea" else data)
        if digest.hexdigest() != frozen["record_sha256"][str(r)]:
            raise ValueError(f"Raw MITDB input differs on record {r}")
        scored[r] = score_record(r, cfg["evaluation_rules"], model, executor, weights)
        print(f"Scored {r}: {len(scored[r]['y'])} matched beats", flush=True)
    cohorts = {"val": val, "patient_test": test, "legacy_test": legacy}
    return {"threshold": th, "records": cohorts,
            "pooled": {k: summarize(scored, ids, cutoff) for k, ids in cohorts.items()},
            "by_record": {str(r): summarize(scored, [r], cutoff) for r in scored}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save a separate evaluation JSON. Default: verify the archived result.")
    args = parser.parse_args()
    if args.output and args.output.resolve() == BASELINE.resolve():
        parser.error("Choose a separate output file to preserve the frozen host reference")
    result = evaluate()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    elif result != json.loads(BASELINE.read_text(encoding="utf-8")):
        raise SystemExit("Host metrics differ from host_reference.json; use --output to inspect the new run")
    else:
        print("PASS: pooled and per-record metrics match the frozen reference at reported precision")
