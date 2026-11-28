"""
eval_detector.py (Phase C4 & C5)
Standalone evaluation of the causal streaming Pan-Tompkins R-peak detector
on calibration / val / test MIT-BIH splits (frozen in configs/streaming/detector_split.yaml).

Reports:
  - Per-record & pooled TP, FP, FN, Sensitivity, PPV, F1 at 150 ms (primary) and 50 ms (secondary)
  - Per-class sensitivity (N, S, V, F, Q)
  - Detector decision latency (detected_at - r_true): median, p95, max (samples & ms)
    and minimum ring buffer size (99 + max_latency + 161 + 10% margin)
  - Localization jitter (r_pos_refined - (r_true + 2)): mean, std, median, p5, p95,
    fraction within +-3, +-5, +-10 samples, plus histogram plot.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import load_record
from src.streaming.eval_matching import filter_valid_annotations, match_detections_to_gt, per_class_sensitivity
from src.streaming.filters import CausalSOSFilter
from src.streaming.pan_tompkins import PanTompkinsConfig, PanTompkinsDetector

SPLIT_CFG = ROOT / "configs" / "streaming" / "detector_split.yaml"
OUT_DIR = ROOT / "results" / "streaming"


def run_detector_on_record(raw_signal: np.ndarray, pt_cfg: PanTompkinsConfig, block_size: int = 360):
    filt = CausalSOSFilter(0.5, 60.0, pt_cfg.fs, order=4, init_mode="step")
    det = PanTompkinsDetector(pt_cfg)
    filt.reset()
    det.reset()

    events = []
    n = len(raw_signal)
    for start in range(0, n, block_size):
        f_blk = filt.process_block(raw_signal[start : start + block_size])
        evs = det.process_block(f_blk, start_sample=start)
        events.extend(evs)

    r_pos = np.array([e.r_pos for e in events], dtype=np.int64)
    det_at = np.array([e.detected_at for e in events], dtype=np.int64)
    return r_pos, det_at


def evaluate_split(split_name: str, record_ids: list, rules: dict, pt_cfg: PanTompkinsConfig, save_outputs: bool = True):
    fs = float(rules["fs_hz"])
    tol150 = int(round(rules["primary_tolerance_ms"] * fs / 1000.0))
    tol50 = int(round(rules["secondary_tolerance_ms"] * fs / 1000.0))
    start_exc = int(rules["start_exclude_samples"])
    end_exc = int(rules["end_exclude_samples"])
    offset = int(rules["causal_filter_offset_samples"])

    rec_rows = []
    all_err150 = []
    all_lat150 = []
    tot150 = {"tp": 0, "fp": 0, "fn": 0}
    tot50 = {"tp": 0, "fp": 0, "fn": 0}
    cls_totals = {c: {"total": 0, "detected": 0} for c in ["N", "S", "V", "F", "Q"]}

    for rec_id in record_ids:
        raw, ann_s, ann_sym = load_record(rec_id)
        gt_pos, gt_syms, gt_cls = filter_valid_annotations(
            ann_s, ann_sym, len(raw), start_exclude=start_exc, end_exclude=end_exc
        )
        det_pos, det_at = run_detector_on_record(raw, pt_cfg, block_size=360)

        m150 = match_detections_to_gt(
            gt_pos, det_pos, tolerance_samples=tol150, expected_offset=offset,
            sig_len=len(raw), start_exclude=start_exc, end_exclude=end_exc
        )
        m50 = match_detections_to_gt(
            gt_pos, det_pos, tolerance_samples=tol50, expected_offset=offset,
            sig_len=len(raw), start_exclude=start_exc, end_exclude=end_exc
        )

        # Decision latency: detected_at - gt_pos (samples from true R to Pan-Tompkins confirmation)
        lat_samp = det_at[m150.matched_det_idx] - gt_pos[m150.matched_gt_idx]
        err_samp = m150.errors_samples

        all_err150.append(err_samp)
        all_lat150.append(lat_samp)

        tot150["tp"] += m150.tp
        tot150["fp"] += m150.fp
        tot150["fn"] += m150.fn
        tot50["tp"] += m50.tp
        tot50["fp"] += m50.fp
        tot50["fn"] += m50.fn

        pc = per_class_sensitivity(gt_cls, m150)
        for cname, vals in pc.items():
            cls_totals[cname]["total"] += vals["total"]
            cls_totals[cname]["detected"] += vals["detected"]

        rec_rows.append({
            "record_id": rec_id,
            "n_gt": int(len(gt_pos)),
            "tp_150ms": m150.tp,
            "fp_150ms": m150.fp,
            "fn_150ms": m150.fn,
            "sens_150ms": round(m150.sensitivity, 6),
            "ppv_150ms": round(m150.ppv, 6),
            "f1_150ms": round(m150.f1, 6),
            "sens_50ms": round(m50.sensitivity, 6),
            "ppv_50ms": round(m50.ppv, 6),
            "jitter_mean_samp": round(float(np.mean(err_samp)), 3) if len(err_samp) else None,
            "jitter_std_samp": round(float(np.std(err_samp)), 3) if len(err_samp) else None,
            "jitter_p95_abs_samp": round(float(np.percentile(np.abs(err_samp), 95)), 3) if len(err_samp) else None,
            "pct_within_3samp": round(float(100.0 * np.mean(np.abs(err_samp) <= 3)), 2) if len(err_samp) else None,
            "lat_median_ms": round(float(np.median(lat_samp) * 1000.0 / fs), 2) if len(lat_samp) else None,
            "lat_p95_ms": round(float(np.percentile(lat_samp, 95) * 1000.0 / fs), 2) if len(lat_samp) else None,
        })

    errs = np.concatenate(all_err150) if all_err150 else np.empty((0,), dtype=np.int64)
    lats = np.concatenate(all_lat150) if all_lat150 else np.empty((0,), dtype=np.int64)

    def _agg(t):
        se = t["tp"] / max(t["tp"] + t["fn"], 1)
        pp = t["tp"] / max(t["tp"] + t["fp"], 1)
        f1 = 2.0 * se * pp / max(se + pp, 1e-12)
        return {**t, "sensitivity": float(se), "ppv": float(pp), "f1": float(f1)}

    lat_p95_samp = float(np.percentile(lats, 95)) if len(lats) else 0.0
    lat_max_samp = int(np.max(lats)) if len(lats) else 0

    summary = {
        "generated_at": datetime.now().isoformat(),
        "split": split_name,
        "n_records": len(record_ids),
        "records": record_ids,
        "pt_config": pt_cfg.__dict__,
        "pooled_150ms": _agg(tot150),
        "pooled_50ms": _agg(tot50),
        "per_class_sensitivity_150ms": {
            c: {
                "total": v["total"],
                "detected": v["detected"],
                "missed_fn": v["total"] - v["detected"],
                "sensitivity": round(v["detected"] / v["total"], 6) if v["total"] > 0 else None,
            }
            for c, v in cls_totals.items()
        },
        "jitter_150ms": {
            "n_matched": int(len(errs)),
            "mean_samp": float(np.mean(errs)),
            "std_samp": float(np.std(errs)),
            "median_samp": float(np.median(errs)),
            "p5_samp": float(np.percentile(errs, 5)),
            "p95_samp": float(np.percentile(errs, 95)),
            "p95_abs_samp": float(np.percentile(np.abs(errs), 95)),
            "p99_abs_samp": float(np.percentile(np.abs(errs), 99)),
            "p95_abs_ms": float(np.percentile(np.abs(errs), 95) * 1000.0 / fs),
            "pct_within_3samp": float(100.0 * np.mean(np.abs(errs) <= 3)),
            "pct_within_5samp": float(100.0 * np.mean(np.abs(errs) <= 5)),
            "pct_within_10samp": float(100.0 * np.mean(np.abs(errs) <= 10)),
        },
        "detector_latency_150ms": {
            "median_samp": float(np.median(lats)),
            "p95_samp": lat_p95_samp,
            "max_samp": lat_max_samp,
            "median_ms": float(np.median(lats) * 1000.0 / fs),
            "p95_ms": float(lat_p95_samp * 1000.0 / fs),
            "max_ms": float(lat_max_samp * 1000.0 / fs),
            "min_ring_buffer_p95_samples": int(np.ceil((99 + lat_p95_samp + 161) * 1.10)),
            "min_ring_buffer_max_samples": int(np.ceil((99 + lat_max_samp + 161) * 1.10)),
        },
        "hard_records_sens_lt_98_or_ppv_lt_98": [
            r for r in rec_rows if r["sens_150ms"] < 0.98 or r["ppv_150ms"] < 0.98
        ],
    }

    if save_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = OUT_DIR / f"c_detector_{split_name}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rec_rows[0].keys()))
            w.writeheader()
            w.writerows(rec_rows)

        json_path = OUT_DIR / f"c_detector_{split_name}_summary.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Jitter histogram plot
        fig, ax = plt.subplots(figsize=(8, 4))
        clipped = np.clip(errs, -25, 25)
        ax.hist(clipped, bins=np.arange(-25.5, 26.5, 1.0), edgecolor="black", alpha=0.75)
        ax.axvline(-3, color="red", linestyle="--", label="Aug shift +-3 samples")
        ax.axvline(3, color="red", linestyle="--")
        ax.set_xlabel("R-peak Localization Error: det_r_pos - (gt_r_pos + 2) [samples]")
        ax.set_ylabel("Beat Count")
        ax.set_title(
            f"Pan-Tompkins Jitter ({split_name.upper()}) | "
            f"mean={summary['jitter_150ms']['mean_samp']:.2f}, std={summary['jitter_150ms']['std_samp']:.2f}, "
            f"p95|err|={summary['jitter_150ms']['p95_abs_samp']:.1f} samp, <=3samp: {summary['jitter_150ms']['pct_within_3samp']:.1f}%"
        )
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"c_jitter_hist_{split_name}.png", dpi=150)
        plt.close(fig)

    # Print summary
    p150 = summary["pooled_150ms"]
    p50 = summary["pooled_50ms"]
    j = summary["jitter_150ms"]
    l = summary["detector_latency_150ms"]
    print(f"\n=== Pan-Tompkins Standalone Evaluation [{split_name.upper()} | {len(record_ids)} records] ===")
    print(
        f"  150ms (AAMI): Se={p150['sensitivity']*100:.2f}% | PPV={p150['ppv']*100:.2f}% | F1={p150['f1']*100:.2f}% "
        f"(TP={p150['tp']}, FP={p150['fp']}, FN={p150['fn']})"
    )
    print(
        f"   50ms (tight): Se={p50['sensitivity']*100:.2f}% | PPV={p50['ppv']*100:.2f}% | F1={p50['f1']*100:.2f}%"
    )
    print(
        f"  Jitter (samp): mean={j['mean_samp']:+.2f}, std={j['std_samp']:.2f}, median={j['median_samp']:+.1f}, "
        f"p95|err|={j['p95_abs_samp']:.1f} samp ({j['p95_abs_ms']:.1f} ms) | "
        f"<=3samp: {j['pct_within_3samp']:.1f}%, <=5samp: {j['pct_within_5samp']:.1f}%"
    )
    print(
        f"  Latency: median={l['median_samp']:.0f} samp ({l['median_ms']:.1f} ms), "
        f"p95={l['p95_samp']:.0f} samp ({l['p95_ms']:.1f} ms), max={l['max_samp']} samp ({l['max_ms']:.1f} ms) | "
        f"Ring buf (max+10%): {l['min_ring_buffer_max_samples']} samp"
    )
    print("  Per-class Se (150ms): " + " | ".join(
        f"{c}={v['sensitivity']*100:.2f}% ({v['detected']}/{v['total']})"
        for c, v in summary["per_class_sensitivity_150ms"].items() if v["total"] > 0
    ))
    if summary["hard_records_sens_lt_98_or_ppv_lt_98"]:
        print("  Hard records (Se<98% or PPV<98%):")
        for r in summary["hard_records_sens_lt_98_or_ppv_lt_98"]:
            print(f"    Rec {r['record_id']}: Se={r['sens_150ms']*100:.2f}%, PPV={r['ppv_150ms']*100:.2f}% (FP={r['fp_150ms']}, FN={r['fn_150ms']})")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["calib", "val", "test", "all"], default="calib")
    args = parser.parse_args()

    with open(SPLIT_CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rules = cfg["evaluation_rules"]
    pt_cfg = PanTompkinsConfig()

    split_map = {
        "calib": cfg["calibration_records"],
        "val": cfg["val_records"],
        "test": cfg["test_records"],
    }
    targets = ["calib", "val", "test"] if args.split == "all" else [args.split]
    for sp in targets:
        evaluate_split(sp, split_map[sp], rules, pt_cfg, save_outputs=True)


if __name__ == "__main__":
    main()
