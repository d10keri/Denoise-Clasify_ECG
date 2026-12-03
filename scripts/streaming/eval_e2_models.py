"""
eval_e2_models.py (Phase C6)
End-to-end E2 evaluation (Causal SOS 0.5-60 Hz + Streaming Pan-Tompkins R-detector)
for M0, M1_KD, M1_noKD, and M3_RR (3 seeds: 42, 43, 44).

For M3_RR, causal RR features are computed STRICTLY online from Pan-Tompkins detected
R-peaks via StreamingRRTracker (zero annotation leakage).

Reports:
  1. Matched-beat classification metrics (PR-AUC, AUROC, Recall non-N, Specificity N,
     Subclass S/V/F, S-AUROC(no232), S-Rec(no232), S-Macro(no232)).
  2. End-to-end effective Recall counting missed detector FN non-N beats as missed,
     plus explicit breakdown of detector FP beats classified as non-N vs N,
     and detector FN beats by true AAMI class.
  3. Record-level paired bootstrap 95% CI for delta(E2_matched - E1) on each model.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import load_record
from src.data.segmentation import CLASS_NAMES
from src.models.cnn1d_binary_ds import CNN1DBinaryDS
from src.models.cnn1d_binary_ds_rr import CNN1DBinaryDSRR
from src.streaming.config import DetectorConfig, ExperimentConfig, FilterConfig, WindowConfig
from src.streaming.eval_matching import filter_valid_annotations, match_detections_to_gt
from src.streaming.pan_tompkins import PanTompkinsConfig, PanTompkinsDetector
from src.streaming.pipeline import StreamingPipeline
from src.streaming.rr_features import StreamingRRTracker, compute_causal_rr_features
from scripts.streaming.frozen_m3 import patient_test_records

SEEDS = [42, 43, 44]
SPLIT_CFG = ROOT / "configs" / "streaming" / "detector_split.yaml"
OUT_JSON = ROOT / "results" / "streaming" / "m3_freeze" / "e2_comparison.json"


def stream_m3_inputs(raw, settle_samples, fs=360.0, pt_cfg=None):
    """Match the firmware wire format, reset, windowing and RR update order."""
    cfg = ExperimentConfig(
        name="e2_stream", block_size=360,
        filter=FilterConfig(type="causal_sos", fs=fs, init_mode="step"),
        detector=DetectorConfig(type="pan_tompkins"),
        window=WindowConfig(settle_samples=settle_samples, max_lookback=768),
    )
    pipe = StreamingPipeline(cfg, detector=PanTompkinsDetector(pt_cfg or PanTompkinsConfig()), classifier=None)
    res = pipe.run_record(raw.astype(np.float32).astype(np.float64))
    tracker = StreamingRRTracker(fs=fs, history_k=8)
    rr = np.asarray([tracker.update(int(r)) for r in res.r_positions], dtype=np.float32).reshape(-1, 3)
    return res, rr


def build_e2_dataset(record_ids: list, rules: dict, pt_cfg: PanTompkinsConfig):
    """Run Causal SOS + Pan-Tompkins + StreamingWindower + StreamingRRTracker across records."""
    fs = float(rules["fs_hz"])
    tol = int(round(rules["primary_tolerance_ms"] * fs / 1000.0))
    start_exc = int(rules["start_exclude_samples"])
    end_exc = int(rules["end_exclude_samples"])
    offset = int(rules["causal_filter_offset_samples"])

    m_X, m_RR, m_y5, m_rec, m_gt_pos = [], [], [], [], []
    fp_X, fp_RR, fp_rec = [], [], []
    fn_y5_list, fn_records, valid_seconds = [], [], {}

    for rec_id in record_ids:
        raw, ann_s, ann_sym = load_record(rec_id)
        gt_pos, _, gt_cls = filter_valid_annotations(
            ann_s, ann_sym, len(raw), start_exclude=start_exc, end_exclude=end_exc
        )

        res, det_rr = stream_m3_inputs(raw, start_exc, fs, pt_cfg)
        valid_seconds[rec_id] = max(0, len(raw) - start_exc - end_exc) / fs

        match = match_detections_to_gt(
            gt_pos, res.r_positions, tolerance_samples=tol, expected_offset=offset,
            sig_len=len(raw), start_exclude=start_exc, end_exclude=end_exc
        )

        if len(match.matched_det_idx) > 0:
            m_X.append(res.X[match.matched_det_idx])
            m_RR.append(det_rr[match.matched_det_idx])
            m_y5.append(gt_cls[match.matched_gt_idx])
            m_rec.append(np.full(len(match.matched_det_idx), rec_id, dtype=np.int32))
            m_gt_pos.append(gt_pos[match.matched_gt_idx])

        if len(match.unmatched_det_idx) > 0:
            fp_X.append(res.X[match.unmatched_det_idx])
            fp_RR.append(det_rr[match.unmatched_det_idx])
            fp_rec.append(np.full(len(match.unmatched_det_idx), rec_id, dtype=np.int32))

        if len(match.unmatched_gt_idx) > 0:
            fn_y5_list.append(gt_cls[match.unmatched_gt_idx])
            fn_records.extend([rec_id] * len(match.unmatched_gt_idx))

    fn_y5 = np.concatenate(fn_y5_list) if fn_y5_list else np.empty((0,), dtype=np.int32)
    return {
        "X_matched": np.vstack(m_X).astype(np.float32),
        "RR_matched": np.vstack(m_RR).astype(np.float32),
        "y5_matched": np.concatenate(m_y5).astype(np.int64),
        "y2_matched": (np.concatenate(m_y5) > 0).astype(np.int64),
        "rec_matched": np.concatenate(m_rec).astype(np.int32),
        "gt_pos_matched": np.concatenate(m_gt_pos).astype(np.int64),
        "X_fp": np.vstack(fp_X).astype(np.float32) if fp_X else np.empty((0, 260), dtype=np.float32),
        "RR_fp": np.vstack(fp_RR).astype(np.float32) if fp_RR else np.empty((0, 3), dtype=np.float32),
        "rec_fp": np.concatenate(fp_rec).astype(np.int32) if fp_rec else np.empty((0,), dtype=np.int32),
        "fn_y5": fn_y5,
        "rec_fn": np.asarray(fn_records, dtype=np.int32),
        "valid_seconds": valid_seconds,
        "fn_counts_by_class": {CLASS_NAMES[c]: int(np.sum(fn_y5 == c)) for c in range(5)},
        "n_fp": int(sum(len(a) for a in fp_rec)),
        "n_fn": int(len(fn_y5)),
    }


def predict_probs(ckpt_path: Path, X: np.ndarray, RR: np.ndarray = None, use_rr: bool = False, batch_size: int = 512) -> np.ndarray:
    if len(X) == 0:
        return np.empty((0,), dtype=np.float32)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    if use_rr:
        m = CNN1DBinaryDSRR(variant="B", num_classes=2, rr_dim=3)
    else:
        m = CNN1DBinaryDS(variant="B", num_classes=2)
    m.load_state_dict(sd)
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).float().unsqueeze(1)
            if use_rr:
                rb = torch.from_numpy(RR[i : i + batch_size]).float()
                logits = m(xb, rb)
            else:
                logits = m(xb)
            out.append(torch.softmax(logits, dim=1)[:, 1].numpy())
    return np.concatenate(out, axis=0)


def find_youden_j_th(y2: np.ndarray, probs: np.ndarray) -> float:
    best_th, best_j = 0.5, -2.0
    for th in np.linspace(0.01, 0.99, 99):
        pred = (probs >= th).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y2, pred, labels=[0, 1]).ravel()
        j = tp / max(tp + fn, 1) + tn / max(tn + fp, 1) - 1.0
        if j > best_j:
            best_j = j
            best_th = float(th)
    return round(best_th, 4)


def compute_e2_metrics(e2_data: dict, probs_m: np.ndarray, probs_fp: np.ndarray, th: float) -> dict:
    y5 = e2_data["y5_matched"]
    y2 = e2_data["y2_matched"]
    rec_ids = e2_data["rec_matched"]

    pred = (probs_m >= th).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y2, pred, labels=[0, 1]).ravel()
    rec_m = tp / max(tp + fn, 1)
    spec_m = tn / max(tn + fp, 1)

    # End-to-end effective recall (detector FN non-N beats count as missed!)
    fn_det_non_n = int(np.sum(e2_data["fn_y5"] > 0))
    e2e_rec_non_n = tp / max(tp + fn + fn_det_non_n, 1)

    # Detector FP alarm rate
    fp_det_pred_non_n = int(np.sum(probs_fp >= th)) if len(probs_fp) else 0
    fp_det_pred_n = int(len(probs_fp) - fp_det_pred_non_n)

    # S-vs-N (excl rec 232)
    mask_sn_no232 = ((y5 == 0) | (y5 == 1)) & (rec_ids != 232)
    m_s_no232 = (y5 == 1) & (rec_ids != 232)
    s_auroc_no232 = float(roc_auc_score((y5[mask_sn_no232] == 1).astype(int), probs_m[mask_sn_no232]))
    s_rec_all = float(np.mean(pred[y5 == 1] == 1))
    s_rec_no232 = float(np.mean(pred[m_s_no232] == 1))

    # Macro per-record S (no 232, n_S >= 5)
    rec_s_vals = []
    for r in sorted(int(x) for x in np.unique(rec_ids)):
        if r == 232:
            continue
        mr = (rec_ids == r) & (y5 == 1)
        if np.sum(mr) >= 5:
            rec_s_vals.append(float(np.mean(pred[mr] == 1)))

    return {
        "threshold": float(th),
        "pr_auc": float(average_precision_score(y2, probs_m)),
        "auroc": float(roc_auc_score(y2, probs_m)),
        "recall_non_n_matched": float(rec_m),
        "recall_non_n_e2e": float(e2e_rec_non_n),
        "specificity_n_matched": float(spec_m),
        "subclass_S_all": s_rec_all,
        "subclass_S_no232": s_rec_no232,
        "subclass_S_macro_no232": float(np.mean(rec_s_vals)),
        "s_auroc_no232": s_auroc_no232,
        "subclass_V": float(np.mean(pred[y5 == 2] == 1)),
        "subclass_F": float(np.mean(pred[y5 == 3] == 1)),
        "detector_fp_classified_non_n": fp_det_pred_non_n,
        "detector_fp_classified_n": fp_det_pred_n,
        "detector_fn_non_n": fn_det_non_n,
    }


def record_bootstrap_e2_minus_e1(
    rec_ids: np.ndarray,
    y2: np.ndarray,
    probs_e1_list: list,
    probs_e2_list: list,
    th_list: list,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict:
    rng = np.random.default_rng(seed)
    unique_recs = np.unique(rec_ids)
    rec_idx = {int(r): np.where(rec_ids == r)[0] for r in unique_recs}
    keys = ["pr_auc", "auroc", "recall_non_n", "specificity_n"]
    deltas = {k: [] for k in keys}

    for _ in range(n_boot):
        samp = rng.choice(unique_recs, size=len(unique_recs), replace=True)
        idx = np.concatenate([rec_idx[int(r)] for r in samp])
        yb = y2[idx]
        if len(np.unique(yb)) < 2:
            continue
        acc = {k: [] for k in keys}
        for p1, p2, th in zip(probs_e1_list, probs_e2_list, th_list):
            q1, q2 = p1[idx], p2[idx]
            acc["pr_auc"].append(average_precision_score(yb, q2) - average_precision_score(yb, q1))
            acc["auroc"].append(roc_auc_score(yb, q2) - roc_auc_score(yb, q1))
            tn1, fp1, fn1, tp1 = confusion_matrix(yb, (q1 >= th).astype(int), labels=[0, 1]).ravel()
            tn2, fp2, fn2, tp2 = confusion_matrix(yb, (q2 >= th).astype(int), labels=[0, 1]).ravel()
            acc["recall_non_n"].append(tp2 / max(tp2 + fn2, 1) - tp1 / max(tp1 + fn1, 1))
            acc["specificity_n"].append(tn2 / max(tn2 + fp2, 1) - tn1 / max(tn1 + fp1, 1))
        for k in keys:
            deltas[k].append(float(np.mean(acc[k])))

    out = {}
    for k, vals in deltas.items():
        arr = np.array(vals, dtype=np.float64)
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        out[k] = {"mean_delta": float(np.mean(arr)), "ci95_low": lo, "ci95_high": hi, "excludes_zero": bool(lo > 0 or hi < 0)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=500)
    args = parser.parse_args()

    with open(SPLIT_CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rules = cfg["evaluation_rules"]
    pt_cfg = PanTompkinsConfig()

    test_records = patient_test_records(cfg)
    print(f"Building E2 streaming dataset on TEST ({len(test_records)} records)...", flush=True)
    e2_test = build_e2_dataset(test_records, rules, pt_cfg)
    print(
        f"E2 TEST: matched={len(e2_test['y2_matched'])}, detector_FP={e2_test['n_fp']}, "
        f"detector_FN={e2_test['n_fn']} {e2_test['fn_counts_by_class']}",
        flush=True,
    )

    # Load native VAL (for frozen thresholds) & E1 TEST (for exact paired E2 - E1 bootstrap)
    val_e0 = np.load(ROOT / "data" / "processed" / "val.npz", allow_pickle=False)
    val_e1 = np.load(ROOT / "data" / "processed_causal" / "val.npz", allow_pickle=False)
    test_e1 = np.load(ROOT / "data" / "processed_causal" / "test.npz", allow_pickle=False)

    val_e1_rr = compute_causal_rr_features(val_e1["record_ids"], val_e1["beat_indices"])
    test_e1_rr = compute_causal_rr_features(test_e1["record_ids"], test_e1["beat_indices"])

    # Filter VAL by settle_samples for consistency with Phase B
    settle = int(rules["start_exclude_samples"])
    v_mask0 = val_e0["beat_indices"] >= settle
    v_mask1 = val_e1["beat_indices"] >= settle

    # Pair E2 matched beats to exact E1 TEST beats by (record_id, gt_beat_index)
    e1_map = {(int(r), int(b)): i for i, (r, b) in enumerate(zip(test_e1["record_ids"], test_e1["beat_indices"]))}
    e1_pair_idx = np.array(
        [e1_map[(int(r), int(b))] for r, b in zip(e2_test["rec_matched"], e2_test["gt_pos_matched"])],
        dtype=np.int64,
    )
    X_e1_paired = test_e1["X"][e1_pair_idx].astype(np.float32)
    RR_e1_paired = test_e1_rr[e1_pair_idx].astype(np.float32)

    families = [
        ("M0", "cnn1d_binary_dsB_kd_best_seed{seed}.pt", "e0", False),
        ("M1_KD", "cnn1d_binary_dsB_kd_causal_best_seed{seed}.pt", "e1", False),
        ("M1_noKD", "cnn1d_binary_dsB_nokd_causal_best_seed{seed}.pt", "e1", False),
        ("M3_RR", "cnn1d_binary_dsB_rr_causal_best_seed{seed}.pt", "e1", True),
    ]

    report = {
        "generated_at": datetime.now().isoformat(),
        "e2_dataset_stats": {
            "n_matched": int(len(e2_test["y2_matched"])),
            "n_detector_fp": e2_test["n_fp"],
            "n_detector_fn": e2_test["n_fn"],
            "fn_by_class": e2_test["fn_counts_by_class"],
        },
        "models": {},
    }

    print("\n=== E2 (Causal SOS + Pan-Tompkins R) vs E1 (Oracle R) — TEST 3 Seeds ===")
    for name, pat, val_src, use_rr in families:
        per_seed_e2 = {}
        per_seed_e1 = {}
        p_e1_list, p_e2_list, th_list = [], [], []

        for s in SEEDS:
            ckpt = ROOT / "checkpoints" / pat.format(seed=s)
            if val_src == "e0":
                pv = predict_probs(ckpt, val_e0["X"][v_mask0].astype(np.float32), use_rr=False)
                yv2 = (val_e0["y"][v_mask0] > 0).astype(np.int64)
            else:
                pv = predict_probs(ckpt, val_e1["X"][v_mask1].astype(np.float32), val_e1_rr[v_mask1], use_rr=use_rr)
                yv2 = (val_e1["y"][v_mask1] > 0).astype(np.int64)
            th = find_youden_j_th(yv2, pv)

            p_e1 = predict_probs(ckpt, X_e1_paired, RR_e1_paired, use_rr=use_rr)
            p_e2 = predict_probs(ckpt, e2_test["X_matched"], e2_test["RR_matched"], use_rr=use_rr)
            p_fp = predict_probs(ckpt, e2_test["X_fp"], e2_test["RR_fp"], use_rr=use_rr)

            per_seed_e1[str(s)] = compute_e2_metrics(e2_test, p_e1, np.empty((0,), dtype=np.float32), th)
            per_seed_e2[str(s)] = compute_e2_metrics(e2_test, p_e2, p_fp, th)
            p_e1_list.append(p_e1)
            p_e2_list.append(p_e2)
            th_list.append(th)

        def _agg(d, *, include_detector):
            keys = [
                "pr_auc", "auroc", "recall_non_n_matched",
                "specificity_n_matched", "subclass_S_all", "subclass_S_no232",
                "subclass_S_macro_no232", "s_auroc_no232", "subclass_V", "subclass_F",
            ]
            if include_detector:
                keys.extend(("recall_non_n_e2e", "detector_fp_classified_non_n"))
            return {
                k: {"mean": float(np.mean([d[str(s)][k] for s in SEEDS])), "std": float(np.std([d[str(s)][k] for s in SEEDS], ddof=0))}
                for k in keys
            }

        # E1 predictions here cover only the annotation beats matched by the E2 detector.
        e1_sum = _agg(per_seed_e1, include_detector=False)
        e2_sum = _agg(per_seed_e2, include_detector=True)
        boot = record_bootstrap_e2_minus_e1(
            e2_test["rec_matched"], e2_test["y2_matched"], p_e1_list, p_e2_list, th_list, n_boot=args.n_boot
        )
        report["models"][name] = {
            "e1_paired_summary": e1_sum,
            "e2_summary": e2_sum,
            "e2_per_seed": per_seed_e2,
            "bootstrap_E2_minus_E1": boot,
        }

        print(
            f"\n[{name:8s}]"
            f"\n  E1 (oracle): PR-AUC={e1_sum['pr_auc']['mean']:.4f}+/-{e1_sum['pr_auc']['std']:.3f} | "
            f"AUROC={e1_sum['auroc']['mean']:.4f}+/-{e1_sum['auroc']['std']:.3f} | "
            f"Rec={e1_sum['recall_non_n_matched']['mean']*100:.2f}% | Spec={e1_sum['specificity_n_matched']['mean']*100:.2f}% | "
            f"S(no232)={e1_sum['subclass_S_no232']['mean']*100:.1f}% V={e1_sum['subclass_V']['mean']*100:.1f}% F={e1_sum['subclass_F']['mean']*100:.1f}%"
            f"\n  E2 (PT det): PR-AUC={e2_sum['pr_auc']['mean']:.4f}+/-{e2_sum['pr_auc']['std']:.3f} | "
            f"AUROC={e2_sum['auroc']['mean']:.4f}+/-{e2_sum['auroc']['std']:.3f} | "
            f"Rec(m/e2e)={e2_sum['recall_non_n_matched']['mean']*100:.2f}%/{e2_sum['recall_non_n_e2e']['mean']*100:.2f}% | "
            f"Spec={e2_sum['specificity_n_matched']['mean']*100:.2f}% | "
            f"S(no232)={e2_sum['subclass_S_no232']['mean']*100:.1f}% V={e2_sum['subclass_V']['mean']*100:.1f}% F={e2_sum['subclass_F']['mean']*100:.1f}% | "
            f"FP_det->nonN={e2_sum['detector_fp_classified_non_n']['mean']:.0f}/{e2_test['n_fp']}"
        )
        for k, v in boot.items():
            print(f"    Delta(E2-E1) {k:14s}: {v['mean_delta']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] excl_0={v['excludes_zero']}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
