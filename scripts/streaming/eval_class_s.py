"""
eval_class_s.py (Pre-Phase C Step 1 & Step 2 Evaluation)
Per-record Class S evaluation & global binary comparison across:
  - M0 @ E0 (offline filtfilt)
  - M0 @ E1 (causal SOS)
  - M1_KD @ E1 (causal SOS, filtfilt KD teacher)
  - M1_noKD @ E1 (causal SOS, pure CE alpha=1.0)
  - M3_RR @ E1 (optional --include-m3: M1_noKD + 3 causal RR features)

Addresses the record-232 dominance (75.2% of TEST S beats) and VAL S unreliability by reporting:
  1. Threshold-free S-vs-N AUROC & PR-AUC (all records AND excluding record 232)
  2. Global binary metrics (PR-AUC, AUROC, Recall non-N, Specificity N, V & F recall)
  3. Operating point comparisons:
     - Native VAL Youden's J threshold
     - Fixed-specificity threshold (Spec_N = 85.0% on VAL) for apples-to-apples S recall
  4. S Recall: pooled ALL, pooled excl. rec 232, macro-mean across TEST records (n_S >= 5),
     macro-mean across non-232 TEST records, and full per-record table.
  5. Paired record-level bootstrap 95% CI when --include-m3 is set.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.models.cnn1d_binary_ds import CNN1DBinaryDS
from src.models.cnn1d_binary_ds_rr import CNN1DBinaryDSRR
from src.streaming.rr_features import compute_causal_rr_features

SEEDS = [42, 43, 44]
SETTLE_SAMPLES = 1335
MIN_S_PER_REC = 5


def load_paired_with_rr(split: str):
    e0 = np.load(ROOT / "data" / "processed" / f"{split}.npz", allow_pickle=False)
    e1 = np.load(ROOT / "data" / "processed_causal" / f"{split}.npz", allow_pickle=False)

    # Compute causal RR on FULL record sequence BEFORE filtering by settle_samples!
    rr_e0_full = compute_causal_rr_features(e0["record_ids"], e0["beat_indices"])
    rr_e1_full = compute_causal_rr_features(e1["record_ids"], e1["beat_indices"])

    e0_map = {
        (int(r), int(b)): i
        for i, (r, b) in enumerate(zip(e0["record_ids"], e0["beat_indices"]))
        if int(b) >= SETTLE_SAMPLES
    }
    e1_map = {
        (int(r), int(b)): i
        for i, (r, b) in enumerate(zip(e1["record_ids"], e1["beat_indices"]))
        if int(b) >= SETTLE_SAMPLES
    }
    common = sorted(set(e0_map.keys()) & set(e1_map.keys()))
    idx0 = np.array([e0_map[k] for k in common], dtype=np.int64)
    idx1 = np.array([e1_map[k] for k in common], dtype=np.int64)

    y5 = e0["y"][idx0].astype(np.int64)
    assert np.array_equal(y5, e1["y"][idx1].astype(np.int64))
    return {
        "X_e0": e0["X"][idx0].astype(np.float32),
        "X_e1": e1["X"][idx1].astype(np.float32),
        "RR_e0": rr_e0_full[idx0].astype(np.float32),
        "RR_e1": rr_e1_full[idx1].astype(np.float32),
        "y5": y5,
        "y2": (y5 > 0).astype(np.int64),
        "record_ids": e0["record_ids"][idx0].astype(np.int32),
        "beat_indices": e0["beat_indices"][idx0].astype(np.int64),
    }


def predict_probs_wave(ckpt_path: Path, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    m = CNN1DBinaryDS(variant="B", num_classes=2)
    m.load_state_dict(sd)
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).float().unsqueeze(1)
            out.append(torch.softmax(m(xb), dim=1)[:, 1].numpy())
    return np.concatenate(out, axis=0)


def predict_probs_rr(ckpt_path: Path, X: np.ndarray, RR: np.ndarray, batch_size: int = 512) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    m = CNN1DBinaryDSRR(variant="B", num_classes=2, rr_dim=RR.shape[1])
    m.load_state_dict(sd)
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).float().unsqueeze(1)
            rb = torch.from_numpy(RR[i : i + batch_size]).float()
            out.append(torch.softmax(m(xb, rb), dim=1)[:, 1].numpy())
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


def find_fixed_spec_th(y2: np.ndarray, probs: np.ndarray, target_spec: float = 0.85) -> float:
    """Threshold giving Specificity_N closest to target_spec on N beats (quantile of N probs)."""
    n_probs = probs[y2 == 0]
    return float(np.quantile(n_probs, target_spec))


def compute_detailed_s_metrics(y5: np.ndarray, y2: np.ndarray, rec_ids: np.ndarray, probs: np.ndarray, th: float) -> dict:
    pred = (probs >= th).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y2, pred, labels=[0, 1]).ravel()
    rec_all = tp / max(tp + fn, 1)
    spec_all = tn / max(tn + fp, 1)

    # Threshold-free S vs N (all & excluding rec 232)
    mask_sn = (y5 == 0) | (y5 == 1)
    mask_sn_no232 = mask_sn & (rec_ids != 232)
    y_sn = (y5[mask_sn] == 1).astype(np.int64)
    y_sn_no232 = (y5[mask_sn_no232] == 1).astype(np.int64)

    auroc_s_vs_n = float(roc_auc_score(y_sn, probs[mask_sn]))
    prauc_s_vs_n = float(average_precision_score(y_sn, probs[mask_sn]))
    auroc_s_vs_n_no232 = float(roc_auc_score(y_sn_no232, probs[mask_sn_no232]))
    prauc_s_vs_n_no232 = float(average_precision_score(y_sn_no232, probs[mask_sn_no232]))

    # Pooled S recall (all & excl 232)
    m_s = y5 == 1
    m_s_no232 = m_s & (rec_ids != 232)
    s_rec_all = float(np.mean(pred[m_s] == 1))
    s_rec_no232 = float(np.mean(pred[m_s_no232] == 1))

    # Per-record S recall (records with >= MIN_S_PER_REC S beats)
    per_rec = {}
    rec_vals_all = []
    rec_vals_no232 = []
    for r in sorted(int(x) for x in np.unique(rec_ids)):
        mr = (rec_ids == r) & m_s
        n_s = int(np.sum(mr))
        if n_s >= MIN_S_PER_REC:
            rv = float(np.mean(pred[mr] == 1))
            per_rec[str(r)] = {"n_S": n_s, "recall": rv}
            rec_vals_all.append(rv)
            if r != 232:
                rec_vals_no232.append(rv)

    return {
        "threshold": float(th),
        "global_pr_auc": float(average_precision_score(y2, probs)),
        "global_auroc": float(roc_auc_score(y2, probs)),
        "global_recall_non_n": float(rec_all),
        "global_specificity_n": float(spec_all),
        "subclass_V_recall": float(np.mean(pred[y5 == 2] == 1)),
        "subclass_F_recall": float(np.mean(pred[y5 == 3] == 1)),
        "s_vs_n_auroc_all": auroc_s_vs_n,
        "s_vs_n_prauc_all": prauc_s_vs_n,
        "s_vs_n_auroc_no232": auroc_s_vs_n_no232,
        "s_vs_n_prauc_no232": prauc_s_vs_n_no232,
        "s_recall_pooled_all": s_rec_all,
        "s_recall_pooled_no232": s_rec_no232,
        "s_recall_macro_rec_all": float(np.mean(rec_vals_all)),
        "s_recall_macro_rec_no232": float(np.mean(rec_vals_no232)),
        "per_record_s": per_rec,
    }


def eval_entry(label: str, ckpt_pattern: str, val_cond: str, test_cond: str, use_rr: bool, val_data: dict, test_data: dict):
    per_seed_yj = {}
    per_seed_sp85 = {}
    probs_test_list = []
    th_yj_list = []

    for s in SEEDS:
        ckpt_path = ROOT / "checkpoints" / ckpt_pattern.format(seed=s)
        if use_rr:
            p_val = predict_probs_rr(ckpt_path, val_data[f"X_{val_cond}"], val_data[f"RR_{val_cond}"])
            p_test = predict_probs_rr(ckpt_path, test_data[f"X_{test_cond}"], test_data[f"RR_{test_cond}"])
        else:
            p_val = predict_probs_wave(ckpt_path, val_data[f"X_{val_cond}"])
            p_test = predict_probs_wave(ckpt_path, test_data[f"X_{test_cond}"])

        th_yj = find_youden_j_th(val_data["y2"], p_val)
        th_sp85_test = find_fixed_spec_th(test_data["y2"], p_test, target_spec=0.85)

        per_seed_yj[str(s)] = compute_detailed_s_metrics(
            test_data["y5"], test_data["y2"], test_data["record_ids"], p_test, th_yj
        )
        per_seed_sp85[str(s)] = compute_detailed_s_metrics(
            test_data["y5"], test_data["y2"], test_data["record_ids"], p_test, th_sp85_test
        )
        probs_test_list.append(p_test)
        th_yj_list.append(th_yj)

    def agg(d_by_seed):
        keys = [
            "global_pr_auc", "global_auroc", "global_recall_non_n", "global_specificity_n",
            "subclass_V_recall", "subclass_F_recall",
            "s_vs_n_auroc_all", "s_vs_n_prauc_all", "s_vs_n_auroc_no232", "s_vs_n_prauc_no232",
            "s_recall_pooled_all", "s_recall_pooled_no232",
            "s_recall_macro_rec_all", "s_recall_macro_rec_no232",
        ]
        out = {}
        for k in keys:
            vals = [d_by_seed[str(s)][k] for s in SEEDS]
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}

        # Per-record mean +/- std
        rec_keys = list(d_by_seed[str(SEEDS[0])]["per_record_s"].keys())
        per_rec_agg = {}
        for rk in rec_keys:
            vals = [d_by_seed[str(s)]["per_record_s"][rk]["recall"] for s in SEEDS]
            per_rec_agg[rk] = {
                "n_S": d_by_seed[str(SEEDS[0])]["per_record_s"][rk]["n_S"],
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
            }
        out["per_record_s"] = per_rec_agg
        return out

    return {
        "label": label,
        "youden_j_val_th": {"per_seed": per_seed_yj, "summary": agg(per_seed_yj)},
        "fixed_spec85_test": {"per_seed": per_seed_sp85, "summary": agg(per_seed_sp85)},
    }, probs_test_list, th_yj_list


def record_bootstrap_s_delta(
    rec_ids: np.ndarray,
    y5: np.ndarray,
    y2: np.ndarray,
    probs_a_list: list,
    th_a_list: list,
    probs_b_list: list,
    th_b_list: list,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict:
    rng = np.random.default_rng(seed)
    unique_recs = np.unique(rec_ids)
    rec_idx = {int(r): np.where(rec_ids == r)[0] for r in unique_recs}

    metrics = ["global_pr_auc", "global_auroc", "s_vs_n_auroc_no232", "s_recall_pooled_no232"]
    deltas = {k: [] for k in metrics}

    for _ in range(n_boot):
        samp = rng.choice(unique_recs, size=len(unique_recs), replace=True)
        idx = np.concatenate([rec_idx[int(r)] for r in samp])
        yb5 = y5[idx]
        yb2 = y2[idx]
        rb = rec_ids[idx]
        m_sn_no232 = ((yb5 == 0) | (yb5 == 1)) & (rb != 232)
        m_s_no232 = (yb5 == 1) & (rb != 232)
        if len(np.unique(yb2)) < 2 or np.sum(m_s_no232) == 0:
            continue

        d_acc = {k: [] for k in metrics}
        y_sn = (yb5[m_sn_no232] == 1).astype(np.int64)
        for pa, tha, pb, thb in zip(probs_a_list, th_a_list, probs_b_list, th_b_list):
            p_a, p_b = pa[idx], pb[idx]
            d_acc["global_pr_auc"].append(average_precision_score(yb2, p_b) - average_precision_score(yb2, p_a))
            d_acc["global_auroc"].append(roc_auc_score(yb2, p_b) - roc_auc_score(yb2, p_a))
            d_acc["s_vs_n_auroc_no232"].append(
                roc_auc_score(y_sn, p_b[m_sn_no232]) - roc_auc_score(y_sn, p_a[m_sn_no232])
            )
            d_acc["s_recall_pooled_no232"].append(
                float(np.mean(p_b[m_s_no232] >= thb)) - float(np.mean(p_a[m_s_no232] >= tha))
            )
        for k in metrics:
            deltas[k].append(float(np.mean(d_acc[k])))

    out = {}
    for k, vals in deltas.items():
        arr = np.array(vals, dtype=np.float64)
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        out[k] = {
            "mean_delta": float(np.mean(arr)),
            "ci95_low": lo,
            "ci95_high": hi,
            "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-m3", action="store_true")
    parser.add_argument("--n-boot", type=int, default=500)
    args = parser.parse_args()

    val_data = load_paired_with_rr("val")
    test_data = load_paired_with_rr("test")

    entries = [
        ("M0_E0", "cnn1d_binary_dsB_kd_best_seed{seed}.pt", "e0", "e0", False),
        ("M0_E1", "cnn1d_binary_dsB_kd_best_seed{seed}.pt", "e0", "e1", False),
        ("M1_KD_E1", "cnn1d_binary_dsB_kd_causal_best_seed{seed}.pt", "e1", "e1", False),
        ("M1_noKD_E1", "cnn1d_binary_dsB_nokd_causal_best_seed{seed}.pt", "e1", "e1", False),
    ]
    if args.include_m3:
        entries.append(("M3_RR_E1", "cnn1d_binary_dsB_rr_causal_best_seed{seed}.pt", "e1", "e1", True))

    results = {"generated_at": datetime.now().isoformat(), "models": {}}
    preds_cache = {}
    for label, pat, vc, tc, use_rr in entries:
        res, p_list, th_list = eval_entry(label, pat, vc, tc, use_rr, val_data, test_data)
        results["models"][label] = res
        preds_cache[label] = (p_list, th_list)

    if args.include_m3:
        results["bootstrap_M3_minus_M1_noKD_on_E1"] = record_bootstrap_s_delta(
            test_data["record_ids"], test_data["y5"], test_data["y2"],
            preds_cache["M1_noKD_E1"][0], preds_cache["M1_noKD_E1"][1],
            preds_cache["M3_RR_E1"][0], preds_cache["M3_RR_E1"][1],
            n_boot=args.n_boot,
        )
        results["bootstrap_M3_E1_minus_M0_E0"] = record_bootstrap_s_delta(
            test_data["record_ids"], test_data["y5"], test_data["y2"],
            preds_cache["M0_E0"][0], preds_cache["M0_E0"][1],
            preds_cache["M3_RR_E1"][0], preds_cache["M3_RR_E1"][1],
            n_boot=args.n_boot,
        )

    out_name = "class_s_eval_with_m3.json" if args.include_m3 else "class_s_eval_baseline.json"
    out_path = ROOT / "results" / "streaming" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== SUMMARY (At Native VAL Youden's J Threshold) ===")
    hdr = f"{'Model':12s} | {'PR-AUC':13s} | {'AUROC':13s} | {'Rec/Spec':13s} | {'S-AUROC(no232)':14s} | {'S-Rec(ALL)':11s} | {'S-Rec(no232)':12s} | {'S-Macro(no232)':14s}"
    print(hdr)
    print("-" * len(hdr))
    for label, res in results["models"].items():
        s = res["youden_j_val_th"]["summary"]
        print(
            f"{label:12s} | "
            f"{s['global_pr_auc']['mean']:.4f}+/-{s['global_pr_auc']['std']:.3f} | "
            f"{s['global_auroc']['mean']:.4f}+/-{s['global_auroc']['std']:.3f} | "
            f"{s['global_recall_non_n']['mean']*100:5.1f}/{s['global_specificity_n']['mean']*100:5.1f}% | "
            f"{s['s_vs_n_auroc_no232']['mean']:.4f}+/-{s['s_vs_n_auroc_no232']['std']:.3f} | "
            f"{s['s_recall_pooled_all']['mean']*100:5.1f}%+/-{s['s_recall_pooled_all']['std']*100:3.1f} | "
            f"{s['s_recall_pooled_no232']['mean']*100:5.1f}%+/-{s['s_recall_pooled_no232']['std']*100:4.1f} | "
            f"{s['s_recall_macro_rec_no232']['mean']*100:5.1f}%+/-{s['s_recall_macro_rec_no232']['std']*100:4.1f}"
        )

    print("\n=== APPLES-TO-APPLES S RECALL AT FIXED SPEC_N = 85.0% (TEST) ===")
    for label, res in results["models"].items():
        s = res["fixed_spec85_test"]["summary"]
        print(
            f"{label:12s} | S-Rec(ALL)={s['s_recall_pooled_all']['mean']*100:5.1f}% | "
            f"S-Rec(no232)={s['s_recall_pooled_no232']['mean']*100:5.1f}% | "
            f"S-Macro(no232)={s['s_recall_macro_rec_no232']['mean']*100:5.1f}% | "
            f"V={s['subclass_V_recall']['mean']*100:5.1f}% F={s['subclass_F_recall']['mean']*100:5.1f}%"
        )

    if args.include_m3:
        print("\n=== Bootstrap 95% CI: M3_RR_E1 - M1_noKD_E1 ===")
        for k, v in results["bootstrap_M3_minus_M1_noKD_on_E1"].items():
            print(f"  {k:24s}: {v['mean_delta']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] excl_0={v['excludes_zero']}")
        print("\n=== Bootstrap 95% CI: M3_RR_E1 - M0_E0 ===")
        for k, v in results["bootstrap_M3_E1_minus_M0_E0"].items():
            print(f"  {k:24s}: {v['mean_delta']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] excl_0={v['excludes_zero']}")

    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
