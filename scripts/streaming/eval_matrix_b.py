"""
eval_matrix_b.py (Phase B4 & B8)
Evaluate M0 (and M1 when available) across E0 (offline filtfilt) and E1 (causal SOS +2 samp)
on paired settled beats (r_pos >= settle_samples = 1335).
Computes:
  - Per-seed and 3-seed Mean +/- Std (ddof=0) on VAL and TEST
  - Per-subclass recall (S, V, F, Q)
  - Paired record-level bootstrap 95% CI (1,000 resamples over 22 TEST records)
    for delta(E1 - E0) and delta(M1 - M0), applying Plan Section 3.3 decision rule.
"""
import argparse
import hashlib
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

SEEDS = [42, 43, 44]
SETTLE_SAMPLES = 1335
CLASS_NAMES_5 = ["N", "S", "V", "F", "Q"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_paired_splits(split: str, settle_samples: int = SETTLE_SAMPLES):
    e0 = np.load(ROOT / "data" / "processed" / f"{split}.npz", allow_pickle=False)
    e1 = np.load(ROOT / "data" / "processed_causal" / f"{split}.npz", allow_pickle=False)

    # Index by (record_id, beat_index) to guarantee 1-to-1 paired comparison
    e0_map = {
        (int(r), int(b)): i
        for i, (r, b) in enumerate(zip(e0["record_ids"], e0["beat_indices"]))
        if int(b) >= settle_samples
    }
    e1_map = {
        (int(r), int(b)): i
        for i, (r, b) in enumerate(zip(e1["record_ids"], e1["beat_indices"]))
        if int(b) >= settle_samples
    }
    common_keys = sorted(set(e0_map.keys()) & set(e1_map.keys()))
    idx0 = np.array([e0_map[k] for k in common_keys], dtype=np.int64)
    idx1 = np.array([e1_map[k] for k in common_keys], dtype=np.int64)

    y5 = e0["y"][idx0].astype(np.int64)
    assert np.array_equal(y5, e1["y"][idx1].astype(np.int64)), "Label mismatch in paired beats!"
    rec_ids = e0["record_ids"][idx0].astype(np.int32)
    beat_idx = e0["beat_indices"][idx0].astype(np.int64)

    return {
        "X_e0": e0["X"][idx0].astype(np.float32),
        "X_e1": e1["X"][idx1].astype(np.float32),
        "y5": y5,
        "y2": (y5 > 0).astype(np.int64),
        "record_ids": rec_ids,
        "beat_indices": beat_idx,
        "n_e0_raw": int(len(e0["y"])),
        "n_e1_raw": int(len(e1["y"])),
        "n_paired_settled": int(len(y5)),
    }


def predict_probs(ckpt_path: Path, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = CNN1DBinaryDS(variant="B", num_classes=2)
    model.load_state_dict(state_dict)
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).float().unsqueeze(1)
            p1 = torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy()
            probs.append(p1)
    return np.concatenate(probs, axis=0)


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


def compute_metrics(y5: np.ndarray, y2: np.ndarray, probs: np.ndarray, th: float) -> dict:
    pred = (probs >= th).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y2, pred, labels=[0, 1]).ravel()
    rec = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    sub = {}
    for c in range(1, 5):
        m = y5 == c
        nc = int(np.sum(m))
        sub[CLASS_NAMES_5[c]] = float(np.sum(pred[m] == 1) / nc) if nc > 0 else None
    return {
        "threshold": th,
        "pr_auc": float(average_precision_score(y2, probs)),
        "auroc": float(roc_auc_score(y2, probs)),
        "recall_non_n": float(rec),
        "specificity_n": float(spec),
        "precision_non_n": float(tp / max(tp + fp, 1)),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "subclass_S_recall": sub["S"],
        "subclass_V_recall": sub["V"],
        "subclass_F_recall": sub["F"],
        "subclass_Q_recall": sub["Q"],
    }


def record_bootstrap_ci(
    record_ids: np.ndarray,
    y2: np.ndarray,
    probs_a_by_seed: list,
    th_a_by_seed: list,
    probs_b_by_seed: list,
    th_b_by_seed: list,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict:
    """
    Paired record-level bootstrap 95% CI for delta = B - A (averaged across the 3 seeds).
    """
    rng = np.random.default_rng(seed)
    unique_recs = np.unique(record_ids)
    rec_indices = {int(r): np.where(record_ids == r)[0] for r in unique_recs}

    deltas = {"pr_auc": [], "auroc": [], "recall_non_n": [], "specificity_n": []}
    for _ in range(n_boot):
        sampled = rng.choice(unique_recs, size=len(unique_recs), replace=True)
        idx = np.concatenate([rec_indices[int(r)] for r in sampled])
        yb = y2[idx]
        if len(np.unique(yb)) < 2:
            continue

        d_pr, d_au, d_rec, d_spec = [], [], [], []
        for pa, tha, pb, thb in zip(probs_a_by_seed, th_a_by_seed, probs_b_by_seed, th_b_by_seed):
            p_a = pa[idx]
            p_b = pb[idx]
            d_pr.append(average_precision_score(yb, p_b) - average_precision_score(yb, p_a))
            d_au.append(roc_auc_score(yb, p_b) - roc_auc_score(yb, p_a))

            pred_a = (p_a >= tha).astype(np.int64)
            pred_b = (p_b >= thb).astype(np.int64)
            tna, fpa, fna, tpa = confusion_matrix(yb, pred_a, labels=[0, 1]).ravel()
            tnb, fpb, fnb, tpb = confusion_matrix(yb, pred_b, labels=[0, 1]).ravel()
            d_rec.append(tpb / max(tpb + fnb, 1) - tpa / max(tpa + fna, 1))
            d_spec.append(tnb / max(tnb + fpb, 1) - tna / max(tna + fpa, 1))

        deltas["pr_auc"].append(float(np.mean(d_pr)))
        deltas["auroc"].append(float(np.mean(d_au)))
        deltas["recall_non_n"].append(float(np.mean(d_rec)))
        deltas["specificity_n"].append(float(np.mean(d_spec)))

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


def eval_model_family(name: str, ckpt_pattern: str, val_data: dict, test_data: dict):
    """
    Evaluate 3 seeds of a model family on E0 and E1.
    Operating threshold is selected on VAL of the model's native training condition:
      - For M0 (trained on E0): VAL threshold chosen on E0 (fixed) — also compute E1-recalibrated for diagnostics.
      - For M1 (trained on E1): VAL threshold chosen on E1 (fixed) — also compute E0-recalibrated for diagnostics.
    """
    native_cond = "e0" if name == "M0" else "e1"
    results = {"checkpoints": [], "e0": {}, "e1": {}}
    raw_preds = {"e0": {"probs": [], "ths": []}, "e1": {"probs": [], "ths": []}}

    for s in SEEDS:
        ckpt_path = ROOT / "checkpoints" / ckpt_pattern.format(seed=s)
        results["checkpoints"].append({
            "seed": s,
            "path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(ckpt_path),
        })

        # Select operating threshold on native VAL condition (fair, no test leakage)
        val_probs_native = predict_probs(ckpt_path, val_data[f"X_{native_cond}"])
        th_native = find_youden_j_th(val_data["y2"], val_probs_native)

        for cond in ("e0", "e1"):
            test_probs = predict_probs(ckpt_path, test_data[f"X_{cond}"])
            m = compute_metrics(test_data["y5"], test_data["y2"], test_probs, th_native)
            results[cond][str(s)] = m
            raw_preds[cond]["probs"].append(test_probs)
            raw_preds[cond]["ths"].append(th_native)

    # Aggregate 3-seed mean +/- std
    for cond in ("e0", "e1"):
        agg = {}
        for k in ("pr_auc", "auroc", "recall_non_n", "specificity_n", "subclass_S_recall", "subclass_V_recall", "subclass_F_recall"):
            vals = [results[cond][str(s)][k] for s in SEEDS]
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
        results[f"{cond}_summary"] = agg

    return results, raw_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-m1", action="store_true", help="Also evaluate M1 (Phase B8)")
    parser.add_argument("--include-m1-nokd", action="store_true", help="Also evaluate M1_noKD ablation (alpha=1.0)")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    val_data = load_paired_splits("val", SETTLE_SAMPLES)
    test_data = load_paired_splits("test", SETTLE_SAMPLES)

    print(
        f"Paired settled beats (r_pos >= {SETTLE_SAMPLES}): "
        f"VAL={val_data['n_paired_settled']}/{val_data['n_e0_raw']}, "
        f"TEST={test_data['n_paired_settled']}/{test_data['n_e0_raw']}"
    )

    m0_res, m0_preds = eval_model_family("M0", "cnn1d_binary_dsB_kd_best_seed{seed}.pt", val_data, test_data)

    report = {
        "generated_at": datetime.now().isoformat(),
        "settle_samples": SETTLE_SAMPLES,
        "paired_counts": {
            "val": val_data["n_paired_settled"],
            "test": test_data["n_paired_settled"],
        },
        "M0": m0_res,
        "bootstrap_M0_E1_minus_E0": record_bootstrap_ci(
            test_data["record_ids"],
            test_data["y2"],
            m0_preds["e0"]["probs"],
            m0_preds["e0"]["ths"],
            m0_preds["e1"]["probs"],
            m0_preds["e1"]["ths"],
            n_boot=args.n_boot,
        ),
    }

    print("\n=== M0 (Trained on E0 filtfilt) — TEST Paired Settled Beats ===")
    for cond in ("e0", "e1"):
        s = m0_res[f"{cond}_summary"]
        print(
            f"  M0 @ {cond.upper()}: PR-AUC={s['pr_auc']['mean']:.4f}+/-{s['pr_auc']['std']:.4f} | "
            f"AUROC={s['auroc']['mean']:.4f}+/-{s['auroc']['std']:.4f} | "
            f"Rec={s['recall_non_n']['mean']*100:.2f}%+/-{s['recall_non_n']['std']*100:.2f}% | "
            f"Spec={s['specificity_n']['mean']*100:.2f}%+/-{s['specificity_n']['std']*100:.2f}% | "
            f"S={s['subclass_S_recall']['mean']*100:.2f}% V={s['subclass_V_recall']['mean']*100:.2f}% F={s['subclass_F_recall']['mean']*100:.2f}%"
        )

    b_m0 = report["bootstrap_M0_E1_minus_E0"]
    print("  M0 Delta (E1 - E0) 95% Record-Bootstrap CI:")
    for k, v in b_m0.items():
        print(f"    {k:15s}: {v['mean_delta']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] excl_0={v['excludes_zero']}")

    if args.include_m1:
        m1_res, m1_preds = eval_model_family(
            "M1", "cnn1d_binary_dsB_kd_causal_best_seed{seed}.pt", val_data, test_data
        )
        report["M1"] = m1_res
        report["bootstrap_M1_minus_M0_on_E1"] = record_bootstrap_ci(
            test_data["record_ids"],
            test_data["y2"],
            m0_preds["e1"]["probs"],
            m0_preds["e1"]["ths"],
            m1_preds["e1"]["probs"],
            m1_preds["e1"]["ths"],
            n_boot=args.n_boot,
        )
        report["bootstrap_M1_minus_M0_on_E0"] = record_bootstrap_ci(
            test_data["record_ids"],
            test_data["y2"],
            m0_preds["e0"]["probs"],
            m0_preds["e0"]["ths"],
            m1_preds["e0"]["probs"],
            m1_preds["e0"]["ths"],
            n_boot=args.n_boot,
        )
        print("\n=== M1 (Trained on E1 causal SOS) — TEST Paired Settled Beats ===")
        for cond in ("e0", "e1"):
            s = m1_res[f"{cond}_summary"]
            print(
                f"  M1 @ {cond.upper()}: PR-AUC={s['pr_auc']['mean']:.4f}+/-{s['pr_auc']['std']:.4f} | "
                f"AUROC={s['auroc']['mean']:.4f}+/-{s['auroc']['std']:.4f} | "
                f"Rec={s['recall_non_n']['mean']*100:.2f}%+/-{s['recall_non_n']['std']*100:.2f}% | "
                f"Spec={s['specificity_n']['mean']*100:.2f}%+/-{s['specificity_n']['std']*100:.2f}% | "
                f"S={s['subclass_S_recall']['mean']*100:.2f}% V={s['subclass_V_recall']['mean']*100:.2f}% F={s['subclass_F_recall']['mean']*100:.2f}%"
            )
        print("  M1 - M0 on E1 (Causal) 95% Record-Bootstrap CI:")
        for k, v in report["bootstrap_M1_minus_M0_on_E1"].items():
            print(f"    {k:15s}: {v['mean_delta']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] excl_0={v['excludes_zero']}")

    if args.include_m1_nokd:
        m1nk_res, m1nk_preds = eval_model_family(
            "M1_noKD", "cnn1d_binary_dsB_nokd_causal_best_seed{seed}.pt", val_data, test_data
        )
        report["M1_noKD"] = m1nk_res
        report["bootstrap_M1_noKD_minus_M0_on_E1"] = record_bootstrap_ci(
            test_data["record_ids"],
            test_data["y2"],
            m0_preds["e1"]["probs"],
            m0_preds["e1"]["ths"],
            m1nk_preds["e1"]["probs"],
            m1nk_preds["e1"]["ths"],
            n_boot=args.n_boot,
        )
        if args.include_m1:
            report["bootstrap_M1_noKD_minus_M1_KD_on_E1"] = record_bootstrap_ci(
                test_data["record_ids"],
                test_data["y2"],
                m1_preds["e1"]["probs"],
                m1_preds["e1"]["ths"],
                m1nk_preds["e1"]["probs"],
                m1nk_preds["e1"]["ths"],
                n_boot=args.n_boot,
            )
        print("\n=== M1_noKD (Trained on E1 causal SOS, alpha=1.0, NO filtfilt teacher) — TEST ===")
        for cond in ("e0", "e1"):
            s = m1nk_res[f"{cond}_summary"]
            print(
                f"  M1_noKD @ {cond.upper()}: PR-AUC={s['pr_auc']['mean']:.4f}+/-{s['pr_auc']['std']:.4f} | "
                f"AUROC={s['auroc']['mean']:.4f}+/-{s['auroc']['std']:.4f} | "
                f"Rec={s['recall_non_n']['mean']*100:.2f}%+/-{s['recall_non_n']['std']*100:.2f}% | "
                f"Spec={s['specificity_n']['mean']*100:.2f}%+/-{s['specificity_n']['std']*100:.2f}% | "
                f"S={s['subclass_S_recall']['mean']*100:.2f}% V={s['subclass_V_recall']['mean']*100:.2f}% F={s['subclass_F_recall']['mean']*100:.2f}%"
            )
        if args.include_m1:
            print("  M1_noKD - M1_KD on E1 (Causal) 95% Record-Bootstrap CI:")
            for k, v in report["bootstrap_M1_noKD_minus_M1_KD_on_E1"].items():
                print(f"    {k:15s}: {v['mean_delta']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] excl_0={v['excludes_zero']}")

    if args.include_m1_nokd:
        out_name = "b8b_ablation_m1_nokd.json"
    elif args.include_m1:
        out_name = "b8_matrix_m0_m1_e0_e1.json"
    else:
        out_name = "b4_m0_e0_vs_e1.json"
    out_path = ROOT / "results" / "streaming" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
