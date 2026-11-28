"""
eval_host.py (Phase A3 & A6)
Reproduce host evaluation metrics for M0 (M2-B-KD, seeds 42, 43, 44)
on data/processed/{val,test}.npz and verify match with esp32s3/results/host_eval_report.md.
Also records checkpoint SHA256 hashes (A2) and inter-seed std table (A6).
"""
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.binary_dataset import ECGBinaryDataset
from src.models.cnn1d_binary_ds import CNN1DBinaryDS

SEEDS = [42, 43, 44]
CKPT_DIR = ROOT / "checkpoints"
EXPORT_DIR = ROOT / "export"
DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results" / "streaming"

# Reference numbers from esp32s3/results/host_eval_report.md (A: FP32 ONNX Ref)
HOST_REPORT_REF = {
    "pr_auc_mean": 0.6777,
    "pr_auc_std": 0.0147,
    "auroc_mean": 0.9077,
    "auroc_std": 0.0065,
    "recall_non_n_mean": 0.8393,
    "recall_non_n_std": 0.0165,
    "specificity_n_mean": 0.8615,
    "specificity_n_std": 0.0130,
    "subclass_S_recall_mean": 0.7267,
    "subclass_S_recall_std": 0.0332,
    "subclass_V_recall_mean": 0.9340,
    "subclass_V_recall_std": 0.0098,
    "subclass_F_recall_mean": 0.5876,
    "subclass_F_recall_std": 0.0310,
}

CLASS_NAMES_5 = ["N", "S", "V", "F", "Q"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def predict_probs(model: torch.nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).float().unsqueeze(1)
            logits = model(xb)
            p1 = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs.append(p1)
    return np.concatenate(probs, axis=0)


def find_youden_j_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple:
    thresholds = np.linspace(0.01, 0.99, 99)
    best_th = 0.5
    best_j = -2.0
    for th in thresholds:
        pred = (probs >= th).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        rec = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        j = rec + spec - 1.0
        if j > best_j:
            best_j = j
            best_th = float(th)
    return round(best_th, 4), float(best_j)


def evaluate_predictions(y5: np.ndarray, y2: np.ndarray, probs: np.ndarray, th: float) -> dict:
    pred = (probs >= th).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y2, pred, labels=[0, 1]).ravel()
    recall_non_n = tp / max(tp + fn, 1)
    specificity_n = tn / max(tn + fp, 1)
    precision_non_n = tp / max(tp + fp, 1)
    pr_auc = float(average_precision_score(y2, probs))
    auroc = float(roc_auc_score(y2, probs))

    subclass_recall = {}
    for c in range(1, 5):
        mask = y5 == c
        n_c = int(np.sum(mask))
        det_c = int(np.sum(pred[mask] == 1)) if n_c > 0 else 0
        subclass_recall[CLASS_NAMES_5[c]] = {
            "support": n_c,
            "detected_non_n": det_c,
            "recall": float(det_c / n_c) if n_c > 0 else None,
        }

    return {
        "threshold": th,
        "pr_auc": pr_auc,
        "auroc": auroc,
        "recall_non_n": float(recall_non_n),
        "specificity_n": float(specificity_n),
        "precision_non_n": float(precision_non_n),
        "youden_j": float(recall_non_n + specificity_n - 1.0),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "subclass_recall": subclass_recall,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    val_ds = ECGBinaryDataset(str(DATA_DIR), split="val", add_channel_dim=False)
    test_ds = ECGBinaryDataset(str(DATA_DIR), split="test", add_channel_dim=False)

    X_val, y5_val, y2_val = val_ds.base_dataset.X, val_ds.y5, val_ds.y_binary
    X_test, y5_test, y2_test = test_ds.base_dataset.X, test_ds.y5, test_ds.y_binary

    seed_results = {}
    checkpoint_table = []

    for seed in SEEDS:
        ckpt_path = CKPT_DIR / f"cnn1d_binary_dsB_kd_best_seed{seed}.pt"
        onnx_path = EXPORT_DIR / f"cnn1d_binary_dsB_kd_seed{seed}_fp32.onnx"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        model = CNN1DBinaryDS(variant="B", num_classes=2)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.eval()

        probs_val = predict_probs(model, X_val)
        th_val, j_val = find_youden_j_threshold(y2_val, probs_val)
        val_metrics = evaluate_predictions(y5_val, y2_val, probs_val, th_val)

        probs_test = predict_probs(model, X_test)
        test_metrics = evaluate_predictions(y5_test, y2_test, probs_test, th_val)

        seed_results[str(seed)] = {
            "val_youden_j_threshold": th_val,
            "val_youden_j": j_val,
            "val": val_metrics,
            "test": test_metrics,
        }

        checkpoint_table.append({
            "seed": seed,
            "pt_path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
            "pt_sha256": sha256_file(ckpt_path),
            "pt_bytes": ckpt_path.stat().st_size,
            "onnx_path": str(onnx_path.relative_to(ROOT)).replace("\\", "/") if onnx_path.exists() else None,
            "onnx_sha256": sha256_file(onnx_path) if onnx_path.exists() else None,
            "ckpt_epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
            "val_youden_j_th": th_val,
        })

    # Aggregate 3-seed Mean +/- Std (ddof=0 matches host_eval_report.md; also store ddof=1 for reference)
    metric_extractors = {
        "pr_auc": lambda r: r["test"]["pr_auc"],
        "auroc": lambda r: r["test"]["auroc"],
        "recall_non_n": lambda r: r["test"]["recall_non_n"],
        "specificity_n": lambda r: r["test"]["specificity_n"],
        "subclass_S_recall": lambda r: r["test"]["subclass_recall"]["S"]["recall"],
        "subclass_V_recall": lambda r: r["test"]["subclass_recall"]["V"]["recall"],
        "subclass_F_recall": lambda r: r["test"]["subclass_recall"]["F"]["recall"],
        "subclass_Q_recall": lambda r: r["test"]["subclass_recall"]["Q"]["recall"],
    }

    summary = {}
    std_rows = []
    for name, fn in metric_extractors.items():
        vals = [fn(seed_results[str(s)]) for s in SEEDS]
        mean_v = float(np.mean(vals))
        std_pop = float(np.std(vals, ddof=0))
        std_sample = float(np.std(vals, ddof=1))
        summary[name] = {
            "values": vals,
            "mean": mean_v,
            "std_ddof0": std_pop,
            "std_ddof1": std_sample,
            "two_std_ddof0": 2.0 * std_pop,
        }
        std_rows.append({
            "metric": name,
            "seed42": f"{vals[0]:.6f}",
            "seed43": f"{vals[1]:.6f}",
            "seed44": f"{vals[2]:.6f}",
            "mean": f"{mean_v:.6f}",
            "std_ddof0": f"{std_pop:.6f}",
            "std_ddof1": f"{std_sample:.6f}",
            "threshold_2x_std_ddof0": f"{2.0 * std_pop:.6f}",
        })

    # Verify against host_eval_report.md
    checks = {}
    all_match = True
    for k, ref_val in HOST_REPORT_REF.items():
        if k.endswith("_mean"):
            m_name = k[:-5]
            got_val = summary[m_name]["mean"]
        else:
            m_name = k[:-4]
            got_val = summary[m_name]["std_ddof0"]
        diff = abs(got_val - ref_val)
        ok = diff <= 2e-4  # rounding tolerance at 4 decimal places
        if not ok:
            all_match = False
        checks[k] = {"ref": ref_val, "got": round(got_val, 6), "abs_diff": round(diff, 6), "match": ok}

    report = {
        "generated_at": datetime.now().isoformat(),
        "git_commit": get_git_commit(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
        "dataset": {
            "n_val_beats": int(len(y2_val)),
            "n_test_beats": int(len(y2_test)),
        },
        "checkpoints": checkpoint_table,
        "per_seed": seed_results,
        "summary_3seed": summary,
        "host_report_match_checks": checks,
        "all_checks_passed": all_match,
    }

    out_json = OUT_DIR / "m0_host_eval.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    out_csv = OUT_DIR / "m0_seed_std.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(std_rows[0].keys()))
        writer.writeheader()
        writer.writerows(std_rows)

    print("=== M0 Host Reproduction Summary (3 Seeds: 42, 43, 44) ===")
    for name in ["pr_auc", "auroc", "recall_non_n", "specificity_n", "subclass_S_recall", "subclass_V_recall", "subclass_F_recall"]:
        s = summary[name]
        print(f"  {name:20s}: {s['mean']:.4f} +/- {s['std_ddof0']:.4f}  (2*std = {s['two_std_ddof0']:.4f})")
    print(f"All host_eval_report.md checks passed: {all_match}")
    if not all_match:
        for k, v in checks.items():
            if not v["match"]:
                print(f"  MISMATCH {k}: ref={v['ref']} got={v['got']} diff={v['abs_diff']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
