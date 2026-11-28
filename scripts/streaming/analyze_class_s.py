"""
analyze_class_s.py
Diagnose why class S (SVEB) is hard, before Phase C:
 1. S beat count per record and split (support concentration).
 2. M0 (seed 42, E0, th=0.78) S-recall per TEST record.
 3. Val vs Test S-recall at the same threshold (threshold-selection reliability).
 4. Causal RR features (RR_prev, prematurity = RR_prev / mean(previous 8 RR)):
    AUROC of S vs N using RR alone vs the CNN score.
Output: results/streaming/class_s_diagnosis.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.models.cnn1d_binary_ds import CNN1DBinaryDS


def rr_features(rec_ids, beat_idx, fs=360.0, k=8):
    """Causal RR_prev and prematurity ratio per beat (NaN for first beats of a record)."""
    rr_prev = np.full(len(beat_idx), np.nan)
    prem = np.full(len(beat_idx), np.nan)
    for r in np.unique(rec_ids):
        idx = np.where(rec_ids == r)[0]
        order = idx[np.argsort(beat_idx[idx])]
        pos = beat_idx[order].astype(np.float64)
        rr = np.diff(pos) / fs
        for j in range(1, len(order)):
            rr_prev[order[j]] = rr[j - 1]
            if j > k:
                prem[order[j]] = rr[j - 1] / np.mean(rr[j - 1 - k : j - 1])
    return rr_prev, prem


def probs(ckpt, X):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = CNN1DBinaryDS(variant="B", num_classes=2)
    m.load_state_dict(c["model_state_dict"])
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i : i + 512]).float().unsqueeze(1)
            out.append(torch.softmax(m(xb), 1)[:, 1].numpy())
    return np.concatenate(out)


def main():
    ckpt = ROOT / "checkpoints" / "cnn1d_binary_dsB_kd_best_seed42.pt"
    th = 0.78
    res = {"threshold": th, "support": {}, "val_vs_test_S_recall": {}, "per_test_record": {}, "rr_vs_cnn": {}}

    data = {s: np.load(ROOT / "data" / "processed" / f"{s}.npz") for s in ("train", "val", "test")}
    for s, d in data.items():
        y, r = d["y"], d["record_ids"]
        per = {int(k): int(np.sum((r == k) & (y == 1))) for k in np.unique(r) if np.sum((r == k) & (y == 1)) > 0}
        tot = int(np.sum(y == 1))
        top = sorted(per.items(), key=lambda kv: -kv[1])[:5]
        res["support"][s] = {
            "S_total": tot,
            "records_with_S": len(per),
            "top5_records": top,
            "top1_share": round(top[0][1] / max(tot, 1), 3) if top else None,
        }

    pr = {}
    for s in ("val", "test"):
        d = data[s]
        pr[s] = probs(ckpt, d["X"])
        m = d["y"] == 1
        res["val_vs_test_S_recall"][s] = round(float(np.mean(pr[s][m] >= th)), 4)

    d = data["test"]
    y, r, p = d["y"], d["record_ids"], pr["test"]
    for k in np.unique(r):
        m = (r == k) & (y == 1)
        if m.sum() >= 5:
            res["per_test_record"][int(k)] = {"n_S": int(m.sum()), "recall": round(float(np.mean(p[m] >= th)), 3)}

    rr_prev, prem = rr_features(d["record_ids"], d["beat_indices"])
    sel = (y <= 1) & ~np.isnan(prem)
    yb = (y[sel] == 1).astype(int)
    res["rr_vs_cnn"] = {
        "n_N": int(np.sum(yb == 0)),
        "n_S": int(np.sum(yb == 1)),
        "auroc_cnn_score_S_vs_N": round(float(roc_auc_score(yb, p[sel])), 4),
        "auroc_prematurity_only": round(float(roc_auc_score(yb, -prem[sel])), 4),
        "auroc_rr_prev_only": round(float(roc_auc_score(yb, -rr_prev[sel])), 4),
        "median_prematurity_S": round(float(np.median(prem[sel][yb == 1])), 3),
        "median_prematurity_N": round(float(np.median(prem[sel][yb == 0])), 3),
    }
    # Complementarity: among S missed by the CNN, how premature are they?
    missed = sel & (y == 1) & (p < th)
    res["rr_vs_cnn"]["n_S_missed_by_cnn"] = int(np.sum(missed))
    res["rr_vs_cnn"]["frac_missed_S_with_prematurity_lt_0.85"] = round(float(np.mean(prem[missed] < 0.85)), 3)
    res["rr_vs_cnn"]["frac_N_with_prematurity_lt_0.85"] = round(float(np.mean(prem[sel & (y == 0)] < 0.85)), 3)

    out = ROOT / "results" / "streaming" / "class_s_diagnosis.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
