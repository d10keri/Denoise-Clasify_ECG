"""
quantize_m3_espdl.py (Pre-board Step S2)
Quantize M3 waveform branch (export/m3_wave_seed44_fp32.onnx) using ESP-PPQ for ESP32-S3:
  - m3_b_int16.espdl  : Full INT16 (w16a16, ESPDL_S3_INT16)
  - m3_c_w8a16.espdl  : 8-bit weights + 16-bit activations (w8a16, ESPDL_S3_W8A16)
  - m3_c3.espdl       : Mixed INT16 (first Conv+Relu+MaxPool & final Gemm) + INT8 (middle DS blocks)

Calibration set is built STRICTLY from data/processed_causal/train.npz
(600 stratified beats + 200 high-absmax non-N beats = 800 beats; zero VAL/TEST leakage).

Evaluates all 3 quantized PPQ graphs (+ exact float32 W_rr @ x_rr head) on ALL 49,369 matched
E2 TEST beats (causal SOS + Pan-Tompkins R + StreamingRRTracker), checks Gate S2:
  - |Delta PR-AUC| <= 0.010 vs FP32
  - Label agreement with FP32 >= 99.0%
  - Delta S-Recall (excl. rec 232) >= -2.0 percentage points
Outputs: esp32s3/quant_m3/*.espdl and results/streaming/s2_m3_quant_eval.json.
"""
import io
import json
import math
import shutil
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from esp_ppq.api import QuantizationSettingFactory, espdl_quantize_onnx
from esp_ppq.core import TargetPlatform
from esp_ppq.executor import TorchExecutor

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.streaming.eval_e2_models import build_e2_dataset
from src.models.cnn1d_binary_ds_rr import CNN1DBinaryDSRR
from src.streaming.pan_tompkins import PanTompkinsConfig

SEED = 44
ONNX_SRC = ROOT / "export" / f"m3_wave_seed{SEED}_fp32.onnx"
S1_META = ROOT / "results" / "streaming" / "s1_m3_onnx_export.json"
TRAIN_CAUSAL = ROOT / "data" / "processed_causal" / "train.npz"
QUANT_DIR = ROOT / "esp32s3" / "quant_m3"
E2_CACHE = ROOT / "results" / "streaming" / "e2_test_cache.npz"
OUT_JSON = ROOT / "results" / "streaming" / "s2_m3_quant_eval.json"


def build_causal_calibration_set(out_path: Path) -> np.ndarray:
    if out_path.exists():
        arr = np.load(str(out_path))
        if arr.shape == (800, 1, 260):
            return arr.astype(np.float32)

    d = np.load(str(TRAIN_CAUSAL), allow_pickle=False)
    X = d["X"].astype(np.float32)
    y = d["y"]
    rng = np.random.default_rng(42)

    # 600 stratified base: 300 N + 300 non-N
    idx_n = rng.choice(np.where(y == 0)[0], size=300, replace=False)
    idx_ab_all = np.where(y > 0)[0]
    idx_ab = rng.choice(idx_ab_all, size=300, replace=False)
    base_idx = np.concatenate([idx_n, idx_ab])
    base = X[base_idx]

    # 200 high-absmax non-N beats from top-2000 peak pool (excluding already picked)
    rem_ab = np.setdiff1d(idx_ab_all, idx_ab)
    absmax = np.max(np.abs(X[rem_ab]), axis=1)
    top_pool = rem_ab[np.argsort(-absmax)[:2000]]
    high_idx = rng.choice(top_pool, size=200, replace=False)
    high = X[high_idx]

    calib = np.concatenate([base, high], axis=0)[:, np.newaxis, :].astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), calib)
    return calib


def load_or_build_e2_test():
    if E2_CACHE.exists():
        d = np.load(str(E2_CACHE), allow_pickle=False)
        return {k: d[k] for k in d.files}

    with open(ROOT / "configs" / "streaming" / "detector_split.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    e2 = build_e2_dataset([int(r) for r in cfg["test_records"]], cfg["evaluation_rules"], PanTompkinsConfig())
    E2_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(E2_CACHE),
        X_matched=e2["X_matched"],
        RR_matched=e2["RR_matched"],
        y5_matched=e2["y5_matched"],
        y2_matched=e2["y2_matched"],
        rec_matched=e2["rec_matched"],
        gt_pos_matched=e2["gt_pos_matched"],
        fn_y5=e2["fn_y5"],
    )
    return e2


def eval_logits_e2(logits: np.ndarray, e2: dict, logit_diff_th: float, ref_preds: np.ndarray = None, ref_logits: np.ndarray = None) -> dict:
    y5 = e2["y5_matched"]
    y2 = e2["y2_matched"]
    rec_ids = e2["rec_matched"]

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l[:, 1] / np.sum(exp_l, axis=1)

    preds = ((logits[:, 1] - logits[:, 0]) >= logit_diff_th).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y2, preds, labels=[0, 1]).ravel()
    fn_det_non_n = int(np.sum(e2["fn_y5"] > 0))

    m_s_no232 = (y5 == 1) & (rec_ids != 232)
    mask_sn_no232 = ((y5 == 0) | (y5 == 1)) & (rec_ids != 232)

    out = {
        "pr_auc": float(average_precision_score(y2, probs)),
        "auroc": float(roc_auc_score(y2, probs)),
        "recall_non_n_matched": float(tp / max(tp + fn, 1)),
        "recall_non_n_e2e": float(tp / max(tp + fn + fn_det_non_n, 1)),
        "specificity_n": float(tn / max(tn + fp, 1)),
        "s_auroc_no232": float(roc_auc_score((y5[mask_sn_no232] == 1).astype(int), probs[mask_sn_no232])),
        "s_rec_all": float(np.mean(preds[y5 == 1] == 1)),
        "s_rec_no232": float(np.mean(preds[m_s_no232] == 1)),
        "v_rec": float(np.mean(preds[y5 == 2] == 1)),
        "f_rec": float(np.mean(preds[y5 == 3] == 1)),
    }
    if ref_preds is not None and ref_logits is not None:
        out["agree_vs_fp32_pct"] = float(np.mean(preds == ref_preds) * 100.0)
        out["max_abs_logit_diff"] = float(np.max(np.abs(logits - ref_logits)))
        out["cosine_vs_fp32"] = float(
            np.sum(logits * ref_logits) / (np.linalg.norm(logits) * np.linalg.norm(ref_logits) + 1e-12)
        )
    return out


def infer_ppq_wave_logits(ppq_graph, X: np.ndarray, device: str = "cpu", batch_size: int = 512) -> np.ndarray:
    executor = TorchExecutor(graph=ppq_graph, device=device)
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).float().unsqueeze(1).to(device)
            y = executor.forward(inputs=xb)[0].cpu().numpy()
            outs.append(y)
    return np.concatenate(outs, axis=0).astype(np.float32)


def main():
    QUANT_DIR.mkdir(parents=True, exist_ok=True)
    with open(S1_META, "r", encoding="utf-8") as f:
        s1 = json.load(f)

    w_rr = np.array(s1["w_rr"], dtype=np.float32)
    th_val = float(s1["val_youden_j_th"])
    logit_diff_th = math.log(th_val / (1.0 - th_val))
    onnx_nodes = s1["onnx_nodes"]

    # Identify stem (first Conv, Relu, MaxPool) & final Gemm op names dynamically
    stem_ops = [name for name, op in onnx_nodes[:3]]
    gemm_ops = [name for name, op in onnx_nodes if op == "Gemm"]
    c3_int16_ops = stem_ops + gemm_ops
    print(f"C3 INT16 ops: {c3_int16_ops}", flush=True)

    calib = build_causal_calibration_set(QUANT_DIR / "calib_m3_causal.npy")
    e2 = load_or_build_e2_test()
    X_e2 = e2["X_matched"].astype(np.float32)
    RR_e2 = e2["RR_matched"].astype(np.float32)
    rr_delta = (RR_e2 @ w_rr.T).astype(np.float32)

    # FP32 reference via PyTorch M3 Seed 44
    ckpt = torch.load(ROOT / s1["ckpt_path"], map_location="cpu", weights_only=False)
    m3_fp32 = CNN1DBinaryDSRR(variant="B", num_classes=2, rr_dim=3)
    m3_fp32.load_state_dict(ckpt["model_state_dict"])
    m3_fp32.eval()
    fp32_logits_list = []
    with torch.no_grad():
        for i in range(0, len(X_e2), 512):
            xb = torch.from_numpy(X_e2[i : i + 512]).unsqueeze(1)
            rb = torch.from_numpy(RR_e2[i : i + 512])
            fp32_logits_list.append(m3_fp32(xb, rb).numpy())
    fp32_logits = np.concatenate(fp32_logits_list, axis=0)
    fp32_preds = ((fp32_logits[:, 1] - fp32_logits[:, 0]) >= logit_diff_th).astype(np.int64)
    fp32_metrics = eval_logits_e2(fp32_logits, e2, logit_diff_th)

    print(
        f"\n[FP32 Ref M3 Seed {SEED} @ E2 TEST ({len(X_e2)} beats)] "
        f"PR-AUC={fp32_metrics['pr_auc']:.4f} | AUROC={fp32_metrics['auroc']:.4f} | "
        f"Rec(m/e2e)={fp32_metrics['recall_non_n_matched']*100:.2f}%/{fp32_metrics['recall_non_n_e2e']*100:.2f}% | "
        f"Spec={fp32_metrics['specificity_n']*100:.2f}% | S(no232)={fp32_metrics['s_rec_no232']*100:.1f}%",
        flush=True,
    )

    def make_c3_setting():
        s = QuantizationSettingFactory.espdl_setting(num_of_bits=8)
        for op_name in c3_int16_ops:
            s.dispatching_table.append(op_name, TargetPlatform.ESPDL_S3_INT16)
            s.quantize_activation_setting.calib_algorithm_per_layer[op_name] = "minmax"
            s.quantize_parameter_setting.calib_algorithm_per_layer[op_name] = "minmax"
        return s

    configs = [
        ("m3_b_int16", "Full INT16 (w16a16)", "w16a16", 16, None),
        ("m3_c_w8a16", "8-bit Weights + 16-bit Activations (w8a16)", "w8a16", 16, None),
        ("m3_c3", "Mixed INT16 (Stem+Gemm) + INT8 (DS blocks)", "w8a8", 8, make_c3_setting),
    ]

    working_onnx = QUANT_DIR / "m3_wave_working.onnx"
    dl = DataLoader(TensorDataset(torch.from_numpy(calib).float()), batch_size=32, shuffle=False)
    calib_steps = math.ceil(len(calib) / 32)
    collate_fn = lambda b: b[0].to("cpu")

    report = {
        "generated_at": datetime.now().isoformat(),
        "seed": SEED,
        "val_youden_j_th": th_val,
        "calib_samples": int(len(calib)),
        "e2_test_matched_beats": int(len(X_e2)),
        "fp32_ref": fp32_metrics,
        "candidates": {},
    }

    log_buf = io.StringIO()
    for key, desc, q_type, n_bits, s_fn in configs:
        shutil.copyfile(str(ONNX_SRC), str(working_onnx))
        espdl_path = QUANT_DIR / f"{key}.espdl"
        setting = s_fn() if s_fn is not None else None

        f_cap = io.StringIO()
        with redirect_stdout(f_cap):
            ppq_graph = espdl_quantize_onnx(
                onnx_import_file=str(working_onnx),
                espdl_export_file=str(espdl_path),
                calib_dataloader=dl,
                calib_steps=calib_steps,
                input_shape=[1, 1, 260],
                target="esp32s3",
                num_of_bits=n_bits,
                quant_type=q_type,
                setting=setting,
                collate_fn=collate_fn,
                device="cpu",
                error_report=True,
                skip_export=False,
                export_config=True,
                export_test_values=True,
                verbose=0,
            )
        log_buf.write(f"\n=== {key}: {desc} ===\n" + f_cap.getvalue())

        # Save PPQ graph & evaluate on ALL 49,369 E2 TEST beats
        try:
            torch.save(ppq_graph, str(QUANT_DIR / f"{key}.ppq.pt"))
        except Exception:
            pass

        q_wave_logits = infer_ppq_wave_logits(ppq_graph, X_e2, device="cpu", batch_size=512)
        q_full_logits = q_wave_logits + rr_delta
        qm = eval_logits_e2(q_full_logits, e2, logit_diff_th, ref_preds=fp32_preds, ref_logits=fp32_logits)

        d_pr = qm["pr_auc"] - fp32_metrics["pr_auc"]
        d_s = (qm["s_rec_no232"] - fp32_metrics["s_rec_no232"]) * 100.0
        gate_pass = bool(abs(d_pr) <= 0.010 and qm["agree_vs_fp32_pct"] >= 99.0 and d_s >= -2.0)

        size_kb = round(espdl_path.stat().st_size / 1024.0, 2)
        report["candidates"][key] = {
            "description": desc,
            "espdl_path": str(espdl_path.relative_to(ROOT)).replace("\\", "/"),
            "size_kb": size_kb,
            "metrics_e2_test": qm,
            "delta_pr_auc_vs_fp32": round(d_pr, 6),
            "delta_s_no232_pct_vs_fp32": round(d_s, 3),
            "gate_s2_pass": gate_pass,
        }
        print(
            f"[{key:10s}] {size_kb:5.2f} KB | PR-AUC={qm['pr_auc']:.4f} ({d_pr:+.4f}) | "
            f"AUROC={qm['auroc']:.4f} | Agree={qm['agree_vs_fp32_pct']:.2f}% | "
            f"S(no232)={qm['s_rec_no232']*100:.1f}% ({d_s:+.2f}%) | cos={qm['cosine_vs_fp32']:.5f} | Gate S2={gate_pass}",
            flush=True,
        )

    if working_onnx.exists():
        working_onnx.unlink()

    # Pick winner: prefer fastest passing candidate (m3_c3 -> m3_c_w8a16 -> m3_b_int16)
    winner = None
    for pref in ("m3_c3", "m3_c_w8a16", "m3_b_int16"):
        if report["candidates"][pref]["gate_s2_pass"]:
            winner = pref
            break
    report["recommended_winner"] = winner
    print(f"\nRecommended M3 .espdl for ESP32-S3: {winner}", flush=True)

    (QUANT_DIR / "quant_m3_log.txt").write_text(log_buf.getvalue(), encoding="utf-8")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
