"""
export_m3_onnx.py (Pre-board Step S1)
Export static ONNX for the waveform branch of M3 (CNN1DBinaryDSRR, Seed 44 chosen by best VAL AUROC):
  - Algebraic split of Linear(128 + 3 -> 2):
      logits = (W[:, :128] @ h + b)  [inside static 1-input ONNX (1, 1, 260) -> (1, 2)]
             + (W[:, 128:] @ x_rr)   [6 float32 MACs in C: esp32s3/streaming/m3_rr_head.h]
  - Folds Conv1d + BatchNorm1d, removes Dropout, replaces AdaptiveAvgPool1d(1) with AvgPool1d(32, 32).
  - Computes frozen VAL Youden's J threshold on data/processed_causal/val.npz (r_pos >= 1335).
  - Verifies Gate S1: max abs logit error vs PyTorch CNN1DBinaryDSRR on 500 TEST beats < 1e-5
    and 100.0% label agreement.
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.binary.export_onnx import MCUStaticONNXWrapper, extract_and_fuse_layers
from src.models.cnn1d_binary_ds_rr import CNN1DBinaryDSRR
from src.streaming.rr_features import compute_causal_rr_features

SEED = 44
SETTLE_SAMPLES = 1335
CKPT_PATH = ROOT / "checkpoints" / f"cnn1d_binary_dsB_rr_causal_best_seed{SEED}.pt"
EXPORT_DIR = ROOT / "export" / "m3_experiments"
ONNX_OUT = EXPORT_DIR / f"m3_wave_seed{SEED}_fp32.onnx"
HEADER_OUT = EXPORT_DIR / "m3_rr_head.h"
META_OUT = EXPORT_DIR / "s1_m3_onnx_export.json"


def build_m3_wave_wrapper(m3_model: CNN1DBinaryDSRR, input_length: int = 260):
    m3_model.eval()
    feat_layers = extract_and_fuse_layers(m3_model.stem) + extract_and_fuse_layers(m3_model.ds_blocks)
    temp_seq = nn.Sequential(*feat_layers).eval()
    with torch.no_grad():
        feat_out = temp_seq(torch.zeros(1, 1, input_length))
        spatial_len = int(feat_out.shape[-1])
        feat_dim = int(feat_out.shape[1])

    orig_fc = m3_model.classifier
    wave_fc = nn.Linear(feat_dim, orig_fc.out_features, bias=True)
    with torch.no_grad():
        wave_fc.weight.copy_(orig_fc.weight[:, :feat_dim])
        wave_fc.bias.copy_(orig_fc.bias)
        w_rr = orig_fc.weight[:, feat_dim:].detach().cpu().numpy().astype(np.float32)

    wrapper = MCUStaticONNXWrapper(feat_layers, spatial_len=spatial_len, classifier=wave_fc)
    wrapper.eval()
    return wrapper, w_rr, spatial_len


def find_val_youden_threshold(m3_model: CNN1DBinaryDSRR):
    d = np.load(ROOT / "data" / "processed_causal" / "val.npz", allow_pickle=False)
    rr_full = compute_causal_rr_features(d["record_ids"], d["beat_indices"])
    mask = d["beat_indices"] >= SETTLE_SAMPLES
    X = d["X"][mask].astype(np.float32)
    RR = rr_full[mask].astype(np.float32)
    y2 = (d["y"][mask] > 0).astype(np.int64)

    probs = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i : i + 512]).unsqueeze(1)
            rb = torch.from_numpy(RR[i : i + 512])
            logits = m3_model(xb, rb)
            probs.append(torch.softmax(logits, dim=1)[:, 1].numpy())
    probs = np.concatenate(probs)

    best_th, best_j = 0.5, -2.0
    for th in np.linspace(0.01, 0.99, 99):
        pred = (probs >= th).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y2, pred, labels=[0, 1]).ravel()
        j = tp / max(tp + fn, 1) + tn / max(tn + fp, 1) - 1.0
        if j > best_j:
            best_j = j
            best_th = float(th)

    # Also compute fixed 85% specificity threshold on VAL N beats as secondary reference
    th_val_spec85 = float(np.quantile(probs[y2 == 0], 0.85))
    return round(best_th, 4), float(best_j), round(th_val_spec85, 4)


def write_rr_head_header(w_rr: np.ndarray, th_val: float, th_spec85: float):
    logit_diff_val = math.log(th_val / (1.0 - th_val))
    logit_diff_spec85 = math.log(th_spec85 / (1.0 - th_spec85))
    lines = [
        "#ifndef ECG_M3_RR_HEAD_H",
        "#define ECG_M3_RR_HEAD_H",
        "",
        f"// M3 (CNN1DBinaryDSRR, seed {SEED})",
        "// Algebraic RR head: logits[c] = wave_logits[c] + sum_{j=0..2} M3_W_RR[c][j] * rr[j]",
        f"#define M3_MODEL_SEED {SEED}",
        f"#define M3_TH_PROB_VAL_YJ {th_val:.6f}f",
        f"#define M3_TH_LOGIT_DIFF_VAL_YJ {logit_diff_val:.8f}f",
        f"#define M3_TH_PROB_VAL_SPEC85 {th_spec85:.6f}f",
        f"#define M3_TH_LOGIT_DIFF_VAL_SPEC85 {logit_diff_spec85:.8f}f",
        "",
        "static const float M3_W_RR[2][3] = {",
        f"    {{{w_rr[0, 0]:.10e}f, {w_rr[0, 1]:.10e}f, {w_rr[0, 2]:.10e}f}},",
        f"    {{{w_rr[1, 0]:.10e}f, {w_rr[1, 1]:.10e}f, {w_rr[1, 2]:.10e}f}},",
        "};",
        "",
        "static inline void m3_apply_rr_head(const float wave_logits[2], const float rr[3], float out_logits[2]) {",
        "    out_logits[0] = wave_logits[0] + M3_W_RR[0][0] * rr[0] + M3_W_RR[0][1] * rr[1] + M3_W_RR[0][2] * rr[2];",
        "    out_logits[1] = wave_logits[1] + M3_W_RR[1][0] * rr[0] + M3_W_RR[1][1] * rr[1] + M3_W_RR[1][2] * rr[2];",
        "}",
        "",
        "static inline int m3_decide_binary(const float logits[2], float logit_diff_th) {",
        "    return ((logits[1] - logits[0]) >= logit_diff_th) ? 1 : 0;",
        "}",
        "",
        "#endif // ECG_M3_RR_HEAD_H",
        "",
    ]
    HEADER_OUT.parent.mkdir(parents=True, exist_ok=True)
    HEADER_OUT.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Export an experimental M3 waveform and RR head")
    parser.add_argument("--checkpoint", type=Path, default=CKPT_PATH, help="Seed 44 checkpoint")
    checkpoint = parser.parse_args().checkpoint.resolve()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ckpt.get("seed") != SEED:
        parser.error(f"M3 export expects a checkpoint trained with seed {SEED}")
    m3 = CNN1DBinaryDSRR(variant="B", num_classes=2, rr_dim=3)
    m3.load_state_dict(ckpt["model_state_dict"])
    m3.eval()

    wrapper, w_rr, spatial_len = build_m3_wave_wrapper(m3, input_length=260)
    th_val, val_j, th_spec85 = find_val_youden_threshold(m3)

    ONNX_OUT.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, 260)
    # Export classic TorchScript ONNX (dynamo=False) for full esp-ppq compatibility
    export_kwargs = dict(
        input_names=["ecg_wave"],
        output_names=["wave_logits"],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, dummy, str(ONNX_OUT), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(ONNX_OUT), **export_kwargs)

    onnx_model = onnx.load(str(ONNX_OUT))
    onnx.checker.check_model(onnx_model)
    op_nodes = [(n.name, n.op_type) for n in onnx_model.graph.node]

    # Gate S1 verification on 500 stratified TEST beats from data/processed_causal/test.npz
    td = np.load(ROOT / "data" / "processed_causal" / "test.npz", allow_pickle=False)
    rr_test = compute_causal_rr_features(td["record_ids"], td["beat_indices"])
    rng = np.random.default_rng(42)
    idx_n = rng.choice(np.where(td["y"] == 0)[0], size=250, replace=False)
    idx_ab = rng.choice(np.where(td["y"] > 0)[0], size=250, replace=False)
    idx = np.concatenate([idx_n, idx_ab])
    X500 = td["X"][idx].astype(np.float32)
    RR500 = rr_test[idx].astype(np.float32)

    with torch.no_grad():
        pt_logits = m3(torch.from_numpy(X500).unsqueeze(1), torch.from_numpy(RR500)).numpy()

    sess = ort.InferenceSession(str(ONNX_OUT), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ort_wave_logits = np.concatenate(
        [sess.run(None, {in_name: X500[i : i + 1, np.newaxis, :]})[0] for i in range(len(X500))],
        axis=0,
    )
    ort_full_logits = ort_wave_logits + RR500 @ w_rr.T

    diff = np.abs(ort_full_logits - pt_logits)
    max_diff = float(np.max(diff))
    mean_diff = float(np.mean(diff))

    logit_diff_th = math.log(th_val / (1.0 - th_val))
    pt_preds = ((pt_logits[:, 1] - pt_logits[:, 0]) >= logit_diff_th).astype(int)
    ort_preds = ((ort_full_logits[:, 1] - ort_full_logits[:, 0]) >= logit_diff_th).astype(int)
    agree_pct = float(np.mean(pt_preds == ort_preds) * 100.0)

    write_rr_head_header(w_rr, th_val, th_spec85)

    meta = {
        "generated_at": datetime.now().isoformat(),
        "seed": SEED,
        "ckpt_path": (checkpoint.relative_to(ROOT) if checkpoint.is_relative_to(ROOT) else checkpoint).as_posix(),
        "onnx_path": str(ONNX_OUT.relative_to(ROOT)).replace("\\", "/"),
        "onnx_bytes": ONNX_OUT.stat().st_size,
        "header_path": str(HEADER_OUT.relative_to(ROOT)).replace("\\", "/"),
        "spatial_len": spatial_len,
        "val_youden_j_th": th_val,
        "val_youden_j": round(val_j, 6),
        "val_spec85_th": th_spec85,
        "w_rr": w_rr.tolist(),
        "onnx_nodes": op_nodes,
        "gate_s1_verify_500": {
            "max_abs_logit_diff": max_diff,
            "mean_abs_logit_diff": mean_diff,
            "label_agree_pct": agree_pct,
            "pass": bool(max_diff < 1e-5 and agree_pct == 100.0),
        },
    }
    META_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(META_OUT, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"=== S1 M3 Static ONNX Export (Seed {SEED}) ===")
    print(f"  ONNX: {ONNX_OUT} ({ONNX_OUT.stat().st_size / 1024:.2f} KB), nodes={len(op_nodes)}")
    print(f"  Nodes: {op_nodes}")
    print(f"  VAL thresholds: Youden's J={th_val} (logit_diff={logit_diff_th:.4f}), Spec85={th_spec85}")
    print(f"  W_rr:\n{w_rr}")
    print(f"  Gate S1 (500 TEST beats): max_diff={max_diff:.3e}, mean_diff={mean_diff:.3e}, agree={agree_pct:.2f}% -> PASS={meta['gate_s1_verify_500']['pass']}")
    assert meta["gate_s1_verify_500"]["pass"], "Gate S1 failed!"


if __name__ == "__main__":
    main()
