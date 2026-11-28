"""
gen_selftest_header.py (Pre-board Step S4)
Generate esp32s3/ecg_streaming/main/selftest_data.h containing:
  - 15 seconds (5,400 samples) of raw MIT-BIH record 200 (contains N and V beats)
  - Exact Python M3 (m3_c_w8a16 PPQ + W_rr float32) reference (r_pos, pred, logit0, logit1)
    for every beat emitted after settle_samples = 1335.
Used by firmware CMD_SELFTEST (and boot self-test in QEMU preflight S5).
"""
import io
import json
import math
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.executor import TorchExecutor
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import load_record
from src.streaming.config import DetectorConfig, ExperimentConfig, FilterConfig, WindowConfig
from src.streaming.pan_tompkins import PanTompkinsConfig, PanTompkinsDetector
from src.streaming.pipeline import StreamingPipeline
from src.streaming.rr_features import StreamingRRTracker

REC_ID = 200
N_SAMPLES = 5400   # 15 seconds at 360 Hz
SETTLE_SAMPLES = 1335
OUT_H = ROOT / "esp32s3" / "ecg_streaming" / "main" / "selftest_data.h"
S1_META = ROOT / "results" / "streaming" / "s1_m3_onnx_export.json"
ONNX_SRC = ROOT / "export" / "m3_wave_seed44_fp32.onnx"
CALIB_NPY = ROOT / "esp32s3" / "quant_m3" / "calib_m3_causal.npy"


def build_live_ppq_graph():
    calib = np.load(str(CALIB_NPY)).astype(np.float32)
    dl = DataLoader(TensorDataset(torch.from_numpy(calib)), batch_size=32, shuffle=False)
    with tempfile.TemporaryDirectory() as td:
        tmp_onnx = Path(td) / "m3_wave.onnx"
        shutil.copyfile(str(ONNX_SRC), str(tmp_onnx))
        with redirect_stdout(io.StringIO()):
            ppq_graph = espdl_quantize_onnx(
                onnx_import_file=str(tmp_onnx),
                espdl_export_file=str(Path(td) / "dummy.espdl"),
                calib_dataloader=dl,
                calib_steps=math.ceil(len(calib) / 32),
                input_shape=[1, 1, 260],
                target="esp32s3",
                num_of_bits=16,
                quant_type="w8a16",
                collate_fn=lambda b: b[0].to("cpu"),
                device="cpu",
                error_report=False,
                skip_export=True,
                verbose=0,
            )
    return ppq_graph


def main():
    with open(S1_META, "r", encoding="utf-8") as f:
        s1 = json.load(f)
    w_rr = np.array(s1["w_rr"], dtype=np.float32)
    th_val = float(s1["val_youden_j_th"])
    logit_diff_th = math.log(th_val / (1.0 - th_val))

    raw, _, _ = load_record(REC_ID)
    seg = raw[:N_SAMPLES].astype(np.float32)

    cfg = ExperimentConfig(
        name="selftest",
        block_size=360,
        filter=FilterConfig(type="causal_sos", lowcut_hz=0.5, highcut_hz=60.0, fs=360.0, order=4, init_mode="step"),
        detector=DetectorConfig(type="pan_tompkins"),
        window=WindowConfig(before_r=99, after_r=161, zscore_eps=1e-8, settle_samples=SETTLE_SAMPLES, max_lookback=768),
    )
    pipe = StreamingPipeline(cfg, detector=PanTompkinsDetector(PanTompkinsConfig()), classifier=None)
    res = pipe.run_record(seg.astype(np.float64), block_size=360)

    rrt = StreamingRRTracker(fs=360.0, history_k=8)
    rrs = np.stack([rrt.update(int(rp)) for rp in res.r_positions], axis=0)

    ppq_graph = build_live_ppq_graph()
    executor = TorchExecutor(graph=ppq_graph, device="cpu")
    with torch.no_grad():
        xb = torch.from_numpy(res.X).float().unsqueeze(1)
        wave_logits = executor.forward(inputs=xb)[0].cpu().numpy().astype(np.float32)
    full_logits = wave_logits + (rrs @ w_rr.T).astype(np.float32)
    preds = ((full_logits[:, 1] - full_logits[:, 0]) >= logit_diff_th).astype(int)

    lines = [
        "#ifndef ECG_SELFTEST_DATA_H",
        "#define ECG_SELFTEST_DATA_H",
        "",
        "#include <stdint.h>",
        "",
        f"// Built-in self-test: first {N_SAMPLES} samples (15 s) of raw MIT-BIH Record {REC_ID}",
        f"// Ground truth from Python CausalSOS + Pan-Tompkins + M3 (m3_c_w8a16 PPQ + W_rr), settle={SETTLE_SAMPLES}",
        f"#define SELFTEST_REC_ID          {REC_ID}",
        f"#define SELFTEST_NUM_SAMPLES     {N_SAMPLES}",
        f"#define SELFTEST_SETTLE_SAMPLES  {SETTLE_SAMPLES}",
        f"#define SELFTEST_EXPECTED_BEATS  {len(res.r_positions)}",
        "",
        "static const float SELFTEST_RAW[SELFTEST_NUM_SAMPLES] = {",
    ]
    for i in range(0, N_SAMPLES, 8):
        chunk = ", ".join(f"{float(v):.6f}f" for v in seg[i : i + 8])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append("")
    lines.append("static const int32_t SELFTEST_REF_RPOS[SELFTEST_EXPECTED_BEATS] = {")
    lines.append("    " + ", ".join(str(int(p)) for p in res.r_positions))
    lines.append("};")
    lines.append("")
    lines.append("static const int8_t SELFTEST_REF_PRED[SELFTEST_EXPECTED_BEATS] = {")
    lines.append("    " + ", ".join(str(int(p)) for p in preds))
    lines.append("};")
    lines.append("")
    lines.append("static const float SELFTEST_REF_LOGITS[SELFTEST_EXPECTED_BEATS][2] = {")
    for l0, l1 in full_logits:
        lines.append(f"    {{{float(l0):.6f}f, {float(l1):.6f}f}},")
    lines.append("};")
    lines.append("")
    lines.append("#endif // ECG_SELFTEST_DATA_H")
    lines.append("")

    OUT_H.parent.mkdir(parents=True, exist_ok=True)
    OUT_H.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {OUT_H}: {N_SAMPLES} samples, {len(res.r_positions)} beats (non-N={int(np.sum(preds==1))}, N={int(np.sum(preds==0))})")


if __name__ == "__main__":
    main()
