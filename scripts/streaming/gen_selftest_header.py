"""
gen_selftest_header.py (Pre-board Step S4)
Verify esp32s3/ecg_streaming/main/selftest_data.h containing:
  - 15 seconds (5,400 samples) of raw MIT-BIH record 200 (contains N and V beats)
  - Exact Python M3 (m3_c_w8a16 PPQ + W_rr float32) reference (r_pos, pred, logit0, logit1)
    for every beat emitted after settle_samples = 1335.
Used by firmware CMD_SELFTEST (and boot self-test in QEMU preflight S5).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import load_record
from scripts.streaming.frozen_m3 import load_wave_executor
from scripts.streaming.eval_e2_models import stream_m3_inputs

REC_ID = 200
N_SAMPLES = 5400   # 15 seconds at 360 Hz
SETTLE_SAMPLES = 1335
OUT_H = ROOT / "esp32s3" / "ecg_streaming" / "main" / "selftest_data.h"
S1_META = ROOT / "results" / "streaming" / "s1_m3_onnx_export.json"


def main():
    with open(S1_META, "r", encoding="utf-8") as f:
        s1 = json.load(f)
    w_rr = np.array(s1["w_rr"], dtype=np.float32)
    th_val = float(s1["val_youden_j_th"])
    logit_diff_th = math.log(th_val / (1.0 - th_val))

    raw, _, _ = load_record(REC_ID)
    seg = raw[:N_SAMPLES].astype(np.float32)

    res, rrs = stream_m3_inputs(seg, SETTLE_SAMPLES)
    executor = load_wave_executor()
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

    if OUT_H.read_text(encoding="utf-8") != "\n".join(lines):
        raise ValueError("Regenerated vectors differ from the frozen firmware self-test")
    print(f"Verified {OUT_H}: {N_SAMPLES} samples, {len(res.r_positions)} beats (non-N={int(np.sum(preds==1))}, N={int(np.sum(preds==0))})")


if __name__ == "__main__":
    main()
