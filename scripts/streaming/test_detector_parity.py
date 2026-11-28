"""
test_detector_parity.py (Phase C8)
1. Export frozen 5-18 Hz order-2 Butterworth SOS coefficients -> esp32s3/streaming/rpeak_bp_coeffs.h.
2. Compile esp32s3/streaming/{sos_filter.c, rpeak_detector.c, test_detector_parity.c} with GCC
   (using ECG_SOS_DOUBLE_STATE=1 per B9 recommendation).
3. Run Python vs C parity check across full 30-min MIT-BIH records (100, 119, 200, 222, 232)
   and verify:
     - Exact or <= 1 sample match on R-peak list (Plan Section 3.2 tolerance)
     - Block-size invariance in C (block_size = 1, 32, 360)
     - Host CPU timing (us/sample).
Outputs results/streaming/c8_detector_parity.json.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt_zi

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import load_record
from src.streaming.filters import CausalSOSFilter
from src.streaming.pan_tompkins import PanTompkinsConfig, PanTompkinsDetector

C_DIR = ROOT / "esp32s3" / "streaming"
OUT_JSON = ROOT / "results" / "streaming" / "c8_detector_parity.json"


def export_bp_header(pt_cfg: PanTompkinsConfig):
    nyq = pt_cfg.fs / 2.0
    sos = butter(
        pt_cfg.bp_order,
        [pt_cfg.bp_low_hz / nyq, pt_cfg.bp_high_hz / nyq],
        btype="band",
        analog=False,
        output="sos",
    )
    zi = sosfilt_zi(sos)
    lines = [
        "#ifndef RPEAK_BP_COEFFS_H",
        "#define RPEAK_BP_COEFFS_H",
        "",
        f"// Pan-Tompkins parallel bandpass: order={pt_cfg.bp_order}, {pt_cfg.bp_low_hz}-{pt_cfg.bp_high_hz} Hz, fs={pt_cfg.fs} Hz",
        "static const double PT_BP_SOS_F64[2][5] = {",
    ]
    for sec in sos:
        lines.append(f"    {{{sec[0]:.17e}, {sec[1]:.17e}, {sec[2]:.17e}, {sec[4]:.17e}, {sec[5]:.17e}}},")
    lines.append("};")
    lines.append("")
    lines.append("static const double PT_BP_ZI_UNIT_F64[2][2] = {")
    for z in zi:
        lines.append(f"    {{{z[0]:.17e}, {z[1]:.17e}}},")
    lines.append("};")
    lines.append("")
    lines.append("#endif // RPEAK_BP_COEFFS_H")
    lines.append("")
    (C_DIR / "rpeak_bp_coeffs.h").write_text("\n".join(lines), encoding="utf-8")


def run_python_pipeline(raw: np.ndarray, pt_cfg: PanTompkinsConfig, block_size: int = 360):
    filt = CausalSOSFilter(0.5, 60.0, pt_cfg.fs, order=4, init_mode="step")
    det = PanTompkinsDetector(pt_cfg)
    filt.reset()
    det.reset()
    evs = []
    for s in range(0, len(raw), block_size):
        fb = filt.process_block(raw[s : s + block_size])
        evs.extend(det.process_block(fb, start_sample=s))
    return np.array([(e.r_pos, e.detected_at) for e in evs], dtype=np.int64)


def run_c_pipeline(exe: Path, raw: np.ndarray, block_size: int, tmpdir: Path):
    in_bin = tmpdir / "raw.bin"
    out_bin = tmpdir / "evs.bin"
    np.asarray(raw, dtype=np.float32).tofile(in_bin)
    proc = subprocess.run(
        [str(exe), str(in_bin), str(out_bin), str(block_size)],
        capture_output=True,
        text=True,
        check=True,
    )
    arr = np.fromfile(out_bin, dtype=np.int64).reshape(-1, 2)
    return arr, proc.stdout.strip()


def compare_r_lists(py_arr: np.ndarray, c_arr: np.ndarray):
    py_r = py_arr[:, 0]
    c_r = c_arr[:, 0]
    same_len = len(py_r) == len(c_r)
    if same_len:
        diffs = np.abs(py_r - c_r)
        return {
            "n_py": int(len(py_r)),
            "n_c": int(len(c_r)),
            "exact_count_match": True,
            "max_abs_diff_samples": int(np.max(diffs)) if len(diffs) else 0,
            "n_exact_0samp": int(np.sum(diffs == 0)),
            "n_within_1samp": int(np.sum(diffs <= 1)),
            "pct_within_1samp": round(float(100.0 * np.mean(diffs <= 1)), 4) if len(diffs) else 100.0,
            "pass_plan_tol": bool(np.max(diffs) <= 1) if len(diffs) else True,
        }
    else:
        # Match within 1 sample to report exact count diff
        used = set()
        within1 = 0
        for r in py_r:
            j = int(np.argmin(np.abs(c_r - r)))
            if j not in used and abs(int(c_r[j]) - int(r)) <= 1:
                used.add(j)
                within1 += 1
        return {
            "n_py": int(len(py_r)),
            "n_c": int(len(c_r)),
            "exact_count_match": False,
            "count_diff": int(len(c_r) - len(py_r)),
            "matched_within_1samp": int(within1),
            "pct_within_1samp": round(float(100.0 * within1 / max(len(py_r), 1)), 4),
            "pass_plan_tol": bool(within1 == len(py_r) and len(py_r) == len(c_r)),
        }


def main():
    pt_cfg = PanTompkinsConfig()
    export_bp_header(pt_cfg)

    compiler = shutil.which("gcc") or shutil.which("clang")
    assert compiler is not None, "No C compiler found on PATH"

    test_records = [100, 119, 200, 222, 232]
    report = {
        "generated_at": datetime.now().isoformat(),
        "compiler": compiler,
        "records": {},
        "c_block_invariance_rec100": {},
    }

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        exe = tmpdir / "test_detector_parity.exe"
        cmd = [
            compiler, "-O2", "-std=c99", "-DECG_SOS_DOUBLE_STATE=1",
            f"-I{C_DIR}",
            str(C_DIR / "sos_filter.c"),
            str(C_DIR / "rpeak_detector.c"),
            str(C_DIR / "test_detector_parity.c"),
            "-lm", "-o", str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"GCC compile failed:\n{res.stderr}")

        for rec_id in test_records:
            raw, _, _ = load_record(rec_id)
            py_arr = run_python_pipeline(raw, pt_cfg, block_size=360)
            c_arr, c_stdout = run_c_pipeline(exe, raw, block_size=360, tmpdir=tmpdir)
            cmp_res = compare_r_lists(py_arr, c_arr)
            cmp_res["c_timing"] = c_stdout
            report["records"][str(rec_id)] = cmp_res
            print(f"[Rec {rec_id}] py={cmp_res['n_py']} c={cmp_res['n_c']} | <=1samp={cmp_res['pct_within_1samp']}% | pass={cmp_res['pass_plan_tol']} | {c_stdout}")

        # Block invariance in C on Rec 100 (first 60,000 samples)
        raw100, _, _ = load_record(100)
        seg = raw100[:60000]
        c_b1, _ = run_c_pipeline(exe, seg, 1, tmpdir)
        c_b32, _ = run_c_pipeline(exe, seg, 32, tmpdir)
        c_b360, _ = run_c_pipeline(exe, seg, 360, tmpdir)
        inv_ok = bool(np.array_equal(c_b1, c_b360) and np.array_equal(c_b32, c_b360))
        report["c_block_invariance_rec100"] = {"exact_match_1_32_360": inv_ok, "n_events": int(len(c_b360))}
        print(f"C block invariance (1/32/360): {inv_ok} ({len(c_b360)} events)")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
