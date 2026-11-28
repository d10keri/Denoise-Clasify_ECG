"""
test_c_pipeline_parity.py (Pre-board Step S3)
Compiles the full C99 streaming DSP pipeline with GCC (-O2 -std=c99 -DECG_SOS_DOUBLE_STATE=1):
  sos_filter.c + rpeak_detector.c + streaming_windower.c + rr_tracker.c + ecg_protocol.c

Verifies Gate S3:
  1. Protocol encode/decode + CRC16 corruption rejection test.
  2. Full C vs Python parity on 30-min MIT-BIH records (100, 222, 232):
     - 100% beat list match (r_pos exact)
     - max_abs_err(Z-scored 260-sample window) < 1e-4
     - max_abs_err(3 causal RR features) < 1e-5
     - dropped_underflow == 0, dropped_queue_full == 0
  3. 200 BPM synthetic stress test (RR = 108 samples < 161 post-R wait, overlapping pending beats):
     - 0 dropped beats, 0 buffer overruns, strictly monotonic r_pos order (Phase D5 pre-check).
Outputs results/streaming/s3_c_pipeline_parity.json.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import load_record
from src.streaming.config import DetectorConfig, ExperimentConfig, FilterConfig, WindowConfig
from src.streaming.pan_tompkins import PanTompkinsConfig, PanTompkinsDetector
from src.streaming.pipeline import StreamingPipeline
from src.streaming.rr_features import StreamingRRTracker

C_DIR = ROOT / "esp32s3" / "streaming"
OUT_JSON = ROOT / "results" / "streaming" / "s3_c_pipeline_parity.json"


def run_python_full(raw: np.ndarray, block_size: int = 360, settle_samples: int = 0):
    cfg = ExperimentConfig(
        name="py_parity",
        block_size=block_size,
        filter=FilterConfig(type="causal_sos", lowcut_hz=0.5, highcut_hz=60.0, fs=360.0, order=4, init_mode="step"),
        detector=DetectorConfig(type="pan_tompkins"),
        window=WindowConfig(before_r=99, after_r=161, zscore_eps=1e-8, settle_samples=settle_samples, max_lookback=768),
    )
    det = PanTompkinsDetector(PanTompkinsConfig())
    pipe = StreamingPipeline(cfg, detector=det, classifier=None)
    res = pipe.run_record(raw, block_size=block_size)

    rrt = StreamingRRTracker(fs=360.0, history_k=8)
    rrs = np.stack([rrt.update(int(rp)) for rp in res.r_positions], axis=0) if len(res.r_positions) else np.empty((0, 3), dtype=np.float32)
    return res.r_positions, res.X, rrs


def run_c_full(exe: Path, raw: np.ndarray, block_size: int, settle_samples: int, tmpdir: Path):
    raw_bin = tmpdir / "raw.bin"
    meta_bin = tmpdir / "meta.bin"
    win_bin = tmpdir / "win.bin"
    rr_bin = tmpdir / "rr.bin"
    np.asarray(raw, dtype=np.float32).tofile(raw_bin)

    proc = subprocess.run(
        [str(exe), "pipeline", str(raw_bin), str(meta_bin), str(win_bin), str(rr_bin), str(block_size), str(settle_samples)],
        capture_output=True, text=True, check=True,
    )
    meta = np.fromfile(meta_bin, dtype=np.int64).reshape(-1, 3)
    wins = np.fromfile(win_bin, dtype=np.float32).reshape(-1, 260)
    rrs = np.fromfile(rr_bin, dtype=np.float32).reshape(-1, 3)
    return meta, wins, rrs, proc.stdout.strip()


def make_synthetic_200bpm_ecg(duration_sec: float = 30.0, fs: float = 360.0):
    """Synthetic clean 200 BPM ECG (RR = 108 samples < 161 post-R wait -> always overlapping pending beats)."""
    n = int(duration_sec * fs)
    sig = np.zeros(n, dtype=np.float64)
    rr_samp = int(round(fs * 60.0 / 200.0))  # 108 samples
    peaks = np.arange(150, n - 200, rr_samp)
    for rp in peaks:
        idx = np.arange(max(0, rp - 14), min(n, rp + 15))
        # Sharp realistic QRS-like biphasic pulse
        sig[idx] += 1.8 * np.exp(-0.5 * ((idx - rp) / 2.8) ** 2) - 0.35 * np.exp(-0.5 * ((idx - (rp + 6)) / 3.0) ** 2)
    return sig, peaks


def main():
    compiler = shutil.which("gcc") or shutil.which("clang")
    assert compiler is not None, "GCC/Clang not found on PATH"

    report = {"generated_at": datetime.now().isoformat(), "compiler": compiler, "records": {}}
    all_pass = True

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        exe = tmpdir / "test_c_pipeline_parity.exe"
        cmd = [
            compiler, "-O2", "-std=c99", "-Wall", "-Wextra", "-DECG_SOS_DOUBLE_STATE=1",
            f"-I{C_DIR}",
            str(C_DIR / "sos_filter.c"),
            str(C_DIR / "rpeak_detector.c"),
            str(C_DIR / "streaming_windower.c"),
            str(C_DIR / "rr_tracker.c"),
            str(C_DIR / "ecg_protocol.c"),
            str(C_DIR / "test_c_pipeline_parity.c"),
            "-lm", "-o", str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Compile failed:\n{res.stderr}")
        if res.stderr.strip():
            print("Compiler warnings:\n" + res.stderr.strip())

        # 1. Protocol & CRC16 self-test
        p_out = subprocess.run([str(exe), "proto"], capture_output=True, text=True, check=True)
        proto_ok = "PROTO_TEST=PASS" in p_out.stdout
        report["protocol_test"] = {"stdout": p_out.stdout.strip(), "pass": proto_ok}
        print(f"[Protocol] {p_out.stdout.strip()}")
        all_pass = all_pass and proto_ok

        # 2. Full 30-min MIT-BIH records parity (100, 222, 232)
        for rec_id in (100, 222, 232):
            raw, _, _ = load_record(rec_id)
            py_r, py_X, py_rr = run_python_full(raw, block_size=360, settle_samples=0)
            c_meta, c_X, c_rr, c_stdout = run_c_full(exe, raw, block_size=360, settle_samples=0, tmpdir=tmpdir)
            c_r = c_meta[:, 0]

            same_r = bool(np.array_equal(py_r, c_r))
            max_win_err = float(np.max(np.abs(c_X - py_X))) if same_r else float("inf")
            max_rr_err = float(np.max(np.abs(c_rr - py_rr))) if same_r else float("inf")
            no_drop = ("dropped_underflow=0 dropped_queue_full=0" in c_stdout)
            ok = bool(same_r and max_win_err < 1e-4 and max_rr_err < 1e-5 and no_drop)
            all_pass = all_pass and ok

            report["records"][str(rec_id)] = {
                "n_beats_py": int(len(py_r)),
                "n_beats_c": int(len(c_r)),
                "exact_r_match": same_r,
                "max_abs_window_err": max_win_err,
                "max_abs_rr_err": max_rr_err,
                "c_stdout": c_stdout,
                "pass": ok,
            }
            print(
                f"[Rec {rec_id}] beats={len(c_r)} exact_r={same_r} | "
                f"max_win_err={max_win_err:.3e} | max_rr_err={max_rr_err:.3e} | {c_stdout} | PASS={ok}"
            )

        # 3. 200 BPM stress test (D5 pre-check)
        sig200, peaks200 = make_synthetic_200bpm_ecg(duration_sec=30.0)
        c_meta200, c_X200, c_rr200, c_out200 = run_c_full(exe, sig200, block_size=32, settle_samples=720, tmpdir=tmpdir)
        c_r200 = c_meta200[:, 0]
        expected_after_init = int(np.sum(peaks200 >= 720))
        strictly_inc = bool(len(c_r200) > 1 and np.all(np.diff(c_r200) > 0))
        no_drop_200 = ("dropped_underflow=0 dropped_queue_full=0" in c_out200)
        ok_200 = bool(strictly_inc and no_drop_200 and abs(len(c_r200) - expected_after_init) <= 2)
        all_pass = all_pass and ok_200
        report["stress_200bpm"] = {
            "expected_beats_after_2s": expected_after_init,
            "detected_emitted_beats": int(len(c_r200)),
            "strictly_increasing_order": strictly_inc,
            "c_stdout": c_out200,
            "pass": ok_200,
        }
        print(f"[200 BPM] expected~{expected_after_init}, emitted={len(c_r200)}, order_ok={strictly_inc}, {c_out200} | PASS={ok_200}")

    report["all_gate_s3_passed"] = all_pass
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nGate S3 ALL PASSED: {all_pass} -> {OUT_JSON}")
    assert all_pass, "Gate S3 failed!"


if __name__ == "__main__":
    main()
