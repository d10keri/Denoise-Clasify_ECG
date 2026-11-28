"""
test_sos_parity.py (Phase B9)
Verify numerical parity of the C SOS Butterworth causal filter (Direct Form II Transposed)
against Python scipy.signal.sosfilt (float64) on:
  1. Full 30-minute MIT-BIH records (100, and 116 with extreme amplitude/saturation)
  2. Step jump (0 -> 5 mV)
  3. Large DC offset (+100 mV + ECG)
  4. Multiple block sizes (1, 32, 360)

Tests BOTH float32-state (default) and float64-state (ECG_SOS_DOUBLE_STATE=1) variants,
and compiles/runs esp32s3/streaming/test_sos_parity.c if a host C compiler is found.
Outputs results/streaming/b9_sos_parity.json.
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
from src.data.preprocessing import bandpass_causal_sos, design_causal_sos
from scipy.signal import sosfilt_zi

C_DIR = ROOT / "esp32s3" / "streaming"
OUT_JSON = ROOT / "results" / "streaming" / "b9_sos_parity.json"


def simulate_c_sos_df2t(x: np.ndarray, sos: np.ndarray, zi_unit: np.ndarray, state_dtype=np.float32, step_init: bool = True) -> np.ndarray:
    """Bit-faithful Python simulation of esp32s3/streaming/sos_filter.c DF-II-T loop."""
    x32 = np.asarray(x, dtype=np.float32)
    n = len(x32)
    n_sec = sos.shape[0]
    b0 = sos[:, 0].astype(np.float32).astype(state_dtype)
    b1 = sos[:, 1].astype(np.float32).astype(state_dtype)
    b2 = sos[:, 2].astype(np.float32).astype(state_dtype)
    a1 = sos[:, 4].astype(np.float32).astype(state_dtype)
    a2 = sos[:, 5].astype(np.float32).astype(state_dtype)
    zi_u = zi_unit.astype(np.float32).astype(state_dtype)

    z = np.zeros((n_sec, 2), dtype=state_dtype)
    if step_init and n > 0:
        z = zi_u * state_dtype(x32[0])

    y_out = np.empty(n, dtype=np.float32)
    # Vectorized over time is not possible for IIR, use fast Python scalar loop on native floats or float32
    if state_dtype is np.float64:
        # Use float64 state with float32 coeffs (exact match to ECG_SOS_DOUBLE_STATE=1)
        b0_l, b1_l, b2_l, a1_l, a2_l = b0.tolist(), b1.tolist(), b2.tolist(), a1.tolist(), a2.tolist()
        z0 = z[:, 0].tolist()
        z1 = z[:, 1].tolist()
        x_l = x32.tolist()
        out_l = [0.0] * n
        for i in range(n):
            val = x_l[i]
            for s in range(n_sec):
                y = b0_l[s] * val + z0[s]
                z0[s] = b1_l[s] * val - a1_l[s] * y + z1[s]
                z1[s] = b2_l[s] * val - a2_l[s] * y
                val = y
            out_l[i] = val
        return np.asarray(out_l, dtype=np.float32)
    else:
        # Strict IEEE-754 float32 per operation (via numpy.float32)
        f32 = np.float32
        for i in range(n):
            val = f32(x32[i])
            for s in range(n_sec):
                y = f32(f32(b0[s] * val) + z[s, 0])
                z[s, 0] = f32(f32(f32(b1[s] * val) - f32(a1[s] * y)) + z[s, 1])
                z[s, 1] = f32(f32(b2[s] * val) - f32(a2[s] * y))
                val = y
            y_out[i] = val
        return y_out


def try_compile_c_binary(tmpdir: Path, double_state: bool = False):
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        return None
    exe = tmpdir / ("test_sos_f64state.exe" if double_state else "test_sos_f32state.exe")
    flag = "-DECG_SOS_DOUBLE_STATE=1" if double_state else "-DECG_SOS_DOUBLE_STATE=0"
    cmd = [
        compiler,
        "-O2",
        "-std=c99",
        flag,
        f"-I{C_DIR}",
        str(C_DIR / "sos_filter.c"),
        str(C_DIR / "test_sos_parity.c"),
        "-o",
        str(exe),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"C compile failed ({compiler}): {res.stderr}")
        return None
    return exe


def run_c_binary(exe: Path, x: np.ndarray, block_size: int, step_init: bool, tmpdir: Path) -> np.ndarray:
    in_bin = tmpdir / "in.bin"
    out_bin = tmpdir / "out.bin"
    np.asarray(x, dtype=np.float32).tofile(in_bin)
    res = subprocess.run(
        [str(exe), str(in_bin), str(out_bin), str(block_size), "1" if step_init else "0"],
        capture_output=True,
        text=True,
        check=True,
    )
    return np.fromfile(out_bin, dtype=np.float32)


def eval_error(y_ref: np.ndarray, y_test: np.ndarray) -> dict:
    diff = np.abs(y_test.astype(np.float64) - y_ref.astype(np.float64))
    half = len(diff) // 2
    return {
        "n_samples": int(len(diff)),
        "max_abs_err": float(np.max(diff)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "p99_abs_err": float(np.percentile(diff, 99)),
        "first_half_max_err": float(np.max(diff[:half])) if half > 0 else 0.0,
        "second_half_max_err": float(np.max(diff[half:])) if half > 0 else 0.0,
        "drift_ratio_2nd_over_1st": round(
            float(np.max(diff[half:]) / max(float(np.max(diff[:half])), 1e-12)), 4
        )
        if half > 0
        else 1.0,
    }


def main():
    sos = design_causal_sos(0.5, 60.0, 360.0, order=4)
    zi_unit = sosfilt_zi(sos)

    # Load test signals
    sig100, _, _ = load_record(100)  # 650,000 samples (30 min)
    sig116, _, _ = load_record(116)  # 650,000 samples (has ADC saturation / extreme peaks)

    # Step jump (0 -> 5 mV) and large DC (+100 mV + 10s of record 100)
    sig_step = np.concatenate([np.zeros(1800), np.full(5400, 5.0)])
    sig_large_dc = sig100[:7200] + 100.0

    # Test cases: use 10s (3600 samples) for strict float32 Python sim if no C compiler,
    # and full 30-min (650,000 samples) for float64-state + C binary!
    results = {
        "generated_at": datetime.now().isoformat(),
        "c_compiler_used": None,
        "cases": {},
    }

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        exe_f32 = try_compile_c_binary(tmpdir, double_state=False)
        exe_f64 = try_compile_c_binary(tmpdir, double_state=True)
        if exe_f32 is not None:
            results["c_compiler_used"] = shutil.which("gcc") or shutil.which("clang")

        test_cases = [
            ("mitdb_100_30min", sig100, True),
            ("mitdb_116_30min_extreme", sig116, True),
            ("step_jump_5mv", sig_step, True),
            ("large_dc_100mv_ecg", sig_large_dc, True),
        ]

        for name, sig, step_init in test_cases:
            y_ref, _ = bandpass_causal_sos(sig, 0.5, 60.0, 360.0, order=4, init_mode="step" if step_init else "zero")

            case_res = {}
            if exe_f32 is not None and exe_f64 is not None:
                y_c32 = run_c_binary(exe_f32, sig, 360, step_init, tmpdir)
                y_c64 = run_c_binary(exe_f64, sig, 360, step_init, tmpdir)
                case_res["c_float32_state"] = eval_error(y_ref, y_c32)
                case_res["c_float64_state"] = eval_error(y_ref, y_c64)

                # Block-invariance check in C on first 7200 samples
                if name == "mitdb_100_30min":
                    seg = sig[:7200]
                    y_b1 = run_c_binary(exe_f64, seg, 1, True, tmpdir)
                    y_b32 = run_c_binary(exe_f64, seg, 32, True, tmpdir)
                    y_b360 = run_c_binary(exe_f64, seg, 360, True, tmpdir)
                    case_res["c_block_invariance_max_diff"] = float(
                        max(np.max(np.abs(y_b1 - y_b360)), np.max(np.abs(y_b32 - y_b360)))
                    )
            else:
                # No host C compiler -> run faithful Python simulation:
                # float64-state on full length; strict float32-state on first 36,000 samples (100s) for speed
                y_sim64 = simulate_c_sos_df2t(sig, sos, zi_unit, state_dtype=np.float64, step_init=step_init)
                case_res["sim_float64_state_full"] = eval_error(y_ref, y_sim64)

                n_f32 = min(len(sig), 36000)
                y_sim32 = simulate_c_sos_df2t(sig[:n_f32], sos, zi_unit, state_dtype=np.float32, step_init=step_init)
                case_res["sim_float32_state_100s"] = eval_error(y_ref[:n_f32], y_sim32)

            results["cases"][name] = case_res

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"=== B9 SOS Filter C/Float32 Parity (compiler={results['c_compiler_used']}) ===")
    for cname, cres in results["cases"].items():
        print(f"  [{cname}]")
        for mode, stats in cres.items():
            if isinstance(stats, dict):
                print(
                    f"    {mode:24s}: max_err={stats['max_abs_err']:.3e} mV, "
                    f"rmse={stats['rmse']:.3e}, drift(2nd/1st)={stats['drift_ratio_2nd_over_1st']}"
                )
            else:
                print(f"    {mode:24s}: {stats}")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
