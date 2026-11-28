"""
analyze_causal_filter.py (Phase B1, B2, B3, B5)
1. Export causal SOS Butterworth (order=4, 0.5-60 Hz, fs=360 Hz) coefficients to JSON & C header.
2. Compute theoretical group delay across 5-40 Hz (QRS band) and empirical R-peak delay on VAL records (B2).
3. Measure step/startup settling time to determine settle_samples (B5).
4. Compare causal (offset-compensated) vs filtfilt waveforms: RMSE, correlation, R-amp ratio,
   ST/T energy ratio, and plot 8 representative beats (N, S, V, F) (B3).
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.signal import group_delay, sosfilt, sosfilt_zi

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import load_record
from src.data.preprocessing import bandpass_butterworth, bandpass_causal_sos, design_causal_sos, zscore_normalize
from src.data.segmentation import AAMI_MAP, CLASS_NAMES

OUT_DIR = ROOT / "results" / "streaming" / "b_waveform"
COEFF_JSON = ROOT / "results" / "streaming" / "causal_sos_coeffs.json"
COEFF_H = ROOT / "esp32s3" / "streaming" / "sos_filter_coeffs.h"


def compute_sos_group_delay(sos: np.ndarray, fs: float = 360.0):
    freqs = np.linspace(0.5, 60.0, 1200)
    w = 2.0 * np.pi * freqs / fs
    gd_total = np.zeros_like(freqs)
    for sec in sos:
        b = sec[:3]
        a = sec[3:]
        _, gd = group_delay((b, a), w=w)
        gd_total += gd
    return freqs, gd_total


def measure_settling_time(sos: np.ndarray, fs: float = 360.0):
    n = int(10 * fs)  # 10 seconds
    # Unit step response starting from zero state (worst-case DC jump of 1.0 mV)
    step = np.ones(n, dtype=np.float64)
    y_zero, _ = sosfilt(sos, step, zi=np.zeros((sos.shape[0], 2)))
    # Step response with sosfilt_zi * x[0] initialization (constant DC = 1.0 mV)
    y_step_init, _ = sosfilt(sos, step, zi=sosfilt_zi(sos) * 1.0)

    # Find last sample where |y_zero| > threshold (1% and 0.5% of step)
    def last_exceed(arr, thr):
        idx = np.where(np.abs(arr) > thr)[0]
        return int(idx[-1] + 1) if len(idx) > 0 else 0

    s_1pct = last_exceed(y_zero, 0.01)
    s_05pct = last_exceed(y_zero, 0.005)
    s_01pct = last_exceed(y_zero, 0.001)
    max_step_init_err = float(np.max(np.abs(y_step_init)))

    return {
        "zero_init_1pct_samples": s_1pct,
        "zero_init_1pct_sec": round(s_1pct / fs, 3),
        "zero_init_05pct_samples": s_05pct,
        "zero_init_05pct_sec": round(s_05pct / fs, 3),
        "zero_init_01pct_samples": s_01pct,
        "zero_init_01pct_sec": round(s_01pct / fs, 3),
        "step_init_constant_dc_max_abs_err": max_step_init_err,
        "y_zero_curve": y_zero,
        "y_step_init_curve": y_step_init,
    }


def export_sos_coeffs(sos: np.ndarray, fs: float, lowcut: float, highcut: float, order: int):
    zi_unit = sosfilt_zi(sos)
    COEFF_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(COEFF_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "filter_type": "butterworth_bandpass_causal_sos",
                "fs": fs,
                "lowcut_hz": lowcut,
                "highcut_hz": highcut,
                "order": order,
                "n_sections": int(sos.shape[0]),
                "sos": sos.tolist(),
                "zi_unit": zi_unit.tolist(),
            },
            f,
            indent=2,
        )

    COEFF_H.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "#ifndef SOS_FILTER_COEFFS_H",
        "#define SOS_FILTER_COEFFS_H",
        "",
        f"// Butterworth bandpass causal SOS: order={order}, {lowcut}-{highcut} Hz, fs={fs} Hz",
        f"#define ECG_SOS_NUM_SECTIONS {sos.shape[0]}",
        f"#define ECG_FS_HZ {fs:.1f}f",
        "",
        "// Each section: {b0, b1, b2, a1, a2} (a0 = 1.0 normalized)",
        "static const float ECG_SOS_COEFFS_F32[ECG_SOS_NUM_SECTIONS][5] = {",
    ]
    for sec in sos:
        lines.append(
            f"    {{{sec[0]:.10e}f, {sec[1]:.10e}f, {sec[2]:.10e}f, {sec[4]:.10e}f, {sec[5]:.10e}f}},"
        )
    lines.append("};")
    lines.append("")
    lines.append("static const float ECG_SOS_ZI_UNIT_F32[ECG_SOS_NUM_SECTIONS][2] = {")
    for z in zi_unit:
        lines.append(f"    {{{z[0]:.10e}f, {z[1]:.10e}f}},")
    lines.append("};")
    lines.append("")
    lines.append("#endif // SOS_FILTER_COEFFS_H")
    lines.append("")
    COEFF_H.write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "configs" / "dataset_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    fs = float(cfg["signal"]["sampling_rate"])
    lowcut = float(cfg["preprocessing"]["lowcut_hz"])
    highcut = float(cfg["preprocessing"]["highcut_hz"])
    order = int(cfg["preprocessing"]["butterworth_order"])
    before_r = int(cfg["window"]["before_r"])
    after_r = int(cfg["window"]["after_r"])
    val_records = [int(r) for r in cfg["splits"]["val_records"]]

    sos = design_causal_sos(lowcut=lowcut, highcut=highcut, fs=fs, order=order)
    export_sos_coeffs(sos, fs, lowcut, highcut, order)

    # B2 theoretical group delay
    freqs, gd = compute_sos_group_delay(sos, fs=fs)
    qrs_mask = (freqs >= 5.0) & (freqs <= 40.0)
    gd_qrs = gd[qrs_mask]
    gd_stats = {
        "qrs_band_hz": [5.0, 40.0],
        "mean_samples": float(np.mean(gd_qrs)),
        "median_samples": float(np.median(gd_qrs)),
        "min_samples": float(np.min(gd_qrs)),
        "max_samples": float(np.max(gd_qrs)),
        "at_10hz_samples": float(gd[np.argmin(np.abs(freqs - 10.0))]),
        "at_15hz_samples": float(gd[np.argmin(np.abs(freqs - 15.0))]),
        "at_20hz_samples": float(gd[np.argmin(np.abs(freqs - 20.0))]),
        "mean_ms": float(np.mean(gd_qrs) * 1000.0 / fs),
        "median_ms": float(np.median(gd_qrs) * 1000.0 / fs),
    }

    # B5 settling time
    settle = measure_settling_time(sos, fs=fs)
    # Also measure empirical transient on VAL records: difference between step-init and steady-state
    # Using 2.0 s (720 samples) as practical settle window check
    emp_settle_errs = []
    for rec_id in val_records:
        raw, _, _ = load_record(rec_id)
        y_step, _ = bandpass_causal_sos(raw[:3600], lowcut, highcut, fs, order, init_mode="step")
        y_zero, _ = bandpass_causal_sos(raw[:3600], lowcut, highcut, fs, order, init_mode="zero")
        diff = np.abs(y_step - y_zero)
        idx = np.where(diff > 1e-3)[0]
        emp_settle_errs.append(int(idx[-1] + 1) if len(idx) > 0 else 0)
    recommended_settle_samples = int(max(720, settle["zero_init_1pct_samples"]))  # >= 2.0 s

    # B2 empirical R-peak delay on VAL records (after settling)
    r_shifts = []
    xcorr_shifts = []
    per_rec_delays = []
    search_pre = 5
    search_post = 25

    for rec_id in val_records:
        raw, ann_s, ann_sym = load_record(rec_id)
        y_ff = bandpass_butterworth(raw, lowcut, highcut, fs, order)
        y_ca, _ = bandpass_causal_sos(raw, lowcut, highcut, fs, order, init_mode="step")

        rec_r_shifts = []
        rec_xc_shifts = []
        for r_pos, sym in zip(ann_s, ann_sym):
            if sym not in AAMI_MAP:
                continue
            r_pos = int(r_pos)
            if r_pos < max(recommended_settle_samples, before_r + 30) or r_pos + after_r + 30 > len(raw):
                continue

            # Polarity-matched peak shift around r_pos
            local_ff = y_ff[r_pos - 5 : r_pos + 6]
            if abs(np.max(local_ff)) >= abs(np.min(local_ff)):
                ff_pk = (r_pos - 5) + int(np.argmax(local_ff))
                ca_seg = y_ca[ff_pk - search_pre : ff_pk + search_post + 1]
                ca_pk = (ff_pk - search_pre) + int(np.argmax(ca_seg))
            else:
                ff_pk = (r_pos - 5) + int(np.argmin(local_ff))
                ca_seg = y_ca[ff_pk - search_pre : ff_pk + search_post + 1]
                ca_pk = (ff_pk - search_pre) + int(np.argmin(ca_seg))
            rec_r_shifts.append(ca_pk - ff_pk)

            # Local QRS cross-correlation lag (window +/- 20 samples around r_pos)
            w_ff = y_ff[r_pos - 20 : r_pos + 21]
            best_lag = 0
            best_corr = -1e9
            for lag in range(-2, 16):
                w_ca = y_ca[r_pos - 20 + lag : r_pos + 21 + lag]
                c = float(np.dot(w_ff, w_ca))
                if c > best_corr:
                    best_corr = c
                    best_lag = lag
            rec_xc_shifts.append(best_lag)

        r_shifts.extend(rec_r_shifts)
        xcorr_shifts.extend(rec_xc_shifts)
        per_rec_delays.append({
            "record_id": rec_id,
            "n_beats": len(rec_r_shifts),
            "r_peak_median": float(np.median(rec_r_shifts)),
            "r_peak_p95": float(np.percentile(rec_r_shifts, 95)),
            "xcorr_median": float(np.median(rec_xc_shifts)),
            "xcorr_mean": float(np.mean(rec_xc_shifts)),
        })

    r_shifts_arr = np.array(r_shifts, dtype=np.float64)
    xc_arr = np.array(xcorr_shifts, dtype=np.float64)
    chosen_offset = int(round(float(np.median(r_shifts_arr))))

    delay_summary = {
        "theoretical_group_delay": gd_stats,
        "empirical_val_r_peak_shift": {
            "n_beats": int(len(r_shifts_arr)),
            "median_samples": float(np.median(r_shifts_arr)),
            "mean_samples": float(np.mean(r_shifts_arr)),
            "std_samples": float(np.std(r_shifts_arr)),
            "p5_samples": float(np.percentile(r_shifts_arr, 5)),
            "p95_samples": float(np.percentile(r_shifts_arr, 95)),
            "median_ms": float(np.median(r_shifts_arr) * 1000.0 / fs),
            "p95_ms": float(np.percentile(r_shifts_arr, 95) * 1000.0 / fs),
        },
        "empirical_val_qrs_xcorr_lag": {
            "median_samples": float(np.median(xc_arr)),
            "mean_samples": float(np.mean(xc_arr)),
            "std_samples": float(np.std(xc_arr)),
            "p95_samples": float(np.percentile(xc_arr, 95)),
        },
        "chosen_fixed_offset_samples": chosen_offset,
        "chosen_fixed_offset_ms": round(chosen_offset * 1000.0 / fs, 3),
        "per_record_val": per_rec_delays,
    }

    # B3 Waveform comparison on VAL records with chosen_offset
    beat_rows = []
    example_beats = {0: [], 1: [], 2: [], 3: []}  # N, S, V, F (2 each)

    for rec_id in val_records:
        raw, ann_s, ann_sym = load_record(rec_id)
        y_ff = bandpass_butterworth(raw, lowcut, highcut, fs, order)
        y_ca, _ = bandpass_causal_sos(raw, lowcut, highcut, fs, order, init_mode="step")

        for r_pos, sym in zip(ann_s, ann_sym):
            if sym not in AAMI_MAP:
                continue
            cls_id = AAMI_MAP[sym]
            r_pos = int(r_pos)
            r_ca = r_pos + chosen_offset
            if r_pos < max(recommended_settle_samples, before_r) or r_ca - before_r < 0 or r_ca + after_r > len(raw):
                continue
            if r_pos + after_r > len(raw):
                continue

            w_ff = y_ff[r_pos - before_r : r_pos + after_r]
            w_ca = y_ca[r_ca - before_r : r_ca + after_r]
            z_ff = zscore_normalize(w_ff)
            z_ca = zscore_normalize(w_ca)

            rmse_mv = float(np.sqrt(np.mean((w_ca - w_ff) ** 2)))
            rmse_z = float(np.sqrt(np.mean((z_ca - z_ff) ** 2)))
            corr = float(np.corrcoef(w_ff, w_ca)[0, 1])

            # R-peak amplitude ratio (max abs within +/- 10 samples of R index=99)
            r_amp_ff = float(np.max(np.abs(w_ff[before_r - 10 : before_r + 11])))
            r_amp_ca = float(np.max(np.abs(w_ca[before_r - 10 : before_r + 11])))
            r_amp_ratio = r_amp_ca / max(r_amp_ff, 1e-8)

            # ST/T segment energy ratio: [R+20 : R+140] (~55 to 390 ms post-R)
            st_ff = float(np.sum(w_ff[before_r + 20 : before_r + 140] ** 2))
            st_ca = float(np.sum(w_ca[before_r + 20 : before_r + 140] ** 2))
            st_energy_ratio = st_ca / max(st_ff, 1e-12)

            beat_rows.append({
                "record_id": rec_id,
                "r_pos": r_pos,
                "class": CLASS_NAMES[cls_id],
                "rmse_mv": rmse_mv,
                "rmse_zscore": rmse_z,
                "corr": corr,
                "r_amp_ratio": r_amp_ratio,
                "st_t_energy_ratio": st_energy_ratio,
            })

            if cls_id in example_beats and len(example_beats[cls_id]) < 2:
                # pick beats separated by at least 2000 samples for variety
                if not example_beats[cls_id] or abs(r_pos - example_beats[cls_id][-1]["r_pos"]) > 2000:
                    example_beats[cls_id].append({
                        "record_id": rec_id,
                        "r_pos": r_pos,
                        "symbol": sym,
                        "class": CLASS_NAMES[cls_id],
                        "w_ff": w_ff,
                        "w_ca": w_ca,
                        "z_ff": z_ff,
                        "z_ca": z_ca,
                        "corr": corr,
                        "rmse_z": rmse_z,
                    })

    # Aggregate waveform stats overall & per class
    wf_summary = {}
    for group_name, subset in [("ALL", beat_rows)] + [
        (cname, [r for r in beat_rows if r["class"] == cname]) for cname in ["N", "S", "V", "F"]
    ]:
        if not subset:
            continue
        wf_summary[group_name] = {
            "n_beats": len(subset),
            "rmse_mv_mean": round(float(np.mean([r["rmse_mv"] for r in subset])), 6),
            "rmse_zscore_mean": round(float(np.mean([r["rmse_zscore"] for r in subset])), 6),
            "corr_mean": round(float(np.mean([r["corr"] for r in subset])), 6),
            "corr_p05": round(float(np.percentile([r["corr"] for r in subset], 5)), 6),
            "r_amp_ratio_median": round(float(np.median([r["r_amp_ratio"] for r in subset])), 6),
            "st_t_energy_ratio_median": round(float(np.median([r["st_t_energy_ratio"] for r in subset])), 6),
        }

    # Save CSV summary
    csv_path = OUT_DIR / "waveform_metrics_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fields = ["group", "n_beats", "rmse_mv_mean", "rmse_zscore_mean", "corr_mean", "corr_p05", "r_amp_ratio_median", "st_t_energy_ratio_median"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for g, vals in wf_summary.items():
            w.writerow({"group": g, **vals})

    # Plot 1: 8 representative beats (Z-scored, as seen by CNN)
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    t_ms = (np.arange(before_r + after_r) - before_r) * 1000.0 / fs
    for row_idx, cls_id in enumerate([0, 1, 2, 3]):
        for col_idx in range(2):
            ax = axes[row_idx, col_idx]
            if col_idx < len(example_beats[cls_id]):
                b = example_beats[cls_id][col_idx]
                ax.plot(t_ms, b["z_ff"], label="filtfilt (E0)", linewidth=1.2)
                ax.plot(t_ms, b["z_ca"], label=f"causal SOS +{chosen_offset}samp (E1)", linewidth=1.1, linestyle="--")
                ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.8)
                ax.set_title(
                    f"Class {b['class']} ('{b['symbol']}') | Rec {b['record_id']} @ {b['r_pos']} | "
                    f"r={b['corr']:.3f}, RMSE_z={b['rmse_z']:.3f}",
                    fontsize=9,
                )
                if row_idx == 0 and col_idx == 0:
                    ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Time relative to R-peak (ms)")
    axes[-1, 1].set_xlabel("Time relative to R-peak (ms)")
    fig.suptitle(f"Causal SOS (offset=+{chosen_offset} samples) vs Offline filtfilt (Z-scored Beats)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "waveform_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Group delay + step settling response
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(freqs, gd, linewidth=1.5)
    ax1.axvspan(5.0, 40.0, color="orange", alpha=0.15, label="QRS band (5-40 Hz)")
    ax1.axhline(chosen_offset, color="red", linestyle="--", label=f"Chosen offset = {chosen_offset} samples")
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("Group Delay (samples)")
    ax1.set_title("Causal SOS Butterworth (Order 4, 0.5-60 Hz) Group Delay")
    ax1.set_ylim(0, min(60, float(np.percentile(gd, 95)) * 1.5))
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    t_settle = np.arange(len(settle["y_zero_curve"])) / fs
    ax2.plot(t_settle, settle["y_zero_curve"], label="zero init (unit step)")
    ax2.plot(t_settle, settle["y_step_init_curve"], label="sosfilt_zi * x[0] init", linestyle="--")
    ax2.axhline(0.01, color="gray", linestyle=":", linewidth=0.8)
    ax2.axhline(-0.01, color="gray", linestyle=":", linewidth=0.8)
    ax2.axvline(recommended_settle_samples / fs, color="red", linestyle="--", label=f"Settle = {recommended_settle_samples} samp ({recommended_settle_samples/fs:.2f}s)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Response")
    ax2.set_title("Filter Startup / Settling Response")
    ax2.set_xlim(0, 4.0)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "filter_response.png", dpi=150)
    plt.close(fig)

    full_report = {
        "delay_analysis": delay_summary,
        "settling_analysis": {
            "zero_init_1pct_samples": settle["zero_init_1pct_samples"],
            "zero_init_1pct_sec": settle["zero_init_1pct_sec"],
            "zero_init_05pct_samples": settle["zero_init_05pct_samples"],
            "zero_init_05pct_sec": settle["zero_init_05pct_sec"],
            "zero_init_01pct_samples": settle["zero_init_01pct_samples"],
            "zero_init_01pct_sec": settle["zero_init_01pct_sec"],
            "step_init_constant_dc_max_abs_err": settle["step_init_constant_dc_max_abs_err"],
            "val_records_step_vs_zero_diff_gt_1e3_samples": emp_settle_errs,
            "recommended_settle_samples": recommended_settle_samples,
            "recommended_settle_sec": round(recommended_settle_samples / fs, 3),
        },
        "waveform_comparison_val": wf_summary,
    }
    with open(OUT_DIR / "b2_b3_b5_analysis.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print("=== B2/B3/B5 Causal SOS Filter Analysis ===")
    print(f"Group delay (5-40 Hz): median={gd_stats['median_samples']:.2f} samp ({gd_stats['median_ms']:.2f} ms), mean={gd_stats['mean_samples']:.2f} samp")
    print(f"Empirical VAL R-peak shift: median={delay_summary['empirical_val_r_peak_shift']['median_samples']:.2f}, p95={delay_summary['empirical_val_r_peak_shift']['p95_samples']:.2f} samp -> chosen offset = {chosen_offset} samp ({delay_summary['chosen_fixed_offset_ms']:.2f} ms)")
    print(f"Empirical VAL QRS xcorr lag: median={delay_summary['empirical_val_qrs_xcorr_lag']['median_samples']:.2f}, mean={delay_summary['empirical_val_qrs_xcorr_lag']['mean_samples']:.2f} samp")
    print(f"Settling time (zero init 1%): {settle['zero_init_1pct_samples']} samp ({settle['zero_init_1pct_sec']} s) | recommended settle_samples = {recommended_settle_samples} ({recommended_settle_samples/fs:.2f} s)")
    print(f"Waveform ALL (VAL): corr={wf_summary['ALL']['corr_mean']:.4f}, RMSE_z={wf_summary['ALL']['rmse_zscore_mean']:.4f}, R_amp_ratio={wf_summary['ALL']['r_amp_ratio_median']:.4f}, ST/T_energy_ratio={wf_summary['ALL']['st_t_energy_ratio_median']:.4f}")
    for c in ["N", "S", "V", "F"]:
        if c in wf_summary:
            print(f"  Class {c}: n={wf_summary[c]['n_beats']}, corr={wf_summary[c]['corr_mean']:.4f}, RMSE_z={wf_summary[c]['rmse_zscore_mean']:.4f}, ST/T_ratio={wf_summary[c]['st_t_energy_ratio_median']:.4f}")


if __name__ == "__main__":
    main()
