"""
check_raw_data.py (Phase A4)
Inspect raw MIT-BIH records (all 44 included records across train/val/test):
units, ADC gain, baseline, ADC resolution, DC offset, p1-p99 amplitude, saturation ratio.
Outputs results/streaming/data_sanity.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import wfdb
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

CFG_PATH = ROOT / "configs" / "dataset_config.yaml"
OUT_CSV = ROOT / "results" / "streaming" / "data_sanity.csv"


def main():
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    local_path = Path(cfg["database"]["local_path"])
    ch_idx = int(cfg["signal"]["channel_index"])
    expected_lead = cfg["signal"]["lead"]

    split_records = []
    for split_name, key in [("train", "train_records"), ("val", "val_records"), ("test", "test_records")]:
        for rec_id in cfg["splits"][key]:
            split_records.append((split_name, int(rec_id)))

    rows = []
    lead_mismatches = []

    for split_name, rec_id in split_records:
        rec_path = str(local_path / str(rec_id))
        rec_phys = wfdb.rdrecord(rec_path, physical=True)
        rec_dig = wfdb.rdrecord(rec_path, physical=False)

        sig_name = rec_phys.sig_name[ch_idx]
        if sig_name != expected_lead:
            lead_mismatches.append((rec_id, sig_name))

        p_sig = rec_phys.p_signal[:, ch_idx].astype(np.float64)
        d_sig = rec_dig.d_signal[:, ch_idx]

        fs = float(rec_phys.fs)
        n_samples = int(len(p_sig))
        units = rec_phys.units[ch_idx]
        adc_gain = float(rec_phys.adc_gain[ch_idx])
        baseline = int(rec_phys.baseline[ch_idx])
        adc_zero = int(rec_phys.adc_zero[ch_idx])
        adc_res = int(rec_phys.adc_res[ch_idx])

        # MIT-BIH 212 format is 11-bit unsigned [0, 2047] centered at adc_zero=1024
        d_low = adc_zero - (1 << (adc_res - 1))
        d_high = adc_zero + (1 << (adc_res - 1)) - 1
        sat_mask = (d_sig <= d_low) | (d_sig >= d_high)
        n_sat = int(np.sum(sat_mask))
        n_nan = int(np.sum(~np.isfinite(p_sig)))

        p1, p50, p99 = np.percentile(p_sig, [1, 50, 99])

        rows.append({
            "record_id": rec_id,
            "split": split_name,
            "sig_name": sig_name,
            "fs": fs,
            "n_samples": n_samples,
            "duration_s": round(n_samples / fs, 2),
            "units": units,
            "adc_gain": adc_gain,
            "adc_res": adc_res,
            "adc_zero": adc_zero,
            "baseline": baseline,
            "dc_mean_mv": round(float(np.mean(p_sig)), 6),
            "dc_median_mv": round(float(p50), 6),
            "std_mv": round(float(np.std(p_sig)), 6),
            "p1_mv": round(float(p1), 6),
            "p99_mv": round(float(p99), 6),
            "p1_p99_span_mv": round(float(p99 - p1), 6),
            "min_mv": round(float(np.min(p_sig)), 6),
            "max_mv": round(float(np.max(p_sig)), 6),
            "d_min": int(np.min(d_sig)),
            "d_max": int(np.max(d_sig)),
            "n_nan": n_nan,
            "n_saturated": n_sat,
            "pct_saturated": round(100.0 * n_sat / max(n_samples, 1), 6),
        })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Inspected {len(rows)} records -> {OUT_CSV}")
    print(f"Lead mismatches (channel {ch_idx} != {expected_lead}): {lead_mismatches}")
    sat_recs = [(r["record_id"], r["n_saturated"], r["pct_saturated"]) for r in rows if r["n_saturated"] > 0]
    print(f"Records with ADC saturation: {sat_recs if sat_recs else 'None'}")
    nan_recs = [r["record_id"] for r in rows if r["n_nan"] > 0]
    print(f"Records with NaN/Inf: {nan_recs if nan_recs else 'None'}")
    dc_vals = [r["dc_mean_mv"] for r in rows]
    span_vals = [r["p1_p99_span_mv"] for r in rows]
    print(f"DC mean range (mV): [{min(dc_vals):.4f}, {max(dc_vals):.4f}]")
    print(f"p1-p99 span range (mV): [{min(span_vals):.4f}, {max(span_vals):.4f}]")


if __name__ == "__main__":
    main()
