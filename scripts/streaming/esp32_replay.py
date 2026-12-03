"""
esp32_replay.py (Pre-board Step S6 -> executes Phases D3, D4, D5, E1-E4 on real ESP32-S3)
Sends raw MIT-BIH ECG blocks (and optional 200 BPM stress-test) to esp32s3/ecg_streaming
over UART/USB Serial using the CRC16-protected binary protocol (ecg_protocol.c),
receives per-beat timing/RAM/logit CSV logs, compares against Python M3 reference, and writes:
  - results/streaming/d_latency.csv       (per-stage median/p95/max + end-to-end L1)
  - results/streaming/d_ram.json          (peak internal SRAM & model RAM)
  - results/streaming/e_esp32_parity.json (Python vs ESP32-S3 R-peak/logit/label parity + metrics)

Usage (real board):
  python scripts/streaming/esp32_replay.py --port COM5 --records 100 200 222 232 --run-200bpm

Usage (PC dry-run without hardware):
  python scripts/streaming/esp32_replay.py --dry-run --records 100 --max-seconds 60 --run-200bpm
"""
import argparse
import csv
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import load_record
from scripts.streaming.eval_e2_models import stream_m3_inputs
from scripts.streaming.frozen_m3 import load_wave_executor, patient_test_records
from src.streaming.eval_matching import filter_valid_annotations, match_detections_to_gt

SYNC0 = 0xAA
SYNC1 = 0x55
CMD_RESET = 0x01
CMD_BLOCK = 0x02
CMD_STATS = 0x03
CMD_SELFTEST = 0x04
CMD_PING = 0x05

OUT_DIR = ROOT / "results" / "streaming"
C_DIR = ROOT / "esp32s3" / "streaming"
SPLIT_CFG = ROOT / "configs" / "streaming" / "detector_split.yaml"
S1_META = ROOT / "results" / "streaming" / "s1_m3_onnx_export.json"


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else ((crc << 1) & 0xFFFF)
    return crc


def encode_frame(cmd: int, seq: int, samples: np.ndarray = None) -> bytes:
    if samples is None or len(samples) == 0:
        n_samp = 0
        payload = b""
    else:
        arr = np.asarray(samples, dtype="<f4")
        n_samp = len(arr)
        payload = arr.tobytes()
    body = struct.pack("<BHH", cmd, seq & 0xFFFF, n_samp) + payload
    crc = crc16_ccitt(body)
    return bytes([SYNC0, SYNC1]) + body + struct.pack("<H", crc)


class LinkBase:
    def write(self, data: bytes) -> None:
        raise NotImplementedError

    def readline(self, timeout_s: float = 5.0) -> str:
        raise NotImplementedError

    def close(self) -> None:
        pass


class SerialLink(LinkBase):
    def __init__(self, port: str, baud: int = 115200):
        try:
            import serial
        except ImportError:
            idf_site = r"C:\Users\vietc\ESP_SDK\Espressif\python_env\idf5.5_py3.11_env\Lib\site-packages"
            if idf_site not in sys.path:
                sys.path.append(idf_site)
            import serial
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = baud
        self.ser.timeout = 0.5
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()
        self.ser.dtr = False
        self.ser.rts = False
        time.sleep(0.2)
        self.ser.reset_input_buffer()

    def hard_reset_and_capture(self, timeout_s: float = 20.0) -> list:
        """Toggle RTS to hard-reset ESP32-S3 and capture boot + selftest log until READY_FOR_UART_REPLAY."""
        self.ser.reset_input_buffer()
        self.ser.dtr = False
        self.ser.rts = True
        time.sleep(0.12)
        self.ser.rts = False
        lines = []
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            raw = self.ser.readline()
            if not raw:
                continue
            ln = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            lines.append(ln)
            if "READY_FOR_UART_REPLAY" in ln:
                break
        return lines

    def write(self, data: bytes) -> None:
        self.ser.write(data)
        self.ser.flush()

    def readline(self, timeout_s: float = 5.0) -> str:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            raw = self.ser.readline()
            if raw:
                return raw.decode("utf-8", errors="replace").strip()
        raise TimeoutError("Timed out waiting for line from ESP32-S3")

    def close(self) -> None:
        self.ser.close()


class SubprocessLink(LinkBase):
    def __init__(self, exe: Path):
        self.proc = subprocess.Popen(
            [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        # Wait for READY_FOR_UART_REPLAY
        for _ in range(50):
            ln = self.readline(timeout_s=5.0)
            if "READY_FOR_UART_REPLAY" in ln:
                break

    def write(self, data: bytes) -> None:
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def readline(self, timeout_s: float = 5.0) -> str:
        raw = self.proc.stdout.readline()
        if not raw:
            raise EOFError("Simulator closed stdout")
        return raw.decode("utf-8", errors="replace").strip()

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.terminate()
        self.proc.wait(timeout=3)


class ReplayClient:
    def __init__(self, link: LinkBase):
        self.link = link
        self.seq = 1

    def _next_seq(self) -> int:
        s = self.seq
        self.seq = (self.seq + 1) & 0xFFFF
        return s

    def ping(self) -> bool:
        for _ in range(3):
            s = self._next_seq()
            self.link.write(encode_frame(CMD_PING, s))
            try:
                for _ in range(200):
                    ln = self.link.readline(timeout_s=2.0)
                    if ln.startswith(f"PONG,{s}"):
                        return True
            except TimeoutError:
                continue
        return False

    def reset_stream(self, settle_samples: int = 1335) -> None:
        s = self._next_seq()
        self.link.write(encode_frame(CMD_RESET, s, np.array([float(settle_samples)], dtype=np.float32)))
        while True:
            ln = self.link.readline(timeout_s=5.0)
            if ln.startswith(f"ACK,{s},"):
                return

    def get_stats(self) -> dict:
        s = self._next_seq()
        self.link.write(encode_frame(CMD_STATS, s))
        while True:
            ln = self.link.readline(timeout_s=5.0)
            if ln.startswith("STATS,"):
                kv = {}
                for part in ln.split(",")[1:]:
                    if "=" in part:
                        k, v = part.split("=", 1)
                        kv[k] = int(v)
                return kv

    def stream_signal(self, raw_sig: np.ndarray, block_size: int = 360, realtime: bool = False):
        if not 1 <= block_size <= 512:
            raise ValueError("UART blocks support 1 to 512 samples")
        beats = []
        self.block_times = []
        n = len(raw_sig)
        stream_start = time.perf_counter()
        for start in range(0, n, block_size):
            chunk = raw_sig[start : start + block_size].astype(np.float32)
            if realtime:
                last_sample_time = stream_start + (start + len(chunk) - 1) / 360.0
                time.sleep(max(0, last_sample_time - time.perf_counter()))
            s = self._next_seq()
            first_beat = len(beats)
            block_time = None
            self.link.write(encode_frame(CMD_BLOCK, s, chunk))
            while True:
                ln = self.link.readline(timeout_s=10.0)
                if ln.startswith("BEAT,"):
                    p = ln.split(",")
                    beats.append({
                        "idx": int(p[1]),
                        "r_pos": int(p[2]),
                        "det_at": int(p[3]),
                        "emit_at": int(p[4]),
                        "rr": [float(p[5]), float(p[6]), float(p[7])],
                        "logits": [float(p[8]), float(p[9])],
                        "pred": int(p[10]),
                        "t_filt_us": int(p[11]),
                        "t_det_us": int(p[12]),
                        "t_win_us": int(p[13]),
                        "t_inf_us": int(p[14]),
                        "heap_free": int(p[15]),
                        "heap_min": int(p[16]),
                    })
                    if realtime:
                        r_time = stream_start + int(p[2]) / 360.0
                        beats[-1]["replay_latency_us"] = (time.perf_counter() - r_time) * 1e6
                elif ln.startswith("BLOCK,"):
                    samples, filt, det, win = map(int, ln.split(",")[1:])
                    if samples != len(chunk) or block_time is not None:
                        raise ValueError(f"Invalid timing for block {s}")
                    block_time = (samples, filt, det, win)
                elif ln.startswith(f"ACK,{s},"):
                    if int(ln.split(",")[2]) != len(beats) - first_beat:
                        raise ValueError(f"Missing beat output for block {s}")
                    if block_time is not None:
                        infer = sum(b["t_inf_us"] for b in beats[first_beat:])
                        self.block_times.append((*block_time, infer))
                    break
        return beats


def make_synthetic_200bpm(duration_sec: float = 30.0, fs: float = 360.0):
    n = int(duration_sec * fs)
    sig = np.zeros(n, dtype=np.float32)
    rr_samp = int(round(fs * 60.0 / 200.0))  # 108 samples
    peaks = np.arange(150, n - 200, rr_samp)
    for rp in peaks:
        idx = np.arange(max(0, rp - 14), min(n, rp + 15))
        sig[idx] += (1.8 * np.exp(-0.5 * ((idx - rp) / 2.8) ** 2) - 0.35 * np.exp(-0.5 * ((idx - (rp + 6)) / 3.0) ** 2)).astype(np.float32)
    return sig, peaks


def run_python_reference(
    raw: np.ndarray,
    settle_samples: int,
    w_rr: np.ndarray,
    logit_diff_th: float,
    fp32_model=None,
    ppq_executor=None,
):
    res, rrs = stream_m3_inputs(raw, settle_samples)

    fp32_logits = None
    fp32_preds = None
    if fp32_model is not None and len(res.X) > 0:
        import torch
        outs = []
        with torch.no_grad():
            for i in range(0, len(res.X), 256):
                xb = torch.from_numpy(res.X[i : i + 256]).float().unsqueeze(1)
                rb = torch.from_numpy(rrs[i : i + 256]).float()
                outs.append(fp32_model(xb, rb).numpy())
        fp32_logits = np.concatenate(outs, axis=0).astype(np.float32)
        fp32_preds = ((fp32_logits[:, 1] - fp32_logits[:, 0]) >= logit_diff_th).astype(int)

    ppq_logits = None
    ppq_preds = None
    if ppq_executor is not None and len(res.X) > 0:
        import torch
        outs = []
        with torch.no_grad():
            for i in range(0, len(res.X), 256):
                xb = torch.from_numpy(res.X[i : i + 256]).float().unsqueeze(1)
                w_out = ppq_executor.forward(inputs=xb)[0].cpu().numpy().astype(np.float32)
                outs.append(w_out)
        wave_logits = np.concatenate(outs, axis=0).astype(np.float32)
        ppq_logits = wave_logits + (rrs @ w_rr.T).astype(np.float32)
        ppq_preds = ((ppq_logits[:, 1] - ppq_logits[:, 0]) >= logit_diff_th).astype(int)

    return res.r_positions, rrs, fp32_logits, fp32_preds, ppq_logits, ppq_preds


def compile_dry_run_sim(tmpdir: Path) -> Path:
    compiler = shutil.which("gcc") or shutil.which("clang")
    assert compiler, "GCC/Clang required for --dry-run"
    exe = tmpdir / "sim_uart_device.exe"
    cmd = [
        compiler, "-O2", "-std=c99", "-DECG_SOS_DOUBLE_STATE=1",
        f"-I{C_DIR}",
        str(C_DIR / "sos_filter.c"),
        str(C_DIR / "rpeak_detector.c"),
        str(C_DIR / "streaming_windower.c"),
        str(C_DIR / "rr_tracker.c"),
        str(C_DIR / "ecg_protocol.c"),
        str(C_DIR / "sim_uart_device.c"),
        "-lm", "-o", str(exe),
    ]
    subprocess.run(cmd, check=True)
    return exe


def compute_aami_metrics(all_gt_cls, all_det_probs, all_det_preds, all_rec_ids, total_gt_non_n):
    """Compute binary + AAMI per-class metrics on matched beats (plus e2e recall)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    gt = np.asarray(all_gt_cls, dtype=int)
    pr = np.asarray(all_det_preds, dtype=int)
    pb = np.asarray(all_det_probs, dtype=np.float64)
    rc = np.asarray(all_rec_ids, dtype=int)
    y2 = (gt > 0).astype(int)

    tp = int(np.sum((y2 == 1) & (pr == 1)))
    fn = int(np.sum((y2 == 1) & (pr == 0)))
    tn = int(np.sum((y2 == 0) & (pr == 0)))
    fp = int(np.sum((y2 == 0) & (pr == 1)))

    res = {
        "n_matched": int(len(gt)),
        "total_gt_non_n": int(total_gt_non_n),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "recall_matched": round(tp / (tp + fn), 5) if tp + fn else None,
        "recall_e2e": round(tp / total_gt_non_n, 5) if total_gt_non_n else None,
        "specificity_n": round(tn / (tn + fp), 5) if tn + fp else None,
        "precision_non_n": round(tp / (tp + fp), 5) if tp + fp else None,
    }
    if len(np.unique(y2)) == 2:
        res["pr_auc"] = round(float(average_precision_score(y2, pb)), 5)
        res["auroc"] = round(float(roc_auc_score(y2, pb)), 5)

    cls_names = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}
    per_cls = {}
    for cid, cname in cls_names.items():
        mask = gt == cid
        cnt = int(np.sum(mask))
        if cnt > 0:
            if cid == 0:
                acc = float(np.mean(pr[mask] == 0))
            else:
                acc = float(np.mean(pr[mask] == 1))
            per_cls[cname] = {"n": cnt, "correct": int(round(acc * cnt)), "rate": round(acc, 5)}
    mask_s_no232 = (gt == 1) & (rc != 232)
    if int(np.sum(mask_s_no232)) > 0:
        cnt = int(np.sum(mask_s_no232))
        acc = float(np.mean(pr[mask_s_no232] == 1))
        per_cls["S_no232"] = {"n": cnt, "correct": int(round(acc * cnt)), "rate": round(acc, 5)}
    res["per_class"] = per_cls
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=str, default=None, help="ESP32-S3 COM port (e.g. COM9)")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--dry-run", action="store_true", help="Run against local C simulator (no hardware)")
    parser.add_argument("--records", type=int, nargs="*", default=[100, 200, 222, 232])
    parser.add_argument("--all-test", action="store_true", help="Replay the frozen patient-disjoint TEST (21 records)")
    parser.add_argument("--block-size", type=int, default=360)
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional cap per record for quick smoke")
    parser.add_argument("--realtime", action="store_true", help="Pace transmission at real-time 360 Hz")
    parser.add_argument("--run-200bpm", action="store_true", help="Run Phase D5 200 BPM stress test")
    parser.add_argument("--capture-boot-selftest", type=str, default=None, help="Hard-reset board and save boot selftest log")
    parser.add_argument("--out-prefix", type=str, default="frozen_", help="Optional prefix for output files")
    args = parser.parse_args()

    with open(SPLIT_CFG, "r", encoding="utf-8") as f:
        split_cfg = yaml.safe_load(f)
    rules = split_cfg["evaluation_rules"]
    settle = int(rules["start_exclude_samples"])
    record_ids = patient_test_records(split_cfg) if args.all_test else list(args.records)

    if not 1 <= args.block_size <= 512:
        parser.error("--block-size must be in [1, 512]")
    if not args.dry_run and not args.port:
        parser.error("Specify --port COMx or --dry-run")
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")
    with open(S1_META, "r", encoding="utf-8") as f:
        s1 = json.load(f)
    w_rr = np.array(s1["w_rr"], dtype=np.float32)
    th_val = float(s1["val_youden_j_th"])
    logit_diff_th = math.log(th_val / (1.0 - th_val))

    # Load PyTorch M3 FP32 + live ESP-PPQ m3_c_w8a16 references when running real records
    fp32_model = None
    ppq_executor = None
    if not args.dry_run and len(record_ids) > 0:
        import torch
        from src.models.cnn1d_binary_ds_rr import CNN1DBinaryDSRR
        ppq_executor = load_wave_executor()
        ckpt = torch.load(ROOT / s1["ckpt_path"], map_location="cpu", weights_only=False)
        fp32_model = CNN1DBinaryDSRR(variant="B", num_classes=2, rr_dim=3)
        fp32_model.load_state_dict(ckpt["model_state_dict"])
        fp32_model.eval()

    link = None
    tmpdir_ctx = tempfile.TemporaryDirectory() if args.dry_run else None
    try:
        if args.dry_run:
            exe = compile_dry_run_sim(Path(tmpdir_ctx.name))
            link = SubprocessLink(exe)
            mode_tag = "dry_run_sim"
        else:
            link = SerialLink(args.port, baud=args.baud)
            mode_tag = f"esp32s3_{args.port}"

        if args.capture_boot_selftest and isinstance(link, SerialLink):
            print(f"[{mode_tag}] Hard-resetting board and capturing boot self-test...", flush=True)
            boot_lines = link.hard_reset_and_capture(timeout_s=25.0)
            out_log = Path(args.capture_boot_selftest)
            out_log.parent.mkdir(parents=True, exist_ok=True)
            out_log.write_text("\n".join(boot_lines) + "\n", encoding="utf-8")
            print(f"[{mode_tag}] Captured {len(boot_lines)} lines -> {out_log}", flush=True)
            for ln in boot_lines:
                if any(k in ln for k in ("MODEL_LOADED=", "SELFTEST_", "READY_FOR_UART_REPLAY", "Build flags:", "BEAT,0,", "BEAT,16,")):
                    print("  |", ln, flush=True)

        client = ReplayClient(link)
        if not client.ping():
            raise ConnectionError("No reply to PING on the replay link")
        print(f"[{mode_tag}] PING -> PONG OK", flush=True)

        stress_res = None
        if args.run_200bpm:
            sig200, peaks200 = make_synthetic_200bpm(duration_sec=30.0)
            client.reset_stream(settle_samples=720)
            b200 = client.stream_signal(sig200, block_size=36, realtime=False)
            st200 = client.get_stats()
            r200 = np.array([b["r_pos"] for b in b200], dtype=np.int64)
            exp200 = int(np.sum(peaks200 >= 720))
            ok200 = bool(
                len(r200) > 1
                and np.all(np.diff(r200) > 0)
                and st200["drop_uf"] == 0
                and st200["drop_qf"] == 0
                and st200["crc_err"] == 0
                and st200["samples"] == len(sig200)
                and st200["beats"] == exp200
                and len(r200) == exp200
            )
            stress_res = {
                "expected_beats": exp200,
                "emitted_beats": int(len(r200)),
                "dropped_underflow": st200.get("drop_uf", 0),
                "dropped_queue_full": st200.get("drop_qf", 0),
                "crc_err": st200.get("crc_err", 0),
                "pass": ok200,
            }
            print(
                f"[D5 200 BPM] emitted={len(r200)}/{exp200}, drops={st200.get('drop_uf',0)}/{st200.get('drop_qf',0)}, "
                f"crc_err={st200.get('crc_err',0)} -> PASS={ok200}",
                flush=True,
            )

        all_beats = []
        all_blocks = []
        expected_blocks = 0
        per_rec_parity = {}
        ram_by_record = {}
        pooled_gt_cls = []
        pooled_probs = []
        pooled_preds = []
        pooled_rec_ids = []
        pooled_total_gt_non_n = 0
        pooled_fp32_agree = []
        pooled_fp32_diff = []
        pooled_ppq_agree = []
        pooled_ppq_diff = []

        for rec_id in record_ids:
            raw, ann_s, ann_sym = load_record(rec_id)
            if args.max_seconds is not None:
                raw = raw[: int(args.max_seconds * 360)]

            client.reset_stream(settle_samples=settle)
            t_start = time.time()
            dev_beats = client.stream_signal(raw, block_size=args.block_size, realtime=args.realtime)
            all_blocks.extend(client.block_times)
            expected_blocks += math.ceil(len(raw) / args.block_size)
            elapsed_s = time.time() - t_start
            st = client.get_stats()
            ram_by_record[str(rec_id)] = st

            py_r, py_rr, fp32_logits, fp32_preds, ppq_logits, ppq_preds = run_python_reference(
                raw, settle, w_rr, logit_diff_th, fp32_model=fp32_model, ppq_executor=ppq_executor
            )
            dev_r = np.array([b["r_pos"] for b in dev_beats], dtype=np.int64)
            dev_rr = np.array([b["rr"] for b in dev_beats], dtype=np.float32) if dev_beats else np.empty((0, 3))
            dev_logits = np.array([b["logits"] for b in dev_beats], dtype=np.float32) if dev_beats else np.empty((0, 2))
            dev_preds = np.array([b["pred"] for b in dev_beats], dtype=int) if dev_beats else np.empty((0,), dtype=int)

            same_r = bool(np.array_equal(py_r, dev_r))
            max_rr_err = float(np.max(np.abs(dev_rr - py_rr))) if same_r and len(dev_rr) else None

            rec_entry = {
                "n_samples": int(len(raw)),
                "elapsed_wall_s": round(elapsed_s, 2),
                "n_beats_py": int(len(py_r)),
                "n_beats_dev": int(len(dev_r)),
                "exact_r_match": same_r,
                "max_rr_err": max_rr_err,
                "crc_err": st["crc_err"],
                "drop_uf": st["drop_uf"],
                "drop_qf": st["drop_qf"],
            }
            if fp32_logits is not None and same_r and len(dev_logits):
                d_fp32 = np.abs(dev_logits - fp32_logits)
                rec_entry["max_logit_diff_vs_fp32"] = float(np.max(d_fp32))
                rec_entry["label_agree_vs_fp32_pct"] = round(float(np.mean(dev_preds == fp32_preds) * 100.0), 4)
                pooled_fp32_agree.append(dev_preds == fp32_preds)
                pooled_fp32_diff.append(float(np.max(d_fp32)))
            if ppq_logits is not None and same_r and len(dev_logits):
                d_ppq = np.abs(dev_logits - ppq_logits)
                rec_entry["max_logit_diff_vs_ppq"] = float(np.max(d_ppq))
                rec_entry["label_agree_vs_ppq_pct"] = round(float(np.mean(dev_preds == ppq_preds) * 100.0), 4)
                pooled_ppq_agree.append(dev_preds == ppq_preds)
                pooled_ppq_diff.append(float(np.max(d_ppq)))

            # Ground-truth AAMI beat classification summary on this record
            gt_pos, _, gt_cls = filter_valid_annotations(ann_s, ann_sym, len(raw), start_exclude=settle, end_exclude=720)
            m150 = match_detections_to_gt(gt_pos, dev_r, tolerance_samples=54, expected_offset=2, sig_len=len(raw), start_exclude=settle, end_exclude=720)
            pooled_total_gt_non_n += int(np.sum(gt_cls > 0))
            rec_entry["det_se_150ms"] = round(m150.sensitivity, 5)
            rec_entry["det_ppv_150ms"] = round(m150.ppv, 5)
            if len(m150.matched_det_idx) and not args.dry_run:
                gt_m = gt_cls[m150.matched_gt_idx]
                y2_m = (gt_m > 0).astype(int)
                pr_m = dev_preds[m150.matched_det_idx]
                ldiff_m = dev_logits[m150.matched_det_idx, 1] - dev_logits[m150.matched_det_idx, 0]
                prob_m = 1.0 / (1.0 + np.exp(-np.clip(ldiff_m, -40.0, 40.0)))
                pooled_gt_cls.append(gt_m)
                pooled_probs.append(prob_m)
                pooled_preds.append(pr_m)
                pooled_rec_ids.append(np.full(len(gt_m), rec_id, dtype=int))

                rec_entry["clf_tp"] = int(np.sum((y2_m == 1) & (pr_m == 1)))
                rec_entry["clf_fn"] = int(np.sum((y2_m == 1) & (pr_m == 0)))
                rec_entry["clf_tn"] = int(np.sum((y2_m == 0) & (pr_m == 0)))
                rec_entry["clf_fp"] = int(np.sum((y2_m == 0) & (pr_m == 1)))

            if not args.dry_run:
                rec_entry["detector_fp_non_n"] = int(dev_preds[m150.unmatched_det_idx].sum())
            rec_entry["stream_complete"] = st.get("samples") == len(raw) and st.get("beats") == len(dev_beats)
            per_rec_parity[str(rec_id)] = rec_entry
            for b in dev_beats:
                b["record_id"] = rec_id
            all_beats.extend(dev_beats)
            msg = (
                f"[Rec {rec_id}] beats={len(dev_beats)} exact_r={same_r} | "
                f"crc_err={st.get('crc_err',0)} drops={st.get('drop_uf',0)}/{st.get('drop_qf',0)} | "
                f"wall={elapsed_s:.1f}s"
            )
            if "label_agree_vs_ppq_pct" in rec_entry:
                msg += f" | agree_ppq={rec_entry['label_agree_vs_ppq_pct']:.2f}% (dmax={rec_entry['max_logit_diff_vs_ppq']:.5f})"
            if "label_agree_vs_fp32_pct" in rec_entry:
                msg += f" | agree_fp32={rec_entry['label_agree_vs_fp32_pct']:.2f}%"
            print(msg, flush=True)

    finally:
        if link is not None:
            link.close()
        if tmpdir_ctx is not None:
            tmpdir_ctx.cleanup()

    # Aggregate Latency (D3) & RAM (D4) & Parity (E3-E4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = ("dryrun_" if args.dry_run else "") + args.out_prefix

    if per_rec_parity:
        def stats_ms(arr_us):
            if len(arr_us) == 0:
                return dict.fromkeys(("median_ms", "p95_ms", "max_ms", "mean_ms"))
            a = np.asarray(arr_us, dtype=np.float64) / 1000.0
            return {
                "median_ms": round(float(np.median(a)), 4),
                "p95_ms": round(float(np.percentile(a, 95)), 4),
                "max_ms": round(float(np.max(a)), 4),
                "mean_ms": round(float(np.mean(a)), 4),
            }

        lat_rows = [{"stage": "inference_per_beat", **stats_ms([b["t_inf_us"] for b in all_beats])}]
        block_timings_complete = bool(all_blocks) and len(all_blocks) == expected_blocks
        compute_pct = None
        if block_timings_complete:
            samples, filt, det, win, infer = np.asarray(all_blocks, dtype=np.float64).T
            compute_us = filt + det + win + infer
            compute_pct = float(100 * compute_us.sum() / (samples.sum() * 1e6 / 360))
            for stage, times in (("filter_per_block", filt), ("detector_per_block", det),
                                 ("window_per_block", win), ("stage_compute_per_block", compute_us)):
                lat_rows.append({"stage": stage, **stats_ms(times)})
        if args.realtime:
            lat_rows.append({"stage": "scheduled_R_to_host_label_including_transport",
                             **stats_ms([b["replay_latency_us"] for b in all_beats])})
        lat_csv = OUT_DIR / f"{prefix}d_latency.csv"
        with open(lat_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["stage", "median_ms", "p95_ms", "max_ms", "mean_ms"])
            w.writeheader()
            w.writerows(lat_rows)

        ram_json = OUT_DIR / f"{prefix}d_ram.json"
        with open(ram_json, "w", encoding="utf-8") as f:
            peak = max(ram_by_record.values(), key=lambda record: record["peak_sram"])
            json.dump({"generated_at": datetime.now().isoformat(), "mode": mode_tag, "baud": args.baud,
                       "stats": peak, "per_record": ram_by_record}, f, indent=2)

        pooled_parity = {}
        if pooled_ppq_agree:
            pooled_parity["label_agree_vs_ppq_pct"] = round(float(np.mean(np.concatenate(pooled_ppq_agree)) * 100.0), 4)
            pooled_parity["max_logit_diff_vs_ppq"] = round(float(max(pooled_ppq_diff)), 6)
        if pooled_fp32_agree:
            pooled_parity["label_agree_vs_fp32_pct"] = round(float(np.mean(np.concatenate(pooled_fp32_agree)) * 100.0), 4)
            pooled_parity["max_logit_diff_vs_fp32"] = round(float(max(pooled_fp32_diff)), 6)

        pooled_aami = None
        if pooled_gt_cls:
            pooled_aami = compute_aami_metrics(
                np.concatenate(pooled_gt_cls),
                np.concatenate(pooled_probs),
                np.concatenate(pooled_preds),
                np.concatenate(pooled_rec_ids),
                pooled_total_gt_non_n,
            )

            extra_fp = sum(r["detector_fp_non_n"] for r in per_rec_parity.values())
            predicted = pooled_aami["tp"] + pooled_aami["fp"] + extra_fp
            pooled_aami["precision_non_n_e2e"] = pooled_aami["tp"] / predicted if predicted else None
        parity_ok = all(r["exact_r_match"] and r["stream_complete"]
                        and not (r["crc_err"] or r["drop_uf"] or r["drop_qf"])
                        and (r["n_beats_py"] == 0 or (
                            r["max_rr_err"] < 1e-4 and (args.dry_run or (
                                r.get("label_agree_vs_ppq_pct", 0) >= 99.9 and
                                r.get("max_logit_diff_vs_ppq", float("inf")) < 0.05))))
                        for r in per_rec_parity.values())

        parity_json = OUT_DIR / f"{prefix}e_esp32_parity.json"
        with open(parity_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "generated_at": datetime.now().isoformat(),
                    "mode": mode_tag,
                    "baud": args.baud,
                    "n_total_beats": len(all_beats),
                    "stress_200bpm": stress_res,
                    "pooled_parity": pooled_parity,
                    "parity_pass": parity_ok,
                    "pooled_aami_metrics": pooled_aami,
                    "per_record": per_rec_parity,
                    "latency_summary": lat_rows,
                    "block_size": args.block_size,
                    "timed_blocks": len(all_blocks),
                    "expected_blocks": expected_blocks,
                    "stage_compute_pct_of_signal_duration": compute_pct,
                },
                f,
                indent=2,
            )
        print(f"\nSaved -> {lat_csv}, {ram_json}, {parity_json}", flush=True)
        if pooled_parity:
            print(f"[Pooled Parity] {pooled_parity}", flush=True)
        if pooled_aami:
            print(f"[Pooled AAMI] {pooled_aami}", flush=True)


    if (per_rec_parity and not parity_ok) or (stress_res and not stress_res["pass"]):
        raise SystemExit("Replay verification failed")


if __name__ == "__main__":
    main()
