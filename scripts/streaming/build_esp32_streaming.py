"""
build_esp32_streaming.py (Pre-board Steps S4 & S5)
Prepare, build, QEMU-preflight, and flash esp32s3/ecg_streaming (M3 streaming firmware).

Modes:
  --mode qemu     : Build with -DECG_QEMU_WORKAROUNDS=ON, merge 4MB flash image, run QEMU ESP32-S3,
                    and verify SELFTEST_RESULT=PASS (saves results/streaming/m3_freeze/s5_qemu_preflight.log).
  --mode silicon  : Build final firmware with -DECG_QEMU_WORKAROUNDS=OFF (100% native PIE SIMD),
                    collect idf.py size report (saves results/streaming/m3_freeze/s4_firmware_size.txt).
  --flash --port COMx : Flash the built silicon firmware to a real ESP32-S3 board.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.streaming.frozen_m3 import verify_assets

PROJ_DIR = ROOT / "esp32s3" / "ecg_streaming"
RESULTS_DIR = ROOT / "results" / "streaming" / "m3_freeze"

ESPRESSIF_ROOT = Path(os.environ.get("IDF_TOOLS_PATH", r"C:\Users\vietc\ESP_SDK\Espressif"))
IDF_PATH = Path(os.environ.get("IDF_PATH", ESPRESSIF_ROOT / "frameworks" / "esp-idf-v5.5.2"))
IDF_PYTHON = ESPRESSIF_ROOT / "python_env" / "idf5.5_py3.11_env" / "Scripts" / "python.exe"
IDF_PY = IDF_PATH / "tools" / "idf.py"
IDF_TOOLS_PY = IDF_PATH / "tools" / "idf_tools.py"
QEMU_EXE = (
    ESPRESSIF_ROOT / "tools" / "qemu-xtensa" / "esp_develop_9.2.2_20250817"
    / "qemu" / "bin" / "qemu-system-xtensa.exe"
)


def get_idf_env() -> dict:
    env = os.environ.copy()
    env["IDF_PATH"] = str(IDF_PATH)
    env["IDF_TARGET"] = "esp32s3"
    env["IDF_TOOLS_PATH"] = str(ESPRESSIF_ROOT)
    env["IDF_PYTHON_ENV_PATH"] = str(IDF_PYTHON.parents[1])
    env["PYTHONIOENCODING"] = "utf-8"

    res = subprocess.run(
        [str(IDF_PYTHON), str(IDF_TOOLS_PY), "export", "--format", "key-value"],
        capture_output=True, encoding="utf-8", errors="replace", env=env, check=True,
    )
    for line in res.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k == "PATH":
                v = v.replace("%PATH%", env.get("PATH", "")).replace("$PATH", env.get("PATH", ""))
            env[k] = v
    return env


def run_idf(env: dict, args: list, label: str):
    cmd = [str(IDF_PYTHON), str(IDF_PY), "-C", str(PROJ_DIR)] + args
    print(f"[ESP-IDF] {label}: {' '.join(args)}", flush=True)
    res = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", env=env)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    return res.returncode, out


def prepare_qemu_components(env):
    component = PROJ_DIR / "managed_components" / "espressif__esp-dl"
    if not component.is_dir():
        rc, details = run_idf(env, ["reconfigure"], "Fetch locked components")
        if rc:
            raise RuntimeError(details)
    directory = "--directory=" + component.relative_to(ROOT).as_posix()
    patch = str(PROJ_DIR / "esp-dl-qemu.patch")
    cmd = ["git", "apply", directory]
    if subprocess.run(cmd + ["--reverse", "--check", patch], cwd=ROOT, capture_output=True).returncode:
        subprocess.run(cmd + ["--check", patch], cwd=ROOT, check=True)
        subprocess.run(cmd + [patch], cwd=ROOT, check=True)


def merge_qemu_flash(env: dict) -> Path:
    build_dir = PROJ_DIR / "build"
    flash_bin = build_dir / "qemu_flash.bin"
    flasher_json = json.loads((build_dir / "flasher_args.json").read_text(encoding="utf-8"))
    cmd = [
        str(IDF_PYTHON), "-m", "esptool", "--chip", "esp32s3",
        "merge_bin", "--fill-flash-size", "4MB", "-o", str(flash_bin),
    ]
    cmd.extend(flasher_json.get("write_flash_args", []))
    for offset, rel_file in flasher_json.get("flash_files", {}).items():
        cmd.extend([offset, rel_file])
    res = subprocess.run(cmd, cwd=str(build_dir), capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"esptool merge_bin failed:\n{res.stdout}\n{res.stderr}")
    return flash_bin


def run_qemu(flash_bin: Path, timeout_sec: float = 25.0) -> str:
    cmd = [
        str(QEMU_EXE), "-nographic", "-machine", "esp32s3",
        "-drive", f"file={flash_bin},if=mtd,format=raw",
    ]
    print(f"[QEMU] Launching {QEMU_EXE.name} (timeout={timeout_sec}s) ...", flush=True)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.PIPE,
        text=True, errors="replace",
    )
    lines = []
    try:
        # Read line by line until ECG_STREAMING_QEMU_PREFLIGHT_DONE or timeout
        import threading
        def _reader():
            for ln in proc.stdout:
                lines.append(ln)
                if "ECG_STREAMING_QEMU_PREFLIGHT_DONE" in ln or "FATAL=" in ln:
                    proc.kill()
                    break
        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout=timeout_sec)
        if proc.poll() is None:
            proc.kill()
            t.join(timeout=2.0)
    finally:
        if proc.poll() is None:
            proc.kill()
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["qemu", "silicon", "both"], default="silicon")
    parser.add_argument("--flash", action="store_true", help="Flash built silicon firmware to COM port")
    parser.add_argument("--port", type=str, default=None, help="Serial port e.g. COM5")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    verify_assets()
    env = get_idf_env()

    if args.flash:
        if not args.port:
            parser.error("--port COMx is required with --flash")
        rc, out = run_idf(env, ["-DECG_QEMU_WORKAROUNDS=OFF", "-p", args.port, "flash"], f"Flash to {args.port}")
        print(out)
        sys.exit(rc)

    if args.mode in ("qemu", "both"):
        prepare_qemu_components(env)
        rc, out = run_idf(env, ["-DECG_QEMU_WORKAROUNDS=ON", "build"], "Build (QEMU preflight)")
        if rc != 0:
            print(out[-4000:])
            sys.exit(rc)
        flash_bin = merge_qemu_flash(env)
        qlog = run_qemu(flash_bin, timeout_sec=30.0)
        log_path = RESULTS_DIR / "s5_qemu_preflight.log"
        log_path.write_text("\n".join(line.rstrip() for line in qlog.splitlines()).rstrip() + "\n", encoding="utf-8")
        print("\n=== QEMU Preflight Key Lines ===")
        for ln in qlog.splitlines():
            if any(k in ln for k in ("MODEL_LOADED", "SELFTEST_", "BEAT,", "ECG_STREAMING", "ERROR", "FATAL")):
                print(" ", ln)
        ok = ("SELFTEST_RESULT=PASS" in qlog)
        print(f"QEMU Preflight PASS: {ok} (full log -> {log_path})", flush=True)
        if not ok:
            sys.exit(1)

    if args.mode in ("silicon", "both"):
        rc, out = run_idf(env, ["-DECG_QEMU_WORKAROUNDS=OFF", "build"], "Build (Real ESP32-S3 Silicon, PIE SIMD)")
        if rc != 0:
            print(out[-4000:])
            sys.exit(rc)
        rc_sz, sz_out = run_idf(env, ["size", "--format", "csv"], "idf.py size")
        if rc_sz:
            raise RuntimeError(sz_out)
        sz_path = RESULTS_DIR / "s4_firmware_size.txt"
        sz_path.write_text(sz_out.rstrip() + "\n", encoding="utf-8")
        print("\n=== Final Silicon Firmware Size (ECG_QEMU_WORKAROUNDS=OFF) ===")
        print(sz_out)
        bin_path = PROJ_DIR / "build" / "ecg_streaming.bin"
        print(f"Ready to flash: {bin_path} ({bin_path.stat().st_size / 1024:.2f} KB)")


if __name__ == "__main__":
    main()
