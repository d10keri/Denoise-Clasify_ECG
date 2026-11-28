# Kế hoạch triển khai & đo đạc trên board ESP32-S3 thật — M3 (`CNN1DBinaryDSRR`)

**Ngày:** 28/11/2026  
**Tiền đề:** Toàn bộ bước chuẩn bị **S0–S6** đã hoàn tất và PASS ([esp32s3_m3_pre_board_plan.md](esp32s3_m3_pre_board_plan.md)), firmware silicon thật (`ECG_QEMU_WORKAROUNDS=OFF`, full PIE SIMD) đã build sẵn tại `esp32s3/ecg_streaming/build/ecg_streaming.bin` (`1,336 KB`).  
**Mục tiêu:** Hoàn tất **Giai đoạn D** (độ trễ từng giai đoạn, tổng độ trễ L1, peak internal SRAM, stress-test 200 BPM trên silicon thật) và **Giai đoạn E** (replay MIT-BIH đầu-cuối, đối chiếu parity Python vs ESP32-S3 và tổng hợp bảng metric cuối).

---

## Giai đoạn 0 — Kết nối phần cứng & Nhận diện cổng COM (bắt buộc trước khi flash)

| Bước | Việc làm | Tiêu chí PASS |
|---|---|---|
| **H0.1** | Xác định cổng USB COM thật của ESP32-S3 (`VID_10C4` CP210x, `VID_1A86` CH340/CH343, `VID_0403` FTDI, hoặc `VID_303A&PID_1001` USB-Serial/JTAG nội bộ của ESP32-S3). | Xuất hiện 1 cổng `COMx` USB (không phải `Bluetooth link`). |
| **H0.2** | Đọc thông tin chip thật bằng `esptool --port COMx flash_id` (xác nhận chip `ESP32-S3`, dung lượng Flash `4/8/16 MB`, loại cổng `UART0` hay `USB-Serial/JTAG`). | `esptool` trả về `Chip is ESP32-S3` và `Detected flash size`. |
| **H0.3** | **Khớp cấu hình console với cổng cắm thực tế:**<br>• Nếu cắm qua chip cầu **UART** (`CP210x` / `CH343` / `CH340`): giữ nguyên `.bin` đã build (`UART0 @ 115200`).<br>• Nếu cắm trực tiếp cổng **USB** (`VID_303A` USB-Serial/JTAG): bật `CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y` trong [sdkconfig.defaults](../esp32s3/ecg_streaming/sdkconfig.defaults) và build lại `build_esp32_streaming.py --mode silicon` (~30 giây). | Console firmware khớp đúng cổng COM đã cắm. |

---

## Giai đoạn 1 — Nạp firmware & Kiểm chứng Self-Test trên silicon thật (D1–D2)

| Bước | Lệnh / Việc làm | Đầu ra & Tiêu chí PASS |
|---|---|---|
| **H1.1** | Nạp firmware `ecg_streaming.bin` xuống ESP32-S3:<br>`build_esp32_streaming.py --flash --port COMx` | `Hash of data verified. Leaving... Hard resetting via RTS pin...` |
| **H1.2** | Đọc log khởi động đầu tiên từ `COMx` (firmware tự chạy `run_builtin_selftest` trên 15 giây MIT-BIH Record `200` ngay khi boot, sau đó in `READY_FOR_UART_REPLAY`). | • `MODEL_LOADED=m3_c_w8a16 seed=44`<br>• `SELFTEST_SUMMARY beats=17/17 r_match=17/17 pred_match=17/17 max_logit_diff=0.00000 drop=0/0`<br>• `SELFTEST_RESULT=PASS`<br>• Ghi lại con số **silicon `t_inf_us` thật** đầu tiên (kỳ vọng ~`0.5–3 ms` với PIE SIMD) và `heap_min`. |
| **H1.3** | Kiểm tra giao thức PC ↔ ESP32-S3 bằng `CMD_PING` → `PONG`. | `PING -> PONG OK`, `0` lỗi CRC. |

---

## Giai đoạn 2 — Đo hiệu năng hệ thống trên silicon thật (Phase D: D3, D4, D5)

Chạy bằng [esp32_replay.py](../scripts/streaming/esp32_replay.py) (chế độ tốc độ chuẩn và burst có flow-control ACK):

| Bước | Bài đo | Chỉ số thu thập | Đầu ra & Tiêu chí PASS |
|---|---|---|---|
| **H2.1 (D5)** | **Stress-test nhịp nhanh `200 BPM`** (`30 s` chuỗi tổng hợp, `RR = 108` mẫu `< 161` mẫu chờ → cửa sổ liên tục chồng nhau). | Số beat phát ra, thứ tự `r_pos`, `drop_uf`, `drop_qf`, `crc_err`. | `emitted ≈ 91/91`, `r_pos` tăng chặt, `drop_uf = 0`, `drop_qf = 0`, `crc_err = 0`. |
| **H2.2 (D3)** | **Đo độ trễ trên silicon thật** qua vài nghìn beat (chạy full 4 bản ghi đại diện 30 phút: `100, 200, 222, 232` ≈ `9,100` beat; có thêm 1 vòng `60 s` ở chế độ `--realtime` 360 Hz để kiểm chứng nhịp thực). | `median / p95 / max / mean` (ms) cho:<br>• `t_filter` (SOS 0.5–60 Hz, block 360)<br>• `t_detector` (Pan–Tompkins, block 360)<br>• `t_window_zscore`<br>• `t_m3_infer_plus_rr_head`<br>• Tổng thời gian tính toán CPU<br>• Tổng độ trễ đầu-cuối `L1 = max(447.2 ms, det_latency) + t_compute` | Lưu tại `results/streaming/d_latency.csv`. Đối chiếu với dự báo lý thuyết D2 (`L1 ≈ 447 ms + t_compute`). |
| **H2.3 (D4)** | **Đo Peak Internal SRAM** toàn pipeline (gồm FreeRTOS + stack + SOS + Pan–Tompkins + Ring Buffer + Windower + ESP-DL model arena). | `heap_boot`, `heap_free`, `heap_min`, `peak_sram = heap_boot - heap_min`, `model_ram`, cộng `DIRAM` tĩnh từ `idf.py size`. | Lưu tại `results/streaming/d_ram.json`. Xác nhận `heap_min` dư an toàn (không tràn stack/heap). |
| **H2.4 (D6 - tùy chọn)** | Đo dòng/công suất nếu có USB power meter / INA219. | Dòng idle (đứng chờ `READY_FOR_UART_REPLAY`) vs dòng đang chạy streaming 360 Hz. | Ghi thêm vào bảng tổng kết nếu có thiết bị đo. |

---

## Giai đoạn 3 — Replay đầu-cuối & Đối chiếu Parity Python vs ESP32-S3 (Phase E: E2–E4)

| Bước | Việc làm | Đầu ra & Tiêu chí PASS |
|---|---|---|
| **H3.1** | **Replay 4 bản ghi đại diện (`100, 200, 222, 232` — `~9,100` beat, mất ~3–4 phút)** trước để kiểm tra parity và tốc độ truyền UART (`115200` bps; nếu muốn chạy nhanh toàn bộ 22 record TEST có thể tăng baud UART lên `921600` bps). | `results/streaming/e_esp32_parity.json`:<br>• Khớp R-peak `100.0%` (`exact_r = True`, `<= 1` mẫu)<br>• Sai số RR `< 1e-4`<br>• Khớp nhãn vs Python PPQ `≥ 99.9%` (`max_logit_diff < 0.05`)<br>• Khớp nhãn vs Python FP32 `≥ 99.0%` (tách rõ phần lệch do lượng tử hóa `w8a16` vs phần lệch do luồng = `0%`). |
| **H3.2** | **Replay toàn bộ 22 bản ghi TEST (DS2, `~49,369` beat)** trên silicon thật (tùy chọn nâng baud `921600` bps → ~5–8 phút cho cả 11 giờ ECG!). | Bảng metric chính thức trên chip ESP32-S3 thật cho M3 (`PR-AUC`, `AUROC`, `Recall matched / e2e`, `Specificity N`, `S ngoài 232`, `V`, `F`) đối chiếu trực tiếp với host Python! |
| **H3.3** | **Tổng hợp báo cáo cuối Giai đoạn D & E (`results/streaming/phase_de_silicon_report.md`):** ghép đủ chuỗi số liệu thực nghiệm từ `E0 (offline M0) → E1 (causal M0/M1/M3) → E2 host (M3 FP32) → E2 ESP32-S3 silicon thật (M3 w8a16)` cùng bảng Latency, Peak SRAM và kiểm chứng 200 BPM. | `results/streaming/phase_de_silicon_report.md` hoàn chỉnh, có commit hash, ngày đo, log gốc. |

---

## Khắc phục nhanh khi chưa thấy cổng COM USB trên Windows

1. **Kiểm tra dây USB:** rất nhiều dây USB-C đi kèm sạc/phụ kiện chỉ có dây nguồn (không có 2 dây dữ liệu D+/D-). Thử đổi dây USB-C truyền dữ liệu (ví dụ dây điện thoại hoặc cáp dữ liệu máy tính).
2. **Nếu board có 2 cổng USB-C (`UART` và `USB`):**
   - Cắm cổng **`UART`**: Windows sẽ hiện `Silicon Labs CP210x` hoặc `USB-Enhanced-SERIAL CH343` / `CH340`. Nếu chưa có driver thì thiết bị hiện dấu chấm than vàng trong *Device Manager → Other devices* (cài driver CP210x hoặc CH343).
   - Cắm cổng **`USB`** (nối trực tiếp vào chip ESP32-S3): nếu firmware cũ đang trống/ngủ, giữ nút **BOOT**, bấm thả nút **RST (EN)**, rồi thả nút **BOOT** → Windows sẽ phát tiếng "ting" và hiện `USB JTAG/serial debug unit (COMx)` (`VID_303A&PID_1001`).
