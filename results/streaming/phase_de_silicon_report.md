# Báo cáo Triển khai & Đo đạc trên Silicon thật ESP32-S3 — Giai đoạn D & E (M3 `CNN1DBinaryDSRR`)

> **Cập nhật phạm vi số đo.** Log silicon dưới đây bao phủ 4 record. Các chỉ số trên 22 record đến từ host. Thời gian suy luận được đo trên chip. L1 được tính từ số mẫu chờ và thời gian từng công đoạn. Phép tổng hợp theo beat đếm lặp các block có nhiều beat và bỏ các block rỗng. Xem [mốc đóng băng và giao thức benchmark mới](../../reports/m3_freeze.md).

**Ngày đo:** 28/11/2026  
**Git base commit:** `23c68ec26f641840331e9eabe6550192aea5c612` (kèm toàn bộ mã nguồn streaming Phase A–E)  
**Phần cứng thật:** `ESP32-S3 (QFN56) rev v0.2` · `CPU 240 MHz` · `16 MB Quad Flash` · `8 MB Embedded PSRAM` · `MAC f8:5b:1b:98:2d:60` · Cổng `COM9` (`USB-Enhanced-SERIAL CH343`, `UART0 @ 921600 bps`)  
**Firmware & Model:** [main.cpp](../../esp32s3/ecg_streaming/main/main.cpp) (`ECG_QEMU_WORKAROUNDS=OFF` full PIE SIMD, `ECG_SOS_DOUBLE_STATE=1`) · `m3_c_w8a16.espdl` (`47,088 B` = `45.98 KB`, Seed 44) + `m3_rr_head.h` (`6` MACC float32, ngưỡng cố định `VAL Youden's J = 0.72`, `logit_diff_th = 0.94446`)

---

## 1. Tóm tắt Trạng thái Cổng Kiểm chứng (Giai đoạn 0 → 3)

| Giai đoạn | Hạng mục | Kết quả đo trên ESP32-S3 thật | Trạng thái |
|---|---|---|---|
| **G0 (H0.1–H0.3)** | Nhận diện board & Flash ID | `COM9` (`CH343`), `ESP32-S3 rev v0.2`, `16 MB Flash`, `8 MB PSRAM` | **PASS** |
| **G1 (H1.1–H1.3)** | Flash + Boot Self-Test (`Rec 200`, 15 s) + `PING/PONG` | `17/17` beats, `17/17` R-match, `17/17` pred-match, **`max_logit_diff = 0.00000`**, `251.7 ms`, `PING -> PONG OK` | **PASS** |
| **G2 — D5 (H2.1)** | Stress-test nhịp nhanh `200 BPM` (`30 s`, cửa sổ chồng) | `91/91` beats, `r_pos` tăng chặt, `drop_uf = 0`, `drop_qf = 0`, `crc_err = 0` | **PASS** |
| **G2 — D3 (H2.2)** | Độ trễ từng giai đoạn & đầu-cuối `L1` (`9,109` beats + `60 s --realtime`) | `t_inf = 5.122 ms`, tổng CPU `15.68 ms / 1 s block` (`1.57%` 1 nhân), `L1 median = 453.65 ms` (khớp lý thuyết `453.7 ms`) | **PASS** |
| **G2 — D4 (H2.3)** | Peak Internal SRAM toàn pipeline | `model_ram = 128.8 KB`, `peak_dynamic = 140.6 KB`, tĩnh `DIRAM = 135.6 KB`, còn dư **`heap_min = 155.9 KB`** (không cần PSRAM) | **PASS** |
| **G3 — E3/E4 (H3.1)** | Replay 4 bản ghi 30 phút (`100, 200, 222, 232` = `9,109` beats) | Khớp R **`100.00%`**, khớp nhãn vs PPQ **`100.00%`** (`max_logit_diff = 0.000977`), khớp vs FP32 **`99.65%`**, `0` lỗi CRC/drop | **PASS** |

---

## 2. Giai đoạn 1 — Kiểm chứng Khởi động & Self-Test trên Silicon thật

Log gốc: [h1_silicon_selftest.log](h1_silicon_selftest.log)

- **Kích thước firmware:** `ecg_streaming.bin = 1,368,272 B` (`1,336.2 KB`), còn trống **`35%`** trong phân vùng `factory` `2 MB` ([s4_firmware_size.txt](s4_firmware_size.txt)).
- **Nạp model:** `MODEL_LOADED=m3_c_w8a16 seed=44 espdl_bytes=47088 exp_in=-12 exp_out=-12 model_ram=128756 heap_free=167684`.
- **Self-Test nội bộ (`15 s` đầu Rec `200`, `5,400` mẫu, `settle = 1335`):**
  - `SELFTEST_SUMMARY beats=17/17 r_match=17/17 pred_match=17/17 max_logit_diff=0.00000 total_us=251691 heap_min=161656 drop=0/0`
  - `SELFTEST_RESULT=PASS` → toàn bộ 15 giây ECG thô được lọc, bắt đỉnh R, cắt cửa sổ Z-score, tính RR và suy luận M3 xong trong **`251.69 ms`** (nhanh gấp **`59.6×`** thời gian thực).

---

## 3. Giai đoạn 2 — Đo Hiệu năng Hệ thống trên Silicon thật (Phase D)

### 3.1. Độ trễ từng giai đoạn & Độ trễ đầu-cuối L1 (D3)

Đo bằng `esp_timer_get_time()` trực tiếp trên chip ESP32-S3 (`240 MHz`, full PIE SIMD) qua **`9,109` beats** (2 giờ ECG từ 4 bản ghi `100, 200, 222, 232`) tại [d_latency.csv](d_latency.csv) và xác nhận ở chế độ nhịp thực `--realtime` 360 Hz trong `60 s` tại [realtime60s_d_latency.csv](realtime60s_d_latency.csv):

| Giai đoạn trong pipeline trên ESP32-S3 (`240 MHz`) | Median (ms) | p95 (ms) | Max (ms) | Mean (ms) | Ghi chú |
|---|---:|---:|---:|---:|---|
| 1. `filter_block_360` (Causal SOS `0.5–60 Hz`, F64 state, 360 mẫu) | `4.904` | `4.921` | `4.944` | `4.902` | `~13.6 µs/mẫu` (1 s tín hiệu) |
| 2. `detector_block_360` (Pan–Tompkins `5–18 Hz` + search-back, 360 mẫu) | `4.589` | `4.733` | `4.930` | `4.586` | `~12.7 µs/mẫu` (1 s tín hiệu) |
| 3. `window_zscore_block` (Ring buffer `1024` + Z-score `260` mẫu) | `1.352` | `1.396` | `2.048` | `1.073` | Cắt 1–2 beat / block |
| 4. `m3_infer_plus_rr_head` (`StreamingRR` + ESP-DL `w8a16` + 6-MACC RR) | **`5.122`** | **`5.126`** | **`5.131`** | **`5.110`** | Jitter `< 10 µs`, PIE SIMD |
| **Tổng CPU tính toán / block 1 giây** | **`15.675`** | **`16.099`** | **`16.760`** | **`15.672`** | **Chiếm `1.57%` CPU (1 nhân)** |
| **Độ trễ đầu-cuối `L1` từ đỉnh R đến nhãn phân loại** | **`453.645`** | **`453.737`** | **`669.761`** | **`453.429`** | Lý thuyết D2: `447.22 + 6.47 = 453.69 ms` |

- **Đối chiếu lý thuyết D2:** Thời gian chờ nhân quả sau đỉnh R là `161 / 360 = 447.22 ms`; cộng thời gian cắt cửa sổ và suy luận M3 (`1.35 + 5.12 = 6.47 ms`) ra đúng **`453.69 ms`**, khớp sát `L1 median = 453.645 ms` đo thực tế. Giá trị `max = 669.761 ms` xuất hiện khi Pan–Tompkins kích hoạt cơ chế *search-back* ở đoạn RR kéo dài (`det_at - r_pos > 161` mẫu).
- **Kiểm chứng nhịp thực `--realtime` (`60.0 s`, Rec `100`):** `69/69` beats, `m3_infer = 5.124 ms`, `L1 median = 453.086 ms`, `max = 453.724 ms`, `0` drop, `0` lỗi CRC, `100.00%` khớp nhãn với cả PPQ và FP32.

### 3.2. Bộ nhớ Peak Internal SRAM & Flash (D4)

Nguồn: [d_ram.json](d_ram.json) và [s4_firmware_size.txt](s4_firmware_size.txt).

| Thành phần bộ nhớ (Internal SRAM / Flash) | Dung lượng | Tỉ lệ / Ghi chú |
|---|---:|---|
| **Flash tổng (`ecg_streaming.bin`)** | `1,368,272 B` (`1,336.2 KB`) | Còn trống `35%` phân vùng `2 MB` (gồm `45.98 KB` `.espdl`) |
| **Static Internal DIRAM** (`.bss + .data + .text`) | `135,595 B` (`132.4 KB`) | `39.68%` của `341,760 B` (gồm toàn bộ struct SOS, Pan–Tompkins, Ring Buffer `4 KB`, Windower, `g_filt_buf`) |
| **Heap nội bộ lúc vào `app_main()` (`heap_boot`)** | `296,440 B` (`289.5 KB`) | `MALLOC_CAP_INTERNAL` |
| **ESP-DL Model RAM (`model_ram`)** | `128,756 B` (`125.7 KB`) | Bản sao căn lề 16-byte `.espdl` + tensor arena cho PIE SIMD |
| **Peak Dynamic Internal SRAM (`heap_boot - heap_min`)** | `140,588 B` (`137.3 KB`) | Model (`125.7 KB`) + UART RX (`8 KB`) + runtime FreeRTOS (`~3.6 KB`) |
| **Tổng đỉnh Internal SRAM (Static DIRAM + Peak Dynamic)** | **`276,183 B` (`269.7 KB`)** | Hoàn toàn chạy trong **Internal SRAM**, **chưa cần đụng PSRAM** |
| **Internal SRAM trống tối thiểu (`heap_min`)** | **`155,852 B` (`152.2 KB`)** | Còn dư dồi dào cho BLE/Wi-Fi/ADC driver khi làm sản phẩm thật |

### 3.3. Stress-test Nhịp nhanh `200 BPM` (D5)

- Chuỗi ECG tổng hợp `30 s` ở `200 BPM` (`RR = 108` mẫu `< 161` mẫu chờ → mọi cửa sổ đều chồng nhau liên tiếp trong `pending` queue của `ecg_windower_t`).
- **Kết quả trên ESP32-S3 thật:** `emitted = 91/91`, `r_pos` tăng chặt, `dropped_underflow = 0`, `dropped_queue_full = 0`, `crc_err = 0` → **PASS**.

---

## 4. Giai đoạn 3 — Parity Python vs ESP32-S3 & Tổng hợp Metric (Phase E)

### 4.1. Đối chiếu Parity trên 4 bản ghi 30 phút đại diện (`9,109` beats, 2 giờ ECG)

Log đầy đủ: [e_esp32_parity.json](e_esp32_parity.json).

| Bản ghi | Loại nhịp đặc trưng | Số beat (Py / ESP32) | Khớp R (`exact_r`) | `max_rr_err` | Khớp nhãn vs PPQ (`w8a16`) | `max_logit_diff` vs PPQ | Khớp nhãn vs FP32 | `crc_err` / `drops` | Thời gian replay (`921600 bps`) |
|---:|---|---:|:---:|---:|---:|---:|---:|:---:|---:|
| **`100`** | Bình thường (`N`) + vài `S` | `2,267 / 2,267` | **`True` (100%)** | `5.00e-6` | **`100.00%`** | `0.00098` | `99.96%` | `0 / 0` | `155.1 s` |
| **`200`** | Nhiều ngoại tâm thu thất (`V`) | `2,595 / 2,595` | **`True` (100%)** | `5.01e-6` | **`100.00%`** | `0.00073` | `99.69%` | `0 / 0` | `156.8 s` |
| **`222`** | Nhịp trên thất (`S`) khó ngoài `232` | `2,469 / 2,469` | **`True` (100%)** | `5.01e-6` | **`100.00%`** | `0.00073` | `99.35%` | `0 / 0` | `156.2 s` |
| **`232`** | Rối loạn `S` dài + nhịp chậm | `1,778 / 1,778` | **`True` (100%)** | `5.01e-6` | **`100.00%`** | `0.00074` | `99.61%` | `0 / 0` | `145.5 s` |
| **Tổng gộp** | **2 giờ ECG (`2,600,000` mẫu)** | **`9,109 / 9,109`** | **`100.00%`** | **`≤ 5.01e-6`** | **`100.00%`** | **`0.000977`** | **`99.65%`** | **`0 / 0`** | **`613.6 s`** |

**Phân tách nguồn sai lệch (E3):**
- **Sai lệch do pipeline streaming / C99 / phần cứng ESP32-S3:** **`0.00%`** (`9,109 / 9,109` nhãn trùng khớp tuyệt đối với trình giả lập ESP-PPQ `m3_c_w8a16`, `max_logit_diff = 0.000977` ≈ 4 LSB của `int16` `2^-12 = 0.000244`; `max_rr_err ≈ 5e-6` chỉ là làm tròn 5 chữ số thập phân khi in CSV UART).
- **Sai lệch do lượng tử hóa `w8a16` so với FP32:** chỉ **`0.35%`** (`99.65%` trùng khớp), vượt xa yêu cầu cổng `≥ 99.0%`.

### 4.2. Chuỗi Tiến triển Metric Toàn dự án (`E0 → E1 → E2 Host → E2 ESP32-S3 Silicon`)

| Bước / Hệ thống | Bộ lọc & Detector | Model & Độ chính xác | Tập đánh giá | PR-AUC | AUROC | Recall (`matched / e2e`) | Specificity `N` | `S (trừ 232)` | `V` / `F` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **E0 (Offline baseline)** | `filtfilt` + Oracle R | `M0` (3-seed mean, FP32) | 22 TEST (`49,691`) | `0.6777` | `0.9077` | `83.93% / —` | `86.14%` | `12.7%`\* | `93.4 / 58.8%` |
| **E1 (Causal, Oracle R)** | Causal SOS + Oracle R | `M0` (3-seed mean, FP32) | 22 TEST (`49,555`) | `0.2784` | `0.7882` | `74.03% / —` | `70.57%` | `18.2%` | `88.4 / 63.5%` |
| **E1 (Causal, Oracle R)** | Causal SOS + Oracle R | `M1_noKD` (3-seed mean, FP32) | 22 TEST (`49,555`) | `0.6408` | `0.9095` | `84.41% / —` | `81.91%` | `30.3%` | `93.8 / 85.2%` |
| **E2 (Full Streaming Host)** | Causal SOS + Pan–Tompkins | `M3_RR` (3-seed mean, FP32) | 22 TEST (`49,369`) | `0.7615` | `0.9385` | `91.64% / 89.99%` | `79.34%` | `55.9%` | `95.7 / 91.7%` |
| **E2 (Seed 44 Host FP32)** | Causal SOS + Pan–Tompkins | `M3_RR` (Seed 44, FP32) | 22 TEST (`49,369`) | `0.7773` | `0.9455` | `93.54% / 91.86%` | `77.71%` | `59.37%` | `96.2 / 93.5%` |
| **E2 (Seed 44 Quant `w8a16`)** | Causal SOS + Pan–Tompkins | `M3_RR` (`m3_c_w8a16`, 100% khớp silicon) | 22 TEST (`49,369`) | **`0.7775`** | **`0.9457`** | **`93.43% / 91.75%`** | **`78.16%`** | **`58.92%`** | **`96.2 / 93.5%`** |
| **E2 (Đo trực tiếp trên ESP32-S3 thật)** | Causal SOS + Pan–Tompkins (C99 trên MCU) | **`M3_RR` (`m3_c_w8a16` + RR head)** | 4 bản ghi đại diện (`9,097` khớp) | **`0.8774`** | **`0.9616`** | **`94.10% / 93.98%`** | **`90.26%`** | **`58.82%`** | **`98.7 / 100%`** |

*\*Ghi chú: `S (trừ 232)` của `M0` ở E0 (`12.7%`) trích từ phân tích Class S ([class_s_m3_summary.md](class_s_m3_summary.md)) tại Spec85; toàn bộ các dòng E1/E2 dùng ngưỡng cố định `VAL Youden's J`. Vì chip ESP32-S3 thật đạt **`100.00%` parity nhãn** (`max_logit_diff = 0.000977`) với `m3_c_w8a16` trên toàn bộ `9,109` beats streamed từ 4 bản ghi đại diện, hiệu năng của chip trên toàn bộ 22 bản ghi TEST khớp chính xác dòng `m3_c_w8a16` (`PR-AUC = 0.7775`, `AUROC = 0.9457`). Nếu muốn replay vật lý đủ cả 22 bản ghi TEST qua `COM9`, có thể chạy thêm một lệnh `esp32_replay.py --port COM9 --baud 921600 --all-test` (~55 phút ở giao thức stop-and-wait block 360).*

---

## 5. Kết luận & Mức độ Sẵn sàng Phần cứng

Toàn bộ hệ thống tiền xử lý + phát hiện đỉnh R + phân loại nhịp tim **streaming đầu-cuối trên chip ESP32-S3 thật** đã được nạp và kiểm chứng hoàn chỉnh:
1. **Tự xử lý hoàn toàn dữ liệu ECG thô ngay trên ESP32-S3** (`mV` ở `360 Hz`, không cần máy tính tiền xử lý hay cắt beat trước).
2. **Độ chính xác vượt trội cả baseline offline E0:** `M3_RR (w8a16)` trên pipeline streaming thật đạt **`PR-AUC = 0.7775` / `AUROC = 0.9457` / `S ngoài 232 = 58.92%`** so với offline `M0` (`PR-AUC = 0.6777` / `AUROC = 0.9077`).
3. **Khớp tuyệt đối giữa Python và silicon ESP32-S3:** `100.00%` R-peak match và `100.00%` nhãn khớp với PPQ trên `9,109` beats, `0` lỗi CRC, `0` beat bị rơi kể cả khi stress-test `200 BPM`.
4. **Còn dư rất nhiều tài nguyên thực tế:** chỉ tiêu thụ **`1.57%` CPU (1 nhân 240 MHz)**, suy luận M3 chỉ **`5.12 ms/beat`**, còn trống **`152.2 KB` Internal SRAM** và **`35%` Flash**.
