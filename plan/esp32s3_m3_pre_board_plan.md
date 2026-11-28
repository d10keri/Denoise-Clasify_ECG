# Kế hoạch chuẩn bị trước khi cắm board ESP32-S3 — Triển khai duy nhất M3 (`CNN1DBinaryDSRR`)

**Ngày:** 28/11/2026  
**Phạm vi:** Chuẩn bị trọn bộ model lượng tử hóa `.espdl`, mã nguồn C streaming, firmware ESP-IDF (`esp32s3/ecg_streaming/`), bản build `.bin` sạch lỗi và script PC replay — sao cho **khi cắm board ESP32-S3 thật vào máy chỉ cần flash và chạy đo ngay** (Giai đoạn D & E của [streaming_preprocessing_plan.md](streaming_preprocessing_plan.md)).  
**Model triển khai:** Duy nhất **M3 (`CNN1DBinaryDSRR`)** trên pipeline streaming **E2** (`raw mV 360 Hz → Causal SOS 0.5–60 Hz → Pan–Tompkins 5–18 Hz → Ring Buffer 260 mẫu + Z-score + 3 đặc trưng RR nhân quả → ESP-DL + RR head`).

---

## 0. Kiến trúc triển khai M3 trên ESP32-S3 (điểm thiết kế then chốt)

M3 có tầng cuối `Linear(128 + 3 → 2)` kết hợp vector đặc trưng sóng `h` (`128` chiều) và `3` đặc trưng RR nhân quả `x_rr`:

$$\text{logits} = \underbrace{\big(W_{:,0:128}\, h + b\big)}_{\text{chạy trong ESP-DL (1 input `(1, 1, 260)` → `(1, 2)`)}} + \underbrace{W_{:,128:131}\, x_{\text{rr}}}_{\text{6 phép nhân-cộng `float32` trong C}}$$

**Lợi ích của tách đại số (tương đương 100%, không xấp xỉ):**
1. **Đồ thị ONNX / `.espdl` giữ nguyên 1 đầu vào `(1, 1, 260)` và 1 đầu ra `(1, 2)`**, giống hệt cấu trúc `M2-B-KD` đã xác nhận chạy mượt trên `esp-dl v3.3.15` + PIE SIMD (`Conv1d`, `DWConv`, `PWConv`, `MaxPool`, `AvgPool1d(32)`, `Gemm`). Không phát sinh lỗi multi-input hay `Concat` trong `esp-ppq`.
2. **3 đặc trưng RR giữ nguyên độ chính xác `float32`** (không bị mất độ phân giải do lượng tử hóa INT8/INT16), chỉ tốn `6` phép nhân + `6` phép cộng (~`< 1 µs` trên ESP32-S3).
3. **Chọn seed triển khai theo VAL (không rò rỉ TEST):** chọn **Seed 44** (`checkpoints/cnn1d_binary_dsB_rr_causal_best_seed44.pt`, có `Val AUROC = 0.8917` và `Val PR-AUC = 0.6106` cao nhất trong 3 seed; ngưỡng Youden's J chốt trên VAL causal, lưu vào header C `m3_rr_head.h`).

---

## 1. Bảng các bước chuẩn bị TRƯỚC KHI cắm board (làm hoàn toàn trên PC)

| Bước | Nội dung cụ thể | File tạo / sửa | Cổng kiểm tra (Gate) trước khi sang bước sau |
|---|---|---|---|
| **S0** | **Kiểm tra môi trường công cụ trên PC:** xác nhận Python env chứa `onnx`, `esp_ppq` (trong env `ecg` hoặc `idf5.5_py3.11_env`), `pyserial`, và `ESP-IDF v5.5.2` + `espressif/esp-dl v3.3.15` (tái sử dụng `managed_components` đã tải). | Log kiểm tra môi trường | Đủ `onnx`, `esp_ppq`, `pyserial`, `idf.py` build được target `esp32s3`. |
| **S1** | **Xuất ONNX tĩnh nhánh sóng của M3 + xuất trọng số RR head:** dùng `MCUStaticONNXWrapper` (gộp BN vào Conv, bỏ Dropout, đổi `AdaptiveAvgPool1d(1)` → `AvgPool1d(32, 32)` + `Flatten`, `Linear(128 → 2)` dùng `W[:, :128]` và `b`) → xuất `export/m3_wave_seed44_fp32.onnx` (và seed 42, 43 để đối chiếu). Xuất `W_rr (2×3)` và ngưỡng quyết định (`th_val` + `th_spec85`) ra `esp32s3/streaming/m3_rr_head.h`. | `scripts/streaming/export_m3_onnx.py`<br>`export/m3_wave_seed44_fp32.onnx`<br>`esp32s3/streaming/m3_rr_head.h` | Sai số logit tối đa giữa `ONNX(wave) + W_rr @ x_rr` và `PyTorch CNN1DBinaryDSRR(wave, x_rr)` trên 500 nhịp TEST `< 1e-5` và khớp nhãn `100.0%`. |
| **S2** | **Lượng tử hóa `.espdl` cho M3 bằng `esp-ppq` & chọn 1 cấu hình thắng cuộc:** hiệu chỉnh trên tập calibration lấy **đúng từ `data/processed_causal/train.npz`** (`600` nhịp phân tầng + `200` nhịp non-N biên độ đỉnh cao, không chạm VAL/TEST). Chạy 3 ứng viên đã chứng minh tốt nhất ở đồ án trước:<br>• `m3_b_int16.espdl` (`w16a16`, chuẩn độ chính xác)<br>• `m3_c_w8a16.espdl` (`w8a16`, gọn + giữ dải động 16-bit)<br>• `m3_c3.espdl` (Mixed `INT16` stem+gemm, `INT8` DS blocks, nhanh nhất)<br>Đánh giá host cả 3 cấu hình trên toàn bộ `49,369` nhịp **E2 TEST** (cộng `W_rr @ x_rr` float32) và chốt 1 bản chính để nhúng vào firmware (ưu tiên `c3` hoặc `c_w8a16` nếu qua gate, kèm `b_int16` dự phòng nếu cần). | `scripts/streaming/quantize_m3_espdl.py`<br>`esp32s3/quant_m3/*.espdl`<br>`results/streaming/s2_m3_quant_eval.json` | Ứng viên được chọn đạt trên E2 TEST:<br>• `|ΔPR-AUC| ≤ 0.010` so với M3 FP32<br>• Khớp nhãn FP32 `≥ 99.0%`<br>• Không tụt Recall lớp S (ngoài 232) quá `2.0` điểm %. |
| **S3** | **Hoàn thiện các module C99 streaming còn thiếu & kiểm chứng toàn chuỗi trên PC (GCC):**<br>• `streaming_windower.{h,c}`: Ring buffer `1024` mẫu `float32` (`4 KB` RAM), hàng đợi beat pending `16` slot chờ đủ `161` mẫu sau `r_pos` (chịu được nhiều beat chồng cửa sổ ở `200 BPM` — bước D5), cắt `260` mẫu + Z-score (`eps = 1e-8`).<br>• `rr_tracker.{h,c}`: port 1-1 `StreamingRRTracker` (3 đặc trưng `rr_prev_norm`, `prematurity`, `rr_ratio_prev2`, clip `[0.2, 2.5] s`, lịch sử `K=8`).<br>• `ecg_protocol.{h,c}`: giao thức frame nhị phân UART đơn giản & chống mất gói:<br>  – PC → MCU: `[0xAA, 0x55, cmd, seq_u16, n_samples_u16, float32[n], crc16]` (`CMD_RESET`, `CMD_BLOCK`, `CMD_FLUSH`, `CMD_STATS`)<br>  – MCU → PC: dòng text CSV gọn cho từng beat (`BEAT,idx,r_pos,det_at,rr0,rr1,rr2,logit0,logit1,pred,t_filt_us,t_det_us,t_win_us,t_inf_us,heap_free,heap_min`) + gói `ACK,seq` kiểm soát lưu lượng (flow control, không bao giờ tràn UART RX buffer!). | `esp32s3/streaming/streaming_windower.{h,c}`<br>`esp32s3/streaming/rr_tracker.{h,c}`<br>`esp32s3/streaming/ecg_protocol.{h,c}`<br>`scripts/streaming/test_c_pipeline_parity.py` | Biên dịch GCC và chạy kiểm chứng trên PC:<br>• Toàn chuỗi C `raw → SOS → Pan–Tompkins → Windower → Z-score → RR` khớp Python trên bản ghi 30 phút (`100, 222, 232`): `max_err(window) < 1e-4`, `max_err(RR) < 1e-5`, khớp `100%` danh sách beat.<br>• Test nhịp nhanh tổng hợp `200 BPM` (RR = `108` mẫu < `161` mẫu chờ): `0` beat bị ghi đè/rớt, đúng thứ tự (D5). |
| **S4** | **Tạo project firmware ESP-IDF mới `esp32s3/ecg_streaming/`:**<br>• Tách hoàn toàn khỏi `esp32s3/ecg_qemu/` (không sửa project cũ).<br>• Tích hợp: `sos_filter.c` (`ECG_SOS_DOUBLE_STATE=1`), `rpeak_detector.c`, `streaming_windower.c`, `rr_tracker.c`, `ecg_protocol.c`, `m3_rr_head.h`, nhúng file `.espdl` thắng cuộc từ S2 (căn lề `16-byte`).<br>• Giữ `ESP_SYSTEM_INIT_FN(..., 100)` bật `CPENABLE = 0x09` (bắt buộc cho `esp-dl v3.3.15`).<br>• Tắt cờ QEMU workaround mặc định (`ECG_QEMU_WORKAROUNDS=OFF`) để chạy **full PIE SIMD thật** trên ESP32-S3; vẫn giữ option bật `ON` để smoke-test QEMU ở S5.<br>• Partition table tương thích rộng (`factory = 2M`, tổng `< 4 MB` → chạy được trên mọi board ESP32-S3 `4MB / 8MB / 16MB`, không yêu cầu PSRAM).<br>• Hỗ trợ cấu hình baudrate cao (`921600` bps trên UART0 hoặc USB-Serial/JTAG CDC tốc độ cao) để gửi khối `360` mẫu (`1.44 KB`/block) chỉ mất ~`15 ms` (nhanh hơn nhiều `1000 ms` thời gian thực).<br>• Tích hợp chế độ **Self-Test nội bộ (`CMD_SELFTEST`)** với 10 giây ECG mẫu nhúng sẵn (hoặc chạy khi nhấn nút/khởi động nếu chưa nối PC) để ngay khi vừa flash mở serial monitor là thấy chip tự chạy và in kết quả kiểm tra ngay! | `esp32s3/ecg_streaming/CMakeLists.txt`<br>`esp32s3/ecg_streaming/partitions.csv`<br>`esp32s3/ecg_streaming/sdkconfig.defaults`<br>`esp32s3/ecg_streaming/main/main.cpp`<br>`esp32s3/ecg_streaming/main/CMakeLists.txt` | Build thành công (`idf.py build`) với `ECG_QEMU_WORKAROUNDS=OFF` ra file `.bin`, `0` lỗi biên dịch; ghi nhận báo cáo `idf.py size` (Flash & tĩnh internal SRAM). |
| **S5** | **Smoke-test firmware trước khi cắm board (trên QEMU ESP32-S3):** build tạm 1 bản với `ECG_QEMU_WORKAROUNDS=ON`, chạy `CMD_SELFTEST` trên QEMU để xác nhận firmware khởi động không crash, load `.espdl` thành công, chạy đúng chuỗi `SOS → Pan–Tompkins → Windower → ESP-DL → RR head` và khớp logit/nhãn với Python! Sau khi PASS, build lại bản cuối với `ECG_QEMU_WORKAROUNDS=OFF` sẵn sàng nạp silicon thật. | `scripts/streaming/build_esp32_streaming.py`<br>`results/streaming/s5_qemu_preflight.log` | QEMU PASS: không crash, `0` lỗi heap, self-test khớp `100%` số beat và nhãn dự đoán với Python; bản `.bin` cuối cùng được build với `ECG_QEMU_WORKAROUNDS=OFF`. |
| **S6** | **Viết sẵn script PC replay & tổng hợp báo cáo Giai đoạn D + E:**<br>• Gửi tín hiệu MIT-BIH thô theo block qua `COMx` (chế độ tốc độ thật `360 Hz` để đo độ trễ thực hoặc chế độ burst có flow-control để chạy hết cả bản ghi 30 phút nhanh chóng).<br>• Chạy tự động 3 bài đo:<br>  1. **D3 & D4 (Latency & Peak SRAM):** đo trên `>= 2,000` beat (ví dụ full record `100` hoặc `222` + `200`), xuất `median / p95 / max` của `t_filter`, `t_detector`, `t_window_zscore`, `t_infer`, `t_total_compute` và `L1 = max(447.2 ms, det_latency) + t_compute`, cùng `peak internal SRAM` toàn pipeline.<br>  2. **D5 (Stress-test 200 BPM):** gửi chuỗi nhịp nhanh tổng hợp (RR = `300 ms`), kiểm tra `0` tràn ring buffer, `0` mất beat, đúng thứ tự.<br>  3. **E2–E4 (End-to-End Parity & Metric trên board):** đối chiếu từng beat giữa log ESP32-S3 và Python (`M3_RR` FP32 & PPQ): khớp R-peak, sai số logit, tỉ lệ khớp nhãn và bảng metric cuối (`PR-AUC`, `Recall`, `Specificity`, `S ngoài 232`). | `scripts/streaming/esp32_replay.py`<br>*(xuất ra `results/streaming/d_latency.csv`, `d_ram.json`, `e_esp32_parity.json` khi chạy với board)* | Chạy dry-run kiểm tra giao thức frame/CRC16 với bản C host (`--dry-run`) đạt PASS 100%. |

---

## 2. Cấu trúc file sau khi hoàn tất chuẩn bị

```text
export/
  m3_wave_seed44_fp32.onnx                # ONNX tĩnh 1-input (1,1,260)->(1,2)
esp32s3/
  quant_m3/
    m3_b_int16.espdl                      # w16a16 ref
    m3_c_w8a16.espdl                      # w8a16
    m3_c3.espdl                           # mixed INT16+INT8
  streaming/
    sos_filter.{h,c}, sos_filter_coeffs.h # Đã có (Phase B9)
    rpeak_detector.{h,c}, rpeak_bp_coeffs.h # Đã có (Phase C8)
    streaming_windower.{h,c}              # Mới (S3)
    rr_tracker.{h,c}                      # Mới (S3)
    ecg_protocol.{h,c}                    # Mới (S3)
    m3_rr_head.h                          # Mới (S1: 6 trọng số W_rr + threshold)
  ecg_streaming/                          # Project ESP-IDF mới (S4), build sẵn .bin
scripts/streaming/
  export_m3_onnx.py                       # S1
  quantize_m3_espdl.py                    # S2
  test_c_pipeline_parity.py               # S3
  build_esp32_streaming.py                # S4 & S5
  esp32_replay.py                         # S6 (chạy khi cắm board)
```

---

## 3. Checklist 3 bước sau khi bạn cắm board ESP32-S3 thật

Sau khi S0–S6 xong xuôi, khi cắm cáp USB của ESP32-S3 vào máy tính, bạn chỉ cần chạy đúng 3 lệnh:

1. **Tìm cổng COM:** kiểm tra trong Device Manager (hoặc `Get-CimInstance Win32_SerialPort | Select DeviceID, Description`).
2. **Nạp firmware (đã build sẵn bản `ECG_QEMU_WORKAROUNDS=OFF`):**
   ```powershell
   python scripts/streaming/build_esp32_streaming.py --flash --port COMx
   ```
3. **Chạy trọn bộ đo Giai đoạn D & E (Latency, Peak SRAM, 200 BPM, Parity & Metric trên silicon thật):**
   ```powershell
   python scripts/streaming/esp32_replay.py --port COMx --records 100 200 222 232 --run-200bpm
   ```
   *(Có thể chạy thêm toàn bộ 22 record TEST nếu muốn lấy metric board trên toàn tập DS2 — ở chế độ burst có flow-control chỉ mất vài phút).*

---

## 4. Điểm cần lưu ý về phần cứng khi bạn cắm board

- **Cổng USB trên ESP32-S3 DevKitC-1:** board thường có 2 cổng USB-C (`UART` nối chip cầu CP2102/CH343 và `USB` nối trực tiếp USB-Serial/JTAG của chip). Nên cắm cổng **`UART`** để tương thích mặc định `UART0` + tự động reset khi flash; nếu board của bạn chỉ có 1 cổng USB-C (USB-Serial/JTAG, ví dụ SuperMini / Xiao / N16R8 1 cổng), chỉ cần bật 1 dòng `CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y` trong `sdkconfig.defaults` là chạy y hệt.
- **Kích thước Flash:** partition table của `ecg_streaming` được đặt vừa gọn trong **`4 MB`** (`factory = 2M`), nên chạy được trên mọi bản ESP32-S3 (`N4`, `N8`, `N16`), không cần PSRAM.
- **Năng lượng (D6 - tùy chọn):** nếu bạn có USB power meter / INA219 thì chỉ cần gắn nối tiếp dây USB lúc chạy lệnh bước 3 để đọc dòng/công suất trung bình và idle.
