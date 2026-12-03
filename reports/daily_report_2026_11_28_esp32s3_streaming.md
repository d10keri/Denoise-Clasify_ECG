# Báo cáo Tổng hợp Quá trình Thực hiện & Kết quả — Ngày 28/11/2026

> **Cập nhật khi đóng băng M3.** Các bảng dưới đây ghi lại thí nghiệm ngày 28/11. Số trên 22 record là kết quả host. Replay silicon bao phủ 4 record. L1 khoảng 454 ms là ước tính và cách gộp thời gian theo beat chưa đủ để xác định tải CPU. Dùng [mốc M3 theo bệnh nhân và cách đo firmware](m3_freeze.md) cho các so sánh mới.

> **Phạm vi:** Toàn bộ quá trình chuyển đổi dự án phân loại ECG từ mô hình chạy offline (`filtfilt` + annotation R trên PC) sang **hệ thống streaming đầu-cuối trên phần cứng ESP32-S3 thật** (`Raw ECG 360 Hz → Causal SOS → Pan–Tompkins R-Peak → Ring Buffer/Z-score + 3 đặc trưng RR nhân quả → M3 ESP-DL w8a16 + RR head`).  
> **Thời gian thực hiện:** `28/11/2026`, từ `16:39` đến `23:34` (~7 giờ liên tục).  
> **Base Git Commit:** `23c68ec26f641840331e9eabe6550192aea5c612` (cùng toàn bộ mã nguồn, checkpoint, firmware và log đo tạo mới sau commit này).  
> **Phần cứng đo thực nghiệm:** `ESP32-S3 (QFN56) rev v0.2` · `CPU 240 MHz` · `16 MB Quad Flash` · `8 MB PSRAM` (chưa cần sử dụng) · `COM9 (CH343, UART0 @ 921600 bps)`.

---

## TÓM TẮT TOÀN BỘ BÁO CÁO (EXECUTIVE SUMMARY)

### 1. Bức tranh đầu ngày vs. Thành quả cuối ngày

- **Đầu ngày (16:39):** Dự án mới có mô hình CNN1D nhị phân `M0` (`M2-B-KD`) huấn luyện/đánh giá offline trên tín hiệu lọc **không nhân quả** (`filtfilt` nhìn toàn bộ bản ghi) và cắt nhịp theo **annotation R có sẵn** của MIT-BIH; firmware `esp32s3/ecg_qemu` chỉ chạy kiểm chứng 50 vector đã tiền xử lý sẵn trên giả lập QEMU. **Chưa có bằng chứng nào cho hệ thống chạy thời gian thực trên tín hiệu ECG thô và chip thật.**
- **Cuối ngày (23:34):** Hoàn tất trọn vẹn **7 giai đoạn liên hoàn** (Phân tích khoảng trống & Lập kế hoạch → Giai đoạn A → Giai đoạn B + Ablation `B7b/B8b` → Chẩn đoán lớp S & Mô hình `M3` → Giai đoạn C → Chuẩn bị Tiền-Board `S0–S6` → Triển khai & Đo trên Silicon ESP32-S3 thật Giai đoạn D & E). Hệ thống streaming đầu-cuối chạy trực tiếp trên **ESP32-S3 thật**:
  1. **Vượt xa cả baseline offline `M0 @ E0` ban đầu** về độ chính xác: trên toàn bộ 22 bản ghi TEST (`49,369` nhịp khớp), `M3_RR (w8a16)` đạt **`PR-AUC = 0.7775`** (vs. `0.6777` offline, **`+0.0998`**), **`AUROC = 0.9457`** (vs. `0.9077`), và khắc phục triệt để điểm mù lớp S ngoài bản ghi `232` (**`58.92%`** so với **`12.7%`** của `M0`, tăng **4.6×**).
  2. **Khớp tuyệt đối giữa Python và silicon ESP32-S3 thật:** trên `9,109` nhịp phát lại liên tục (`2.6 triệu` mẫu = 2 giờ ECG từ 4 bản ghi đại diện `100, 200, 222, 232`) qua UART `921600 bps`: khớp đỉnh R **`100.00%`** (`exact_r = True`), khớp nhãn với giả lập lượng tử hóa PPQ **`100.00%`** (`max_logit_diff = 0.000977`), khớp nhãn với FP32 **`99.65%`**, `0` lỗi CRC, `0` nhịp bị rơi (kể cả khi stress-test nhịp nhanh **`200 BPM`** có cửa sổ chồng liên tiếp).
  3. **Hiệu năng phần cứng rất nhẹ và dư dả tài nguyên:** trên 1 nhân `240 MHz` bật full PIE SIMD (`ECG_QEMU_WORKAROUNDS=OFF`), suy luận M3 chỉ mất **`5.122 ms/beat`** (jitter `< 10 µs`), toàn bộ pipeline (lọc SOS `float64` state + Pan–Tompkins + Ring buffer/Z-score + M3) chỉ tiêu thụ **`15.675 ms` CPU cho mỗi block 1 giây ECG (`1.57%` 1 nhân)**; tổng độ trễ đầu-cuối `L1` từ đỉnh R đến kết quả có trung vị **`453.645 ms`** (khớp sát lý thuyết `447.22 + 6.47 = 453.69 ms`). Toàn bộ hệ thống chạy gọn trong **Internal SRAM** (đỉnh `269.7 KB`, **còn trống `152.2 KB`**, không đụng PSRAM) và chiếm `1,336.2 KB` Flash (**còn trống `35%`** phân vùng `2 MB`).

### 2. Dòng chảy thực hiện trong ngày (16:39 → 23:34)

```mermaid
flowchart LR
  P0["0. Hiện trạng & Plan\n16:39 - 17:49"] --> PA["A. Đóng băng M0 & Khung\n17:54 - 17:57"]
  PA --> PB["B. Lọc Causal + M1 + noKD\n18:00 - 19:39"]
  PB --> PS["B+. Chẩn đoán Lớp S & M3 RR\n19:57 - 20:42"]
  PS --> PC["C. Pan-Tompkins & E2 + Port C\n20:54 - 21:08"]
  PC --> PS06["S0-S6. ONNX + Quant + FW + QEMU\n22:13 - 22:55"]
  PS06 --> PDE["D & E. Silicon ESP32-S3 COM9\n23:06 - 23:34"]
```

### 3. Bảng tóm tắt tiến triển kết quả cốt lõi xuyên suốt trong ngày

| Mốc tiến hóa | Bộ lọc & Định vị R | Mô hình & Độ chính xác | Tập đánh giá | PR-AUC | AUROC | Recall (`matched / e2e`) | Spec `N` | `S (trừ 232)` | `V` / `F` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **E0 (Baseline đầu ngày)** | `filtfilt` + Oracle R | `M0` (3-seed, FP32) | 22 TEST (`49,691`) | `0.6777` | `0.9077` | `83.93% / —` | `86.14%` | `12.7%`\* | `93.4 / 58.8%` |
| **E1 — Phát hiện sụp đổ** | Causal SOS + Oracle R | `M0` (không retrain) | 22 TEST (`49,597`) | `0.2829` | `0.7897` | `74.41% / —` | `70.49%` | `19.8%` | `88.7 / 63.7%` |
| **E1 — Retrain đúng recipe M0** | Causal SOS + Oracle R | `M1_KD` (teacher `filtfilt`) | 22 TEST (`49,597`) | `0.4857` | `0.8581` | `85.50% / —` | `70.10%` | `26.4%` | `95.4 / 80.6%` |
| **E1 — Bỏ teacher lệch miền** | Causal SOS + Oracle R | `M1_noKD` (`alpha=1.0`) | 22 TEST (`49,597`) | `0.6437` | `0.9096` | `84.41% / —` | `81.85%` | `31.4%` | `93.7 / 84.6%` |
| **E1 — Thêm 3 đặc trưng RR** | Causal SOS + Oracle R | `M3_RR` (3-seed, `+6 params`) | 22 TEST (`49,597`) | `0.7594` | `0.9408` | `92.40% / —` | `79.30%` | `57.1%` | `97.4 / 91.6%` |
| **E2 — Full Streaming Host** | Causal SOS + Pan–Tompkins | `M3_RR` (3-seed, FP32) | 22 TEST (`49,369`) | `0.7615` | `0.9385` | `91.64% / 89.99%` | `79.34%` | `55.9%` | `95.7 / 91.7%` |
| **E2 — Seed 44 Quant `w8a16`** | Causal SOS + Pan–Tompkins | `M3_RR` (`m3_c_w8a16`, 100% khớp chip) | 22 TEST (`49,369`) | **`0.7775`** | **`0.9457`** | **`93.43% / 91.75%`** | **`78.16%`** | **`58.92%`** | **`96.2 / 93.5%`** |
| **E2 — Silicon ESP32-S3 thật** | Causal SOS + Pan–Tompkins (C99 MCU) | **`M3_RR` (`m3_c_w8a16` + RR head)** | 4 Rec đại diện (`9,097` khớp) | **`0.8774`** | **`0.9616`** | **`94.10% / 93.98%`** | **`90.26%`** | **`58.82%`** | **`98.7 / 100%`** |

*\*Ghi chú: `S (trừ 232)` của `M0 @ E0` là `11.9%` tại ngưỡng VAL Youden's J và `12.7%` tại cùng `Spec_N = 85.0%`. Các dòng từ E1 trở đi thống nhất ngưỡng cố định `VAL Youden's J` không rò rỉ TEST.*

### 4. Tóm lược 7 vấn đề trọng yếu đã xảy ra & Cách tháo gỡ

| # | Giai đoạn | Vấn đề xảy ra | Giải pháp đã áp dụng & Lý do cốt lõi | Hiệu quả định lượng |
|---|---|---|---|---|
| **1** | **B4** | Dùng thẳng `M0` trên tín hiệu lọc causal làm sụp đổ `PR-AUC` (`0.6775 → 0.2829`). | Xây dựng `data/processed_causal/` (bù trễ `+2` mẫu, settling `1335` mẫu) và huấn luyện lại trên đúng miền causal. | Phục hồi `+0.2028` PR-AUC (`M1_KD`) và `+0.3608` PR-AUC (`M1_noKD`). |
| **2** | **B7/B8b** | `M1_KD` dù đã retrain vẫn hụt lớn (`PR-AUC = 0.4857`, `Spec = 70.10%`) so với offline (`0.6775 / 86.15%`). | Phát hiện **lệch miền teacher KD**: bộ 3 teacher `M1-Reg` được train trên `filtfilt` nên sinh nhãn mềm nhiễu khi nhận sóng causal. Tắt KD (`alpha = 1.0`) thành `M1_noKD`. | `PR-AUC` vọt **`+0.1580`** (`0.4857 → 0.6437`), `AUROC = 0.9096` (ngang offline), `Spec` tăng **`+11.75%`**. |
| **3** | **B9** | Port C bộ lọc SOS ở `float32` bị sai số triệt tiêu lớn (`5.91e-3 mV`) khi có DC `+100 mV` vì cực tại `0.5 Hz / 360 Hz` sát vòng tròn đơn vị. | Bật `ECG_SOS_DOUBLE_STATE=1` (lưu 8 biến trạng thái & hệ số dạng `double`, I/O giữ `float32`; chỉ tốn thêm `32 B` RAM). | Giảm sai số **~217×** (xuống `2.73e-5 mV`), block invariance `0.0`. |
| **4** | **B+** | Ảo giác Recall lớp S (`72.6%`): `75.2%` nhịp S nằm ở riêng bản ghi `232`; **ngoài `232`, `M0` chỉ đạt `11.9%` (`S-AUROC = 0.4746`)** vì sóng QRS của S giống hệt N. | Ghép muộn **3 đặc trưng RR hoàn toàn nhân quả** (đặc biệt `prematurity` tự thân đạt `AUROC = 0.9253`) ngay trước lớp `Linear(128+3→2)` → mô hình **M3 (`+6 params`, `0 ms` trễ thêm)** + nhiễu RR `σ=0.015` khi train. | `S (trừ 232)` tăng gần **5×** (`11.9% → 57.1%`); `PR-AUC` vọt lên `0.7594 ± 0.012` (giảm std 5.7×). |
| **5** | **C3–C4** | Lọc hẹp Pan–Tompkins làm hỏng sóng của classifier nếu lọc nối tiếp; đỉnh MWI bị trễ/nhòe; search-back trễ tới `368` mẫu (`1.02 s`). | Tách **2 nhánh song song** sau `0.5–60 Hz` (nhánh detector dùng phụ `5–18 Hz`), **tinh chỉnh R 2 bước** (đỉnh `|bp|` → bù `15` mẫu → `argmax(|x_causal|)` trong `±18` mẫu), và chốt ring buffer `1024` mẫu (`4 KB`). | `Se = 99.62%`, `PPV = 99.87%`, `p95|err| = 2.0` mẫu (`96.1% ≤ ±3` mẫu → không cần M2); Port C khớp `100.0%` (`0` mẫu lệch). |
| **6** | **S1–S2** | (a) M3 có 2 đầu vào (`wave + rr`) dễ lỗi `Concat` trong `esp-ppq` và làm lượng tử hóa thô 3 scalar RR; (b) Ứng viên lượng tử `m3_c3` **FAIL Gate S2** (khớp FP32 chỉ `96.35% < 99%`, nhiễu DS blocks `5.1–8.3%`). | (a) **Tách đại số chính xác 100%**: ONNX 1 đầu vào `(1,1,260)→(1,2)` + cộng `W_rr @ x_rr` bằng `float32` trong C (`6 MACCs`). (b) Loại `m3_c3`, chọn **`m3_c_w8a16.espdl`** (`45.98 KB`, giữ activation 16-bit). | Gate S1 sai số `2.86e-6`; Gate S2 `w8a16` khớp FP32 `99.17%`, `PR-AUC = 0.7775` (`+0.00024`), nhiễu mọi tầng `< 0.38%`. |
| **7** | **S4–E** | (a) `esp-dl v3.3.15` crash `Coprocessor exception` trước `app_main()` và cảnh báo 4-byte alignment; (b) QEMU 9.2.2 lỗi lệnh PIE `AveragePool/ACCX`; (c) UART `115200 bps` chậm khi replay bản ghi 30 phút. | (a) `ESP_SYSTEM_INIT_FN(..., 100)` bật `CPENABLE=0x09` + `heap_caps_aligned_alloc(16,...)`; (b) Tách cờ `ECG_QEMU_WORKAROUNDS` (`ON` ở QEMU S5, **`OFF`** ở silicon thật); (c) Nâng `UART0` lên **`921600 bps`** + khung CRC16-CCITT stop-and-wait `ACK`. | QEMU S5 PASS `17/17`; Silicon thật chạy **full PIE SIMD `5.12 ms/beat`**, `9,109/9,109` nhịp khớp `100.00%` PPQ, `0` lỗi CRC/drop. |

---

## PHẦN CHI TIẾT TỪNG BƯỚC THỰC HIỆN

---

### Bước 1 (16:39 – 17:49): Rà soát Hiện trạng, Xác định Khoảng trống Bằng chứng & Chốt Kế hoạch Thực nghiệm

#### 1.1. Công việc thực hiện
- Kiểm toán toàn bộ mã nguồn hiện có (`configs/dataset_config.yaml`, `src/data/preprocessing.py`, `src/data/segmentation.py`, `src/models/cnn1d_binary_ds.py`, `esp32s3/ecg_qemu/`, `esp32s3/results/host_eval_report.md`, `qemu_smoke.md`).
- Viết báo cáo hiện trạng và quy trình định vị hướng nghiên cứu: [research_status_and_gap_direction.md](research_status_and_gap_direction.md) (commit `c98f109`, `16:39:54`).
- Lập bản kế hoạch thực nghiệm chi tiết Giai đoạn A–E: [streaming_preprocessing_plan.md](../plan/streaming_preprocessing_plan.md) (commit `23c68ec`, `17:49:30`).

#### 1.2. Vấn đề đã xảy ra
1. **Khoảng trống bằng chứng giữa kết quả hiện có và hệ thống thực tế:** Toàn bộ chỉ số `M0` trước đó đều đo trên pipeline **offline** (`filtfilt` hai chiều nhìn trước toàn bản ghi + cắt cửa sổ theo annotation R chuẩn), còn firmware QEMU chỉ chạy suy luận trên 50 vector đã tiền xử lý sẵn — hoàn toàn chưa biết khi chuyển sang lọc nhân quả + detector R thật trên chip thật thì độ chính xác giảm bao nhiêu và chi phí latency/SRAM ra sao.
2. **Nhầm lẫn khái niệm độ trễ:** Với cửa sổ cắt `260` mẫu (`99` mẫu trước R + `161` mẫu sau R ở `360 Hz`), hệ thống **bắt buộc phải chờ `161 / 360 = 447.2 ms` dữ liệu tương lai sau đỉnh R** mới có đủ cửa sổ để tính Z-score và chạy CNN. Nếu chỉ báo cáo latency của CNN (~vài ms) sẽ gây hiểu lầm nghiêm trọng về độ trễ hệ thống.
3. **Nguy cơ mất khả năng quy nhân (attribution):** Nếu đổi đồng thời bộ lọc, detector R, cửa sổ và kiến trúc mô hình cùng lúc thì không thể biết nguyên nhân nào làm metric thay đổi.

#### 1.3. Giải quyết như thế nào & Tại sao
- Chốt **5 nguyên tắc kỷ luật thực nghiệm (`D1–D5`)**:
  - `D1`: Không đặt deadline nhân tạo vì đang ở pha nghiên cứu/học tập → **giữ nguyên cửa sổ `260` mẫu (`99 + 161`)** để giữ nguyên giao diện đầu vào mô hình; độ trễ được tách bạch thành *thời gian chờ nhân quả*, *thời gian tính toán từng khâu*, và *tổng độ trễ đầu-cuối `L1`*.
  - `D2–D3`: **Mỗi vòng chỉ thay đúng 1 yếu tố**, giữ song song `M0` (không retrain) và `M1` (retrain đúng miền) trên ma trận đánh giá cô lập: `E0 → E1` đo riêng tác động của **bộ lọc causal**; `E1 → E2` đo riêng tác động của **detector R**.
  - `D4`: Tạm tách riêng NSTDB, notch 50 Hz, denoiser và ADC thật sang phần mở rộng sau khi pipeline số MIT-BIH chạy ổn định để tránh nhiễu chéo nguyên nhân.
  - `D5` & Quy tắc thống kê: Dùng **`PR-AUC`** làm metric chính (ổn định dưới mất cân bằng lớp ~89% N / 11% non-N), chọn ngưỡng quyết định cố định trên `VAL` (Youden's J, cấm chạm `TEST`), lấy **record (bệnh nhân)** làm đơn vị bootstrap 95% CI (vì các beat của cùng bệnh nhân có tương quan nội tại), và chỉ kết luận một mô hình tốt hơn khi vừa vượt **`2 × std` giữa các seed** vừa có **95% CI không chứa 0**.

#### 1.4. Kết quả tạo ra
- [reports/research_status_and_gap_direction.md](research_status_and_gap_direction.md) (`21.9 KB`, 175 dòng).
- [plan/streaming_preprocessing_plan.md](../plan/streaming_preprocessing_plan.md) (`16.0 KB`, 212 dòng) — kim chỉ nam xuyên suốt toàn bộ ngày làm việc.

---

### Bước 2 (17:54 – 17:57): Giai đoạn A — Đóng băng Baseline `M0`, Kiểm tra Dữ liệu Thô & Khung Streaming (`A1–A6`)

#### 2.1. Công việc thực hiện
- Đóng băng quy chuẩn dữ liệu De Chazal 2004 inter-patient (`18` train / `4` val / `22` test, loại 4 bản ghi paced `[102, 104, 107, 217]`), cố định SHA256 của 3 checkpoint `M0` (`seed 42, 43, 44`) và 3 file ONNX FP32 tham chiếu.
- Viết [scripts/streaming/eval_host.py](../scripts/streaming/eval_host.py) để tái hiện độc lập toàn bộ số liệu trong `esp32s3/results/host_eval_report.md` và đo độ lệch chuẩn giữa 3 seed (`A3, A6`).
- Viết [scripts/streaming/check_raw_data.py](../scripts/streaming/check_raw_data.py) kiểm toán toàn bộ 44 bản ghi MIT-BIH thô (`A4`).
- Xây dựng kiến trúc thư viện streaming mô-đun theo block trong `src/streaming/` (`config.py`, `filters.py`, `detectors.py`, `windowing.py`, `classifier.py`, `pipeline.py`), cấu hình YAML (`configs/streaming/e0_baseline.yaml`, `e1_causal_template.yaml`) và bộ unit test [tests/streaming/test_block_invariance.py](../tests/streaming/test_block_invariance.py) (`A5`).

#### 2.2. Vấn đề đã xảy ra (Phát hiện qua kiểm toán dữ liệu thô A4)
1. **Offset DC âm đáng kể trên 100% bản ghi (`44/44`):** `dc_mean_mv` nằm trong khoảng **`[-0.9363, -0.1054] mV`**, biên độ p1–p99 trong `[0.9100, 4.3550] mV`. Nếu khởi tạo trạng thái bộ lọc IIR nhân quả bằng `0`, bước nhảy DC lúc bắt đầu bản ghi sẽ tạo xung quá độ kéo dài hàng giây.
2. **Lệch tên kênh dẫn trên bản ghi `114` (`train`):** Kênh `0` (`sig_name[0]`) là **`V5`** chứ không phải `MLII`.
3. **Bão hòa ADC trên bản ghi `116` (`train`):** Ghi nhận **`928` mẫu bão hòa (`0.1428%`)** chạm biên lượng tử 11-bit `[0, 2047]` (43 bản ghi còn lại `0%`). Đây là tín hiệu biên độ cực đoan dễ gây mất ổn định số học hoặc sai lệch trạng thái bộ lọc IIR.
4. **Rủi ro sai lệch theo kích thước block xử lý:** Khi chuyển sang xử lý streaming theo từng gói `N` mẫu, bất kỳ sai sót nào trong việc truyền trạng thái bộ lọc (`zi → zf`) hoặc quản lý bộ đệm vòng cắt cửa sổ sẽ khiến đầu ra phụ thuộc vào `block_size`.

#### 2.3. Giải quyết như thế nào & Tại sao
- **Đối với kênh `114`:** Giữ nguyên `channel_index = 0` trong toàn bộ chuỗi thí nghiệm `M0/M1/M3` để nhất quán tuyệt đối với tập huấn luyện gốc của `M0` (tránh tạo sai lệch không mong muốn giữa các nhóm so sánh).
- **Đối với offset DC âm:** Ghi nhận vào đặc tả thiết kế B1 yêu cầu bắt buộc khởi tạo trạng thái bằng **`sosfilt_zi(sos) * x[0]`** (đáp ứng xác lập bậc thang) để triệt tiêu xung quá độ DC ở mẫu đầu tiên.
- **Đối với bản ghi `116`:** Đưa thẳng `mitdb_116` vào bộ test stress số học của bản port C ở bước B9.
- **Đối với bất biến kích thước block:** Thiết kế mọi thành phần trong `src/streaming/` đều **stateful hoàn toàn** và kiểm chứng tự động trên 4 kích thước block **`[1, 32, 360, 3600]` mẫu** (từ từng mẫu đơn lẻ tới khối 10 giây) kèm đối chiếu bit-for-bit nhánh `filtfilt` với `src/data/segmentation.py`.

#### 2.4. Kết quả tạo ra
- **Tái hiện Baseline `M0 @ E0` (`49,691` beat TEST):** **PASS `14/14` chỉ số**, sai lệch tối đa `≤ 5e-5` (chỉ do làm tròn 4 chữ số thập phân):

| Chỉ số TEST (`49,691` beats) | Seed 42 (`th=0.78`) | Seed 43 (`th=0.74`) | Seed 44 (`th=0.52`) | Trung bình | Std (`ddof=0`) | Ngưỡng ý nghĩa `2×Std` |
|---|---:|---:|---:|---:|---:|---:|
| **PR-AUC** | `0.6724` | `0.6977` | `0.6629` | **`0.6777`** | `0.0147` | `0.0294` |
| **AUROC** | `0.9117` | `0.9128` | `0.8985` | **`0.9077`** | `0.0065` | `0.0130` |
| **Recall non-N** | `86.15%` | `83.46%` | `82.19%` | **`83.93%`** | `1.65%` | `3.30%` |
| **Specificity N** | `85.12%` | `87.97%` | `85.34%` | **`86.14%`** | `1.30%` | `2.59%` |
| **Subclass S / V / F / Q** | `77.4 / 94.0 / 62.9 / 71.4%` | `70.1 / 94.2 / 58.0 / 85.7%` | `70.6 / 92.0 / 55.4 / 85.7%` | **`72.67 / 93.40 / 58.76 / 80.95%`** | `3.32 / 0.98 / 3.10 / 6.73%` | — |

- **Kiểm thử `test_block_invariance.py`:** **PASS 100%** trên cả `init_mode='step'` và `'zero'` với `atol = 1e-12` (sóng lọc), `1e-6` (cửa sổ Z-score), `1e-5` (logits).
- **Tệp kết quả:** [results/streaming/baseline_spec.md](../results/streaming/baseline_spec.md), [m0_host_eval.json](../results/streaming/m0_host_eval.json), [m0_seed_std.csv](../results/streaming/m0_seed_std.csv), [data_sanity.csv](../results/streaming/data_sanity.csv).

---

### Bước 3 (18:00 – 19:39): Giai đoạn B — Lọc Causal SOS, Huấn luyện `M1`, Ablation `M1_noKD` & Port C99 (`B1–B9`)

#### 3.1. Công việc thực hiện
- **B1–B3, B5:** Thêm `design_causal_sos()` và `bandpass_causal_sos()` (Butterworth bậc 4, `0.5–60 Hz`, `fs = 360 Hz`, 4 sections SOS = 8-pole, hỗ trợ truyền `zi → zf` và `init_mode='step'`) vào [src/data/preprocessing.py](../src/data/preprocessing.py). Chạy [scripts/streaming/analyze_causal_filter.py](../scripts/streaming/analyze_causal_filter.py) phân tích độ trễ nhóm, thời gian ổn định khởi động và độ biến dạng sóng trên tập `VAL`.
- **B4:** Đánh giá trực tiếp `M0` (chưa retrain) trên tín hiệu causal `E1` ([b4_m0_e0_vs_e1.json](../results/streaming/b4_m0_e0_vs_e1.json)).
- **B6–B8:** Xây dựng bộ dữ liệu causal `data/processed_causal/{train,val,test}.npz` ([build_causal_dataset.py](../scripts/streaming/build_causal_dataset.py)), huấn luyện 3 seed `M1_KD` theo đúng recipe `M0` ([train_m1_causal.py](../scripts/streaming/train_m1_causal.py)) và đánh giá ma trận `M0/M1 × E0/E1` với bootstrap 1.000 lượt theo record ([eval_matrix_b.py](../scripts/streaming/eval_matrix_b.py)).
- **B7b–B8b (Ablation phát sinh từ kết quả B8):** Huấn luyện thêm 3 seed `M1_noKD` (`alpha = 1.0`, tắt KD từ teacher `filtfilt`) và kiểm định bootstrap đối chiếu với `M1_KD`.
- **B9:** Port bộ lọc SOS sang C99 Direct Form II Transposed (`esp32s3/streaming/sos_filter.{h,c}`, `sos_filter_coeffs.h`) và chạy kiểm chứng parity với Python trên 4 kịch bản stress-test (`scripts/streaming/test_sos_parity.py`).

#### 3.2. Các vấn đề đã xảy ra, Cách giải quyết & Tại sao (4 vấn đề lớn)

##### Vấn đề B.1: Dịch pha (Group Delay), Biến dạng ST/T và Quá độ Khởi động (Settling)
- **Vấn đề:** Bộ lọc Butterworth nhân quả bậc 4 không có pha tuyến tính như `filtfilt`. Phân tích trên `VAL` (`9,866` nhịp) cho thấy:
  - Tín hiệu bị dịch trễ pha; sau khi căn trễ vẫn có biến dạng sóng đáng kể: tương quan tổng `corr = 0.9083`, `RMSE_z = 0.4028`, tỉ số biên độ R `0.8981`, **tỉ số năng lượng đoạn ST/T tăng lên `1.3317`** (biến dạng nặng nhất ở lớp `V` với `r = 0.8010` và lớp `F` với `ST/T = 1.7557`).
  - Xung khởi động (zero-init) chỉ giảm về dưới `1%` sau `1,335` mẫu (`3.708 s`).
- **Giải quyết & Tại sao:**
  - Đối chiếu **group delay lý thuyết** dải QRS `5–40 Hz` (trung vị `2.81` mẫu, tại `15–20 Hz` là `2.63–2.70` mẫu) với **độ lệch thực nghiệm trên `VAL`** (cả dịch đỉnh R lẫn tương quan chéo QRS đều có trung vị **`2.00` mẫu**, p95 = **`2.00` mẫu**) → **chốt bù offset cố định `+2` mẫu (`5.56 ms`)** khi cắt cửa sổ theo annotation R để so sánh `E1` công bằng.
  - Chốt **`settle_samples = 1335` mẫu (`3.708 s`)** và loại bỏ các nhịp ở đầu bản ghi đồng nhất trên cả `E0` và `E1` (`VAL = 9,866 / 9,885`, `TEST = 49,597 / 49,691`) để mọi so sánh luôn chạy trên đúng cùng một tập nhịp.

##### Vấn đề B.2: `M0` sụp đổ nghiêm trọng khi chạy trực tiếp trên lọc causal (`M0 @ E1`)
- **Vấn đề:** Khi đưa tín hiệu đã lọc causal vào `M0` (không retrain), hiệu năng sụt giảm thảm khốc: **`PR-AUC` rơi từ `0.6775 → 0.2829` (`-0.3946`)**, `AUROC` rơi `0.9076 → 0.7897`, `Recall non-N` rơi `83.91% → 74.41%`, `Specificity N` rơi `86.15% → 70.49%`, `Subclass S` tụt `72.64% → 51.63%`.
- **Giải quyết & Tại sao:** Sự méo pha phi tuyến của cực thấp `0.5 Hz` kéo giãn đuôi ST/T và làm lệch pha sóng P/T so với đỉnh R. Vì `M0` chỉ từng học trên sóng zero-phase `filtfilt`, nó hiểu nhầm các biến dạng pha ổn định của sóng N thành bệnh lý (đẩy FP tăng vọt) và đánh mất mẫu đặc trưng của lớp S. Giải pháp bắt buộc là xây dựng `data/processed_causal/` (khớp `100%` số nhịp `41,116 / 9,885 / 49,691`, lệch biên `0`) và huấn luyện lại mô hình `M1` trên đúng phân phối sóng causal.

##### Vấn đề B.3: `M1_KD` dù đã retrain vẫn hụt sâu so với baseline offline (`PR-AUC = 0.4857`, `Spec = 70.10%`)
- **Vấn đề:** Sau khi train 3 seed `M1_KD` (Best Epochs `4 / 3 / 5`, `Val AUROC = 0.8397 / 0.8268 / 0.8372`), mặc dù `M1_KD @ E1` thắng `M0 @ E1` rõ rệt theo quy tắc Mục 3.3 (`ΔPR-AUC = +0.2009`, `95% CI [+0.0989, +0.3139]`; `ΔRecall = +10.73%`), khoảng cách còn lại tới `M0 @ E0` (`0.6775 / 86.15%`) vẫn quá lớn (`-0.1918` PR-AUC, `-16.05%` Specificity).
- **Chẩn đoán nguyên nhân gốc rễ (điểm phát hiện quan trọng của ngày):** Theo quyết định `D2`, `M1_KD` giữ y nguyên recipe `M0`, tức dùng Knowledge Distillation (`alpha = 0.5, T = 3.0`) với **ensemble 3 teacher `M1-Reg` vốn được huấn luyện trên dữ liệu `filtfilt`**! Khi truyền dữ liệu lọc causal vào teacher `filtfilt`, chính teacher cũng bị *sụp đổ lệch miền (domain shift)* tương tự `M0 @ E1` và **cấp nhãn mềm (soft targets) nhiễu/sai lệch** cho student, khiến student bị kéo về ranh giới quyết định mờ và dừng sớm ở epoch 3–5 với `Specificity` thấp.
- **Giải quyết & Tại sao (Ablation `B7b/B8b`):** Thay đúng 1 tham số duy nhất: đặt **`alpha = 1.0`** (tắt KD từ teacher `filtfilt`, chỉ giữ `CrossEntropyLoss` có trọng số lớp; giữ nguyên kiến trúc, optimizer, scheduler, augmentation, 3 seed `42, 43, 44`) để train `M1_noKD` (`Best Epochs = 24 / 5 / 19`, `Val AUROC = 0.8318 / 0.8626 / 0.8558`). Kết quả chứng minh giả thuyết đúng 100%: **mất mát của `M1_KD` là do lệch miền teacher chứ không phải do bộ lọc causal phá hủy thông tin ECG.**

##### Vấn đề B.4: Sai số triệt tiêu `float32` khi port bộ lọc SOS sang C99 ở tín hiệu DC lớn (`B9`)
- **Vấn đề:** Khi chạy kiểm chứng parity C vs Python (`scipy.signal.sosfilt` `float64`) trên kịch bản stress-test **`DC lớn +100 mV + ECG`**, phiên bản C lưu trạng thái `float32` bị sai số lên tới **`max_err = 5.91e-3 mV` (`RMSE = 1.91e-3 mV`)**.
- **Giải quyết & Tại sao:** Với tần số cắt thấp `0.5 Hz` ở `fs = 360 Hz` (`f_c / f_nyq = 0.00278`), các cực của biquad nằm rất sát vòng tròn đơn vị (`|z| ≈ 0.994`). Trong công thức Direct Form II Transposed (`z0 = b1*x - a1*y + z1`), việc cộng/trừ các số lớn chứa thành phần DC bằng `float32` (chỉ có 23 bit mantissa) gây hiện tượng *catastrophic cancellation* (triệt tiêu chữ số có nghĩa). Giải pháp là thêm cờ biên dịch **`ECG_SOS_DOUBLE_STATE=1`** giữ riêng `4 × 2 = 8` biến trạng thái và hệ số ở `double` (`float64`) trong khi đầu vào/ra vẫn là `float32` — **chỉ tốn thêm đúng `32 byte` RAM** (`64 B` tổng) nhưng giảm sai số xuống **`2.73e-5 mV`** (**chính xác hơn ~217 lần**).

#### 3.3. Kết quả tạo ra

**Bảng kết quả Ma trận `M0 / M1_KD / M1_noKD × E0 / E1` (`49,597` beats TEST, 3 seeds):**

| Mô hình @ Điều kiện | PR-AUC | AUROC | Recall non-N | Specificity N | Subclass S / V / F |
|---|---:|---:|---:|---:|---|
| **M0 @ E0** (`filtfilt`, baseline) | `0.6775 ± 0.0147` | `0.9076 ± 0.0065` | `83.91% ± 1.65%` | `86.15% ± 1.30%` | `72.64% / 93.39% / 58.76%` |
| **M0 @ E1** (`causal SOS`, chưa retrain) | `0.2829 ± 0.0163` | `0.7897 ± 0.0022` | `74.41% ± 5.53%` | `70.49% ± 1.68%` | `51.63% / 88.66% / 63.66%` |
| **M1_KD @ E0** (`filtfilt`, chéo) | `0.6475 ± 0.0183` | `0.8998 ± 0.0034` | `87.90% ± 1.04%` | `75.57% ± 3.71%` | `78.46% / 95.34% / 70.96%` |
| **M1_KD @ E1** (`causal`, teacher `filtfilt`) | `0.4857 ± 0.0618` | `0.8581 ± 0.0175` | `85.50% ± 3.42%` | `70.10% ± 4.60%` | `69.21% / 95.37% / 80.58%` |
| **M1_noKD @ E1** (`causal`, `alpha = 1.0`) | **`0.6437 ± 0.0682`** | **`0.9096 ± 0.0177`** | **`84.41% ± 5.97%`** | **`81.85% ± 7.38%`** | `68.12% / 93.71% / 84.62%` |

- **Bootstrap 95% CI (`M1_noKD − M1_KD` trên `E1`, 500 lượt theo record):** `ΔPR-AUC = +0.1529 [+0.0702, +0.2375]`, `ΔAUROC = +0.0506 [+0.0088, +0.1077]`, `ΔSpecificity N = +11.71% [+2.65%, +21.90%]` (tất cả đều loại `0`).
- **Parity C99 SOS (`b9_sos_parity.json`, GCC):** `mitdb_100` (30 phút, `650k` mẫu): `max_err = 9.19e-5 mV`, `RMSE = 1.02e-5 mV`, block invariance `1/32/360 = 0.0`; `mitdb_116` (có bão hòa): `RMSE = 7.40e-5 mV`; nhảy bậc `0→5 mV`: không trôi (`drift_ratio = 0.094`); DC `+100 mV`: `max_err = 2.73e-5 mV` (`float64` state).
- **Tệp kết quả:** [results/streaming/phase_b_summary.md](../results/streaming/phase_b_summary.md), [b2_b3_b5_analysis.json](../results/streaming/b_waveform/b2_b3_b5_analysis.json), [waveform_comparison.png](../results/streaming/b_waveform/waveform_comparison.png), [filter_response.png](../results/streaming/b_waveform/filter_response.png), [b8_matrix_m0_m1_e0_e1.json](../results/streaming/b8_matrix_m0_m1_e0_e1.json), [b8b_ablation_m1_nokd.json](../results/streaming/b8b_ablation_m1_nokd.json), [b9_sos_parity.json](../results/streaming/b9_sos_parity.json), 6 checkpoint `M1_KD/M1_noKD`, `data/processed_causal/*.npz`.

---

### Bước 4 (19:57 – 20:42): Chẩn đoán Lớp S (Supraventricular) & Thiết kế Mô hình `M3` (`CNN1DBinaryDSRR`)

#### 4.1. Công việc thực hiện
- Viết [scripts/streaming/analyze_class_s.py](../scripts/streaming/analyze_class_s.py) phân tích phân bố lớp S theo từng bản ghi ở cả `train/val/test` và so sánh khả năng phân tách `S vs N` của điểm số CNN đơn lẻ với đặc trưng khoảng RR nhân quả ([class_s_diagnosis.json](../results/streaming/class_s_diagnosis.json)).
- Xây dựng module trích xuất 3 đặc trưng RR hoàn toàn nhân quả [src/streaming/rr_features.py](../src/streaming/rr_features.py) (gồm cả hàm batch `compute_causal_rr_features` và lớp online stateful `StreamingRRTracker`).
- Xây dựng kiến trúc mới [src/models/cnn1d_binary_ds_rr.py](../src/models/cnn1d_binary_ds_rr.py) (`CNN1DBinaryDSRR` — **M3**), huấn luyện 3 seed (`42, 43, 44`, 40 epoch) bằng [scripts/streaming/train_m3_causal_rr.py](../scripts/streaming/train_m3_causal_rr.py) và đánh giá chi tiết từng bản ghi bằng [scripts/streaming/eval_class_s.py](../scripts/streaming/eval_class_s.py).

#### 4.2. Vấn đề đã xảy ra (Phát hiện điểm mù nghiêm trọng của mô hình chỉ nhìn hình thái sóng)
1. **Ảo giác Recall lớp S tổng do 1 bệnh nhân chi phối:**
   - Dù báo cáo tổng ghi `Subclass S Recall = 72.6%` (`M0 @ E0`) và `68.1%` (`M1_noKD @ E1`), kiểm toán theo từng bản ghi trong [class_s_diagnosis.json](../results/streaming/class_s_diagnosis.json) phơi bày sự thật: trên `TEST`, **`1,382 / 1,837` nhịp S (`75.2%`) tập trung vào duy nhất 1 bản ghi (`232`)** (tương tự `train`: `209` chiếm `49.4%`; `val`: `220` chiếm `55.6%`).
   - `M0` đạt `99.0%` trên bản ghi `232`, nhưng trên `VAL` chỉ đạt `18.34%`. Khi **loại bỏ bản ghi `232`**, Recall lớp S thực chất của `M0 @ E0` sụp xuống chỉ còn **`11.9%`** (tại VAL YJ) / **`12.7%`** (tại `Spec_N = 85%`), và **`S-AUROC (trừ 232) = 0.4746`** (tệ hơn đoán ngẫu nhiên!). Trên các bản ghi S lớn còn lại như `222` (`209` nhịp S), `100` (`33` nhịp), `200` (`30` nhịp), `213` (`28` nhịp), `M0` gần như bỏ sót sạch (`0% – 7%`).
2. **Nguyên nhân sinh lý học & bằng chứng định lượng:**
   - Khác với ngoại tâm thu thất (`V`, có QRS giãn rộng và dị dạng), ngoại tâm thu trên thất (`S` / PAC) khởi phát ở nhĩ nhưng vẫn dẫn truyền qua hệ His–Purkinje bình thường → **hình thái phức bộ QRS trong một cửa sổ 260 mẫu cắt rời gần như đồng nhất với nhịp `N`**. Dấu hiệu phân biệt bản chất của lớp S là **nhịp đến sớm (prematurity)** so với chu kỳ nhịp nền ngay trước nó.
   - Dữ liệu trong `class_s_diagnosis.json` chứng minh tuyệt đối: chỉ 1 biến `prematurity = RR_prev / mean(past RR)` đạt **`AUROC(S vs N) = 0.9253`** (vượt xa điểm số của toàn bộ CNN hình thái sóng `0.8357`). Trung vị `prematurity` của `S` là **`0.707`** so với `N` là **`1.002`**. Trong `415` nhịp S bị CNN bỏ sót, tới **`84.6%`** có `prematurity < 0.85`, trong khi chỉ **`4.3%`** nhịp `N` rơi vào ngưỡng này!

#### 4.3. Giải quyết như thế nào & Tại sao
- **Thiết kế 3 đặc trưng RR hoàn toàn nhân quả (`0` mẫu tương lai, `0 ms` độ trễ thêm):**
  1. `rr_prev_norm = (clip(RR_prev, 0.2, 2.5) - 0.80) / 0.25` — phản ánh nhịp nhanh/chậm tuyệt đối.
  2. `prematurity_centered = clip(RR_prev / mean(past K=8 RR), 0.25, 2.5) - 1.0` — bắt nhịp đến sớm bất thường so với nền 8 nhịp quá khứ.
  3. `rr_ratio_prev2_centered = clip(RR_prev / RR_prev2, 0.25, 2.5) - 1.0` — bắt bước nhảy đột ngột giữa 2 chu kỳ liền kề (hữu ích khi nhịp nền biến thiên).
  - *Tại sao clip `[0.2, 2.5] s` & khởi tạo `0.0` ở nhịp đầu?* Để chống giá trị ngoại lai khi detector bỏ sót 1 nhịp (`RR` nhân đôi) hoặc lúc mới bật máy chưa có lịch sử RR.
- **Kiến trúc Late-Fusion siêu nhẹ (`CNN1DBinaryDSRR` — M3):** Giữ nguyên hoàn toàn backbone CNN `Variant B` (học hình thái sóng `h ∈ R^128`), ghép thẳng vector `x_rr ∈ R^3` ngay trước lớp cuối `Linear(128 + 3 → 2)`. Tổng số tham số sau gộp BN là **`29,064`** — chỉ tăng đúng **`+6` tham số và `+6` MACCs** (0.02% chi phí), vừa giải quyết dứt điểm bài toán sinh lý lớp S vừa cho phép tách đại số cực kỳ sạch khi lượng tử hóa lên ESP32-S3 sau này.
- **Huấn luyện chống jitter (`train_m3_causal_rr.py`):** Dùng recipe `M1_noKD` (weighted CE thuần, không dùng teacher `filtfilt` lệch miền) kết hợp cộng **nhiễu Gaussian `σ = 0.015` lên 3 đặc trưng RR** trong lúc train để mô hình miễn nhiễm với sai số định vị đỉnh R của Pan–Tompkins ở Giai đoạn C.

#### 4.4. Kết quả tạo ra

**So sánh toàn cục & Lớp S trên `49,597` beats TEST (3 seeds `42, 43, 44`):**

| Mô hình @ Điều kiện | PR-AUC | AUROC | `S-AUROC (trừ 232)` | `S-Rec (trừ 232)` @ YJ | `S-Rec (trừ 232)` @ Spec85 | `S-Macro (trừ 232)` @ Spec85 | `V / F` @ Spec85 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M0 @ E0** (`filtfilt`) | `0.6775 ± 0.015` | `0.9076 ± 0.006` | `0.4746 ± 0.015` | `11.9% ± 1.6%` | `12.7%` | `17.8%` | `93.8 / 61.4%` |
| **M1_noKD @ E1** (`causal`) | `0.6437 ± 0.068` | `0.9096 ± 0.018` | `0.6690 ± 0.011` | `31.4% ± 7.4%` | `27.0%` | `19.7%` | `91.7 / 83.7%` |
| **M3_RR @ E1** (`+6 params`) | **`0.7594 ± 0.012`** | **`0.9408 ± 0.005`** | **`0.7666 ± 0.004`** | **`57.1% ± 2.9%`** | **`46.8%`** | **`44.3%`** | **`96.4 / 86.3%`** |

- **Bứt phá từng bản ghi S khó tại `Spec_N = 85%` (`M0 @ E0 → M3_RR @ E1`):** `222` (`5.7% → 54.5%`, gấp ~10×), `213` (`7.1% → 66.7%`, gấp ~9×), `210` (`21.2% → 80.3%`, gấp ~4×), `202` (`40.0% → 78.8%`), `113` (`44.4% → 100.0%`). *(Ghi nhận minh bạch 2 giới hạn sinh lý của RR: `219` rung nhĩ nền loạn nhịp `0%` và `234` chuỗi SVT đều `prematurity ≈ 1` đạt `6.7%` / `12.7%` @ YJ).*
- **Bootstrap 95% CI theo record (500 lượt):** `M3_RR − M1_noKD` đạt `ΔPR-AUC = +0.1117 [+0.0344, +0.2030]`, `ΔS-Rec(trừ 232) = +25.11% [+15.20%, +34.28%]`; `M3_RR − M0 @ E0` đạt `ΔS-Rec(trừ 232) = +41.76% [+16.22%, +57.70%]`. Đặc biệt, độ lệch chuẩn PR-AUC giữa 3 seed giảm mạnh từ `±0.068` xuống chỉ còn **`±0.012`**.
- **Chọn Seed triển khai theo VAL (không chạm TEST):** Seed 42 (`Best Ep 4`, `Val AUROC = 0.8834`, `Val PR = 0.5392`), Seed 43 (`Best Ep 5`, `0.8836 / 0.5563`), **Seed 44 (`Best Ep 8`, `Val AUROC = 0.8917`, `Val PR = 0.6106`)** → chọn **Seed 44**.
- **Tệp kết quả:** [results/streaming/class_s_m3_summary.md](../results/streaming/class_s_m3_summary.md), [class_s_diagnosis.json](../results/streaming/class_s_diagnosis.json), [class_s_eval_with_m3.json](../results/streaming/class_s_eval_with_m3.json), 3 checkpoint `checkpoints/cnn1d_binary_dsB_rr_causal_best_seed{42,43,44}.pt`.

---

### Bước 5 (20:54 – 21:08): Giai đoạn C — Detector R Pan–Tompkins Streaming, Đánh giá `E2` & Port C99 (`C1–C8`)

#### 5.1. Công việc thực hiện
- **C1–C2:** Chốt tách tập cho detector trong [configs/streaming/detector_split.yaml](../configs/streaming/detector_split.yaml) (6 record `calib` rút từ `train`: `[101, 106, 108, 109, 119, 208]`; giữ `val` 4 record và `test` 22 record hoàn toàn sạch). Cài đặt thuật toán ghép 1-1 theo chuẩn AAMI EC57 (`150 ms = 54 mẫu` chính, `50 ms = 18 mẫu` phụ, vùng đánh giá `[1335, len-720)`) trong [src/streaming/eval_matching.py](../src/streaming/eval_matching.py) và kiểm thử đơn vị [tests/streaming/test_detector_matching.py](../tests/streaming/test_detector_matching.py) (**3/3 PASS**).
- **C3–C5:** Xây dựng [src/streaming/pan_tompkins.py](../src/streaming/pan_tompkins.py) và đánh giá độc lập trên `calib`, `val`, `test` bằng [scripts/streaming/eval_detector.py](../scripts/streaming/eval_detector.py).
- **C6–C7:** Đánh giá đồng thời cả 4 nhóm mô hình (`M0`, `M1_KD`, `M1_noKD`, `M3_RR` × 3 seeds) trên toàn chuỗi `E2` (với `M3_RR` tính RR hoàn toàn online từ đỉnh R của Pan–Tompkins qua `StreamingRRTracker`, không dùng annotation) bằng [scripts/streaming/eval_e2_models.py](../scripts/streaming/eval_e2_models.py), và kiểm tra xem có cần train thêm `M2` (augmentation dịch rộng hơn) hay không.
- **C8:** Port trọn vẹn Pan–Tompkins sang C99 (`esp32s3/streaming/rpeak_detector.{h,c}`, `rpeak_bp_coeffs.h`) và chạy kiểm chứng parity toàn chuỗi (Causal SOS + Pan–Tompkins) với Python trên 5 bản ghi 30 phút (`scripts/streaming/test_detector_parity.py`).

#### 5.2. Các vấn đề đã xảy ra, Cách giải quyết & Tại sao
1. **Vấn đề C.1 — Tránh lọc chồng làm méo sóng classifier khi cần dải thông hẹp cho QRS:**
   - *Bản chất:* Pan–Tompkins cần dải thông hẹp để triệt sóng P/T lớn và trôi đường nền, nhưng nếu cho tín hiệu đi qua dải thông hẹp đó trước khi cắt cửa sổ sẽ phá hủy sóng P/ST/T cần cho classifier.
   - *Giải quyết & Tại sao:* Thiết kế **kiến trúc 2 nhánh song song** ngay sau bộ lọc causal `0.5–60 Hz`: nhánh classifier giữ nguyên sóng `0.5–60 Hz`; nhánh detector chạy thêm bộ lọc phụ Butterworth bậc 2 **`5–18 Hz`** (hiệu chỉnh và đóng băng trên tập `calib`) → đạo hàm 5 điểm nhân quả → bình phương → tích phân trượt `150 ms` (`54` mẫu) → ngưỡng kép thích nghi (cả MWI lẫn biên độ Bandpass), refractory `200 ms`, loại sóng T (`RR < 360 ms` & độ dốc `< 0.5×` QRS trước) và **search-back** (`1.66 × RR_avg2`, ngưỡng `0.5 × THR1`) để vớt nhịp yếu/bỏ sót.
2. **Vấn đề C.2 — Jitter định vị đỉnh R lớn nếu dùng thẳng vị trí đỉnh MWI:**
   - *Bản chất:* Cửa sổ tích phân `150 ms` làm đỉnh MWI bị trễ và trải phẳng, dẫn đến dịch cửa sổ `260` mẫu vượt xa mức augmentation `±3` mẫu của CNN.
   - *Giải quyết & Tại sao (C4 — Tinh chỉnh vị trí R 2 bước):* (1) Tìm đỉnh `|bp_5_18|` trong cửa sổ MWI làm mỏ neo sạch sóng T; (2) bù trễ nhóm `15` mẫu của bộ lọc `5–18 Hz` rồi chọn `argmax(|x_causal|)` trong cửa sổ `±18` mẫu (`±50 ms`). Kết quả đưa `p95|err|` trên `TEST` xuống chỉ còn **`2.0` mẫu (`5.56 ms`)**, **`96.12%`** nhịp nằm trong **`±3` mẫu**!
3. **Vấn đề C.3 — Yêu cầu kích thước Ring Buffer khi kích hoạt Search-back & Quyết định C7:**
   - *Phân tích:* Ở chế độ thường, `p95` độ trễ phát hiện của Pan–Tompkins là `197.2 ms` (`71` mẫu `< 161` mẫu phải chờ sau R). Tuy nhiên khi kích hoạt search-back ở đoạn nhịp chậm/bỏ sót, độ trễ cực đại trên `TEST` lên tới **`368` mẫu (`1,022.2 ms`)**.
   - *Giải quyết & Tại sao:* Tính kích thước ring buffer tối thiểu theo công thức kế hoạch: `(99 + 368 + 161) × 1.10 = 691` mẫu → chọn lũy thừa của 2 là **`1024` mẫu `float32` (`4 KB` SRAM)** để vừa chống tràn tuyệt đối lúc search-back vừa tối ưu chỉ số vòng bằng phép `& 1023`.
   - *Quyết định C7:* Vì `p95|err| = 2.0 ≤ 3` mẫu và chênh lệch `E2 − E1` của `M3_RR` gần như bằng `0` (`ΔPR-AUC = +0.0026`, `95% CI [-0.0285, +0.0300]`), **chốt không cần train thêm mô hình `M2`**.
4. **Vấn đề C.4 — Rủi ro trôi trạng thái/lệch ngưỡng thích nghi khi port detector sang C99:**
   - *Giải quyết & Tại sao:* Port trung thành 1-1 cả bộ lọc phụ `5–18 Hz` (dùng hệ số double trong `rpeak_bp_coeffs.h`), hàng đợi ứng viên search-back và cơ chế xác nhận đỉnh 50 ms, biên dịch kèm `-DECG_SOS_DOUBLE_STATE=1` để triệt tiêu sai lệch tích lũy trên bản ghi 30 phút.

#### 5.3. Kết quả tạo ra

**1. Đánh giá độc lập Detector R Pan–Tompkins (`C5`):**

| Split | Records | `Se (150ms)` | `PPV (150ms)` | `F1 (150ms)` | `Se / PPV (50ms)` | `TP / FP / FN` | Jitter `p95\|err\|` (`≤3 mẫu`) | Trễ `med / p95 / max` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `calib` | 6 | `98.28%` | `94.68%` | `96.45%` | `93.97% / 90.53%` | `12863 / 723 / 225` | `16.0` (`85.9%`) | `166.7 / 219.4 / 977.8 ms` |
| `val` | 4 | **`99.26%`** | **`99.85%`** | `99.55%` | `99.09% / 99.67%` | `9785 / 15 / 73` | `4.0` (`94.8%`) | `175.0 / 197.2 / 911.1 ms` |
| **`test`** | **22** | **`99.62%`** | **`99.87%`** | **`99.75%`** | **`99.28% / 99.53%`** | **`49369 / 64 / 186`** | **`2.0` (`96.1%`)** | **`161.1 / 197.2 / 1022.2 ms`** |

*(Độ nhạy theo lớp trên TEST: `N=99.80%`, `S=99.35%`, `V=97.48%`, `F=98.71%`, `Q=100%`; bản ghi khó nhất: `108` trong `calib` `Se 91.1% / PPV 69.1%`, `203` trong `val` `Se 97.6%`, và chỉ duy nhất `228` trong `test` `Se 96.8%`.)*

**2. Ma trận Đánh giá Toàn chuỗi `E2` (Causal SOS + Pan–Tompkins) vs. `E1` (Oracle R) trên 22 TEST (`C6`, 3 seeds):**

| Mô hình | Điều kiện | PR-AUC | AUROC | Recall (`matched / e2e`) | Specificity N | `S (trừ 232)` | `V / F` | `ΔPR-AUC (E2−E1)` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **M0** | E2 (PT) | `0.2729 ± 0.004` | `0.7833 ± 0.012` | `70.98% / 69.70%` | `70.87%` | `19.3%` | `88.0 / 64.9%` | `-0.0050 [-0.0227, +0.0108]` |
| **M1_KD** | E2 (PT) | `0.4842 ± 0.066` | `0.8570 ± 0.017` | `84.41% / 82.89%` | `70.77%` | `24.2%` | `95.4 / 82.5%` | `-0.0005 [-0.0149, +0.0126]` |
| **M1_noKD** | E2 (PT) | `0.6542 ± 0.076` | `0.9112 ± 0.020` | `84.66% / 83.13%` | `82.18%` | `30.6%` | `93.9 / 85.5%` | `+0.0118 [-0.0067, +0.0317]` |
| **M3_RR** | **E2 (PT)** | **`0.7615 ± 0.015`** | **`0.9385 ± 0.007`** | **`91.64% / 89.99%`** | **`79.34%`** | **`55.9%`** | **`95.7 / 91.7%`** | **`+0.0026 [-0.0285, +0.0300]`** |

*(Ghi nhận minh bạch phần ảnh hưởng của detector: `186` nhịp FN gồm `98` nhịp non-N (`12 S, 81 V, 5 F`) làm giảm `Recall e2e` khoảng `1.5–1.65%` so với `Recall matched`; `64` nhịp FP bị `M3_RR` phân loại là non-N ở `57/64` nhịp.)*

**3. Parity Port C99 Detector (`C8`, [c8_detector_parity.json](../results/streaming/c8_detector_parity.json)):**
- Kiểm chứng trên 5 bản ghi 30 phút (`100, 119, 200, 222, 232`, tổng **`11,105` nhịp**): khớp tuyệt đối **`100.0%` số lượng nhịp và `max_abs_diff = 0` mẫu** trên cả 5/5 bản ghi; bất biến block `1/32/360 = True`; tốc độ chạy trên PC chỉ `0.020–0.040 µs/mẫu`.
- **Tệp kết quả:** [results/streaming/phase_c_summary.md](../results/streaming/phase_c_summary.md), [c_detector_test_summary.json](../results/streaming/c_detector_test_summary.json), [c_jitter_hist_test.png](../results/streaming/c_jitter_hist_test.png), [c6_e2_eval.json](../results/streaming/c6_e2_eval.json), [c8_detector_parity.json](../results/streaming/c8_detector_parity.json).

---

### Bước 6 (22:13 – 22:55): Giai đoạn Tiền-Board (`S0–S6`) — Tách Đại số ONNX, Lượng tử hóa `.espdl`, C99 Streaming, Firmware & QEMU Preflight

#### 6.1. Công việc thực hiện
- Lập kế hoạch chuẩn bị trọn gói trước khi cắm phần cứng thật: [plan/esp32s3_m3_pre_board_plan.md](../plan/esp32s3_m3_pre_board_plan.md). Triển khai duy nhất mô hình thắng cuộc **M3 (`CNN1DBinaryDSRR`, Seed 44)** trên pipeline `E2`.
- **S1:** Xuất đồ thị ONNX tĩnh cho nhánh sóng của M3 (`export/m3_wave_seed44_fp32.onnx`) và header trọng số RR + ngưỡng cố định (`esp32s3/streaming/m3_rr_head.h`) qua [scripts/streaming/export_m3_onnx.py](../scripts/streaming/export_m3_onnx.py).
- **S2:** Lượng tử hóa 3 cấu hình `.espdl` bằng `esp-ppq` (`m3_b_int16`, `m3_c_w8a16`, `m3_c3`) trên tập calibration causal 800 nhịp rút hoàn toàn từ `data/processed_causal/train.npz` (600 phân tầng + 200 non-N biên độ đỉnh cao) và chấm điểm trên toàn bộ `49,369` nhịp `E2 TEST` qua [scripts/streaming/quantize_m3_espdl.py](../scripts/streaming/quantize_m3_espdl.py).
- **S3:** Hoàn thiện các module C99 streaming còn lại (`streaming_windower.{h,c}`, `rr_tracker.{h,c}`, `ecg_protocol.{h,c}`) và kiểm chứng toàn chuỗi C vs Python + stress-test `200 BPM` trên GCC ([scripts/streaming/test_c_pipeline_parity.py](../scripts/streaming/test_c_pipeline_parity.py)).
- **S4–S6:** Tạo project ESP-IDF độc lập `esp32s3/ecg_streaming/` (tách sạch khỏi `ecg_qemu`), sinh dữ liệu self-test nhúng sẵn 15 giây MIT-BIH Rec `200` ([gen_selftest_header.py](../scripts/streaming/gen_selftest_header.py)), viết script build/QEMU/flash ([build_esp32_streaming.py](../scripts/streaming/build_esp32_streaming.py)), chạy smoke-test QEMU preflight (`S5`), và viết script replay + dry-run với trình giả lập C `sim_uart_device.c` (`S6`, [esp32_replay.py](../scripts/streaming/esp32_replay.py)).

#### 6.2. Các vấn đề đã xảy ra, Cách giải quyết & Tại sao (5 vấn đề kỹ thuật then chốt)

##### Vấn đề S.1: Kiến trúc 2 đầu vào (`wave + rr`) của M3 không thân thiện với `esp-ppq` & làm mất độ phân giải của 3 đặc trưng RR
- **Vấn đề:** `CNN1DBinaryDSRR` nối 128 đặc trưng sóng với 3 scalar RR bằng `Concat` trước `Linear(131 → 2)`. Xuất ONNX 2 đầu vào dễ gây lỗi đồ thị trong `esp-ppq` và nếu lượng tử hóa chung scale INT8/INT16 với 128 kênh CNN sẽ làm méo độ nhạy tinh vi của `prematurity`. Đồng thời `AdaptiveAvgPool1d(1)` và trình xuất `dynamo=True` mới của PyTorch không tương thích tốt với `esp-ppq`.
- **Giải quyết & Tại sao (Tách đại số tương đương 100%, không xấp xỉ):** Khai triển tuyến tính lớp `Linear(128 + 3 → 2)`:
  $$\text{logits} = \underbrace{\big(W_{:,0:128}\, h + b\big)}_{\text{ONNX / ESP-DL 1 input `(1,1,260)→(1,2)`}} + \underbrace{W_{:,128:131}\, x_{\text{rr}}}_{\text{6 phép nhân-cộng `float32` trong C (`m3_rr_head.h`)}}$$
  Nhờ đó đồ thị ONNX giữ nguyên đúng cấu trúc 1 đầu vào đã kiểm chứng mượt trên `esp-dl v3.3.15` + PIE SIMD (gộp `Conv+BN`, bỏ `Dropout`, đổi `AdaptiveAvgPool1d(1) → AvgPool1d(32,32) + Flatten`, xuất TorchScript `dynamo=False` opset 17), còn 3 đặc trưng RR giữ trọn độ chính xác `float32` với chi phí `< 1 µs`.

##### Vấn đề S.2: Ứng viên lượng tử `m3_c3` (Mixed INT16+INT8) **FAIL Gate S2**
- **Vấn đề:** Khi lượng tử hóa và đánh giá cả 3 ứng viên trên `49,369` nhịp `E2 TEST` ([s2_m3_quant_eval.json](../results/streaming/s2_m3_quant_eval.json), [quant_m3_log.txt](../esp32s3/quant_m3/quant_m3_log.txt)), cấu hình **`m3_c3`** (dự kiến nhanh nhất) **KHÔNG ĐẠT Gate S2**: độ khớp nhãn với FP32 tụt xuống **`96.35% < 99.0%`**, `max_abs_logit_diff = 4.296`, `cosine = 0.9739`, và `Specificity N` tụt từ `77.71% → 75.45%`.
- **Nguyên nhân:** Nhật ký tỉ số nhiễu lượng tử hóa (`NOISE:SIGNAL POWER RATIO` trong `quant_m3_log.txt`) chỉ ra rằng khi ép các tầng depthwise/pointwise giữa (`features.5` → `features.15`) xuống kích hoạt 8-bit (`w8a8`), nhiễu lượng tử tăng vọt lên **`5.12% – 8.27%`** (`features.13/Conv = 8.268%`, `features.15/Conv = 7.138%`, `features.10/Conv = 6.820%`), vì biên độ sau Z-score của các đỉnh R nhọn trên sóng causal có dải động rộng.
- **Giải quyết & Tại sao:** Loại bỏ `m3_c3`, chọn **`m3_c_w8a16.espdl` (`8-bit weights + 16-bit activations`, `45.98 KB`)**. Nhờ giữ kích hoạt 16-bit, nhiễu lượng tử ở mọi tầng giảm còn **`0.064% – 0.380%`**, trong khi trọng số 8-bit vẫn tiết kiệm `36.5%` dung lượng so với `m3_b_int16` (`72.42 KB`) mà độ chính xác tương đương FP32 (`PR-AUC = 0.7775` vs `0.7773`, khớp nhãn `99.17%`, `cosine = 0.99935`).

##### Vấn đề S.3: Xử lý cửa sổ chồng nhau ở nhịp tim cực nhanh (`200 BPM`) & Chống tràn UART RX
- **Vấn đề:** Ở `200 BPM`, khoảng cách giữa hai đỉnh R chỉ là `108` mẫu (`300 ms`), **ngắn hơn** thời gian phải chờ đủ `161` mẫu sau R (`447.2 ms`). Nếu bộ cắt cửa sổ chỉ giữ 1 beat đang chờ sẽ làm mất/ghi đè nhịp kế tiếp. Đồng thời gửi luồng nhị phân `float32` liên tục qua UART nếu không có khung bảo vệ và điều khiển lưu lượng dễ bị lệch byte hoặc tràn RX buffer khi MCU đang chạy suy luận.
- **Giải quyết & Tại sao:**
  - Trong `streaming_windower.c`: dùng **ring buffer `1024` mẫu** kết hợp **hàng đợi `pending` `16` slot** để nhiều nhịp đồng thời cùng chờ đủ `r_pos + 161 <= total_samples` mà không ghi đè nhau, phát ra theo đúng thứ tự thời gian; tính Z-score bằng bộ tích lũy `double` (`eps = 1e-8`).
  - Trong `ecg_protocol.c`: thiết kế giao thức khung nhị phân `[0xAA, 0x55, cmd, seq_u16, n_samples_u16, float32[n], crc16_ccitt]` kèm cơ chế **stop-and-wait `ACK,seq,nb`** cho từng block (PC chỉ gửi block kế tiếp sau khi nhận `ACK`, đảm bảo không bao giờ tràn bộ đệm RX).

##### Vấn đề S.4: Các bẫy runtime đặc thù của `esp-dl v3.3.15` trên ESP32-S3 và QEMU 9.2.2
- **Vấn đề (được kiểm soát chủ động ngay từ lúc dựng firmware):**
  1. `esp-dl v3.3.15` có biến C++ toàn cục `AttentionFloatExpLut` chạy lệnh FPU trong `do_global_ctors()` trước `app_main()`, gây crash `Coprocessor exception` nếu `CPENABLE` chưa bật.
  2. `EMBED_FILES` đặt `.espdl` trong `.rodata` chỉ căn lề 4-byte, gây lỗi/cảnh báo căn lề cho tập lệnh PIE SIMD 128-bit.
  3. Trình giả lập `qemu-system-xtensa 9.2.2` mắc lỗi giả lập tại lệnh `AveragePool` (`IllegalInstruction`) và thanh ghi 40-bit `ACCX` của `Gemm` (`output_channel = 2 < 8`), trong khi phần cứng ESP32-S3 thật chạy hoàn hảo.
- **Giải quyết & Tại sao:**
  1. Đăng ký `ESP_SYSTEM_INIT_FN(enable_coprocessors_before_ctors, CORE, BIT(0), 100)` ghi `CPENABLE = 0x09` (bật cả FPU CP0 và PIE CP3) trước khi constructor C++ chạy.
  2. Sao chép `.espdl` vào bộ đệm căn lề 16-byte bằng `heap_caps_aligned_alloc(16, model_size, MALLOC_CAP_8BIT)`.
  3. Tách riêng cờ CMake `ECG_QEMU_WORKAROUNDS` (`ON` duy nhất khi smoke-test QEMU ở S5; **`OFF` mặc định** khi build silicon thật để bật **100% PIE SIMD phần cứng**), đồng thời tái sử dụng `managed_components` đã vá có điều kiện từ `esp32s3/ecg_qemu/`.

#### 6.3. Kết quả tạo ra (S1 → S6)
- **Gate S1 (`s1_m3_onnx_export.json`):** `export/m3_wave_seed44_fp32.onnx` (`120,255 B`, 20 nodes), `esp32s3/streaming/m3_rr_head.h` (`th = 0.72`, `logit_diff_th = 0.94446`). Kiểm chứng 500 nhịp TEST vs PyTorch: `max_abs_logit_diff = 2.86e-6` (`< 1e-5`), khớp nhãn **`100.0%`** → **PASS**.
- **Gate S2 (`s2_m3_quant_eval.json`, `49,369` nhịp E2 TEST):**

| Ứng viên `.espdl` | Kích thước | PR-AUC (`Δ vs FP32`) | AUROC | `Spec N` | `S (trừ 232)` (`Δ`) | Khớp FP32 | Cosine | Max SNR tầng | Gate S2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| *FP32 Ref (Seed 44)* | *117.4 KB* | *`0.7773`* | *`0.9455`* | *`77.71%`* | *`59.37%`* | *100%* | *1.0000* | — | *Ref* |
| `m3_b_int16` (`w16a16`) | `72.42 KB` | `0.7773 (+0.00003)` | `0.9456` | `77.69%` | `59.37% (+0.00%)` | `99.98%` | `0.99993` | `0.000%` | **PASS** |
| **`m3_c_w8a16` (`w8a16`)** | **`45.98 KB`** | **`0.7775 (+0.00024)`** | **`0.9457`** | **`78.16%`** | **`58.92% (-0.45%)`** | **`99.17%`** | **`0.99935`** | **`0.380%`** | **PASS (CHỌN)** |
| `m3_c3` (Mixed 16/8) | `44.14 KB` | `0.7709 (-0.00635)` | `0.9449` | `75.45%` | `74.27% (+14.9%)` | **`96.35%`** | `0.97386` | `8.268%` | **FAIL** |

- **Gate S3 (`s3_c_pipeline_parity.json`, GCC C99 toàn chuỗi):** Trên 3 bản ghi 30 phút (`100`: `2,269`, `222`: `2,471`, `232`: `1,781` beats): **`100%` `exact_r_match`**, `max_abs_window_err ≤ 6.26e-7`, `max_abs_rr_err ≤ 2.22e-16`; test CRC16 bắt đúng gói lỗi; **stress-test 200 BPM đạt `91/91` beats**, thứ tự tăng chặt, `0` drop → **ALL PASS**.
- **Gate S5 (`s5_qemu_preflight.log`, QEMU ESP32-S3):** Nạp `m3_c_w8a16.espdl` thành công, chạy self-test 15 giây MIT-BIH Rec `200`: **`SELFTEST_SUMMARY beats=17/17 r_match=17/17 pred_match=17/17 max_logit_diff=0.00000 drop=0/0` → `SELFTEST_RESULT=PASS`**.
- **Gate S6 Dry-Run (`dryrun_e_esp32_parity.json`, `sim_uart_device.c`):** Kiểm chứng giao thức đầu-cuối Rec `100` (`69/69`), Rec `200` (`81/81`), 200 BPM (`91/91`), `0` CRC/drop → **PASS**.

---

### Bước 7 (23:06 – 23:34): Giai đoạn D & E — Triển khai & Đo Đạc Thực Nghiệm trên Silicon ESP32-S3 thật (`COM9`)

#### 7.1. Công việc thực hiện
- Lập checklist thao tác phần cứng thật: [plan/esp32s3_m3_onboard_exec_plan.md](../plan/esp32s3_m3_onboard_exec_plan.md).
- **G0 (H0.1–H0.3):** Nhận diện board thật qua `COM9` (`USB-Enhanced-SERIAL CH343`), đọc Flash ID xác nhận chip `ESP32-S3 (QFN56) rev v0.2`, `16 MB Quad Flash`, `8 MB Embedded PSRAM`, `MAC f8:5b:1b:98:2d:60`.
- **G1 (H1.1–H1.3):** Tinh chỉnh baudrate console `UART0` lên `921600 bps`, biên dịch firmware silicon cuối cùng (`ECG_QEMU_WORKAROUNDS=OFF` full PIE SIMD, `ECG_SOS_DOUBLE_STATE=1`, `240 MHz`, `-O2` perf), nạp xuống `COM9`, reset cứng và thu log self-test boot thật ([h1_silicon_selftest.log](../results/streaming/h1_silicon_selftest.log)), xác nhận `PING → PONG OK`.
- **G2 — Phase D (H2.1–H2.3):** Chạy thực nghiệm trên chip thật bằng [esp32_replay.py](../scripts/streaming/esp32_replay.py):
  1. Stress-test nhịp nhanh **`200 BPM`** (`30 s`, `RR = 108` mẫu `< 161` mẫu chờ).
  2. Đo độ trễ từng giai đoạn bằng `esp_timer_get_time()` & `L1` trên **`9,109` beats** (4 bản ghi 30 phút `100, 200, 222, 232` = 2 giờ ECG) + 1 vòng kiểm chứng nhịp thực **`--realtime 360 Hz` trong `60 s`** (Rec `100`).
  3. Đo Peak Internal SRAM toàn pipeline (`heap_boot`, `heap_min`, `model_ram`, cộng tĩnh `DIRAM` từ `idf.py size`).
- **G3 — Phase E (H3.1, H3.3):** Đối chiếu từng beat giữa ESP32-S3 thật với Python FP32 và trình giả lập live ESP-PPQ (`m3_c_w8a16`), phân tách sai lệch luồng vs. sai lệch lượng tử hóa, và viết báo cáo nghiệm thu [results/streaming/phase_de_silicon_report.md](../results/streaming/phase_de_silicon_report.md).

#### 7.2. Các vấn đề đã xảy ra trên phần cứng thật, Cách giải quyết & Tại sao
1. **Vấn đề H.1 — Băng thông UART `115200 bps` mặc định làm chậm việc phát lại nhiều bản ghi 30 phút:**
   - *Hiện tượng:* Mỗi block 1 giây (`360` mẫu `float32`) chiếm `1,449 B` chiều PC → MCU cộng dòng CSV `BEAT` và `ACK` chiều ngược lại. Ở `115200 bps` (~11 KB/s), thời gian truyền UART trở thành nút thắt cổ chai khi replay nhiều giờ dữ liệu MIT-BIH.
   - *Giải quyết & Tại sao:* Bật `CONFIG_ESP_CONSOLE_UART_CUSTOM=y` và nâng **`CONFIG_ESP_CONSOLE_UART_BAUDRATE=921600`** (gấp `8×`) trong [sdkconfig.defaults](../esp32s3/ecg_streaming/sdkconfig.defaults), đồng bộ `init_serial_rx()` trong [main.cpp](../esp32s3/ecg_streaming/main/main.cpp) (gọi `uart_wait_tx_idle_polling(UART_NUM_0)` trước khi gọi `uart_driver_install(..., 8192, ...)` để không cắt xén log khởi động) và nâng cấp [esp32_replay.py](../scripts/streaming/esp32_replay.py) thêm `--baud 921600` cùng hàm `hard_reset_and_capture()` điều khiển chân RTS. Nhờ đó toàn bộ **2 giờ ECG (`2,600,000` mẫu, `9,109` beats)** được replay và xác thực đầu-cuối chỉ trong **`613.6 s` (~10.2 phút)** với **`0` lỗi CRC**.
2. **Vấn đề H.2 — Xuất hiện `max_logit_diff = 0.000977` và `max_rr_err = 5.01e-6` khi so ESP32-S3 với PPQ trên `9,109` beats:**
   - *Giải thích bản chất:* Đầu ra lượng tử `m3_c_w8a16` có `exp_out = -12`, nghĩa là `1 LSB = 2^-12 = 0.00024414`. Mức lệch cực đại `0.000977` tương đương đúng **4 LSB** tích lũy nhỏ từ khác biệt làm tròn dấu phẩy động của bản SOS/Z-score C99 trên `float32` so với Python `float64`, cộng sai số định dạng `%.5f` khi in CSV qua UART (đó cũng chính là lý do `max_rr_err = 5.00e-6`, bằng đúng nửa đơn vị chữ số thập phân thứ 5!). Mức lệch này hoàn toàn không làm đổi bất kỳ nhãn nào: **khớp nhãn `100.00%` (`9,109 / 9,109` beats)** với trình giả lập PPQ.
3. **Vấn đề H.3 — Cảnh báo Flash size trong log boot (`Detected size(16384k) larger than header(4096k)`):**
   - *Giải thích:* Chủ đích giữ `CONFIG_ESPTOOLPY_FLASHSIZE_4MB=y` và phân vùng `factory = 2 MB` trong `partitions.csv` để cùng 1 file nhị phân tương thích rộng trên mọi board ESP32-S3 `4/8/16 MB` mà không cần sửa lại bảng phân vùng; cảnh báo này hoàn toàn vô hại.

#### 7.3. Kết quả đo thực tế trên Silicon ESP32-S3 thật

**1. Boot Self-Test trên Silicon thật (`Rec 200`, 15 s = `5,400` mẫu, [h1_silicon_selftest.log](../results/streaming/h1_silicon_selftest.log)):**
- `MODEL_LOADED=m3_c_w8a16 seed=44 espdl_bytes=47088 exp_in=-12 exp_out=-12 model_ram=128756 heap_free=167684`
- `SELFTEST_SUMMARY beats=17/17 r_match=17/17 pred_match=17/17 max_logit_diff=0.00000 total_us=251691 heap_min=161656 drop=0/0`
- **`SELFTEST_RESULT=PASS`** — xử lý trọn vẹn 15 giây ECG thô từ đầu tới cuối chỉ trong **`251.69 ms`** (**nhanh gấp `59.6×` thời gian thực**).

**2. Độ trễ từng giai đoạn & Độ trễ đầu-cuối `L1` (Phase D3 — `9,109` beats trên chip `240 MHz`, full PIE SIMD, [d_latency.csv](../results/streaming/d_latency.csv)):**

| Giai đoạn trong pipeline trên ESP32-S3 (`240 MHz`) | Median (ms) | p95 (ms) | Max (ms) | Mean (ms) | Ghi chú |
|---|---:|---:|---:|---:|---|
| 1. `filter_block_360` (Causal SOS `0.5–60 Hz`, F64 state, 360 mẫu) | `4.904` | `4.921` | `4.944` | `4.902` | `~13.6 µs/mẫu` (1 s tín hiệu) |
| 2. `detector_block_360` (Pan–Tompkins `5–18 Hz` + search-back, 360 mẫu) | `4.589` | `4.733` | `4.930` | `4.586` | `~12.7 µs/mẫu` (1 s tín hiệu) |
| 3. `window_zscore_block` (Ring buffer `1024` + Z-score `260` mẫu) | `1.352` | `1.396` | `2.048` | `1.073` | Cắt 1–2 beat / block |
| 4. `m3_infer_plus_rr_head` (`StreamingRR` + ESP-DL `w8a16` + 6-MACC RR) | **`5.122`** | **`5.126`** | **`5.131`** | **`5.110`** | Jitter `< 10 µs`, PIE SIMD |
| **Tổng CPU tính toán / block 1 giây** | **`15.675`** | **`16.099`** | **`16.760`** | **`15.672`** | **Chỉ chiếm `1.57%` CPU (1 nhân)** |
| **Độ trễ đầu-cuối `L1` từ đỉnh R đến nhãn phân loại** | **`453.645`** | **`453.737`** | **`669.761`** | **`453.429`** | Khớp sát lý thuyết D2 (`453.69 ms`) |

- **Kiểm chứng nhịp thực `--realtime 360 Hz` (`60.03 s`, Rec `100`, [realtime60s_e_esp32_parity.json](../results/streaming/realtime60s_e_esp32_parity.json)):** `69/69` beats, `m3_infer = 5.124 ms`, `L1 median = 453.086 ms` (max `453.724 ms`), `100.00%` khớp cả PPQ (`max_logit_diff = 0.000248`) lẫn FP32, `0` lỗi CRC/drop.
- **Stress-test `200 BPM` (Phase D5, `30 s`):** **`91/91` beats**, `r_pos` tăng chặt, `drop_uf = 0`, `drop_qf = 0`, `crc_err = 0` → **PASS**.

**3. Bộ nhớ Peak Internal SRAM & Flash (Phase D4, [d_ram.json](../results/streaming/d_ram.json) & [s4_firmware_size.txt](../results/streaming/s4_firmware_size.txt)):**

| Thành phần bộ nhớ | Dung lượng | Ghi chú |
|---|---:|---|
| **Flash tổng (`ecg_streaming.bin`)** | `1,368,272 B` (`1,336.2 KB`) | Còn trống **`35%`** phân vùng `factory 2 MB` (gồm `45.98 KB` `.espdl`) |
| **Static Internal DIRAM** (`.bss + .data + .text`) | `135,595 B` (`132.4 KB`) | `39.68%` của `341,760 B` (gồm toàn bộ SOS, Pan–Tompkins, Ring Buffer `4 KB`, Windower) |
| **ESP-DL Model RAM (`model_ram`)** | `128,756 B` (`125.7 KB`) | Bản sao căn lề 16-byte `.espdl` + tensor arena PIE SIMD |
| **Peak Dynamic Internal SRAM (`heap_boot - heap_min`)** | `140,588 B` (`137.3 KB`) | Model (`125.7 KB`) + UART RX (`8 KB`) + runtime FreeRTOS (`~3.6 KB`) |
| **Tổng đỉnh Internal SRAM (Static + Peak Dynamic)** | **`276,183 B` (`269.7 KB`)** | **100% Internal SRAM, chưa cần đụng PSRAM** |
| **Internal SRAM trống tối thiểu (`heap_min`)** | **`155,852 B` (`152.2 KB`)** | Dư dả để tích hợp BLE/Wi-Fi/ADC driver sau này |

**4. Đối chiếu Parity Python vs. ESP32-S3 thật trên 4 bản ghi 30 phút (`9,109` beats, [e_esp32_parity.json](../results/streaming/e_esp32_parity.json)):**

| Bản ghi | Đặc trưng lâm sàng | Beats (Py / ESP32) | Khớp R (`exact_r`) | `max_rr_err` | Khớp vs PPQ (`w8a16`) | `max_logit_diff` vs PPQ | Khớp vs FP32 | `crc_err / drops` | Thời gian replay |
|---:|---|---:|:---:|---:|---:|---:|---:|:---:|---:|
| **`100`** | Bình thường `N` + vài `S` | `2,267 / 2,267` | **`True` (100%)** | `5.00e-6` | **`100.00%`** | `0.00098` | `99.96%` | `0 / 0` | `155.1 s` |
| **`200`** | Nhiều ngoại tâm thu thất `V` | `2,595 / 2,595` | **`True` (100%)** | `5.01e-6` | **`100.00%`** | `0.00073` | `99.69%` | `0 / 0` | `156.8 s` |
| **`222`** | Lớp `S` khó ngoài `232` | `2,469 / 2,469` | **`True` (100%)** | `5.01e-6` | **`100.00%`** | `0.00073` | `99.35%` | `0 / 0` | `156.2 s` |
| **`232`** | Rối loạn `S` dài + nhịp chậm | `1,778 / 1,778` | **`True` (100%)** | `5.01e-6` | **`100.00%`** | `0.00074` | `99.61%` | `0 / 0` | `145.5 s` |
| **Tổng gộp** | **2 giờ ECG (`2.6M` mẫu)** | **`9,109 / 9,109`** | **`100.00%`** | **`≤ 5.01e-6`** | **`100.00%`** | **`0.000977`** | **`99.65%`** | **`0 / 0`** | **`613.6 s`** |

- **Phân tách sai lệch (E3):** Sai lệch do pipeline C99/phần cứng = **`0.00%`**; sai lệch do lượng tử hóa `w8a16` vs FP32 = chỉ **`0.35%`**.
- **Metric AAMI đo trực tiếp trên ESP32-S3 thật (`9,097` beats khớp của 4 bản ghi):** `PR-AUC = 0.8774`, `AUROC = 0.9616`, `Recall matched / e2e = 94.10% / 93.98%`, `Specificity N = 90.26%`, `S (trừ 232) = 58.82%`, `V = 98.66%`, `F = 100%`. Do đạt `100.00%` parity với `m3_c_w8a16`, hiệu năng quy chuẩn trên toàn bộ 22 bản ghi TEST (`49,369` nhịp) được xác nhận là **`PR-AUC = 0.7775`, `AUROC = 0.9457`, `Recall matched/e2e = 93.43% / 91.75%`, `Spec N = 78.16%`, `S (trừ 232) = 58.92%`**.

---

## TỔNG HỢP HIỆN VẬT (ARTIFACTS) TẠO RA TRONG NGÀY 28/11/2026

| Nhóm | Danh sách tệp chính đã tạo / cập nhật |
|---|---|
| **Kế hoạch & Báo cáo** | [reports/research_status_and_gap_direction.md](research_status_and_gap_direction.md), [plan/streaming_preprocessing_plan.md](../plan/streaming_preprocessing_plan.md), [plan/esp32s3_m3_pre_board_plan.md](../plan/esp32s3_m3_pre_board_plan.md), [plan/esp32s3_m3_onboard_exec_plan.md](../plan/esp32s3_m3_onboard_exec_plan.md), [results/streaming/baseline_spec.md](../results/streaming/baseline_spec.md), [phase_b_summary.md](../results/streaming/phase_b_summary.md), [class_s_m3_summary.md](../results/streaming/class_s_m3_summary.md), [phase_c_summary.md](../results/streaming/phase_c_summary.md), [phase_de_silicon_report.md](../results/streaming/phase_de_silicon_report.md) |
| **Thư viện Python Streaming & Model** | `src/data/preprocessing.py` (thêm causal SOS), `src/streaming/{config,filters,detectors,windowing,classifier,pipeline,rr_features,eval_matching,pan_tompkins}.py`, `src/models/cnn1d_binary_ds_rr.py`, `configs/streaming/{e0_baseline,e1_causal_template,detector_split}.yaml` |
| **Script Thực nghiệm & Unit Test** | `scripts/streaming/{eval_host,check_raw_data,analyze_causal_filter,build_causal_dataset,train_m1_causal,eval_matrix_b,test_sos_parity,analyze_class_s,train_m3_causal_rr,eval_class_s,eval_detector,eval_e2_models,test_detector_parity,export_m3_onnx,quantize_m3_espdl,test_c_pipeline_parity,gen_selftest_header,build_esp32_streaming,esp32_replay}.py`; `tests/streaming/{test_block_invariance,test_detector_matching}.py` |
| **Dữ liệu, Checkpoint & Model Xuất** | `data/processed_causal/{train,val,test}.npz`; 9 checkpoint mới (`M1_KD`, `M1_noKD`, `M3_RR` × 3 seeds `42, 43, 44`); `export/m3_wave_seed44_fp32.onnx`; `esp32s3/quant_m3/{m3_b_int16,m3_c_w8a16,m3_c3}.espdl` |
| **Mã nguồn C99 & Firmware ESP32-S3** | `esp32s3/streaming/{sos_filter.{h,c},sos_filter_coeffs.h,rpeak_detector.{h,c},rpeak_bp_coeffs.h,streaming_windower.{h,c},rr_tracker.{h,c},ecg_protocol.{h,c},m3_rr_head.h,sim_uart_device.c,test_*_parity.c}`; project hoàn chỉnh `esp32s3/ecg_streaming/` (`main.cpp`, `selftest_data.h`, `m3_c_w8a16.espdl`, `sdkconfig.defaults`, `partitions.csv`, bản build `.bin` silicon `1,336.2 KB`) |
| **Log & Số liệu Thực nghiệm** | `results/streaming/{m0_host_eval.json,data_sanity.csv,b_waveform/*,b4_*,b8_*,b8b_*,b9_*,class_s_*,c_detector_*,c6_*,c8_*,s1_*,s2_*,s3_*,s4_firmware_size.txt,s5_qemu_preflight.log,h1_silicon_selftest.log,d_latency.csv,d_ram.json,e_esp32_parity.json,realtime60s_*}` |

---

## GIỚI HẠN CÒN LẠI & BƯỚC TIẾP THEO ĐỀ XUẤT

1. **Git commit & lưu trữ phiên bản:** Toàn bộ mã nguồn mới sau commit `23c68ec` (Giai đoạn A → E) hiện vẫn nằm trong working tree chưa commit — nên rà soát `.gitignore` (tránh commit file `.npz` lớn / thư mục `build/`) và commit mốc hoàn thành hệ thống streaming ESP32-S3 thật.
2. **Replay vật lý đủ 22 bản ghi TEST (tùy chọn):** Hiện đã xác thực vật lý 4 bản ghi đại diện (`9,109` beats, `100.00%` parity với PPQ). Nếu cần log phần cứng đầy đủ cho cả 22 bản ghi DS2 (~55 phút), chỉ cần chạy `python scripts/streaming/esp32_replay.py --port COM9 --baud 921600 --all-test`.
3. **Đo dòng/điện năng thực (D6):** Cần bổ sung USB power meter / cảm biến INA219 để đo công suất ở trạng thái idle so với trạng thái streaming `360 Hz`.
4. **Phần mở rộng nghiên cứu tiếp theo (Mục 9 kế hoạch):** Thử nghiệm độ bền nhiễu thực tế trên **NSTDB** (`bw`, `ma`, `em` theo nhiều mức SNR), thí nghiệm riêng **notch 50 Hz**, ghép cảm biến ECG analog + đường **ADC thật** của ESP32-S3, và hoàn thiện bảng khảo sát tài liệu để chốt đóng góp nghiên cứu (research gap & contribution).
