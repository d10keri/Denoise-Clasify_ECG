# Báo cáo Giai đoạn C — Detector R Pan–Tompkins & Đánh giá E2 (P2)

> Bảng lịch sử dùng DS2 gồm 22 record và cập nhật RR cả trong giai đoạn khởi động. Kết quả dùng để so sánh phần cứng hiện được [đóng băng trên 21 record với khởi động RR như firmware](../../reports/m3_freeze.md).

**Ngày:** 28/11/2026  
**Kế hoạch tham chiếu:** [streaming_preprocessing_plan.md](../../plan/streaming_preprocessing_plan.md) (Giai đoạn C: C1–C8)

---

## 1. Chia tập, Quy tắc Matching & Thiết kế Pan–Tompkins (C1–C4)

- **Chia tập (C1):** [detector_split.yaml](../../configs/streaming/detector_split.yaml). Tập hiệu chỉnh gồm 6 record từ `train` (`[101, 106, 108, 109, 119, 208]`); `val` (4 record) và `test` (22 record) không dùng để chỉnh tham số.
- **Quy tắc đánh giá 1-1 (C2):** [eval_matching.py](../../src/streaming/eval_matching.py), đã kiểm thử bằng [test_detector_matching.py](../../tests/streaming/test_detector_matching.py) (**3/3 PASS**, gồm cả bất biến kích thước block `1/32/360/3600`). Vùng đánh giá: `[1335, len - 720)` (đồng bộ với `settle_samples = 1335` ở B5); tolerance chính `150 ms` (`54` mẫu, AAMI EC57) và phụ `50 ms` (`18` mẫu).
- **Thuật toán Pan–Tompkins streaming 2 nhánh (C3–C4):** [pan_tompkins.py](../../src/streaming/pan_tompkins.py).
  - Nhánh classifier giữ nguyên luồng causal `0.5–60 Hz`.
  - Nhánh detector lọc phụ Butterworth bậc 2 `5–18 Hz` (chốt trên tập `calib`) → đạo hàm 5 điểm nhân quả → bình phương → tích phân trượt `150 ms` (`54` mẫu) → ngưỡng kép thích nghi (MWI + Bandpass), refractory `200 ms`, kiểm tra sóng T (`< 360 ms`), search-back (`1.66 × RR_avg2`).
  - Tinh chỉnh vị trí R 2 bước: tìm đỉnh `|bp|` trong cửa sổ MWI → bù trễ nhóm `15` mẫu → chọn `argmax(|x_causal|)` trong `±18` mẫu.

---

## 2. Đánh giá độc lập Detector R (C5)

Log & biểu đồ: [c_detector_test_summary.json](c_detector_test_summary.json), [c_detector_test.csv](c_detector_test.csv), [c_jitter_hist_test.png](c_jitter_hist_test.png).

| Split | Records | `Se (150ms)` | `PPV (150ms)` | `F1 (150ms)` | `Se / PPV (50ms)` | `TP / FP / FN` | Jitter `p95\|err\|` (`<=3 samp`) | Độ trễ `med / p95 / max` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `calib` | 6 | `98.28%` | `94.68%` | `96.45%` | `93.97% / 90.53%` | `12863 / 723 / 225` | `16.0` (`85.9%`) | `166.7 / 219.4 / 977.8 ms` |
| `val` | 4 | **`99.26%`** | **`99.85%`** | `99.55%` | `99.09% / 99.67%` | `9785 / 15 / 73` | `4.0` (`94.8%`) | `175.0 / 197.2 / 911.1 ms` |
| **`test`** | **22** | **`99.62%`** | **`99.87%`** | **`99.75%`** | **`99.28% / 99.53%`** | **`49369 / 64 / 186`** | **`2.0` (`96.1%`)** | **`161.1 / 197.2 / 1022.2 ms`** |

- **Độ nhạy theo từng lớp beat trên TEST (`150 ms`):** `N = 99.80%` (`44027/44115`), `S = 99.35%` (`1822/1834`), `V = 97.48%` (`3130/3211`), `F = 98.71%` (`383/388`), `Q = 100.00%` (`7/7`).
- **Record khó (`Se < 98%` hoặc `PPV < 98%`):** `calib` có `108` (`Se 91.1%, PPV 69.1%`); `val` có `203` (`Se 97.6%, PPV 99.5%`); `test` chỉ có `228` (`Se 96.8%, PPV 99.6%`).
- **Yêu cầu Ring Buffer (G3):** `p95` độ trễ detector (`197.2 ms`) nhỏ hơn nhiều thời gian chờ `161` mẫu sau R (`447.2 ms`). Với `max = 368` mẫu (khi search-back), kích thước ring buffer tối thiểu là `(99 + 368 + 161) × 1.10 = 691` mẫu → chọn **`1024` mẫu `float32` (`4 KB` SRAM)**.

---

## 3. Đánh giá E2 (Causal SOS + Pan–Tompkins R) vs E1 (Oracle R) (C6)

Đánh giá trên `49,369` beat khớp của 22 record TEST (3 seed `42, 43, 44`). Với **M3_RR**, 3 đặc trưng RR được tính hoàn toàn online từ đỉnh R của Pan–Tompkins qua `StreamingRRTracker` (không dùng annotation). Log: [c6_e2_eval.json](c6_e2_eval.json).

- **Detector FN (`186` nhịp bị bỏ sót, `0.38%`):** `N = 88`, `S = 12`, `V = 81`, `F = 5`, `Q = 0` (`98` nhịp non-N bị bỏ sót → giảm `Recall e2e` ~`1.5–1.6` điểm % so với `Recall matched`).
- **Detector FP (`64` nhịp giả, `0.13%`):** bị phân loại thành `non-N`: `M0 = 51/64`, `M1_KD = 55/64`, `M1_noKD = 40/64`, `M3_RR = 57/64`.

| Model | Điều kiện | PR-AUC | AUROC | Recall (`matched / e2e`) | Specificity N | `S (trừ 232)` | V / F | `ΔPR-AUC (E2−E1)` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **M0** | E1 (oracle) | `0.2784 ± 0.016` | `0.7882 ± 0.003` | `74.03%` | `70.57%` | `18.2%` | `88.4 / 63.5%` | |
| **M0** | **E2 (PT)** | `0.2729 ± 0.004` | `0.7833 ± 0.012` | `70.98% / 69.70%` | `70.87%` | `19.3%` | `88.0 / 64.9%` | `-0.0050 [-0.0227, +0.0108]` |
| **M1_KD** | E1 (oracle) | `0.4847 ± 0.062` | `0.8573 ± 0.018` | `85.29%` | `70.20%` | `24.7%` | `95.3 / 80.9%` | |
| **M1_KD** | **E2 (PT)** | `0.4842 ± 0.066` | `0.8570 ± 0.017` | `84.41% / 82.89%` | `70.77%` | `24.2%` | `95.4 / 82.5%` | `-0.0005 [-0.0149, +0.0126]` |
| **M1_noKD** | E1 (oracle) | `0.6408 ± 0.070` | `0.9095 ± 0.018` | `84.41%` | `81.91%` | `30.3%` | `93.8 / 85.2%` | |
| **M1_noKD** | **E2 (PT)** | `0.6542 ± 0.076` | `0.9112 ± 0.020` | `84.66% / 83.13%` | `82.18%` | `30.6%` | `93.9 / 85.5%` | `+0.0118 [-0.0067, +0.0317]` |
| **M3_RR** | E1 (oracle) | `0.7561 ± 0.012` | `0.9405 ± 0.005` | `92.36%` | `79.29%` | `56.2%` | `97.4 / 91.6%` | |
| **M3_RR** | **E2 (PT)** | **`0.7615 ± 0.015`** | **`0.9385 ± 0.007`** | **`91.64% / 89.99%`** | **`79.34%`** | **`55.9%`** | **`95.7 / 91.7%`** | **`+0.0026 [-0.0285, +0.0300]`** |

---

## 4. Quyết định C7 (Jitter vs Augmentation ±3 mẫu)

- `p95|err|` đo trên TEST là **`2.0` mẫu (`5.6 ms`)**, `96.1%` nhịp nằm trong `±3` mẫu (bằng/nhỏ hơn mức augmentation dịch `±3` mẫu đã train).
- Chênh lệch `E2 − E1` trên cả `M1_noKD` và `M3_RR` gần bằng `0` (bootstrap 95% CI chứa `0`; `Recall matched` chỉ đổi `-0.72%` ở `M3_RR` và `+0.25%` ở `M1_noKD`).
- **Kết luận C7:** **Không cần train thêm M2** (augmentation dịch rộng hơn).

---

## 5. Port C99 Detector R & Parity với Python (C8)

- Mã nguồn C99: [rpeak_detector.h](../../esp32s3/streaming/rpeak_detector.h), [rpeak_detector.c](../../esp32s3/streaming/rpeak_detector.c), [rpeak_bp_coeffs.h](../../esp32s3/streaming/rpeak_bp_coeffs.h), [test_detector_parity.c](../../esp32s3/streaming/test_detector_parity.c).
- Biên dịch bằng GCC (`-O2 -std=c99 -DECG_SOS_DOUBLE_STATE=1`) và kiểm chứng đầu-cuối (lọc causal SOS + detector Pan–Tompkins) với Python trên 5 bản ghi 30 phút (`100, 119, 200, 222, 232`, tổng `11,105` nhịp), log tại [c8_detector_parity.json](c8_detector_parity.json):
  - **Parity `<= 1` mẫu:** **`100.0%` PASS trên cả 5/5 bản ghi** (số nhịp khớp tuyệt đối `0` thừa/thiếu).
  - **Bất biến kích thước block trong C (`1 / 32 / 360`):** **`True`**.
  - **Thời gian CPU trên host:** `0.020–0.040 µs/mẫu` (rất nhẹ, sẵn sàng tích hợp lên ESP32-S3 ở Giai đoạn D & E).
