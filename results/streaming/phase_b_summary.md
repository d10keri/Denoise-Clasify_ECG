# Báo cáo Giai đoạn B — Lọc Causal SOS (P1)

**Ngày:** 28/11/2026  
**Kế hoạch tham chiếu:** [streaming_preprocessing_plan.md](../../plan/streaming_preprocessing_plan.md) (Giai đoạn B: B1–B9)

---

## 1. Bộ lọc causal, độ trễ nhóm, settling và biến dạng waveform (B1, B2, B3, B5)

- **Thiết kế (B1):** `bandpass_causal_sos` trong [preprocessing.py](../../src/data/preprocessing.py), Butterworth bandpass bậc 4 (4 sections SOS, 8-pole), `0.5–60.0 Hz`, `fs = 360 Hz`, khởi tạo trạng thái `sosfilt_zi(sos) * x[0]`. Hệ số lưu tại [causal_sos_coeffs.json](causal_sos_coeffs.json) và [sos_filter_coeffs.h](../../esp32s3/streaming/sos_filter_coeffs.h).
- **Độ trễ nhóm & bù offset (B2):**
  - Lý thuyết dải QRS (`5–40 Hz`): trung vị `2.81` mẫu (`7.80 ms`), trung bình `2.96` mẫu.
  - Thực nghiệm dịch đỉnh R trên `VAL`: trung vị = `2.00` mẫu, p95 = `2.00` mẫu (tương quan chéo QRS cũng có trung vị `2.00` mẫu).
  - **Chốt offset cố định:** `offset_samples = +2` (`5.56 ms`).
- **Thời gian ổn định khởi động (B5):**
  - Đáp ứng bước (khởi tạo 0) về trong 1% sau `1335` mẫu (`3.708 s`).
  - **Chốt `settle_samples = 1335`**, áp dụng đồng nhất cho cả E0 và E1 để so sánh công bằng trên đúng cùng tập beat (`VAL = 9,866 / 9,885`, `TEST = 49,597 / 49,691`).
- **Biến dạng waveform trên `VAL` sau khi căn `+2` mẫu (B3):**
  - Toàn bộ: `corr = 0.9083`, `RMSE_z = 0.4028`, tỉ số biên độ R `0.8981`, tỉ số năng lượng ST/T `1.3317`.
  - Theo lớp: `N` (`r = 0.9193`), `S` (`r = 0.9515`), `V` (`r = 0.8010`, biến dạng mạnh nhất), `F` (`r = 0.8433`, `ST/T ratio = 1.7557`).
  - Chi tiết & hình: [b2_b3_b5_analysis.json](b_waveform/b2_b3_b5_analysis.json), [waveform_comparison.png](b_waveform/waveform_comparison.png), [filter_response.png](b_waveform/filter_response.png).

---

## 2. Dataset causal & Huấn luyện M1 (B6, B7)

- **Dataset causal (B6):** `data/processed_causal/{train,val,test}.npz` (sinh bởi [build_causal_dataset.py](../../scripts/streaming/build_causal_dataset.py)). Khớp **100% số beat** với dataset offline (`train = 41,116`, `val = 9,885`, `test = 49,691`, lệch biên `0`).
- **Huấn luyện M1 (B7):** [train_m1_causal.py](../../scripts/streaming/train_m1_causal.py), giữ nguyên recipe M0 (`CNN1DBinaryDS` Variant B + KD `alpha=0.5, T=3.0`, 40 epoch, AdamW + Cosine, augmentation ±3 mẫu / scale `[0.88, 1.12]` / jitter `0.015`, chọn theo `Val AUROC`):
  - Seed 42: Best Epoch `4` (`Val AUROC = 0.8397`) → `checkpoints/cnn1d_binary_dsB_kd_causal_best_seed42.pt`
  - Seed 43: Best Epoch `3` (`Val AUROC = 0.8268`) → `checkpoints/cnn1d_binary_dsB_kd_causal_best_seed43.pt`
  - Seed 44: Best Epoch `5` (`Val AUROC = 0.8372`) → `checkpoints/cnn1d_binary_dsB_kd_causal_best_seed44.pt`

---

## 3. Ma trận đánh giá `M0 / M1 × E0 / E1` (B4 & B8)

Đánh giá trên `49,597` beat TEST đã ổn định (`r_pos >= 1335`), ngưỡng Youden's J chọn trên `VAL` của điều kiện train gốc từng model. Log đầy đủ: [b8_matrix_m0_m1_e0_e1.json](b8_matrix_m0_m1_e0_e1.json).

| Model @ Điều kiện | PR-AUC | AUROC | Recall non-N | Specificity N | Subclass S | Subclass V | Subclass F |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M0 @ E0** (`filtfilt`, baseline) | `0.6775 ± 0.0147` | `0.9076 ± 0.0065` | `83.91% ± 1.65%` | `86.15% ± 1.30%` | `72.64%` | `93.39%` | `58.76%` |
| **M0 @ E1** (`causal SOS`) | `0.2829 ± 0.0163` | `0.7897 ± 0.0022` | `74.41% ± 5.53%` | `70.49% ± 1.68%` | `51.63%` | `88.66%` | `63.66%` |
| **M1 @ E0** (`filtfilt`, chéo) | `0.6475 ± 0.0183` | `0.8998 ± 0.0034` | `87.90% ± 1.04%` | `75.57% ± 3.71%` | `78.46%` | `95.34%` | `70.96%` |
| **M1 @ E1** (`causal SOS`) | `0.4857 ± 0.0618` | `0.8581 ± 0.0175` | `85.50% ± 3.42%` | `70.10% ± 4.60%` | `69.21%` | `95.37%` | `80.58%` |

### Kiểm định Bootstrap 95% theo record (1.000 lượt, 22 record TEST) & Quy tắc 3.3

| So sánh | Metric | Chênh lệch (Mean) | 95% Bootstrap CI | Loại 0? | Kết luận theo Mục 3.3 |
|---|---|---:|---|---:|---|
| **M0: E1 − E0** | `PR-AUC` | `-0.3767` | `[-0.4812, -0.2568]` | Có | M0 tụt mạnh khi đổi sang causal |
| **M0: E1 − E0** | `AUROC` | `-0.1139` | `[-0.1958, -0.0555]` | Có | M0 tụt mạnh khi đổi sang causal |
| **M0: E1 − E0** | `Specificity N` | `-15.80%` | `[-25.84%, -6.25%]` | Có | M0 tăng FP mạnh trên causal |
| **M1 − M0 trên E1** | `PR-AUC` | **`+0.2009`** | `[+0.0989, +0.3139]` | **Có** | **M1 tốt hơn M0** (vượt `2×std = 0.1236`) |
| **M1 − M0 trên E1** | `AUROC` | **`+0.0688`** | `[+0.0354, +0.1105]` | **Có** | **M1 tốt hơn M0** (vượt `2×std = 0.0350`) |
| **M1 − M0 trên E1** | `Recall non-N` | **`+10.73%`** | `[+4.34%, +16.75%]` | **Có** | **M1 tốt hơn M0** (vượt `2×std_M1 = 6.84%`) |
| **M1 − M0 trên E1** | `Specificity N` | `-0.31%` | `[-5.24%, +5.62%]` | Không | Chưa phân biệt được (tương đương) |

**Nhận xét chính:**
1. Dùng trực tiếp M0 trên tín hiệu causal (E1) làm tụt `PR-AUC` từ `0.6775` xuống `0.2829` (`-0.3946`).
2. Retrain thành **M1** phục hồi đáng kể trên E1: `PR-AUC` tăng `+0.2028` (`0.2829 → 0.4857`), `AUROC` tăng `+0.0684`, `Recall non-N` tăng `+11.09%`, đặc biệt `Subclass S` (`51.63% → 69.21%`) và `Subclass F` (`63.66% → 80.58%`).
3. Khoảng cách còn lại giữa `M1 @ E1` (`PR-AUC = 0.4857`, `Spec = 70.10%`) và `M0 @ E0` (`PR-AUC = 0.6775`, `Spec = 86.15%`) cần lưu ý hai nguyên nhân: (a) méo pha của Butterworth bậc 4 tại `0.5 Hz`, và (b) teacher KD (`M1-Reg`) dùng trong B7 vẫn là teacher train trên `filtfilt` (giữ nguyên recipe M0 theo quyết định D2).

---

## 4. Port C bộ lọc SOS & Parity với Python (B9)

- Mã nguồn C99 Direct Form II Transposed: [sos_filter.h](../../esp32s3/streaming/sos_filter.h), [sos_filter.c](../../esp32s3/streaming/sos_filter.c), [test_sos_parity.c](../../esp32s3/streaming/test_sos_parity.c).
- Biên dịch và chạy kiểm chứng bằng `gcc` (`C:\msys64\ucrt64\bin\gcc.EXE`), log tại [b9_sos_parity.json](b9_sos_parity.json):

| Kịch bản kiểm tra | `float32` state (`max_err` / `RMSE`) | `float64` state (`ECG_SOS_DOUBLE_STATE=1`) | Ghi chú |
|---|---:|---:|---|
| `mitdb_100` (30 phút, 650k mẫu) | `1.31e-4` / `1.84e-5 mV` | `9.19e-5` / `1.02e-5 mV` | Block invariance (`1/32/360`): `0.0` |
| `mitdb_116` (30 phút, có bão hòa) | `1.52e-3` / `8.73e-5 mV` | `1.46e-3` / `7.40e-5 mV` | Do hệ số lưu float32 |
| Nhảy bậc `0 → 5 mV` | `8.88e-4` / `1.82e-4 mV` | `6.76e-4` / `1.62e-4 mV` | Không trôi (`drift ratio < 0.1`) |
| DC lớn `+100 mV` + ECG | `5.91e-3` / `1.91e-3 mV` | **`2.73e-5` / `6.87e-6 mV`** | `double` state chính xác hơn ~217× (chỉ tốn `64 B` RAM) |

**Khuyến nghị cho firmware ESP32-S3:** bật `ECG_SOS_DOUBLE_STATE=1` (chỉ tốn thêm `32 byte` RAM cho 4 sections × 2 biến trạng thái) để miễn nhiễm sai số triệt tiêu khi tín hiệu có offset DC lớn.

---

## 5. Kiểm chứng bổ sung B7b/B8b — Tắt Teacher `filtfilt` (`M1_noKD`, `alpha = 1.0`)

Để kiểm tra xem khoảng cách giữa `M1 @ E1` (`PR-AUC = 0.4857`) và `M0 @ E0` (`0.6775`) là do méo pha bộ lọc causal hay do **teacher KD (`M1-Reg`) vốn train trên `filtfilt` truyền nhãn mềm nhiễu**, đã huấn luyện thêm 3 seed `M1_noKD` (`alpha = 1.0`, chỉ giữ `CE_weighted`, giữ nguyên toàn bộ kiến trúc/optimizer/augmentation/seed) trên GPU RTX 4050 (~3.3 phút/seed). Log: [b8b_ablation_m1_nokd.json](b8b_ablation_m1_nokd.json).

| Model @ Điều kiện | PR-AUC | AUROC | Recall non-N | Specificity N | Subclass S / V / F |
|---|---:|---:|---:|---:|---|
| **M0 @ E0** (`filtfilt`, baseline gốc) | `0.6775 ± 0.0147` | `0.9076 ± 0.0065` | `83.91% ± 1.65%` | `86.15% ± 1.30%` | `72.64% / 93.39% / 58.76%` |
| **M0 @ E1** (`causal SOS`, không retrain) | `0.2829 ± 0.0163` | `0.7897 ± 0.0022` | `74.41% ± 5.53%` | `70.49% ± 1.68%` | `51.63% / 88.66% / 63.66%` |
| **M1_KD @ E1** (`causal`, teacher `filtfilt`) | `0.4857 ± 0.0618` | `0.8581 ± 0.0175` | `85.50% ± 3.42%` | `70.10% ± 4.60%` | `69.21% / 95.37% / 80.58%` |
| **M1_noKD @ E1** (`causal`, `alpha = 1.0`) | **`0.6437 ± 0.0682`** | **`0.9096 ± 0.0177`** | **`84.41% ± 5.97%`** | **`81.85% ± 7.38%`** | `68.12% / 93.71% / 84.62%` |

- **Bootstrap 95% (`M1_noKD − M1_KD` trên E1, 500 lượt theo record):**
  - `PR-AUC`: **`+0.1529`** `[+0.0702, +0.2375]` (loại 0)
  - `AUROC`: **`+0.0506`** `[+0.0088, +0.1077]` (loại 0)
  - `Specificity N`: **`+11.71%`** `[+2.65%, +21.90%]` (loại 0)
  - `Recall non-N`: `-1.08%` `[-3.58%, +1.92%]` (tương đương)
- **Kết luận quan trọng:**
  1. Phần lớn mức hụt của `M1_KD` là do **lệch miền lọc giữa teacher (`filtfilt`) và student (`causal`)**.
  2. Khi loại bỏ teacher lệch miền, **`M1_noKD @ E1` đạt `AUROC = 0.9096`** (ngang/nhỉnh hơn baseline offline `0.9076`) và **`PR-AUC = 0.6437`**, chứng minh bộ lọc causal SOS bảo toàn gần như trọn vẹn thông tin phân biệt nếu mô hình được train đúng miền.
  3. Từ Giai đoạn C trở đi, nên mang cả **M0**, **M1_KD** (đúng recipe M0) và **M1_noKD** (nền causal sạch, mạnh) vào đánh giá `E2`.

