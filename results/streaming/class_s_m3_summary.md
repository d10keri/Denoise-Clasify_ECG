# Báo cáo Cải thiện Lớp S — Đánh giá theo Record (Bước 1) & M3 Causal RR (Bước 2)

**Ngày:** 28/11/2026  
**Kiến trúc M3:** [cnn1d_binary_ds_rr.py](../../src/models/cnn1d_binary_ds_rr.py) (`CNN1DBinaryDSRR`, Variant B + ghép 3 đặc trưng RR nhân quả ngay trước lớp Linear, tổng `29,064` fused params = chỉ tăng **+6 params / +6 MACCs**, **0 ms độ trễ thêm**).  
**Đặc trưng RR nhân quả:** [rr_features.py](../../src/streaming/rr_features.py) (`rr_prev_norm`, `prematurity_centered` với cửa sổ 8 nhịp quá khứ, `rr_ratio_prev2_centered`; `StreamingRRTracker` đã kiểm chứng khớp `compute_causal_rr_features`).  
**Log đầy đủ:** [class_s_eval_with_m3.json](class_s_eval_with_m3.json).

---

## 1. Bảng tổng hợp toàn cục & Lớp S (3 seed `42, 43, 44`, `49,597` beat TEST)

### Tại ngưỡng VAL Youden's J gốc của từng model

| Model @ Điều kiện | PR-AUC | AUROC | Rec / Spec | `S-AUROC (trừ 232)` | `S-Rec (ALL)` | `S-Rec (trừ 232)` | `S-Macro (trừ 232)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M0 @ E0** (`filtfilt`) | `0.6775 ± 0.015` | `0.9076 ± 0.006` | `83.9 / 86.1%` | `0.4746 ± 0.015` | `72.6% ± 3.3` | `11.9% ± 1.6` | `16.8% ± 2.4` |
| **M0 @ E1** (`causal`) | `0.2829 ± 0.016` | `0.7897 ± 0.002` | `74.4 / 70.5%` | `0.4257 ± 0.029` | `51.6% ± 15.8` | `19.8% ± 2.2` | `28.6% ± 2.3` |
| **M1_KD @ E1** | `0.4857 ± 0.062` | `0.8581 ± 0.017` | `85.5 / 70.1%` | `0.5165 ± 0.017` | `69.2% ± 7.7` | `26.4% ± 3.1` | `36.3% ± 4.4` |
| **M1_noKD @ E1** | `0.6437 ± 0.068` | `0.9096 ± 0.018` | `84.4 / 81.9%` | `0.6690 ± 0.011` | `68.1% ± 13.3` | `31.4% ± 7.4` | `25.5% ± 10.8` |
| **M3_RR @ E1** (`+6 params`) | **`0.7594 ± 0.012`** | **`0.9408 ± 0.005`** | `92.4 / 79.3%` | **`0.7666 ± 0.004`** | **`84.0% ± 3.6`** | **`57.1% ± 2.9`** | **`52.4% ± 1.9`** |

### So sánh công bằng tại cùng mức `Specificity N = 85.0%` trên TEST

| Model @ Điều kiện | Recall non-N | `S-Rec (ALL)` | `S-Rec (trừ 232)` | `S-Macro (trừ 232)` | Subclass V | Subclass F |
|---|---:|---:|---:|---:|---:|---:|
| **M0 @ E0** | `85.0%` | `74.6%` | `12.7%` | `17.8%` | `93.8%` | `61.4%` |
| **M0 @ E1** | `49.1%` | `15.0%` | `9.9%` | `17.7%` | `69.4%` | `41.7%` |
| **M1_KD @ E1** | `68.2%` | `25.2%` | `13.0%` | `21.5%` | `88.6%` | `66.3%` |
| **M1_noKD @ E1** | `80.8%` | `61.1%` | `27.0%` | `19.7%` | `91.7%` | `83.7%` |
| **M3_RR @ E1** | **`88.5%`** | **`75.1%`** | **`46.8%`** | **`44.3%`** | **`96.4%`** | **`86.3%`** |

---

## 2. Chi tiết Recall lớp S theo từng record TEST (tại `Spec_N = 85.0%`, trung bình 3 seed)

| Record | `n_S` | M0 @ E0 | M1_noKD @ E1 | **M3_RR @ E1** | Nhận xét |
|---:|---:|---:|---:|---:|---|
| `100` | 33 | `0.0%` | `5.1%` | `7.1%` (`24.2%` @ YJ) | S ít rõ ở ngưỡng cao |
| `113` | 6 | `44.4%` | `22.2%` | **`100.0%`** | Tăng mạnh |
| `200` | 30 | `3.3%` | `5.6%` | `11.1%` (`23.3%` @ YJ) | Cải thiện nhẹ |
| `202` | 55 | `40.0%` | `67.9%` | **`78.8%`** | Tăng mạnh |
| `210` | 22 | `21.2%` | `28.8%` | **`80.3%`** | Tăng gấp ~4× |
| `213` | 28 | `7.1%` | `20.2%` | **`66.7%`** | Tăng gấp ~9× |
| `219` | 7 | `0.0%` | `0.0%` | `0.0%` | Rung nhĩ (RR nền loạn nhịp) |
| `222` | 209 | `5.7%` | `32.1%` | **`54.5%`** (`66.5%` @ YJ) | Record S lớn thứ 2, tăng ~10× vs M0 |
| `232` | 1,380 | `95.0%` | `72.3%` | **`84.4%`** (`92.9%` @ YJ) | Record chi phối 75% tập S |
| `233` | 7 | `38.1%` | `14.3%` | `38.1%` (`47.6%` @ YJ) | Phục hồi ngang M0 |
| `234` | 50 | `18.0%` | `0.7%` | `6.7%` (`12.7%` @ YJ) | Chuỗi SVT đều (prematurity ~1) |

---

## 3. Kiểm định Bootstrap 95% theo record (500 lượt, 22 record TEST)

| So sánh | Metric | Mean Δ | 95% CI | Loại 0? |
|---|---|---:|---|---:|
| **M3_RR @ E1 − M1_noKD @ E1** | `Global PR-AUC` | **`+0.1117`** | `[+0.0344, +0.2030]` | **Có** |
| **M3_RR @ E1 − M1_noKD @ E1** | `Global AUROC` | **`+0.0314`** | `[+0.0113, +0.0569]` | **Có** |
| **M3_RR @ E1 − M1_noKD @ E1** | `S-AUROC (trừ 232)` | **`+0.1013`** | `[+0.0542, +0.1674]` | **Có** |
| **M3_RR @ E1 − M1_noKD @ E1** | `S-Recall (trừ 232)` | **`+25.11%`** | `[+15.20%, +34.28%]` | **Có** |
| **M3_RR @ E1 − M0 @ E0** | `S-AUROC (trừ 232)` | **`+0.2705`** | `[+0.0753, +0.3987]` | **Có** |
| **M3_RR @ E1 − M0 @ E0** | `S-Recall (trừ 232)` | **`+41.76%`** | `[+16.22%, +57.70%]` | **Có** |

**Kết luận:** Chỉ thêm `+6` tham số từ 3 đặc trưng RR nhân quả, **M3_RR trên lọc causal E1** không chỉ khắc phục mạnh điểm yếu lớp S ngoài record `232` (`S-Macro` tăng từ `17.8% → 44.3%` tại `Spec = 85%`) mà còn đẩy `PR-AUC` toàn cục lên **`0.7594 ± 0.012`** và `AUROC` lên **`0.9408 ± 0.005`** — vượt cả baseline offline `M0 @ E0` (`0.6775 / 0.9076`) đồng thời giảm độ dao động giữa 3 seed xuống chỉ còn `±0.012`. Điểm cần kiểm chứng tiếp ở **Giai đoạn C (E2)** là độ bền của đặc trưng RR khi đỉnh R đến từ detector Pan–Tompkins thay vì annotation.
