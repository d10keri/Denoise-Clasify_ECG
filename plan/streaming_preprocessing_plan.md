# Plan thực hiện: preprocessing streaming (causal filter, detector R, độ trễ) trên ESP32-S3

**Ngày:** 28/11/2026 (bản 2, thay bản trước)
**Nguồn:** [research_status_and_gap_direction.md](../reports/research_status_and_gap_direction.md), mục 3 và mục 7.
**Tính chất:** học tập và nghiên cứu, không có ứng dụng đích hay deadline thời gian thực. Độ trễ chỉ **đo và báo cáo**, không dùng làm điều kiện loại bỏ.

## 0. Các quyết định đã chốt

| # | Quyết định | Hệ quả |
|---|---|---|
| D1 | Không có deadline độ trễ. | **Giữ cửa sổ 260 mẫu (99 trước + 161 sau R).** Không có thí nghiệm đổi cửa sổ. |
| D2 | Giữ model gốc **và** retrain, cùng là kết quả chính. | Hai model so sánh trực tiếp (M0 và M1, định nghĩa bên dưới). |
| D3 | Chỉ thay một yếu tố mỗi vòng. | Truy được nguyên nhân khi metric đổi. |
| D4 | Không làm denoiser, notch 50 Hz, NSTDB, ADC thật trong plan này. | Có thể thêm sau như phần mở rộng (mục 9). |
| D5 | Mọi ngưỡng đều có nguồn: đo từ dữ liệu, lấy từ chuẩn, hoặc đánh dấu giả định. | Xem mục 3. |

**Định nghĩa hai model**
- **M0:** model gốc M2-B-KD, đã train trên dữ liệu lọc `filtfilt`. Không retrain.
- **M1:** cùng kiến trúc, cùng recipe, cùng 3 seed, train lại trên dữ liệu lọc causal (cắt bằng annotation R, đã bù trễ lọc). Phải đổi **một thứ duy nhất** so với M0 là bước lọc.

**Ma trận đánh giá chính** (mỗi ô chạy trên cùng record và cùng beat):

| Điều kiện đầu vào | M0 | M1 |
|---|---|---|
| E0: `filtfilt` + annotation R (baseline gốc) | ✔ (phải khớp báo cáo host) | ✔ (kiểm tra chéo) |
| E1: causal + annotation R | ✔ | ✔ |
| E2: causal + detector R | ✔ | ✔ |

- E0→E1 cho biết tác động của bộ lọc. E1→E2 cho biết tác động của detector.
- M1 được xem là "tốt hơn M0" khi thỏa quy tắc ở mục 3.3.

---

## 1. Giai đoạn A — Chuẩn bị và đóng băng baseline

| Bước | Việc làm | Đầu ra |
|---|---|---|
| A1 | Ghi lại từ code và config: split record train/val/test, fs 360, lead MLII, cửa sổ 99+161, quy tắc nhãn (N/non-N), thứ tự filter → segment → Z-score. Đọc [dataset_config.yaml](../configs/dataset_config.yaml), [preprocessing.py](../src/data/preprocessing.py), [segmentation.py](../src/data/segmentation.py), kể cả cách xử lý beat gần biên record. | `results/streaming/baseline_spec.md` |
| A2 | Cố định checkpoint M0 (3 seed): ghi đường dẫn, hash, commit. | Bảng checkpoint |
| A3 | Viết script đánh giá mới và **tái hiện số host** (PR-AUC 0,6777 ± 0,0147; AUROC 0,9077 ± 0,0065; Recall non-N 83,93 ± 1,65; Specificity N 86,15 ± 1,30). Nếu không khớp, dừng và tìm lý do. | `scripts/streaming/eval_host.py` + log khớp |
| A4 | Kiểm tra dữ liệu thô: đơn vị (mV hay ADC unit, gain), offset DC, biên độ p1–p99, tỉ lệ bão hòa theo record. | `results/streaming/data_sanity.csv` |
| A5 | Dựng khung `src/streaming/` (chạy theo block: filter → detector → cắt cửa sổ → Z-score → classifier) và config YAML cho mỗi thí nghiệm. Test: kết quả giống nhau với block 1, 32, 360, 3600 mẫu. | Khung + test qua |
| A6 | Đo **biến thiên giữa seed** của M0 cho từng metric (đã có từ báo cáo) và lưu làm cơ sở ngưỡng ở mục 3. | Bảng std |

---

## 2. Giai đoạn B — Lọc causal (P1)

| Bước | Việc làm | Đầu ra |
|---|---|---|
| B1 | Giữ nguyên `bandpass_butterworth` (filtfilt). Thêm hàm causal SOS mới, bậc 4, 0,5–60 Hz, fs 360 Hz, trả về `(y, zf)` và truyền trạng thái qua block. Khởi tạo trạng thái bằng `sosfilt_zi` nhân mẫu đầu. | Hàm mới + test block-invariance |
| B2 | **Độ trễ nhóm:** tính group delay trong 5–40 Hz (dải QRS) và đo độ lệch đỉnh R giữa causal và `filtfilt`. Chọn bù một offset cố định khi cắt cửa sổ, ghi số mẫu. | Bảng delay (mẫu, ms) |
| B3 | **So sánh waveform:** RMSE và correlation sau khi căn offset; biên độ R; tỉ số năng lượng ST/T; vẽ 5–10 beat (N, S, V, F). | `results/streaming/b_waveform/` |
| B4 | **Đánh giá M0 trên E1** (chưa retrain). Báo cáo Recall non-N, Specificity N, PR-AUC, AUROC, confusion matrix, và recall từng lớp gốc (S, V, F). | Bảng E0 vs E1 cho M0 |
| B5 | **Settling:** đo số mẫu để bộ lọc ổn định; loại giây đầu mỗi record khỏi beat đánh giá, ở cả E0 và E1 để so sánh công bằng. | Số mẫu settle |
| B6 | **Dựng dataset causal** từ cùng record, cùng split, cùng quy tắc nhãn, chỉ thay bước lọc và bù offset. Kiểm tra số beat mỗi lớp khớp dataset gốc (lệch phải có lý do được ghi). | Dataset causal + thống kê lớp |
| B7 | **Train M1** (3 seed) bằng đúng recipe M0: cùng epoch, optimizer, KD, augmentation, seed. Chọn checkpoint trên val theo cùng tiêu chí với M0. | 3 checkpoint M1 |
| B8 | Đánh giá M1 trên E0, E1 (và để sẵn cho E2). | Bảng đầy đủ M0/M1 × E0/E1 |
| B9 | **Port C filter:** SOS float32 (direct form II transposed). Chạy cùng waveform và block với Python, so parity (dung sai ở mục 3.2), thử 30 phút liên tục, tín hiệu nhảy bậc và DC lớn. | Log parity |

**Phương án nếu B4 giảm mạnh:** vẫn tiếp tục (M1 là một nhánh chính). Các biến thể lowcut (0,5 → 0,67 Hz) chỉ thêm khi cần, mỗi lần một thay đổi và đánh giá trên val.

---

## 3. Quy tắc quyết định và ngưỡng (có nguồn)

### 3.1 Metric và đơn vị so sánh
- **Metric chính:** PR-AUC (ổn định với mất cân bằng lớp), kèm Recall non-N tại điểm vận hành, Specificity N, AUROC.
- **Điểm vận hành:** dùng cùng quy tắc chọn ngưỡng quyết định cho cả M0 và M1, chốt trên val (không chọn trên test).
- **Đơn vị lấy mẫu thống kê:** record (không phải beat), vì beat cùng bệnh nhân tương quan.

### 3.2 Ngưỡng và nguồn

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Khác biệt "có ý nghĩa" | Lớn hơn 2 × std giữa seed (ví dụ Recall ≈ 3,3 điểm %, Specificity ≈ 2,6 điểm %, PR-AUC ≈ 0,03) | Đo từ M0 (bước A6); cập nhật nếu M1 có std lớn hơn |
| Tolerance ghép R | 150 ms (chính), 50 ms (phụ) | Quy ước AAMI/EC57. **Cần xác nhận lại trong bước khảo sát paper (mục 8)** |
| Tham số Pan–Tompkins | Cửa sổ tích phân ≈ 150 ms, refractory 200 ms, ngưỡng thích nghi | Paper gốc 1985; đối chiếu với một cài đặt công khai (ví dụ `wfdb`, `neurokit2`) |
| Kỳ vọng detector | Sensitivity và PPV ≥ 99% trên record sạch | **Giả định**, thay bằng mức từ literature sau khảo sát |
| Dung sai parity filter | Sai số tối đa < 10 × sai số float32 so với float64 đo ở B9, và không tăng theo thời gian | Đo từ B9 |
| Dung sai parity detector | Danh sách R trùng, lệch tối đa 1 mẫu | Giả định hợp lý cho cùng thuật toán |
| Kích thước ring buffer | `99 + trễ detector đo được + 161 + biên 10%` | Đo ở D3 |

### 3.3 Quy tắc "M1 tốt hơn M0"
M1 tốt hơn M0 ở một điều kiện khi cả hai đều đúng:
1. Chênh lệch trung bình theo seed vượt ngưỡng "có ý nghĩa" ở 3.2.
2. Khoảng tin cậy 95% của chênh lệch (bootstrap theo record, có kiểm tra cặp) không chứa 0.

Nếu chỉ thỏa một trong hai, kết luận là "chưa phân biệt được". Báo cáo cả hai chiều: M1 tốt hơn ở điều kiện nào, M0 tốt hơn ở điều kiện nào. Nếu kết quả trái nhau giữa Recall và Specificity, nêu rõ trade-off thay vì chọn một số.

---

## 4. Giai đoạn C — Detector R (P2)

| Bước | Việc làm | Đầu ra |
|---|---|---|
| C1 | **Chia record cho detector:** tập hiệu chỉnh = một phần record train; đánh giá cuối trên val, rồi test một lần. Ghi danh sách record trong `configs/streaming/`. | File split |
| C2 | **Quy tắc đánh giá (chốt trước khi chạy):** ghép theo tolerance ở 3.2, mỗi annotation ghép tối đa một detection; xử lý beat paced, 2 giây đầu và cuối record, và annotation không phải beat. Viết test trên dữ liệu tổng hợp. | Code + test |
| C3 | **Detector Python (Pan–Tompkins)** chạy trên tín hiệu causal. Quyết định một lần: dùng bandpass riêng của thuật toán hay dùng tín hiệu đã lọc, để không lọc hai lần. | Detector tham chiếu |
| C4 | **Tinh chỉnh vị trí R:** sau khi phát hiện, tìm đỉnh cục bộ trong ±N mẫu quanh vị trí detector (đã bù trễ lọc). Đo jitter (mẫu) so với annotation. | Histogram jitter, mean/std/p95 |
| C5 | **Đánh giá detector riêng:** Sensitivity, PPV, FP/FN, sai số định vị; theo record và theo lớp beat (N, S, V, F); ghi các record khó. | `results/streaming/c_detector.csv` |
| C6 | **Đánh giá E2** với M0 và M1: mỗi detection gán nhãn bằng annotation gần nhất trong tolerance; FP và FN được báo cáo riêng, không bỏ lặng lẽ. | Bảng đầy đủ M0/M1 × E0/E1/E2 |
| C7 | **So sánh jitter với augmentation ±3 mẫu.** Nếu p95 jitter lớn hơn nhiều, thêm một vòng riêng: M2 = M1 + shift augmentation rộng hơn (một thay đổi), đánh giá lại E2. Đây là thí nghiệm bổ sung, không thay M0 và M1. | Bảng M2 (nếu cần) |
| C8 | **Port C detector:** parity với Python trên cùng stream; đo thời gian CPU trên board. | Log parity + thời gian |

---

## 5. Giai đoạn D — Đo độ trễ, bộ nhớ trên board (P3)

Không có deadline, nên mục tiêu là **đo và mô tả**, không đạt/không đạt.

| Bước | Việc làm | Đầu ra |
|---|---|---|
| D1 | Định nghĩa mốc thời gian: R thật, detector xác nhận, đủ 161 mẫu sau R, bắt đầu/kết thúc inference. | Sơ đồ mốc |
| D2 | Dự báo lý thuyết: `L1 ≈ max(447 ms, trễ detector) + Z-score + inference` (447 = 161 / 360 s). Giữ làm đối chiếu với số đo. | Bảng dự báo |
| D3 | Đo trên chip thật bằng `esp_timer_get_time` (hoặc GPIO + logic analyzer): thời gian filter, detector, Z-score, inference; L1 theo từng beat. Báo cáo median, p95, max trên ít nhất vài nghìn beat. **Không dùng thời gian QEMU làm kết quả.** | `results/streaming/d_latency.csv` |
| D4 | Peak internal SRAM của toàn pipeline (heap caps, high-water mark), không chỉ model arena. | Bảng RAM |
| D5 | Kiểm tra nhịp nhanh (RR ngắn tổng hợp, ví dụ 200 BPM): ring buffer không ghi đè, kết quả đúng thứ tự. | Test pass/fail |
| D6 | (Tuỳ chọn) đo dòng/điện năng nếu có thiết bị đo; ghi điều kiện chạy cố định và tách idle. | Bảng năng lượng |

---

## 6. Giai đoạn E — Replay trên ESP32-S3 và so sánh đầu-cuối

| Bước | Việc làm | Đầu ra |
|---|---|---|
| E1 | **Giao thức replay:** host gửi mẫu MIT-BIH theo block qua UART/USB ở nhịp 360 Hz (có bộ đệm, kiểm tra mất gói và thứ tự). Không nạp cả record dài vào SRAM. | Giao thức + script |
| E2 | Chạy cùng đoạn record qua firmware (filter causal + detector + cửa sổ + Z-score + M0 và M1 đã lượng tử). Firmware xuất log theo beat: vị trí R, logit, nhãn dự đoán, thời gian. | Log từng beat |
| E3 | **So với Python:** đối chiếu danh sách R, logit và nhãn giữa Python (float) và ESP32 (INT8). Ghi tỉ lệ nhãn giống nhau và nguyên nhân sai khác (lượng tử hay luồng). | Bảng parity |
| E4 | Tính metric cuối trên board cho M0/M1 × E1/E2, cùng record và cùng quy tắc quyết định như host. | Bảng cuối |

Nếu không có model M1 lượng tử, cần chạy lại quy trình lượng tử hóa hiện có cho M1 trước E2, giữ nguyên bước hiệu chỉnh của M0.

---

## 7. Thống kê, tái lập, cấu trúc thư mục

- **Thống kê:** bootstrap theo record, 3 seed cho model retrain, báo cáo mean ± std. Val dùng để chọn, test dùng một lần cho mỗi cấu hình đã chốt.
- **Tái lập:** mỗi lần chạy lưu commit, config YAML, hash checkpoint, phiên bản scipy/numpy/torch, ngày.
- **Cấu trúc:**
```
src/streaming/            # causal filter, detector, windowing, replay runner
configs/streaming/        # yaml thí nghiệm, danh sách record detector
scripts/streaming/        # chạy từng giai đoạn, sinh bảng/hình
tests/streaming/          # block-invariance, parity, tolerance matching
results/streaming/        # csv, hình, log
esp32s3/.../streaming/    # port C: sos_filter, rpeak_detector, ring buffer
```

---

## 8. Thứ tự thực hiện và tiến độ

```mermaid
flowchart TD
  A["A: Baseline và tái hiện số host"] --> B["B1-B5: Causal filter, M0 trên E1"]
  B --> B6["B6-B8: Dataset causal, train M1, đánh giá E0/E1"]
  B6 --> B9["B9: Port C filter, parity"]
  B --> L["Song song: khảo sát paper cho ngưỡng detector"]
  L --> C["C1-C5: Detector Python"]
  B9 --> C
  C --> C6["C6-C7: E2 cho M0 và M1, jitter"]
  C6 --> C8["C8: Port C detector"]
  C8 --> D["D: Đo latency, RAM trên board"]
  D --> E["E: Replay ESP32, so sánh đầu-cuối"]
```

| Giai đoạn | Điều kiện hoàn thành | Ước lượng |
|---|---|---|
| A | A3 khớp số host | 1–2 ngày |
| B | Bảng M0/M1 × E0/E1; parity C đạt | 3–5 ngày (gồm train 3 seed M1) |
| C | Bảng M0/M1 × E0/E1/E2; detector có Se/PPV | 3–5 ngày |
| D | Có số đo latency và RAM trên chip | 2–3 ngày |
| E | Parity Python vs ESP32 và bảng cuối | 2–4 ngày |

Ước lượng thời gian chỉ là tham khảo, phụ thuộc vào thời gian train và việc xác nhận lượng tử hóa M1.

**Khảo sát tài liệu (song song với B):** tìm 5–10 paper về detector R trên MIT-BIH và ECG trên MCU. Ghi tolerance, Se/PPV đạt được, tham số detector. Dùng để thay các mục "giả định" ở 3.2.

---

## 9. Rủi ro và phần mở rộng

| Rủi ro | Biểu hiện | Biện pháp |
|---|---|---|
| Lọc causal làm méo ST/T | Recall S/F tụt ở M0 | Đã có nhánh M1; báo cáo recall từng lớp gốc |
| Detector sai trên record nhiễu | PPV thấp | Báo cáo theo record; để NSTDB cho phần mở rộng |
| Lượng tử INT8 làm sai khác M1 | Nhãn lệch giữa Python và board | E3 tách lỗi lượng tử với lỗi luồng |
| Float32 trôi | Parity thất bại ở record dài | SOS, test 30 phút; cân nhắc double cho trạng thái |
| Mở rộng phạm vi | Không truy được nguyên nhân | Giữ D3 |

**Phần mở rộng sau khi xong (không nằm trong plan này):**
1. NSTDB, một loại nhiễu và một SNR, rồi mở rộng.
2. Notch 50 Hz như một thí nghiệm riêng.
3. Đổi cửa sổ và retrain, nếu sau này có ràng buộc độ trễ.
4. Denoiser nối vào classifier.
5. ADC và cảm biến thật.

---

## 10. Checklist tổng

- [ ] A1–A6: baseline khớp số host
- [ ] B1–B5: causal filter, M0 trên E1
- [ ] B6–B8: dataset causal, M1 (3 seed), bảng M0/M1 × E0/E1
- [ ] B9: parity C của filter
- [ ] C1–C5: detector Python và đánh giá riêng
- [ ] C6–C7: E2 cho M0/M1, phân tích jitter
- [ ] C8: parity C của detector
- [ ] D1–D5: latency và RAM trên board
- [ ] E1–E4: replay ESP32 và bảng cuối
- [ ] Báo cáo kết luận: M0 và M1, điều kiện nào tốt hơn, theo quy tắc 3.3
