# Baseline Specification & M0 Frozen Checkpoints (Phase A1, A2, A6)

**Ngày tạo:** 28/11/2026  
**Git commit:** `23c68ec26f641840331e9eabe6550192aea5c612`  
**Môi trường:** Python `3.9.17`, PyTorch `2.8.0+cpu`, NumPy `2.0.2`, SciPy `1.13.1`, scikit-learn `1.6.1`, WFDB `4.3.1`  
**Nguồn tham chiếu:** [dataset_config.yaml](../../configs/dataset_config.yaml), [preprocessing.py](../../src/data/preprocessing.py), [segmentation.py](../../src/data/segmentation.py), [binary_dataset.py](../../src/data/binary_dataset.py), [cnn1d_binary_ds.py](../../src/models/cnn1d_binary_ds.py), [host_eval_report.md](../../esp32s3/results/host_eval_report.md).

---

## 1. Quy chuẩn dữ liệu và tiền xử lý offline (A1)

| Hạng mục | Giá trị đóng băng | Nguồn |
|---|---|---|
| Bộ dữ liệu | MIT-BIH Arrhythmia Database (`C:/d2l-en/data/ECG_Project_Data/mitdb`) | `configs/dataset_config.yaml` |
| Tần số lấy mẫu (`fs`) | `360 Hz` | `configs/dataset_config.yaml` |
| Kênh tín hiệu | `channel_index = 0` (khai báo `MLII`; **lưu ý:** record `114` trong `train` có `V5` ở kênh 0, giữ nguyên `channel_index = 0` để khớp baseline M0) | `src/data/mitdb_loader.py`, `results/streaming/data_sanity.csv` |
| Đơn vị đầu vào | `mV` (`wfdb.rdrecord(..., physical=True).p_signal[:, 0]`, float64; `adc_gain = 200.0`, `adc_res = 11`, `adc_zero = 1024`) | `src/data/mitdb_loader.py`, `data_sanity.csv` |
| Protocol chia split | De Chazal 2004 inter-patient DS1/DS2 | `data/metadata/dataset_info.json` |
| Records loại bỏ (4) | `[102, 104, 107, 217]` (paced records) | `configs/dataset_config.yaml` |
| `train_records` (18) | `[101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 205, 207, 208, 209, 215]` (`41,116` beats) | `configs/dataset_config.yaml` |
| `val_records` (4) | `[203, 220, 223, 230]` (`9,885` beats) | `configs/dataset_config.yaml` |
| `test_records` (22) | `[100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]` (`49,691` beats: `N=44,239`, `S=1,837`, `V=3,220`, `F=388`, `Q=7`) | `configs/dataset_config.yaml` |
| Thứ tự tiền xử lý | `raw (mV)` → `bandpass_butterworth (filtfilt)` → `segment_record` → `per-beat Z-score` | `scripts/build_dataset.py` |
| Bộ lọc offline (E0) | Butterworth bandpass `0.5–60.0 Hz`, `order = 4` (8-pole thực tế), `scipy.signal.filtfilt` (zero-phase) | `src/data/preprocessing.py` |
| Cửa sổ cắt beat | `260` mẫu: `before_r = 99` mẫu trước R, `after_r = 161` mẫu sau R (`signal[r_pos - 99 : r_pos + 161]`) | `src/data/segmentation.py` |
| Xử lý beat gần biên | Bỏ beat nếu `r_pos - before_r < 0` hoặc `r_pos + after_r > len(signal)` | `src/data/segmentation.py#L55-L57` |
| Lọc annotation | Bỏ mọi symbol không thuộc `AAMI_MAP` (rhythm markers, v.v.) | `src/data/segmentation.py#L48-L50` |
| Chuẩn hóa | Per-beat Z-score: `(window - mean(window)) / (std(window) + 1e-8)`, ép kiểu `float32` | `src/data/segmentation.py#L61-L66` |
| Quy tắc nhãn AAMI → Nhị phân | `N (0)`: `N, L, R, e, j`; `non-N (1)`: `S [A, a, J, S]`, `V [V, E]`, `F [F]`, `Q [/, f, Q]` (`y_binary = (y5 > 0)`) | `src/data/segmentation.py`, `src/data/binary_dataset.py` |
| Kiến trúc model M0 | `CNN1DBinaryDS(variant='B', num_classes=2)` (`M2-B-KD`), input `(B, 1, 260)`, output `(B, 2)` logits | `src/models/cnn1d_binary_ds.py` |
| Chọn ngưỡng quyết định | Quét `np.linspace(0.01, 0.99, 99)` trên `VAL`, chọn ngưỡng tối đa hóa Youden's J (`Recall + Specificity - 1`) trên `softmax(logits)[:, 1]` | `scripts/binary/eval_binary_from_5class.py`, `scripts/streaming/eval_host.py` |

---

## 2. Bảng Checkpoint M0 đã cố định (A2)

| Seed | PyTorch Checkpoint (`.pt`) | SHA256 (`.pt`) | Epoch | VAL Youden's J `th` | ONNX FP32 Ref (`.onnx`) | SHA256 (`.onnx`) |
|---:|---|---|---:|---:|---|---|
| `42` | `checkpoints/cnn1d_binary_dsB_kd_best_seed42.pt` | `165acc5430485d1afa0cc4ef3deeb0907e26da51c6a1e1fe4e4cfb4a661f6356` | 2 | `0.78` | `export/cnn1d_binary_dsB_kd_seed42_fp32.onnx` | `52e7a1eb71fe67c493d5716a316e5eb4b847451407216836512a56c57f99336d` |
| `43` | `checkpoints/cnn1d_binary_dsB_kd_best_seed43.pt` | `ac499fedd85cd0e18f91154451799b577cf5ab2df1811647562afce6357419a7` | 6 | `0.74` | `export/cnn1d_binary_dsB_kd_seed43_fp32.onnx` | `895cbe2c1d161ddab965663c3ac591c48bc8296a35962aaef1f550e1a42332e5` |
| `44` | `checkpoints/cnn1d_binary_dsB_kd_best_seed44.pt` | `df9d518ecf96605d3f8c86d44baaacd05281096fb87696489b04772978c7e138` | 1 | `0.52` | `export/cnn1d_binary_dsB_kd_seed44_fp32.onnx` | `8d97b363de014560135fe69ccf477d033bd636054f36b04523cd13d142ef4ba7` |

---

## 3. Tái hiện số Host & Biến thiên giữa các seed của M0 (A3 & A6)

Script: [eval_host.py](../../scripts/streaming/eval_host.py)  
Log đầy đủ: [m0_host_eval.json](m0_host_eval.json) và [m0_seed_std.csv](m0_seed_std.csv).  
**Trạng thái kiểm chứng với `host_eval_report.md`:** **PASS (14/14 chỉ số khớp, sai khác tối đa `5e-5` do làm tròn 4 chữ số thập phân).**

| Metric (TEST, `49,691` beats) | Seed 42 | Seed 43 | Seed 44 | Mean | Std (`ddof=0`) | Std (`ddof=1`) | Ngưỡng `2 × Std (ddof=0)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PR-AUC` | `0.6724` | `0.6977` | `0.6629` | **`0.6777`** | `0.0147` | `0.0180` | `0.0294` |
| `AUROC` | `0.9117` | `0.9128` | `0.8985` | **`0.9077`** | `0.0065` | `0.0079` | `0.0130` |
| `Recall non-N` | `86.15%` | `83.46%` | `82.19%` | **`83.93%`** | `1.65%` | `2.02%` | `3.30%` |
| `Specificity N` | `85.12%` | `87.97%` | `85.34%` | **`86.14%`** | `1.30%` | `1.59%` | `2.59%` |
| `Subclass S Recall` (`1,837`) | `77.35%` | `70.06%` | `70.60%` | **`72.67%`** | `3.32%` | `4.06%` | `6.64%` |
| `Subclass V Recall` (`3,220`) | `94.01%` | `94.16%` | `92.02%` | **`93.40%`** | `0.98%` | `1.19%` | `1.95%` |
| `Subclass F Recall` (`388`) | `62.89%` | `57.99%` | `55.41%` | **`58.76%`** | `3.10%` | `3.80%` | `6.20%` |
| `Subclass Q Recall` (`7`) | `71.43%` | `85.71%` | `85.71%` | **`80.95%`** | `6.73%` | `8.25%` | `13.47%` |

*(Ghi chú: `host_eval_report.md` dùng `ddof=0` cho 3-seed std. Cột `2 × Std (ddof=0)` là cơ sở ngưỡng "khác biệt có ý nghĩa" ở Mục 3.2 của plan.)*

---

## 4. Tóm tắt kiểm tra dữ liệu thô MIT-BIH (A4)

Chi tiết 44 record nằm ở [data_sanity.csv](data_sanity.csv) (sinh bởi [check_raw_data.py](../../scripts/streaming/check_raw_data.py)).

- **Số record kiểm tra:** 44 (18 train, 4 val, 22 test), tất cả đều `fs = 360 Hz`, `n_samples = 650,000` (~1805.56 s), đơn vị `mV`, `adc_gain = 200.0`, `adc_res = 11`, `adc_zero = 1024`, `baseline = 1024`.
- **NaN / Inf:** `0` mẫu trên toàn bộ 44 record.
- **Lệch tên lead ở kênh 0:** 1 record là `114` (`train`) có `sig_name[0] = 'V5'` (thay vì `'MLII'`). Giữ nguyên `channel_index = 0` trong toàn bộ thí nghiệm M0/M1 để nhất quán với dataset đã huấn luyện M0.
- **Bão hòa ADC (chạm biên `[0, 2047]`):** 1 record là `116` (`train`) có `928` mẫu bão hòa (`0.1428%`). 43 record còn lại `0%`.
- **Offset DC trung bình (`dc_mean_mv`):** `[-0.9363, -0.1054] mV` — mọi record đều có offset DC âm đáng kể, xác nhận sự cần thiết của khởi tạo trạng thái `sosfilt_zi * x[0]` ở bộ lọc causal (P1) để giảm xung quá độ đầu record.
- **Biên độ p1–p99 (`p1_p99_span_mv`):** `[0.9100, 4.3550] mV`.
