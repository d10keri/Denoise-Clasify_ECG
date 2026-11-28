# Báo cáo tình trạng dự án và hướng tìm research gap

**Ngày:** 28/11/2026  
**Phạm vi:** Dự án ECG hiện có và ý tưởng chuyển từ mô hình chạy offline sang pipeline tiền xử lý, phân loại trên ESP32-S3.  
**Mục đích:** Tóm tắt những gì đã làm, bằng chứng còn thiếu, và một quy trình tìm hướng nghiên cứu dựa trên trao đổi với thầy. Báo cáo này chưa khẳng định một research gap đã được xác nhận qua khảo sát tài liệu.

## 1. Tóm tắt tình hình

Dự án đã có pipeline dữ liệu ECG, mô hình phân loại CNN 1D, đánh giá trên máy tính, lượng tử hóa sang định dạng ESP-DL và firmware kiểm tra suy luận trên ESP32-S3. Kết quả hiện tại cho thấy mô hình có thể được đưa vào firmware và chạy trên QEMU với các vector đã xử lý trước.

Điểm còn thiếu là bằng chứng cho hệ thống chạy đầu-cuối trên tín hiệu ECG thô: lấy mẫu → lọc nhân quả → tìm đỉnh R → cắt và chuẩn hóa nhịp → phân loại. Dữ liệu dùng để huấn luyện được lọc offline bằng `filtfilt` và cắt theo annotation R của bộ dữ liệu; firmware hiện nhận các vector đã chuẩn bị sẵn. Vì vậy, kết quả hiện có chưa cho biết độ chính xác, độ trễ, RAM và năng lượng của toàn pipeline trên board thật.

Hướng gần nhất với tài sản và thiết bị sẵn có là khảo sát **độ tin cậy và chi phí triển khai của pipeline ECG thời gian thực trên ESP32-S3**, bắt đầu bằng phát lại dữ liệu MIT-BIH trên board. Đây mới là hướng giả thuyết cần kiểm chứng, không phải kết luận rằng literature chưa giải quyết vấn đề.

## 2. Những gì đã có bằng chứng trong repository

| Hạng mục | Tình trạng quan sát được | Ý nghĩa và giới hạn |
|---|---|---|
| Dataset phân loại | Cấu hình MIT-BIH, lead MLII, 360 Hz; tín hiệu được lọc, cắt nhịp và Z-score theo từng beat. Cửa sổ hiện tại là 260 mẫu, gồm 99 mẫu trước và 161 mẫu sau R. | Có baseline dữ liệu và nhãn để đối chiếu. Đây là pipeline offline, không phải luồng ADC. Xem [dataset_config.yaml](../configs/dataset_config.yaml), [preprocessing.py](../src/data/preprocessing.py), [segmentation.py](../src/data/segmentation.py). |
| Mô hình | `M2-B-KD` là CNN1D nhị phân, đầu vào `(1, 1, 260)`, đầu ra 2 logit: N và non-N. Nhãn S/V/F/Q được gộp vào non-N trong wrapper nhị phân. | Kết quả của mô hình này không phải kết quả phân loại 5 lớp. Xem [binary_dataset.py](../src/data/binary_dataset.py), [cnn1d_binary_ds.py](../src/models/cnn1d_binary_ds.py). |
| Đánh giá trên host | Báo cáo 3 seed ghi nhận PR-AUC TEST `0.6777 ± 0.0147`, AUROC `0.9077 ± 0.0065`, Recall non-N `83.93% ± 1.65%`, Specificity N `86.15% ± 1.30%`. Recall từng lớp gốc được thống kê sau khi gộp nhãn: S `72.67% ± 3.32%`, F `58.76% ± 3.10%`. | Đây là số liệu host trên dữ liệu đã xử lý và với mục tiêu nhị phân; chưa phản ánh sai số của bộ lọc causal, detector R hoặc ADC. Xem [host_eval_report.md](../esp32s3/results/host_eval_report.md). |
| Lượng tử hóa và firmware | Có các model `.espdl`, mã firmware đa chế độ và báo cáo build. Smoke test QEMU F0 đã chạy 4/4 model mẫu. | Chứng minh một phần khả năng tương thích runtime, không thay cho phép đo trên chip thật. Xem [qemu_smoke.md](../esp32s3/results/qemu_smoke.md), [main.cpp](../esp32s3/ecg_qemu/main/main.cpp). |
| Test vector trên firmware | Firmware dùng 50 vector, mỗi vector 260 mẫu, đã tiền xử lý sẵn; có so logit/đầu ra lượng tử. | Chưa chạy dữ liệu waveform dài qua tiền xử lý streaming. Workspace ghi nhận chưa có log hoàn chỉnh cho vòng F 50 vector × 5 chế độ; thời gian QEMU không đại diện thời gian silicon. Xem [test_vectors.h](../esp32s3/ecg_qemu/main/test_vectors.h) và [learning guide](../esp32s3/results/learning_guide_esp32s3_ecg.md). |
| Denoising/noise | Có code tạo và nạp cặp ECG sạch/nhiễu NSTDB (`bw`, `ma`, `em`) cho bài toán khử nhiễu; `src/models/denoise_net.py` hiện rỗng. | Có nền tảng dữ liệu, nhưng chưa có bằng chứng một denoiser đã được train và nối vào classifier. Classifier hiện có augmentation Gaussian nhẹ, không đồng nghĩa đã được train trên NSTDB. |

## 3. Các vấn đề đang cản trở thử nghiệm preprocessing trên board

### 3.1. Khoảng cách giữa lọc offline và lọc streaming

`src/data/preprocessing.py` dùng Butterworth bandpass 0,5–60 Hz với `filtfilt`, tức xử lý tiến-lùi trên toàn bản ghi. Firmware streaming chỉ có thể dùng mẫu hiện tại và trạng thái/mẫu trước đó. Chưa chọn và kiểm chứng bộ lọc causal tương đương, cũng chưa định lượng bộ lọc mới làm đổi hình thái sóng và kết quả classifier ra sao.

Ngoài ra, dải 0,5–60 Hz không tự loại được mọi nhiễu. Nhiễu 50 Hz nằm trong dải thông; nhiễu cơ hoặc chuyển động điện cực có thể chồng phổ với ECG. Do đó cần đánh giá bằng tín hiệu nhiễu, không chỉ dựa trên tên bandpass.

### 3.2. Chưa có bộ dò đỉnh R trong firmware

Dataset được cắt theo annotation R chuẩn. Trong hoạt động thật, detector phải tìm R từ tín hiệu đã lọc và có thể lệch hoặc phát hiện nhầm. Sai số này làm dịch cửa sổ 260 mẫu và có thể ảnh hưởng kết quả phân loại. Hiện chưa có phép đo sensitivity, PPV và sai số định vị R trên board.

### 3.3. Chuẩn hóa theo nhịp và độ trễ quan sát

Z-score hiện tính trên cả cửa sổ beat. Với 161 mẫu phía sau R ở 360 Hz, hệ thống phải thu thêm khoảng `161 / 360 = 0,447 giây` dữ liệu sau R trước khi có cửa sổ hoàn chỉnh. Đây là thời gian chờ dữ liệu, khác với thời gian CPU chạy mô hình. Ở 200 BPM, một chu kỳ chỉ khoảng 0,300 giây; cửa sổ hiện tại có thể khiến quyết định về một beat xuất hiện sau beat kế tiếp.

Vì vậy cần ghi riêng thời gian chờ đủ cửa sổ, thời gian tính toán và tổng thời gian từ sự kiện R đến kết quả. Không nên chỉ báo cáo latency của CNN.

### 3.4. Chưa xác định phép thử đầu-cuối và đường vào dữ liệu

Chưa có firmware phát lại waveform MIT-BIH theo thời gian 360 Hz qua cùng giao diện mà sau này ADC sẽ dùng. Chưa xác nhận tần số lấy mẫu, lead, biên độ/offset và bão hòa của đường ADC so với đầu vào huấn luyện. Nếu bắt đầu ngay bằng sensor + ADC, lỗi cảm biến và lỗi preprocessing sẽ bị trộn lẫn, khó biết nguyên nhân.

### 3.5. Chưa có số đo hiệu năng hệ thống trên board

Chưa có số đo thực trên silicon cho cả filter + detector + chuẩn hóa + classifier. Chưa đo peak internal SRAM cho pipeline đầy đủ và chưa đo dòng/điện năng theo từng beat. Các dự báo MACC, RAM tĩnh hoặc thời gian QEMU không thay thế các phép đo này.

## 4. Hướng thử nghiệm gần nhất, phạm vi nhỏ

### Bộ dữ liệu

1. **MIT-BIH Arrhythmia Database:** dùng trước để phát lại ECG ở 360 Hz và tận dụng annotation R/nhãn nhịp làm ground truth. Giữ nguyên các split train/validation/test hiện tại; dùng validation để chọn cấu hình, chỉ dùng test cho đánh giá cuối.
2. **NSTDB:** thêm ở vòng sau để stress-test nhiễu. Bắt đầu với một loại nhiễu và một mức SNR; sau khi pipeline hoạt động mới mở rộng sang `bw`, `ma`, `em` và nhiều mức SNR.

Để cô lập lỗi thuật toán trước khi nối analog sensor, có thể phát lại một đoạn MIT-BIH số vào firmware theo nhịp lấy mẫu. Không cần nạp cả bản ghi dài vào SRAM; phát theo khối từ host/UART hoặc nguồn lưu trữ phù hợp. Sau khi phép thử số ổn định mới đưa tín hiệu analog/ADC vào.

### Hai chế độ cần phân biệt

- **Chế độ annotation R:** dùng R chuẩn của MIT-BIH để kiểm tra bộ lọc, cắt cửa sổ, chuẩn hóa và classifier. Chế độ này cô lập preprocessing, nhưng không đánh giá detector R.
- **Chế độ detector R:** dùng R do firmware tự tìm để đánh giá pipeline đầu-cuối. So vị trí R với annotation và đánh giá nhãn beat theo cùng protocol.

### Chỉ số cần ghi

| Phần đo | Chỉ số tối thiểu |
|---|---|
| Detector R | Sensitivity, PPV, sai số vị trí (mẫu/ms), số phát hiện giả/bỏ sót |
| Classifier hiện tại | Recall non-N, Specificity N, PR-AUC và confusion matrix; ghi rõ đây là nhị phân N/non-N |
| Realtime | Thời gian chờ dữ liệu sau R; thời gian filter/detector/classifier; tổng trễ; median, p95 và max trên board thật |
| Bộ nhớ | Peak internal SRAM khi toàn pipeline chạy, không chỉ model arena |
| Năng lượng | Dòng/điện năng của pipeline trên board với điều kiện chạy cố định; tách baseline idle nếu thiết bị đo cho phép |
| Độ bền nhiễu | Các chỉ số phân loại và detector theo từng noise type/SNR, so trên cùng record/beat với baseline sạch |

## 5. Cách tiến từ vấn đề kỹ thuật tới research gap

### Bước 1 — Chốt bối cảnh ứng dụng

Tạm đặt bối cảnh là: **phân loại ECG trên ESP32-S3 với preprocessing chạy nhân quả, detector R tự động và giới hạn độ trễ/tài nguyên**. Chưa thêm distributed inference, nhiều node hoặc packet loss vào cùng vòng đầu vì source hiện chưa có topology mạng hay nhiều node để đo.

Áp dụng các góc nhìn thầy đã nêu vào dự án hiện tại:

| Góc nhìn | Tình trạng hiện tại | Câu hỏi cần làm rõ |
|---|---|---|
| Dữ liệu | MIT-BIH để train/test; có pipeline dữ liệu nhiễu NSTDB | Kết quả thay đổi thế nào trên nhiễu được định lượng? |
| Nhiệm vụ | M2-B-KD phân loại nhị phân N/non-N | Mục tiêu trước mắt là phát hiện bất thường hay phân loại đủ 5 lớp? |
| Cảm biến | Dataset là lead MLII; đường analog/ADC của board chưa được đánh giá trong pipeline | Tín hiệu cảm biến và tần số lấy mẫu có tương thích đầu vào huấn luyện không? |
| Thiết bị | Có một ESP32-S3 để đo thực | Pipeline có đáp ứng RAM, latency và năng lượng trên board này không? |
| Mạng/topology | Chưa có nhiều node hoặc đường truyền dữ liệu trong source hiện tại | Chưa đưa trục này vào nghiên cứu vòng đầu; chỉ mở lại nếu đổi câu hỏi nghiên cứu sang hệ phân tán. |
| Ràng buộc triển khai | Chưa đo cho pipeline đầy đủ | Mức trễ, RAM và năng lượng nào được xem là chấp nhận được trong ứng dụng đích? |
| Cách đánh giá | Có host evaluation và vector suy luận; chưa có replay waveform streaming trên board | Cần baseline và protocol nào để so offline với streaming công bằng? |

### Bước 2 — Viết ma trận biến thể nhỏ

Chỉ thay một yếu tố mỗi lần để biết kết quả thay đổi vì đâu:

| Trục | Baseline | Biến thể thử trước |
|---|---|---|
| Lọc | Offline `filtfilt` làm tham chiếu trên PC | Một bộ lọc causal có trạng thái chạy cùng tần số lấy mẫu |
| Vị trí R | Annotation của dataset | Detector R trên firmware |
| Tín hiệu | ECG sạch MIT-BIH | Một loại nhiễu NSTDB ở một SNR |
| Thiết bị | Host/Python | ESP32-S3 thật |

Không cần chạy mọi tổ hợp ngay. Bắt đầu từ cặp so sánh giúp trả lời câu hỏi hiện tại: **đổi từ preprocessing offline sang streaming làm giảm chất lượng và tăng chi phí hệ thống bao nhiêu?**

### Bước 3 — Lập bảng khảo sát paper để kiểm tra gap

Tìm theo nhóm từ khóa liên quan ECG/TinyML/MCU, causal ECG filtering, real-time R-peak detection, embedded ECG classification, noise robustness, energy/latency evaluation. Với từng paper, ghi: nhiệm vụ, dataset/noise, preprocessing, detector R, model, chip, cách đo latency/RAM/energy, metric lâm sàng, giới hạn tác giả nêu và mã/dữ liệu công khai. Các phát biểu về “chưa được giải quyết” chỉ đưa vào báo cáo sau khi kiểm tra paper gốc, phụ lục và nếu có thì repo/mã nguồn.

### Bước 4 — Viết gap như giả thuyết có thể bác bỏ

Mệnh đề làm việc ở cấp dự án có thể viết:

> “Pipeline hiện tại đạt kết quả trên các beat đã lọc và cắt offline, nhưng chưa xác định được mức ảnh hưởng của lọc nhân quả và sai số detector R đến chất lượng phân loại cũng như độ trễ, RAM và năng lượng trên ESP32-S3 khi chạy dữ liệu ECG liên tục.”

Đây là mô tả khoảng trống **trong bằng chứng của dự án**, chưa phải tuyên bố gap của lĩnh vực. Sau khảo sát tài liệu, cần thu hẹp hoặc sửa câu này dựa trên những gì paper trước đã đánh giá.

### Bước 5 — Chuyển thành câu hỏi nghiên cứu sau khi xác nhận literature

Một câu hỏi sơ bộ, đo được bằng thiết bị và dữ liệu sẵn có:

> “Khi thay preprocessing offline bằng pipeline nhân quả có detector R trên ESP32-S3, độ nhạy phân loại và các chi phí latency, peak SRAM, năng lượng thay đổi thế nào trên MIT-BIH; mức thay đổi ra sao khi thêm nhiễu NSTDB?”

Câu hỏi này cần được sửa sau khi xác định baseline tốt nhất từ literature. Contribution chưa cần tuyên bố lúc này; nó có thể nằm ở pipeline, benchmark board thật, protocol đánh giá hoặc phương pháp nếu kết quả và đối chiếu tài liệu chứng minh được.

## 6. Kết luận và đề nghị cho buổi lab

Hiện dự án đã tiến xa ở huấn luyện, đánh giá host, lượng tử hóa và firmware suy luận. Điểm chưa được giải quyết là **đường đi từ waveform thô tới beat đầu vào của model trên board thật**. Kết quả host/QEMU hữu ích làm mốc kỹ thuật, nhưng chưa trả lời được câu hỏi về preprocessing streaming, nhiễu thực tế và chi phí toàn hệ thống.

Ở buổi lab, nên xin phản biện về ba quyết định trước khi mở rộng: (1) bối cảnh ứng dụng và tiêu chí thời gian thực cần nhắm tới; (2) baseline lọc và R-detector công bằng để so sánh; (3) protocol phát lại MIT-BIH/NSTDB và cách đo latency, RAM, năng lượng trên ESP32-S3. Chốt được ba điểm này sẽ tạo vòng thử nghiệm nhỏ có thể giải thích kết quả, thay vì thêm nhiều kỹ thuật cùng lúc.
