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

## 7. Đề xuất xử lý ba vấn đề đầu tiên

### Nguyên tắc chung

Không thay bộ lọc, detector R, cửa sổ và chuẩn hóa cùng lúc. Mỗi vòng chỉ thêm một thay đổi; giữ nguyên record/split, model và điều kiện chạy để nếu metric đổi thì truy được nguyên nhân.

### Vấn đề 1 — Chuyển từ `filtfilt` sang lọc causal

1. Giữ `filtfilt` hiện tại làm **mốc offline**; không xóa baseline.
2. Tạo một phiên bản causal Butterworth dạng second-order sections (SOS) với cùng sampling rate và cutoff ban đầu. Xử lý theo block nhưng truyền tiếp trạng thái cuối bộ lọc sang block sau; không reset trạng thái ở ranh giới block. `scipy.signal.sosfilt` hỗ trợ đưa trạng thái đầu vào và nhận trạng thái cuối, phù hợp để làm tham chiếu streaming trên PC ([SciPy `sosfilt`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html)).
3. Chạy hai preprocessing trên cùng các record MIT-BIH. Trước hết đo độ lệch dạng sóng và dịch vị trí R; sau đó dùng **model cũ chưa retrain** để đo mức giảm do thay preprocessing. Chỉ sau phép đo đó mới huấn luyện lại model bằng tín hiệu đã xử lý causal nếu mức giảm đáng kể.
4. Kiểm tra đáp ứng lúc khởi động và thời gian ổn định của bộ lọc. Không tính những mẫu đầu chưa ổn định như dữ liệu bình thường. Chưa thêm notch 50 Hz vào vòng đầu; bandpass hiện tại giữ 50 Hz trong dải thông. Nếu cần notch, thêm như một thí nghiệm riêng để biết nó giúp gì và làm đổi ECG ra sao.
5. Khi chuyển sang C trên ESP32, so đầu ra C với Python `sosfilt` theo cùng luồng/block/state. Đây là kiểm tra tính đúng của bản port; không yêu cầu causal output phải giống `filtfilt`, vì hai chế độ không cùng pha.

**Kết quả cần có:** phiên bản lọc causal được cố định, phép so sánh waveform/R, metric classifier với model gốc và—nếu cần—metric sau khi train lại trên preprocessing causal.

### Vấn đề 2 — Thêm và đánh giá detector R

1. Dùng detector QRS kiểu **Pan–Tompkins** làm baseline thực dụng đầu tiên, thay vì tự thiết kế detector mới. Đây là thuật toán real-time dùng lọc, đạo hàm, bình phương, tích phân cửa sổ và ngưỡng thích nghi; cần triển khai/hiệu chỉnh cho tần số lấy mẫu 360 Hz của dự án ([Pan & Tompkins, 1985](https://pubmed.ncbi.nlm.nih.gov/3997178/)).
2. Đánh giá detector riêng trên record MIT-BIH chưa dùng để hiệu chỉnh. Annotation chỉ dùng làm ground truth, không đưa vào đầu vào firmware. Báo cáo sensitivity, PPV, phát hiện giả/bỏ sót và sai số định vị theo mẫu/ms; chọn tolerance ghép sự kiện trước khi xem kết quả.
3. Sau khi detector đạt mức dùng được, chạy hai nhánh phân loại trên cùng record: (a) cắt beat bằng annotation R để làm oracle baseline; (b) cắt beat bằng R do detector tìm. Chênh lệch metric giữa hai nhánh ước lượng phần ảnh hưởng của detector và jitter.
4. Đo jitter quanh vị trí R ở độ phân giải mẫu, không chỉ báo “đã tìm thấy QRS”. Model hiện được augment dịch tối đa ±3 mẫu khi train; so phân bố jitter thật với mức này. Nếu lệch lớn hơn, thử tăng augmentation hoặc căn lại cửa sổ rồi train/evaluate lại, mỗi thay đổi một vòng.

**Kết quả cần có:** chất lượng detector độc lập và mức thay đổi Recall/Specificity của classifier khi dùng R tự động thay cho annotation.

### Vấn đề 3 — Chốt cửa sổ và ngân sách độ trễ

1. **Vòng đầu giữ nguyên input 260 mẫu** để không đổi giao diện model. Đo rõ thời gian chờ đủ 161 mẫu sau R (`447 ms` tại 360 Hz), thời gian detector quyết định, thời gian inference và tổng độ trễ từ sự kiện R đến output. Ghi riêng thời điểm R xảy ra và thời điểm firmware phát hiện/xuất kết quả.
2. Trước khi tối ưu, chốt deadline ứng dụng. Nếu chấp nhận output trễ sau R khoảng 447 ms cộng thời gian xử lý, giữ cửa sổ cũ để có baseline trên board. Độ trễ này vẫn có thể khác với throughput: thiết bị có thể xử lý đều từng beat nhưng kết quả của một beat được phát muộn.
3. Nếu cần quyết định trong tối đa 300 ms ở 360 Hz, tổng ngân sách chỉ tương đương 108 mẫu. Cửa sổ hiện tại cần 161 mẫu tương lai nên không thể đạt deadline đó nếu giữ nguyên cách cắt. Khi ấy phải giảm phần mẫu sau R (thực tế dưới 108 mẫu vì detector và tính toán cũng cần thời gian), hoặc đổi sang cửa sổ chỉ dùng quá khứ; cả hai đều đổi phân phối đầu vào nên cần build dataset/preprocessing mới và **train lại** classifier.
4. Đánh giá ứng viên cửa sổ mới trên validation trước; chốt rồi mới dùng test một lần. So song song chất lượng phân loại và độ trễ đầu-cuối—không chọn cửa sổ chỉ vì chạy nhanh.

**Kết quả cần có:** một quyết định có số liệu: giữ cửa sổ 260 mẫu và chấp nhận độ trễ, hay đổi cửa sổ rồi huấn luyện lại để đạt deadline.

### Thứ tự thực hiện đề nghị

1. Python raw replay MIT-BIH: causal filter + annotation R; so với baseline `filtfilt`.
2. Causal filter trên ESP32-S3: phát lại cùng waveform ở 360 Hz và kiểm tra parity với Python.
3. Thêm detector R; đo riêng detector, rồi đo tác động của R tự động lên classifier.
4. Đo độ trễ với cửa sổ 260 mẫu; chỉ đổi cửa sổ nếu deadline ứng dụng yêu cầu.

Ở các bước này chưa cần triển khai denoiser hoặc thay kiến trúc CNN. Mục tiêu là tạo một baseline streaming có thể lặp lại và biết rõ chất lượng thay đổi do bộ lọc, detector hay cửa sổ.
