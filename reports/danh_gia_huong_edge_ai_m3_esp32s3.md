# Khả năng triển khai Edge AI cộng tác cho mô hình ECG M3 trên ESP32-S3

Ngày 04/12/2026 · Đối tượng đánh giá: bộ phân loại nhịp ECG nhị phân N/non-N, mốc `m3-hardware-baseline-v1`.

## 1. Đề xuất chọn hướng

**Ưu tiên nghiên cứu việc chọn nhịp cần một ý kiến thứ hai.** M3 đã xuất điểm phân loại cho từng nhịp. Có thể dùng ngay điểm này trên máy tính để kiểm tra hai câu hỏi. Những nhịp gần ngưỡng quyết định có thực sự chứa nhiều lỗi hơn không? Một mô hình có thêm thông tin sửa được bao nhiêu lỗi trong số đó, và làm sai thêm bao nhiêu nhịp vốn đã đúng? Chỉ câu hỏi thứ hai mới cho biết trao đổi dữ liệu giữa hai ESP32-S3 có đáng làm hay không.

Tài liệu *Định hướng nghiên cứu Edge AI trên ESP32-S3* ưu tiên âm thanh cộng tác và thị giác nhiều góc nhìn ở trang 2–5, rồi đề xuất Rust cho phần điều phối, NAS theo chi phí phần cứng và lộ trình một đến nhiều board ở trang 5–9. Với ECG, ý tưởng tương ứng là dùng một chuyển đạo để ra quyết định cục bộ, rồi hỏi mô hình có ngữ cảnh dài hơn hoặc có chuyển đạo thứ hai khi cần. Bài toán và dữ liệu gốc của dự án vẫn là phân loại nhịp MIT-BIH.

| Hướng | Mức khả thi cho M3 hiện tại | Phần phải bổ sung | Điều kiện để đầu tư tiếp |
|---|---|---|---|
| **Confidence-aware collaboration** | **Cao** cho việc nhận diện nhịp khó trên host. **Trung bình** cho việc cải thiện kết quả | Một nhánh đưa ra ý kiến thứ hai và chính sách chọn nhịp | Trên VAL, sửa nhiều lỗi quan trọng hơn số lỗi mới, với cùng ngân sách chuyển nhịp |
| **Networked MCU** | **Trung bình** cho hai ESP32-S3. Một board đủ đo mô hình cục bộ | Board B, giao thức yêu cầu–phản hồi, phương án khi mất gói | Hai board thật đạt lợi ích so với cả chạy cục bộ lẫn luôn gửi, trong ít nhất một điều kiện mạng đã định trước |
| **Firmware C/C++ → Rust** | **Khá cao** cho một mô-đun chính sách. **Trung bình** cho toàn bộ phần điều phối. **Thấp** cho viết lại cả ESP-DL | Toolchain Xtensa, giao diện C, phép đo tương đương với firmware gốc | Giữ được kết quả từng nhịp và đáp ứng ngân sách flash, RAM, độ trễ trên cùng chip |
| **Hardware-aware NAS** | **Trung bình** cho tìm kiếm nhỏ trên một board. **Thấp ở giai đoạn đầu** nếu tìm đồng thời kiến trúc, điểm chia mạng và chính sách | Vòng huấn luyện → xuất model → lượng tử → đo chip cho từng ứng viên | Tìm được đánh đổi tốt hơn M3 hoặc nhánh sớm thiết kế tay, sau khi tính cả thời gian chờ tín hiệu |

## 2. Mốc so sánh và giới hạn của phép đo

M3 seed 44 nhận ECG kênh 0 ở 360 Hz. Firmware lọc SOS nhân quả, phát hiện đỉnh R bằng Pan–Tompkins, chuẩn hóa cửa sổ 260 mẫu và tính ba đặc trưng khoảng RR từ các đỉnh đã thấy. CNN tích chập tách kênh xử lý dạng sóng bằng ESP-DL w8a16 (trọng số 8 bit, kích hoạt 16 bit). Đầu RR cộng phần đóng góp float32 vào hai logit. Ngưỡng non-N đã chọn trên VAL là 0,72. Đây là mô hình có một đầu ra quyết định sau cửa sổ đầy đủ. [Mốc M3](m3_freeze.md) · [Kiến trúc CNN và RR](../src/models/cnn1d_binary_ds_rr.py) · [Đầu phân loại trong firmware](../esp32s3/streaming/m3_rr_head.h)

| Bằng chứng hiện có | Giá trị dùng để đối chiếu | Ý nghĩa đối với hướng mới |
|---|---|---|
| Replay trên host, 21 record TEST sau khi loại 202 do cùng bệnh nhân với 201 trong TRAIN | 47.253 nhịp ghép khớp. AP = 0,78111. Recall non-N đầu-cuối 91,99%, specificity N 78,00%, precision đầu-cuối 34,69% | Mục tiêu chất lượng đáng thử là giảm nhãn non-N sai ở cùng mức recall. Báo thêm số nhãn sai/giờ vì số nhịp N lớn |
| Phân rã lỗi trên cùng tập | 9.235 nhịp N bị gán non-N, 57 phát hiện đỉnh giả bị gán non-N. Trong 5.365 nhịp non-N thật, classifier bỏ 346 và detector bỏ 84. Recall nhịp S đã ghép ngoài record 232 là 216/394 = 54,82% | Chính sách chạy sau detector chỉ có cơ hội xem các đỉnh đã phát. Cần tính cả 84 nhịp bị bỏ khi báo recall đầu-cuối |
| Replay silicon trước đợt đóng băng | 9.109 nhịp trên 4 record 100, 200, 222, 232. Nhãn khớp tham chiếu lượng tử 100%. Trung vị suy luận gồm đầu RR là 5,122 ms | Có đối chứng một board thật. Đợt đóng băng mới có tham chiếu host cho 21 record, còn thiếu phép đo silicon toàn tập và phép đo radio |
| Bộ nhớ và thời gian chờ | Model 47.088 byte. Ảnh firmware đóng băng 1.368.416 byte trên phân vùng 2 MiB. Heap nội bộ tối thiểu 155.852 byte ở lần chạy silicon cũ. Cửa sổ từ R−99 đến trước R+161, ngân sách chờ danh định khoảng 447 ms | Chờ tín hiệu chi phối thời điểm có nhãn. Cần đo lại heap khi bật Wi-Fi và đo từ R đến lúc nhận quyết định cuối, gồm cả gom block, truyền và chờ |

Số liệu host là đánh giá lại trên MIT-BIH đã dùng trong quá trình phát triển. Khoảng 885 nhãn non-N sai mỗi giờ ở mốc này là số **nhịp** bị gán sai, chưa qua gộp thành sự kiện cảnh báo. Trên silicon, giá trị L1 khoảng 454 ms trong báo cáo cũ được suy từ các thành phần thời gian. Công cụ replay mới có phép đo từ thời điểm R của luồng phát đến lúc host nhận nhãn. [Kết quả host theo record](../results/streaming/m3_freeze/host_reference.json) · [Số đo suy luận trên chip](../results/streaming/d_latency.csv) · [Log bộ nhớ](../results/streaming/d_ram.json) · [Phương pháp đo đã cập nhật](m3_freeze.md)

## 3. Confidence-aware collaboration — chọn nhịp nào để hỏi thêm?

**Phép thử với đúng checkpoint hiện tại.** Gọi `d = logit_nonN − logit_N` sau khi cộng RR. Firmware xuất nhãn non-N khi `d ≥ 0,94446161`, tương đương điểm softmax ≥ 0,72. Đại lượng đơn giản để xếp nhịp cần xem lại là `m = abs(d − 0,94446161)`. Giá trị nhỏ biểu thị quyết định gần đổi nhãn. Nó chưa cho biết xác suất quyết định sai. Quyết định gửi nhịp dùng một ngưỡng riêng cho `m`; ngưỡng nhãn của M3 vẫn là 0,72. Nếu chi phí bỏ nhịp non-N cao hơn, có thể thử hai bề rộng khác nhau ở hai phía của ranh giới và chọn trên VAL. [Quy tắc quyết định firmware](../esp32s3/streaming/m3_rr_head.h)

### Độ tin cậy có tập trung được lỗi trên VAL không?

Đã chạy lại bản w8a16 trên máy tính cho các record 203, 220, 223 và 230. Các chỉ số gộp trước khi xếp hạng khớp với tham chiếu VAL đóng băng. Trong 9.785 nhịp detector ghép được với nhãn thật, M3 phân loại sai 2.435 nhịp (24,9%), gồm 2.308 dương giả và 127 âm giả. Bảng dưới xếp các nhịp theo `m` tăng dần, rồi lấy lần lượt 10%, 20% và 30% đầu danh sách. [Hàm tái tạo logit từng record](../scripts/streaming/eval_frozen_m3.py) · [Tham chiếu VAL](../results/streaming/m3_freeze/host_reference.json)

| Tỷ lệ chọn | Số nhịp xem lại | N bị gán non-N | Non-N bị gán N | Tỷ lệ sai trong nhóm chọn | Phần tổng số lỗi nằm trong nhóm |
|---|---:|---:|---:|---:|---:|
| 10% | 978 | 341 | 40 | 39,0% | 15,6% |
| 20% | 1.957 | 622 | 67 | 35,2% | 28,3% |
| 30% | 2.936 | 832 | 81 | 31,1% | 37,5% |

Ở ngân sách xem lại 20%, chọn ngẫu nhiên có kỳ vọng gặp 487 lỗi (20% × 2.435). Chọn các nhịp gần ngưỡng gặp **689 lỗi**, trong đó có **67/127 âm giả**. Ngay cả một nút B lý tưởng cũng chỉ có thể sửa tối đa 689 lỗi trong nhóm đã chọn; với B thực, phải trừ số nhịp đúng bị B đổi thành sai. Phép tính này dùng nhãn để chấm các nhịp ghép được. Nó chưa bao gồm 32 nhịp non-N mà detector bỏ sót trên VAL. Khi vận hành, A phải áp dụng ngưỡng đã khóa cho **mọi đỉnh phát hiện**, kể cả đỉnh giả. Tỷ lệ gửi thực tế có thể khác 20% tùy record và chất lượng tín hiệu.

### Hai cách tạo ý kiến thứ hai

| Mục tiêu | Tổ chức hai nhánh | Đối chứng quyết định giá trị |
|---|---|---|
| Có nhãn sớm hơn | Huấn luyện nhánh A với 99 mẫu trước R và cửa sổ kết thúc trước R+90. Nhịp đủ tin cậy kết thúc ở A. Nhịp còn lại chờ M3 đầy đủ | Chạy chỉ nhánh sớm, chỉ M3 đầy đủ và hai nhánh thích nghi **trên cùng một board**. Chênh lệch chờ danh định là 71/360 ≈ 197 ms cho một nhịp thoát sớm. Detector, block và thời gian xử lý quyết định mức tiết kiệm thực. Nhánh sớm cần chuẩn hóa từ đúng phần tín hiệu đã có |
| Giảm nhãn sai ở nhịp khó | A chạy M3 đầy đủ. B dùng một mô hình đã học ngữ cảnh nhân quả dài hơn, hoặc dùng chuyển đạo thứ hai cùng bản ghi. A giữ nhãn cục bộ nếu B trả lời trễ | So A, B, luôn kết hợp và chỉ kết hợp ở nhịp được chọn. Đo cả số nhịp A sai/B sửa đúng và A đúng/B làm sai. Với hai chuyển đạo, chốt cách ghép đỉnh và quy tắc kết hợp trên VAL |

Lựa chọn thứ nhất phù hợp khi chỉ có một board. Lựa chọn thứ hai tận dụng được mạng nếu B có thông tin bổ sung hoặc mô hình hữu ích mà A khó chứa. Gửi cùng nhịp qua hai bản sao M3 cùng trọng số cho cùng một kết quả. Chia đồ thị M3 thuần túy giữa hai board là một đối chứng về chi phí truyền. Chạy M3 đầy đủ rồi mới dùng độ tin cậy cũng đã trả toàn bộ chi phí suy luận cục bộ.

## 4. Networked MCU — trao đổi gì giữa hai ESP32-S3?

Một cấu hình có thể kiểm chứng là host phát lại hai kênh MIT-BIH cùng trục mẫu vào A và B. A dùng kênh 0 như M3 hiện tại. B giữ bộ đệm kênh còn lại, nhận chỉ số R từ A rồi trả điểm của một mô hình được huấn luyện cho kênh B. Tên và thứ tự chuyển đạo thay đổi theo record, nên phải đọc tệp `.hea`, kiểm tra lệch thời gian giữa kênh và đánh giá theo bệnh nhân. Host đồng bộ luồng replay và ghi log. Yêu cầu và phản hồi suy luận đi qua radio giữa hai board. Nếu A là nguồn đỉnh duy nhất, B chỉ hỗ trợ phân loại các đỉnh A tìm được. [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) · [Giao thức UART hiện tại](../esp32s3/streaming/ecg_protocol.h)

| Dữ liệu ứng dụng mỗi lần gửi | Kích thước minh họa trước header và truyền lại | Khi nào có ích |
|---|---:|---|
| Hai logit float32 | 8 byte | Kết hợp hai dự đoán khi mỗi nút đã quan sát nhịp. Thêm mã phiên, số thứ tự, chỉ số R để ghép đúng phản hồi |
| Cửa sổ A đã chuẩn hóa và ba RR float32 | (260 + 3) × 4 = 1.052 byte | B chạy mô hình khác trên cùng đầu vào. Phải cộng chi phí truyền cả cửa sổ nếu B chưa có dữ liệu |
| Đặc trưng sau global pooling của M3-B | 128 × 2 = 256 byte nếu xuất dưới dạng int16, chưa tính RR | Là ứng viên để thử mô hình kết hợp. Cần xuất lại đồ thị, quy định hệ số lượng tử và kiểm tra giá trị qua điểm chia |
| Đặc trưng ngay sau stem và pooling | 32 × 130 × 2 = 8.320 byte nếu đóng gói int16 dày | Ví dụ điểm chia sớm tốn nhiều byte hơn gửi cả cửa sổ. Cần tính số mảnh và thời gian ghép lại |

Các kích thước trên tính từ tensor logic của kiến trúc. Bản ESP-DL đóng băng chỉ xuất hai logit nhánh dạng sóng. ESP-NOW trong ESP-IDF 5.5.2 cho phép tối đa 250 byte dữ liệu ở v1 và 1.470 byte ở v2. Ngay cả embedding 256 byte đã vượt giới hạn v1. Ở v2, cửa sổ 1.052 byte có thể nằm trong một gói nếu header ứng dụng vừa phần còn lại. Phép đo phải ghi số byte thực gửi theo cả hai chiều, gồm cả gửi lại. [Cấu hình B](../src/models/cnn1d_binary_ds.py) · [Đồ thị xuất cho ESP-DL](../scripts/streaming/export_m3_onnx.py) · [ESP-NOW cho ESP-IDF 5.5.2](https://docs.espressif.com/projects/esp-idf/en/v5.5.2/esp32s3/api-reference/network/esp_now.html)

Đặt hạn phản hồi tại A. A dùng cùng đồng hồ để đo từ phát yêu cầu đến nhận kết quả và ghi nhãn cuối đúng một lần cho mỗi nhịp. Thử mất gói, gói trùng, phản hồi muộn và hàng đợi đầy. Khi so chính sách, dùng cùng đoạn ECG ở mạng tốt và mạng suy giảm. Đối chứng gồm xử lý cục bộ, luôn hỏi B, gửi ngẫu nhiên cùng tỷ lệ, gửi theo độ tin cậy, rồi gửi theo cả độ tin cậy và trạng thái mạng gần nhất. Ghi tỷ lệ hỏi B, số lần quay về nhãn A, số byte/nhịp, RSSI, tỷ lệ mất gói, p50/p95/p99 từ R đến nhãn cuối. Nếu đo năng lượng, đo cả A và B trong cùng thời lượng, tính cả lúc B chờ. Nghiên cứu trên ESP32-S3 đã đo chi phí điểm chia và giao thức cho các mạng ảnh; ECG cần đối chứng riêng với mốc suy luận 5,122 ms. [Nghiên cứu thực nghiệm về điểm chia trên ESP32-S3](https://arxiv.org/abs/2507.16594)

## 5. Firmware C/C++ → Rust — phạm vi chuyển đổi hợp lý

1. **Bắt đầu với quyết định chuyển nhịp.** Viết một mô-đun Rust nhận logit, trạng thái kết nối và hạn phản hồi, trả hành động xử lý cục bộ hoặc hỏi B. Firmware C++ gọi thư viện Rust qua giao diện C (FFI). Đây là bước nhỏ nhất để kiểm tra toolchain Xtensa, liên kết với bản ESP-IDF 5.5.2 đang dùng và đo chi phí gọi qua FFI. [Toolchain espup](https://github.com/esp-rs/espup) · [Phiên bản phụ thuộc của firmware](../esp32s3/ecg_streaming/dependencies.lock)
2. **Mở rộng sang hàng đợi và giao thức** sau khi bước đầu khớp kết quả. Rust có thể quản lý ID nhịp, timeout, bộ đệm và thống kê. Đóng gói lời gọi mô hình C++ sau giao diện C với con trỏ, chiều dài và quyền sở hữu bộ đệm rõ ràng. SOS, detector, windower, RR và kernel ESP-DL hiện có cung cấp đối chứng từng công đoạn. Nếu chuyển một khối tiền xử lý sang Rust, kiểm tra riêng reset, trạng thái qua biên block và vị trí R. [Firmware streaming](../esp32s3/ecg_streaming/main/main.cpp) · [Kiểm tra tương đương pipeline](../esp32s3/streaming/test_c_pipeline_parity.c)
3. **Định lượng phần thay đổi.** Dùng cùng board, clock 240 MHz, cấu hình bộ nhớ, mức tối ưu tương đương, model binary, kernel, luồng UART và kích thước block. So lần lượt chi phí phần điều phối, tiền/hậu xử lý nếu đã chuyển, rồi toàn firmware. Dùng mốc của dự án: vị trí R trùng, sai số RR < 0,0001, khớp nhãn PPQ ≥ 99,9%, sai số logit tối đa < 0,05 và không rơi mẫu/nhịp. Đo thêm flash, heap tối thiểu, stack và p95 khi có tải mạng. Viết lại cả runtime ESP-DL có chi phí cao và làm thay đổi đồng thời kernel lẫn ngôn ngữ. [Quy trình benchmark M3](m3_freeze.md)

## 6. NAS — tìm kiến trúc nào đáng đưa xuống board?

M3 đã có họ backbone A/B/C, đường xuất ONNX, lượng tử ESP-PPQ và replay. Điểm nghẽn là exporter hiện khởi tạo biến thể B, seed 44 và đầu vào 260 mẫu. Muốn tìm kiến trúc phải tham số hóa chiều kênh của đầu phân loại, chiều thời gian sau pooling, kích thước cửa sổ và tài sản xuất của từng ứng viên. Mỗi ứng viên cần checkpoint riêng, calibration lượng tử từ TRAIN, kiểm tra toán tử ESP-DL và so nhãn/logit với tham chiếu của chính nó. [Các biến thể CNN](../src/models/cnn1d_binary_ds.py) · [Đường xuất M3](../scripts/streaming/export_m3_onnx.py) · [Biên bản chọn cấu hình lượng tử trên VAL](../results/streaming/quant_candidates/selection_val.json)

**Thử nghiệm nhỏ đề xuất** gồm sáu ứng viên từ ba backbone A/B/C và hai độ dài hậu R là 90/161 mẫu. Giữ đặc trưng RR, bộ lọc, detector và w8a16 để đọc được tác động của từng thay đổi. Dùng cùng ngân sách huấn luyện và các seed đối chiếu. Đo trên một ESP32-S3 thời gian suy luận p95, thời gian R→nhãn, flash và bộ nhớ cực đại. Chọn trên VAL các cấu hình mà cải thiện thêm một chỉ tiêu sẽ làm xấu chỉ tiêu khác (biên Pareto), ưu tiên recall non-N, số nhãn non-N sai/giờ và độ trễ. So cấu hình chọn theo chất lượng đơn thuần, theo số phép nhân–cộng và theo chi phí đo thật. MONAS cung cấp tiền lệ về tìm kiếm có xét chi phí MCU. Giá trị cụ thể của sáu ứng viên ECG phải do thí nghiệm xác định. [MONAS](https://arxiv.org/abs/2408.15034)

Nếu chỉ thay backbone mà giữ đủ cửa sổ 260 mẫu, ngay cả loại bỏ toàn bộ 5,122 ms suy luận cũng chỉ tiết kiệm khoảng 5 ms trên đường xử lý tuần tự của một nhịp điển hình. Vì vậy kích thước cửa sổ đáng đưa vào tìm kiếm khi mục tiêu là có nhãn sớm. Nếu mục tiêu là tiết kiệm RAM để bật radio, backbone hẹp vẫn đáng thử riêng. Chỉ thêm điểm chia, byte truyền và năng lượng hai nút vào hàm mục tiêu sau khi có cấu hình cộng tác hữu ích trên board thật.

## 7. Lộ trình và tiêu chí chuyển giai đoạn

| Giai đoạn | Sản phẩm cần thu được | Căn cứ ra quyết định |
|---|---|---|
| **Host, M3 đóng băng** | Đã có bảng tập trung lỗi trên 4 record VAL ở mục 3. Tiếp theo, kiểm tra từng record và áp ngưỡng cố định lên toàn bộ đỉnh phát hiện | Nếu nhóm gần ngưỡng bỏ qua nhiều lỗi quan trọng, thử thêm đặc trưng chất lượng tín hiệu hoặc RR. Chỉ thêm bộ điều khiển học được khi quy tắc đơn giản có hạn chế đã đo |
| **Host, thêm một nhánh** | Chọn một mục tiêu ở mục 3. Đo mức tốt nhất giả định nếu luôn chọn đúng nhánh trên từng nhịp, rồi đo chính sách thực tế. Thêm đối chứng M3 chỉ thay ngưỡng nhãn trên VAL | Chốt trước mục tiêu, ví dụ giảm nhãn non-N sai/giờ ở recall đầu-cuối ít nhất bằng M3 trên VAL và cùng ngân sách gửi. Nếu B hiếm khi sửa được A, ưu tiên nhánh một board |
| **Một board thật** | Replay M3 và ứng viên trên cùng block 36 và 360 mẫu. Ghi p50/p95 R→nhãn, tỷ lệ rơi nhịp, flash, heap. Chạy đối chiếu C/Rust nếu chọn nhánh firmware | Nếu lợi ích đã đạt khi cả hai nhánh chạy cục bộ, lấy kết quả đó làm đối chứng mạnh nhất trước khi thêm radio. Nếu giới hạn là tài nguyên mô hình, chuyển sang NAS nhỏ |
| **Hai board thật** | Cùng policy và dữ liệu, lặp phép đo theo điều kiện mạng, ghi đủ nhịp thành công, hết hạn và dùng nhãn dự phòng | Chỉ kết luận mạng có giá trị ở điều kiện mà chất lượng hoặc chi phí tốt hơn các đối chứng dưới cùng ràng buộc. Năng lượng cần thiết bị đo dòng và cùng ranh giới hệ thống |

Huấn luyện trên TRAIN. Chọn kiến trúc, ngưỡng và luật kết hợp trên VAL, kiểm tra độ ổn định khi lần lượt bỏ từng record VAL. Sau khi khóa cấu hình, chấm cùng 21 record TEST với quy ước warm-up, RR và ghép đỉnh của M3. Báo cả kết quả gộp và theo record, recall S ngoài 232, khoảng tin cậy của **chênh lệch** bằng lấy mẫu lại theo bệnh nhân và các lần đo mạng độc lập. Đánh giá nhiễu có thể bổ sung bằng cách trộn nhiễu theo mức SNR vào ECG thô trước detector rồi replay toàn chuỗi. Đây là bước kiểm tra xem độ tin cậy có còn phản ánh lỗi khi tín hiệu xấu đi. [Quy tắc chia dữ liệu và đánh giá](../configs/streaming/detector_split.yaml) · [Cách chấm từ tín hiệu thô](../scripts/streaming/eval_frozen_m3.py)

**Đề tài đề xuất khi có hai board:** *Phân loại nhịp ECG cộng tác theo độ tin cậy và trạng thái mạng trên hai ESP32-S3*. **Với một board:** *Phân loại nhịp ECG thích nghi theo thời gian quan sát trên ESP32-S3*. Cả hai cùng dùng M3 làm đối chứng. Rust là đóng góp triển khai có thể đo riêng. NAS trở thành hướng chính khi câu hỏi chuyển sang chọn kiến trúc tối ưu dưới giới hạn thời gian chờ, RAM hoặc năng lượng.
