# Kế hoạch cải thiện M3 qua đầu vào streaming và dữ liệu SVDB

**Trạng thái ngày 04/12/2026 — đề xuất, chưa triển khai.** Mục tiêu là giảm số nhịp N bị báo nhầm trong khi bắt được ít nhất cùng số nhịp S và duy trì khả năng phát hiện non-N tổng thể. M3 đưa ra hai nhãn N/non-N. Trong kế hoạch này, “bắt được S” nghĩa là một nhịp có chú thích gốc thuộc nhóm S được hệ thống gán non-N.

| Bước | Câu hỏi thực nghiệm | Sản phẩm để ra quyết định |
|---|---|---|
| 1. Kiểm tra đầu vào | Với đúng một nhịp và cùng trọng số M3, kết quả thay đổi bao nhiêu khi lấy vị trí R và khoảng RR từ bộ dò thực tế? | Bảng từng nhịp trên MIT-BIH VAL, bốn phép so có đối chứng, quyết định cách tạo dữ liệu train |
| 2. Bổ sung SVDB | Khi đã chốt cách tạo đầu vào, thêm các bản ghi từ nguồn thứ hai có giúp M3 phân loại tốt hơn trên người chưa gặp? | Danh mục nguồn và cách chia tập, hai lần huấn luyện đối chứng theo từng seed, báo cáo riêng MIT-BIH và SVDB |

**Điểm bắt đầu khi thực hiện:** lấy bản ghi validation 220, chọn một nhịp S và một nhịp N đã ghép đúng với detector. Với mỗi nhịp, vẽ hai vị trí R trên cùng tín hiệu, hai cửa sổ và khoảng cách đến nhịp trước. Sau khi giải thích được vì sao M3 nhận hai đầu vào giống hoặc khác nhau, mở rộng phép kiểm tra sang toàn bộ VAL. Bước này chỉ cần máy tính, dữ liệu MIT-BIH gốc và môi trường Conda `ecg`.

## Mốc đối chiếu và phạm vi dữ liệu

- Dùng bản đóng băng `m3-hardware-baseline-v1`, seed 44, waveform w8a16 và đầu RR float32. Khi thực hiện, đối chiếu hash bằng `python -B scripts/streaming/frozen_m3.py`. Ghi commit, manifest, seed, phiên bản môi trường và danh sách record vào thư mục riêng của lần thử. Các bảng, cache, đồ thị lượng tử và checkpoint thử nghiệm dùng đường dẫn mới theo mã lần chạy. [Manifest](../configs/streaming/m3_freeze.json) · [Mốc M3](../reports/m3_freeze.md)
- MIT-BIH có 18 record TRAIN và 4 record VAL gồm 203, 220, 223, 230. TEST chính có 21 record sau khi loại 202 vì cùng người với 201 trong TRAIN. Dùng TRAIN để tạo mẫu học, VAL để phân tích và chọn phương án. TEST dành cho lần chấm sau khi khóa thiết kế. Đây là tập MIT-BIH đã được sử dụng trong lịch sử dự án. [Cấu hình chia tập](../configs/streaming/detector_split.yaml) · [Hàm dựng danh sách TEST](../scripts/streaming/frozen_m3.py)
- Mốc VAL của bản w8a16 ở ngưỡng **0,72** có **9.785 nhịp ghép**, **87/169 S** được gán non-N, **2.308 N** bị gán non-N và **13 đỉnh dò thừa** bị gán non-N. Precision non-N đầu-cuối **28,98%**, recall non-N đầu-cuối **85,62%**, AP non-N trên nhịp ghép **0,60378**. Dùng chính các số đếm này để phát hiện lỗi tái tạo trước khi so phương án. [Kết quả gốc, mục pooled/val/w8a16](../results/streaming/m3_freeze/host_reference.json)

## Bước 1. Xác định ảnh hưởng của vị trí cắt và lịch sử RR

### 1.1. Dựng hai đầu vào cho cùng một nhịp

1. **Tái tạo luồng đang triển khai.** Đọc kênh 0 theo mV, 360 Hz từ đầu mỗi record. Chạy đúng SOS nhân quả, Pan–Tompkins, bộ cắt cửa sổ và bộ theo dõi RR của đường replay. Reset trạng thái khi đổi record. Tính cả ba đặc trưng RR theo thứ tự của **toàn bộ các nhịp được pipeline phát ra** trước khi ghép nhãn. Một đỉnh dò thừa hoặc thiếu có thể thay đổi RR của nhịp kế tiếp. [Đường streaming hiện có](../scripts/streaming/eval_e2_models.py) · [Quy ước RR](../src/streaming/rr_features.py)
2. **Dựng nhánh dùng chú thích.** Trên cùng tín hiệu đã lọc, cắt cửa sổ 260 mẫu tại tâm `R_chú_thích + 2`, từ tâm trừ 99 đến trước tâm cộng 161. Chuẩn hóa bằng cùng quy tắc với nhánh streaming. Dùng các chú thích nhịp hợp lệ theo thứ tự thời gian để tính RR. Áp dụng cùng quy ước khởi động như nhánh streaming, RR đầu tiên bằng ba số 0. Đối chiếu thêm vài mẫu với `processed_causal/val.npz` và cách trainer thực sự tính RR từ các nhịp lưu trong tệp. Ghi riêng sai khác do khởi động, nhịp sát biên hoặc làm tròn để tránh quy hết cho detector. [Mã tạo tập train](../scripts/streaming/build_causal_dataset.py) · [Mã train M3](../scripts/streaming/train_m3_causal_rr.py)
3. **Ghép một lần rồi dùng lại cùng danh sách cặp.** Dùng hàm ghép một-một của dự án, dung sai 54 mẫu quanh `R_chú_thích + 2`. Vùng chấm bỏ 1.335 mẫu đầu và 720 mẫu cuối. Giữ ba trạng thái riêng cho mỗi sự kiện: ghép được, detector bỏ sót, detector phát thừa. Ghép bằng ID record và chỉ số mẫu thực, kiểm tra mỗi mốc xuất hiện tối đa một lần. [Bộ ghép và quy tắc biên](../src/streaming/eval_matching.py)
4. **Lập bảng từng nhịp.** Các cột tối thiểu gồm record, nhãn gốc, nhóm AAMI, trạng thái ghép, R chú thích, R detector, sai lệch tâm tính bằng mẫu, ba RR của mỗi nhánh, điểm non-N và nhãn dự đoán của từng cấu hình bên dưới. Dùng giá trị trống cho dữ liệu không quan sát được. Chỉ truy xuất waveform chi tiết của những nhịp cần vẽ. Kịch bản phân tích mới nên gọi các hàm dùng chung với danh sách VAL tường minh. Điểm vào mặc định của `eval_e2_models.py` chấm TEST.

### 1.2. Tách tác động của hai thành phần

Chạy cùng bản M3 w8a16 với bốn tổ hợp trên **chính các cặp nhịp đã ghép**, cùng ngưỡng 0,72. Chữ A chỉ vị trí lấy từ chú thích (*annotation*), chữ D chỉ vị trí lấy từ bộ dò (*detector*).

| Cấu hình | Tâm cửa sổ | Chuỗi dùng tính RR | Phép so |
|---|---|---|---|
| AA | A | A | Tham chiếu khi biết vị trí nhịp từ chú thích |
| DA | D | A | DA so với AA đo tác động của việc dịch cửa sổ khi giữ RR theo chú thích |
| AD | A | D | AD so với AA đo tác động của lịch sử RR khi giữ tâm theo chú thích |
| DD | D | D | DD so với AA đo thay đổi tổng. So DD với DA và AD để xem hai thay đổi có tương tác |

**Kiểm tra trước khi diễn giải.** DD trên toàn luồng phải tái tạo số đếm của mốc VAL. Bốn hàng phải có cùng thứ tự và nhãn thật ở mọi cặp dùng để so. Với một cặp có cửa sổ và RR giống nhau, logit phải khớp trong dung sai số học của cùng bộ thực thi. Lưu cả danh sách ID lệch khi một phép kiểm tra thất bại. [Bộ chấm đóng băng](../scripts/streaming/eval_frozen_m3.py)

**Cách đọc kết quả.** Ở mỗi record, đếm S đúng→sai và sai→đúng, N đúng→sai và sai→đúng khi đi từ AA đến từng cấu hình. Báo cả tử số và mẫu số. Tổng hợp sai lệch vị trí R, sai lệch RR, AP non-N và số nhãn N báo nhầm. Xem một số ví dụ ở cả hai chiều đổi nhãn và một số lỗi tồn tại ngay ở AA. Các phép so AA/DA/AD chỉ mô tả nhịp ghép. Đối với DD, tính thêm precision và recall đầu-cuối trên toàn luồng, kể cả đỉnh phát thừa và nhịp bỏ sót.

### 1.3. Quyết định đầu vào dùng ở bước 2

| Kết quả trên VAL | Hành động trong lần thực hiện |
|---|---|
| Việc đổi tâm hoặc RR làm mất nhiều S hay tăng nhầm N, lặp lại ở các record có đủ nhịp, và các ví dụ cho thấy nguyên nhân tương ứng | Dựng **một ứng viên train bằng đầu vào detector** từ 18 record TRAIN. Tính RR trên luồng phát thực trước khi ghép. Lấy nhãn từ chú thích ghép được. Thống kê số S bị mất khi tạo tập và các đỉnh thừa không có nhãn. |
| AA và DD gần nhau, hoặc phần lớn lỗi xuất hiện ngay ở AA | Đi tiếp với dữ liệu train theo công thức hiện tại và đánh giá bằng DD. Ưu tiên kiểm tra giả thuyết thiếu đa dạng bằng SVDB. |
| Chênh lệch do warm-up, quy đổi chỉ số, một bản ghi đơn lẻ hoặc số S quá ít | Sửa phép so nếu sai quy ước. Nếu nguyên nhân là thiếu bằng chứng, kiểm tra độ ổn định bằng các nhóm người giữ riêng trong TRAIN trước khi chọn công thức mới. |

Nếu cần train ứng viên detector, so trên MIT-BIH trước khi thêm SVDB. Dùng cùng các nhịp TRAIN ghép được cho hai bản chú thích/detector để tách ảnh hưởng của đầu vào khỏi ảnh hưởng của việc mất mẫu. Báo thêm đối chiếu với bản train trên toàn bộ nhịp chú thích hiện tại. Chỉ mang công thức detector sang bước 2 khi bản train lại có lợi trên replay VAL theo tiêu chí cuối kế hoạch. Sản phẩm bước 1 gồm bảng từng nhịp, bảng bốn phép so, hình ví dụ và một quyết định có giải thích.

## Bước 2. Kiểm định SVDB rồi mới huấn luyện chung

### 2.1. Kiểm kê và chia tập trước khi cắt nhịp

1. **Lập danh mục nguồn.** Dùng SVDB 1.0.0 với 78 bản ghi Holter, mỗi bản khoảng 30 phút, hai kênh ở 128 Hz. Lưu phiên bản, DOI, giấy phép, hash, header, tên kênh, gain, đơn vị, chiều dài và tệp chú thích chuẩn của từng record. Nhãn SVDB được tạo bán tự động và có mức kiểm tra khác MIT-BIH. [Nguồn, DOI và giấy phép SVDB](https://physionet.org/content/svdb/1.0.0/) · [Mô tả tín hiệu và chú thích](https://archive.physionet.org/physiobank/database/html/about.htm)
2. **Kiểm tra nhãn dùng được.** Thống kê từng ký hiệu gốc và đối chiếu với bảng N/S/V/F/Q của repo. Tách chú thích chất lượng, nhịp điệu hoặc ký hiệu chưa có ánh xạ. Ghi lý do bỏ qua và số lượng. Tổng hợp số N/S/V/F/Q theo từng người hoặc record, tỷ lệ S đến từ bốn record nhiều nhất và số nguồn độc lập đóng góp S. Lấy mẫu kiểm tra trực quan theo ký hiệu, chuyển đạo và chất lượng ngay trong phần phát triển. [Bảng ánh xạ đang dùng](../src/data/segmentation.py)
3. **Khóa phân vùng.** Gom cùng người hoặc cùng phiên Holter vào một nhóm trước khi chia. Kiểm tra trùng file và đoạn sóng gần trùng trong SVDB và giữa SVDB với MIT-BIH, kể cả đoạn đã đổi tần số. Đưa nhóm nghi trùng với tập đánh giá ra khỏi TRAIN cho đến khi xác minh được. Nếu thiếu ID người, ghi rõ mức độc lập chỉ xác minh được theo bản ghi và các liên kết đã biết. Đề xuất dành khoảng 20% nhóm SVDB làm tập kiểm tra ngoài, điều chỉnh để đủ nhóm có S ở hai phần, ghi ID và khóa trước khi xem điểm M3. MIT-BIH VAL tiếp tục là tập chọn mô hình chính.

### 2.2. Đưa SVDB về cùng trục thời gian và cùng đầu vào M3

1. Chọn một kênh theo quy tắc định trước dựa trên metadata và mức tương thích với kênh MIT-BIH. Ghi rõ kênh thiếu tên, khác chuyển đạo hoặc sai đơn vị. Quy đổi về mV từ header. Dùng cùng quy tắc kênh khi đánh giá.
2. Đổi tần số **cả record** từ 128 lên 360 Hz bằng bộ đổi tần số có lọc nội suy, tỷ số **45/16**. Quy đổi từng chú thích gốc `k` về `round(k × 45/16)`, ghi quy tắc làm tròn và độ trễ bộ lọc nếu có. Kiểm tra đầu, giữa và cuối record, tính đơn điệu, thời lượng và sai lệch thời điểm do làm tròn tối đa nửa mẫu ở 360 Hz sau khi căn chỉnh. Ví dụ 128 mẫu đầu vào ứng với 360 mẫu đầu ra và cùng một giây. Việc nội suy giữ trục thời gian, băng thông hữu ích vẫn do tín hiệu gốc quyết định. Nếu dùng bộ đổi tần số ngoại tuyến có nhìn trước, ghi rõ phần đó trong báo cáo, nhất là khi diễn giải độ trễ.
3. Sau đổi tần số, dùng lọc SOS, cửa sổ 260 mẫu, chuẩn hóa và RR như công thức đã chốt ở bước 1. Tính RR trong từng record sau reset. Chỉ áp dụng offset 2 mẫu của pipeline M3 **một lần** ở hệ 360 Hz. Đo phân bố sai lệch R theo nguồn để kiểm tra tính phù hợp của offset, dùng quy tắc ghép đã khóa khi đánh giá. Khi ghép dữ liệu phục vụ train, dùng khóa `(nguồn, record, vị_trí_R)` cho từng nhịp.
4. Kiểm tra tỷ lệ mất nhịp theo lớp và record, lỗi biên, NaN/Inf, đơn vị, hình dạng 260 mẫu, RR đầu sau reset và một số cửa sổ N/S trước/sau đổi tần số. Đếm số người hoặc record có S **còn dùng được** sau xử lý. Nếu chưa giải thích được sai lệch thời gian, nhãn hoặc nguồn trùng, cách ly phần dữ liệu liên quan trước khi huấn luyện.

### 2.3. Thiết kế phép so MIT-BIH với MIT-BIH + SVDB

| Lần train dự kiến | Dữ liệu | Mục đích |
|---|---|---|
| Đối chứng | MIT-BIH TRAIN, dùng công thức đầu vào đã chốt ở bước 1 | Mốc để đo tác động riêng của việc thêm nguồn |
| Thử nghiệm | Cùng MIT-BIH TRAIN và phần SVDB dành cho huấn luyện, lấy cả N và các nhóm non-N có nhãn hợp lệ | Kiểm tra liệu lợi ích trên người mới có bù được sai khác do nguồn ghi |

**Điều kiện so công bằng.** Dùng seed ghép cặp 42/43/44, cùng kiến trúc M3, batch size, số lần cập nhật, lịch learning rate theo lần cập nhật, tăng cường dữ liệu và quy tắc chọn checkpoint trên MIT-BIH VAL. Đề xuất cho lần trộn đầu: 25% lượt lấy mẫu từ SVDB, 75% từ MIT-BIH. Đây là tỷ lệ thử, tính trên số lượt lấy mẫu. Giữ gần tương đương phân bố N/S/V/F/Q của các lượt lấy giữa hai nhánh khi lớp có đủ mẫu. Ghi số thực nhận theo nguồn/lớp và số người riêng biệt. Dùng cùng trọng số N/non-N tính từ MIT-BIH TRAIN cho cả hai. Nhờ đó việc thêm SVDB chủ yếu thay đổi **các ví dụ mà M3 được gặp**. Quy tắc lấy mẫu bệnh nhân, tăng riêng trọng số S hoặc khai thác N khó là các thí nghiệm khác.

**Đầu ra kỹ thuật.** Trainer hiện dùng đường dẫn tập causal cố định và chọn checkpoint bằng VAL AUROC. Khi triển khai, cần cho phép truyền danh mục tập, ngân sách cập nhật và thư mục đầu ra riêng. Ghi hash dữ liệu, số lượt cập nhật, seed, checkpoint đã chọn và điểm từng nhịp. Nếu bước 1 chọn cách train theo detector, cả hai nhánh trong bảng đều áp dụng cách đó. Sau so sánh FP32, xuất và kiểm tra w8a16 của ứng viên bằng calibration chỉ từ TRAIN trong thư mục thí nghiệm, rồi đánh giá lại trên host. [Trainer hiện tại](../scripts/streaming/train_m3_causal_rr.py) · [Đường lượng tử hóa](../scripts/streaming/quantize_m3_espdl.py)

### 2.4. Tiêu chí kết luận và bàn giao

- **Câu hỏi chính trên MIT-BIH VAL:** để bắt ít nhất 87/169 nhịp S như M3, mỗi mô hình báo nhầm bao nhiêu N? Với từng mô hình, chọn ngưỡng cao nhất trên VAL đạt số S yêu cầu, xử lý các điểm bằng nhau cùng lúc và ghi số S thực bắt được. Áp dụng cùng quy tắc cả cho đối chứng. Báo thêm dòng M3 đóng băng ở 0,72 để đọc theo lịch sử.
- **Chất lượng tổng thể:** trên cùng tập, so FP trên N, tổng nhãn non-N sai/giờ (gồm cả đỉnh giả), precision và recall non-N đầu-cuối, AP trên nhịp ghép, recall S/V/F, cùng số đúng/tổng cho nhóm Q hiếm. Mẫu số recall đầu-cuối tính cả nhịp detector bỏ sót. Bảng theo từng record cần kèm số nhịp thật; nếu không có S thì ghi “không xác định” cho recall S.
- **Quyết định trước khi mở TEST:** ưu tiên ứng viên có ít N bị báo nhầm hơn ở mức bắt S đã chốt, giữ được recall non-N tổng thể và kiểm tra mọi suy giảm ở V/F. Xem chênh lệch trên từng seed ghép cặp và từng người có S. Nếu lợi ích chỉ xuất hiện ở một seed/record, hoặc biến mất sau lượng tử, ghi kết quả chưa đủ và giữ mốc M3. Bốn record VAL cho bằng chứng hạn chế; có thể kiểm tra độ ổn định bằng các nhóm bệnh nhân giữ riêng trong phần phát triển.
- **Đánh giá cuối:** khóa pipeline, checkpoint, quy tắc chọn kênh và ngưỡng từ VAL. Chấm hai nhánh trên cùng 21 record MIT-BIH TEST và các nhóm SVDB giữ riêng. Báo từng nguồn, cả tập MIT-BIH và phân tích S khi bỏ record 232. Báo chênh lệch kèm khoảng bất định lấy mẫu lại theo người, hoặc theo record khi thiếu ID người. Nếu SVDB tốt lên nhưng MIT-BIH giảm, kết luận lợi ích phụ thuộc nguồn. Kết quả host w8a16 và kết quả đo trên chip có phạm vi bằng chứng riêng.

**Sản phẩm cuối của lần thực hiện** gồm danh mục nguồn và split có thể tái tạo, bảng chất lượng SVDB sau quy đổi, hai cấu hình train đối chứng, bảng so theo nguồn/người/seed và kết luận có nên giữ ứng viên để thử trên ESP32-S3. Sản phẩm của lần lập kế hoạch này là tài liệu trong thư mục `plan/`.
