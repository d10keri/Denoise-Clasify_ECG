# Mốc M3 để so sánh firmware ESP32-S3

Tag Git cục bộ `m3-hardware-baseline-v1` lưu mã nguồn cùng model và kết quả tham chiếu. Sau khi sửa firmware, dùng `git diff m3-hardware-baseline-v1 -- esp32s3 scripts/streaming` để xem những thay đổi so với mốc này.

## Mô hình và đầu vào

M3 dùng checkpoint seed 44, waveform w8a16 của ESP-DL và đầu RR float32. Quyết định nhị phân dùng ngưỡng Youden đã chọn trên VAL là 0,72. File nhúng vào firmware có 47.088 byte. [Manifest](../configs/streaming/m3_freeze.json) chứa SHA-256 của checkpoint, ONNX, đồ thị PPQ, file ESP-DL, đầu RR, hệ số lọc, bộ vector và cấu hình đánh giá. Manifest cũng ghi phiên bản thư viện và dấu kiểm tra các record thô.

Tín hiệu đầu vào là kênh 0 MIT-BIH, đơn vị mV, float32 ở 360 Hz. Record được xử lý từ đầu với bộ lọc SOS causal và detector Pan–Tompkins. Cửa sổ 260 mẫu bắt đầu tại R−99 và kết thúc trước R+161. Sau mỗi lần reset, chỉ nhịp có R từ mẫu 1.335 trở đi mới được phát và cập nhật lịch sử RR. Vector RR của nhịp đầu là ba số 0. Vùng tính điểm bỏ 720 mẫu cuối. Dung sai ghép R là 54 mẫu sau khi bù offset 2 mẫu. Kênh 0 của record 114 trong TRAIN là V5. Đây là quy ước của checkpoint hiện tại.

## Kết quả tham chiếu trên host

Checkpoint đã học trên 18 record. VAL có 4 record. TRAIN có record 201, cùng bệnh nhân với record 202 của DS2. Phép đánh giá chính loại 202, còn 21 record. Bộ chấm kiểm tra giao nhau theo bệnh nhân, kiểm tra ID trong NPZ và dựng lại toàn bộ luồng từ dữ liệu thô. JSON lưu cả kết quả DS2 cũ 22 record, kết quả VAL và số liệu riêng từng record. Đây là phép đánh giá lại trên MIT-BIH đã dùng trong quá trình phát triển. [Kết quả chi tiết](../results/streaming/m3_freeze/host_reference.json)

| Mô hình trên 47.253 nhịp ghép được | PR-AUC (AP) | AUROC | Recall đầu-cuối | Specificity N | Precision đầu-cuối | Recall S ngoài 232 |
|---|---:|---:|---:|---:|---:|---:|
| M3 FP32 | 0,78065 | 0,94520 | 92,10% | 77,50% | 34,22% | 55,33% |
| M3 w8a16 | 0,78111 | 0,94547 | 91,99% | 78,00% | 34,69% | 54,82% |

w8a16 khớp 99,16% nhãn FP32 trên các nhịp đã ghép. Trong 5.365 nhịp non-N thật, hệ thống bắt đúng 4.935, phân loại nhầm 346 và detector bỏ sót 84. Có 9.235 nhịp N bị gán non-N và 57 detection giả bị gán non-N. Tổng này tương ứng khoảng 885 nhãn non-N sai mỗi giờ tín hiệu chấm được. Đơn vị là từng nhịp. Nếu sau này gộp nhiều nhịp thành một cảnh báo thì phải đánh giá theo sự kiện riêng.

Kết quả phụ thuộc nhiều vào bệnh nhân. Riêng record 111 có 2.091 nhịp N bị gán nhầm. Trong cả tập, M3 nhận ra 1.572/1.773 nhịp S đã ghép là non-N (88,66%). Khi bỏ record 232, con số còn 216/394 (54,82%). Hai chỉ số này đo khả năng gắn nhãn non-N cho nhịp S trong bài toán nhị phân. Với record không có nhịp non-N thật, JSON ghi recall bằng `null` vì mẫu số bằng 0. Nguồn đối chiếu danh tính bệnh nhân 201/202 là [tài liệu gốc MIT-BIH](https://archive.physionet.org/physiobank/database/html/mitdbdir/intro.htm).

## Những lỗi ảnh hưởng đến mốc so sánh

| Vấn đề đã xác nhận | Cách xử lý và giới hạn còn lại |
|---|---|
| Trùng bệnh nhân qua 201/202 | Chấm và replay mặc định toàn tập theo danh sách 21 record. Lưu kết quả 22 record để đối chiếu lịch sử. |
| Host tích lũy RR trong thời gian khởi động mà firmware bỏ qua | Dùng chung đường tạo đầu vào cho phép chấm E2, replay và vector tự kiểm thử. Kiểm thử bắt được sai lệch RR ngay ở nhịp đầu record 200. |
| Chọn cấu hình lượng tử bằng TEST và tải cache chỉ dựa vào tên file | Tạo calibration từ TRAIN đã kiểm tra ID. Chạy các ứng viên trên E2 VAL từ dữ liệu thô. W8a16 đạt tiêu chí khớp nhãn 99,53% với FP32 trên VAL. Các lần thử lượng tử ghi vào thư mục riêng. [Biên bản chọn trên VAL](../results/streaming/quant_candidates/selection_val.json) |
| Replay từng phải lượng tử hóa lại, có thể bỏ qua tham chiếu PPQ khi tải lỗi | Nạp đồ thị PPQ native đã đóng băng, được chuyển từ đồ thị lưu ở lần lượng tử ban đầu. Kiểm tra hash trước khi nạp. Toàn bộ vector của self-test cũ được tái tạo. Firmware dừng nếu self-test khởi động thất bại. |
| Một số script train/export ghi đè tài sản đang triển khai | Tách đầu ra thử nghiệm của M3. Build và replay kiểm tra manifest. Firmware nhúng trực tiếp file ESP-DL chuẩn. |
| Cổng đánh giá nhánh M2 cũ dùng ngưỡng 0,55 thay cho 0,50 điểm phần trăm và ghi sẵn trạng thái PASS | Dùng ngưỡng 0,50 và sinh danh sách cùng trạng thái từ kết quả tính. H2 thuộc nhánh M2. Cổng lượng tử của M3 là S2. |
| Thời gian lọc và detector bị lấy mẫu theo beat | Firmware xuất đúng một dòng BLOCK cho mỗi block, kể cả block rỗng. Host kiểm tra ACK và cộng thời gian suy luận của tất cả nhịp trong block. Tỷ số tổng thời gian các công đoạn trên thời lượng tín hiệu đo chi phí pipeline, chưa bao gồm toàn bộ hoạt động hệ điều hành và UART. Firmware cũ thiếu BLOCK sẽ trả về giá trị trống cho tỷ số này. |
| L1 được suy ra từ công thức và bỏ qua thời gian chờ đủ block | Chế độ realtime phát block khi đến thời điểm của mẫu cuối và đo đến lúc host nhận nhãn. Số đo này bao gồm gom block, truyền dữ liệu, xử lý và lập lịch host. Phép đo ADC đến nhãn cần timestamp ngay trên thiết bị khi có ADC. |
| QEMU phụ thuộc hai thay đổi trong thư mục SDK phát sinh | Lưu bản vá theo ESP-DL 3.3.15 và áp dụng cho build QEMU. Build silicon đặt các macro workaround về 0. [Bản vá QEMU](../esp32s3/ecg_streaming/esp-dl-qemu.patch) |
| Dễ hiểu nhầm số đo trong phép thử phụ | Trình mô phỏng UART dùng classifier giả nên chỉ ghi số liệu giao thức, detector và thời gian mô phỏng. So sánh E1/E2 chỉ ghi các chỉ số classifier trên nhịp ghép cho nhánh E1. |

## Cách tái hiện và so sánh một thay đổi phần cứng

Từ thư mục gốc repo, kích hoạt môi trường Conda `ecg`. Nếu dùng máy khác, đặt `MITDB_PATH` trỏ đến thư mục có các file MIT-BIH `.hea`, `.dat`, `.atr`. Cấu hình tham chiếu dùng Python 3.11.16, ESP-PPQ 1.3.14, ESP-IDF 5.5.2 và ESP-DL 3.3.15. Phiên bản chi tiết nằm trong manifest và [dependencies.lock](../esp32s3/ecg_streaming/dependencies.lock).

```powershell
python scripts/streaming/frozen_m3.py
python scripts/streaming/gen_selftest_header.py
python scripts/streaming/eval_frozen_m3.py
python -m unittest discover -s tests/streaming -v
python scripts/streaming/build_esp32_streaming.py --mode both
```

Lệnh chấm mặc định so từng kết quả theo record và toàn tập với JSON tham chiếu ở độ chính xác đã lưu. Để điều tra khác biệt, thêm `--output work/m3_comparison.json` với thư mục đích riêng. Bước QEMU dùng 15 giây đầu của record 200 để so R, logit và nhãn với 17 vector nhúng. Số đo tốc độ phần cứng cần lấy từ board. [Log tự kiểm thử QEMU](../results/streaming/m3_freeze/s5_qemu_preflight.log)

Khi cần nạp firmware mới, dùng `python scripts/streaming/build_esp32_streaming.py --flash --port COMx` và thay `COMx` bằng cổng USB của board. Sau khi nạp, lệnh đầu bên dưới kiểm tra parity và RAM trên 21 record. Lệnh sau đo thời gian replay gồm cả truyền dữ liệu ở 360 Hz. Dùng cùng baud, block size, tần số CPU, tập record và ngưỡng khi so hai bản firmware. Dùng prefix khác cho mỗi lần đo để giữ cả hai kết quả.

```powershell
python scripts/streaming/esp32_replay.py --port COMx --baud 921600 --all-test --run-200bpm --out-prefix ref21_
python scripts/streaming/esp32_replay.py --port COMx --baud 921600 --records 100 --max-seconds 60 --block-size 36 --realtime --out-prefix ref60s_
```

Bản build native ESP32-S3 ở 240 MHz có file ứng dụng 1.368.416 byte, còn trống khoảng 35% phân vùng ứng dụng 2 MiB. SHA-256 của file trong lần build này là `a223893859b65ec3cf5d39a8ca0bbcaf7e5eda5118f31453832c187650a3b6c3`. Đã kiểm tra chuỗi byte của toàn bộ mô hình ESP-DL nằm trong file ứng dụng. ESP-IDF nạp thêm bootloader và bảng phân vùng khi flash board mới. Kích thước DIRAM tĩnh do linker ghi là 135.595 byte. Để xác định dư địa khi chạy, cần thêm số heap tối thiểu đo trên chip. [File ứng dụng tham chiếu](../results/streaming/m3_freeze/ecg_streaming.bin) · [Báo cáo linker](../results/streaming/m3_freeze/s4_firmware_size.txt)

Đối với thí nghiệm phần cứng đầu tiên, hãy đo cùng 60 giây của record 100 ở hai kích thước block, 36 và 360 mẫu. Với mỗi lần chạy, lưu prefix riêng, so thời gian từ R tới lúc host nhận nhãn (trung vị và p95), thời gian suy luận mỗi nhịp và tỷ lệ thời gian tính toán trên thời lượng tín hiệu. Điều kiện so sánh là trùng vị trí R, sai số RR dưới 0,0001, khớp nhãn với PPQ ít nhất 99,9%, sai số logit tối đa dưới 0,05 và không rơi mẫu hoặc nhịp. Sau khi chọn cấu hình firmware, lặp lại replay trên 21 record. [Kế hoạch thử trên board](../plan/esp32s3_m3_onboard_exec_plan.md)

Log silicon trước đây bao phủ 9.109 nhịp trên 4 record. Khi chấm lại bằng tham chiếu đóng băng, cả bốn số TP, TN, FP, FN đều trùng với log chip cũ trên từng record 100, 200, 222 và 232. Đợt đóng băng chưa có board USB để đo lại latency, RAM hoặc parity toàn bộ 21 record. Dữ liệu nhiễu NSTDB, ADC thực và hiệu quả của một denoiser là các thí nghiệm khác với baseline replay này. [Log silicon gốc](../results/streaming/e_esp32_parity.json)
