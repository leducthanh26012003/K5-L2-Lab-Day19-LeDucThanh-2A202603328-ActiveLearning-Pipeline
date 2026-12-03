# Báo cáo Day 19 · Active learning

> Ghi chú dùng AI: học viên gán và duyệt nhãn; AI (Claude) hỗ trợ chạy lệnh, tra số liệu, đối chiếu ảnh và soạn phần phân tích trong báo cáo này. Theo học viên, giảng viên cho phép dùng AI để điền báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho baseline và cả ba vòng. Mỗi vòng train lại từ weight này trên toàn bộ ảnh đã gán.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh từ ba đoạn R04, R05, R06 (mỗi đoạn 10 ảnh), 91 box: 76 `car`, 5 `truck`, 10 `pedestrian`. Bốn ảnh có 0 box: d19_035, d19_068, d19_139, d19_267. Bộ test được chốt ở commit `560e99a`, trước mọi kết quả model.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Giữ nguyên danh sách do `al.py init --seed 42` gợi ý, vì danh sách trải đủ bảy đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh và R10 2 ảnh. Nhãn vòng 0: 28 `car`, 8 `truck`, 2 `pedestrian`.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) N/A, không đặt quy ước riêng ngoài guideline. Các chỗ nhãn lệch guideline phát hiện sau khi train được ghi ở mục 5.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.641 | 0.755 | 0.813 | 0.783 | 0.860 | 0.191 | 0.873 |
| round0 | 20 | 0.786 | 0.787 | 0.769 | 0.778 | 0.889 | 0.660 | 0.809 |
| round1 | 35 | 0.726 | 0.757 | 0.857 | 0.804 | 0.903 | 0.400 | 0.874 |
| round2 | 50 | 0.688 | 0.738 | 0.835 | 0.784 | 0.878 | 0.331 | 0.854 |

Số đếm ở ngưỡng độ tin cậy 0,25 (TP / FP / FN):

| Model | car | truck | pedestrian |
|---|---:|---:|---:|
| baseline | 64 / 11 / 12 | 3 / 12 / 2 | 7 / 1 / 3 |
| round0 | 66 / 8 / 10 | 3 / 11 / 2 | 1 / 0 / 9 |
| round1 | 70 / 12 / 6 | 3 / 13 / 2 | 5 / 0 / 5 |
| round2 | 67 / 13 / 9 | 4 / 13 / 1 | 5 / 1 / 5 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 56 / 3 / 1 / 6 / 9 | d19_191 (bất định 0,896): ảnh cháy sáng xen bóng cây, xe nhỏ ở xa, có rơ-moóc khung lưới tối che phía sau. d19_097 (0,873): trời chiều, mặt đường và xe tối, các xe bên trái chồng nhau nên có box gợi ý thừa. |
| round2 | 15/15 | 37 / 6 / 1 / 0 / 6 | d19_151 (0,912): pickup có giá nóc, model phân vân giữa `car` và `truck`. d19_093 (0,859): có xe buýt phía trước và mảng nhà, xe ở mép trái bị gợi ý thành `truck`; cả hai box `truck` đã xóa. d19_057 và d19_061 không có box dự đoán nên nhận điểm mặc định 0,5; sau khi soát vẫn để 0 box. |

Vòng 2 có ít ảnh thật sự bất định: 11 trong 15 ảnh có điểm từ 0,496 đến 0,710, trong khi mọi ảnh vòng 1 đều từ 0,737.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2) có mAP50 0,688, cao hơn baseline 0,641. `truck` tăng 0,191 → 0,331, `car` tăng 0,860 → 0,878, `pedestrian` giảm 0,873 → 0,854. Điểm cao nhất ở round0 (0,786) rồi giảm ở round1 (0,726) và round2 (0,688), chủ yếu do `truck` (0,660 → 0,400 → 0,331). F1 cao nhất ở round1 (0,804), nên thứ hạng các vòng phụ thuộc chỉ số dùng để so.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? So với baseline, `truck` tăng nhiều nhất (+0,140) nhưng vẫn kém nhất (0,331). Ở ngưỡng 0,25, round2 đúng 4/5 `truck` nhưng nhận nhầm 13. Trong 13 lỗi nhầm có 4 pickup độ tin cậy 0,57–0,94 (d19_037, d19_084, d19_184, d19_220); các lỗi còn lại gồm xe buýt (d19_084), rơ-moóc (d19_220), thùng rác (d19_267) và các trường hợp khác. Với pickup, COCO thường xếp pickup vào `truck`, còn guideline xếp vào `car`. Giả thuyết cho việc giảm sau round0: nhãn train thêm vào không nhất quán với nhãn test. Pickup ở d19_060 (round1) và d19_151 (round2) được gán `truck`, trong khi pickup ở test (d19_037, d19_184, d19_220) được gán `car`. Độ tin cậy `truck` sai ở d19_037 tăng từ 0,51 (round0) lên 0,92 (round1), ở d19_070 từ 0,63 lên 0,90. Giả thuyết này chưa được kiểm bằng thí nghiệm riêng. `pedestrian` ở round0 chỉ phát hiện 1/10 ở ngưỡng 0,25 vì tập train mới có 2 box người, rồi lên 5/10 khi có thêm nhãn.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Lấy từ round2 (FN = 15, FP = 27).
  - Bỏ sót: d19_266, hai `pedestrian` cao 45 px và 38 px không có dự đoán trùng vị trí. Giả thuyết: nhóm người đứng sát nhau và tập train chỉ có 9 box người.
  - Nhận nhầm: d19_267, thùng rác ven đường bị nhận là `truck` (0,62). Giả thuyết: khối tối hình hộp có bánh, giống rơ-moóc khung lưới tối đã bị gán `truck` trong tập train.
  - Nhận nhầm do lớp: d19_037, pickup trắng (nhãn `car`) bị nhận là `truck` (0,92). Lỗi này tính cả một FP `truck` và một FN `car`.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều bảy đoạn. Vòng 1 model dồn vào R07 (5) và R08 (4), thêm R03 (3), R01 (2), R10 (1), không có R02 và R09; ảnh có nhiều vật hơn (4,4 box/ảnh so với 1,9 ở vòng 0). Vòng 2 chọn R03 (4), R07 (3), R08 (3), R01 (2), R09 (2), R02 (1), 2,9 box/ảnh. Active learning đưa lại ảnh đông xe, cháy sáng hoặc chồng che, nhưng cũng chọn nhiều ảnh cùng một cảnh chờ đèn (d19_051, d19_060, d19_228 giống d19_007, d19_047 của vòng 0). Vì vậy một lỗi gán nhãn lặp lại nhiều lần.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 5 `truck` và 10 `pedestrian`, nên một box đúng hay sai làm AP của lớp và mAP50 đổi mạnh. Chênh lệch giữa các vòng không đủ để kết luận active learning tốt hay xấu hơn chọn ngẫu nhiên, cũng vì không có nhánh chọn ngẫu nhiên để so và chỉ chạy một seed. Ba đoạn ghi không đại diện cho mọi điều kiện ánh sáng và đường.
  - Nhãn test được giữ nguyên sau khi chốt. Xem lại sau khi có kết quả thấy vài nhãn đáng ngờ: sót `car` ở d19_024 (hai xe tối bên phải) và d19_214 (xe ở mép phải); xe thùng dụng cụ ở d19_070 và xe trắng có giá ở d19_272 gán `car` nhưng có vẻ là `truck`. Một số FP và FN vì vậy có thể do nhãn, không do model.
  - Nhãn train cũng có chỗ lệch guideline: rơ-moóc khung lưới tối được gán `truck` ở d19_007, d19_047 (round0), d19_051, d19_060, d19_191, d19_228, d19_230 (round1), d19_157 (round2); xe buýt ở d19_156 (round0) gán `truck`; pickup ở d19_060 và d19_151 gán `truck`; hai người cạnh xe tải ở d19_249 (round0) chưa gán. Khoảng một nửa trong 22 box `truck` của tập train thuộc các trường hợp này, nên AP `truck` cần đọc thận trọng.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round2, đủ số vòng bắt buộc, không làm vòng 3 vì vòng này tự chọn, không cộng điểm, và điểm bất định của danh sách round3 đã thấp (0,233 đến 0,511). Nếu có thêm hai giờ: sửa nhãn train theo guideline (pickup → `car`, bỏ rơ-moóc và xe buýt, thêm người bị sót), train lại từ round0 với cùng cấu hình để kiểm giả thuyết ở mục 4, thêm ảnh có người đi bộ và xe tải thật, và thêm một nhánh chọn ngẫu nhiên làm đối chứng.
