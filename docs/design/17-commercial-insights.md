# 17. Commercial insights: giá trị từng vị trí trên kit so với thị trường

Ngày: 2026-12-12. Trạng thái: backend, dashboard, test xong. Chưa chạy trên trận đầy đủ có audience có nguồn.

**Cập nhật 2026-12-12:** dashboard chỉ còn hiện phần trăm, trên ảnh kit ([doc 19](19-kit-map.md)). Phần tiền và phí vẫn được backend tính nhưng không hiện. Phần ngành quảng cáo, fan và giải khác đã bỏ khỏi API và giao diện; số liệu vẫn nằm trong file benchmark.

## 1. Bối cảnh

CLB nhận hai báo cáo ngành: workshop thương mại rugby league (media value theo vị trí kit, audience, ngành quảng cáo, fan) và benchmark phí tài trợ kit của các CLB Super League. Cả hai trả lời "vị trí này đáng giá bao nhiêu, so với ai". Dashboard chỉ trả lời "brand này lên hình bao lâu". Doc này nối hai phần đó.

| Insight trong báo cáo | Lấy từ đâu | Trạng thái |
|---|---|---|
| Media value theo vị trí (trung bình, cao nhất, so với năm trước) | video + audience | có; cao nhất / trung bình / YoY cần nhiều trận đầy đủ |
| Tỉ trọng từng vị trí so với giải (`shareIndex`) | chỉ video | có, không cần audience hay giá |
| Dải phí tài trợ tương ứng media value | media value cả mùa ÷ tỉ lệ thị trường | có, **chưa được trích dẫn** (§5) |
| Phí của CLB so với median, hạng | CLB nhập phí + file benchmark | có |
| Audience theo vòng, đài, giải, kết quả trận, so với mùa trước | người dùng nhập ở form upload | có |
| Brand execution: cỡ logo, đứng một mình, số brand cùng lúc | chỉ video | có |
| Ngành quảng cáo, chân dung fan, giải khác | file benchmark | đã bỏ khỏi dashboard theo yêu cầu |
| Kit training, run-on, kit nữ | không có trong video trận | chỉ hiện phí thị trường |

## 2. Dữ liệu benchmark

File `<DATA_ROOT>/benchmarks/kit_benchmarks.yaml` (`BENCHMARKS_FILE` để đổi), schema ở `app/pipeline/benchmarks.py`. Báo cáo ghi "Do not distribute" và repo có remote, nên **không** đưa số vào git, docs hay test. Thiếu file thì số đo vẫn đủ, chỉ mất phần so sánh. Có báo cáo mới thì sửa YAML, không sửa code.

## 3. Cách tính (`pipeline/commercial.py`)

Tính khi dashboard gọi API, từ kết quả và `facts_json` đã lưu. Analysis cũ và mới đều dùng được, không phải chạy lại detection.

- **Vị trí (asset).** Brand → slot lấy từ registry pack của CLB (doc 13), slot → asset ở bảng `ASSETS`. Pose chỉ dùng để tách brand in ở hai asset (Ellgren: ngực và tất), vì slot theo pose chỉ đúng 50–60 % (doc 05). Pose không đặt được thì chia đều và gắn `splitEstimated`.
- **Giá trị.** Là EMV của brand (doc 08) phân về asset, không tính lại. Tổng asset + brand ngoài kit = tổng EMV của analysis.
- **`shareIndex`** = tỉ trọng ở đây ÷ tỉ trọng trung bình của giải × 100, chỉ trên các vị trí có trong báo cáo. Nó không phụ thuộc audience, CPM hay độ dài video, nên dùng được cả khi thang EMV chưa hiệu chỉnh.
- **Chưa từng phát hiện** hiện là "never detected", không phải 0, và không sinh nhận xét: có thể do detector, không phải do vị trí yếu.

## 4. Theo mùa (`pipeline/season.py`)

- Mỗi trận tính một lần: cùng ngày + đối thủ + loại phát sóng, hoặc cùng file + kit. Giữ bản dài nhất, rồi bản mới nhất.
- Audience không có nguồn bị loại khỏi mọi số audience và tiền (mặc định 2,4M cũ, doc 08 W2).
- Trung bình, YoY, chiếu cả mùa chỉ dùng **trận đầy đủ**: video ≥ `COMMERCIAL_FULL_MATCH_MIN_SECONDS` (3600). Trong `app.db` ngày 2026-12-12, trận dài 93–104 phút, highlight tối đa 12 phút [ĐO-DA], nên mọi ngưỡng từ khoảng 15 đến 80 phút cho cùng kết quả.
- Giá trị mùa = trung bình trận đầy đủ × số trận phát sóng người dùng nhập.
- Clip vẫn cho tỉ trọng, nhưng không cho tiền và không sinh lời khuyên về giá.

## 5. Giới hạn

1. **Thang tiền chưa hiệu chỉnh.** VQS làm EMV của ta thấp hơn media value của báo cáo nhiều lần (doc 06, 08). So tỉ trọng và index; không trích dẫn giá trị tuyệt đối hay "Fee it supports" cho sponsor.
2. `shareIndex` gồm cả sai số detector: recall khác nhau theo brand sẽ làm lệch tỉ trọng. Chưa có nhãn người để tách (doc 09).
3. Báo cáo không định nghĩa chính xác từng vị trí. "Jersey Sleeve" được map sang tay áo dưới theo hình vẽ; cần CLB xác nhận.
4. Benchmark phí không ghi năm. Phí upper sleeve là của một chỗ, trong khi asset có hai chỗ.
5. Đã kiểm trên: một clip 26 s kit nhà chạy mới từ upload đến dashboard, và 47 analysis cũ. **Chưa kiểm**: kit khách, trận đầy đủ chạy mới, audience thật, hai mùa thật.
