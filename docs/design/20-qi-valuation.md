# 20. QI valuation: media value × điểm chất lượng 0–100 %

Trạng thái 2026-12-13: backend, Settings, dashboard, báo cáo Excel và test xong. **Trọng số chưa hiệu chỉnh.**

## 1. Vì sao

Ngành (Nielsen "QI Media Value", Relo "Media Value Percentage") lấy giá trị quảng cáo cho cùng thời lượng
rồi nhân điểm chất lượng 0–100 %. Công thức và trọng số của họ không công bố
([NGOÀI] [Nielsen](https://www.nielsen.com/report/sponsorship-media-value-benchmarking-report/),
[Relo](https://blog.relometrics.com/the-benefits-of-sponsor-media-value-and-how-it-is-calculated)), nên đây
là **QI của dự án**, không phải của họ. Điểm visibility hiện có (design/06) không có thang: nó là tích ba số
nhỏ và phải cắt ngưỡng 0,02.

## 2. Công thức (`pipeline/qi.py`)

Với mỗi frame lấy mẫu có brand, dùng box tốt nhất của brand:

| Yếu tố | Giá trị (0–1) | Cơ chế | Tham số `Settings` |
|---|---|---|---|
| size | `min(1, √(diện tích box / frame) / full_size)` | logo to hơn đọc được hơn, tới một mức thì đủ | `qi_full_size` 0,1 (= 1 % frame) |
| location | `floor + (1 − floor) × điểm gần tâm` | mắt nhìn giữa khung, nhưng ở mép vẫn thấy được | `qi_location_floor` 0,25 |
| clarity | confidence của detector | **proxy**, không phải độ đọc được | — |
| clutter | `1 / (1 + k × số sponsor khác trong frame)` | nhiều logo chia sự chú ý | `qi_clutter_k` 0,15 |
| duration | `short_factor` nếu lần xuất hiện ngắn hơn `full_seconds` | chớp nhoáng khó nhận ra | `qi_full_seconds` 1 s, `qi_short_factor` 0,5 |

`q` = tích năm yếu tố. Giá trị = `Σ q·dt / 30 s × CPM/1000 × audience × placement`. **Không** dùng ngưỡng
visibility: mọi detection được tính đều góp đúng theo chất lượng của nó.

## 3. Áp dụng

Chọn ở trang Settings (`app_settings` key `valuation`). Tính lúc đọc từ `facts_json`, `result_json` không
đổi, nên chuyển qua lại được và áp dụng cả trận cũ. Bản phân tích không có facts thì **không có giá trị**
(không lẫn hai phương pháp). Tỉ trọng theo vị trí kit và báo cáo Excel dùng cùng phương pháp.

## 4. Độ nhạy và giới hạn

[ĐO-DA] 2026-12-13, một trận (Castleford, `c70a8dcd8341`), đổi từng tham số một; gốc: QI 18,5 %, £9.531.

| Đổi | EMV | Top 5 brand |
|---|---|---|
| `full_size` 0,05 / 0,2 | +56 % / −48 % | giữ / đổi chỗ Top Notch và MCP |
| `clutter_k` 0 / 0,3 | +31 % / −16 % | đổi chỗ / giữ |
| `location_floor` 0 / 0,5 | −14 % / +14 % | giữ / đổi chỗ |
| `full_seconds` 0 / 2 | +7 % / −14 % | giữ / đổi hạng 5 |
| `short_factor` 0,25 / 1 | −4 % / +7 % | đổi hạng 5 / giữ |

Số tiền phụ thuộc mạnh vào `full_size`; hạng 1 và phần lớn top 5 thì ổn định. Mới đo trên một trận, một
kit, một đài.

- Các tham số là giả định, **chưa hiệu chỉnh** bằng người chấm hay với vendor nào.
- Clutter chỉ đếm sponsor của đội mình (logo đối thủ và biển LED không có trong facts).
- Chưa có: che khuất, motion blur, tương phản, mức nổi bật của cầu thủ trong tình huống.
- Chỉ brand có trong bảng kết quả được tính; brand mà mọi detection đều dưới ngưỡng cũ thì chưa được thêm.
- Precision của các detection rất mờ (trước đây bị ngưỡng loại) chưa được kiểm chứng.
- Biểu đồ exposure theo thời gian và phân tích scene vẫn theo visibility.
