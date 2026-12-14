# 6. Dashboard — hướng dẫn sử dụng

Frontend Next.js tại `dashboard/`, chạy `npm run dev` → http://localhost:3000.
Nav: **Dashboard** (tổng hợp) · **New Analysis** (upload). Không có backend →
tự hiển thị mock data (gắn nhãn "demo data").

## Upload (New Analysis — `/`)

Drop video (MP4/MOV/AVI/MKV ≤ 2GB) + nhập:

- **Event Name**, **Audience Size**, **CPM Base** — đầu vào công thức EMV
- **Placement Type** — hệ số nhân EMV
- **Bradford Kit** (Away đen / Home trắng) — cho team filter chọn đúng kit
- **Match details** (tuỳ chọn): giải, ngày, mùa, vòng, đối thủ, đài, kết quả. Dùng
  cho Commercial Insights, không ảnh hưởng detection; bổ sung sau ở tab đó được

Màn processing hiển thị 5 bước realtime; xong tự chuyển vào tab Match Videos
của video vừa phân tích.

## Tab Overview — trung bình toàn hệ thống

Phép tính nằm ở `dashboard/lib/portfolio.ts`. Mỗi biểu đồ có filter riêng: năm, quý, tháng hoặc một trận.

- **Videos counted**: chỉ trận đầy đủ (≥ 60 phút, mặc định khi có từ 2 trận) hoặc mọi video. Bản phân
  tích lặp của cùng một trận bị bỏ (giữ bản dài nhất, rồi bản mới nhất).
- **Average per match**: EMV, audience, CPM, quality exposure, EMV trên 1.000 người xem. Trận không có
  audience thì không có EMV và **không** tính vào trung bình EMV.
- **What is behind the value**: bảng theo trận, tháng, quý hoặc năm; EMV đặt cạnh audience, quality
  exposure, CPM và EMV/1.000, 8 dòng một trang. `*` = audience thiếu hoặc không ghi nguồn.
- **<Figure> over time**: chọn một con số để xem xu hướng.
- **Brands**: xếp hạng theo EMV, quality exposure, thời gian, visibility hoặc số trận.

## Tab Match Videos — tìm trận rồi xem

- Ban đầu chỉ có ô tìm trận, From/To và Sort. Bấm ô tìm khi chưa gõ gì thì hiện gợi ý theo thứ tự đang
  chọn (mới nhất, EMV cao nhất, dài nhất).
- Chọn xong mới hiện: Total detections, Unique logos, Total exposure time, Top logo, EMV. Nút
  **Rename** đổi tên trận.
- **Export report (Excel)**: 5 sheet, mỗi con số chỉ nằm ở một sheet. *Summary* (thông tin trận, đầu vào
  tính EMV, số chính), *Brands* (từng brand và biểu đồ), *Kit locations* (ảnh kit đánh số và bảng theo
  section), *Timeline* (giây lên hình mỗi 5 phút), *Clips* (danh sách đoạn).
- **View Full Analytics** mở: Brand breakdown (chọn con số, xem dạng bảng), Location breakdown trên ảnh
  kit (như tab Commercial, có thêm Location table), exposure theo thời gian, phân bố, Logo clips.
- **Logo clips** (design/18): bấm một đoạn thì đoạn đó phát, kèm timeline từng logo trong đoạn, cùng màu
  với box trên clip (bấm để nhảy tới).
- **System checks**: team detection và cảnh báo, chỉ để kiểm
  tra hệ thống.

## Tab Brand Insights — từng brand

- Trái: danh sách brand có ô tìm và xếp hạng theo con số được chọn.
- Phải: 4 số chính, xu hướng so với brand trung bình (có filter), bảng các trận có brand đó (6 dòng một
  trang, bấm để mở trận).

## Tab Commercial Insights — phần trăm trên ảnh kit

Cách tính và giới hạn: [design/19](design/19-kit-map.md), [design/17](design/17-commercial-insights.md).
Tab này chỉ hiện phần trăm, không hiện tiền.

- **One match**: ảnh kit của đúng trận đó (nhà hoặc khách), mỗi section một thẻ: tỉ trọng, thời gian lên
  hình, trung bình và cao nhất của các trận khác, mũi tên thay đổi. Rê chuột vào thẻ hoặc box để làm nổi.
- **Season**: trung bình theo mùa, chọn Home kit hoặc Away kit; audience theo vòng nếu có nguồn
- Nút **Other matches / League** đổi mốc so sánh của mũi tên (chỉ hiện khi có cả hai)
- **Notes on this data**: section nào chưa thấy, trận nào bị loại khỏi so sánh và vì sao

## Kit Setup — vẽ section trên ảnh kit (`/kit-setup`)

1. Chọn kit. Kéo chuột trên ảnh để vẽ box mới; kéo box để di chuyển, kéo góc để đổi cỡ, phím Delete để xoá.
2. Đặt tên section, tick các sponsor in trong box. Tick ở section này thì tự gỡ khỏi section cũ.
3. **Set visible area**: kéo chọn phần ảnh hiện trong báo cáo.
4. **Save**. Mọi báo cáo của kit đó, kể cả trận cũ, dùng ngay section mới. **Reset** quay về bản gốc.

## Tab Analytics Report — báo cáo có filter + export

- **Filter**: Match scope (All/từng trận) · Brand · khoảng ngày (scope All)
- Scope **All matches**: SoV donut, EMV Trend by Brand, **Brand × Match
  heatmap** (click cell mở trận), Match Comparison
- Scope **1 trận**: Exposure Over Time (line), Distribution (pie),
  **Appearance Quality Map** (scatter duration × visibility — góc trên phải là
  premium inventory), Exposure Quality bars (quality/raw per brand)
- Bảng **Brand Performance**: EMV, SoV, Quality Ratio, Avg Vis, EMV/s, Segments
- **Export PDF** — in vùng report (print CSS, chart giữ nguyên); **Export CSV**
  trên nav

## Tab Body Segmentation

- Video overlay body-part (DensePose/YOLO-seg) nếu backend bật bodyseg
- **Model 3D xoay được** (drag xoay, scroll zoom): 18 kit slot tô màu riêng,
  vùng da xám; hover hiện %, label leader-line tự cull mặt sau; sidebar ranking
  zone — cơ sở thuyết trình pricing theo vị trí

## Xoá video — `/edit/videos` (trang ẩn)

Không có link nào trong web dẫn tới; phải gõ URL. Tick các bản phân tích rồi **Delete selected** và xác
nhận. Xoá luôn kết quả, video đã upload, video preview và clip; **không hoàn tác được**. File gốc nằm
ngoài thư mục upload không bị đụng tới. Trang chỉ được giấu, không được bảo vệ: API chưa có đăng nhập,
ai truy cập được backend đều gọi xoá được.

## Ghi chú kỹ thuật

- Chart đều là SVG tự viết trong `components/dashboard/charts.tsx`
  (Donut/Trend/Heatmap/Radar/Scatter) — interactive, không dependency
- Màu brand ổn định xuyên tab (index theo ranking EMV)
- Model 3D: `public/male_model.glb` + zone classify trong fragment shader
