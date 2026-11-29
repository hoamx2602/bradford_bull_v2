# 5. Exposure & EMV — phương pháp tính

> Đặc tả đầy đủ: [`bradford_bulls_research/notes/LOGOS_Exposure_Pricing_Algorithm.md`](../../bradford_bulls_research/notes/LOGOS_Exposure_Pricing_Algorithm.md)
> (dựa trên ExposureEngine arxiv 2510.04739, Relo Metrics, Shikenso).
> Tài liệu này tóm tắt phần đã triển khai trong code.

## Kiến trúc 3 tầng

```
[Tầng 1] Visibility Score   — mỗi detection, mỗi frame      (visibility.py)
[Tầng 2] Exposure Score     — gộp theo thời gian, per brand  (exposure.py)
[Tầng 3] EMV                — quy ra tiền (tiền tệ của CPM)   (pricing.py)
```

### Tầng 1 — Visibility (0..1 mỗi detection)

Kết hợp: kích thước box (sqrt area ratio) · vị trí trên màn hình (Gaussian,
giữa màn hình điểm cao) · detection confidence · OBB orientation penalty.

- `VISIBILITY_FLOOR=0.02`: dưới ngưỡng này không tính vào segment. Đo 2026-11-28
  (design/06 §1.3, §8): tích visibility không có đơn vị, median ≈ 0,009, nên ngưỡng
  này đã loại khoảng 3/4 detection (74 % trên 5 clip, 81 % trên 2 trận đầy đủ), phần lớn
  là logo thật nhỏ hoặc mờ, và làm méo thị phần brand. Thay thế chờ nhãn người
  (design/07b X1). Từ 2026-11-28 mỗi brand có thêm **`screenSeconds`**: giây có mặt
  không ngưỡng, mỗi brand một lần mỗi frame (detector presence; precision dưới ngưỡng
  chưa kiểm), hiện bên cạnh giây có ngưỡng, không dùng cho EMV. Khối tổng `screenSummary`
  gồm cả brand chỉ thấy dưới ngưỡng.

### Tầng 2 — Exposure (per brand)

Đơn vị đếm là **frame mẫu có brand**, không phải track ID (doc thiết kế 01, C2).
Chỉ dùng detection đã qua **team filter**, `context = "live"`, và visibility > floor:

```
Screen time (totalExposureSeconds) = Σ_i dt_i            (frame i có brand)
Quality Exposure (giây)            = Σ segment: duration_weight(presence) × Σ_i dt_i × vis_i
```

- `dt_i` = khoảng PTS thật tới mẫu kế tiếp (0.5 s ở 2 fps; không giả định 1/fps).
- `vis_i` = visibility lớn nhất của brand trong frame i. Hai cầu thủ cùng mang
  một sponsor trong một frame chỉ tính **một lần**.
- Segment = chuỗi frame liên tiếp của brand, nối qua khoảng vắng ≤
  `SEGMENT_GAP_SECONDS` (1.0 s, tính bằng giây chứ không bằng số mẫu) và
  **cắt ở shot cut**. Thời gian vắng không được cộng.
- Bản cũ lệch +38 % ở 2 fps so với 30 fps. Nguyên nhân chính là cộng giây theo
  **từng track** (track vỡ → mỗi mảnh cộng thêm một khoảng dt), cộng với
  `MIN_SEGMENT_SECONDS = 0.5` cắt mạnh bản 30 fps làm chuẩn (ở 2 fps nó không lọc
  gì). Bản mới bỏ cả hai: lệch −4.7 % ở 2 fps, phần còn lại do brand vote của
  tracker. Vote đã tắt 2026-11-28 (`RFDETR_BRAND_VOTE=false`): nó nối logo kề
  nhau ở 2 fps và ghi đè nhãn đúng. Tổng giây gần như không đổi (5 clip: trung
  bình 15 pha +1,7 % [team filter tắt], một lần chạy thật −0,7 %); brand lớn tăng, brand nhỏ bị gán
  nhầm giảm. EMV chưa đo (design/03 §8.3).
- **Số báo cáo đổi:** trên 5 clip ở 2 fps, tổng giây giảm 25 % (153 → 115 s) còn
  EMV tăng 7 %, theo clip từ −11 % đến +20 %: segment cấp brand dài hơn nên rơi
  vào bậc trọng số 1.0/1.2 nhiều hơn (doc 01 §8.6). Báo cáo trước 2026-11-27
  không so trực tiếp được với báo cáo mới.
- Logo trên scorebug/watermark (`context = "graphic"`) nằm ở
  `broadcastGraphics` của kết quả, không vào EMV.

### Tầng 3 — EMV

```
EMV = (QualityExposure(s) / 30) × (CPM / 1000) × AudienceSize × PlacementMultiplier
```

CPM là giá của 1 000 lượt xem một spot 30 s, nên quality-second phải chia cho độ dài
spot tham chiếu (30 s, `pricing.REFERENCE_SPOT_SECONDS`, `emvModelVersion =
time-normalised-v2`). Bản cũ của tài liệu này thiếu `/ 30`, tức đếm mỗi giây như một
spot 30 s (×30; design/08 W1). Code đã đúng; tài liệu sửa 2026-11-28.

- `CPM`, `AudienceSize` nhập khi upload. Từ 2026-11-28 (design/08 §8):
  - **không có số khán giả mặc định**: người upload nhập số của đúng kênh phát, kèm
    **nguồn** (`audienceSource`, vd. BARB, số của club), lưu và hiện trên báo cáo;
  - **tiền tệ** (`currency`: GBP mặc định, USD, EUR) là tiền tệ của CPM và của mọi giá
    trị EMV, kể cả các trường có tên lịch sử `emvUsd` / `totalEmvUsd`. Analysis trước
    2026-11-28 được tính là GBP (CPM cũ không có tiền tệ; người dùng quyết);
  - **CPM bắt buộc nhập** trên dashboard (không còn điền sẵn 22); API từ chối CPM ≤ 0.
- `PlacementMultiplier` theo loại placement: Live TV 1.0 · Highlight **1.0** (trước
  2026-11-28 là 1.4: highlight có khán giả riêng, nhập riêng, không được nhân thêm trên
  khán giả của trận live; design/08 W3) · Stream 0.85 · Social 0.7.
- EMV là giá trị tương đương quảng cáo (media equivalency), không phải giá bán hay ROI;
  dashboard gọi chỉ số chia theo giây là "Media value / exposure s".

## Body zones — 18 kit sponsor slot

Mỗi logo detection được gán (qua YOLO11-pose keypoints, `bodyzones.py`) vào
**slot bán được trên kit** — không phải vùng giải phẫu:

| Nhóm | Slot | Sponsor hiện tại (Away kit) |
|---|---|---|
| Ngực | `chest-center` · `chest-l` · `chest-r` | **Floor Tonic** (main) · Romantica/Ellgren · Bartercard |
| Vai/tay | `shoulder-l/r` · `sleeve-l/r` | MNA Cladding / MNA Support |
| Lưng | `back-top` · `back-center` · `back-lower` | MCP/Fairway · **ACS Group** |
| Bụng | `abdomen` | — |
| Shorts | `shorts-front-l/r` · `shorts-back` · `shorts-leg-l/r` | Cedar Court · **KLG** · Paints&Lacquers / AON |
| Tất | `sock-l/r` | EM Workwear |

Vùng da (đầu, tay trần, đùi, giày) **không có slot** — logo không bao giờ bị
gán vào đó. % per-zone = tỉ trọng exposure → nền tảng cho **pricing theo vị trí**
(slot nào show nhiều → giá cao).

> Ba nơi phải đồng bộ khi đổi danh sách zone: `bodyzones.py` (backend),
> `assignZoneId()` + `ZONE_GLSL` trong `body-segmentation-3d.tsx` (frontend).

## Brand name mapping

Model trả class thô (`klg_away`) → `normalize_class()` bỏ hậu tố kit →
`BRAND_DISPLAY` map sang tên đẹp ("KLG"). Brand mới chưa khai báo sẽ tự
Title-Case. Sửa tại `backend/app/config.py`.
