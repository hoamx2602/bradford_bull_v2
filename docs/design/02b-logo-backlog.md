# 02b. Logo detection — việc chưa làm

> Đi kèm [doc 02](02-logo-detection-generalisation.md). Phần đã làm và số đo nằm ở doc 02 §8 (2026-11-28).
> File này chỉ liệt kê việc **chưa làm**: làm gì, vì sao chưa làm, cần gì, và khi nào coi là xong.
> Cập nhật lần cuối: 2026-11-28 (sau review độc lập; L13–L15 do reviewer đề xuất).

## Tổng quan

| # | Việc | Vì sao chưa làm | Cần gì | Ước lượng | Ưu tiên |
|---|---|---|---|---|---|
| L1 | Verifier SigLIP với gallery dương/âm (W1, W2; doc 02 §4.2 mục 3) | Ngưỡng τ theo brand phải chọn trên match val có nhãn; gallery cần crop đã duyệt từ các trận train; negative bank cần ≥ 3 đối thủ. Dataset gốc đang ở máy Windows | Đồng bộ dataset về Mac; ~1 giờ đánh dấu negative (scorebug, emblem, sponsor đối thủ) | 3–4 ngày | Cao |
| L2 | Chốt ngưỡng `RFDETR_CONF` | Tập test (dải 0.20–0.35 đúng 9 %, n = 23) và kiểm bằng mắt trên clip (60–87 %, n = 60) mâu thuẫn; dải thấp trên tập test chưa audit GT sót | Tập T-home đã audit (doc 02 §5.1) | 0,5 ngày sau khi có T-home | Trung bình |
| L3 | Xác nhận roster trước khi coi một ca là "nhầm brand" | Emblem ở giữa ngực dưới cổ áo được gọi `ellgren` (3/60 ở dải thấp, 1/30 ở dải giữa): có thể chính là logo Ellgren (doc 05 Z6 ghi Ellgren chủ yếu ở ngực), nên chưa được coi là lỗi. `cch` có phải Cedar Court Hotels không cũng chưa rõ (seed có cả `cedar_court`). Nhầm brand đã thấy rõ: Top Notch trên logo Cedar Court, ASC trên AON | Club xác nhận artwork từng vị trí. **Chỉ** đưa emblem vào negative bank (L1) nếu nó không phải sponsor; nếu là Ellgren thì giữ là TP | 0,5 ngày + trả lời của club | Trung bình |
| L4 | Calibration isotonic (W3; §4.2 mục 4) | Cần dự đoán + GT trên match val (63 ảnh, ở máy Windows). Cách VQS dùng `p_correct` là quyết định của doc 03/06 | Dataset về Mac; quyết định chung với doc 06 | 1 ngày | Trung bình |
| L5 | Vote brand theo person track + slot, bỏ `_IoUTracker` (W8; §4.2 mục 5) | Phụ thuộc person track của doc 04 và slot của doc 05; vote của `_IoUTracker` đã tắt 2026-11-28 vì ở 2 fps nó nối logo kề nhau và ghi đè nhãn đúng (doc 03 §8.3); vote mới phải tránh đúng lỗi này | Doc 04 ổn định; spot-check như doc 03 §8.3 | 2 ngày | Trung bình |
| L6 | Tiling khi frame wide (W7; §4.2 mục 6) | Tập test chỉ có 6 box wide, không đo được lợi ích | ≥ 50 box wide có nhãn (T-home mở rộng) | 2 ngày | Trung bình |
| L7 | Onboarding bán tự động + pilot áo khách / Floor Tonic (W4, W5; §4.3) | Cần video trận áo đen (M03/M04/M06 ở máy Windows), tooling lưới duyệt cụm, và giờ công người để đo | Đồng bộ video; ~6–8 giờ người cho pilot | 9 ngày (tooling 5 + pilot 4) | Cao (thương mại) |
| L8 | Synthetic copy-paste cho class hiếm (§4.2 mục 8) | Chỉ có ý nghĩa sau L7 và cần trận held-out để ablation | L7 xong | 3 ngày | Thấp |
| L9 | Kiểm leakage W6 (nhóm "unknown" 61 % train; clip G có thể là M_STH_R16) | `dataset_dump.json` trên Mac không có tên ảnh hay nguồn; ảnh dataset ở máy Windows | Đồng bộ dataset; so thumbnail như `provenance.py` | 0,5 ngày | Cao (độ tin của mọi số held-out) |
| L10 | Các bộ test T-away, T-new, T-neg, T-cond (§5.1) | Cần nhãn người | ~5 giờ label | 1 ngày + label | Trung bình |
| L11 | Chọn frame sắc nhất trong ±2 frame (§3.7) | Mâu thuẫn với doc 01: lấy mẫu theo chất lượng làm lệch ước lượng thời gian lên trên. `f_sharp` đã được ghi trong facts | Đo kiểu E1 (doc 01) trước khi bật | 1 ngày | Thấp |
| L12 | Backend YOLO legacy: train lại trên ultralytics 8.4 hoặc xoá | Quyết định sản phẩm; hiện chỉ để dự phòng khi không có RF-DETR | Quyết định của người dùng | 0,5 ngày (xoá) / 1 ngày GPU (train lại) | Thấp |
| L13 | Độ nhạy ngưỡng trên **trận đầy đủ** | Mới đo trên 5 clip, 130 s; trên full match ngưỡng hành xử khác (memory "exposure thresholds fail on full matches") | Video full match trên Mac (cùng 01b B2) | 0,5 ngày | Trung bình |
| L14 | Analysis cũ không rõ chạy bằng model nào | DB đang có `acs_group` (18), `asc_group` (11) và `floor_tonic` (13) trong kết quả cũ, mà model production không có class `floor_tonic`; tức có analysis chạy bằng model khác hoặc danh sách class legacy. `result.detector` chỉ có từ 2026-11-28 | Đánh dấu "không rõ model" cho analysis thiếu `detector`; quyết định có chạy lại không | 0,5 ngày | Trung bình |
| L15 | Hiển thị model trên dashboard | `result.detector` và `/api/health` (`modelPath` tương đối, `modelSha256`) đã có; UI chưa hiện | Một dòng nhỏ ở trang analysis | 0,5 ngày | Thấp |

## Ghi chú

- **L1 và mask graphic.** Mask overlay của doc 01 đã bắt ~95 % detection Top Notch trên scorebug St Helens (doc 01 E4), tức phần lớn ví dụ W1. Verifier vẫn cần cho phần mask không bắt được: emblem in trên áo, sponsor đối thủ, logo bị nhận nhầm brand (L3).
- **L2.** Đổi ngưỡng gần như không đổi tiền (−0,6 % quality trên 5 clip), nên không gấp. Chỉ quyết khi có số đo trên tập đã audit.
- **L9.** Nếu clip G hoặc F trùng trận train, các số "held-out" trong doc 01 và doc 02 §8 đều lạc quan; cần ghi rõ điều này trong báo cáo cho tới khi kiểm xong.
- **Kết quả analysis cũ** không được chuyển alias (`acs_group` → `asc_group`) vì đó là thứ model đã xuất; xem L14.
