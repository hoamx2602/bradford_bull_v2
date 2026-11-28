# 03b. Temporal tracking — việc chưa làm

> Đi kèm [doc 03](03-logo-tracking-temporal.md). Phần đã làm và số đo nằm ở doc 03 §8 (2026-11-28).
> Chỉ liệt kê việc **chưa làm**: làm gì, vì sao chưa làm, cần gì, khi nào xong.
> Cập nhật lần cuối: 2026-11-28 (sau review độc lập; M9, M10 do reviewer đề xuất).

| # | Việc | Vì sao chưa làm | Cần gì | Ước lượng | Ưu tiên |
|---|---|---|---|---|---|
| M1 | Presence theo thời gian: hysteresis hai ngưỡng, rồi HMM forward–backward (T5; §4.2) | τ_hi cần precision 0,9 từ score đã calibrate (02b L4); emission HMM học trên nhãn interval người; chưa có cả hai | Calibration (02b L4); ~10 giờ nhãn interval chung với doc 07 | 3 ngày sau khi có nhãn | Cao |
| M2 | **Tắt vote brand** của `_IoUTracker` ở đường analytics (T1, T10) | Số đo ủng hộ: ở 30 fps vote không đổi giây của brand ≥ 2 s nào, ở 2 fps nó làm WAPE tăng 7,1 % → 11,6 % và gây bias −4,7 % (doc 03 §8.3). Chưa làm vì số giây báo cáo sẽ tăng ~5 % (5 clip, team filter tắt): cần người dùng đồng ý | Người dùng đồng ý; kiểm bằng mắt ~30 ca vote đổi brand ở 2 fps (~30 phút) | 0,5 ngày | Cao |
| M3 | Ba "thời gian" còn lệch (phần còn lại của T9) | (a) timeline không áp visibility floor nên dài hơn số báo cáo nhiều lần ở brand nhỏ (clip H: Aon 16 s so với 1 s); bỏ floor cứng là việc doc 06/07. (b) video ngắn dùng detection của preview (đã tag graphic từ 2026-11-28) nhưng chưa qua team filter: timeline khớp box trên video, không khớp báo cáo (clip G: Top Notch 9,4 s trên timeline, 2,5 s báo cáo); chọn bên nào là quyết định sản phẩm | Quyết định doc 06/07 về floor; quyết định sản phẩm cho (b) | 0,5 ngày mỗi phần | Trung bình |
| M4 | Logo theo track người: danh tính = (person track, vùng cơ thể, brand) (§4.3) | Cần ownership bằng mask + thứ tự độ sâu của team filter v3 (doc 04) và slot của doc 05 | Doc 04/05 xong phần ownership | 2 ngày | Trung bình |
| M5 | ByteTrack của YOLO bỏ hit đầu và trả `id=None` (T3, T4) | YOLO là backend legacy; chỉ chạy trên ultralytics 8.3.40 (env khác), không đo được ở đây. Đổi `track` → `predict` chỉ một dòng nhưng đổi số rất nhiều: với 62–79 % track chỉ có một hit ở 2 fps, đường YOLO hiện có lẽ **mất phần lớn logo** (−39 % đến −67 % brand-seconds ở 2 fps: mô phỏng của review gốc, doc 03 §2 T3, chưa đo trên ByteTrack thật [SL]) | Quyết định giữ hay xoá YOLO (02b L12); nếu còn ai chạy YOLO thì nâng ưu tiên, đổi sang `predict` và đo trong env `bradford_bulls_logo` | 0,5 ngày | Thấp (Cao nếu YOLO còn được dùng) |
| M6 | Adaptive re-sampling ở đoạn mơ hồ (§4.4) | Cần π từ HMM (M1) để biết đoạn nào mơ hồ | M1 | 2 ngày | Thấp |
| M7 | Bộ đánh giá §5 (interval cấp brand, instance track 5 clip) | Cần ~10 giờ nhãn interval + ~6 giờ nhãn instance | Người gán nhãn | 2 ngày + nhãn | Trung bình |
| M8 | `max_age` của tracker tính bằng frame (phần còn lại của T7) | Đổi sang giây không giảm bias (01b B1); chỉ còn ý nghĩa nếu giữ vote | Quyết định M2 | 0,5 giờ | Thấp |
| M9 | Location Breakdown chưa dùng `durSec` từng detection | `location_breakdown.py` lấy `durSec` của fact đầu tiên cho cả vùng, nối gap 2,5 × dt (tính bằng frame) và cộng độ dài run; bỏ qua lỗ PTS và giới hạn giữ hình của doc 01. Thêm sau review | Dùng lại `exposure._brand_frames` (Σ dt theo frame có mặt); test bất biến fps | 0,5 ngày | Trung bình |
| M10 | Timeline không cắt interval ở shot cut | Interval có thể nối qua cut (gap ≤ 2 × frame_dt); exposure thì đã cắt. Thêm sau review | Truyền `cuts` vào `build_detection_timeline` | 0,5 giờ | Thấp |
