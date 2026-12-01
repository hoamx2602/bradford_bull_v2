# 09b. Đánh giá & kiểm chứng — việc chưa làm

> Đi kèm [doc 09](09-evaluation-verification.md). Phần đã làm nằm ở doc 09 §8 (2026-11-29).
> Chỉ liệt kê việc **chưa làm**: làm gì, vì sao chưa làm, cần gì, khi nào xong.

| # | Việc | Vì sao chưa làm | Cần gì | Ước lượng | Ưu tiên |
|---|---|---|---|---|---|
| E1 | LL-Bench T2: nhãn brand-presence 2 fps trên cửa sổ 10 s, 3 trận held-out + 1 dev; metric L1→L4 (W1–W4) | Cần ~25–30 giờ nhãn và video trận held-out (máy Windows) | Người gán nhãn; Label Studio; đồng bộ video | 1 tuần + nhãn | Cao (nền cho mọi quyết định 06/07/08 đang chờ) |
| E2 | Audit hai phía mỗi báo cáo (300 detection PPS + 60 frame mù) và CI 95 % bằng PPI (W8) | Cần nhãn audit cho mỗi trận | ~45 phút nhãn mỗi báo cáo; công cụ audit | 2–3 ngày | Cao |
| E3 | Dedup / near-duplicate giữa train và test; khoá test set, chỉ chấm 2 lần (W3, W5) | Dataset gốc ở máy Windows | Đồng bộ dataset (cùng 02b L9) | 1 ngày | Cao |
| E4 | Model card + datasheet có version cho checkpoint production (W12) | Cần thông tin train và dataset đầy đủ | Dataset + log train | 0,5 ngày | Trung bình |
| E5 | Drift card: MMD trên embedding, KS trên confidence, detection/phút theo brand so với lịch sử (W11) | Cần tập tham chiếu (trận train) và lịch sử nhiều trận | Embedding của các trận train | 2 ngày | Trung bình |
| E6 | Mở rộng golden clips: A, D, E, F; detection "sentinel"; clip áo khách khi có | Mới có 2 clip home; clip áo khách ở máy Windows | Video; ~1 phút chạy mỗi clip | 0,5 ngày | Trung bình |
| E7 | Hiệu chỉnh ngưỡng thẻ sức khoẻ (60 / 50 / 30 %) | Chưa có lịch sử nhiều trận để biết mức bình thường | Chạy trên nhiều trận đầy đủ | 0,5 ngày | Thấp |
| E8 | Kiểm tra khách hàng mù (không xem overlay trước) (W7) | Cần người kiểm độc lập | Người kiểm | 0,5 ngày | Trung bình |
| E9 | Định nghĩa "accuracy" công bố được, so với vendor (W13) | Phụ thuộc E1 | E1 | 0,5 ngày | Thấp |
| E10 | Cờ đỏ khi checkpoint không phải bản mong đợi (`expected_detector_sha` trong Settings) | Hiện chỉ golden test bắt checkpoint sai nhưng vẫn detect; job thật không bị cờ | Quyết định ghim SHA theo môi trường | 0,5 ngày | Trung bình |
