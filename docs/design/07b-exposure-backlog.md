# 07b. Exposure aggregation — việc chưa làm

> Đi kèm [doc 07](07-exposure-aggregation.md). Phần đã làm và số đo nằm ở doc 07 §8 (2026-11-28).
> Chỉ liệt kê việc **chưa làm**: làm gì, vì sao chưa làm, cần gì, khi nào xong.
> Cập nhật lần cuối: 2026-11-28.

| # | Việc | Vì sao chưa làm | Cần gì | Ước lượng | Ưu tiên |
|---|---|---|---|---|---|
| X1 | Chọn định nghĩa "giây" chính và giá trị: bỏ floor, trọng số tuyến tính hoặc bão hoà, tách confidence (W1–W3, W6, W8; = 06b V1) | 2026-11-28 người dùng chọn chỉ thêm Screen seconds, giữ số cũ, chờ nhãn người. Các phương án đổi quality +41 % đến +91 % trên 5 clip [ĐO-DA] (doc 07 §8.3) | Bộ nhãn X2; quyết định của người dùng; cân lại pricing (doc 08) cùng lúc | 2 ngày | Cao |
| X2 | Bộ nhãn interval người trên 20 clip held-out (§5): presence + "đọc được" theo brand | Cần hai người gán nhãn (~10 giờ) và video ngoài M01–M08 (một phần ở máy Windows) | Người gán nhãn; ELAN / CVAT | 1 ngày + nhãn | Cao |
| X3 | CI 95 % bằng audit 30 cửa sổ + PPI / cluster bootstrap (W10, §4.3) | Cần nhãn audit cho mỗi trận | X2 (công cụ), ~50 phút nhãn mỗi trận | 2–3 ngày | Trung bình |
| X4 | Presence theo HMM và hiệu chuẩn confidence (§4.2 a) | Trùng 03b M1 và 02b L4 | 03b M1, 02b L4 | — | Trung bình |
| X5 | Share of voice / clutter (W7) | Detector closed-set không thấy logo ngoài 17 class Bradford | Detector logo class-agnostic (SAM3 PoC) | 2 ngày | Thấp |
| X6 | Trung bình visibility có trọng số theo thời lượng (W9) | Chỉ đổi số hiển thị `avgVisibilityScore`; gom chung lần đổi X1 cho khỏi đổi báo cáo hai lần | X1 | 0,5 ngày | Thấp |
| X7 | Hiện Screen seconds ở các biểu đồ khác trên dashboard (Exposure Quality by Brand, pie) | Mới có ở bảng báo cáo; các biểu đồ vẫn dùng giây có floor | Quyết định trình bày | 0,5 ngày | Thấp |
