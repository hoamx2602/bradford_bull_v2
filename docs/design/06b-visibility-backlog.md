# 06b. Visibility & cảm nhận — việc chưa làm

> Đi kèm [doc 06](06-visibility-perception.md). Phần đã làm và số đo nằm ở doc 06 §8 (2026-11-28).
> Chỉ liệt kê việc **chưa làm**: làm gì, vì sao chưa làm, cần gì, khi nào xong.
> Cập nhật lần cuối: 2026-11-28.

| # | Việc | Vì sao chưa làm | Cần gì | Ước lượng | Ưu tiên |
|---|---|---|---|---|---|
| V1 | **Bỏ floor cứng 0,02 và tách confidence khỏi visibility** (W1, W2, W10) | Floor loại 74 % detection [ĐO-DA, 5 clip] và đổi mạnh thị phần giây (KLG 34,3 → 17,6 %, AON 1,5 → 13,1 %); kiểm 30 ca dưới floor: 15 rõ đúng brand, 11 khớp vị trí brand, 4 không đọc được (doc 06 §8.2). Nhưng bỏ nó làm giây ×2,6 và đổi nghĩa "giây". Phải chọn định nghĩa giây cùng doc 07 (Screen / Clean / Episodes, hoặc LES / P_seg của §4), dùng một đường tính cho exposure và AI % location | 2026-11-28: người dùng chọn thêm Screen seconds (doc 07 §8.2) và giữ số cũ, chờ nhãn người (07b X1, X2). Kiểm precision dưới floor trên nhiều clip hơn; đo lại trên trận đầy đủ | 2 ngày | Cao |
| V2 | Hồ sơ ethics (University of Bradford) cho nghiên cứu với fan | Cần người dùng/giảng viên nộp; chờ 2–4 tuần | Người phụ trách nộp hồ sơ | 0,5 ngày + chờ | Cao (đường găng của V4) |
| V3 | App nghiên cứu: jsPsych + virtual chinrest + 4AFC + so sánh cặp (ASAP) + WebGazer | Chỉ có ý nghĩa khi V2 được duyệt | V2 | 4 ngày | Trung bình |
| V4 | Study A (ngưỡng nhận diện), B (so sánh cặp), C (gaze webcam), D tuỳ chọn (recall, familiarity) | Cần người tham gia (25–30 fan mỗi study) và stimulus từ trận ngoài M01–M08 | V2, V3; video trận held-out (máy Windows) | 5 ngày + thời gian tuyển | Cao (nền cho mọi tham số VQS) |
| V5 | `visibility_v2.py` sau feature flag: L (góc nhìn, độ lệch tâm so với điểm nhìn), O, Q, điểm nhìn cấp 1 (tâm khối người) | Viết được với prior từ tài liệu, nhưng chưa kiểm chứng thì chỉ là giả thuyết; đổi số báo cáo | V4 để fit; quyết định V1 | 3 ngày | Trung bình |
| V6 | Che khuất O_i bằng mask người + thứ tự độ sâu | Cần model seg (04b T4) | 04b T4 | 1 ngày | Thấp |
| V7 | Q_i: chuẩn hoá `f_sharp` (đã ghi từ doc 01) theo phân phối crop sạch cùng brand, tương phản ΔE | Hệ số chỉ có ý nghĩa khi fit trên nhãn người (Study A) | V4 | 1 ngày | Thấp |
| V8 | Hiệu chỉnh π = P(đúng brand) theo class, báo cáo tách khỏi visibility | Trùng 02b L4 (cần nhãn match val) | 02b L4 | 1 ngày | Trung bình |
| V9 | Benchmark UNISAL / ViNet trên MPS cho điểm nhìn cấp 2 | Chỉ cần nếu Study C cho thấy proxy hình học không đủ | V4 (Study C) | 2 ngày | Thấp |
| V10 | Lớp impact tách riêng: clutter, ngữ cảnh (replay / kịch tính), familiarity (trần ±15 %) | Clutter cần detector logo class-agnostic; familiarity cần khảo sát (Study D) | auto_label SAM3 PoC; V4 | 2 ngày | Thấp |
| V11 | Đưa hằng số visibility (σ vị trí 0,3·W, OBB) vào `Settings` | Không đổi số; chỉ cần khi chạy phân tích độ nhạy hoặc V5 | — | 0,5 giờ | Thấp |
