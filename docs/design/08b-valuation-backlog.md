# 08b. Định giá / EMV — việc chưa làm

> Đi kèm [doc 08](08-valuation-emv.md). Phần đã làm nằm ở doc 08 §8 (2026-11-28).
> Chỉ liệt kê việc **chưa làm**: làm gì, vì sao chưa làm, cần gì, khi nào xong.
> Cập nhật lần cuối: 2026-11-28.

| # | Việc | Vì sao chưa làm | Cần gì | Ước lượng | Ưu tiên |
|---|---|---|---|---|---|
| P1 | Monte Carlo P5 / P50 / P95 cho giá trị (W8, §4.6) | Cần khoảng giá trị có nguồn cho audience theo kênh và CPT; chưa có | P2, P3 | 2 ngày | Cao |
| P2 | Bảng CPT / CPM có nguồn theo kênh (Thinkbox, Sky, ITV) thay CPM mặc định 22 không nguồn (W9) | Cần tra và trích nguồn; số thị trường thay đổi theo năm | Tra cứu + người dùng duyệt | 1 ngày | Cao |
| P3 | Audience theo kênh: live TV (BARB), Sky Sports+ / stream, highlight YouTube (views × retention), social impressions (W10) | Cần dữ liệu từ club / kênh; mỗi job hiện chỉ có một số khán giả | Số của club; quyết định mô hình nhiều kênh | 2–3 ngày | Cao |
| P4 | Quality q ≤ 1 công khai (size bão hoà, position nhẹ, SOV, legibility gate) thay VQS (W4) | Trùng doc 06/07; chờ nhãn người | 07b X1, X2; 06b V4 | — | Cao |
| P5 | Category / prime-time: nếu bật thì phải là discount (SOV), không phải uplift (W11) | Chưa có map category và đồng hồ trận; hiện để 1,0 | Map category, đồng hồ trận | 1 ngày | Thấp |
| P6 | Đổi khung tên "EMV" → "Media Value Index (£)" trên báo cáo, Excel, CSV (W12) | Đổi tên hiển thị cho khách là quyết định thương mại; mới đổi KPI theo giây | Người dùng / club duyệt | 0,5 ngày | Trung bình |
| P7 | Kiểm chứng: ~5 giờ nhãn pairwise + survey ~200 người (§5) | Cần người tham gia và ethics (cùng 06b V2) | 06b V2 | 3 ngày + chờ | Trung bình |
| P8 | Sửa hoặc lưu trữ `LOGOS_Exposure_Pricing_Algorithm.md` (research) và notebook pricing cũ, vẫn mô tả công thức per-second / mô hình khác (W13) | Nằm ở repo research, ngoài repo này | Người dùng đồng ý sửa repo research | 0,5 ngày | Thấp |
| P9 | Đánh dấu trên dashboard các analysis trước 2026-11-28 dùng giả định cũ (2,4 triệu không nguồn, highlight ×1,4) | DB có 25 job 2,4 triệu và 8 job highlight; số cũ giữ nguyên | Quyết định chạy lại hay chỉ ghi chú | 0,5 ngày | Trung bình |
| P10 | Bộ lọc / tổng theo tiền tệ khi danh mục có nhiều tiền tệ | Hiện mọi analysis là GBP; nếu có trận USD/EUR, view gộp hiện "(mixed currencies)" nhưng phép cộng và thị phần vẫn cộng lẫn không quy đổi | Chỉ cần khi có trận khác GBP | 0,5 ngày | Thấp |
| P11 | Tiền tệ hiển thị đang được đặt trong lúc render trang dashboard (biến module) | Chạy đúng với một trang dashboard duy nhất; nên chuyển sang prop / context nếu dùng lại component ở trang khác | — | 0,5 ngày | Thấp |
