# 05b. Body zones / location — việc chưa làm

> Đi kèm [doc 05](05-body-zones-pose.md). Phần đã làm và số đo nằm ở doc 05 §8 (2026-11-28).
> Chỉ liệt kê việc **chưa làm**: làm gì, vì sao chưa làm, cần gì, khi nào xong.
> Cập nhật lần cuối: 2026-11-28.

| # | Việc | Vì sao chưa làm | Cần gì | Ước lượng | Ưu tiên |
|---|---|---|---|---|---|
| K1 | Bảng `kit_slots` theo (CLB, mùa, kit) và UI Location → Brand → Slot; rule tách brand ở ≥2 vị trí (Ellgren ngực / tất) (§4.1) | Cần quy định kit / hợp đồng từ club; seed hiện chỉ có Ellgren ở tất | Quy định kit 2026 từ club | 1,5 ngày + 0,5 ngày rule | Trung bình |
| K2 | Location không có số: Sleeve 1 (Lawrence, detector không có class), Shorts Front (`cedar_court` vs class `cch`) | Cần club xác nhận Cedar Court = `cch` và vị trí Lawrence; train class Lawrence là việc của doc 02. **2026-12-09 (doc 13 §5):** file `logos/4 - ChadLaw1.png` là "Chadwick Lawrence", cùng logo ở vai phải trên ảnh kit, nên `lawrence` gần như chắc là class `chadlaw` đã có; câu hỏi gửi club thu hẹp lại, sửa = 2 alias | Trả lời của club (cùng 02b L3) | 0,5 ngày | Trung bình |
| K3 | Cờ `slot_conflict` khi pose tin cậy đặt logo ở vùng không thể với brand đó → REVIEW (§4.1 mục 4) | Vùng thô của pose chỉ đúng 78–80 %, nên chỉ có ích khi có bucket REVIEW và verifier | Doc 04 T11 (bucket), 02b L1 (verifier) | 0,5 ngày | Thấp |
| K4 | Audit B1–B3 (slot theo bảng tra so với pose; Ellgren; precision của cờ) | Cần nhãn người, gộp với phiên audit doc 04 E2 | ~45 phút nhãn | 0,5 ngày | Trung bình |
| K5 | Hình body 3D / overlay tô theo `kit_slots` thay vì pose | Phụ thuộc K1 | K1 | 0,5 ngày | Thấp |
| K6 | Location breakdown chưa dùng `durSec` từng detection (lấy của fact đầu, gap 2,5 × dt) | Trùng 03b M9 | Dùng lại `exposure._brand_frames` | 0,5 ngày | Trung bình |
| K7 | Analysis cũ chỉ có facts cho detection pose gán được vùng | Facts mới lưu mọi detection live từ 2026-11-28. Khác biệt nhỏ: trên 32 analysis cũ, số facts ≈ số detection team filter giữ (lệch ≤ 0,3 %) | Chạy lại nếu cần số Location so được tuyệt đối | — | Thấp |
| K8 | Bỏ hẳn pose khỏi pipeline số liệu | Pose còn dùng cho `bodyZones` (hình 3D) và cho team filter (crop thân áo, doc 04). Slot pose sai 40–50 % (Z2–Z5) chỉ còn ảnh hưởng hình 3D | K5; quyết định của doc 04 về pose cho team filter | 0,5 ngày | Thấp |
| K9 | Xem lại β của AI Adjusted (mặc định 0,5) | β được chọn khi AI % còn sai cấu trúc (Z1); cần "Human AI %" người nhập (B4) để chọn lại. DB hiện có 0 giá trị | Người nhập Human AI % cho vài trận | 0,5 ngày + nhãn | Trung bình |
| K10 | `bradford_bulls_deliverables/scripts/export_club_evidence.py` còn import `compute_zone_detail` (đã bỏ) | Nằm ở repo deliverables (git local), ngoài phạm vi commit này | Port sang `compute_location_detail` hoặc đánh dấu script cũ, khi dựng lại bằng chứng cho club | 0,5 giờ | Thấp |
