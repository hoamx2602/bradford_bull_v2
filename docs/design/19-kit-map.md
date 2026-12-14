# 19. Bản đồ kit: phần trăm trên ảnh kit, section do người dùng vẽ

Trạng thái 2026-12-12: backend, dashboard, test xong.

## 1. Yêu cầu

CLB muốn báo cáo giống slide ngành: ảnh kit, box đánh dấu từng vị trí, mỗi vị trí một thẻ số và mũi tên
tăng giảm. Ảnh phải đúng kit của trận (nhà hoặc khách). Đơn vị là **phần trăm, không có tiền**. Section
do người dùng tự vẽ và đặt tên, lưu một lần cho mỗi kit.

## 2. Section

- Section = tên + box + các slot của registry nằm trong box. Số đo đi qua slot, vì detector nhận ra
  brand chứ không nhận ra "ngực áo"; một box không gắn slot thì không có số.
- Box lưu theo tỉ lệ ảnh (0 đến 1), nên đúng ở mọi cỡ màn hình.
- Một slot chỉ thuộc một section, nếu không sẽ bị đếm hai lần. Tên không được trùng.
- Mặc định nằm trong `club.yaml` (`kits.<kit>.layout`). Trang **Kit Setup** lưu bản của người dùng vào DB
  (`app_settings`, key `kit_layouts`), bản này được ưu tiên; nút Reset quay về mặc định.
- Mỗi phiên bản kit (theo `valid_from` của pack) có layout riêng. Giữa các trận, section ghép với nhau
  **theo tên**, nên muốn so nhiều mùa thì giữ nguyên tên.

## 3. Con số (`pipeline/kit_map.py`)

| Số | Nghĩa |
|---|---|
| Share | quality seconds của section ÷ của mọi sponsor trên kit, kể cả vị trí chưa vẽ. Thêm hay xoá box khác không làm đổi số này |
| On screen | phần thời lượng video có logo của section |
| Alone on screen | phần thời gian lên hình mà không có sponsor khác trên kit |
| Average, max | một trận: của các trận đầy đủ khác cùng kit. Season: share là trung bình, kèm trận cao nhất |
| Mũi tên | thay đổi tương đối so với trung bình đó, so với mùa trước, hoặc so với tỉ trọng của vị trí trong báo cáo của giải (doc 17) |

- Chỉ so các trận phân tích bằng **cùng một model** (`detector.sha256`). Khác model thì chênh lệch có thể do
  recall, không phải do trận đấu. Số trận bị loại được ghi ở phần Notes.
- So với giải chỉ khi section chứa trọn một vị trí của báo cáo.
- Trung bình dưới 1 % thì không tính mũi tên.

## 4. Giới hạn

- Mũi tên so với giải gồm cả sai số recall theo brand, và báo cáo của giải đo bằng phương pháp khác. Chỉ
  dùng để tham khảo, chưa dùng để kết luận một vị trí mạnh hay yếu.
- Class của model production là logo kit nhà, không có Floor Tonic, nên Jersey Front của kit khách sẽ là
  "not seen" cho tới khi có model nhận được logo này.
- Dữ liệu ngày 2026-12-12 mới có **một** trận đầy đủ chạy bằng model production, nên average và max
  chưa có trên dữ liệu thật; phần này mới kiểm bằng dữ liệu tổng hợp.
- Kit mới cần pack mới ở Registry (ảnh + bảng brand và slot). Kit Setup không tải ảnh lên.
