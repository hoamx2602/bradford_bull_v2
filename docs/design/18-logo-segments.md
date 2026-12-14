# 18. Đoạn video có logo: xem lại detection ở bất kỳ chỗ nào của trận

Trạng thái 2026-12-12: backend, dashboard, test xong. Chưa chạy trên trận đầy đủ.

## 1. Vấn đề

Video có box (`/video`) chỉ dựng `PREVIEW_MAX_FRAMES` khung đầu, khoảng 60 giây, nên phần còn lại
của trận không xem lại được. Cảnh (`scenes`, design/12) thì cố ý chỉ giữ chỗ logo rõ, và không có box.

## 2. Chia đoạn (`pipeline/segments.py`)

- Ranh giới là điểm cắt shot. Shot ngắn gộp tới khi đủ `SCENE_MIN_SECONDS`. Shot dài hơn
  `SCENE_MAX_SECONDS` thì chia đều.
- Giữ **mọi** đoạn có ít nhất một detection, kể cả logo quá nhỏ. Cờ `clear` nói đoạn nào có logo
  đủ lớn để đọc (cùng ngưỡng với cảnh).
- Tính từ facts đã lưu lúc gọi API, đơn vị là giây, nên không phụ thuộc fps lấy mẫu.
- Không có `transnetv2-pytorch` thì không có điểm cắt: đoạn vẫn phủ hết video, nhưng chia đều và có
  thể cắt ngang một shot.
- Id lấy từ thời gian bắt đầu và kết thúc, nên file cũ không bao giờ bị gắn cho đoạn khác.

## 3. Dựng và lưu (`jobs/segment_queue.py`, `jobs/segments.py`)

- Phân tích xong thì mọi đoạn vào hàng đợi, lưu ở `clips/<analysis id>/segment_<id>.mp4`
  (`SEGMENT_AUTO_RENDER`). Một luồng, mỗi lần một đoạn.
- Đoạn người dùng bấm vào được dựng trước. Đoạn nền chờ khi đang có phân tích khác chạy.
- Hàng đợi nằm trong bộ nhớ. Khởi động lại server thì file đã xong vẫn còn; phần thiếu dựng khi bấm
  vào đoạn đó hoặc bấm "Store the rest".
- Detector chạy `SEGMENT_DETECT_FPS` lần mỗi giây. Giữa hai lần, box đi theo hình bằng optical flow.
  Một lần trượt detection không làm mất box.

## 4. Số đo

RTX 4500 Ada, torch 2.15.0+cu132, video ghép từ 5 clip 1080p30, 2026-12-12.

| Phép đo | Trước | Sau |
|---|---|---|
| Dựng một đoạn 13 s, trung bình 13 box mỗi khung | 23,2 s | 6,9 s `[ĐO-DA]` |
| Dung lượng đoạn đó | 42 MB | 4,3 MB `[ĐO-DA]` |

- Thời gian giảm nhờ gọi optical flow một lần cho mọi box thay vì một lần mỗi box. Vị trí box không
  đổi: lệch lớn nhất 0,0 px trên 5.019 box `[ĐO-DA]`. `/video` dùng chung code này.
- Dung lượng giảm nhờ nén lại bằng x264; OpenCV trên Windows tự chọn 25 Mbit/s.
- Video 10 phút 45 giây: phân tích khoảng 9,5 phút, rồi dựng 33 đoạn trong 7 phút, 208 MB `[ĐO-DA]`.
  Trận 95 phút: phân tích khoảng 45 phút, dựng khoảng 1 giờ, 300 đoạn, 2 GB `[SL]`.

## 5. Giới hạn

- Box vẽ mọi thứ detector thấy, kể cả logo trên áo đối thủ. Danh sách brand và số giây của đoạn chỉ
  tính phần phân tích giữ lại cho đội mục tiêu, nên hai bên có thể khác nhau.
- Cần file upload còn trong storage.
- Chưa có cơ chế tự xoá đoạn cũ.
- Chưa kiểm: trận đầy đủ, nguồn xen kẽ (interlaced) 25i, nguồn 50 hoặc 60 fps, kit khách.
- Thời gian và dung lượng đo trên cùng vài clip sân nhà lặp lại; trận thật có thể khác.
