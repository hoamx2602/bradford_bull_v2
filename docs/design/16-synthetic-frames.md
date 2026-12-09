# 16. Frame giả: vẽ logo lên cầu thủ trong frame thật

> Nhánh `feat/generic-platform`, ngày 2026-12-09. Nối tiếp [doc 15](15-synthetic-kit-logos.md) (bước 1: logo bẻ cong trên mảnh vải). Đổi hướng theo review 05 (`bradford_bulls_research/notes/2026-12-09_review-05-cv-detection-synth-data.md`).
>
> **Mục tiêu:** tạo dữ liệu train cho một localizer "logo" một class, sao cho model train trên đó detect được logo trên frame trận đấu thật. Chưa train model nào. Model RF-DETR cũ không bị động tới.
>
> **Kết quả [ĐO-DA]:** 65 frame từ 5 clip chẩn đoán cho 590 logo có nhãn và 1.510 vùng bỏ qua. Ở cùng cỡ logo và cùng kiểu nền áo, tương phản, độ nét và độ bão hoà của crop giả nằm trong khoảng ±20 % so với crop thật (§5). Chưa đo được việc model train trên dữ liệu này có detect được trên frame thật hay không: cần tập đánh giá có nhãn (§6).

## 1. Nằm ở đâu

| Phần | Đường dẫn |
|---|---|
| Cầu thủ: mask, keypoint, thân, tay | `backend/app/generic/synth/people.py` |
| Sơn lại áo, đặt slot, in logo, nhãn | `backend/app/generic/synth/frame_render.py` |
| Chuỗi broadcast cho cả frame | `backend/app/generic/synth/degrade.py` |
| Thống kê độ thật (không nhãn) | `backend/app/generic/synth/realism.py` |
| Test cơ chế | `backend/tests/test_generic_frame_render.py` |
| CLI | `backend/scripts/synth_frames.py` → `DATA_ROOT/datasets/synth_frames_2026-12-09/` (`images/`, `annotations.json` COCO, `review/`, `summary.json`) |
| Tham số | `GENERIC_SYNTH_FRAME_*`, `_TORSO_CM`, `_SLOT_FILL`, `_TORSO_MARGIN`, `_LIGHT_WINDOW`, `_ARM_WIDTH`, `_MIN_SHOULDER_PX`, `_MIN_VISIBLE`, `_MIN_BOX_PX`, `_PRINT_BLUR_PX`, `_BLANK_SHARE`, `_BAND_SHARE`, `_NUMBER_SHARE`, `_FRAME_SCALE`, `_CRF` |

Footage nền: clip A, D, E, G, H (clip chẩn đoán của doc 14). **Clip C và F không dùng**, để dành cho đánh giá.

## 2. Cơ chế

Một detector học bất cứ dấu hiệu nào tách được positive khỏi phần còn lại của frame. Logo dán trên mảnh vải tự tạo mang theo cỡ, góc, nền và cách hoà trộn riêng, khác với frame thật. Vẽ lên cầu thủ trong frame thật thì cỡ, góc nhìn, chuyển động, che khuất và vùng xung quanh đều lấy từ footage; chỉ phần in là giả.

Với mỗi cầu thủ thấy được thân (đủ hai vai, hai hông theo pose):

1. **Tách lớp** (`people`): mask từng người (YOLO11x-seg), 17 keypoint (YOLO11x-pose), ghép theo IoU như engine body-seg. Hướng áo lấy từ tay thuận: nhìn từ trước thì vai trái của người mặc nằm bên phải ảnh.
2. **Sơn lại áo** (`reskin`): vùng thân giữa vai và hông, trừ hai tay, được sơn bằng màu chủ đạo của chính áo đó.
   - Ánh sáng lấy từ những pixel cùng màu vải, chỗ trống (logo, sọc) được nội suy từ xung quanh. Nếp gấp và bóng giữ lại, logo thật thì mất.
   - Lý do: logo thật trên áo mà không có nhãn sẽ dạy model rằng "logo thật là nền". Đây là rủi ro số 1 của review 05.
   - Một số áo được vẽ lại dải màu (hoop/chevron) lấy từ màu kit, và số áo ở lưng. Cả hai là mẫu âm khó.
   - 15 % cầu thủ được sơn lại mà không in logo. Như vậy vết sơn không thành dấu hiệu của logo.
3. **Đặt slot** (`layout`): các brand của Club Pack ở đúng slot trên áo theo hướng nhìn.
   - Vị trí lấy theo vùng pose của slot (cùng tỉ lệ dọc thân như `bodyzones`). Patch cổ áo đặt sát cổ.
   - Cỡ bằng 60–100 % diện tích tối đa của slot trong League Pack, trên một thân danh nghĩa 45 × 50 cm [SL].
4. **In** (`print_logo`): logo uốn theo hình trụ và nếp gấp (`kit_paste.surface`), chiếu lên thân bằng homography vai–hông. Logo lấy ánh sáng của áo và được làm mờ quang học.
   - Logo chỉ được vẽ lên pixel của chính cầu thủ đó, không bao giờ vẽ đè lên tay.
   - Ai đứng trước thì mask đã thuộc về người đó, nên che khuất có sẵn mà không phải mô phỏng.
5. **Chuỗi broadcast cho cả frame** (`degrade`): resample 0,6–1× rồi H.264 4:2:0 với CRF 23–33. Logo và nền chịu cùng một chuỗi, nên độ nét hay mức nén không trở thành dấu hiệu của nhãn.

## 3. Quy ước nhãn

Áp dụng cho cả dữ liệu giả lẫn nhãn người sau này. Các ngưỡng là [SL], cần chốt cùng người gán nhãn.

| Mục | Quy ước |
|---|---|
| Class | Một class `logo`: logo nhà tài trợ, huy hiệu, logo hãng may **in trên trang phục cầu thủ** (áo, quần, tất). Biển quảng cáo, LED, đồ hoạ của đài, logo trên khán đài là **nền**. |
| Box | Ôm sát **phần nhìn thấy** của logo, không đoán phần bị che. |
| Positive | Thấy ≥ 40 % logo (`MIN_VISIBLE`) **và** cạnh ngắn của box thấy được ≥ 8 px ở độ phân giải gốc của frame (`MIN_BOX_PX`). |
| Bỏ qua (`iscrowd=1`) | Logo dưới hai ngưỡng trên. Toàn bộ cầu thủ không sơn lại được (không thấy thân, vai < 14 px). Trên cầu thủ đã sơn lại: hai tay, hai bên vai/tay áo, phần dưới hông (quần, tất), vì logo thật còn ở đó. |
| Nền | Mọi thứ còn lại, kể cả số áo và dải màu. |

Model train phải **bỏ qua** vùng `iscrowd=1` khi tính lỗi, chứ không coi là nền. Nếu trainer không hỗ trợ việc này thì phải xử lý trước khi train (bước 2), không được bỏ ngang.

## 4. Đầu ra hiện tại [ĐO-DA]

`scripts/synth_frames.py`, mặc định: 5 clip, cứ 2 giây lấy một frame, seed 0.

| | Giá trị |
|---|---|
| Frame | 65 |
| Logo có nhãn | 590: chest_main 81, chest_upper_r 52, collar trước 138, collar_back 95, back_upper 116, back_lower 108 |
| Vùng bỏ qua | 1.510 |
| Cạnh ngắn logo (10/50/90 %) | 9 / 18 / 36 px ở frame gốc; 5 / 10 / 20 px ở input 896 |
| Logo bị che một phần | 9,7 % (dưới 80 % nhìn thấy: 4,2 %) |

Logo giả nhỏ hơn crop thật của E0 (trung vị 36 px). Lý do là crop E0 chỉ gồm logo model cũ đã detect được, còn ở đây mọi cầu thủ thấy được thân đều có logo, kể cả cầu thủ ở xa. Ở input 896, phần lớn logo dưới 20 px. Đây chính là giới hạn độ phân giải mà review 05 nêu: dữ liệu giả không sửa được.

## 5. Kiểm tra độ thật (không nhãn) [ĐO-DA]

Ba thống kê của `realism.crop_stats` (tương phản, độ nét ở 48 px, độ bão hoà), lấy trung vị theo bucket cỡ. Chỉ lấy crop có nền áo ít màu (độ bão hoà viền < 60), để so cùng loại áo với crop E0 (áo nhà trắng). Ghi trong `summary.json` → `realism` (`realism.by_size`).

| Cỡ (px) | Giả: tương phản / nét / bão hoà | Thật: tương phản / nét / bão hoà |
|---|---|---|
| 16–32 | 0,19 / 0,14 / 36 (n=109) | 0,21 / 0,15 / 36 (n=169) |
| 32–64 | 0,23 / 0,13 / 33 (n=44) | 0,22 / 0,17 / 35 (n=268) |
| ≥ 64 | 0,26 / 0,35 / 28 (n=5) | 0,33 / 0,25 / 36 (n=65) |

- Trước khi có bước làm mờ quang học, logo giả nét gấp khoảng 2,1 lần thật (0,32 so với 0,15 ở 16–32 px), tương phản gấp khoảng 1,35 lần.
- Độ mờ `PRINT_BLUR_PX` = 1,0–2,0 px được **chỉnh để khớp thống kê của crop thật từ chính 5 clip chẩn đoán**. Ở mức 0,6–1,4 px, logo vẫn nét gấp khoảng 1,2 lần.
- Bucket ≥ 64 px chỉ có 5 mẫu giả nên chưa kết luận được.
- Review 05 đã cho thấy AUC giả/thật trên embedding bão hoà, nên không dùng.

## 6. Phạm vi: chưa kiểm

- **Chưa train, chưa có tập đánh giá có nhãn.** Bộ nhãn cũ (584 ảnh, 1.903 box, chỉ logo Bradford áo nhà) nằm trên máy Windows. Gate và 4 nhóm so sánh (chỉ thật, dán phẳng, giả đầy đủ, giả rồi fine-tune) theo review 05, chốt trước khi chạy.
- Thân danh nghĩa 45 × 50 cm, vị trí slot, độ rộng tay, ngưỡng nhãn: đều là ước lượng [SL]. Chưa có phân tích độ nhạy.
- **Vết sơn lại:** viền vùng sơn theo hình tứ giác, và đôi khi màu chủ đạo bị lệch (bóng, da). Mới chỉ giảm bằng 15 % áo sơn trơn. Chưa đo xem model có học bám vào viền này không.
- **Mới chỉ thân áo.** Logo ở vai, tay áo, quần, tất chưa được vẽ, và các vùng đó đang là vùng bỏ qua.
- Logo của **người không phải cầu thủ** (trọng tài, nhân viên) cũng được vẽ. Theo class thì đúng là trang phục, nhưng cần chốt.
- Cầu thủ mà seg/pose bỏ sót (rất xa, bị che nhiều) vẫn còn logo thật không có nhãn. Ở cỡ đó logo dưới 8 px.
- Chỉ dùng logo của Bradford (16 brand). Review 05 khuyên thêm logo nguồn khác, và loại 16 brand này khỏi lần train dùng để đánh giá.
- Chỉ có 5 clip chẩn đoán làm nền, đều là áo nhà Bradford hoặc đội khách cùng đài. Clip C và F để dành cho đánh giá.

## 7. Việc tiếp

1. Lấy bộ nhãn từ máy Windows, chốt quy ước §3 với người gán nhãn, dựng tập đánh giá trên trận held-out.
2. Đo giới hạn độ phân giải trước khi train: chạy model trên crop theo từng cầu thủ so với cả frame (review 05).
3. Train 4 nhóm so sánh (máy GPU, thư mục riêng), mỗi nhóm ít nhất 2 seed, đo recall theo cỡ, theo slot và theo mức che.
