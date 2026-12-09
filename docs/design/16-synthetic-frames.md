# 16. Frame giả: vẽ logo lên cầu thủ trong frame thật

> Nhánh `feat/generic-platform`, ngày 2026-12-09. Nối tiếp [doc 15](15-synthetic-kit-logos.md) (bước 1: logo bẻ cong trên mảnh vải). Đổi hướng theo review 05; sửa theo review 06 (`bradford_bulls_research/notes/2026-12-09_review-0{5,6}-*.md`).
>
> **Mục tiêu:** tạo dữ liệu train cho một localizer "logo" một class, sao cho model train trên đó detect được logo trên frame trận đấu thật. Chưa train model nào. Model RF-DETR cũ không bị động tới (chỉ chạy suy luận để kiểm tra).
>
> **Kết quả [ĐO-DA]:** 65 frame từ 5 clip chẩn đoán cho 122 logo có nhãn. 388 bản in yếu và mọi vùng không dùng được nằm trong **mask ignore** (trung vị 24 % diện tích frame). Không positive nào nằm trọn trong ignore (review 06: 86 %). Mép logo vẽ so với mép logo thật: AUC 0,63 (vùng sơn cũ: 0,81). Chưa đo được việc model train trên dữ liệu này có detect được trên frame thật hay không: cần tập đánh giá có nhãn (§6).

## 1. Nằm ở đâu

| Phần | Đường dẫn |
|---|---|
| Cầu thủ: mask, keypoint, thân, tay; người thấy nhưng không dùng được | `backend/app/generic/synth/people.py` |
| Phân tích áo (trong sân, da trần, vải, ánh sáng, bản in thật), dựng nhãn và mask ignore | `backend/app/generic/synth/frame_render.py` |
| Xoá bản in thật, sọc, hạt vải, độ nét | `backend/app/generic/synth/erase.py` |
| Bố cục slot, chiếu bản in lên thân, trộn, khớp độ mờ | `backend/app/generic/synth/printing.py` |
| Mask ignore → COCO RLE | `backend/app/generic/synth/coco.py` |
| Chuỗi broadcast cho cả frame | `backend/app/generic/synth/degrade.py` |
| Thống kê độ thật (không nhãn) | `backend/app/generic/synth/realism.py` |
| Test cơ chế | `backend/tests/test_generic_frame_render.py` |
| CLI | `backend/scripts/synth_frames.py` → `DATA_ROOT/datasets/synth_frames_2026-12-09/` (`images/`, `ignore/*.png`, `annotations.json` COCO, `review/`, `summary.json`) |
| Tham số | `GENERIC_SYNTH_*` trong `backend/.env.example` (nhóm "frames") |
| Script đo của review 06 → 07 | `bradford_bulls_research/notes/2026-12-09_review-07-scripts/` |

Footage nền: clip A, D, E, G, H (clip chẩn đoán của doc 14). **Clip C và F không dùng**, để dành cho đánh giá.

## 2. Cơ chế

Một detector học bất cứ dấu hiệu nào tách được positive khỏi phần còn lại của frame. Vẽ lên cầu thủ trong frame thật thì cỡ, góc nhìn, chuyển động, che khuất và vùng xung quanh đều lấy từ footage; chỉ phần in là giả. Phần còn lại của cơ chế nhằm hai việc: không để lại logo thật nào mà không có nhãn, và không để lại dấu vết nào chỉ có ở chỗ có nhãn.

1. **Tách lớp** (`people`). Mask từng người (YOLO11x-seg), 17 keypoint (YOLO11x-pose), ghép theo IoU như engine body-seg. Hướng áo: nhìn từ trước thì vai trái của người mặc nằm bên phải ảnh. Người có mask hoặc skeleton nhưng không ghép đủ tin cậy (xuống tới conf 0,15) được trả riêng, để thành ignore.
2. **Chọn áo dùng được** (`analyse`). Một người bị loại (cả người thành ignore) khi:
   - không thấy đủ vai và hông, hoặc vai < 14 px;
   - **ngoài sân**: vùng đất quanh chân (1/3 dưới của box, mở rộng nửa bề ngang mỗi bên, trừ pixel người) có < 25 % là cỏ. Đo trên dải ngay dưới chân thì sai, vì chỗ đó hay bị cầu thủ khác hoặc đồ hoạ che;
   - **da trần**: màu thân gần (CIELAB < 12) với màu da của **chính người đó** (mặt hoặc cẳng tay). Áo hổ phách, vàng, kem nằm trong dải "màu da" chung, nên chỉ khi không thấy da của người đó mới dùng dải chung;
   - vải chiếm < 45 % thân, hoặc "bản in" chiếm > 30 % thân (hoạ tiết dày mà phép tách sọc không chắc).
3. **Tìm bản in thật** (`erase.print_components`).
   - Vải = pixel cùng hướng màu với màu chủ đạo và đúng độ sáng mà bản đồ ánh sáng dự đoán (±20 %). Ánh sáng và vải ước lượng xen kẽ hai vòng: mực xám trên áo trắng kéo ánh sáng xuống ở chỗ in và sẽ lọt thành "vải bị bóng".
   - Pixel không phải vải là **sọc** nếu mảng chạy từ mép tới mép phần áo nhìn thấy (cả hai đầu chạm biên áo, tay hoặc người che) và dài ≥ 0,25 thân. Sọc, hoop, chevron, viền giữ nguyên. Còn lại là bản in, dù chữ rộng và dính nhau.
   - Các nét gần nhau hơn 0,06 bề ngang vai gộp thành một bản in, lấy cả đường bao đã lấp lỗ.
4. **Xoá** (`erase.erase`). Inpaint vùng bản in, nới thêm max(4 px; 0,015 vai) để lấy hết mép mềm. Sau đó thêm hạt vải: nhiễu tương quan có độ lệch cao tần bằng của vải (ước lượng bằng MAD). Bản cũ chỉ xoá pixel không phải vải nên để lại chữ đọc được (§5). Lưng có thể được vẽ lại số áo; vết xoá giả (không in gì) được thêm ở chỗ khác, làm mẫu âm.
5. **Đặt slot** (`printing.layout`). Các brand của Club Pack ở slot của nó theo hướng nhìn, xê dịch ±0,04 thân. 50 % cầu thủ được chia logo vào slot áo ngẫu nhiên của giải, để vị trí trên thân không thành dấu hiệu. Cỡ bằng 60–100 % diện tích tối đa của slot trên thân danh nghĩa 45 × 50 cm [SL].
6. **In** (`printing`).
   - 85 % lượt in bỏ tấm nền của file logo (ô, huy hiệu) và chỉ in phần mực. File logo của nhà tài trợ thường có ô nền, trên áo thì hiếm.
   - 60 % in một màu mực tương phản nhất với áo; còn lại dùng màu của file nếu đọc được.
   - Bẻ cong và nếp gấp (`kit_paste.surface`), chiếu bằng homography vai–hông, lấy ánh sáng của áo.
   - Độ mờ được chọn để **độ nét bằng bản in thật gần nhất trên chính người đó** (đo từng nét), nếu không có thì lấy trung vị của frame, cuối cùng mới dùng khoảng 1–2 px.
   - Chỉ vẽ lên pixel của chính người đó, không đè lên tay hay bàn tay (pixel gần màu da của người đó hơn màu áo). Ai đứng trước thì mask đã thuộc về người đó, nên che khuất có sẵn.
7. **Chuỗi broadcast cho cả frame** (`degrade`): resample 0,6–1× rồi H.264 4:2:0 với CRF 23–33. Logo và nền chịu cùng một chuỗi.

## 3. Quy ước nhãn

Áp dụng cho cả dữ liệu giả lẫn nhãn người sau này. Các ngưỡng là [SL], cần chốt cùng người gán nhãn.

| Mục | Quy ước |
|---|---|
| Class | Một class `logo`: logo nhà tài trợ, huy hiệu, logo hãng may **in trên trang phục cầu thủ**. Biển quảng cáo, LED, đồ hoạ của đài, khán đài là **nền**. |
| Box | Ôm sát **phần nhìn thấy** của logo. |
| Positive | Thấy ≥ 40 % logo **và** cạnh ngắn ≥ 8 px ở frame gốc **và** ≥ 10 px ở input của detector (cạnh dài frame → 896) **và** mực đổi màu áo ≥ 25 (khoảng cách RGB trung bình). |
| Ignore (mask, `iscrowd=1` + RLE, và `ignore/*.png`) | Người không dùng được (§2 bước 2) hoặc thấy mà không ghép được. Trên người đã dùng: tay, hai bên ngoài thân, dưới hông (logo thật còn ở đó). Bản in giả dưới ngưỡng positive. Chỗ logo thật đã xoá mà không có logo mới đè lên (có thể còn bóng). |
| Nền | Mọi thứ còn lại: phần thân đã dùng, sọc, số áo, vết xoá giả. Mask ignore không bao giờ phủ lên positive hay phần còn lại của thân đã dùng, nên FP ở đó vẫn bị phạt. |

Trainer phải bỏ loss của dự đoán chưa ghép GT có tâm nằm trong mask ignore, chứ không coi đó là nền. Chưa có trainer làm việc này (bước 2).

## 4. Đầu ra hiện tại [ĐO-DA]

`scripts/synth_frames.py`, mặc định: 5 clip, cứ 2 giây lấy một frame, seed 0.

| | Giá trị |
|---|---|
| Frame | 65 |
| Logo có nhãn | 122: back_upper 38, back_lower 31, chest_main 28, collar 21, khác 4 |
| Bản in yếu (vào ignore) | 388. Lý do chính: < 10 px ở input 896 (77 % bản in trong lần chẩn đoán đầu, 15 frame) |
| Mask ignore | trung vị 24 % diện tích frame (p10 5 %, p90 53 %), 2.586 mảnh |
| Cạnh ngắn logo (10/50/90 %) | 18 / 26 / 39 px ở frame gốc; 10,5 / 14,5 / 21,7 px ở input 896 |
| Phần nhìn thấy (10/50/90 %) | 0,6 / 0,9 / 1,0 |

Ít logo hơn bản review 06 (590) vì ngưỡng ≥ 10 px ở input, kiểm tra mực, và chỉ dùng áo làm sạch được. Ở các clip góc rộng (A, D, E) phần lớn cầu thủ quá nhỏ: dữ liệu ở đó chủ yếu là ignore. Muốn thêm logo thì thêm footage (cận cảnh, nhiều trận), không hạ ngưỡng.

## 5. Kiểm tra độ thật (không nhãn) [ĐO-DA]

Script: `bradford_bulls_research/notes/2026-12-09_review-07-scripts/`. Mẫu chẩn đoán: 15 frame (3 mỗi clip).

| Kiểm tra | Review 06 | Bây giờ | Mục tiêu |
|---|---|---|---|
| Positive nằm trọn trong ignore | 86 % | 0 % (phủ trung bình 6 %) | ≈ 0 |
| Mép logo vẽ vs mép logo thật, AUC patch 24 px (`seam2`) | 0,81 (viền tấm sơn vs cạnh bất kỳ) | 0,63 | ≤ 0,6 |
| Vùng vẽ lệch sắc độ > 10 Lab (`colour`) | 13 % | 8 % | < 3 % |
| Độ hạt bên trong vùng xoá / vải quanh logo, từng pixel (`erase_auc`) | – | 0,48 / 0,63 | ≈ 1 |
| Độ nét giả/thật cùng cỡ 16–64 px theo clip (`sharp_clip`) | 1,38 (G 1,70) | H 0,93 (n 42); A, E, G 0,6–0,7 (n 3–5) | 0,9–1,1 |
| Tương phản giả/thật, clip H | – | 1,40 | ≈ 1 |

- **Vùng xoá vẫn phân biệt được với vải trơn** (AUC patch 0,68 khi chỉ xoá). Ở mức pixel, vùng xoá còn mịn hơn vải một chút. Phần lớn AUC đến từ bối cảnh: patch đặt ở chỗ in thường có sọc và logo bên cạnh, còn vải đối chứng thì lấy xa mọi bản in. Chưa tách được hết hai yếu tố này.
- **Kiểm tra ghép cặp bằng RF-DETR cũ** (`rerender.py`, 39 logo thật nó bắt được ở conf ≥ 0,7, trên thân dùng được). Ở conf 0,5:
  - sau khi xoá nó vẫn bắn ở **12/39**. Bản cũ chỉ xoá nét: 45/58 ở conf 0,1. Vì vậy chỗ đã xoá được đưa vào ignore (§3);
  - sau khi vẽ lại cùng brand, cùng chỗ, cùng cỡ: **14/39**, so với 39/39 ở logo gốc.
  - Model này là closed-set, học đúng bản in thật của 16 brand. Nên đây là chỉ báo về độ giống, không phải giới hạn của detector mới.
- Recall của RF-DETR cũ trên positive giả ở conf 0,1: 0,05 / 0,16 / 0,33 cho 16–24 / 24–48 / ≥ 48 px. Review 06 đặt mục tiêu ≥ 0,5 cho 24–48 px, **chưa đạt**. Hai nguyên nhân đã thấy: tương phản cao hơn thật (mực đen, đậm) và nét chữ dày hơn bản in thật.

## 6. Phạm vi: chưa kiểm

- **Chưa train, chưa có tập đánh giá có nhãn.** Bộ nhãn cũ (584 ảnh, 1.903 box, chỉ logo Bradford áo nhà) nằm trên máy Windows. Chạy các nhóm so sánh của review 05 (chỉ thật, dán phẳng, giả đầy đủ, giả rồi fine-tune), chốt trước khi chạy.
- **Mọi ngưỡng ở §2–§3 là [SL]**, chỉnh trên 5 clip chẩn đoán. Riêng ngưỡng "bản in > 30 % thân" mới xem phân bố (p90 0,25, loại 4/50 thân); các ngưỡng khác chưa có phân tích độ nhạy.
- **Bản in giả còn tương phản và đậm hơn bản in thật** (§5). Chưa mô phỏng màu mực của từng CLB (thường xanh than, không đen tuyền), và chưa mô phỏng việc mực bị nén nhạt.
- **Xoá chưa sạch hết:** khoảng 1/3 logo thật xoá xong vẫn bị RF-DETR cũ nhận ra ở conf 0,5. Đã cho vào ignore, nhưng mất mẫu âm ở những chỗ đó. Sọc kết thúc giữa áo (không chạm biên) bị coi là bản in; nếu nhiều thì cả áo bị loại.
- **Mới chỉ thân áo.** Logo ở vai, tay áo, quần, tất chưa được vẽ, và các vùng đó là ignore.
- Chỉ dùng logo của Bradford (16 brand). Review 05 khuyên thêm logo nguồn khác, và loại 16 brand này khỏi lần train dùng để đánh giá.
- Chỉ có 5 clip chẩn đoán làm nền, đều là áo nhà Bradford hoặc đội khách cùng đài. Clip C và F để dành cho đánh giá.

## 7. Việc tiếp

1. Hạ khoảng cách bản in giả/thật: màu mực theo kit (lấy từ bản in thật vừa xoá trên cùng áo), nét mảnh hơn, mực nhạt do nén. Đo lại bằng `rerender.py` (mục tiêu: RF-DETR cũ nhận lại ≥ 30/39 ở conf 0,5) và `sharp_clip.py`.
2. Lấy bộ nhãn từ máy Windows, chốt quy ước §3 với người gán nhãn, dựng tập đánh giá trên trận held-out.
3. Đo giới hạn độ phân giải trước khi train: chạy model trên crop theo từng cầu thủ so với cả frame (review 05).
4. Train 4 nhóm so sánh (máy GPU, thư mục riêng), mỗi nhóm ít nhất 2 seed, đo recall theo cỡ, theo slot và theo mức che.
