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
| Hồ sơ render của từng video (CRF, màu mực, tương phản) | `backend/app/generic/synth/profile.py`, test `backend/tests/test_generic_profile.py` |
| Chuỗi broadcast cho cả frame | `backend/app/generic/synth/degrade.py` |
| Thống kê độ thật (không nhãn) | `backend/app/generic/synth/realism.py` |
| Test cơ chế | `backend/tests/test_generic_frame_render.py` |
| CLI | `backend/scripts/synth_frames.py` → `DATA_ROOT/datasets/synth_frames_2026-12-09/` (`images/`, `ignore/*.png`, `annotations.json` COCO, `review/`, `summary.json`) |
| Sinh hàng loạt: mỗi lần vẽ một frame là một job có seed riêng; chạy trong nhiều tiến trình, detector người ở tiến trình chính | `backend/app/generic/synth/jobs.py` (`--renders`, `--workers` của `synth_frames.py`) |
| Tập synthetic → tập train RF-DETR: xoá nét trong vùng ignore, chỉ giữ positive, chia train/valid theo video | `backend/app/generic/synth/train_export.py`, CLI `backend/scripts/synth_export_rfdetr.py`, test `backend/tests/test_generic_train_export.py` |
| Train thử trên Colab T4 và đo trên ảnh thật | `training/train_colab_synth_rfdetr.ipynb` |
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
   - vải chiếm < 45 % thân, hoặc "bản in" chiếm > 40 % thân (hoạ tiết dày mà phép tách sọc không chắc).
3. **Tìm bản in thật** (`erase.print_components`).
   - Vải = pixel cùng hướng màu với màu chủ đạo và đúng độ sáng mà bản đồ ánh sáng dự đoán (±20 %). Ánh sáng và vải ước lượng xen kẽ hai vòng: mực xám trên áo trắng kéo ánh sáng xuống ở chỗ in và sẽ lọt thành "vải bị bóng".
   - Pixel không phải vải là **sọc** nếu mảng chạy từ mép tới mép phần áo nhìn thấy (cả hai đầu chạm biên áo, tay hoặc người che) và dài ≥ 0,25 thân. Sọc, hoop, chevron, viền giữ nguyên. Còn lại là bản in, dù chữ rộng và dính nhau.
   - Các nét gần nhau hơn 0,06 bề ngang vai gộp thành một bản in, lấy cả đường bao đã lấp lỗ.
4. **Xoá** (`erase.erase`). Mọi bản in của một áo được xoá trong **một lượt**: xoá từng cái thì hạt bị thêm nhiều lần ở chỗ các lỗ đã nới chồng lên nhau (review 12: hạt vành 3,55, thật 1,92). Inpaint vùng bản in, nới thêm max(4 px; 0,015 vai) để lấy hết mép mềm.
   - **Chất liệu thật của áo.** Phần mịn hơn một Gaussian σ = 0,02 vai (sợi vải, nếp nhỏ, hạt) được chép từ một mảng vải sạch khác trên chính áo đó, đặt lên nền đã inpaint rồi làm mượt ở cùng σ [SL]. Inpaint thay chất liệu bằng mảng phẳng cộng hạt tổng hợp, và model đọc ra mảng phẳng đó: chính nét logo gốc đặt trên vải đã xoá chỉ được nhận ra 24/48 ở ngưỡng 0,5, trên vải thật là 35/48 (review 13). Không có mảng vải sạch đủ lớn thì dùng cách cũ dưới đây.
   - Cách cũ: thêm hạt vải: nhiễu tương quan có độ lệch cao tần bằng của vải **ở vành ngay quanh lỗ**, bắt đầu cách lỗ 5 px để ra ngoài tầm high-pass của mép (ước lượng bằng MAD). Trước đây ước lượng trên cả thân, gồm nếp và mép sọc, nên hạt gấp 2,1× chỗ bản in thật (review 08). Bản cũ chỉ xoá pixel không phải vải nên để lại chữ đọc được (§5). Lưng có thể được vẽ lại số áo; vết xoá giả (không in gì) được thêm ở chỗ khác, làm mẫu âm.
5. **Đặt slot** (`printing.layout`). Chỉ nạp art của brand có slot trên kit đang render (`ClubPack.artwork_on`), nên xáo vị trí không đưa sponsor của áo này sang áo kia. Các brand đó ở slot của nó theo hướng nhìn, xê dịch ±0,04 thân. 50 % cầu thủ được chia logo vào slot áo ngẫu nhiên của giải, để vị trí trên thân không thành dấu hiệu. Cỡ bằng 60–100 % diện tích tối đa của slot [SL].
   - **Toạ độ thân theo đơn vị keypoint.** Tứ giác thân nối các tâm khớp vai và hông, không phải mép áo. Nó rộng 34 cm ở vai, thu về 0,66 lần ở hông, cao 50 cm. Với người đứng thẳng nhìn thẳng, tứ giác rộng khoảng 0,67 lần chiều cao (p75 của 278 thân; trung vị 0,61 khi tính cả người xoay), và hông rộng 0,66 lần vai [ĐO-DA, review 12 `squeeze12.py`]. Thân danh nghĩa 45 × 50 cm trước đây làm mọi logo chỉ còn khoảng 0,57 bề rộng (tỉ lệ khung giả/thật, 14 brand).
   - Ánh xạ thân là **nội suy song tuyến** giữa bốn khớp (`uv_to_px`, ngược lại là `px_to_uv`), không phải homography. Thân thon dần vì cơ thể thon, không phải vì hông ở xa hơn. Homography hiểu độ thon là chiều sâu, nên giãn dọc gần vai và nén dọc gần hông: logo ở v 0,2 chỉ còn khoảng 0,8 tỉ lệ khung (review 12).
6. **In** (`printing`).
   - 85 % lượt in bỏ tấm nền của file logo (ô, huy hiệu) và chỉ in phần mực. File logo của nhà tài trợ thường có ô nền, trên áo thì hiếm.
   - 60 % in một màu mực tương phản nhất với áo; còn lại dùng màu của file nếu đọc được.
   - Bẻ cong và nếp gấp (`kit_paste.surface`), chiếu bằng homography vai–hông, lấy ánh sáng của áo.
   - **Lọc trước khi chiếu** (`printing.prefilter`). File logo rộng 500–3.800 px, trên áo chỉ còn 15–60 px. Phép warp đọc 2×2 điểm cho mỗi px đầu ra, tức là lấy mẫu điểm. Một nét lẽ ra chỉ còn 0,3 px thì hoặc mất, hoặc thành 1 px đặc mực, nên chữ dày, gắt và lốm đốm hơn bản in thật. Với art thử có nét chiếm 20 % diện tích, ở cỡ 40 px nó ra 44 % mực, alpha tối đa 1 [ĐO-DA]. Vì vậy art (dạng premultiplied) được lấy trung bình diện tích về đúng cỡ trên màn hình rồi mới warp: ra 18 % mực, alpha tối đa 0,4. Hệ số 2× vẫn lấy mẫu điểm. Test: `tests/test_generic_compare.py`.
   - Độ mờ được chọn để **độ nét bằng bản in thật gần nhất trên chính người đó** (đo từng nét), nếu không có thì lấy trung vị của frame, cuối cùng mới dùng khoảng 1–2 px.
     - Độ nét đo sau lọc median 3×3. Hạt làm |Laplacian| tăng, mà bản in giả được đo trên vùng đã xoá và thêm hạt, hạt hơn chỗ bản in thật. Không có median thì blur bị chọn quá tay: thật 1,1, chọn tới 1,5–4,5. Có median: chọn đúng ở hạt 2, lệch ≤ 1 bước ở hạt 4 (review 08, `blur_grain.py`) [ĐO-DA].
   - Mép chỗ bị che (tay, người khác, pixel da) được làm mờ cùng bản in, không cắt cứng. Phần làm mờ chỉ nằm phía trong vùng vẽ, kể cả bước lấy mẫu lại màu: bản in nhạt dần về phía mép nhưng không loang sang vật che phía trước. Trước đây nó loang khoảng 2σ lên tay cầu thủ; test "không vẽ lên tay" vẫn qua chỉ vì mẫu da nhầm thành màu áo nên không có gì được vẽ. Da chỉ bị trừ khỏi áo theo mảng rộng ≥ 0,02 vai: trên áo kem, vàng, cam, pixel lẻ gần màu da từng làm thủng bản in.
   - **"Da" phải đi vào từ ngoài áo.** Một mảng màu da trên áo chỉ bị coi là bàn tay hay cẳng tay khi nó nối tiếp ra phần da nằm ngoài thân, trên chính người đó, với ít nhất (0,05 vai)² px. Chỉ chạm dải tay là chưa đủ: viền nửa tối quanh số xanh than cũng chạm dải tay, và 26 % pixel tối trên lưng bị bỏ ngoài vì thế (review 10). Màu da mẫu lấy ở mặt chỉ khi nhìn từ trước; nhìn từ sau thì lấy ở cẳng tay. Mẫu vừa tối (L\* < 25) vừa không đỏ (a\* < 6) không phải da mà là tay áo dài, găng hoặc tóc, và bị bỏ qua [SL] (review 10: mẫu "da" L\* 14–18 làm số áo xanh than bị loại khỏi áo). Chỉ xét a\* thì sai: dưới đèn vàng, cẳng tay thật có a\* < 6, và luật đó làm 57–62 % cầu thủ ở ba clip mất mẫu da (review 11). Với luật hiện tại, 4/40 mẫu bị bỏ, tất cả đều tối và xám hoặc ô liu [ĐO-DA, `skin_share.py`, cache 5 clip]. Phép thử "nối ra ngoài thân" chạy trên mặt nạ da đã mở (opening), nên viền mảnh quanh số áo chạm cẳng tay thật không còn nối số vào tay. Từ sau, keypoint "mũi" rơi vào tóc tối, khiến số áo xanh than bị coi là da: 56 % pixel tối trên lưng không được xử lý, chỉ 24 % được xoá (review 09).
   - Độ nét của bản in giả đo **theo từng mảnh nét** (`piece_sharpness`), giống cách đo bản in thật (từng chữ, từng số). Đo trên cả logo thì |Laplacian|/std khác đo trên một chữ ở cùng độ blur, và blur chọn ra chỉ khoảng nửa giá trị đúng (review 09).
   - **Mục tiêu độ nét lấy từ các mảnh nét thật có bề rộng nét gần với logo vẽ** (×0,5–2), trên cùng cầu thủ; không có thì lấy trung vị mọi mảnh của cầu thủ, rồi của frame. Không lấy bản in gần slot nhất: trên lưng đó thường là số áo, nét dày nên ở cùng độ blur nó đọc nét hơn, và logo vẽ bị blur 2–4,5 px (review 10: acs dưới số được model cũ nhận ra ở conf 0,5 giảm từ 9 xuống 0). Mỗi positive ghi `blur` và `inkSource` vào `annotations.json`.
   - Đổi màu chỉ áp cho màu chính của logo. Phần màu nhấn khác hẳn (tam giác đỏ của acs, mái magenta của Fairway) vẫn giữ sắc của file: đổi cả logo sang xám thì mất chúng (review 09). Nhưng màu nhấn cũng đi qua video như mực chính: chroma ≤ 20, và độ sáng nằm cùng phía với mực so với áo, với tương phản bằng ×0,6–1,2 tương phản của mực [SL]. Dịch L\* bằng độ dịch của màu chính thì đặt vòng mcp và tam giác acs (sáng trong file) ở L\* 75–97, gần như trắng trên áo trắng, còn ∞ của TOPNOTCH ở L\* 1–3 (review 11). Giữ nguyên màu file thì sáng rực hơn mọi màu nhấn thật của Bradford (review 10: p95 C\* 4–18 theo brand).
   - Số áo vẽ lại có nét đậm kiểu chữ khối. Mực lấy từ bản in thật của kit trong video, cỡ số áo (≥ 48 px), cùng bộ lọc với logo; không có thì lấy mọi bản in tham chiếu (`number_ink`). Bản in nhỏ trông sáng hơn vì bị blur hoà vào áo: L\* 44 ở 16–32 px, 25,5 ở ≥ 64 px (review 11). Blur khớp các mảnh nét thật cùng bề rộng. Mực cố định (20, 20, 20) cho số L\* 11, trong khi số thật L\* 27 (review 10).
   - Màu của bản in vẽ (Cr, Cb) được làm mờ thêm 1 px sau một lần 4:2:0 [SL]. Chỉ một lần 4:2:0 thì mép màu vẫn sắc gần bằng mép sáng (tỉ số 0,89–1,06, thật 0,57–0,67; review 10), vì chuỗi phát sóng lấy mẫu lại màu nhiều lần.
   - Màu của bản in qua một lần 4:2:0 (`printing.chroma_420`): footage thật đã qua encoder của đài, nên mép màu mềm hơn mép sáng. Bản in vẽ trên RGB đầy đủ thì giữ mép màu sắc (review 08: tỉ số dốc mép màu/sáng 0,72–0,82 so với 0,57–0,67).
   - Chỉ vẽ lên pixel của chính người đó, không đè lên tay hay bàn tay (pixel gần màu da của người đó hơn màu áo). Ai đứng trước thì mask đã thuộc về người đó, nên che khuất có sẵn.
7. **Chuỗi broadcast cho cả frame** (`degrade`). Logo và nền chịu cùng một chuỗi: CRF lấy từ hồ sơ của video, giữ độ phân giải gốc (bước 8). Không có hồ sơ (`--no-profile`) thì resample 0,6–1× rồi H.264 4:2:0 với CRF 23–33.
8. **Hồ sơ render** (`profile`). Đo trên chính video, không cần nhãn, trước khi sinh; lưu ở `OUT/profiles/<video>.json`. Lý do: khoảng cố định không mô tả video nào cụ thể, và bản in giả đậm hơn bản in thật thì model sẽ học vẻ ngoài đó (review 07).
   - **CRF:** với mỗi keyframe (`ffprobe`), chọn CRF mà libx264 tốn số byte gần nhất với số byte video đã tốn cho chính frame đó. Frame đã giải mã mất chi tiết, nên kết quả lệch về phía nén nhẹ.
   - **Bản in thật:** mỗi bản in tìm được trên áo dùng được (cùng bước 2–3), lấy màu nền áo, màu mực "như nhìn thấy" (nửa nét xa màu vải nhất), độ tương phản Lab so với vòng vải quanh nó (`print_contrast`), cỡ và hình dạng (`shape_of`: tỉ lệ nét/viền ngoài, độ rộng nét/cạnh ngắn).
   - Một bản in chỉ làm tham chiếu khi nó ≥ 16 px, tương phản ≥ 15, và **mực như nhìn thấy gần trung tính** (`neutral`: chroma Lab ≤ 20, tức xanh than, than, trắng).
     - Lý do: không có nhãn thì không phân biệt được mảng có màu trên áo là mực nhà tài trợ hay mảnh viền kit bị tay hoặc mép cắt, nếp gấp, chỗ sáng của áo vàng. Review 08 đo được: trên áo trắng, 44 % "mực" là đỏ của viền; trên áo vàng, 83 % là sắc của chính vải.
     - Lọc theo hình dạng (`shape_of`: độ thưa, độ đậm nét) đã thử và không tách được. Chữ thật sau khi đóng và lấp lỗ cũng gần như đặc (fill trung vị 0,88 so với 0,96 của chevron); chevron chéo thì có nét mảnh so với khung bao [ĐO-DA, `inkpool2.py`].
     - Mực có màu lấy từ chính file logo. Từ hồ sơ chỉ lấy độ sáng của mực sau khi bị video làm nhoè.
     - Logo giữ màu file chỉ khi mực chính của nó nằm cùng phía sáng/tối với bản in thật của video trên áo đó (`ink_side`). Ngược lại, dùng mực một màu ở đúng phía. Trước đây 60 % logo đi đường "file" trên áo tông trung bình bị sai phía (review 13).
     - Trên áo sáng (L\* ≥ 70), mực tham chiếu phải tối hơn áo; trên áo tối (L\* ≤ 30), phải sáng hơn. Ngược lại là chỗ sáng hoặc bóng của vải: review 09 thấy 11 % mực tham chiếu trên áo sáng lại sáng hơn áo, tạo ra TOPNOTCH trắng trên trắng.
     - Trên áo tông trung bình (áo trắng trong bóng, áo đỏ, áo cam), độ sáng của áo không đủ để biết mực nên tối hơn hay sáng hơn. Mực được giữ ở phía mà ≥ 60 % bản in thật trên áo cùng màu trong video đang dùng (`ink_side`). Mực một màu (`mono_ink`) và số áo cũng theo phía này. Trước đây có số trắng và mcp trắng trên áo trắng trong bóng: 27 % số áo ở clip H, 79 % ở clip G (review 12).
     - Mục tiêu tương phản dùng cùng các điều kiện đó, kể cả sàn 15 Lab. Không có sàn thì 27–37 % mục tiêu dưới 15, làm bản in bị nhạt đi rồi bị hạ thành ignore (review 09).
   - **Khi in:** 80 % lượt in dùng một màu mực thật lấy từ áo cùng màu nền (Lab < 20). Rồi tương phản của bản in (đo bằng cùng `print_contrast`) được kéo về một giá trị lấy mẫu từ bản in thật cỡ ×0,5–2 trên áo đó: mạnh hơn thì làm nhạt mực, yếu hơn thì đẩy mực xa màu vải.
     - Mục tiêu ưu tiên bản in thật có độ đậm nét gần với bản vẽ (×0,6–1,6): chữ nét mảnh vốn nhạt hơn chữ nét đậm cùng cỡ (thật: top_notch 22, klg 36 Lab).
     - Chỉ đẩy **độ sáng** (giữ a\*, b\*), tối đa ×1,5, tức là khoảng phần mà lần blur thứ hai lấy đi. Bản trước đẩy cả RGB tới ×6, biến xanh than thành đen và đỏ viền thành một màu đỏ không kit nào có (review 08).
   - **Sau chuỗi nén**, positive có tương phản < 15 Lab thành ignore (`demote_faint`). Điều kiện "positive" ở bước in đo mực trước blur và nén; review 08 thấy 17–32 % positive dưới 15. Màu mực đo được đã bị nhoè và nén một lần, rồi bộ sinh lại làm mờ thêm.

9. **Quần, tay áo, tất** (`limbs`, thêm 2026-12-14). Model chỉ biết logo nằm ở đâu qua positive của nó. Khi chỉ vẽ lên thân, các vùng khác hoặc trống hoặc là ignore, nên model không bao giờ học logo ở đó. Trên 5 trận full, khoảng một nửa số logo model production bắt được nằm ở quần [ĐO-DA, `facts_json` của 5 analysis, phân bố của detector chứ không phải nhãn tay].
   - Mỗi vùng là một tấm tứ giác dựng từ khớp: quần (hông tới ¾ đùi), hai tay áo (vai tới 0,8 cánh tay trên), hai tất (gối tới cổ chân, 0,1–0,8). Tấm dùng lại đúng đường xoá và in của thân áo.
   - Chỉ dùng phần vải cùng màu tấm và những gì nằm lọt trong vải (bản in). Đùi, bắp tay dưới gấu, bàn tay (đĩa quanh cổ tay, `hand_radius`) và vạt áo phía trên nằm ngoài. Tấm được phép chồng lên thân đã xoá, nên bản in vắt qua ranh giới vẫn được xoá (bản thử đầu cắt đôi chữ KLG và in đè lên nó).
   - Không thấy màu da của cầu thủ thì bỏ tấm, vì không phân biệt được đùi trần với vải. Tấm trơn da, ít vải hoặc quá rối cũng bỏ; vùng bỏ vẫn là ignore.
   - Tấm đã xử lý thôi là ignore: bản in thật trong đó được xoá, chỗ xoá vẫn ignore như trên thân.
   - Vị trí logo lấy từ anchor của slot trong league pack (`limbs.ZONE_UV`). Với xác suất `layout_shuffle`, slot hiện brand khác.
   - Tắt bằng `GENERIC_SYNTH_LIMBS=false` để so hai cách. Kích thước tấm (cm) và bề rộng tay, tất là [SL].
   - Biến thể art theo kit: `brands.<id>.kit_logos` trong club pack (Paints & Lacquers: nhà xanh than, khách vàng, đọc từ kit sheet).
   - Test: `tests/test_generic_synth_limbs.py` (người tổng hợp).

## 3. Quy ước nhãn

Áp dụng cho cả dữ liệu giả lẫn nhãn người sau này. Các ngưỡng là [SL], cần chốt cùng người gán nhãn.

| Mục | Quy ước |
|---|---|
| Class | Một class `logo`: logo nhà tài trợ, huy hiệu, logo hãng may **in trên trang phục cầu thủ**. Biển quảng cáo, LED, đồ hoạ của đài, khán đài là **nền**. |
| Box | Ôm sát **phần nhìn thấy** của logo. |
| Positive | Thấy ≥ 40 % logo **và** cạnh ngắn ≥ 8 px ở frame gốc **và** ≥ 10 px ở input của detector (cạnh dài frame → 896) **và** mực đổi màu áo ≥ 25 (khoảng cách RGB trung bình). |
| Ignore (mask, `iscrowd=1` + RLE, và `ignore/*.png`) | Người không dùng được (§2 bước 2) hoặc thấy mà không ghép được. Trên người đã dùng: tay, hai bên ngoài thân, dưới hông, trừ phần đã thành tấm quần, tay áo, tất (§2 bước 9). Bản in giả dưới ngưỡng positive. Chỗ logo thật đã xoá mà không có logo mới đè lên (có thể còn bóng). |
| Nền | Mọi thứ còn lại: phần thân đã dùng, sọc, số áo, vết xoá giả. Mask ignore không bao giờ phủ lên positive hay phần còn lại của thân đã dùng, nên FP ở đó vẫn bị phạt. |

Trainer phải bỏ loss của dự đoán chưa ghép GT có tâm nằm trong mask ignore, chứ không coi đó là nền.

RF-DETR 1.11 bỏ mọi annotation `iscrowd=1` trước khi tính loss (`rfdetr/datasets/coco.py`, `ConvertCoco`). Nếu để nguyên, vùng ignore sẽ thành nền. Nhưng vùng đó chứa logo thật chưa xoá hoặc chưa gán nhãn (người không dùng được, tay, dưới hông), nên detector sẽ học cách **bỏ qua logo thật**. Vì vậy, khi xuất sang tập train (`train_export.py`), **các nét trong mask ignore bị xoá**: chữ, logo, số áo và mép của chúng. Nét là pixel lệch khỏi ảnh mờ cục bộ quá `min_diff` = 10 (khoảng cách RGB); ảnh mờ có σ = 0,002 × cạnh dài, khoảng 4 px ở 1920, tức cỡ một nét chữ. Nét được nới thêm 1 px rồi lấp bằng màu mờ của các pixel không phải nét xung quanh. Da, vải và bóng đổ trơn được giữ nguyên.

- **Bản đầu làm mờ cả vùng ignore** (σ = 0,01 × cạnh dài). Trên tập 2026-12-10, vùng này chiếm trung vị 24 % frame, p90 60 %, tối đa 67 % ở cảnh cận [ĐO-DA, `summary.json`]. Cả cầu thủ thành vệt nhoè, một kiểu ảnh không có trên frame thật, nên đã bỏ.
- **Cái giá còn lại:**
  - Quanh mép tương phản mạnh (viền người trên nền cỏ) có một dải vài pixel bị làm mềm.
  - Logo đặc lớn chỉ bị mềm mép, phần trong còn lại thành một mảng màu.
  - Đồ hoạ của đài nằm trong vùng ignore (watermark) cũng bị xoá.
- **Việc sau:** trainer có ignore thật, tức bỏ loss theo mask; muốn vậy phải sửa matcher, augmentation và phần đo valid của RF-DETR.

Test: `test_generic_train_export.py`. Nét trong mask bị xoá; dải màu trơn và áo phẳng cách xa nét vẫn nguyên; pixel ngoài mask không đổi.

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

### 5.1 Hồ sơ render [ĐO-DA]

`summary.json` → `profiles`. Tương phản (Lab) của bản in thật vs logo vẽ, đo sau chuỗi nén, trung vị:

| Clip | CRF | Bản in thật (số áo) | Thật 16–32 / 32–64 px | Vẽ 16–32 / 32–64 px (n) |
|---|---|---|---|---|
| A | 14 | 290 (39) | 18,1 / 20,8 | 14,0 (10) / – |
| D | 14–16 | 377 (64) | 17,7 / 19,5 | 13,3 (15) / – |
| E | 14 | 424 (44) | 27,9 / 16,1 | 31,9 (15) / 23,9 (5) |
| G | 14 | 214 (24) | 17,7 / 17,6 | – / 11,3 (4) |
| H | 14 | 2.030 (200) | 33,5 / 38,1 | 25,8 (29) / 23,6 (19) |

- **CRF chạm sàn của lưới (14) ở mọi clip.** 5 clip này nén nhẹ (1080p 7,6 Mbps), nên chuỗi thêm vào gần như không làm mất gì. Cách đo lệch về phía nén nhẹ, nên đây là cận dưới.
- **Tương phản:** khớp ở E. Ở H, logo vẽ vẫn nhạt hơn thật khoảng 0,7×. Ở A và D, chênh lệch nằm trong khoảng ±25 %.
- **Kiểm tra bằng RF-DETR cũ:**
  - recall trên logo giả 24–48 px (conf 0,1): 0,16 → **0,35** khi bật hồ sơ;
  - ghép cặp (vẽ lại cùng brand, cùng chỗ, 39 logo): 35/39 (conf 0,1), 24/39 (0,3), 15/39 (0,5). Không hồ sơ: 32 / 23 / 14. Logo gốc: 39/39. Ở mức tin cậy cao, bản vẽ chưa gần bản thật hơn.
- **Tác dụng phụ:**
  - Nén nhẹ theo đúng video làm **vết xoá lộ hơn**: AUC vùng xoá vs vải 0,77 → 0,87. Nén ngẫu nhiên CRF 23–33 trước đây che bớt dấu vết. Vấn đề này đã có từ trước, giờ không còn bị che.
  - Mép logo vẽ vs thật: AUC 0,63 → 0,67.
  - Lệch sắc độ > 10: 8 % → 13 %, do lấy mực tham chiếu từ mảng viền áo (§6).
- Đây là kiểm tra nhất quán trên chính video đã đo, không phải bằng chứng cho video khác.
- **Sau khi lọc art trước khi warp** (§2 bước 6), cùng hồ sơ:
  - ghép cặp: 37 / 30 / **20**/39 ở conf 0,1 / 0,3 / 0,5 (trước là 35 / 24 / 15);
  - recall logo giả 16–24 px: 0,03 → 0,27;
  - recall logo giả 24–48 px: 0,35 → 0,25, chỉ 67 logo nên còn nhiễu.

  Mục tiêu của review 07 là ≥ 25/39 ở conf 0,5, nên vẫn chưa đạt. Tỉ lệ độ đậm nét giả/thật (`metrics.json`) là 0,86 ở cỡ 16–32 px, tức là đã không còn đậm hơn.

### 5.2 Bộ so sánh và người đánh giá bằng mắt

Mỗi lần chạy `synth_frames.py` ghi `OUT/review/compare/` (module `compare`):

| File | Nội dung |
|---|---|
| `brands_NN.jpg` | Theo brand: hàng logo thật (crop E0, gần cỡ nhất) trên hàng logo giả, phóng điểm ảnh gốc cùng một hệ số (nearest), chú thích cỡ, tương phản, độ nét, độ đậm nét |
| `context_NN.jpg` | Logo kèm xung quanh gấp khoảng 3 lần box: áo, nếp, ánh sáng, che khuất |
| `erase_NN.jpg` | Bản in thật trước và sau khi xoá, cùng tỉ lệ |
| `metrics.json` | Trung vị các thống kê không nhãn, giả và thật, theo brand, clip, cỡ; `ratio` = giả/thật |

Độ đậm nét (`realism.stroke_stats`): tách mực bằng Otsu trên khoảng cách Lab tới viền crop, rồi lấy độ rộng nét (2 × trung vị khoảng cách tới nền dọc khung xương) chia cạnh ngắn của mực, cùng tỉ lệ phủ mực.

Bảng ghép theo kiểu cũ (`compare.jpg`) thu mỗi crop về một ô cố định nên che đúng những thứ phân biệt bản vẽ với bản in: độ đậm nét, răng cưa, độ mờ ở cỡ thật. Nó đã được bỏ.

Sau mỗi lần chạy, agent `synth-visual-reviewer` (`.claude/agents/`) đọc các sheet này, chấm 13 khía cạnh (1–5), tìm cơ chế trong code và ghi brief vào `bradford_bulls_research/notes/`.

## 6. Phạm vi: chưa kiểm

- **Train thử lần 1 (2026-12-11), chỉ trên dữ liệu synthetic: chưa đạt** [ĐO-DA, `training/train_colab_synth_rfdetr.ipynb`, run `rfdetr_synth_s896_2026-12-10`].
  - **Cấu hình:** RF-DETR Small 896, 40 epoch trên T4, khoảng 3,7 phút mỗi epoch. Train trên 1.248 ảnh / 2.013 logo.
  - **Valid synthetic (clip G):** mAP50 0,66, recall 0,63 tại F1 tốt nhất.
  - **Ảnh thật:** đo trên Roboflow `auto-label-white`, 282 ảnh, 1.087 logo. AP50 0,18. Recall ở ngưỡng 0,5 là 0,20: 4 % với logo 16–32 px, 21 % với 32–64 px, 25 % với ≥ 64 px. Trung bình 1,2 báo nhầm mỗi ảnh.
  - **Nguyên nhân đã biết (cơ chế):** bộ sinh chỉ vẽ logo lên thân áo. Theo registry áo nhà, AON, KLG, CCH, Paints & Lacquers nằm ở quần; ATM, Chadlaw, Bartercard ở vai/tay; EM Workwear ở tất. Những logo này không bao giờ là positive, và khi xuất tập train, nét ở các vùng đó còn bị xoá. Vì vậy model được dạy rằng quần và tay áo thì trơn.
  - **Cỡ logo lệch:** logo thật lớn hơn logo synthetic. Ở ảnh thật, 86 % logo ≥ 32 px; ở synthetic, chỉ 8 % logo ≥ 48 px.
  - **Chưa tách được** phần thiếu do vùng chưa vẽ với phần thiếu do logo vẽ chưa giống. Mục 4b của notebook đo recall theo vùng để tách hai phần này.
  - Đây là phép đo **với brand đã biết**, tức trường hợp onboarding một CLB có sẵn logo, chưa phải với brand chưa thấy.
- Bộ nhãn cũ (584 ảnh, 1.903 box, chỉ logo Bradford áo nhà) nằm trên máy Windows. Chạy các nhóm so sánh của review 05 (chỉ thật, dán phẳng, giả đầy đủ, giả rồi fine-tune), chốt trước khi chạy.
- **Mọi ngưỡng ở §2–§3 là [SL]**, chỉnh trên 5 clip chẩn đoán. Riêng ngưỡng "bản in > 40 % thân" đã xem phân bố. Lúc đầu đặt 0,3 (p90 0,25, loại 4/50 thân), khi số áo còn bị bỏ sót. Từ khi số áo được nhận là bản in, 14 % lưng vượt 0,3 và 5 % vượt 0,4; mặt trước tối đa 0,27 [ĐO-DA, 48 thân, `print_share.py`]. Các ngưỡng khác chưa có phân tích độ nhạy.
- **Màu mực tham chiếu lẫn màu viền áo.** Ở H, các mảng chevron đỏ và hổ phách bị tay hoặc mép cắt nên không chạy từ mép tới mép áo, và bị coi là bản in. Vì vậy một phần logo được vẽ bằng màu viền áo. Chưa có cách không cần nhãn để tách chúng khỏi mực của nhà tài trợ.
- **Độ đậm nét** đã sửa phần lấy mẫu điểm (§2 bước 6). Chưa chỉnh theo độ đậm của bản in thật trong video. `stroke_stats` trên crop nhỏ hơn 16 px không tin được.
- **CRF chỉ là cận dưới** (chạm sàn lưới). Video nén mạnh hơn (stream mạng, bản ghi màn hình) chưa được thử.
- **Xoá chưa sạch hết:** khoảng 1/3 logo thật xoá xong vẫn bị RF-DETR cũ nhận ra ở conf 0,5. Đã cho vào ignore, nhưng mất mẫu âm ở những chỗ đó. Sọc kết thúc giữa áo (không chạm biên) bị coi là bản in; nếu nhiều thì cả áo bị loại.
- **Quần, tay áo, tất mới vẽ từ 2026-12-14** (§2 bước 9), chưa train lại và chưa đo trên ảnh thật. Số ở §4, §5 và lần train 1 là của bộ sinh chỉ vẽ thân.
  - Sinh thử 65 frame từ 5 clip (`synth_frames.py --every-sec 2`) [ĐO-DA]: 110 positive, trong đó 8 ở quần, 3 ở tay áo, **0 ở tất**.
  - Bước xoá để lại mảng loang rõ trên quần. Một số positive ở quần gần như không thấy mực. Cần sửa hai việc này trước khi train lại.
- **Kit, sửa 2026-12-16.** Trước đó mọi brand có file logo đều được nạp, nên Floor Tonic (chỉ áo khách) bị in lên áo nhà: 72/2283 positive trong `synth_train_2026-12-10` [ĐO-DA, `annotations.json`]. Tập đó và run train trên nó có lỗi này; cần sinh lại trước khi train tiếp.
- **Kit, còn mở:** `--kit` chọn một kit cho cả lượt chạy. Bộ sinh không phân biệt cầu thủ Bulls với đối thủ hay trọng tài, nên logo Bradford được vẽ lên mọi cầu thủ dùng được.
- **Màu logo theo kit, 2026-12-16.** Các bản `*-home.png`, `*-away.png`, `romantica.png` được tạo từ hình dạng của file gốc, chỉnh màu theo kit sheet và khai trong `kit_logos`; file gốc giữ nguyên. Đây là bản suy ra, chưa được club xác nhận. Floor Tonic vẫn dùng file khác nội dung với kit sheet.
- **Còn mở:** bước in vẫn có thể đổi màu (`mono_share`, `profile_ink_share`) và bỏ tấm nền (`plate_share`). Với Romantica, tấm trắng là một phần bản in thật nhưng có thể bị bỏ.
- Chỉ dùng logo của Bradford (16 brand). Review 05 khuyên thêm logo nguồn khác, và loại 16 brand này khỏi lần train dùng để đánh giá.
- Chỉ có 5 clip chẩn đoán làm nền, đều là áo nhà Bradford hoặc đội khách cùng đài. Clip C và F để dành cho đánh giá.

## 7. Việc tiếp

1. Hạ khoảng cách bản in giả/thật: màu mực theo kit (lấy từ bản in thật vừa xoá trên cùng áo), nét mảnh hơn, mực nhạt do nén. Đo lại bằng `rerender.py` (mục tiêu: RF-DETR cũ nhận lại ≥ 30/39 ở conf 0,5) và `sharp_clip.py`.
2. Lấy bộ nhãn từ máy Windows, chốt quy ước §3 với người gán nhãn, dựng tập đánh giá trên trận held-out.
3. Đo giới hạn độ phân giải trước khi train: chạy model trên crop theo từng cầu thủ so với cả frame (review 05).
4. Train 4 nhóm so sánh (máy GPU, thư mục riêng), mỗi nhóm ít nhất 2 seed, đo recall theo cỡ, theo slot và theo mức che. Bước đầu là nhóm "giả đầy đủ", dùng `training/train_colab_synth_rfdetr.ipynb`.
