# 15. Logo giả lập trên kit: bước 1, bẻ cong và dán lên vải

> Nhánh `feat/generic-platform`, ngày 2026-12-09. Thuộc nền tảng generic ([doc 11](11-plan-generic-platform.md)); dùng Club Pack của [doc 13](13-registry-packs.md) và giao thức đo E0 của [doc 14](14-e0-day0-matcher.md).
>
> **Mục tiêu:** từ file logo và ảnh kit có sẵn, tạo ảnh giống logo in trên áo lúc lên sóng, để thử từng bước mà không cần video hay model đã train. Model RF-DETR cũ không bị động tới.
>
> **Kết quả bước 1 [ĐO-DA]:** bộ mô phỏng chạy được và có test cơ chế. Dùng làm ảnh tham chiếu cho matcher B0 (SigLIP 2 không train), nó **không tốt hơn** gallery hiện tại, và có xu hướng kém hơn:
> - Ngực/lưng: 0,62 so với 0,78. CI hai bên còn chồng nhau.
> - `open`: hiệu theo cặp −0,06, CI [−0,11; +0,01], **chưa có ý nghĩa thống kê**.
> - Bốn lần đo đều cùng chiều, và có một cơ chế đo được: brand "hub" (§4).
>
> **Không bật vào matcher.** Chưa đo công dụng làm dữ liệu train (§5).

## 1. Nằm ở đâu

| Phần | Đường dẫn |
|---|---|
| Code | `backend/app/generic/synth/kit_paste.py`, `view_pose.py` (góc nhìn) (gói riêng `synth/`, mỗi bước sau thêm một module) |
| Test cơ chế | `backend/tests/test_generic_synth.py`, `test_generic_view_pose.py` (ảnh tổng hợp) |
| Tạo mẫu + sheet so sánh | `backend/scripts/synth_kit_paste.py` → `DATA_ROOT/results/synth_kit_2026-12-09/` (`samples/`, `compare.jpg`, `summary.json`) |
| Đo | `scripts/e0_constrained.py --galleries broadcast kitpaste broadcast+kitpaste` → `DATA_ROOT/results/synth_kit_2026-12-09/e0/` (`report_views8.json`, `report_views21.json`) |
| Tham số | `GENERIC_SYNTH_SIZES_PX`, `GENERIC_SYNTH_BEND_MAX`, `_FOLD_AMP`, `_FOLD_SHADE`, `_PRINT_VISIBLE`, `_VIEWS_PER_SIZE`, `_LOGO_WIDTH`, `_PATCHES_PER_PICTURE`, `_FABRIC_COLOUR_TOL`, `_ROLL_SD_DEG`, `_ROLL_WIDE_SHARE`, `_ROLL_MAX_DEG`, `_YAW_MAX_DEG`, `_PITCH_MAX_DEG`, `_VIEW_FOCAL` |

Phần camera (phối cảnh, nhoè, ám màu, thu nhỏ, JPEG) dùng chung `gallery.camera`, tách từ `gallery.render`. Output của gallery cũ không đổi: cùng hash trên mẫu cố định, E0 cho đúng số cũ (0,6192 / 0,7845).

## 2. Cơ chế mô phỏng

Lên sóng, logo không phải file phẳng trên nền một màu. Nó in trên vải bọc thân người, nên ba điều xảy ra:
- bị nén về hai bên thân (phối cảnh của hình trụ);
- bị nếp gấp đẩy lệch và đổ bóng;
- mang ánh sáng và texture của vải.

Mô phỏng từng điều đó, mọi kích thước đều tương đối (theo chiều cao logo, bề rộng mảnh vải):

1. **`fabric_patches`**: lấy cửa sổ vải trơn từ chính ảnh kit. Cửa sổ phải ngoài nền ảnh, ít cạnh (không dính logo in sẵn, số áo, đường may) và ≥ 99 % điểm ảnh cùng màu (không dính sọc).
   - Kit cùng màu với nền ảnh (áo đen Bradford trên nền gần đen: 11–15 so với 13) thì không tách được. Dấu hiệu là mặt nạ nền phủ ≥ 85 % ảnh (kit khách 93 %, kit nhà 69 %). Khi đó lấy cửa sổ trơn **cùng màu nền đó**, ghi nguồn `backdrop-coloured kit`.
   - Các trường hợp khác mà có < 4 cửa sổ trơn (kit sọc, nhiều hoạ tiết): không lấy gì, ghi warning, nguồn `none`. Không lấy nền ảnh sản phẩm thay cho vải.
2. **`surface`**: hình trụ cộng 3 nếp gấp hình sin.
   - Hình trụ: cung nhìn thấy tối đa 2 × `BEND_MAX` rad, trục lệch ngẫu nhiên. Mép cung luôn được kẹp trong ±π/2, nên phép chiếu không bị gập.
   - Nếp gấp: biên độ tối đa `FOLD_AMP` × chiều cao logo, bước sóng khoảng bề rộng logo. Nếp vừa đẩy lệch phần in, vừa đổ bóng theo độ nghiêng của vải về một hướng sáng ngẫu nhiên: ±`FOLD_SHADE` khi vải nghiêng 30°, nếp nông thì bóng nhạt tương ứng.
3. **`paste`**: phần in nhân với độ sáng tương đối của vải, nên mang theo bóng và texture có sẵn trong ảnh kit. Độ sáng được làm mượt ở đúng cỡ điểm ảnh của ảnh gốc, có sàn mềm, để nhiễu JPEG trên vải gần đen không bị khuếch đại.
   - Chọn mực in: nếu < 60 % điểm ảnh của file nổi lên trên màu vải, dùng bản một màu tương phản nhất. CLB in bản đọc được trên áo: Top Notch có chữ trắng trong file, in trên áo trắng thì thành chữ đen; MCP navy trên áo đen thành trắng.
4. **`view_pose`** (thêm 2026-12-09): góc nhìn của mảnh áo đã in.
   - Ba góc: nghiêng trong mặt phẳng (cầu thủ nghiêng người, va chạm, nằm sân), xoay ngang (thân quay đi nên logo hẹp lại), và góc từ trên xuống (camera đặt cao, thân cúi). Phép chiếu dùng camera ở xa, gần như affine.
   - Trước khi xoay, mảnh vải được nối dài bằng chính vải không có logo (lật gương). Vì vậy góc ảnh không bao giờ trống, cũng không có logo bị lật gương.
   - Box vẫn là hình chữ nhật thẳng, nên logo nghiêng thì box chứa nhiều vùng xung quanh hơn, đúng như box detect thật.
   - Khoảng góc (sửa 2026-12-16): nghiêng chuẩn 10°, 5 % mẫu nghiêng bất kỳ tới 90°; xoay ngang tới 45°; từ trên xuống tới 30° (**ước lượng [SL]**, chưa đo pitch). Trước đó 15° / 15 % / 60°. Sẽ thay bằng phân bố đo từ pose trên trận đầy đủ.
   - Chỉnh bằng hình dạng box [ĐO-DA]: logo ngang bị xoay thì box tiến về vuông, nên so phân bố log(rộng/cao) của box thật (`real_home_crops_2026-12-16`, 12 brand có ≥ 30 crop) với box giả, khoảng cách Wasserstein trung bình: trước 0,194, sau 0,137 (tốt hơn ở 10/12 brand). Các mức nghiêng 10–15° và xoay 30–45° cho 0,13–0,14, nên không nhạy trong vùng này. Chỉ một nguồn hình.
   - `gallery.camera` không còn thêm méo phối cảnh ngẫu nhiên cho các mẫu này, vì góc đã nằm trong mẫu.
5. **`views`**: cắt như crop của detection, qua `gallery.camera`. Mỗi mẫu chọn đều một kit trước, rồi mới chọn mảnh vải trong kit đó.

Sửa 2026-12-16:

- **Mỗi kit một bộ logo và vải riêng** (`ClubPack.artwork_on`). Trước đó mọi bản màu được in lên vải của mọi kit, kể cả brand không có trên kit đó. `synth_kit_paste.py --kit home` chỉ sinh một kit.
- **Nền JPEG cắt sát chữ** (`gallery._key_out_border`) được tách theo tỉ lệ viền cùng màu, không theo độ lệch chuẩn; trước đó ACS và Bartercard mang theo ô trắng.
- **In đúng file:** khi file trong Club Pack đã đúng màu kit, đặt `GENERIC_SYNTH_PRINT_VISIBLE=0` để không đổi sang một màu mực. Mẫu áo nhà: `DATA_ROOT/results/synth_kit_home_2026-12-16/`.
- **Nền thật của từng logo** (`Kit.print_on`, `synth/print_on.py`). Cơ chế: logo vai, ngực, cổ nằm vắt qua chevron, nhưng bộ mô phỏng chỉ lấy ô vải một màu. Club Pack khai báo, theo brand, các ô không có logo trên ảnh áo thật hoặc kit sheet, kèm `keyline` (viền chữ) và `logo_width`. Brand không khai báo thì giữ ô vải trơn như cũ. Bulls: Chadwick Lawrence, ATM (viền trắng, vai cam/đen), Romantica, MNA ×2 (cổ đỏ/cam), Bartercard (tay trắng, viền đỏ), lấy từ `kits/home-photo-{1,2}.jpg`.
- **Độ mềm** (`generic_synth_soften`, mặc định 0,55–0,85). Cơ chế: crop phát sóng chứa ít chi tiết hơn số pixel của nó (upscale, nén). Đo [ĐO-DA] bằng phần dư sau khi thu 1/2 rồi phóng lại, chia cho độ lệch chuẩn (trung vị theo cạnh dài; `synth_kit_home_2026-12-16` so với `real_home_crops_2026-12-16`): trước 0,20 / 0,16 / 0,12 / 0,09, sau 0,15 / 0,12 / 0,085 / 0,055, thật 0,11 / 0,13 / 0,095 / 0,07 (các nhóm <48, 48–80, 80–128, 128–200 px). Khoảng này chỉnh trên một nguồn hình, chưa kiểm trên đài hay trận khác.
- **Còn lệch so với crop thật (xem bằng mắt):** Paints & Lacquers và EM Workwear rõ chữ hơn; ánh sáng màu yếu hơn.

**E0 sau lần sửa này [ĐO-DA]** (2026-12-16; 717 crop có artwork, 23 block, SigLIP 2 naflex, `open`, chỉ ảnh; artwork hiện tại; `results/synth_kit_home_2026-12-16/e0/{old,kit,new}`):

| Gallery `kitpaste` | `open` | Hiệu theo cặp (CI 95 %) |
|---|---|---|
| công thức cũ (nền trơn, không làm mềm, góc cũ, `PRINT_VISIBLE=0.6`) | 0,54 | |
| thêm `print_on`, độ mềm, `PRINT_VISIBLE=0` | 0,60 | +0,066 [+0,014; +0,142] so với cũ |
| thêm góc mới | 0,64 | +0,039 [+0,009; +0,070] so với dòng trên |
| (đối chiếu) broadcast | 0,60 | `kitpaste` mới hơn +0,043 [−0,016; +0,144], chưa có ý nghĩa |

- Ở cấu hình chốt (`pose`+prior mềm, ngực/lưng): broadcast 0,74, `kitpaste` mới 0,64, broadcast + `kitpaste` mới 0,74. **Mẫu giả chưa làm cấu hình chốt tốt hơn.**
- Brand tăng rõ nhất là brand có `print_on`: Romantica 0,03 → 0,94 (36 crop), ATM 0,13 → 0,87 (39 crop). Chadwick Lawrence 0 → 1 nhưng chỉ có 1 crop, không kết luận được.
- Phạm vi: 5 clip home, một đài, nhãn là của model specialist (chưa phải người gán). Độ mềm và góc chỉnh trên crop Roboflow; chưa kiểm hai bộ này có trùng trận hay không. Clip video không có trên máy đo, kích thước frame lấy từ dump.

## 3. Kết quả đo [ĐO-DA]

Giao thức E0, cùng 717 crop (347 crop có vùng pose), SigLIP 2 không train. Gallery `kitpaste` dùng vải của đúng kit mặc trong 5 clip (home), như Fixture Pack sẽ cho biết. Bảng dưới đo 2026-12-09, trước các sửa 2026-12-16 ở §2. Trong ngoặc là CI 95 % bootstrap theo block 5 giây.

| Gallery | Mẫu / file / cỡ | `open`, có artwork | `pose`+prior mềm, ngực/lưng |
|---|---|---|---|
| broadcast (hiện tại) | 7 màu × 3 + bản một màu | 0,62 (0,50–0,69) | **0,78 (0,61–0,84)** |
| kitpaste, cỡ 24–128 px (code hiện tại) | 8 | 0,47 (0,36–0,56) | 0,64 (0,54–0,69) |
| broadcast + kitpaste, cỡ 24–128 px (code hiện tại) | 8 | 0,60 (0,48–0,67) | 0,78 (0,61–0,83) |
| kitpaste, cỡ 16–96 px, sau review 04 | 8 | 0,56 (0,48–0,63) | 0,62 (0,57–0,66) |
| broadcast + kitpaste, cỡ 16–96 px, sau review 04 | 8 | 0,61 (0,52–0,67) | 0,74 (0,60–0,77) |
| kitpaste, trước review 04 | 21 | 0,56 (0,49–0,63) | 0,62 (0,56–0,68) |
| broadcast + kitpaste, trước review 04 | 21 | 0,59 (0,50–0,65) | 0,68 (0,58–0,70) |

- **Hiệu theo cặp** ở `open` (cùng crop, bootstrap theo block): `kitpaste` trừ broadcast = −0,06, CI [−0,11; +0,01], trên 23 block. Không có ý nghĩa thống kê ở mức 95 %.
  - Ở ngực/lưng, CI của hai bên còn chồng nhau; hiệu theo cặp chưa tính.
  - Kết luận chắc chắn được là kitpaste **không tốt hơn**. "Kém hơn" mới là xu hướng: bốn lần đo cùng chiều, có cơ chế đo được ở §4.
- **Số mẫu:** 21 mẫu cho kết quả gộp thấp hơn 8 mẫu (0,68 so với 0,73–0,74). Nhưng chỉ có 2 điểm đo và CI chồng nhau, nên chưa đủ để nói "càng nhiều càng kém".
- **Cấu hình được chốt sau khi xem số trên chính 5 clip này.** Lần chạy đầu có 2/3 số mẫu nằm trên vải đen của kit khách (24 cửa sổ so với 12), cho `kitpaste` ngực/lưng 0,65. Sau đó mới đổi sang dùng vải của đúng kit đang mặc và rút mẫu cân bằng theo kit.
- **Bảng cỡ riêng cho mẫu giả (2026-12-09):** bỏ 16 px, thêm 128 px. Lý do: trong 741 crop thật của E0, không logo nào có cạnh ngắn ≤ 16 px. 10 % nhỏ nhất khoảng 25 px, trung vị 36 px, lớn nhất 162 px. Phân bố này chỉ gồm logo mà model cũ detect được trên 5 clip, nên có thể thiếu cảnh cận.
  - Làm tham chiếu cho matcher, `kitpaste` một mình **kém đi rõ** ở `open`: 0,47, hiệu theo cặp so với broadcast −0,15, CI [−0,19; −0,10]. Hub chuyển từ Fairway sang Cedar Court (242 lỗi).
  - Đúng như review 04 đã thấy khi bỏ 16/24 px: hub do nền chung gây ra, bỏ cỡ nào thì hub chỉ chuyển sang brand khác.
  - Gộp với broadcast thì ngực/lưng bằng broadcast một mình (0,78): mẫu giả không thêm, cũng không bớt.
  - Bảng cỡ này được giữ, vì mục đích của mẫu giả là dữ liệu train (§5), không phải tham chiếu cho matcher. Cỡ phải bám thực tế, không chọn theo số của matcher.
- Hàng "sau review 04" đo lại sau các sửa của review 04 (bóng nếp theo độ nghiêng, sàn độ sáng, kẹp hình trụ). Số gần như không đổi.

## 4. Vì sao không tốt hơn: hub

- **Đo được:** với `kitpaste`, phần lớn lỗi đổ về một brand: **Fairway hút 179 lỗi** (code hiện tại; 149 ở bản 21 mẫu), Cedar Court 38. Với broadcast, brand hút nhiều nhất chỉ 48.
- **Cơ chế:** tham chiếu có **chung nền** với crop thật, tức vải trắng có nếp của chính kit đó. Khi phần logo ít khác biệt, độ giống do nền chung lấn át độ giống do logo, nên tham chiếu giống mọi crop.
  - Logo nét mảnh ở cỡ nhỏ là trường hợp rõ nhất: 97 % tham chiếu Fairway gây lỗi là bản 16/24 px (review 04).
  - Nhưng bỏ hai cỡ đó thì độ chính xác tụt còn 0,48 và hub chuyển sang Cedar Court. Vậy gốc là nền chung, không riêng cỡ nhỏ.
  - Gallery broadcast có nền nhiều màu nên không có điểm hút chung như vậy.
- **Đã thử và bỏ:** loại bỏ tham chiếu nằm gần brand khác hơn gần brand của nó (không cần nhãn). Hub chỉ chuyển sang brand khác, độ chính xác không tăng. Không đưa vào code.
- **Kết luận:** matcher so khớp không train cần tham chiếu **bất biến với nền**, không cần tham chiếu **giống nền**.

## 5. Phạm vi và việc tiếp

Chưa kiểm:
- Phân bố cỡ hợp lý: cỡ pixel = độ lớn cầu thủ trong khung hình (camera, đo được bằng pose trên footage đầy đủ, không cần nhãn) × tỉ lệ logo trên thân áo theo slot (ảnh kit, `club.yaml`, `max_area_cm2` của League Pack). Bảng 24–128 px chia đều hiện tại chỉ là tạm. Hiện mọi brand nhận cùng dãy cỡ, trong khi logo cổ áo (48 cm²) nhỏ hơn logo ngực chính (300 cm²) khoảng 2,5 lần trong cùng một frame.
- Độ nhạy của ngưỡng chọn mực 0,6. Trong `compare.jpg`, EM Workwear và Paints & Lacquers giả lập trông khác hẳn bản in thật.
- Ablation từng thành phần (tắt cong, tắt nếp, thay vải thật bằng nền phẳng), và khoảng cách miền giữa crop giả và crop thật, đo không cần nhãn.
- Logo nằm trên dải màu của kit (Romantica trên sọc vàng, MNA trên chevron). Cửa sổ vải trơn không có những vùng này.
- Che khuất và nhoè mạnh như crop thật (sheet `compare.jpg`).
- Kit khác, CLB khác.
- Tạo mẫu mất khoảng 3,5 phút cho 16 brand trên CPU [ĐO-DA].

Công dụng dự kiến nhưng chưa đo: làm **dữ liệu train** cho localizer một class "logo" (Phase 1) và matcher học (Phase 2). Mỗi mẫu đã có sẵn box của logo, nền thật của CLB và biến dạng của vải. Đó mới là nơi "giống thật" có giá trị.

**Review 05 (chuyên gia CV/detection, `bradford_bulls_research/notes/2026-12-09_review-05-cv-detection-synth-data.md`) đề xuất đổi hướng; chờ người dùng quyết định:**
- Vẽ logo trực tiếp lên áo cầu thủ trong frame thật, theo tứ giác thân lấy từ pose, thay cho dán mảnh vải giả.
- Rủi ro lớn nhất là logo thật không có nhãn trong frame nền. Rủi ro thứ hai là độ phân giải ở đầu vào model: cạnh ngắn logo ở input 896 khoảng 13/19/37 px (10 %/50 %/90 %) [ĐO-DA, review 05].
- Mẫu giả nét, tương phản và bão hoà gấp khoảng 2 lần crop thật [ĐO-DA, review 05].
- AUC giả/thật trên SigLIP đã bão hoà (0,998), nên không dùng làm gate được.

Đề xuất bước 2 cũ (có góp ý của review 04, `bradford_bulls_research/notes/2026-12-09_review-04-synth-kit-step1.md`):
1. Dán logo đúng **vị trí slot** trên ảnh kit, lấy cả dải màu và đường may quanh nó.
2. Dán vùng thân áo đó lên thân cầu thủ trong frame broadcast thật, định vị bằng keypoint pose, để model thấy cả cỏ, khán đài và biển quảng cáo. Xuất box theo định dạng train.
3. Train một localizer một class "logo" mới, thư mục riêng, không động tới RF-DETR cũ. Train kèm **nhóm đối chứng**: cùng công thức nhưng logo dán phẳng. Chênh lệch giữa hai nhóm mới là giá trị của bước 1.
4. Đo recall và precision trên box thật của clip **ngoài** 5 clip chẩn đoán. Kiểm thêm không cần nhãn: 2 fps so với 30 fps, ổn định theo pha lấy mẫu, số box trên frame không có cầu thủ.
