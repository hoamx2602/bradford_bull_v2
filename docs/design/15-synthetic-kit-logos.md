# 15. Logo giả lập trên kit: bước 1, bẻ cong và dán lên vải

> Nhánh `feat/generic-platform`, ngày 2026-12-09. Thuộc nền tảng generic ([doc 11](11-plan-generic-platform.md)); dùng Club Pack của [doc 13](13-registry-packs.md) và giao thức đo E0 của [doc 14](14-e0-day0-matcher.md).
>
> **Mục tiêu:** từ file logo và ảnh kit có sẵn, tạo ảnh giống logo in trên áo lúc lên sóng, để thử từng bước mà không cần video hay model đã train. Model RF-DETR cũ không bị động tới.
>
> **Kết quả bước 1 [ĐO-DA]:** bộ mô phỏng chạy được và có test cơ chế. Nhưng dùng làm ảnh tham chiếu cho matcher B0 (SigLIP 2 không train) thì **kém hơn** gallery hiện tại: ngực/lưng 0,60–0,62 so với 0,78. Gộp với gallery hiện tại cũng kém hơn, và càng thêm mẫu thì càng kém. Nguyên nhân đo được là brand "hub" (§4). **Không bật vào matcher.** Chưa đo công dụng làm dữ liệu train (§5).

## 1. Nằm ở đâu

| Phần | Đường dẫn |
|---|---|
| Code | `backend/app/generic/synth/kit_paste.py` (gói riêng `synth/`, mỗi bước sau thêm một module) |
| Test cơ chế | `backend/tests/test_generic_synth.py` (14 test, ảnh tổng hợp) |
| Tạo mẫu + sheet so sánh | `backend/scripts/synth_kit_paste.py` → `DATA_ROOT/results/synth_kit_2026-12-09/` (`samples/`, `compare.jpg`, `summary.json`) |
| Đo | `scripts/e0_constrained.py --galleries broadcast kitpaste broadcast+kitpaste` → `DATA_ROOT/results/synth_kit_2026-12-09/e0/` (`report_views8.json`, `report_views21.json`) |
| Tham số | `GENERIC_SYNTH_BEND_MAX`, `_FOLD_AMP`, `_FOLD_SHADE`, `_PRINT_VISIBLE`, `_VIEWS_PER_SIZE` |

Phần camera (phối cảnh, nhoè, ám màu, thu nhỏ, JPEG) dùng chung `gallery.camera`, tách từ `gallery.render`. Output của gallery cũ không đổi: cùng hash trên mẫu cố định, E0 cho đúng số cũ (0,6192 / 0,7845).

## 2. Cơ chế mô phỏng

Lên sóng, logo không phải file phẳng trên nền một màu. Nó in trên vải bọc thân người, nên ba điều xảy ra:
- bị nén về hai bên thân (phối cảnh của hình trụ);
- bị nếp gấp đẩy lệch và đổ bóng;
- mang ánh sáng và texture của vải.

Mô phỏng từng điều đó, mọi kích thước đều tương đối (theo chiều cao logo, bề rộng mảnh vải):

1. **`fabric_patches`**: lấy cửa sổ vải trơn từ chính ảnh kit. Cửa sổ phải ngoài nền ảnh, ít cạnh (không dính logo in sẵn, số áo, đường may) và ≥ 99 % điểm ảnh cùng màu (không dính sọc).
   - Kit cùng màu với nền ảnh (áo đen Bradford trên nền gần đen: 11–15 so với 13) thì không tách được. Khi đó lấy cửa sổ trơn ở bất kỳ đâu và ghi nguồn `picture`.
2. **`surface`**: hình trụ (cung nhìn thấy tối đa 2 × `BEND_MAX` rad, trục lệch ngẫu nhiên) cộng 3 nếp gấp hình sin. Biên độ nếp tối đa bằng `FOLD_AMP` × chiều cao logo; bước sóng khoảng bề rộng logo. Nếp gấp vừa đẩy lệch phần in, vừa đổ bóng theo độ dốc về một hướng sáng ngẫu nhiên, tối đa ±`FOLD_SHADE`.
3. **`paste`**: phần in nhân với độ sáng tương đối của vải, nên mang theo bóng và texture có sẵn trong ảnh kit.
   - Chọn mực in: nếu < 60 % điểm ảnh của file nổi lên trên màu vải, dùng bản một màu tương phản nhất. CLB in bản đọc được trên áo: Top Notch có chữ trắng trong file, in trên áo trắng thì thành chữ đen; MCP navy trên áo đen thành trắng.
4. **`views`**: cắt như crop của detection, qua `gallery.camera`. Mỗi mẫu chọn đều một kit trước, rồi mới chọn mảnh vải trong kit đó.

## 3. Kết quả đo [ĐO-DA]

Giao thức E0, cùng 717 crop (347 crop có vùng pose), SigLIP 2 không train. Gallery `kitpaste` dùng vải của đúng kit mặc trong 5 clip (home), như Fixture Pack sẽ cho biết. Trong ngoặc là CI 95 % bootstrap theo block 5 giây.

| Gallery | Mẫu / file / cỡ | `open`, có artwork | `pose`+prior mềm, ngực/lưng |
|---|---|---|---|
| broadcast (hiện tại) | 7 màu × 3 + bản một màu | 0,62 (0,50–0,69) | **0,78 (0,61–0,84)** |
| kitpaste | 8 | 0,56 (0,48–0,63) | 0,60 (0,55–0,65) |
| kitpaste | 21 | 0,56 (0,49–0,63) | 0,62 (0,56–0,68) |
| broadcast + kitpaste | 8 | 0,61 (0,50–0,67) | 0,73 (0,60–0,77) |
| broadcast + kitpaste | 21 | 0,59 (0,50–0,65) | 0,68 (0,58–0,70) |

- Lần chạy đầu bị lệch cấu hình: 2/3 số mẫu nằm trên vải đen của kit khách, vì ảnh kit khách cho 24 cửa sổ còn kit nhà chỉ 12. Lần đó cho `kitpaste` ngực/lưng 0,65; gộp 0,78. Đã sửa: rút mẫu cân bằng theo kit (`test_views_are_balanced_across_kits_not_patches`), và dùng vải của kit đang mặc.
- Theo brand (`pose` + prior mềm, mọi vị trí, 21 mẫu): `kitpaste` hơn chút ở MCP (0,96 → 0,97), Aon (2/36 → 3/36), Fairway (0/3 → 1/3). Nhưng thua nặng ở ACS (0,76 → 0,18), KLG (0,90 → 0,83) và Paints & Lacquers (0,85 → 0,70).

## 4. Vì sao kém: hub

- **Đo được:** với `kitpaste` (21 mẫu), **149 lần đoán sai rơi vào Fairway** và 67 lần vào Cedar Court. Với broadcast, brand hút nhiều nhất chỉ 48 lần.
- **Cơ chế:** logo nét mảnh, ít khối (Fairway, Cedar Court) mất hết chi tiết ở cỡ 16–24 px. Khi đó ảnh tham chiếu chỉ còn "vải trắng có nếp và một vệt mờ".
  - Ảnh như vậy giống mọi crop thật trên áo trắng, vì nền của tham chiếu giờ **đúng là** nền của crop.
  - Gallery broadcast có nền đủ màu nên không có điểm hút chung như vậy.
  - Càng nhiều mẫu, càng có nhiều tham chiếu kiểu này, nên kết quả gộp giảm dần theo số mẫu (0,78 → 0,73 → 0,68).
- **Đã thử và bỏ:** loại bỏ tham chiếu nằm gần brand khác hơn gần brand của nó (không cần nhãn). Hub chỉ chuyển sang brand khác (Fairway → Paints & Lacquers), độ chính xác không tăng. Script thử nằm ngoài repo, không đưa vào code.
- **Kết luận:** với matcher so khớp không train, nền thật làm hại nhiều hơn có lợi. Matcher này cần tham chiếu **bất biến với nền**, không cần tham chiếu **giống nền**.

## 5. Phạm vi và việc tiếp

Chưa kiểm:
- Logo nằm trên dải màu của kit (Romantica trên sọc vàng, MNA trên chevron). Cửa sổ vải trơn không có những vùng này.
- Che khuất và nhoè mạnh như crop thật (sheet `compare.jpg`).
- Kit khác, CLB khác.
- Tạo mẫu mất khoảng 3,5 phút cho 16 brand trên CPU [ĐO-DA].

Công dụng dự kiến nhưng chưa đo: làm **dữ liệu train** cho localizer một class "logo" (Phase 1) và matcher học (Phase 2). Mỗi mẫu đã có sẵn box của logo, nền thật của CLB và biến dạng của vải. Đó mới là nơi "giống thật" có giá trị.

Đề xuất bước 2: dán logo đúng **vị trí slot** trên ảnh kit, lấy cả dải màu và đường may quanh nó, rồi xuất box theo định dạng train. Đo bằng recall của một localizer train trên dữ liệu giả, chấm trên box thật của 5 clip. Đây là model mới, thư mục riêng, không động tới RF-DETR cũ.
