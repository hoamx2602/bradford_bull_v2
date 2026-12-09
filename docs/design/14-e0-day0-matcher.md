# 14. E0: nhận dạng brand ở day 0 chỉ từ file logo (matcher B0, cổng G0)

> Thực hiện Phase 0 của [doc 11](11-plan-generic-platform.md), trên nhánh `feat/generic-platform`, ngày 2026-12-09. Phần registry dùng ở đây xem [doc 13](13-registry-packs.md).
>
> **Câu hỏi:** một CLB mới chỉ có Club Pack (file logo, ảnh kit, bảng brand→slot), chưa có video nào. Nhận dạng đúng brand được bao nhiêu?
>
> **Trả lời [ĐO-DA]:** cấu hình thực tế tốt nhất là SigLIP 2, gallery broadcast, prior mềm theo vùng ước lượng từ pose. Cấu hình này được cố định trước khi chạy (`HEADLINE` trong script).
> - Top-1 ngực/lưng: **0,78**, n = 181 crop. Nhưng số crop này chỉ đến từ 9 block 5 giây của 2 clip, 88% thuộc clip H. CI bootstrap theo block là **0,61–0,84**; Wilson 0,72–0,84 coi các crop là độc lập nên quá hẹp.
> - Tính đều theo brand (macro): **0,52**. Romantica 0/17 ở ngực/lưng; Aon 2/36 ở mọi vị trí.
> - Top-1 mọi vị trí: 0,73 (block CI 0,67–0,77, n = 347).
> - Số trên là sau ba sửa gallery của §5.6 (ngày 2026-12-09, lần chạy thứ hai); trước đó 0,779 và 0,726.
>
> **G0: quanh ngưỡng 70%, chưa phân định.** CI phủ cả dải < 70% lẫn 70–85%, và E0 còn dễ hơn bài toán thật (§6). Kết luận chắc chắn được là: **chưa bán day-0**; với khách, cam kết hiện tại là "trận 1 + 30 phút QA". **Chưa dùng số này để quyết thứ tự Phase 2 và Phase 4**; muốn quyết thì phải đo trên trận đầy đủ chưa xem, có đội kia và nhãn người (§7).

---

## 1. Dữ liệu và giao thức

- **Crop:** lấy từ dump detection 30 fps của doc 01 (`DATA_ROOT/results/doc01_ingest_2026-11-27/dets/`).
  - Clip A, D, E (Bradford v Castleford, 720p, camera chính cả trận) và G, H (highlight 1080p, gặp St Helens và Doncaster).
  - Lấy mẫu mỗi 15 frame (2 fps), confidence ≥ 0,5, nới box 10%.
  - Tổng **741 crop**. Có 717 crop thuộc 15 brand có artwork; ba brand không có artwork (Ellgren, logo CLB, badge giải) bị loại khỏi phép tính.
- **Nhãn:** pseudo-label của RF-DETR `rfdetr_matchsplit_r896`, chưa phải nhãn người. Audit ở §4.
- **Kit:** cả 5 clip đều là áo sân nhà, nên tập ứng viên lấy theo kit `home` của pack Bradford.
- **Phạm vi G0:** crop có brand thật nằm ở mặt trước hoặc mặt sau áo. Đó là Top Notch, Romantica, MCP, ACS, Fairway và hai patch MNA; 340 crop, 181 trong số đó có vùng từ pose.
- **Vùng của crop** đo theo ba kiểu:

  | Kiểu | Cách lấy | Ghi chú |
  |---|---|---|
  | `open` | không ràng buộc, 15 brand | đối chứng |
  | `region` | vùng thô của **brand đúng** (oracle) | chỉ là trần trên, không dùng được khi chạy thật |
  | `pose` | vùng thô của zone pose mà pipeline gán cho chính detection đó | thực tế |

  `pose` chỉ có cho G và H. Pipeline nhánh `feat/brand-analytics` đã chạy hai clip này, facts lưu ở `DATA_ROOT/results/e0_2026-12-09/facts_{G,H}.json`. Có 353 crop khớp được với một fact có zone.

## 2. Matcher B0

Mã nguồn: `app/generic/gallery.py`, `ocr.py`, `matcher_b0.py`, `evaluate.py`; CLI `scripts/e0_constrained.py`.

1. **Gallery** (`gallery.broadcastise`): mỗi file logo được render lên các màu nền của kit, rồi biến đổi để giống cảnh phát sóng:
   - cạnh ngắn của logo 16, 24, 32, 48, 64, 96 px; 3 bản mỗi cỡ;
   - perspective, motion blur, ám màu đèn, blur, JPEG;
   - thêm biến thể một màu (trắng, đen, màu chính của logo), chỉ render trên nền đủ tương phản.

   Trung bình khoảng 260 ảnh mỗi brand (3.925 ảnh cho 15 brand). Màu nền lấy từ ảnh kit, sau khi đã bỏ phông nền của ảnh (§5.1).
2. **Embedding:** SigLIP đóng băng (`google/siglip2-base-patch16-naflex`; SigLIP v1 làm đối chứng). Điểm của một brand = trung bình 3 ảnh gallery giống crop nhất.
3. **Prior theo slot** (`matcher_b0.decide`): `Registry.region_candidates` cho tập brand hợp lệ ở vùng đó. Brand ngoài tập bị **trừ** `GENERIC_PRIOR_OUTSIDE_PENALTY = 0,03` điểm, không bị loại hẳn (§5.3).
4. **OCR** (Apple Vision, `vision_ocr.swift`): nếu chữ đọc được khớp từ riêng của một brand trong tập ứng viên, OCR thay quyết định của ảnh.

## 3. Kết quả [ĐO-DA]

Script: `scripts/e0_constrained.py`. Kết quả: `DATA_ROOT/results/e0_2026-12-09/report.json`. Mọi số là top-1 trên crop có artwork. Trong ngoặc là 95% CI bootstrap theo block: các crop cùng clip trong cùng 5 giây được lấy mẫu lại cùng nhau, vì crop cách nhau vài frame của cùng một logo không phải bằng chứng độc lập. `report.json` có cả Wilson CI.

**SigLIP 2, gallery broadcast:**

| Ràng buộc | Mọi vị trí | Ngực/lưng (G0) | Ngực/lưng, macro theo brand |
|---|---|---|---|
| `open`, 717 crop (5 clip, 23 block) | 0,62 (0,50–0,69) | 0,66 (0,49–0,75), n = 340 | 0,41 |
| `region` oracle, cứng | 0,72 (0,64–0,77) | 0,78 (0,67–0,85) | 0,57 |
| *cùng 347 crop có pose (G, H; 10 block):* | | | |
| `open` | 0,70 (0,64–0,73) | 0,75 (0,57–0,80), n = 181 | 0,50 |
| `pose`, lọc cứng | 0,67 (0,55–0,73) | 0,67 (0,47–0,75) | 0,46 |
| **`pose`, prior mềm 0,03** | **0,73 (0,67–0,77)** | **0,78 (0,61–0,84)** | **0,52** |

Ngực/lưng theo clip, prior mềm: G 0,48 (n = 21), H 0,82 (n = 160).

**Tập có pose bị lệch về crop dễ:** chỉ gồm detection mà pipeline giữ lại, tức đã qua team filter và ngưỡng của pipeline (G 36/160 crop, H 317/394). Trên tập này `open` đạt 0,75; trên phần ngực/lưng còn lại chỉ đạt 0,55 (số của review 02). Vì vậy 0,78 không ngoại suy được cho mọi crop.

**Theo cỡ logo** (`open`, cạnh ngắn của box ở độ phân giải gốc):

| Cỡ logo | n | Top-1 |
|---|---|---|
| < 20 px | 15 | 0,27 |
| 20–32 px | 231 | 0,56 |
| 32–64 px | 358 | 0,72 |
| ≥ 64 px | 113 | 0,46 |

Logo ≥ 64 px thấp là do close-up bị motion blur nặng (clip G) và do logo bị cắt ở mép.

**Theo brand** (`open`), xếp thành ba nhóm:

| Nhóm | Brand (top-1) | Nhầm sang |
|---|---|---|
| Tốt | MCP 0,93; KLG 0,83; Paints & Lacquers 0,80; Top Notch 0,72 | |
| Kém | Romantica 0,03 | ACS |
| | Aon 0,10 | Top Notch, Cedar Court |
| | ATM 0,10 | Chadwick Lawrence, Paints & Lacquers |

Nhóm kém nhầm vì cùng một cơ chế, xem §5.4.

**Biến thể khác:**

| Biến thể | Kết quả | Kết luận |
|---|---|---|
| SigLIP v1 | Thấp hơn v2 ở mọi cấu hình có ràng buộc | |
| Gallery `plain` (logo phẳng, không biến đổi) | Thấp hơn broadcast khoảng 0,27 ở `open` | |
| OCR | Đọc được chữ ở 295/741 crop. Khi OCR thay quyết định (159 crop), đúng 0,97. Nhưng top-1 tổng **không tăng**: `image+ocr` 0,62, bằng `image` | Những crop OCR đọc được là crop to, rõ, mà ảnh vốn đã nhận đúng. OCR chỉ có ích khi cần độ chắc chắn của một quyết định (§7) |

## 4. Audit nhãn

Contact sheet `audit_labels.jpg` (100 crop ngẫu nhiên, seed 0) đã được xem bằng mắt:
- **0 crop nhãn sai rõ ràng;** 6 crop quá nhỏ để phán (#1, 5, 6, 14, 28, 59).
- Nếu tính cả 6 crop đó là sai, precision của pseudo-label ≥ 0,94 (Wilson 0,88–0,97).
- Sheet lỗi (bản đầu, cấu hình `open`) cho thấy một loại lỗi nhãn có hệ thống: **logo CLB St Helens bị gán `top_notch`** (ít nhất 6 crop ở clip G). Những crop đó tính là lỗi của matcher, nên con số ở §3 hơi thấp hơn thật.
- **Chưa có nhãn người.** Doc 11 yêu cầu audit 100 crop trước khi chốt; người dùng cần duyệt 100 crop đó (`audit_index.json`). Lỗi của cấu hình headline nằm ở `errors_headline.jpg`.

## 5. Cơ chế tìm ra và cách sửa (theo CLAUDE.md §7)

Mỗi mục dưới đây có unit test tổng hợp trong `tests/test_generic_matcher.py`.

### 5.1 Ảnh kit là ảnh sản phẩm trên phông nền

- **Cơ chế:** ảnh kit CLB gửi là ảnh trình bày, phông tối chiếm phần lớn ảnh. k-means trên cả ảnh trả về màu xám của phông, bỏ sót viền đỏ và vàng amber. Lỗi này xảy ra với mọi ảnh kit kiểu catalogue.
- **Sửa:** `_sheet_background` bỏ các pixel giống màu viền ảnh; k-means khởi tạo farthest-first để mỗi màu khác hẳn nhau có một tâm riêng.
- **Test:** `test_kit_colours_ignore_a_dominant_backdrop`.
- **Kết quả:** pack Bradford nay cho ra đỏ (182, 14, 14) và vàng amber (208, 166, 29); trước khi sửa chỉ có xám.

### 5.2 Đèn sân và cân bằng trắng của đài

- **Cơ chế:** dưới đèn vàng, áo trắng lên hình thành màu kem hoặc vàng (trận Castleford đá tối, clip A và E). Gallery chỉ render ở đúng màu kit thì thiếu những màu này.
- **Sửa:** `_colour_cast`, nhân hệ số ngẫu nhiên ấm/lạnh theo kênh màu và hệ số độ sáng, tối đa `GENERIC_GALLERY_CAST = 0,25`.
- **Test:** `test_colour_cast_warms_white_towards_cream`.
- **Chưa làm:** phân tích độ nhạy của tham số này (cần render lại gallery).

### 5.3 Vùng từ pose là ước lượng: dùng prior mềm, không lọc cứng

- **Cơ chế:** zone pose là ước lượng có sai số. Khi zone sai, lọc cứng loại luôn brand đúng.
  - Tập ứng viên từ pose chứa brand đúng ở **295/347 crop có artwork (85%)**.
  - Hai kiểu zone sai:
    - nhầm mặt trước và mặt sau: MCP ở lưng bị gán `abdomen` hoặc `shoulder`;
    - logo nằm gần ranh giới hai zone: Romantica ở ngực trên phải bị gán `shoulder-l` ở 12/17 crop.
  - Vì vậy lọc cứng theo pose **thấp hơn** không lọc: 0,67 so với 0,69.
- **Lợi ích đến từ đâu** (top-1 theo brand trên 347 crop có pose):

  | Brand | Không lọc | Lọc cứng | Prior mềm |
  |---|---|---|---|
  | MCP (n = 69) | 0,96 | 0,70 | 0,96 |
  | ACS (n = 51) | 0,57 | 0,71 | 0,73 |
  | Top Notch (n = 41) | 0,88 | 0,90 | 0,93 |
  | Romantica (n = 17) | 0 | 0 | 0 |

  - Prior mềm giữ được MCP khi zone sai, mà vẫn giữ phần lợi của prior với ACS.
  - Romantica không được cứu: zone sai nhưng ảnh cũng không nhận ra (§5.4).
- **Sửa:** `decide(..., outside_penalty=p)` trừ `p` vào điểm của brand ngoài tập, thay vì loại. Đây đúng là π(b|t,k,s) của doc 10 §3.2: một prior, không phải bộ lọc.
- **Test:**
  - `test_soft_prior_keeps_a_strong_brand_outside_the_set`: phép tính;
  - `test_soft_prior_recovers_a_logo_pose_put_in_the_neighbouring_zone`: cơ chế trên pack thật. Zone `shoulder-l` không chứa Romantica; lọc cứng làm mất brand đó, prior mềm thì không.
- **Độ nhạy** (`report.json` → `prior_sweep`), vùng từ pose, SigLIP 2:

  | p | 0 | 0,005 | 0,01 | 0,02 | **0,03** | 0,05 | 0,08 | cứng |
  |---|---|---|---|---|---|---|---|---|
  | Mọi vị trí | 0,69 | 0,72 | 0,73 | 0,73 | **0,73** | 0,73 | 0,71 | 0,67 |
  | Ngực/lưng | 0,72 | 0,77 | 0,77 | 0,78 | **0,78** | 0,77 | 0,75 | 0,67 |

  Đường gần phẳng từ 0,005 đến 0,05; SigLIP v1 cũng phẳng từ 0,02 đến 0,05. Chọn **0,03**, giữa vùng phẳng của cả hai model.
  - `p` được chọn trên chính các crop báo cáo. Ở ngực/lưng, 0,03 trùng đỉnh (0,02 cũng vậy), nhưng mọi giá trị từ 0,005 đến 0,05 chỉ chênh ≤ 0,01, nên ảnh hưởng của việc chọn này nhỏ.
- **Đối chứng cho cơ chế:** với vùng oracle (luôn đúng), lọc cứng nhỉnh hơn prior mềm (0,72 so với 0,71). Prior mềm chỉ có lợi khi vùng là ước lượng có sai số, đúng như cơ chế dự đoán.
- **Giới hạn:** `p` đo bằng đơn vị cosine của SigLIP 2. Đổi model thì phải đo lại.

### 5.4 Logo chữ nhỏ trên patch trắng

- **Cơ chế:** dưới khoảng 30 px, chữ (Aon, Romantica, ACS, Cedar Court) mất hình dạng; chỉ còn "patch sáng có vệt màu". Embedding ảnh đóng băng không phân biệt được.
- **Không sửa trong B0.** Đây là việc của matcher học (Phase 2), hoặc của prior slot khi pose chắc chắn.
- **Thử biến thể một màu:** cần cho logo in đảo màu (`mono_variants`), nhưng chưa cứu được Romantica. File Romantica bản đen là file 0 byte (doc 13); pack mới có bản trắng.

### 5.5 Brand "hub" và chuẩn hoá theo trận: không bật mặc định

- **Cơ chế:** vài brand (khối màu của ATM, badge tròn của Paints & Lacquers) giống mọi crop và cướp crop của brand khác.
- **Đã thử:** `match_normalise`, z-score từng brand trên các crop của cùng một trận.
  - Test cơ chế: `test_match_normalisation_removes_a_hub`.
  - Trên E0, kết quả **ngược chiều theo model**: SigLIP v1 tăng 0,55 → 0,62, SigLIP 2 giảm 0,62 → 0,59.
  - Nguyên nhân: brand chiếm phần lớn crop của trận (KLG ở clip H) cũng bị trừ như một hub.
- **Kết luận:** `GENERIC_MATCH_NORM_MIN_CROPS = 0` (tắt). Phải đo lại trên trận đầy đủ, nơi phân bố brand cân hơn.
  - Biến thể "trừ trung bình top-k" (CSLS) đã thử trước đó: chỉ đưa hub về hoà, không tách được, nên bỏ.

### 5.6 Ảnh tham chiếu trống: logo trên tấm nền, logo vô hình, huy hiệu một màu

Tìm ra khi xem sheet duyệt gallery của artefact 3a.4 ([doc 13 §9](13-registry-packs.md)), không phải khi xem lỗi E0.

- **Cơ chế:** gallery tạo ba loại ảnh tham chiếu không còn hình logo.
  - Artwork đặt trên tấm nền đặc (MNA, EM Workwear): bản một màu tô cả alpha, nên ra một hình chữ nhật trơn.
  - Logo sáng trên nền kit sáng (logo trắng trên kem): gần như không thấy gì.
  - Huy hiệu đặc (Paints & Lacquers): bản một màu ra một cục tròn.
  - Ảnh trống giống mọi crop nhạt hoặc tối, nên làm hub. Lỗi xảy ra với bất kỳ CLB nào có artwork kiểu này, không riêng Bradford.
- **Sửa** (`gallery.py`):
  - `plate_colour` + `ink_mask`: tấm nền là một màu phủ ≥ 50 % ảnh, với điều kiện viền ngoài của logo là hình đặc (solidity ≥ 0,9) và có mực khác màu trên đó (≥ 2 %). Chỉ tô lại phần mực. Hai điều kiện sau thêm sau review 03: bản đầu nhận nhầm chữ đậm trên nền trong suốt (Arial Black "IBM", phủ 0,57–0,70) là tấm nền.
  - `visible_share`: bỏ màu nền nếu < 5 % điểm ảnh của logo khác nền ≥ 60 (thang 0–255).
  - `is_blob`: không tạo bản một màu khi phần mực là một khối liền (≥ 90 % trong một mảnh), không có lỗ thật (lỗ lớn nhất < 3 % diện tích) và gần lồi (solidity > 0,7).
    - Ngưỡng solidity 0,7 đọc từ 20 file logo Bradford: chữ 0,14–0,56, huy hiệu 0,78–1,0. **Phía trên ngưỡng chỉ có một brand** (Paints & Lacquers), nên đây là số chẩn đoán, chưa phải số đã kiểm trên CLB khác.
    - Điều kiện mảnh và lỗ thêm sau review 03, vì chữ đậm vượt 0,7 (Arial Black "B" 0,87). Lỗ: lòng chữ nhỏ nhất đo được là 6 % ("A" Arial Black); lỗ lớn nhất của huy hiệu Paints là 1,3 % (đốm sáng), nên 3 % nằm giữa.
    - Còn sót: một chữ cái đơn không có lòng, nét rất đậm (Arial Black "H", "L") vẫn bị coi là khối. Hậu quả là thiếu bản một màu, không sinh ảnh trống.
- **Test cơ chế:** `test_bold_lettering_is_not_taken_for_a_plate`, `test_blob_test_tells_bold_letters_from_a_speckled_badge`, `test_mono_of_artwork_on_a_plate_recolours_the_mark_not_the_plate`, `test_a_logo_invisible_on_a_background_is_not_rendered_there`, `test_no_single_ink_variant_of_a_solid_badge_silhouette`.
- **Tác động [ĐO-DA]**, cùng crop, cùng cache embedding của crop:

  | Cấu hình (ngực/lưng) | Trước | Sau |
  |---|---|---|
  | SigLIP 2, `pose` prior mềm | 0,779 | 0,784 |
  | SigLIP 2, `open` | 0,641 | 0,656 |
  | SigLIP v1, `pose` prior mềm | 0,591 | 0,630 |
  | SigLIP v1, `open` | 0,479 | 0,529 |

  Sửa sau review 03 không đổi quyết định nào trên 20 file Bradford (cùng tấm nền, cùng file bị coi là khối), nên gallery và số trên giữ nguyên.

  Với SigLIP 2, thay đổi nhỏ hơn nhiễu (141 → 142 trên 181 crop ở số headline), nên kết luận G0 không đổi. SigLIP v1 tăng 4–5 điểm: model yếu hơn bị ảnh trống kéo nhiều hơn. Đây là sửa lỗi đúng về cơ chế, không phải tối ưu số. Theo brand (`pose` prior mềm, mọi vị trí): Aon 0,03 → 0,06, ACS 0,73 → 0,77, KLG 0,88 → 0,90, Paints & Lacquers 0,89 → 0,85, Top Notch 0,93 → 0,90.

## 6. Vì sao chưa bán day-0, và con số thật có thể khác

Review độc lập 02 (`bradford_bulls_research/notes/2026-12-09_review-02-e0-matcher.md`) đã tính lại các số chính từ cache và khớp đúng. Review chỉ ra rằng bản đầu của doc này kết luận quá mức: bản đó xếp G0 vào dải 70–85% bằng Wilson CI. Các điểm dưới đây gồm cả phát hiện của review.

1. **Vùng ước lượng mới đo trên 2 clip highlight (G, H), 9 block thời gian ở ngực/lưng.** Tập này lệch về crop dễ (§3). Chưa đo trên trận đầy đủ, nơi góc camera rộng và logo nhỏ nhiều hơn.
2. **Không có đối thủ trong tập.** Detector RF-DETR chỉ biết 18 class của Bradford, nên logo đội kia gần như không vào E0. Khi chạy thật với localizer class-agnostic (Phase 1), tập ứng viên phải có "đội kia" và "none". Bài toán khó hơn, và độ chính xác sẽ thấp hơn.
   - Proxy: dùng 24 crop của brand không có artwork (Ellgren) làm "không phải brand của mình", và đặt ngưỡng từ chối theo margin (`report.json` → `reject_curve`). Kết quả [ĐO-DA]:

     | Proxy bị loại | Crop được giữ | Đúng và được giữ | Precision trên crop được giữ |
     |---|---|---|---|
     | 0% | 100% | 0,73 | 0,73 |
     | 80% | 79% | 0,67 | 0,84 |
     | 90% | 74% | 0,64 | 0,86 |

   - Proxy này nhỏ và chỉ là một hãng may. Với lớp "none" thật, ngực/lưng nhiều khả năng còn khoảng 0,60–0,70 [SL] (ước lượng của review 02), tức dưới ngưỡng 70%.
3. **Chỉ áo sân nhà, chỉ một CLB, một đài.** Kit khách và CLB khác chưa đo (LOCO, doc 11 §0).
4. **Nhãn là pseudo-label.** Có lỗi nhãn hệ thống (logo St Helens, §4); chưa có nhãn người.
5. **Có chẩn đoán trên chính dữ liệu đánh giá.** Các sửa đổi ở §5 được tìm ra khi xem lỗi trên chính 5 clip này. Mỗi sửa đổi có cơ chế và test tổng hợp, nhưng con số §3 vẫn là số **sau chẩn đoán**. Đánh giá sạch cần clip chưa xem: trận đầy đủ người dùng sẽ chọn.
6. **Ba brand không có artwork** (Ellgren, logo CLB, badge giải) không được tính. Thực tế day-0 sẽ không nhận ra chúng.

## 7. Việc tiếp

Theo thứ tự ưu tiên:

| # | Việc | Vì sao | Cần gì |
|---|---|---|---|
| 1 | Dán nhãn tay khoảng 200 crop logo đội kia ở G, H; đo false accept và AUROC với ngưỡng margin | Đúng câu hỏi G0 của doc 11 (mục 2 ở §6) | Khoảng 1 giờ dán nhãn |
| 2 | Chạy E0 trên ≥ 1 trận đầy đủ chưa xem, có kit khách, pose và nhãn người, rồi mới chốt G0 và thứ tự Phase 2/4 | Đánh giá sạch (mục 5 ở §6) | Người dùng chọn trận |
| 3 | Người duyệt 100 crop `audit_labels.jpg` | Chốt precision nhãn | 10 phút |
| 4 | Romantica: đối chiếu artwork với áo thật; xem slot ngực trên có cần thêm zone vai làm anchor không | 0/17 ở mọi cấu hình | Ảnh áo thật hoặc club xác nhận |
| 5 | Matcher học (Phase 2) | Logo chữ < 30 px (§5.4) | Dataset đa CLB (T1, máy Windows) |
| 6 | Club cung cấp artwork còn thiếu | Ellgren, logo CLB, Romantica bản đen | Hỏi club |

## 8. Tái lập

```
cd backend
conda run -n bradford_bulls_rfdetr python scripts/e0_constrained.py
```

- Lần đầu khoảng 15 phút trên M-series: NaFlex chạy trên CPU vì MPS thiếu một op.
- Crop, OCR và embedding của crop được cache trong thư mục output.
  - `crops_params.json` ghi `every_n`, `min_conf`, `pad` và danh sách clip. Nếu tham số khác cache, script dừng thay vì dùng lại crop cắt theo cách khác.
- Cache embedding gallery có khoá theo:
  - cấu hình `GENERIC_GALLERY_*`;
  - màu nền;
  - nội dung file logo;
  - mã nguồn `gallery.py`.
- Fact pipeline được ghép với crop theo kích thước khung đọc từ video, chọn fact gần nhất, và bắt buộc cùng brand (`evaluate.match_fact`).
