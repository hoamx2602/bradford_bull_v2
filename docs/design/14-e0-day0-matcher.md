# 14. E0: nhận dạng brand ở day 0 chỉ từ file logo (matcher B0, cổng G0)

> Thực hiện Phase 0 của [doc 11](11-plan-generic-platform.md), trên nhánh `feat/generic-platform`, ngày 2026-12-09. Phần registry dùng ở đây xem [doc 13](13-registry-packs.md).
>
> **Câu hỏi:** một CLB mới chỉ có Club Pack (file logo, ảnh kit, bảng brand→slot), chưa có video nào. Nhận dạng đúng brand được bao nhiêu?
>
> **Trả lời [ĐO-DA]:** cấu hình thực tế tốt nhất là SigLIP 2, gallery broadcast, prior mềm theo vùng ước lượng từ pose.
> - Top-1 ngực/lưng: **0,78** (95% CI 0,71–0,83, n = 181).
> - Top-1 mọi vị trí: **0,73** (0,68–0,77, n = 347).
>
> **G0: dải 70–85%.** Theo doc 11, vẫn làm tiếp, nhưng **chưa bán day-0**. Phase 2 (matcher học) là điều kiện trước khi bán. Với khách, cam kết hiện tại là "trận 1 + 30 phút QA". Lý do, và vì sao con số thật có thể thấp hơn, xem §6.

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

Script: `scripts/e0_constrained.py`. Kết quả: `DATA_ROOT/results/e0_2026-12-09/report.json`. Mọi số là top-1 trên crop có artwork, kèm Wilson 95% CI.

**SigLIP 2, gallery broadcast:**

| Ràng buộc | Mọi vị trí | Ngực/lưng (G0) |
|---|---|---|
| `open`, 717 crop | 0,62 (0,58–0,65) | 0,64 (0,59–0,69), n = 340 |
| `region` oracle, cứng | 0,72 (0,69–0,75) | 0,78 (0,73–0,82) |
| *cùng 347 crop có pose:* | | |
| `open` | 0,69 (0,64–0,74) | 0,72 (0,65–0,78), n = 181 |
| `pose`, lọc cứng | 0,67 (0,62–0,72) | 0,67 (0,60–0,73) |
| **`pose`, prior mềm 0,03** | **0,73 (0,68–0,77)** | **0,78 (0,71–0,83)** |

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
| Tốt | MCP 0,93; Paints & Lacquers 0,87; KLG 0,82; Top Notch 0,71 | |
| Kém | Romantica 0,03 | ACS |
| | Aon 0,11 | Top Notch, Cedar Court |
| | ATM 0,10 | Chadwick Lawrence, Paints & Lacquers |

Nhóm kém nhầm vì cùng một cơ chế, xem §5.4.

**Biến thể khác:**

| Biến thể | Kết quả | Kết luận |
|---|---|---|
| SigLIP v1 | Thấp hơn v2 ở mọi cấu hình có ràng buộc | |
| Gallery `plain` (logo phẳng, không biến đổi) | Thấp hơn broadcast khoảng 0,27 ở `open` | |
| OCR | Đọc được chữ ở 295/741 crop. Khi OCR thay quyết định (159 crop), đúng 0,97. Nhưng top-1 tổng **không tăng**: `image+ocr` 0,61 so với `image` 0,62 | Những crop OCR đọc được là crop to, rõ, mà ảnh vốn đã nhận đúng. OCR chỉ có ích khi cần độ chắc chắn của một quyết định (§7) |

## 4. Audit nhãn

Contact sheet `audit_labels.jpg` (100 crop ngẫu nhiên, seed 0) đã được xem bằng mắt:
- **0 crop nhãn sai rõ ràng;** 6 crop quá nhỏ để phán (#1, 5, 6, 14, 28, 59).
- Nếu tính cả 6 crop đó là sai, precision của pseudo-label ≥ 0,94 (Wilson 0,88–0,97).
- Sheet lỗi `errors_best.jpg` cho thấy một loại lỗi nhãn có hệ thống: **logo CLB St Helens bị gán `top_notch`** (ít nhất 6 crop ở clip G). Những crop đó tính là lỗi của matcher, nên con số ở §3 hơi thấp hơn thật.
- **Chưa có nhãn người.** Doc 11 yêu cầu audit 100 crop trước khi chốt; người dùng cần duyệt 100 crop đó (`audit_index.json`).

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

- **Cơ chế:** zone pose thô. Logo nằm gần ranh giới hai slot rơi vào zone bên cạnh, và lọc cứng khi đó loại luôn brand đúng.
  - Tập ứng viên từ pose chứa brand đúng ở **299/353 crop (85%)**.
  - Romantica (ngực trên phải) bị gán `shoulder-l` ở 12/17 crop.
  - MCP có crop bị gán `abdomen` hoặc `shoulder` do pose nhầm mặt trước và mặt sau.
  - Vì vậy lọc cứng theo pose **thấp hơn** không lọc: 0,67 so với 0,69.
- **Sửa:** `decide(..., outside_penalty=p)` trừ `p` vào điểm của brand ngoài tập, thay vì loại. Đây đúng là π(b|t,k,s) của doc 10 §3.2: một prior, không phải bộ lọc.
- **Test:** `test_soft_prior_keeps_a_strong_brand_outside_the_set`.
- **Độ nhạy** (`report.json` → `prior_sweep`), vùng từ pose, SigLIP 2:

  | p | 0 | 0,005 | 0,01 | 0,02 | **0,03** | 0,05 | 0,08 | cứng |
  |---|---|---|---|---|---|---|---|---|
  | Mọi vị trí | 0,69 | 0,72 | 0,73 | 0,73 | **0,73** | 0,73 | 0,71 | 0,67 |
  | Ngực/lưng | 0,72 | 0,77 | 0,77 | 0,78 | **0,78** | 0,77 | 0,75 | 0,67 |

  Đường gần phẳng từ 0,005 đến 0,05; SigLIP v1 cũng phẳng từ 0,02 đến 0,05. Chọn **0,03**, giữa vùng phẳng, không phải đỉnh.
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

## 6. Vì sao chưa bán day-0, và con số thật có thể khác

1. **Vùng ước lượng mới đo trên 2 clip highlight (G, H).** Chưa đo trên trận đầy đủ, nơi góc camera rộng và logo nhỏ nhiều hơn.
2. **Không có đối thủ trong tập.** Detector RF-DETR chỉ biết 18 class của Bradford, nên logo đội kia gần như không vào E0. Khi chạy thật với localizer class-agnostic (Phase 1), tập ứng viên phải có "đội kia" và "none". Bài toán khó hơn, và độ chính xác sẽ thấp hơn.
3. **Chỉ áo sân nhà, chỉ một CLB, một đài.** Kit khách và CLB khác chưa đo (LOCO, doc 11 §0).
4. **Nhãn là pseudo-label.** Có lỗi nhãn hệ thống (logo St Helens, §4); chưa có nhãn người.
5. **Có chẩn đoán trên chính dữ liệu đánh giá.** Bốn sửa đổi ở §5 được tìm ra khi xem lỗi trên chính 5 clip này. Mỗi sửa đổi có cơ chế và test tổng hợp, nhưng con số §3 vẫn là số **sau chẩn đoán**. Đánh giá sạch cần clip chưa xem: trận đầy đủ người dùng sẽ chọn.
6. **Ba brand không có artwork** (Ellgren, logo CLB, badge giải) không được tính. Thực tế day-0 sẽ không nhận ra chúng.

## 7. Việc tiếp

| Việc | Vì sao | Cần gì |
|---|---|---|
| Chạy E0 trên ≥ 1 trận đầy đủ chưa xem, có kit khách | Đánh giá sạch (mục 5 ở §6) | Người dùng chọn trận |
| Người duyệt 100 crop `audit_labels.jpg` | Chốt precision nhãn | 10 phút |
| Thêm "đội kia/none" vào tập ứng viên, đo false accept | Mục 2 ở §6 | Phase 1 localizer, hoặc crop đối thủ dán nhãn tay |
| Ngưỡng từ chối theo margin + OCR | Báo "không chắc" thay vì đoán sai; OCR đúng 0,97 khi có chữ | Làm sau khi có đối thủ trong tập |
| Matcher học (Phase 2) | Logo chữ < 30 px (§5.4) | Dataset đa CLB (T1, máy Windows) |
| Club cung cấp artwork còn thiếu | Ellgren, logo CLB, Romantica bản đen | Hỏi club |

## 8. Tái lập

```
cd backend
conda run -n bradford_bulls_rfdetr python scripts/e0_constrained.py
```

- Lần đầu khoảng 15 phút trên M-series: NaFlex chạy trên CPU vì MPS thiếu một op.
- Crop, OCR và embedding được cache trong thư mục output. Cache gallery có khoá theo cấu hình (cỡ, số bản, mono, motion, cast, màu nền).
- Đổi `GENERIC_GALLERY_*` thì gallery được render lại.
