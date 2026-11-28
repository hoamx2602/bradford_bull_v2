# 05. Body zones / pose / gán kit-slot — đánh giá & giải pháp

> **Tóm tắt.** Công đoạn này gán mỗi logo vào 1 trong 18 kit slot bằng "anchor gần nhất" dựng từ COCO-17 keypoints. Kết quả được dùng cho Location Breakdown (AI %, Visibility %) và hình 3D body. EMV **không** dùng slot: `pricing.py` định giá theo brand.
>
> **Độ chính xác đo được.** Slot của pose **trùng với slot mà quy định kit gán cho brand đó chỉ 50%** (69.453 detection, 18 video trong `app.db`) và 60% (2.624 logo, 7 clip, chạy lại với `yolo11x-pose`). Lật trước/sau xảy ra **19–25%**.
>
> **Lỗi lớn hơn nằm ở tầng báo cáo.** AI % theo location bỏ qua brand (`routes_analyses.py:113-133`). Vì vậy "Collar Back (MNA Support)" chỉ có 0,1% exposure thực sự là MNA Support, "Sleeve 1 (Lawrence)" nhận 5,9% dù Lawrence không phải class của detector, và "Top Back (MCP)" bị báo 2,4% trong khi MCP thực tế chiếm 12,7%.
>
> **Giải pháp chọn.** Bỏ pose khỏi đường tính giá trị. Slot = **tra bảng brand→slot từ quy định kit** (chính xác bằng độ chính xác brand của detector, chi phí 0). Pose chỉ còn dùng để:
> - (a) tách brand xuất hiện ở ≥2 slot (Ellgren: ngực vs tất);
> - (b) kiểm tra tính hợp lý, gắn cờ detection ở vùng "không thể".
>
> Tiết kiệm ~0,2 s/frame. Effort khoảng 3–4 ngày công.
>
> **Trạng thái 2026-11-28.**
> - **Z1 đã sửa** (người dùng đồng ý): AI % / Visibility % của mỗi location giờ chỉ tính detection **đúng brand** của location đó (gộp alias), bất kể pose đặt logo ở đâu. Pose chỉ còn dùng để chia một brand có ở nhiều location.
> - Trên 18 video trong DB, mỗi video một analysis [ĐO-DA]: Sleeve 3 (Bartercard) 14,8 → 4,8 %; Top Back (MCP) 2,5 → 11,1 %. EMV không đổi.
> - Pose chạy một lần mỗi frame (Z9, qua doc 04).
> - Việc còn lại ở [05b](05b-zones-backlog.md); kết quả ở §8.

---

## 1. Công đoạn này làm gì (code hiện tại)

**Pose** (`backend/app/pipeline/pose.py:18-50`):
- Model là `yolo11x-pose` (`.env:5`; default `yolo11n-pose`, `config.py:169`), `imgsz=min(1280,960)`, `conf=0.35`, chạy trên frame 2 fps (`orchestrator.py:125-127`).
- Detection đã bị team filter loại thì **không** bao giờ tới đây (`orchestrator.py:122-126`).
- Cùng model này cũng đã chạy một lần trong `TeamTracker._keypoints_for` (`teamid/tracker.py:140`). Như vậy mỗi frame bị suy luận pose **hai lần**, tốn 0,202 s/frame đo trên MPS.

**18 slot** (`bodyzones.py:40-52`): chest-center/l/r, shoulder-l/r, sleeve-l/r, abdomen, back-top/center/lower, shorts-front-l/r, shorts-back, shorts-leg-l/r, sock-l/r.

**Dựng anchor** (`bodyzones.py:76-169`):
- Keypoint được dùng khi conf ≥ 0,3 (`:33`).
- **Trước/sau:** `_is_back_view` = không có điểm mặt nào (mũi, 2 mắt) đạt conf ≥ 0,3, nhưng có đủ 2 vai (`:69-73`).
- **Trái/phải** theo **toạ độ x ảnh**, không theo giải phẫu (`:88-94`).
- **Lưng:** back-top / center / lower nằm ở 0,18 / 0,45 / 0,75 của đường vai-giữa → hông-giữa; shorts-back ở 1,05.
- **Ngực:** chest-l/r ở 0,28 dọc vai→hông cùng bên; chest-center ở 0,42; abdomen ở 0,75.
- Sleeve = trung điểm vai–khuỷu. Shorts-front hoặc shorts-leg = trung điểm hông–gối. Sock = trung điểm gối–cổ chân.

**Gán** (`bodyzones.py:191-209`):
- Người được chọn theo (bbox chứa tâm logo trước, rồi khoảng cách tâm). Đây là cùng kiểu mơ hồ với `assign_owner`.
- Slot = **anchor gần nhất, không có ngưỡng khoảng cách**. Hệ quả là mọi logo đều nhận một slot (đo: 99–100%).

**Location Breakdown** (`location_breakdown.py:187-213`, `api/routes_analyses.py:113-133`):
- Mỗi location (taxonomy khách) map tới **một anchor** (`db/base.py:65-82`).
- AI % của location = quality của **toàn bộ** detection rơi vào anchor đó, **mọi brand**, chia đều nếu nhiều location chung anchor.
- Brand chỉ dùng để hiển thị (docs/11 §6.3 thừa nhận điều này).

**Seed location** (`db/base.py:65-82`, khớp `location_configs` trong `bradford_bulls_data/backend/app.db`):

| Location | Anchor | Brand |
|---|---|---|
| Main Sponsor | chest-center | top_notch / floor_tonic |
| Collar Back | back-top | mna_support_service |
| Collar Bone | chest-l | mna_cladding |
| Chest (opp Badge) | chest-r | **romatica** (2026-11-28: sửa thành `romantica`, doc 02 §8.1) |
| Sleeve 1 | sleeve-l | **lawrence** |
| Sleeve 2 | sleeve-r | atm |
| Sleeve 3 | **shoulder-l** | bartercard |
| Top Back / Nape Neck | back-top | mcp / fairway |
| Bottom Back | back-lower | **asc_group** |
| Top Back Shorts | shorts-back | klg |
| Shorts Front | shorts-front-l | **cedar_court** |
| Shorts Back 1 / 2 | shorts-leg-l / -r | aon / paints_lacquers |
| Socks front / back | **sock-l / sock-r** | ellgren / em_workwear |

---

## 2. Điểm yếu

**Cách đo.** Ảnh kit 2025/26 (`registry/super_league/clubs/bradford_bulls/kits/home.jpg`) cho thấy mỗi sponsor có **đúng một vị trí cố định** trên kit. Ví dụ: Top Notch ở giữa ngực; MCP và Fairway ở lưng trên; ACS ở lưng dưới; KLG ở cạp quần sau; AON / Paints & Lacquers ở hai ống quần sau; ATM / Bartercard ở tay trái; Romantica ở ngực phải; MNA Cladding / Support ở hai xương đòn; EM Workwear ở tất. Ngoại lệ duy nhất là Ellgren, xuất hiện ở ngực dưới cổ áo và ở tất.

Vì vậy "slot đúng" của mỗi detection **suy ra được từ brand**. Tỉ lệ slot-pose trùng slot-brand là cận dưới của độ chính xác zone, vì lỗi brand của detector cũng bị tính vào. Có hai mức so khớp:
- **exact:** đúng anchor. Riêng tay áo / vai chấp nhận cả hai bên, vì không xác định được bên.
- **region:** đúng vùng thô (áo-trước, áo-sau, quần, tay/vai, tất).

Script: `scratchpad/zones/acc.py`, `purity.py`, `measure.py`, `analyse.py`.

| # | Điểm yếu | Bằng chứng | Ảnh hưởng | Độ chắc |
|---|---|---|---|---|
| Z1 | AI % theo location **bỏ qua brand** | Độ "sạch" của anchor (tỉ trọng quality của đúng brand location đó): Collar Back 0,1%, Collar Bone 0,7%, Sleeve 1 0%, Sleeve 2 2,4%, Sleeve 3 7,8%, Socks front 5,8%, Shorts Front 0% | **Cột AI % / Visibility % gần như vô nghĩa cho ≥8/16 location** | Đo (69k detection) |
| Z2 | Slot pose sai so với quy định kit | exact 50,2% / region 80,4% (DB). exact 60% / region 78% (7 clip, x-pose) | Thêm nhiễu cho Z1; hình 3D body sai | Đo (cận dưới) |
| Z3 | Lật trước/sau | 25,1% (DB), 19% (7 clip) với brand chỉ-trước/chỉ-sau | KLG bị đẩy sang abdomen 18%; ACS sang abdomen 23% | Đo |
| Z4 | Trái/phải theo x ảnh | Sleeve-l/-r và shorts-leg-l/-r đổi nghĩa theo hướng người quay; sock-l/sock-r được dùng làm "tất trước/sau" | Location theo bên không đo được bằng thiết kế | Code + đo |
| Z5 | Anchor gần nhất không ngưỡng; anchor vắng thì trượt sang anchor khác | Romantica 43% → shoulder-l; MCP 39% → shoulders; Fairway 67% → shoulders | Close-up mất hông nên mất anchor ngực, logo trượt lên vai | Đo |
| Z6 | Seed location sai / key lệch | `romatica` ≠ class `romantica`; `asc_group` vs `acs_group` (2 key cùng tồn tại); `cedar_court` ≠ `cch`; `lawrence` không phải class; Sleeve 3 → shoulder-l; Socks front/back → sock-l/-r. Ellgren seed ở tất nhưng thực tế chủ yếu ở ngực | Location trống hoặc nhận exposure của brand khác | Code + DB |
| Z7 | Chọn người theo bbox | 27% logo nằm trong ≥2 bbox (doc 04 §2 W3) | Anchor lấy từ người sai | Đo |
| Z8 | Chạy sau team filter | Zone chỉ tính trên detection còn sống (66,6% recall) | Tỉ trọng zone lệch theo lỗi filter (logo quần bị vứt nhiều hơn) | Đo gián tiếp |
| Z9 | Pose chạy 2 lần | `tracker.py:140` + `pose.py:25` | +0,20 s/frame (~40 phút/trận) | Đo |

### Z1 — AI % tính theo vùng, không theo brand
**Nguyên nhân.** `compute_location_ai_percentages` lấy `quality(anchor)` (`location_breakdown.py:207-211`), và `facts` không bao giờ được lọc theo `brandKey`.

**Bằng chứng** (`purity.py`, 18 video duy nhất, weight = size·pos·clarity·obb):

| Location (brand) | Anchor | % quality anchor là đúng brand | Top brand thực ở anchor | AI % zone (hiện tại) | AI % theo brand |
|---|---|---|---|---|---|
| Main Sponsor (Top Notch) | chest-center | 64,3% | top_notch 64%, floor_tonic 16%, ellgren 11% | 12,0 | 9,5 |
| Collar Back (MNA Support) | back-top | **0,1%** | mcp 84% | 2,4 | 1,5 |
| Collar Bone (MNA Cladding) | chest-l | **0,7%** | romantica 37%, ellgren 20% | 3,2 | 0,8 |
| Chest opp Badge (Romantica) | chest-r | 16,0% | ellgren 26%, bartercard 20% | 2,1 | 6,3 |
| Sleeve 1 (Lawrence) | sleeve-l | **0%** | bartercard 30%, top_notch 17% | 5,9 | 0 (không class) |
| Sleeve 2 (ATM) | sleeve-r | 2,4% | bartercard 37%, klg 17% | 2,1 | 4,3 |
| Sleeve 3 (Bartercard) | shoulder-l | 7,8% | romantica 23%, mcp 20% | **16,5** | 5,5 |
| Top Back (MCP) | back-top | 83,7% | mcp 84% | 2,4 | **12,7** |
| Top Back Shorts (KLG) | shorts-back | 83,7% | klg 84% | 21,9 | 24,9 |
| Shorts Front (Cedar Court) | shorts-front-l | 0% (key lệch) | aon 31%, klg 27% | 6,8 | 0 (cch có detection) |
| Socks front (Ellgren) | sock-l | 5,8% | em_workwear 63% | 2,2 | 4,1 |

Đây là lỗi nặng nhất của công đoạn. Docs/10 §6 giải thích "Sleeve 3 Bartercard AI 24% vs Human 4%" là do "detector over-detect Bartercard". Đo cho thấy chỉ 7,8% quality ở anchor đó là Bartercard. Phần còn lại là Romantica, MCP, Chadlaw rơi vào `shoulder-l`. Như vậy **AI Adjusted (β-blend) đang hiệu chỉnh một con số đo sai**, chứ không phải bias detector.

### Z2–Z3 — Độ chính xác slot của pose

**Theo brand** (DB, 69.453 detection):

| Brand | n | exact | region |
|---|---|---|---|
| klg | 13.359 | 0,55 | 0,72 |
| mcp | 8.530 | 0,41 | 0,86 |
| aon | 7.667 | 0,31 | 0,88 |
| paints_lacquers | 7.499 | 0,29 | 0,86 |
| top_notch | 4.829 | 0,74 | 0,77 |
| romantica | 4.447 | 0,22 | 0,95 |
| em_workwear | 3.153 | 0,87 | 0,87 |
| atm | 2.343 | 0,89 | 0,89 |
| fairway | 887 | 0,26 | 0,97 |

**Theo loại shot** (7 clip, 2.624 logo, `analyse.py`):

| Shot | n | tỉ trọng | exact | region | lật trước/sau |
|---|---|---|---|---|---|
| wide (người < 25% H) | 36 | 1% | 0,45 | 0,81 | 0,29 |
| medium | 599 | 23% | 0,60 | 0,80 | 0,18 |
| close-up (> 60% H hoặc chạm mép) | 1.988 | **76%** | 0,60 | 0,77 | 0,19 |

**Theo clip:** từ A 0,33 (Castleford, chồng lấn nhiều) đến H 0,77 (Doncaster).

**Nguyên nhân lật trước/sau (Z3).** `_is_back_view` dựa vào việc **không** có điểm mặt. YOLO-pose (train trên COCO) thường "đoán" mũi/mắt với conf > 0,3 cả khi người quay lưng. Điều ngược lại cũng xảy ra: close-up mặt bị cắt khỏi khung trên, hoặc mặt mờ vì chuyển động, nên mất mặt và bị tính là quay lưng. Hệ quả: KLG (cạp quần sau) rơi vào abdomen 18% và shorts-front 12%; ACS (lưng dưới) rơi vào abdomen 23%; Top Notch rơi vào back-center 6%.

**Nhận định.** Pose ở rugby broadcast không đủ cho slot cấp anchor: exact ≤ 60%, và chỉ ~78–80% đúng vùng thô.

### Z4 — Trái/phải theo ảnh
Thiết kế cố ý dùng "trái người xem" (`bodyzones.py:13-16`) để khỏi phải biết hướng người. Nhưng sponsor gắn với **bên giải phẫu**: ATM và Bartercard ở tay trái cầu thủ; AON ở ống quần sau phải.
- Quay mặt thì tay trái cầu thủ nằm bên phải ảnh. Quay lưng thì nằm bên trái ảnh. Vì vậy "Sleeve 1 = sleeve-l" và "Sleeve 2 = sleeve-r" trộn tay trái với tay phải theo tỉ lệ góc quay.
- "Socks front/back = sock-l/-r" sai về khái niệm: trước/sau không phải trái/phải.

### Z5 — Anchor gần nhất không ngưỡng
- **Close-up chiếm 76%** và thường mất hông. Khi đó không có `chest-l/r/center` (cần cả vai và hông), chỉ còn `shoulder-*` và `sleeve-*`, nên logo ngực rơi vào vai. Ví dụ Romantica: 43% shoulder-l, chỉ 22% chest-l.
- Không có ngưỡng khoảng cách, nên logo cách anchor nửa thân người vẫn được gán. Với các logo này, chỉ số "attributed" ~100% là ảo.

### Z6 — Seed và key
- Brand key trong seed lệch với class detector: `romatica` vs `romantica`, `asc_group`/`acs_group`, `cedar_court` vs `cch`. `colors.py:22` có `ALIASES`, nhưng breakdown không dùng. **2026-11-28 (doc 02 §8.1):** `romatica`/`acs_group` đã gộp qua `config.BRAND_ALIASES` trong `normalize_class`; `cedar_court` vs `cch` còn chờ club xác nhận (02b L3).
- `lawrence` không có trong detector (`config.py:356-358`). Trên kit, Lawrence ở tay áo phải phía trước, và "LAWRENCE" trên lưng là **tên cầu thủ**, không phải sponsor. Nếu sau này train class Lawrence, phải tránh nhầm với tên in trên lưng.
- Memory dự án: Ellgren thực tế ở giữa ngực dưới cổ áo (kit 2026). Đo DB: Ellgren 58% ở vùng ngực, 12% ở tất.

### Z7–Z9
- **Z7.** Xem doc 04 W3: mask giải quyết 88% ca mơ hồ.
- **Z8.** Body zone chỉ thấy detection đã qua filter, nên tỉ trọng vùng thừa hưởng bias của filter (logo quần, lưng bị gán nhầm owner và bị vứt nhiều hơn).
- **Z9.** Hai lần pose: lãng phí thuần.

### Slot có thật sự cần cho định giá không?
1. **EMV không dùng slot.** `pricing.py` nhận `logos` theo brand. `exposure.aggregate_logos` gom theo brand. Không chỗ nào đọc `body_zone` ngoài breakdown và hình 3D.
2. **Quy định kit cố định vị trí.** Mỗi sponsor mua một vị trí cụ thể (ảnh kit + hợp đồng). Brand detector đúng thì slot đúng theo định nghĩa: P(slot đúng) = P(brand đúng). P(brand đúng) đang là chủ đề của doc detection, và ước lượng hiện tại cao hơn nhiều so với 50–60% của pose.
3. **Ngoại lệ:**
   - (a) Brand ở ≥2 slot (Ellgren ngực+tất). Cần tách thô (trên/dưới gối), không cần 18 anchor.
   - (b) Nếu CLB bán **cùng brand ở hai vị trí giá khác nhau**. Khi đó chỉ cần phân biệt các slot của brand đó, đây là bài toán K-lớp nhỏ.
   - (c) Phân tích "mặt trước vs mặt sau được thấy bao nhiêu" để tư vấn bán vị trí. Đây là analytics, không phải định giá.
4. **Dùng hữu ích còn lại của pose:** kiểm tra tính hợp lý. Detection "KLG" mà nằm ở vùng ngực trên một skeleton tin cậy cao thì nhiều khả năng sai brand (hoặc là board/overlay), nên đưa sang REVIEW / verifier (doc 04 G2).

**Kết luận:** slot **không cần** suy ra từ pose cho định giá. Nó nên được **tra từ brand**.

---

## 3. SOTA — các hướng hiện có

| Hướng | Ý tưởng / con số | Phù hợp với dự án? |
|---|---|---|
| **YOLO11-pose** [V: Ultralytics, AGPL-3.0] | COCO-17, bottom-up+box. MPS: n 0,098 s, x 0,202 s/frame (đo) | Đang dùng. Đủ cho tie-break/plausibility, không đủ cho 18 anchor (đo 60%) |
| **ViTPose** [Xu et al., NeurIPS 2022, arXiv 2204.12484] | Top-down ViT; 80,9 AP COCO test-dev (ViTAE-G), 81,1 ensemble | Chính xác hơn ~10 AP so với YOLO-pose cỡ nhỏ, nhưng top-down nên chi phí tăng theo số người, và vẫn là COCO-17. **Không sửa được** Z1/Z4/Z6. Không đáng |
| **RTMPose** [Jiang et al., arXiv 2303.07399] | RTMPose-m 75,8 AP, 90+ FPS CPU i7. RTMW cho whole-body [arXiv 2407.08634] | Nhanh, có ONNX. Không có số Apple. Cùng giới hạn COCO-17 |
| **Sapiens** [Khirodkar et al., ECCV 2024, arXiv 2408.12569] | Foundation người 0,3–2B tham số, 1K input; body-part seg 28 lớp (có torso); +17,1 mIoU Humans-2K | Part-seg đúng bài toán "vùng áo", nhưng 0,3B+ ở 1024 px trên MPS rất chậm, và không có lớp "quần trước/sau" theo nghĩa slot sponsor. Memory: đã cân nhắc và loại vì nặng/đơn người. **Không chọn** |
| **DensePose** [Güler et al., CVPR 2018, arXiv 1802.00434] | Map pixel→bề mặt SMPL (24 part, có trước/sau thân) | Lý thuyết giải được Z3 (part torso trước/sau). Thực tế trong dự án: CPU-only trên Mac ~1 s/frame; 32% ô ROI đổi nhãn mỗi frame (memory). **Loại** |
| **SAM 3D Body + MHR** [Meta, CVPR 2026, arXiv 2602.15989; MHR arXiv 2511.15586] | Mesh toàn thân từ 1 ảnh, prompt bằng keypoint/mask. Trong dự án: 18.439 vertex có nhãn part cố định; churn 12,5% vs 18,0% pose; **4,4 s/frame MPS** (env `bradford_bulls_sam3d`) | Tốt nhất về hình (overlay demo), có trước/sau từ mesh. 4,4 s/frame ≈ 15 h/trận @2 fps, nên chỉ dùng cho demo/overlay, **không** cho định giá |
| **SCHP human parsing** [Li et al., TPAMI, arXiv 1910.09777; code PeikeLi/Self-Correction-Human-Parsing] | Parsing 20 lớp (LIP: upper-clothes, pants, left/right arm…), đơn người | Có "upper-clothes/pants" nhưng không có trước/sau. Model 2019, đơn người. Không cần |
| **Pose2Seg / OCHuman** [CVPR 2019, arXiv 1803.10683] | Tách người theo skeleton trong che khuất | Liên quan Z7. Đã xử lý bằng mask (doc 04) |
| **Tra bảng brand→slot** (không ML) | Slot = f(brand, kit), lấy từ quy định kit / hợp đồng | **Chọn.** Đúng bằng P(brand đúng), chi phí 0, tổng quát hoá ngay cho CLB mới (đầu vào sẵn có: quy định kit) |

---

## 4. Giải pháp đề xuất

### 4.1 Kiến trúc
1. **Bảng `kit_slots`** cho mỗi (CLB, mùa, kit), với các cột: `brand_key`, `slot_id`, `side_anatomical`, `face` (front/back/side), `region` (shirt/shorts/sleeve/sock), `contract_location_id`.
   - Nhập một lần từ quy định kit / ảnh kit, mất khoảng 20 phút cho mỗi CLB.
   - Một brand có thể có nhiều dòng (Ellgren: `chest-center` + `sock-*`).
2. **Gán slot cho detection:**
   ```
   rows = kit_slots[brand]
   if len(rows)==1: slot = rows[0]                        # ~95% brand
   else: chọn dòng theo region thô:
         region = 'sock' nếu cy > y(knee) của owner (pose) hoặc cy > 0.72·h(owner mask/bbox)
                  'shirt' ngược lại
   ```
   Owner lấy từ mask (doc 04 §4.3), nên không cần pose cho ~95% brand.
3. **AI % / Visibility % theo location** = quality / on-screen của detection có `brand_key` (qua alias map `colors.ALIASES`, mở rộng `cch→cedar_court`) **và** `slot` thuộc location đó.
   - Sửa trong `location_breakdown.compute_location_ai_percentages` và `routes_analyses._build_breakdown`: lọc `facts` theo brand trước khi chia segment.
   - Bỏ cơ chế "chia đều anchor dùng chung" (docs/10 §5.2), vì mỗi location giờ có số riêng.
4. **Plausibility flag.**
   - Khi pose của owner tin cậy (≥ 2 vai + 1 hông, conf ≥ 0,5): tính region thô của logo (áo/quần/tay/tất theo vị trí so với vai-hông-gối).
   - Nếu region ≠ region của brand trong `kit_slots`: gắn `slot_conflict=True` và đưa vào REVIEW / verifier (doc 04 G2). Không tự loại.
   - Region thô đạt ~78–80% (đo), nên đây là **bằng chứng yếu**, chỉ để xếp ưu tiên audit.
5. **Bỏ pose trùng.** Tái dùng keypoints của `TeamTracker`. Bỏ `PoseEstimator` khỏi vòng lặp chính (`orchestrator.py:79, 125-127`).
6. **Hình 3D body và overlay.** Tô màu theo `kit_slots`, nhận exposure theo brand. Overlay demo vẫn dùng SAM 3D Body offline (memory `bodyseg-mesh-sam3d`), tách khỏi đường số liệu.
7. **Front/back analytics (tuỳ chọn, không định giá).** Đã có từ `face` trong `kit_slots`: logo MCP luôn là "back".

### 4.2 Vì sao chọn
- **Chính xác.** Độ chính xác bị chặn trên bởi brand accuracy của detector, mà detector là thứ đang được đầu tư (doc detection). Pose đo được chỉ 50–60% exact.
- **Rẻ.** Không thêm model, và còn giảm 0,2 s/frame.
- **Tổng quát hoá.** CLB mới chỉ cần quy định kit, là thứ chủ dự án nói sẵn có. Không cần label pose/parsing.
- **Giải thích được với CLB.** "Logo X được tính cho vị trí X vì hợp đồng đặt X ở đó; độ tin cậy = độ tin cậy nhận brand". Cách giải thích này phù hợp với mối lo của CLB về công thức (owner concern #2).

### 4.3 Dự phòng
Nếu CLB yêu cầu **đo** vị trí cho brand đặt ở ≥2 chỗ giá khác nhau:
- Huấn luyện detector với class tách theo vị trí (vd `ellgren_chest`, `ellgren_sock`): cùng logo, ngữ cảnh khác. RF-DETR/YOLO học ngữ cảnh khá tốt.
- Hoặc dùng region thô từ pose (78–80%) có cờ độ tin cậy.
- Không dùng 18 anchor.

### 4.4 Chi phí & effort
| Việc | Ngày công |
|---|---|
| Bảng `kit_slots` + migration + UI Settings (thay Location→Anchor bằng Location→Brand→Slot) | 1,5 |
| Sửa AI %/Visibility theo brand + alias map + test | 1 |
| Rule Ellgren / region thô + plausibility flag | 0,5 |
| Bỏ pose trùng, tái dùng keypoints | 0,5 |
| Cập nhật docs/10, docs/11, xlsx "AI % Detail" | 0,5 |
| **Tổng** | **~4** |

Compute: −0,20 s/frame (≈ −40 phút/trận @2 fps trên MPS).

### 4.5 Rủi ro
- **Lỗi brand lan sang slot.** Detector nhầm brand thì slot cũng sai. Nhưng hiện nay lỗi brand cũng đã sai EMV theo brand. Chặn bằng verifier (doc 04 G2) và audit.
- **Seed lịch sử.** Video cũ có thể đổi số đáng kể (vd Top Back 2,4% → 12,7%). Cần ghi chú phiên bản công thức trong Excel.
- **Kit thay đổi giữa mùa** (sponsor mới). `kit_slots` phải có hiệu lực theo ngày trận.

---

## 5. Kiểm chứng

| # | Thí nghiệm | Metric | Ngưỡng | Dữ liệu |
|---|---|---|---|---|
| B1 | Audit 300 detection ngẫu nhiên (dùng chung mẫu với doc 04 E2): người xem crop + ngữ cảnh, ghi brand đúng? slot đúng theo kit? | Accuracy slot theo bảng tra; accuracy slot theo pose (so sánh) | Bảng tra ≥ 95% (≈ brand precision); pose báo cáo để đối chứng | ~45 phút (cùng phiên audit) |
| B2 | Ellgren ngực vs tất trên 100 detection Ellgren | Accuracy rule region | ≥ 97% | 15 phút |
| B3 | Plausibility flag: tỉ lệ cờ `slot_conflict` là lỗi brand thật | Precision của cờ | ≥ 30% thì đáng đưa vào REVIEW (nếu thấp hơn, chỉ log) | Lấy từ B1 |
| B4 | So AI % cũ vs mới trên M01 và clip H; đối chiếu "Human AI %" người nhập | Chênh lệch theo location; tương quan với Human AI % | Spearman(mới, human) > Spearman(cũ, human) | Có sẵn |
| B5 | Regression: tổng exposure / EMV theo brand không đổi khi đổi slot logic | Khác biệt EMV | 0 (EMV không dùng slot) | Unit test |

---

## 6. Lộ trình
| Tuần | Việc | Phụ thuộc |
|---|---|---|
| 1 | Sửa AI % theo brand + alias (Z1, Z6): lợi ích lớn nhất, rủi ro thấp | — |
| 1 | Bỏ pose trùng (Z9) | Doc 04 (TeamTracker giữ pose) |
| 2 | Bảng `kit_slots` + UI + rule Ellgren | Quy định kit từ CLB |
| 3 | Plausibility flag → REVIEW | Doc 04 G2 (verifier, bucket REVIEW) |
| 7–8 | B1–B3 trong phiên audit chung | Doc 09 (protocol audit) |
| sau | Overlay SAM 3D Body chỉ cho demo | — |

---

## 7. Tài liệu tham khảo
- [PR] Xu Y. et al. *ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation.* NeurIPS 2022. https://arxiv.org/abs/2204.12484
- [PRE] Jiang T. et al. *RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose.* 2023. https://arxiv.org/abs/2303.07399 ; *RTMW* https://arxiv.org/abs/2407.08634
- [PR] Khirodkar R. et al. *Sapiens: Foundation for Human Vision Models.* ECCV 2024. https://arxiv.org/abs/2408.12569
- [PR] Güler R. A., Neverova N., Kokkinos I. *DensePose: Dense Human Pose Estimation In The Wild.* CVPR 2018. https://arxiv.org/abs/1802.00434
- [PR] Meta AI. *SAM 3D Body: Robust Full-Body Human Mesh Recovery.* CVPR 2026. https://arxiv.org/abs/2602.15989 ; *MHR: Momentum Human Rig* https://facebookresearch.github.io/MHR (arXiv 2511.15586)
- [PR] Li P., Xu Y., Wei Y., Yang Y. *Self-Correction for Human Parsing.* TPAMI. https://arxiv.org/abs/1910.09777 — [CODE] https://github.com/PeikeLi/Self-Correction-Human-Parsing
- [PR] Zhang S.-H. et al. *Pose2Seg: Detection Free Human Instance Segmentation.* CVPR 2019. https://arxiv.org/abs/1803.10683
- [V] Ultralytics YOLO11-pose/seg (AGPL-3.0). https://docs.ultralytics.com
- [IND] Đo trong dự án: `bradford_bulls_data/backend/app.db` (facts_json, 18 video duy nhất, 69.453 detection); `scratchpad/zones/{acc,purity,measure,analyse,timing2}.py`; ảnh kit `registry/super_league/clubs/bradford_bulls/kits/home.jpg`; memory `bodyseg-overlay-quality`, `bodyseg-mesh-sam3d`, `densepose-bodyseg-mac-build`.

---

## 8. Đã làm và đo lại (2026-11-28)

Nhánh `feat/temporal-timeline`. Script: `bradford_bulls_research/notes/2026-11-28-doc05-zone-measurements/location_ai.py` (chỉ đọc DB). §8 đã qua một vòng review độc lập; số dưới đây là bản sau khi sửa. Dữ liệu: `bradford_bulls_data/results/doc05_zones_2026-11-28/location_ai.json`.

### 8.1 Trạng thái từng điểm yếu

| # | Trạng thái | Ở đâu |
|---|---|---|
| Z1 AI % location bỏ qua brand | **Xong** (§8.2) | — |
| Z2, Z3 Slot pose sai, lật trước/sau | Không còn ảnh hưởng AI % / Visibility % cho brand chỉ có một location. Vẫn ảnh hưởng hình body 3D (`bodyZones`) | 05b K8 |
| Z4 Trái/phải theo ảnh | Như Z2: không còn ảnh hưởng location một-brand | 05b K8 |
| Z5 Anchor gần nhất không ngưỡng | Như Z2 | 05b K8 |
| Z6 Seed / key lệch | **Phần lớn xong:** `romatica`, `acs_group` gộp qua alias (doc 02 §8.1), và giờ breakdown cũng dùng alias. Còn `lawrence` (không có class) và `cedar_court` vs `cch` (chờ club) | 05b K2, 02b L3 |
| Z7 Chọn người theo bbox | Không còn ảnh hưởng location một-brand | 04b T4 |
| Z8 Chạy sau team filter | Còn: location chỉ thấy detection team filter giữ lại | 04b T1a |
| Z9 Pose chạy 2 lần | **Xong** qua doc 04 §8.4 | — |

### 8.2 AI % theo brand (Z1) — đã sửa

- **Cơ chế (không phụ thuộc clip):**
  - Một location là vị trí một sponsor mua trên áo. Location cũ lấy **mọi** detection mà pose đặt ở anchor của nó, bất kể brand.
  - Pose sai slot 40–50 % (Z2), và nhiều location dùng chung anchor. Vì vậy location nào cũng nhận exposure của brand khác. Điều này đúng với mọi trận, mọi CLB dùng cách gán này.
- **Sửa:**
  - `location_breakdown.compute_location_detail`: location sở hữu các detection có `brandKey` (qua `normalize_class`, nên `romatica` khớp `romantica`) bằng brand của nó.
  - Brand gắn ở ≥2 location: tính tổng của brand **một lần**, rồi chia theo trọng số = giây (nhân frame weight) của detection nằm trên anchor của từng location; hai location chung anchor thì chia đều. Tổng các location đúng bằng tổng của brand. Nếu chia detection ra trước rồi mới tính, các frame xen kẽ của cùng một lần xuất hiện sẽ bị tách segment và đếm hai lần (reviewer tái hiện: 10 s thành 19 s).
  - `compute_location_ai_percentages` chia trên các location đó, tổng đúng 100,00.
  - Bỏ cơ chế "chia đều anchor dùng chung" và các hàm theo zone không còn dùng.
  - Sheet Excel "AI % Detail" giờ mỗi dòng là số của chính location (bỏ cột `Anchor zone`, `Locations on anchor`, `Quality (whole zone)`).
  - Tài liệu: `docs/10-location-breakdown.md` §3.5, §8; `docs/11-ai-percentage-calculation.md` §0, §4–6, §9.
  - Test: `tests/test_location_breakdown.py`: brand đúng dù pose đặt sai chỗ; alias; brand ở 2 location (giữ tổng, không đếm hai lần); sheet Excel; endpoint chạy trên DB test (kit khách, override theo video, ô trống khi brand không xuất hiện, mẫu số Visibility, cờ team filter).
  - Script `run_match_report.py` đã sửa theo tham số mới của file Excel.
  - **Không có team filter thì báo:** khi filter không chạy, location đếm mọi detection của brand. API trả `teamFiltered: false`, bảng trên dashboard và file Excel ghi rõ.
- **Facts:** analysis mới lưu facts cho **mọi** detection live được giữ, kể cả khi pose không gán được vùng (`zone` = None). Trước đây chỉ lưu detection có vùng, nên AI % phụ thuộc pose. Analysis cũ giữ facts cũ.
- **Đo** [ĐO-DA, `location_ai.py`; `app.db` trên Mac có 32 analysis có facts nhưng chỉ **18 video**, vì nhiều clip được chạy 2–4 lần; lấy một analysis mỗi video (bản mới nhất); criteria: size, position, clarity, obb, duration weight]:

| Location (brand) | AI % cũ (TB 18 video) | AI % mới | Cũ, trọng số theo thời lượng | Mới, trọng số theo thời lượng | Phần quality ở anchor là đúng brand (cũ) |
|---|---|---|---|---|---|
| Top Back Shorts (KLG) | 19,5 | 20,6 | 21,4 | 22,4 | 91 % |
| Main Sponsor (Top Notch / Floor Tonic) | 16,4 | 16,6 | 11,9 | 11,5 | ≈98 % |
| **Top Back (MCP)** | **2,5** | **11,1** | 2,2 | 12,6 | 93 % |
| Bottom Back (ACS Group) | 10,2 | 10,8 | 7,7 | 7,4 | 83 % |
| Shorts Back 2 (Paints & Lacquers) | 4,4 | 8,2 | 5,8 | 8,6 | 13 % |
| Chest opp Badge (Romantica) | 2,5 | 6,4 | 2,5 | 6,7 | 14 % |
| Shorts Back 1 (AON) | 5,4 | 6,2 | 5,3 | 9,1 | 11 % |
| **Sleeve 3 (Bartercard)** | **14,8** | **4,8** | 15,4 | 5,7 | **8 %** |
| Socks front (Ellgren) | 1,9 | 4,6 | 2,5 | 4,7 | 6 % |
| Sleeve 2 (ATM) | 1,9 | 4,3 | 2,2 | 4,4 | 1 % |
| Nape Neck (Fairway) | 2,5 | 2,1 | 2,2 | 1,8 | 14 % |
| Socks back (EM Workwear) | 1,6 | 1,5 | 2,3 | 2,3 | 57 % |
| Collar Back (MNA Support) | 2,5 | 1,5 | 2,2 | 1,8 | 0 % |
| Collar Bone (MNA Cladding) | 3,7 | 1,4 | 3,6 | 1,1 | 1 % |
| Sleeve 1 (Lawrence) | 4,7 | 0 | 6,0 | 0 | không có class |
| Shorts Front (Cedar Court) | 5,5 | 0 | 6,9 | 0 | key lệch `cch` (chờ club) |

  - Trung bình không trọng số coi clip 26 s ngang trận đầy đủ, nên có thêm cột theo thời lượng video. 4/18 video là áo khách (Main Sponsor = Floor Tonic).
  - Cột cuối tính bằng quality theo segment của tập con, nên có thể lệch 100 % một chút.
  - Production sau khi sửa cho đúng cột "AI % mới" trên cả 18 video (script assert).
  - Chạy thử endpoint breakdown và file Excel trên một bản sao DB: tổng 100,00 %, file tạo được.
- **Không đổi:** EMV và exposure theo brand (`pricing.py` không dùng slot).
- **Điều kiện chưa phủ (CLAUDE.md §7):**
  - Đúng bằng độ chính xác brand của detector: nhầm brand thì nhầm location (doc 02, 02b L1).
  - Brand ở ≥2 location vẫn chia bằng pose (50–60 % đúng); seed hiện chưa có ca nào. Ellgren thực tế ở cả ngực và tất (05b K1).
  - Chưa có "Human AI %" người nhập trong DB để đối chiếu (B4).
  - **AI Adjusted** (β = 0,5) được đặt khi AI % còn sai cấu trúc; nên xem lại β khi có dữ liệu B4 (05b K9).
  - **Phụ thuộc team filter:** trước đây facts chỉ có detection mà pose thấy người (một cổng yếu, vì không có ngưỡng khoảng cách); giờ location dựa hoàn toàn vào team filter để loại logo ngoài áo Bradford. Có filter thì hầu như không khác: trên 32 analysis, số facts ≈ số detection team filter giữ (lệch ≤ 0,3 %). Không có filter, hoặc nếu chọn 04b T1b, thì logo board / khán đài của sponsor sẽ vào location (đã báo bằng `teamFiltered`).
  - Báo cáo Location đã gửi theo cách cũ không so được với báo cáo mới.
  - Script `bradford_bulls_deliverables/scripts/export_club_evidence.py` (repo deliverables) còn import hàm cũ `compute_zone_detail`; chưa sửa vì nằm ngoài repo này (05b K10).

### 8.3 Chưa làm

Danh sách, lý do và điều kiện xong: [05b-zones-backlog.md](05b-zones-backlog.md).
