# 10. Nền tảng generic: onboard CLB mới khi chưa có video (cold start) — kiến trúc & lộ trình

> **Tóm tắt.**
> - **Bài toán.** Một CLB mới ký hợp đồng đầu mùa. Họ chỉ đưa được: ảnh các bộ kit (home/away/third), danh sách sponsor kèm file logo, và quy định kit của giải. Họ **chưa có video**. Pipeline hiện tại cần video ở ba chỗ:
>   1. detector closed-set 16 class của Bradford;
>   2. team refs click từ video;
>   3. gallery verifier làm từ crop broadcast.
>
>   Vì vậy hệ thống không chạy được cho CLB đó.
> - **Đổi cách đặt bài toán.** Đừng train "một model cho mỗi CLB". Hãy tách hệ thống thành 3 tầng:
>   1. **Sport model**: train một lần cho mỗi môn, không biết brand nào.
>   2. **Registry**: kit, logo, quy định kit, lịch kit theo trận. Đây là *dữ liệu cấu hình*, không phải model.
>   3. **Nhận dạng có ràng buộc lúc chạy trận.** Mỗi trận chỉ có khoảng 20–40 brand hợp lệ, và quy định kit nói brand nào nằm ở slot nào. Bài nhận dạng 1-trong-N đổi thành bài **xác minh** 1-trong-vài.
> - **Ba quan sát làm nền cho thiết kế:**
>   1. **Kho video Bradford đã chứa gần như cả giải.** Mỗi trận có 2 CLB. Nếu label logo *không phân biệt brand* (một class "kit_logo"), kho hiện có trở thành dữ liệu đa CLB miễn phí cho localizer generic.
>   2. **Đo trong dự án:** SigLIP với gallery chỉ gồm file logo chính thức nhận đúng 15 brand chỉ **33%** (bài nhận dạng), nhưng xác minh nhị phân scoreboard vs Top Notch đạt **AUROC 0,998** [ĐO-RV, doc 02 §3.2]. Bài khó là nhận dạng giữa nhiều brand, không phải xác minh. Prior từ quy định kit biến bài khó thành bài dễ.
>   3. **Ảnh kit studio không chuyển sang broadcast** (AUROC 0,53 cho team probe, doc 04). Vì vậy ảnh kit chỉ được dùng để *đặt tên cụm* và *sinh dữ liệu tổng hợp trên pixel broadcast thật*. Không dùng ảnh kit làm prototype phân loại trực tiếp.
> - **Kiến trúc chọn:**
>   - *Kit-logo localizer* class-agnostic: RF-DETR, train đa CLB.
>   - *Brand resolver*: matcher tham chiếu × prior quy định kit × OCR.
>   - *Team clustering* không giám sát theo từng trận, đặt tên cụm bằng kit + lịch kit RFL.
>   - *Kit Twin*: thay texture áo trên cầu thủ broadcast thật để sinh dữ liệu.
>   - *Self-training* sau mỗi trận: day-0 → warm.
>   - Model RF-DETR riêng của Bradford **được giữ** như "specialist", không vứt.
> - **Kỳ vọng** [SL, cần đo]:
>   - Day 0: sponsor ngực/lưng ở close/medium đạt recall khoảng 0,75–0,85, precision ≥ 0,9.
>   - Sau 1 trận (tự động + 30 phút QA): gần mức "onboarding bán tự động" của doc 02.
>   - Sau 3 trận: ngang model riêng CLB.
> - **Go/no-go rẻ nhất là thí nghiệm E0** (§7, 2 ngày): đo nhận dạng *có ràng buộc slot* chỉ bằng file logo trên crop Bradford đã có. Nếu E0 < 85% top-1 ở slot ngực/lưng thì phải đầu tư matcher học (Phase 2) trước khi hứa day-0 với khách.
> - **Effort**: khoảng 55–70 ngày công cho rugby, thêm khoảng 15–20 ngày cho football pack.

Quy ước bằng chứng (giống doc 01–09):
- **[ĐO-DA]**: đo trong dự án.
- **[ĐO-RV]**: đo trong pipeline review (doc 01–09).
- **[NGOÀI]**: số công bố bởi bài báo hoặc tài liệu bên ngoài. 9 bài nhóm P1 (`bradford_bulls_research/literatures/pdfs/generic-model/P1_*`) đã được đọc toàn văn ngày 2026-11-25. Các bài P2/P3 mới đọc abstract.
- **[SL]**: suy luận, chưa đo.

>
> **Trạng thái 2026-11-29:** thiết kế, chưa triển khai. Tiền đề và những gì đợt review doc 01–09 đã chuẩn bị sẵn: xem đầu [doc 11](11-plan-generic-platform.md).
---

## 1. Đầu vào & đầu ra của nền tảng

### 1.1 Đầu vào

| Gói | Ai cung cấp | Nội dung | Ghi chú |
|---|---|---|---|
| **League Pack** | Mình dựng 1 lần cho mỗi giải-mùa | Kit template: danh sách slot (ngực, lưng trên/dưới, tay áo T/P, cổ sau, quần trước/sau, tất…), giới hạn kích thước, logo bắt buộc của giải (vd logo Super League ở vai), logo nhà sản xuất kit | Quy định vị trí sponsor của Super League **không nằm trong** RFL *Match Day Operations 2026* (đã đọc). Cần xin RFL/club (§9) |
| **Club Pack** | CLB | Với mỗi kit (home/away/third, kit thủ môn nếu football): ảnh trước + sau. Danh sách sponsor, mỗi sponsor có file logo (vector/PNG, mọi biến thể màu) và gán vào slot của từng kit | Một brand có thể ở nhiều slot. Kit có thể khác sponsor giữa home và away (vd Floor Tonic chỉ trên áo away) |
| **Fixture Pack** | Lấy tự động/nhập tay mỗi trận | Đội nhà, đội khách, **kit mỗi đội mặc**, kit trọng tài, nguồn broadcast | RFL công bố *kit directives* "in most cases for the entire playing season, but at least 4 working days before any First Team Match" (MDO 2026 §A.4). Đội khách trong trận có broadcast phải mang cả 2 bộ kit. Đây là input gần như miễn phí và rất mạnh |

**Đề nghị bổ sung Fixture Pack vào danh sách input.** Biết trước trận này Bradford mặc away (đen) còn đối thủ mặc home sẽ loại phần lớn mơ hồ của team filter (xem memory: luật "dark-kit" từng vote nhầm áo đen của York thành Bradford).

### 1.2 Đầu ra
Không đổi so với hiện tại: exposure và EMV theo brand, slot, segment. Có một **thay đổi mang tính sản phẩm**: hệ thống generic thấy logo của **cả hai đội**. Một video phục vụ được hai CLB, hoặc cả giải. Đây là mô hình kinh doanh mà các vendor dạng league-wide (Nielsen Sports, Relo Metrics) đang bán. Hệ quả: *ownership* (logo thuộc đội nào) trở thành yêu cầu chính, không còn là bộ lọc phụ.

---

## 2. Vì sao pipeline hiện tại không cold-start được

| Phụ thuộc video | Ở đâu | Bằng chứng |
|---|---|---|
| Detector closed-set 16 class Bradford home | `detect_track.py`, `bradford_bulls_data/models/runs/rfdetr_matchsplit_r896` | Brand mới = class mới = label + train lại. Floor Tonic có 0 nhãn [ĐO-DA] |
| Team refs từ video | `teamid/refbuild.py`, `bootstrap.py` | Ảnh kit studio không chuyển: AUROC 0,527 so với 0,73 khi dùng centroid in-domain [ĐO-RV, doc 04, đoạn "Ảnh kit studio", `verify/a3.py`] |
| Gallery verifier | Doc 02 §4.2 (đề xuất) | Cần crop broadcast đã duyệt cho mỗi brand |
| Ngưỡng/calibration | `config.py` | Calibrate trên match val của chính CLB |

Doc 02 §4.3 đã rút onboarding xuống khoảng 6–8 giờ người, nhưng vẫn cần **≥ 4 video**. Tài liệu này giải nốt trường hợp **0 video**.

---

## 3. Kiến trúc mục tiêu

### 3.1 Ba tầng

```
┌──────────────────────── TẦNG 1: SPORT MODELS (train 1 lần / môn) ─────────────────────────┐
│ A. Kit-logo localizer   RF-DETR(-Seg), class-agnostic: {kit_logo, league_badge,             │
│                          maker_mark, club_crest, number}  ← đa CLB, đa giải                 │
│ B. Logo matcher         f(crop, reference_artwork) → điểm khớp; KHÔNG biết brand cụ thể      │
│ C. Person/pose/track    YOLO11 + BoT-SORT + pose (đã có)                                      │
│ D. Torso embedder       SigLIP/DINOv2 + LAB colour, dùng cho clustering đội                   │
│ E. Overlay/shot model   mask scorebug, shot type (doc 01)                                     │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
┌──────────────────────── TẦNG 2: REGISTRY (dữ liệu, không train) ──────────────────────────┐
│ League Pack (slot template) · Club Pack (kit, sponsor→slot, logo) · Fixture Pack (kit/trận) │
│ + artefact sinh tự động: reference gallery đã "broadcast hoá", kit colour signature,          │
│   Kit Twin synthetic set, (sau trận 1+) gallery crop thật, adapter CLB                        │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
┌──────────────────────── TẦNG 3: INFERENCE CÓ RÀNG BUỘC (mỗi trận) ─────────────────────────┐
│ frame → C (người, track, pose) → D (cụm đội, đặt tên bằng Fixture+kit) → A (box/mask logo)  │
│ → ownership (mask) → slot (pose ∩ template) → tập ứng viên từ registry → B + OCR + prior     │
│ → p(brand | …) hoặc ABSTAIN → vote theo (person-track, slot) → HMM presence (doc 03)          │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Quy tắc định tuyến.** CLB nào đã có model specialist (Bradford: RF-DETR matchsplit) thì chạy *cả hai* nhánh: specialist và generic. Khi chúng bất đồng, dùng verifier phân xử. CLB mới chỉ chạy nhánh generic. Như vậy không có regression cho Bradford, và có số liệu so sánh generic vs specialist trên cùng trận.

### 3.2 Công thức nhận dạng brand (trái tim của hệ thống)

Với một detection x nằm trên người thuộc đội t, đang mặc kit k, ở slot s:

```
p(b | x, t, k, s)  ∝  p_match(x | ref_b) · p_ocr(x | name_b) · π(b | t, k, s)

π(b | t,k,s) = (1−ε)   nếu b ∈ Registry[t,k,s]         (brand quy định ở slot này)
             = ε_slot  nếu b ∈ Registry[t,k] \ [s]     (đúng đội, lệch slot: lỗi pose/lật)
             = ε_other nếu b ∈ sponsors của đội kia    (shared sponsor / gán nhầm đội)
             = ε_none  cho lớp "không phải sponsor" (crest, số áo, logo nhà SX, overlay)
```

- **Tập ứng viên rất nhỏ.** Ngực áo của một kit thường chỉ có 1 brand. Tay áo, quần, cổ có 1–3. Cộng thêm "đội kia" và "none", bài toán còn khoảng 3–8 lớp, so với 15 lớp không ràng buộc hiện nay.
- **Bằng chứng rằng thu hẹp tập ứng viên có tác dụng** [NGOÀI, Bastan et al. Bảng 3–4]:
  - Cùng model, matching với 500 class thay vì 12.141 class: bbox mAP từ 70,4 lên 78,9. Nếu dùng box ground-truth: từ 85,4 lên 92,1.
  - Mình thu hẹp mạnh hơn nhiều (15 → 3–8), nhưng crop broadcast khó hơn ảnh sản phẩm. Con số thật phải đo bằng E0.
- **ABSTAIN** khi max p < τ hoặc margin top1–top2 nhỏ. Detection abstain vẫn được giữ trong log để active learning, nhưng không tính tiền.
- **Đội và slot là biến ẩn**, không phải sự thật cứng. Nếu team clustering không chắc (đội t có p = 0,6), hãy lấy tổng theo t thay vì chọn cứng. Điều này tránh lặp lại lỗi "mặc định bỏ" mà doc 04 đã đo (vứt 33% logo thật).
- **Kiểm tra kích thước vật lý.** Quy định giới hạn diện tích logo. Football, đã đối chiếu văn bản gốc [NGOÀI]:
  - FA *Section 10 Kit & Advertising Regulations 2026-27*: ngực ≤ 250 cm², mỗi tay áo ≤ 100 cm².
  - *UEFA Equipment Regulations 2026*, Art. 28: tối đa **2** sponsor; ngực ≤ 200 cm², đặt giữa thân; tay **trái** ≤ 100 cm², cao ≤ 12 cm. Chiều cao người tính bằng pixel cho phép quy đổi cm → px. Box lớn gấp 3 lần mức cho phép thì gần như chắc chắn là overlay hoặc biển quảng cáo, không phải logo kit.

### 3.3 Thành phần A — Kit-logo localizer (class-agnostic)

- **Mô hình.** RF-DETR (Apache-2.0). Lý do: nó đã thắng YOLO26 16 điểm mAP50 trên cùng giao thức [ĐO-DA], encoder DINOv2. Nếu cần mask cho ownership và diện tích thật, dùng biến thể segmentation. ExposureEngine cho thấy OBB/mask quan trọng cho *diện tích*, dù không cải thiện mAP [NGOÀI].
- **Class.** Chỉ vài class *loại vật thể*: `kit_logo`, `league_badge`, `maker_mark`, `club_crest`. Tuyệt đối không có class brand.
  - Tách crest và maker mark giúp không cộng nhầm vào sponsor.
  - Localizer học được "cái gì in trên áo là logo thương mại".
- **Dữ liệu** (thứ tự ưu tiên):
  1. **Nhãn Bradford hiện có, gộp về 1 class.** Chi phí bằng 0. Gồm 584 ảnh, 1.903 box.
  2. **Logo của đối thủ trong cùng frame đó.** Hiện không được label, vì detector closed-set coi chúng là nền.
     - Đề xuất label bằng OWLv2 (recall 0,92 ở thr 0,05 [ĐO-RV]) cộng SAM 3 exemplar, rồi người duyệt *chỉ có/không*, không cần chọn brand.
     - Ước tính khoảng 8–12 giờ người cho khoảng 1.500 frame [SL].
  3. Highlight các trận không có Bradford (nếu có quyền dùng) để phủ đủ các CLB còn lại.
  4. **Kit Twin synthetic** (§3.6) cho kit mới chưa từng xuất hiện.
  5. Football: dataset ExposureEngine (Allsvenskan, 1.103 frame, 670 class logo, OBB) tại `huggingface.co/datasets/SimulaMet-HOST/ExposureEngine`. Bài báo không ghi licence, nên phải xem trang dataset. Thêm frame SoccerNet (licence nghiên cứu, cần NDA).
- **Vì sao class-agnostic lại generic.** Localizer không cần biết "Top Notch". Nó chỉ cần biết "chữ/hình in trên áo". Đặc trưng này dùng chung giữa các CLB, nên tổng quát hoá tốt hơn nhiều so với closed-set brand. Đây là kiến trúc 2 tầng của Fehérvári & Appalaraju (WACV 2019) và Bastan et al. (open-set logo, 12,1k class) [NGOÀI].
- **Hai bài này cũng cho thấy localizer là nút thắt, và nó phải được train trong đúng domain** [NGOÀI]:
  - Bastan: detector logo generic train trên ảnh sản phẩm đạt mAP 76,3 / recall 96,2 trong domain. Sang Flickr-32 chỉ còn 42,9 / 76,9. Fine-tune thêm 320 ảnh Flickr-32 đưa lên 58,3 / 83,3.
  - Bastan: end-to-end bbox mAP 78,9, nhưng thay bằng box ground-truth thì lên 92,1. Tác giả kết luận phần lớn dư địa nằm ở localizer.
  - Fehérvári: detector class-agnostic đạt recall 97%, mAP 0,6 trên PL2K, và 0,565 mAP trên FlickrLogos-32 khi không fine-tune.
  - Rút ra: **không** dùng localizer pre-train trên LogoDet-3K/ảnh web như sản phẩm cuối. Phải train trên frame broadcast có logo in trên áo, tức là kho Bradford + đối thủ. Dataset web chỉ dùng để khởi tạo.

### 3.4 Thành phần B — Logo matcher (tham chiếu → crop)

Matcher là phần có rủi ro lớn nhất, nên chia thành 3 cấp và mỗi cấp có cổng đo.

| Cấp | Cách làm | Cần dữ liệu gì | Rủi ro |
|---|---|---|---|
| **B0** (day-0, không train) | Embedding đóng băng SigLIP 2 (NaFlex, giữ aspect ratio) **cộng OCR**. Không dùng DINOv2 để quyết định brand: dự án đo được DINOv2 từ file logo chỉ đạt 0,117 top-1, và "No time to train" chỉ ra DINOv2 bị rối đặc trưng giữa các class giống nhau. Gallery là **file logo đã "broadcast hoá"**: render logo trên màu nền thật của kit (lấy từ ảnh kit), rồi thu nhỏ còn 16–96 px, blur chuyển động, perspective, TPS nếp vải, JPEG, giảm sắc độ. So khớp trong tập ứng viên của §3.2 | Chỉ Club Pack | Frozen embedding nhận dạng 15 brand từ file logo chỉ đạt 12–33% [ĐO-RV]. Phải đo lại *khi có ràng buộc slot* (E0) |
| **B1** (train 1 lần / môn) | **Matcher học generic**: mạng Siamese / cross-attention f(crop, ref) → match, train bằng episode. Mỗi episode chọn N brand, crop thật làm query, artwork làm reference. Loss proxy-anchor/ArcFace + head nhị phân. **Chia train/test theo brand** (leave-brand-out) để đảm bảo tổng quát hoá cho brand chưa thấy | Crop đa CLB (khoảng 12 CLB × khoảng 15 sponsor ≈ 150–200 brand rugby), ExposureEngine (670 brand football), LogoDet-3K / OpenLogo để pre-train | Domain web ≠ vải broadcast. Licence dataset (phần lớn chỉ cho nghiên cứu) |
| **B2** (sau trận 1+) | Gallery bổ sung **crop broadcast thật** của CLB, lấy từ pseudo-label tin cậy cao. Có thể thêm adapter nhẹ (LoRA/linear) theo CLB | Video đầu tiên của CLB | Pseudo-label tự xác nhận sai → cần cổng QA (§3.7) |

**Kênh bổ trợ:**
- **OCR.** Phần lớn sponsor là wordmark (MCP, KLG, TOP NOTCH, Bartercard…). Dùng Apple Vision (đã có trong doc 01) hoặc Florence-2 OCR, fuzzy-match với tên brand. Đây là bằng chứng độc lập với ngoại hình, rất mạnh ở close-up.
- **VLM auditor** (tuỳ chọn, offline). Với các detection có margin thấp, gửi crop kèm 3 artwork ứng viên cho một VLM để chấm. Kênh này dùng cho *audit mẫu* và tạo nhãn, không chạy mỗi frame. Cần chú ý: gửi footage ra API bên ngoài là vấn đề quyền dữ liệu, cần CLB đồng ý.

**Bài học từ đọc toàn văn nhóm P1** [NGOÀI]:

| Bài | Phát hiện | Áp dụng vào LogoLens |
|---|---|---|
| *No time to train!* (Espinosa et al., 2025/26) | SAM 2 + DINOv2 memory bank, không train. COCO-FSOD 36,8 nAP, nhưng **CD-FSOD trung bình chỉ 22,4 nAP**. Lỗi lặp lại: nhầm các class giống nhau (bread/hot dog). t-SNE cho thấy lỗi nằm ở hình học đặc trưng của DINOv2, nên đổi cách dựng prototype không cứu được. Hay sót vật thể nhỏ. Bền với reference bị blur. Thử Qwen2.5-VL-7B + SAM 2 thì **kém hơn** | Không dùng làm bộ quyết định brand: wordmark sponsor là "class giống nhau" điển hình. Hợp làm **máy đề xuất cho auto-label** (bước 2 của onboarding, doc 02 §4.3): người click 1 mẫu, hệ thống tìm mọi instance. Kết quả VLM là cảnh báo cho ý tưởng VLM auditor: chỉ dùng để audit, không làm bộ nhận dạng |
| *CD-FSOD / CD-ViTO* (Fu et al., ECCV 2024) | Đo domain gap bằng 3 trục: **style**, **ICV** (độ khác giữa các class), **IB** (độ khó tách vật khỏi nền). Style ảnh hưởng *ít hơn* ICV và IB. Open-set detector (DE-ViT, Detic) không fine-tune thì hỏng; **fine-tune là cần thiết**. Khi IB lớn, model dùng cả hình lẫn text (Detic-FT) thắng model chỉ dùng hình (DE-ViT-FT) | Logo sponsor trên áo rơi vào ô khó nhất: ICV nhỏ (KLG/CCH/MCP đều là chữ in đậm) và IB lớn (in trên vải có nếp, màu gần màu áo). Đây là lý do định lượng để (1) không trông chờ zero-shot thuần, (2) **có kênh text/OCR**, (3) có bước tự học sau trận 1 (§3.7) |
| *Multi-Modal Prototypes, LMP* (Wang et al., 2026) | Fine-tune GroundingDINO, hai nhánh: prototype text và prototype hình. Thêm **hard-negative prototype** bằng cách jitter box GT, tức là lấy crop lệch, logo một phần, vải bên cạnh. Các vùng nền giống vật là nguồn FP chính | Khi train B1, negative bank phải gồm: crop jitter (logo một phần), crest, số áo, logo nhà sản xuất, scorebug, sponsor của đội kia. Không chỉ là "ảnh nền ngẫu nhiên" |
| *WiRLD / Contrastive Multi-View Textual-Visual* (Sharma et al., ICVGIP 2022) | Ghép embedding hình (2048-d) với embedding text từ OCR (256-d, OCR đóng băng; vector 0 nếu không có chữ). Train contrastive, test trên brand chưa thấy. Verification AUROC 91,2% trên QMUL-OpenLogo. Bản hình + text tốt hơn bản chỉ hình. Ổn định đến 100k reference | Thiết kế B1 = **embedding hình + embedding OCR**, không phải 2 kênh chấm điểm rời rạc. Brand không có chữ vẫn chạy được nhờ vector 0 |
| *Bastan et al.* (open-set, 12,1k class) | Matching train bằng triplet/binomial deviance. Đưa **FP của localizer vào làm negative**. Augment bằng color jitter + grayscale vì logo có nhiều biến thể màu. Số về tập ứng viên và localizer: xem §3.2, §3.3 | Dùng FP thật của localizer (vòng 1) làm negative cho matcher (vòng 2). Augment grayscale vì sponsor in trắng trên áo đen và in đen trên áo trắng |
| *Fehérvári & Appalaraju* (WACV 2019) | Detector class-agnostic + proxy loss, một proxy cho mỗi brand, hội tụ nhanh, không cần chọn triplet | Proxy loss là lựa chọn mặc định cho B1 vì đơn giản. Head nhị phân (crop, ref) thêm sau |

### 3.5 Thành phần D — Team clustering không giám sát + đặt tên bằng kit

1. **Embedding mỗi person-track.** Crop torso theo pose (đã có, memory "team filter pose torso"), SigLIP + histogram màu LAB, rồi gộp theo track (median). Không vote theo frame.
2. **Gom cụm trong từng trận.** k = 2 cụm lớn (hai đội), cộng các cụm nhỏ ngoại lai (thủ môn ở football, trọng tài, nhân viên). Hai công trình gần nhất [NGOÀI, đã đọc toàn văn]:
   - **Koshkina et al.** (CVPRW 2021, khúc côn cầu):
     - Bootstrap pseudo-label bằng k-means trên histogram màu. Sau đó train embedding bằng triplet, **50% triplet chuyển grayscale** để model không chỉ dựa vào màu.
     - Kết quả: 94% sau 1 frame, 97% sau 500 frame.
     - **Trọng tài được tách bằng một classifier có giám sát riêng**, vì đồng phục trọng tài giống nhau giữa các trận.
     - Caveat: camera cố định từ trên cao, mỗi frame thấy gần đủ cầu thủ. Broadcast rugby thì 76% detection logo nằm ở close-up (doc 04), mỗi frame chỉ có vài người.
   - **SoccerNet-GSR baseline** (Somers et al., CVPRW 2024, broadcast football):
     - Lấy trung bình embedding PRTReID (ReID biết đội) theo **tracklet**, rồi k-means k = 2, đặt tên đội theo vị trí trái/phải trên sân.
     - Tác giả xếp gán đội vào nhóm khó, sau đọc số áo và định vị sân.
   - **PRTreID** (Mansourian et al., MMSports 2023), là embedding mà GSR dùng:
     - Một mạng part-based học đồng thời ReID, vai trò và đội.
     - Loss đội là triplet "cùng đội gần, khác đội xa" *trong cùng trận*, chỉ áp cho role "player". Nhờ vậy không gắn vào đội cụ thể nào và chạy được với đội chưa thấy. Lúc suy luận thì k-means k = 2.
     - Đây là cách train thành phần D: nhãn chỉ cần "hai track này cùng đội / khác đội" trong kho Bradford. Rất rẻ, vì gán theo track chứ không theo crop.
   - Áp dụng:
     - Gom cụm ở **mức track trên toàn trận**, không theo frame. Như vậy close-up vẫn được nhờ các pha wide/medium cùng trận.
     - **Train một classifier trọng tài cho mỗi giải**: đồng phục trọng tài cố định, chỉ cần label một lần.
     - Thay "trái/phải" bằng kit signature cộng Fixture Pack (bước 3).
3. **Đặt tên cụm** bằng Hungarian matching giữa tâm cụm và **kit colour signature** (2–3 màu chủ đạo trong LAB, so ΔE2000, lấy từ ảnh kit), với ràng buộc từ Fixture Pack ("Bradford mặc away"). Ghép 2 cụm với 2 kit đã biết trước dễ hơn nhiều so với phân loại từng crop theo ảnh studio. Đây là cách tránh vấn đề AUROC 0,53.
4. **Tự kiểm tra bằng logo.** Cụm nào chứa nhiều logo khớp sponsor ngực của CLB X thì đó là X. Ngược lại, dùng tên cụm để đặt prior cho brand. Hai tín hiệu này xác nhận lẫn nhau, theo kiểu EM.
5. **Giữ nguyên các bài học của doc 04:** default-keep, ownership bằng mask, không reset vote ở mỗi cú cắt cảnh. Detection không chắc đội thì lấy tổng theo xác suất đội (§3.2), không bỏ.

### 3.6 Thành phần "Kit Twin" — dữ liệu tổng hợp trên pixel broadcast thật

- **Bài học đã có.** Render 3D/studio *không* chuyển sang broadcast [ĐO-DA]. Nguyên nhân là ánh sáng, blur, nén, độ phân giải và tư thế đều khác.
- **Cách làm đề xuất: giữ mọi thứ của frame thật, chỉ đổi albedo của áo.**

```
frame broadcast thật (đối thủ bất kỳ, kho Bradford)
  → mask áo/quần + toạ độ bề mặt:  SAM 3D Body (MHR mesh + part labels, env bradford_bulls_sam3d)
                                   hoặc DensePose IUV (đã build trên Mac)
  → texture kit mới: unwrap ảnh kit trước/sau vào UV; dán logo đúng slot + kích thước theo League Pack
  → shading transfer: pixel_mới = albedo_mới × (L_gốc / albedo_gốc_ước_lượng)   (giữ nếp, bóng, blur)
  → biên/che khuất: giữ pixel gốc nơi tay/bóng/người khác che (mask SAM)
  → re-encode JPEG/H.264 theo mức nén broadcast
  → nhãn tự động: box/mask logo + brand + slot + đội   (chính xác tuyệt đối)
```

- **Dùng để làm gì:**
  - (a) Sinh dữ liệu cho localizer A với *kit chưa từng thấy* (áo màu lạ, hoạ tiết).
  - (b) Sinh query cho matcher B1/B0 của brand mới.
  - (c) Chạy **acceptance test day-0**: trước khi trận thật diễn ra, đo hệ thống trên Kit Twin của CLB mới.
- **Phương án sinh ảnh bằng diffusion** (giai đoạn sau): virtual try-on video như MagicTryOn (2505.21325) và DreamVVT (2508.02807) [NGOÀI].
  - Try-on làm méo chữ/logo. TED-VITON (2411.17017) phải thêm *Text Preservation Loss* chính vì lý do này [NGOÀI].
  - Nếu dùng, chỉ để sinh áo/thân, **sau đó dán logo chính xác** bằng UV như trên. Không bao giờ để model sinh glyph.
  - LogoSticker (ECCV 2024) chèn logo vào diffusion với độ trung thực cao hơn [NGOÀI], nhưng vẫn là ảnh tạo sinh, không phải broadcast.
- **Cổng đo domain gap** (bắt buộc trước khi tin synthetic): train matcher/localizer **chỉ trên Kit Twin** của Bradford away, test trên crop away thật (M03/M04/M06). Nếu thấp hơn baseline B0 thì Kit Twin chưa đạt.

### 3.7 Vòng tự học sau mỗi trận (cold → warm)

```
Trận 1 chạy day-0  →  ứng viên pseudo-label = detection thoả CẢ:
      p(brand) ≥ 0.9  ∧  đúng slot theo template  ∧  nhất quán trong person-track ≥ 3 lần
      ∧  OCR khớp (nếu wordmark)  ∧  không nằm trong mask overlay
→ QA người 30 phút: duyệt theo cụm (lưới thumbnail, như doc 02 §4.3 bước 4) + 30 frame active learning
→ cập nhật: gallery crop thật (B2), τ_brand, calibrator isotonic theo CLB, (tuỳ) adapter localizer
→ Trận 2 chạy "warm".  Sau ≥ 3 trận đủ dữ liệu → (tuỳ) fine-tune specialist như Bradford
```

Bảng kỳ vọng [SL, đích để đo, chưa phải cam kết]:

| Giai đoạn | Người | Sponsor ngực/lưng (close/med) | Tay áo/quần/cổ | Wide shot | Wrong-brand |
|---|---|---|---|---|---|
| Day 0 (chỉ pack) | khoảng 1 h nhập pack | R 0,75–0,85 · P ≥ 0,90 | R 0,4–0,6 | R 0,3–0,5 | ≤ 5% |
| Sau trận 1 | +0,5 h QA | R 0,85–0,9 · P ≥ 0,95 | R 0,6–0,75 | +tiling | ≤ 3% |
| Sau trận 3 | +0,5 h/trận | ≈ specialist (Bradford: mAP50 0,93) | 0,7–0,85 | — | ≤ 2% |

**Ghi chú về báo cáo day-0.** Báo cáo day-0 phải ghi rõ "cold-start" và có **khoảng tin cậy rộng hơn** (doc 07 đã đề xuất cluster-bootstrap). Với người mua sponsorship, một con số kèm CI trung thực đáng tin hơn một con số chính xác giả.

---

## 4. Kit regulation thành schema hạng nhất

Ví dụ `registry/leagues/super_league_2027.yaml` (rút gọn):

```yaml
league: super_league
season: 2027
sport: rugby_league
slots:                         # toạ độ chuẩn hoá trên template trước/sau + vùng body-part
  chest_main:   {side: front, region: torso_upper, max_area_cm2: null}  # cần số từ RFL
  back_upper:   {side: back,  region: torso_upper}
  back_lower:   {side: back,  region: torso_lower}
  sleeve_l:     {side: both,  region: arm_upper_l}
  sleeve_r:     {side: both,  region: arm_upper_r}
  collar_back:  {side: back,  region: neck}
  shorts_front_l: {side: front, region: thigh_l}
  shorts_back:  {side: back,  region: pelvis}
mandatory:
  - {slot: sleeve_r, brand: super_league_badge, class: league_badge}
player_personal_sponsor: {max_area_in2: 2}   # MDO 2026 §A.2.6: thiết bị/apparel cá nhân
```

`registry/clubs/bradford/2027.yaml`:

```yaml
club: bradford_bulls
kits:
  home:  {images: [home_front.jpg, home_back.jpg], colours_lab: auto}
  away:  {images: [away_front.jpg, away_back.jpg], colours_lab: auto}
sponsors:
  top_notch:   {logo: [top_notch.svg], slots: {home: [chest_main], away: [chest_main]}}
  floor_tonic: {logo: [floor_tonic.png], slots: {away: [chest_main]}}
  mcp:         {logo: [mcp.png, mcp_away.png], slots: {home: [back_upper], away: [back_upper]}}
```

**Bốn chỗ schema này được dùng:**
1. Prior π(b | t, k, s) ở §3.2.
2. Slot = tra bảng, đúng như khuyến nghị của doc 05. Pose chỉ dùng để tách brand xuất hiện ở ≥ 2 slot.
3. Kiểm tra kích thước vật lý (§3.2).
4. Đặt logo đúng chỗ trong Kit Twin.

**Validator lúc onboard.** Hệ thống từ chối Club Pack khi:
- sponsor gán vào slot không tồn tại trong template;
- hai sponsor chiếm cùng slot của cùng kit;
- thiếu ảnh mặt sau.

Mấy lỗi nhập liệu này rẻ để bắt ngay lúc onboard, nhưng sẽ rất đắt nếu lọt vào báo cáo.

---

## 5. Football — "Sport Pack" thứ hai

Kiến trúc giữ nguyên. Những phần thay đổi:

| Khía cạnh | Rugby league | Football | Hệ quả |
|---|---|---|---|
| Quy định kit | RFL (không công khai vị trí sponsor) | FA 2026-27: ngực ≤ 250 cm², mỗi tay ≤ 100 cm². UEFA 2026 Art. 28: chỉ 2 sponsor, ngực ≤ 200 cm², tay trái ≤ 100 cm² / cao ≤ 12 cm [NGOÀI, văn bản gốc] | League Pack riêng cho mỗi giải *và* mỗi giải cúp (cùng CLB, logo khác kích thước). Ở cúp UEFA, prior cực mạnh: mỗi đội chỉ có 2 sponsor áo |
| Thủ môn | Không có kit riêng | Kit riêng cho mỗi đội | Team clustering k = 2 + 2 GK + trọng tài |
| Góc quay | Nhiều close-up (76% detection logo ở close-up, doc 04) | Chủ yếu wide | **Tiling SAHI là bắt buộc**. Logo ngực trong wide shot rất nhỏ |
| Dữ liệu sẵn có | Kho Bradford | SoccerNet-GSR (200 clip × 30 s, có nhãn team + số áo) [NGOÀI]; ExposureEngine (OBB logo) | Train D và A cho football gần như không cần label mới |
| Số đội trong giải | khoảng 12 (Super League) | 20 | Registry lớn hơn, nhưng mỗi trận vẫn chỉ có 2 đội nên prior vẫn mạnh như nhau |

Effort football pack khoảng 15–20 ngày công, sau khi rugby generic chạy ổn [SL].

---

## 6. Góc nhìn ngành — mình đứng ở đâu

- **Vendor** (Nielsen Sports QI Score, Relo Metrics/GumGum, Blinkfire…):
  - Vận hành thư viện brand toàn cục cộng QA của người.
  - Patent Relo US 12,124,509 B2 mô tả "classification models to identify pairings of sponsor logo and venue location or item" (research_notes `industry_vendors.md`).
  - Cặp **(brand, vị trí)** của họ chính là cặp (b, s) ở §3.2.
- **Khác biệt có thể có của LogoLens:**
  - (1) Dùng **kit regulation + lịch kit** làm prior có cấu trúc. Vendor không công bố việc này.
  - (2) Cold-start bằng Kit Twin.
  - (3) Exposure có CI và được kiểm chứng với người (doc 09). ExposureEngine tự nhận chưa làm phần này.
  - Ba điểm này cũng là đóng góp đủ mới cho một paper (CyberWorlds / CVSports workshop).
- **Thực tế vận hành.** Không vendor nào bán số liệu "zero-human". Cold start nên được bán như: số liệu day-0 có CI, cộng một vòng QA 30 phút/trận để tăng độ chính xác.

---

## 7. Lộ trình (rugby trước, khoảng 55–70 ngày công)

Kế hoạch này chạy song song hoặc nối tiếp P1–P2 của `00-index.md`. Nó dùng lại verifier, calibrator (doc 02), team filter v3 (doc 04), slot lookup (doc 05) và HMM presence (doc 03).

| Phase | Việc | Ngày công | Cổng go/no-go |
|---|---|---|---|
| **0. Go/no-go** (tuần 1) | **E0**: dùng crop Bradford đã có (1.050 detection F/G/H, doc 02 §5.0). Gallery chỉ là file logo broadcast hoá (B0); tập ứng viên giới hạn theo slot × kit. Đo top-1 và AUROC theo slot cho 3 biến thể: chỉ SigLIP, chỉ OCR (Levenshtein với tên brand), và SigLIP + OCR. Song song, thu Club Pack công khai (ảnh kit launch + danh sách sponsor) của các CLB Super League | 2 + 1 | Ngực/lưng top-1 ≥ 85% → day-0 khả thi với B0. Thấp hơn → Phase 2 trước khi bán |
| **1. Localizer generic** | Gộp nhãn → class-agnostic. Label logo đối thủ (OWLv2/SAM 3 đề xuất, người duyệt có/không). Train RF-DETR `kit_logo`. **Đánh giá leave-one-club-out (LOCO)** | 12–15 | Recall LOCO (close/med) ≥ 0,85 trên CLB không có trong train |
| **2. Matcher B1** | Kho crop đa CLB có brand (từ Phase 1 + OCR + duyệt cụm). Train matcher episode, leave-brand-out. Rendering pipeline cho reference | 12–15 | Top-1 có ràng buộc trên brand *chưa thấy* ≥ 95% (ngực) và ≥ 85% (khác) |
| **3. Registry + team clustering + tích hợp** | Schema League/Club/Fixture Pack (DB + API + validator). `MatchTeamClusterer` + đặt tên bằng kit. `BrandResolver` (§3.2). Định tuyến specialist/generic | 12–14 | Gán đội đúng ≥ 97% theo track (audit 300 track). Không regression trên golden clips Bradford |
| **4. Kit Twin + vòng tự học** | Retexture bằng SAM 3D Body/DensePose; shading transfer. Cổng domain-gap. Pseudo-label + QA UI + adapter | 12–16 | Kit Twin-only ≥ B0 trên away thật. Sau trận 1, wrong-brand ≤ 3% |
| **5. Pilot thật** | Pilot 1: **Bradford away coi như "CLB mới"** (giấu mọi crop away, chỉ đưa pack). Pilot 2: một đối thủ (St Helens/Castleford), dùng trận sân nhà của họ làm test | 5–7 | Đo giờ công người thực tế, đường cong day-0 → trận 3 |
| **6. Football pack** (sau) | League Pack PL/UEFA, SAHI, GK clustering, ExposureEngine + SoccerNet | 15–20 | LOCO trên Allsvenskan/SoccerNet |

**Thí nghiệm then chốt cho paper:** đường cong *độ chính xác exposure (giây/brand so với người, doc 09) theo số trận đã thấy của CLB: 0, 1, 3*, chạy trên ≥ 3 CLB theo giao thức LOCO.

---

## 8. Rủi ro

| Rủi ro | Mức | Giảm thiểu |
|---|---|---|
| Frozen embedding không đủ cho day-0 (E0 thấp) | Cao | Phase 2 trước khi hứa; tạm thời bán gói "trận 1 + QA" |
| Shared sponsor: cùng brand trên cả hai đội (vd sponsor của giải, hoặc nhà tài trợ chung) | Trung bình | Ownership theo cụm đội + mask, không theo brand. Watchlist (doc 04) |
| CLB đổi kit/sponsor giữa mùa, kit kỷ niệm một trận | Trung bình | Registry có version theo ngày. Fixture Pack chỉ định kit. Validator cảnh báo khi day-0 thấy nhiều logo "none" ở slot ngực |
| Kit Twin không qua được cổng domain gap | Trung bình | Lùi về B0 + vòng tự học. Kit Twin là tăng cường, không phải nền móng |
| Licence: SAM 3 (licence riêng Meta), YOLOE (AGPL), LogoDet-3K/OpenLogo/SoccerNet (nghiên cứu), dataset ExposureEngine (chưa kiểm tra) | Cao nếu thương mại | Thương mại: RF-DETR/OWLv2/SigLIP/DINOv2 (Apache). Dataset nghiên cứu chỉ dùng cho pre-train nội bộ hoặc paper, không đi vào weights bán ra, cho đến khi pháp lý xác nhận |
| Quyền footage của CLB khác dùng để train | Trung bình | Hỏi RFL/broadcaster. Highlight công khai không mặc nhiên được phép train |
| Quy định vị trí sponsor Super League không công khai | Thấp–TB | Ban đầu suy từ ảnh kit (slot = chỗ có logo trên ảnh kit), CLB xác nhận khi nhập pack |

---

## 9. Cần từ bạn / CLB

1. **Quy định kit Super League/Championship** về vị trí và kích thước sponsor. *Match Day Operations 2026* chỉ có kit directives (đội nào mặc kit nào) và giới hạn 2 inch² cho sponsor cá nhân của cầu thủ (§A.2.6). Không có template vị trí. Có thể nằm trong *Operational Rules* hoặc hợp đồng thương mại với RFL.
2. **Kit directives mùa 2026/2027** từ RFL: chính là Fixture Pack miễn phí.
3. Quyết định sản phẩm: báo cáo cả hai đội (bán theo giải) hay chỉ CLB khách hàng?
4. Ngân sách GPU (Colab/cloud) cho Phase 1–2. Train matcher và localizer đa CLB trên MPS sẽ rất chậm.

---

## 10. Tài liệu

### 10.1 Đọc được tự do (arXiv / CVF)
PDF nằm ở `bradford_bulls_research/literatures/pdfs/generic-model/`. Nhóm P1 (No time to train, CD-ViTO, LMP, Bastan, WiRLD, Fehérvári, ExposureEngine, Koshkina, SoccerNet-GSR) đã đọc toàn văn. Các bài còn lại mới đọc abstract.
- Espinosa et al. *No time to train! Training-Free Reference-Based Instance Segmentation*. 2025. https://arxiv.org/abs/2507.02798
- Fu et al. *Cross-Domain Few-Shot Object Detection via Enhanced Open-Set Object Detector* (CD-FSOD, CD-ViTO). ECCV 2024. https://arxiv.org/abs/2402.03094
- Wang et al. *Learning Multi-Modal Prototypes for Cross-Domain Few-Shot Object Detection*. 2026. https://arxiv.org/abs/2602.18811
- Bastan et al. *Large Scale Open-Set Deep Logo Detection*. https://arxiv.org/abs/1911.07440
- *Contrastive Multi-View Textual-Visual Encoding* (open-set one-shot logo, WiRLD). https://arxiv.org/abs/2211.12926
- Fehérvári & Appalaraju. *Scalable Logo Recognition using Proxies*. WACV 2019. https://arxiv.org/abs/1811.08009
- Sarkhoosh et al. *ExposureEngine*. 2025. https://arxiv.org/abs/2510.04739
- Koshkina, Pidaparthy, Elder. *Contrastive Learning for Sports Video: Unsupervised Player Classification*. CVPRW 2021. https://arxiv.org/abs/2104.10068
- Somers et al. *SoccerNet Game State Reconstruction*. CVPRW 2024. https://arxiv.org/abs/2404.11335
- Zhu et al. *LogoSticker: Inserting Logos into Diffusion Models for Customized Generation*. ECCV 2024. https://arxiv.org/abs/2407.13752
- *TED-VITON: Transformer-Empowered Diffusion Models for Virtual Try-On* (Text Preservation Loss). https://arxiv.org/abs/2411.17017
- *MagicTryOn: Garment-Preserving Video Virtual Try-on*. 2025. https://arxiv.org/abs/2505.21325
- *DreamVVT: Realistic Video Virtual Try-On in the Wild*. 2025. https://arxiv.org/abs/2508.02807
- RF-DETR (ICLR 2026) https://arxiv.org/abs/2511.09554 · SigLIP 2 https://arxiv.org/abs/2502.14786 · DINOv2 https://arxiv.org/abs/2304.07193 · SAM 3 https://arxiv.org/abs/2511.16719 · OWLv2 https://arxiv.org/abs/2306.09683 · SAHI https://arxiv.org/abs/2202.06934 (đã trích trong doc 02)
- Patent Relo/GumGum US 12,124,509 B2. https://patents.google.com/patent/US12124509B2/en

### 10.2 Cần bạn tải / cung cấp (tôi không truy cập được hoặc không công khai)
| Tài liệu | Lý do |
|---|---|
| RFL Super League **Operational Rules** (phần kit/sponsor), hoặc quy định thương mại về vị trí logo trên kit | Không công khai. MDO 2026 không có phần này |
| RFL **kit directives** mùa hiện tại | Phát cho CLB, không công khai |
| ~~ExposureEngine bản IEEE ISM 2025~~ | **Đã có.** DOI 10.1109/ISM66958.2025.00059. Số liệu trùng bản arXiv |
| Licence của dataset ExposureEngine (Hugging Face) và SoccerNet NDA | Cần trước khi dùng thương mại |
| ~~FA Section 10 2026-27, PL Handbook, UEFA Equipment Regulations 2024/2026~~ | **Đã có và đã đối chiếu** (§3.2, §5) |

### 10.2b Tải bổ sung — **đã có** (`2401.09942v1.pdf` PRTreID, `2309.12969v4.pdf` DE-ViT, `2305.13310v2.pdf` Matcher)
| Bài | Vì sao |
|---|---|
| PRTreID: *Multi-task Learning for Joint Re-identification, Team Affiliation, and Role Classification for Sports Visual Tracking* (Mansourian et al., ACM MMSports 2023) | Embedding biết đội mà SoccerNet-GSR dùng; ứng viên cho thành phần D |
| DE-ViT: *Detect Everything with Few Examples* (Zhang et al.) | Open-set detector dựa trên prototype, là nền của CD-ViTO |
| Matcher: *Segment Anything with One Shot Using All-Purpose Feature Matching* (Liu et al., ICLR 2024) | Tiền thân của "No time to train"; so sánh cho auto-label |

### 10.3 Nội bộ
- `docs/design/02` (verifier, onboarding, số đo zero-shot), `04` (team filter v3, AUROC kit studio), `05` (slot = bảng), `03`/`07` (HMM presence, CI), `09` (LL-Bench).
- RFL *Match Day Operations 2026*: bản text đã trích ở scratchpad của phiên này (§A.2.6, §A.4).
