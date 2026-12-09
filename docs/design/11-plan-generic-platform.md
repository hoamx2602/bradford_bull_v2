# 11. Kế hoạch triển khai — nền tảng generic (cold start CLB mới)

> Thiết kế và lý do nằm ở [doc 10](10-generic-cold-start-platform.md). File này chỉ trả lời: **làm gì, theo thứ tự nào, khi nào thì biết là xong, và cần gì từ bạn.**
>
> **Trạng thái 2026-12-09 (E0):** Phase 0 đã chạy, xem [doc 14](14-e0-day0-matcher.md).
> - Ngực/lưng 0,78 với prior mềm theo pose; CI theo block 0,59–0,83; macro theo brand 0,52. E0 chưa có đội kia/none.
> - **G0: quanh 70%, chưa phân định.** Chắc chắn: chưa bán day-0.
> - Thứ tự Phase 2/4 chờ đo trên trận đầy đủ chưa xem, có đội kia và nhãn người (doc 14 §7).
>
> **Trạng thái 2026-12-09 (3a):** Phase 3a đang làm trên nhánh `feat/generic-platform`. Backend (schema, validator, API, pack Super League và Bradford), màn onboarding `/registry` và artefact 3a.4 đã xong, xem [doc 13](13-registry-packs.md) §9.
>
> **Trạng thái 2026-11-29: chưa bắt đầu** (`backend/app/generic/` chưa có). Các tiền đề ở §1 sau đợt review doc 01–09:
> - **T1** (đồng bộ dataset + video full-match từ máy Windows): **chưa**. Đây cũng là chặn của 02b L9, 04b T10, 09b E1/E3.
> - **T2** (P0 của 00-index §3):
>   - **EMV /30: xong** (code đã đúng, doc 08 §8);
>   - **bỏ floor 0,02: chưa**, người dùng chọn thêm Screen seconds và chờ nhãn người (07b X1);
>   - **default-keep team filter: chưa**, người dùng chờ đo trận áo khách (04b T10 → T1a).
>   Các so sánh trước/sau của nền tảng mới phải ghi rõ đang chạy chính sách nào (`result.runManifest`).
> - **T3** (script đo cũ của review `s02/`): không tìm thấy trong repo hay scratchpad hiện tại; E0 cần dựng lại crop từ dump 30 fps của doc 01 (`bradford_bulls_data/results/doc01_ingest_2026-11-27/dets/`).
> - **Đã có sẵn cho nền tảng mới:**
>   - provenance detector và manifest mỗi lần chạy (doc 02, 09);
>   - golden clips Bradford làm cổng "không regression specialist" ở §0 (`pytest -m golden`);
>   - thẻ sức khoẻ mỗi analysis;
>   - location tính theo brand, đúng tinh thần bảng brand→slot của §3a / doc 05 K1;
>   - lỗi team filter luôn được báo.
> - **Có thể bắt đầu mà không cần GPU / dữ liệu Windows:**
>   - Phase 3a (registry + validator);
>   - bảng brand→slot từ quy định kit (05b K1).
>   Cả hai cần Club Pack / quy định kit từ club.

> **Giả định:**
> - 1 người làm chính.
> - Mac MPS cho inference, Colab/cloud GPU cho train.
> - Rugby trước, football sau.
> - Tổng khoảng 15 tuần (khoảng 60–70 ngày công) cho rugby, cộng 3–4 tuần cho football.

---

## 0. Định nghĩa "xong"

Nền tảng được coi là đạt khi, trên **≥ 2 CLB không có trong dữ liệu train** (giao thức leave-one-club-out, LOCO), chỉ với Club Pack + Fixture Pack (không có video của CLB đó):

| Metric | Day 0 | Sau trận 1 (+30 phút QA) |
|---|---|---|
| Recall sponsor ngực/lưng (close + medium) | ≥ 0,75 | ≥ 0,85 |
| Precision sau resolver | ≥ 0,90 | ≥ 0,95 |
| Wrong-brand | ≤ 5% | ≤ 3% |
| Gán đội đúng (theo track, audit 300 track) | ≥ 95% | ≥ 97% |
| Sai số exposure giây/brand so với người (brand chính, doc 09) | báo cáo kèm CI | ≤ 15% |
| Không regression trên golden clips Bradford (specialist) | bắt buộc | bắt buộc |

---

## 1. Tiền đề (trước tuần 1, không tính vào effort)

| # | Việc | Vì sao chặn |
|---|---|---|
| T1 | **Đồng bộ dataset `auto_label_white_matchsplit` và video full-match từ máy Windows về Mac.** Hiện trên Mac chỉ có `bradford_bulls_data/backend/uploads` (329 MB) và 3 short clip | Phase 1 cần frame của cả đối thủ. Kiểm tra leakage (doc 02 W6) cũng cần dataset |
| T2 | Làm P0 của [00-index](00-index.md) §3: đồng bộ bản sửa EMV /30, bỏ floor 0,02, default-keep team filter | Nếu không, mọi so sánh trước/sau của nền tảng mới đều dựa trên số sai |
| T3 | Copy script đo của review (`s02/`: `run_rfdetr.py`, `verify_exp.py`, `dets.json`) từ scratchpad cũ vào `scripts/review/s02/` | Scratchpad là thư mục tạm, có thể bị xoá. E0 dùng lại `dets.json` |

---

## 2. Lộ trình

```
Tuần:     1    2  3  4    5  6  7    8  9  10   11 12 13   14 15   (16-19)
Phase 0  [E0]
Phase 1       [=localizer=]
Phase 2                  [=matcher B1=]
Phase 3       [registry/schema]·········[=team + tích hợp=]
Phase 4                                         [=Kit Twin + tự học=]
Phase 5                                                   [pilot]
Phase 6                                                          [football]
Cổng:   G0          G1          G2            G3          G4      G5
```

Registry/schema (Phase 3a) không phụ thuộc model, nên làm xen vào những lúc chờ train trên GPU ở Phase 1–2.

---

### Phase 0 — E0: go/no-go (tuần 1, khoảng 3 ngày)

**Câu hỏi:** chỉ với file logo và prior theo slot, nhận dạng brand đạt bao nhiêu?

| Việc | Đầu ra |
|---|---|
| `scripts/generic/refgallery.py`: render mỗi file trong `registry/super_league/clubs/bradford_bulls/logos/` lên màu nền của kit (lấy màu từ `registry/super_league/clubs/bradford_bulls/kits/home.jpg`, `registry/super_league/clubs/bradford_bulls/kits/away.jpg`). Thu nhỏ 16–96 px, blur chuyển động, perspective, TPS nếp vải, JPEG, grayscale | Gallery khoảng 200 ảnh/brand |
| `scripts/generic/e0_constrained.py`: lấy 1.050 crop từ `dets.json` (clip F/G/H). Tập ứng viên = brand theo (kit, slot) từ bảng brand→slot của doc 05, cộng "đội kia" và "none". So 3 biến thể: SigLIP 2, OCR (Apple Vision + Levenshtein), SigLIP 2 + OCR | Bảng top-1/AUROC theo slot × biến thể |
| Đối chứng: cùng crop, **không** ràng buộc (15-way) | Đo được lợi ích của prior |
| Thu Club Pack công khai của các CLB Super League: ảnh kit launch trước/sau, danh sách sponsor, file logo từ web CLB (khoảng 1 ngày người) | `registry/clubs/*/2026.yaml` bản nháp |

**Cổng G0:**

| Kết quả E0 (ngực/lưng, biến thể tốt nhất) | Quyết định |
|---|---|
| ≥ 85% top-1 | Day-0 khả thi với B0. Làm tiếp theo thứ tự |
| 70–85% | Vẫn làm, nhưng **Phase 2 (matcher học) là điều kiện** trước khi bán day-0 |
| < 70% | Bỏ cam kết day-0. Định vị sản phẩm là "trận 1 + 30 phút QA". Phase 4 lên trước Phase 2 |

*Caveat:* nhãn của crop là pseudo-label từ RF-DETR (doc 02 §3.2). Trước khi chốt, cần audit tay 100 crop.

---

### Phase 1 — Localizer class-agnostic đa CLB (tuần 2–4, khoảng 13 ngày; khoảng 10–12 giờ label)

| # | Việc | Ngày |
|---|---|---|
| 1.1 | `training/prepare_agnostic.py`: gộp 16 class về `kit_logo`. Thêm class `club_crest`, `maker_mark`, `league_badge` (label lại khoảng 300 box) | 1 |
| 1.2 | Chọn khoảng 1.500 frame từ kho trận, cân theo **đối thủ** và loại shot. Chạy OWLv2 (thr 0,05) + RF-DETR conf ≥ 0,1 làm đề xuất, lọc theo vùng người/pose | 2 |
| 1.3 | Duyệt đề xuất **có/không + loại** (không chọn brand). Dùng CVAT hoặc lưới thumbnail đơn giản. Ghi kèm **CLB sở hữu** để chia LOCO | 2 (+10–12 h label) |
| 1.4 | Định nghĩa split LOCO: mỗi fold giữ kín 1 CLB, toàn bộ trận và logo của CLB đó. Ít nhất 3 fold: Bradford, 1 đối thủ áo sáng, 1 đối thủ áo tối | 0,5 |
| 1.5 | Train RF-DETR Small @896 `kit_logo` trên Colab (khoảng 2,5 h/fold). Khởi tạo từ checkpoint matchsplit | 2 |
| 1.6 | Đánh giá LOCO: recall theo shot/size, FP trên T-neg (doc 02 §5.1). So với specialist Bradford ở fold Bradford | 1,5 |
| 1.7 | Thử SAHI 2×1 cho frame wide | 1 |
| 1.8 | Ghi model card + checkpoint `bradford_bulls_data/models/runs/rfdetr_agnostic_loco_*` | 0,5 |

**Cổng G1:** recall LOCO close/medium ≥ 0,85 và FP overlay ≤ 1 trên 10 phút. Nếu không đạt, thêm 500 frame của CLB có kết quả kém nhất (+1 tuần), rồi mới sang Phase 2.

---

### Phase 2 — Matcher B1 (tuần 5–7, khoảng 13 ngày; khoảng 4–6 giờ người)

| # | Việc | Ngày |
|---|---|---|
| 2.1 | **Kho crop có brand**: crop từ localizer Phase 1 → embed → HDBSCAN → người đặt tên cụm (doc 02 §4.3 bước 4). Đích: khoảng 150–200 brand rugby | 3 (+4–6 h) |
| 2.2 | Split **leave-brand-out** (brand test không xuất hiện khi train) và LOCO | 0,5 |
| 2.3 | Model: SigLIP 2-B/16 (fine-tune các block cuối) ⊕ embedding OCR (đóng băng, vector 0 khi không có chữ), theo WiRLD. Loss proxy-anchor + head nhị phân (crop, ref) | 3 |
| 2.4 | Hard negatives: crop jitter (LMP), crest, số áo, maker mark, scorebug, FP thật của localizer (Bastan), sponsor của đội kia. Augment grayscale/color jitter | 1,5 |
| 2.5 | Query = crop thật. Reference = artwork qua `refgallery.py`. Train episode trên Colab | 2 |
| 2.6 | Đánh giá: top-1 **có ràng buộc** trên brand chưa thấy; AUROC verify; calibration isotonic (D-ECE) | 2 |
| 2.7 | Đóng gói `backend/app/generic/matcher.py` (load 1 lần, batch crop, MPS) | 1 |

**Cổng G2:** brand chưa thấy, có ràng buộc: ngực/lưng ≥ 95%, slot khác ≥ 85%, D-ECE ≤ 0,05.

---

### Phase 3 — Registry, team clustering, tích hợp (3a xen kẽ tuần 2–7; 3b tuần 8–10; khoảng 14 ngày)

**3a. Registry (khoảng 5 ngày, làm lúc chờ GPU)**

| # | Việc |
|---|---|
| 3a.1 | Bảng DB (SQLModel, cùng `app.db`): `League`, `SlotTemplate`, `Club`, `Kit`, `Sponsor`, `SponsorPlacement(kit, slot)`, `Fixture(kit_home, kit_away, ref_kit)`. Có version theo ngày hiệu lực |
| 3a.2 | Import/export YAML (`registry/leagues/*.yaml`, `registry/clubs/*/*.yaml`) + **validator**: slot không tồn tại, trùng slot, thiếu ảnh mặt sau, file logo hỏng |
| 3a.3 | API: `POST /registry/clubs` (upload pack), `POST /fixtures`, `GET /registry/validate`. Màn onboarding tối giản trên dashboard |
| 3a.4 | Artefact tự sinh khi upload pack: reference gallery, kit colour signature (LAB), thumbnail để duyệt |

**3b. Team + tích hợp (khoảng 9 ngày)**

| # | Việc | Ngày |
|---|---|---|
| 3b.1 | `MatchTeamClusterer`: embedding torso theo pose (đã có) → trung bình theo track → k-means k = 2 + outlier. Đặt tên bằng Hungarian với kit signature + Fixture | 2 |
| 3b.2 | (tuỳ, nếu 3b.1 < 95%) Fine-tune embedding kiểu **PRTreID**: triplet "cùng đội / khác đội" trong từng trận, nhãn theo track | 2 |
| 3b.3 | Classifier **trọng tài** cho giải (đồng phục cố định), khoảng 200 crop label | 1 |
| 3b.4 | `BrandResolver` (doc 10 §3.2): prior × matcher × OCR, lấy tổng theo xác suất đội, ABSTAIN, kiểm tra kích thước vật lý | 2 |
| 3b.5 | Orchestrator: nhánh `generic` song song với `specialist` khi CLB có model riêng. Ghi `pipeline_mode`, `model_sha` vào Analysis | 1 |
| 3b.6 | Golden clips (doc 09) + audit 300 track | 1 |

**Cổng G3:** gán đội ≥ 95% theo track; golden clips Bradford không giảm; chạy end-to-end một trận với CLB "mới" (fold LOCO).

---

### Phase 4 — Kit Twin + vòng tự học (tuần 11–13, khoảng 13 ngày)

| # | Việc | Ngày |
|---|---|---|
| 4.1 | Retexture: SAM 3D Body (env `bradford_bulls_sam3d`) hoặc DensePose → UV áo → texture kit từ ảnh trước/sau → dán logo theo slot/size → shading transfer → giữ vùng bị che → re-encode | 5 |
| 4.2 | **Cổng domain gap**: train chỉ trên Kit Twin của kit away Bradford → test trên crop away thật. Phải ≥ B0 | 1,5 |
| 4.3 | Dùng Kit Twin để tăng cường localizer (kit màu lạ) và matcher (brand mới) | 1,5 |
| 4.4 | Vòng tự học (doc 10 §3.7): lọc pseudo-label (p ≥ 0,9 ∧ đúng slot ∧ ≥ 3 lần/track ∧ OCR khớp ∧ ngoài overlay) → màn QA theo cụm + 30 frame active learning → cập nhật gallery, τ_brand, calibrator theo CLB | 4 |
| 4.5 | Báo cáo day-0 gắn nhãn "cold-start" kèm CI rộng (doc 07) | 1 |

**Cổng G4:** sau trận 1, wrong-brand ≤ 3%. Nếu 4.2 thất bại, bỏ Kit Twin và giữ B0 + tự học. Đây là tăng cường, không phải nền móng.

---

### Phase 5 — Pilot thật (tuần 14–15, khoảng 7 ngày)

| Pilot | Cách làm | Đo |
|---|---|---|
| **P-A: Bradford away coi như "CLB mới"** | Giấu mọi crop/frame áo đen khỏi train. Chỉ đưa ảnh `registry/super_league/clubs/bradford_bulls/kits/away.jpg` + logo (kể cả Floor Tonic, vốn có 0 nhãn) | Day 0 → trận 1 → trận 3. Giờ người thực tế |
| **P-B: một đối thủ** (St Helens hoặc Castleford) | Pack công khai + 1–2 trận sân nhà của họ làm test | Như trên + gán đội |

**Cổng G5 = mục 0.** Kết quả này là bảng chính cho paper (CyberWorlds/CVSports): đường cong độ chính xác theo số trận đã thấy, trên ≥ 2 CLB LOCO.

---

### Phase 6 — Football pack (tuần 16–19, khoảng 15–20 ngày, sau G5)

1. League Pack PL (FA Section 10: ngực 250 / tay 100 cm²) và UEFA (Art. 28: 2 sponsor, 200 / 100 cm²).
2. Localizer: thêm dataset ExposureEngine (sau khi kiểm tra licence) + frame SoccerNet. Bắt buộc SAHI vì broadcast football chủ yếu là góc rộng.
3. Team: k = 2 đội + 2 thủ môn + trọng tài; thử PRTreID gốc trên SoccerNet-GSR.
4. LOCO trên Allsvenskan.

---

## 3. Đường găng & phụ thuộc

```
T1 (dataset) ──► Phase 1 ──► Phase 2 ──► 3b.4 Resolver ──► Phase 4 ──► Phase 5
                     │                         ▲
Phase 0 (E0) ──► G0 quyết định thứ tự 2 vs 4   │
3a Registry ───────────────────────────────────┘
```

- **T1 là rủi ro số 1.** Không có dataset và video full-match thì Phase 1 không bắt đầu được.
- E0 chỉ cần `dets.json` có sẵn, nên **có thể bắt đầu ngay hôm nay**.

---

## 4. Cần từ bạn (kèm hạn)

| Khi nào | Cần gì |
|---|---|
| Trước tuần 2 | Dataset + video full-match từ máy Windows (T1). Danh sách trận với đối thủ và kit mỗi đội mặc |
| Trước tuần 2 | Ngân sách GPU: khoảng 20–30 giờ GPU cho Phase 1–2 |
| Trước tuần 8 | **Quy định vị trí sponsor trên kit Super League** và kit directives mùa này (RFL/CLB). Nếu không có: suy slot từ ảnh kit, CLB xác nhận |
| Trước tuần 8 | Quyết định sản phẩm: báo cáo cả 2 đội hay chỉ CLB khách hàng |
| Trước tuần 14 | Quyền dùng footage của CLB đối thủ (P-B) |
| Trước tuần 16 | Kiểm tra licence dataset ExposureEngine và ký NDA SoccerNet |

---

## 5. Rủi ro chính & phương án lùi

| Rủi ro | Dấu hiệu sớm | Phương án lùi |
|---|---|---|
| E0 thấp | G0 < 70% | Bán gói "trận 1 + QA". Ưu tiên Phase 4 |
| Localizer không tổng quát sang áo tối/hoạ tiết | Fold áo tối ở G1 kém | Thêm frame của CLB đó. Kit Twin cho màu áo lạ |
| Kho brand quá nhỏ cho B1 (khoảng 150 brand) | Gap lớn giữa brand đã thấy và chưa thấy ở G2 | Pre-train trên LogoDet-3K/OpenLogo (chỉ nội bộ, licence nghiên cứu) |
| Close-up làm gom cụm đội kém | G3 < 95% | 3b.2 (PRTreID-style) + prior logo ngực ↔ đội (EM, doc 10 §3.5) |
| Hết thời gian | Trễ ≥ 2 tuần ở G2 | Cắt Phase 4.1–4.3 (Kit Twin), giữ 4.4 (tự học) |
