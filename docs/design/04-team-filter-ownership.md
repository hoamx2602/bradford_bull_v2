# 04. Team filter & logo ownership — đánh giá & giải pháp

> **Tóm tắt.** Câu hỏi team filter thật sự cần trả lời là: "detection này có phải logo thật, đúng brand, nằm trên kit cầu thủ Bradford không?". Nó không phải "người này thuộc đội nào?". Detector closed-set chỉ biết 17 sponsor của Bradford, nên phần lớn việc lọc đội đã xong từ trước. Trên 1.574 logo label tay (trận Castleford), chỉ **4 (0,25%)** thật sự không nằm trên kit Bradford. Trong khi đó production **vứt 33,4% logo thật** (clip A vứt 54,9%). Như vậy filter hiện tại lỗ ròng.
>
> Nguyên nhân gốc gồm bốn thứ: chính sách mặc định-bỏ (`TEAM_KEEP_UNKNOWN=false`); luật HSV của kit home bỏ phiếu trắng 55–63%; ownership theo smallest-bbox; và vote reset ở mỗi cú cắt cảnh. Cả bốn cùng tệ nhất ở **close-up**, mà đo trên 7 clip thì **76% detection logo nằm trong close-up**.
>
> **Giải pháp chọn là thiết kế v3: default-keep cộng 5 guard**, mỗi guard nhắm một failure mode thật:
> 1. mask overlay/replay;
> 2. brand verifier dựa trên gallery crop broadcast;
> 3. ownership bằng instance mask (giải quyết 88% ca mơ hồ của bbox);
> 4. veto SigLIP-probe ở τ cao, học từ 10–20 click mỗi kit đối thủ;
> 5. watchlist sponsor dùng chung.
>
> Chạy 2-pass offline, và mỗi báo cáo có audit 300 detection. Kỳ vọng recall logo Bradford đi từ 66,6% lên **≥97%**, contamination ≤1–2%. Chi phí MPS khoảng 0,45 s/frame (~1,5 h/trận @2 fps, ngang hiện tại). Effort khoảng 15–18 ngày công.

> **Trạng thái 2026-11-28.** Đã làm (§8):
> - **Bug mới, đã sửa:** model người dùng chung giữa các video. Từ video thứ hai trong cùng process, bước dựng mẫu màu áo chạy qua BoT-SORT của video trước. Khi độ phân giải đổi thì crash, và job chạy không có team filter **mà không báo gì**. Giờ lỗi team filter luôn hiện trong kết quả và trên dashboard.
> - Kết quả ghi lý do giữ/bỏ của từng detection (`teamFilter.byState`, `policy`).
> - Pose chỉ chạy một lần mỗi frame (W10).
> - Mask đồ hoạ của doc 01 đã lo phần lớn W7.
>
> Đo lại W1 trên 5 clip (2 fps, một pha, model hiện tại):
> - Giữ cả `unknown` làm tổng giây tăng từ 68,5 lên 116,0 s. Theo clip, mức tăng rất khác nhau: A 0 → 7,5 s; D 0; E +29 %; G +250 %; H +5 %. Riêng G góp 32,5/47,5 s.
> - Mọi detection bị bỏ đã kiểm bằng mắt (79 detection khác nhau đọc được, trên 83 ô ảnh; 28 ca `other` dồn vào 10 frame) đều nằm trên áo Bradford.
>
> **Chưa đổi chính sách:** 2026-11-28, người dùng quyết chờ đo trận Bradford mặc áo khách trước (04b T10 → T1a). Việc còn lại ở [04b](04b-team-backlog.md).

---

## 1. Công đoạn này làm gì (code hiện tại)

**Luồng runtime** (`backend/app/pipeline/orchestrator.py:119-127`). Mỗi frame được lấy mẫu ở `SAMPLE_FPS=2` (`config.py:173`) đi qua các bước sau:
- `detector.infer` → `visibility.annotate` → `team_tracker.process(frame)` → `team_tracker.annotate(dets, tracked)`.
- Sau đó chỉ giữ `d.on_target_team == True`. Detection bị bỏ ở đây **mất luôn** cho exposure, EMV và body-zone, vì `body.add_frame` chạy sau, trên danh sách đã lọc.

**`TeamTracker.process`** (`teamid/tracker.py:149-254`):
1. **Scene-cut reset** (`:119-130`, `:153-161`). Nếu frame khác frame trước đủ nhiều (mean abs diff > 20 và Bhattacharyya > 0,28), tracker reset cả BoT-SORT lẫn toàn bộ phiếu bầu.
2. **Theo dõi người.** YOLO11m person + BoT-SORT (`:163-172`), với `team_person_conf=0.35`, `imgsz=960` (`config.py:236-238`). Đầu vào chỉ là frame đã lấy mẫu 2 fps.
3. **Pose.** `yolo11x-pose` (`.env:5`) chạy trên cả frame (`:134-147`). Skeleton được ghép 1-1 với box người theo IoU ≥ 0,3 (`jersey.py:171-181`).
4. **Crop áo** (`jersey.py:134-168`, `:184-222`). Crop lấy từ vai+hông, hoặc chỉ 2 vai khi mất hông. Nếu không có pose thì lấy dải 15–45% chiều cao bbox. Pixel cỏ và da bị loại.
5. **Trọng số phiếu** (`tracker.py:204-205`). Trọng số bằng 0 nếu box bị "contested" (IoU > 0,40 với box khác, `jersey.py:70-79`) hoặc box không pose mà chạm mép trên / thấp lùn (`jersey.py:82-97`).
6. **Phân loại.**
   - Kit **home**: `bradford_home_evidence()` (`jersey.py:242-288`) **ghi đè** kết quả classifier (`tracker.py:232-237`). Đây là luật HSV trả về target/other/None (bỏ phiếu trắng). SigLIP bị bỏ qua hoàn toàn (`:210`).
   - Kit **away**: classifier centroid fuse colour + SigLIP (`classifier.py:38-62`) dùng refs auto-bootstrap (`bootstrap.py`).
7. **VoteTracker** (`classifier.py:80-127`): decay 0,95, hysteresis 1,25, margin tối thiểu 0,20 (`config.py:240-242`).

**`annotate` / `assign_owner`** (`tracker.py:53-78`, `:256-268`):
- **Owner** là bbox người **nhỏ nhất chứa tâm logo**. Không có box nào chứa thì lấy người gần nhất trong dung sai 20% bề ngang / 5% chiều cao.
- **Không có owner:** giữ nếu `team_keep_unassigned`, mặc định **False** (`config.py:247`).
- **Owner UNKNOWN hoặc `vote_mass < team_min_votes=2.0`:** giữ nếu `team_keep_unknown`. Default trong code là True (`config.py:244`), nhưng **`.env:32` đặt `TEAM_KEEP_UNKNOWN=false`**.
- **Owner TARGET:** giữ. Owner OTHER: bỏ.

**Chi phí đo trên MPS** (M-series, frame 1080p, imgsz 960, script `scratchpad/zones/timing2.py`):

| Model | s/frame |
|---|---|
| yolo11m (detect) | 0,142 |
| yolo11n-pose | 0,098 |
| yolo11x-pose | 0,202 |
| yolo11n-seg | 0,127 |
| yolo11x-seg | 0,244 |
| Depth-Anything-V2-Small (cần `PYTORCH_ENABLE_MPS_FALLBACK=1`) | 0,202 |

Production gọi `yolo11x-pose` **hai lần mỗi frame**: một lần trong `TeamTracker._keypoints_for` (`tracker.py:140`), một lần trong `PoseEstimator.infer` (`pose.py:25`) cho body-zone. Cùng model, cùng imgsz, cùng conf. Riêng phần team filter tốn khoảng 0,47 s/frame (đã đo trước đây trong dự án), tức ~1,5 h cho một trận @2 fps.

---

## 2. Điểm yếu

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới exposure/EMV | Độ chắc chắn |
|---|---|---|---|---|
| W1 | Mặc định-bỏ: UNKNOWN và không-owner đều bị vứt | Production giữ 66,6% logo Bradford, clip A 45,1% (Castleford, 1.574 logo) | **−33% exposure** (clip A −55%). Là yếu tố lớn nhất của toàn pipeline sau exposure threshold | Đo |
| W2 | Luật HSV kit home bỏ phiếu trắng, và đè lên refs tay | Bỏ trắng 55,2% (A) / 63,1% (E) crop sạch; 99,6% crop Castleford bị bỏ trắng | Nguồn chính của W1 | Đo |
| W3 | Ownership theo smallest-bbox | 10/12 logo "của đối thủ/trọng tài" thực là logo quần Bradford gán nhầm. Đo mới: **27%** logo nằm trong ≥2 bbox người, chỉ **3%** nằm trong ≥2 mask | Vứt nhầm logo quần/lưng; nguy cơ gán logo đối thủ cho Bradford | Đo |
| W4 | Track 'mixed' (2 người chung 1 id) bị bầu như 1 người | 31% logo nằm trên track mixed; 80/80 mẫu là Bradford | Nhãn track sai theo cấu trúc | Đo |
| W5 | Reset phiếu ở mỗi cú cắt cảnh + `team_min_votes=2.0` | Code `tracker.py:153-161`, `:263` | Mất ≥1–1,5 s đầu mỗi shot; shot close-up ngắn có thể mất trọn | Suy luận từ code |
| W6 | Close-up: pose hỏng, box bị cắt, chồng lấn | Trước khi có pose-torso chỉ 29% box close-up được bầu; sau là 53,5%. 76% logo nằm trong close-up (đo mới) | Lỗi W1–W5 tập trung đúng chỗ có nhiều exposure nhất | Đo |
| W7 | Không có guard cho rủi ro thật: đồ hoạ, nhầm brand, board LED | Badge bảng tỉ số → "Top Notch" (≤0,77, 22 det, 18 trong box cầu thủ, **được đếm**). "mcp" → ATM ở 0,90. Overlay "SPONSORED BY: BARTERCARD" | Contamination nhỏ nhưng **có hệ thống** theo trận | Đo (định tính theo clip) |
| W8 | BoT-SORT chạy ở 2 fps | Tracker thiết kế cho 25–30 fps. Eval tay chạy ở 10 fps | id switch / phân mảnh làm mass không tích luỹ | Suy luận, chưa đo |
| W9 | Auto-bootstrap refs (kit away/club mới) ~ tung đồng xu | Frame acc 0,52, giữ 60% người đối thủ | Hỏng khi tổng quát hoá sang CLB mới | Đo |
| W10 | Chi phí trùng lặp | Pose x2 mỗi frame (+0,20 s/frame) | Thời gian xử lý | Đo |
| W11 | Kiểm chứng vòng tròn | "0 logo giữ lại thuộc đối thủ" đúng theo định nghĩa. Chỉ 4 negative nên không đo được leak | Không chứng minh được với CLB | Đo |

### W1 — Chính sách mặc định-bỏ
- **Nguyên nhân gốc.** Chính sách giả định prior P(logo không thuộc Bradford) cao. Thực tế prior đó chỉ 0,25%, vì detector closed-set **đã** là một bộ lọc đội: logo đối thủ không thuộc 17 class, nên chỉ lọt vào khi detector nhầm.
- **Hệ quả.** Với prior 99,75%, muốn loại một detection ở mức rủi ro 50:50 thì bằng chứng phải có likelihood ratio > ~400:1. "Track chưa đủ phiếu" không phải bằng chứng gì cả.
- **Bằng chứng.** Mô phỏng chính sách trên 1.574 logo (`scratchpad/verify/sim.py`): production 66,6%; không filter 100% recall với 4/1.574 logo ngoài kit lọt qua; probe veto 1 frame τ=0,9 giữ 99,2%.

### W2 — HSV home rule bỏ phiếu trắng
- **Cơ chế.** `bradford_home_evidence` chỉ nói "target" khi crop vừa có warm > 3,5% vừa có neutral > 30%, hoặc rất trắng và sáng (`jersey.py:283-287`).
- **Khi nào hỏng.** Bóng đổ, áo dính bùn, số áo đen to ở giữa lưng, hay crop quá hẹp đều làm luật bỏ phiếu trắng. Vì `tracker.py:232-237` ghi đè vô điều kiện, refs tay (`team_refs.pkl`) không bao giờ được đọc khi kit=home.
- **Kết quả đo.** HSV→linear-probe fallback (offline) đẩy tỉ lệ giữ người Bradford từ 42% lên 95%, với leak đối thủ 1,0%.

### W3 — Smallest-bbox ownership
- **Giả định sai.** Box nhỏ nhất chứa tâm logo được coi là người đứng trước. Trong ruck/tackle, hoặc khi một cầu thủ đứng sau đồng đội, box nhỏ nhất thường là **người đứng sau** (xa hơn nên nhỏ hơn), hoặc trọng tài/đối thủ chen giữa. Logo quần Bradford ở mép dưới box người A lại nằm trong box người B nhỏ hơn.
- **Đo mới** (`scratchpad/zones/measure.py`, 2.624 logo trên clip A, C, D, E, F, G, H; yolo11x-seg + yolo11x-pose ở imgsz 960):

| Shot | n | trong ≥2 bbox | trong ≥2 mask | mask giải quyết ca ≥2 bbox | tâm logo ngoài mọi mask |
|---|---|---|---|---|---|
| tất cả | 2.624 | **27%** | **3%** | **88%** | 3% |
| wide | 36 | 56% | 3% | 90% | 6% |
| medium | 599 | 36% | 4% | 92% | 4% |
| close-up | 1.988 | 24% | 3% | 86% | 2% |

- **Đọc kết quả.** Instance mask (modal, tức chỉ phần nhìn thấy) đã mã hoá sẵn thứ tự che khuất: pixel logo thuộc về người **đứng trước**. Như vậy 88% ca mơ hồ của bbox được mask tự giải quyết. Chỉ khoảng 3% detection cần thêm tie-break.
- **Clip đông người.** F (Leeds) và G (St Helens) có tỉ lệ ≥2 mask cao hơn (8–9%), mask chỉ giải quyết 71–74% ca, và G có 10% logo nằm ngoài mọi mask. Phần lớn số ngoài-mask này là đồ hoạ bảng tỉ số (W7).

### W4 — Track mixed
- **Cơ chế.** BoT-SORT dùng IoU + ReID nhẹ. Khi hai cầu thủ chồng lên nhau, id nhảy sang người kia và phiếu của người kia cộng vào track cũ.
- **Hậu quả.** Quyết định theo track (cả online lẫn log-odds offline) sai theo cấu trúc trên 24–31% quan sát.
- **Hướng sửa.** Bằng chứng phải được tính **cục bộ theo thời gian**: cửa sổ ±1 s (`scratchpad/verify/window.py`), hoặc tách tracklet khi embedding nhảy.

### W5 — Reset ở cú cắt cảnh
- **Cơ chế.** Mỗi lần `_scene_changed` trả về True, `VoteTracker` mới được tạo. Phiếu tối đa mỗi frame là `quality × (0,25+0,75) ≤ 1,0`, có decay. Muốn `vote_mass ≥ 2` thì cần ít nhất 2–3 frame được bầu, tức ≥1–1,5 s ở 2 fps, và lâu hơn nhiều khi HSV bỏ phiếu trắng.
- **Hậu quả.** Broadcast rugby cắt cảnh liên tục (replay, close-up ăn mừng, góc khác). Mọi giây đầu của shot mới đều rơi vào UNKNOWN và bị vứt (W1).
- **Lý do reset vẫn đúng.** Nó tồn tại vì id BoT-SORT không có nghĩa xuyên cú cắt. Lỗi nằm ở chỗ kết hợp reset với default-drop, không phải ở reset.

### W6 — Close-up (yêu cầu của chủ dự án)
Close-up là nơi mọi giả định của pipeline cùng lúc sai:
- **(a) Tỉ trọng.** 76% detection logo trong 7 clip nằm ở shot mà người sở hữu cao > 60% frame hoặc chạm mép trên. Logo to và rõ nhất (giá trị cao nhất) chính là ở đây.
- **(b) Box bị cắt.** Box chạm mép trên bị `box_trustworthy` loại khi không có pose (`jersey.py:93`). Trước khi có pose-torso, 45% box close-up bị loại vì lý do này.
- **(c) Pose không ra skeleton.** Pose cần ít nhất 2 vai hoặc 1 vai + 1 hông (`jersey.py:145-160`). Ngực-trở-lên, nghiêng, hoặc bị đồng đội ôm thì không có skeleton. Pose-torso chỉ tìm được trên ~69% box.
- **(d) Contested.** Ăn mừng là ôm nhau, nên IoU > 0,4 xảy ra rất nhiều và phiếu bằng 0.
- **(e) Shot ngắn + reset** (W5).
- **(f) Không có box người.** Ngực chiếm cả frame thì person detector đôi khi không ra box, và `team_keep_unassigned=False` vứt luôn logo (đo mới: 0–2% theo clip).

Đo trước đây trên clip ăn mừng 6 s: chỉ 29% box được bầu. Sửa pose-torso nâng lên 53,5%, và số logo giữ lại tăng từ 152 lên 338 (KLG từ 18 lên 76). Như vậy nửa còn lại **vẫn** phụ thuộc chính sách UNKNOWN.

**Quan sát định tính** (Leeds/St Helens/Doncaster): cảnh ăn mừng cận gần như toàn cầu thủ Bradford. Prior Bradford ở close-up còn cao hơn ở wide shot. Vì vậy close-up là nơi **ít cần** team filter nhất nhưng lại bị nó phạt nặng nhất.

### W7 — Rủi ro thật chưa có guard
Bốn trường hợp đã gặp:
- **Clip G.** Badge St Helens trên bảng tỉ số bị nhận thành "Top Notch". 18/22 detection nằm trong box cầu thủ, vì graphic phủ lên vùng có người. Chúng được tính vào exposure, và team filter không thể chặn vì "owner" là cầu thủ Bradford.
- **Nhầm brand.** "mcp" → ATM Hospitality ở conf 0,90. Không guard nào kiểm "đúng brand".
- **Board LED ở Odsal.** Có thể in chính sponsor Bradford. Logo board nằm sau cầu thủ, bbox ownership gán cho cầu thủ.
- **Overlay "SPONSORED BY: BARTERCARD".** Tên sponsor không nằm trên kit.

### W8 — Tracking 2 fps
Theo dõi người ở 2 fps nghĩa là cầu thủ chạy 8 m/s di chuyển ~4 m giữa hai frame, nên IoU-association của BoT-SORT gần như vô dụng. Mọi số đo vote/track trong eval (10 fps) có thể **lạc quan** so với production (2 fps). Đây là suy luận, cần đo (§5, E6).

### W9 — Auto-bootstrap
- **Đo.** KMeans trên embedding SigLIP thô chia cụm theo tư thế/góc nhìn chứ không theo đội: k=4 leak 21%, k=6 leak 3,4% kể cả khi có 1 click mỗi cụm.
- **Ảnh kit studio.** Không chuyển sang broadcast được. AUROC 0,49–0,66; chạy lại hôm nay ra 0,527 với centroid render so với 0,73 với centroid in-domain (`verify/a3.py`).
- **Hệ quả.** Với CLB mới, "zero-click từ ảnh kit" **không khả thi**.

### W10 — Chi phí
Pose chạy 2 lần, và person detector YOLO11m riêng trong khi model pose/seg đã trả box người. Có thể tiết kiệm ~0,2–0,34 s/frame.

### W11 — Kiểm chứng vòng tròn
Logo được giữ **vì** owner được gán target, nên câu "0 logo giữ lại của đối thủ" không đo được gì. Chỉ có 4 negative thật, nên leak rate cấp logo **không đo được**. Phải đo leak cấp người, và audit ngẫu nhiên (§5).

---

## 3. SOTA — các hướng hiện có

### 3.1 Nhận diện đội (team identification)

| Hướng | Ý tưởng | Con số | Phù hợp? |
|---|---|---|---|
| **SoccerNet Game State Reconstruction** [Somers 2024, arXiv 2404.11335] | Benchmark end-to-end: track + role + team + số áo + minimap. Metric GS-HOTA | Baseline 22,26 GS-HOTA; khó nhất là số áo, rồi đến định vị sân và team. Đội thắng 2024 đạt 63,81 [arXiv 2504.06357]. Các đội mạnh đều dùng "feature extraction + clustering" cho team | Khung đánh giá tốt (tách team/role). Bóng đá wide-camera, ít close-up, nên không chuyển thẳng sang rugby broadcast |
| **PRTreID** [Mansourian et al., MMSports 2023, arXiv 2401.09942; code VlSomers/Prtreid] | Một backbone part-based (BPBreID) học ReID + team + role. Team bằng 2-means trên embedding đã học "cùng đội/khác đội" | Trong dự án đã ghi nhận ~95,6% với 2-means (memory, chưa tự kiểm) | Ý tưởng đúng: embedding phải được **train cho team**, KMeans trên SigLIP thô thất bại (đo ở W9). Cần train trên dữ liệu bóng đá; weights/hướng dẫn chưa đủ. Chi phí cao cho 3 tháng |
| **Contrastive team clustering** [Koshkina et al., CVPRW 2021, arXiv 2104.10068] | Học embedding không nhãn trên chính video: cặp cùng frame khác đội làm negative | 94% sau 1 frame, 97% sau 500 frame (hockey) | Hấp dẫn cho "CLB mới không nhãn". Nhưng giả định wide shot nhiều người 2 đội, ngược với close-up rugby. Nên giữ làm phương án nghiên cứu |
| **SigLIP + UMAP + KMeans** (Roboflow sports) [V: blog.roboflow.com/identify-basketball-players] | Embedding foundation + giảm chiều + 2-means | Không công bố accuracy | Thực tế đã thử trong dự án (bootstrap): 0,52 frame acc. **Loại** |
| **Linear probe trên SigLIP/DINOv2 với vài click** [SigLIP 2, arXiv 2502.14786; DINOv2, arXiv 2304.07193] | Giữ backbone frozen, logistic regression trên 10–50 crop/đội | Đo trong dự án: 10 crop/đội → 89% người / 3,7% leak; 50 crop → 92% / 1,1%; offline log-odds 97,9% / 1,4%. Fabric patch trung tâm 38 px: AUROC 0,983 (LOCO); full torso 0,989 | **Chọn.** Rẻ, chạy MPS, cần 10–20 click mỗi kit đối thủ. Caveat: train/test cùng trận |
| **Jersey number recognition** [Balaji 2023, arXiv 2309.06285; Domain-guided MAE 2024, arXiv 2403.11328; Lin & Ogawa 2024, arXiv 2406.01033] | Pose → crop torso → OCR/legibility → aggregate theo tracklet | GSR baseline yếu nhất ở số áo | **Không dùng** cho team: số áo rugby chỉ ở lưng, nhỏ, bị che, và cả hai đội đều có số 1–17. Chỉ hữu ích nếu sau này cần exposure theo từng cầu thủ |
| **Few-shot kit adaptation qua cache** | Probe theo (đối thủ, kit, mùa) dùng lại; active learning chọn tracklet bất định | Không có paper riêng cho rugby; nguyên lý active learning chuẩn | **Chọn** như quy trình vận hành (§4.5) |

### 3.2 Instance segmentation & thứ tự che khuất (ownership)

| Hướng | Ý tưởng / con số | Phù hợp? |
|---|---|---|
| **YOLO11-seg** [V: Ultralytics docs; AGPL-3.0] | Instance mask modal real-time. Đo MPS: n-seg 0,127 s/frame, x-seg 0,244 s/frame. Trên 2.624 logo, giải quyết 88% ca ≥2 bbox | **Chọn.** Đã có trong env, chạy MPS. Licence AGPL cần lưu ý nếu thương mại hoá (đã dùng YOLO sẵn) |
| **Mask2Former** [Cheng et al., CVPR 2022, arXiv 2112.01527] | Universal segmentation; 50,1 AP instance trên COCO | Chính xác hơn nhưng nặng, chưa có MPS path tối ưu. Không đáng cho 3% ca còn lại |
| **SAM 2** [Ravi et al., ICLR 2025, arXiv 2408.00714] | Promptable seg ảnh + video, propagate mask theo thời gian, nhanh hơn SAM 6× | Hữu ích cho **label tool** (tạo GT mask cho ruck) và tách mask khi 2 người dính nhau (prompt bằng keypoints). Quá chậm cho mỗi frame trên MPS |
| **Pose2Seg / OCHuman** [Zhang et al., CVPR 2019, arXiv 1803.10683] | Tách người theo skeleton thay vì box; OCHuman 4.731 ảnh, MaxIoU TB 0,67 | Ý tưởng pose-guided tie-break dùng được (logo nằm trong polygon torso của skeleton nào). Model cũ, không cần dùng nguyên |
| **Depth Anything V2** [Yang et al., NeurIPS 2024, arXiv 2406.09414; Small = Apache-2.0, Base+ = CC-BY-NC] | Depth đơn ảnh; Small 24,8M tham số. Đo MPS: 0,20 s/frame (cần fallback CPU cho bicubic) | Tie-break khi logo nằm trong ≥2 mask (3%). Memory dự án: depth đơn ảnh **xếp sai thứ tự giữa các cầu thủ** khi dùng cho mesh, nên chỉ dùng làm tie-break cuối, so median depth trong vùng logo |
| **InstaOrder / InstaFormer** [arXiv 2111.14562; Musacchio et al., NeurIPS 2025, arXiv 2510.01704] | Dự đoán trực tiếp đồ thị occlusion/depth order giữa các instance | Đúng bài toán nhưng train trên COCO, ≤10 instance/ảnh. [chưa kiểm chạy MPS]. Phương án nghiên cứu, không cần cho 3% ca |

### 3.3 Đông người đặc thù rugby (ruck, scrum, ăn mừng, close-up)
- **R7 rugby sevens tracking dataset** [Maglo et al., CVsports 2022, arXiv 2204.04049]. Đây là dataset rugby công khai duy nhất tìm được (3 đoạn 40 s, licence phi thương mại). Tác giả nêu che khuất "rất thường xuyên trong ruck, tackle, scrum", và recall định danh 67,9% khi người "đủ nhìn thấy".
- **Không tìm thấy** dataset hay paper riêng cho ruck/scrum segmentation [đã tìm, không có]. Hàm ý: phải tự đo trên clip của dự án.
- **Thiết kế rút ra:**
  - Ở ruck/scrum, **đừng cố phân loại đội từng người**. Pixel logo thuộc mask nào là đủ cho ownership.
  - Bằng chứng đội lấy từ **vành vải quanh logo**. Đo A2-lite: patch vải 38 px giữa torso đạt AUROC 0,983 (gần bằng full torso 0,989). Ở ngưỡng p_other > 0,9, patch chỉ veto 0,07% crop Bradford.
  - Close-up không skeleton vẫn có vành vải.

### 3.4 Che đồ hoạ broadcast (phối hợp với doc ingest)
- **Shot/replay boundary:** TransNet V2 [Souček & Lokoč, arXiv 2008.04838]. F1 ClipShots 77,9 / RAI 93,9 theo README của tác giả.
- **Overlay tĩnh:** median/variance theo thời gian của pixel qua nhiều shot. Pixel không đổi qua ≥3 shot khác nhau được coi là graphic (bảng tỉ số, watermark, caption). Kỹ thuật cổ điển, không cần paper.
- **Ranh giới trách nhiệm.** Doc ingest sinh `overlay_mask` + nhãn `replay` theo frame. Ở đây chỉ **tiêu thụ** chúng: detection có > 50% diện tích nằm trong mask thì bucket = NON_KIT.

### 3.5 Brand verifier
| Hướng | Paper | Phù hợp? |
|---|---|---|
| Open-set logo detection 2 bước (detect "logo" generic + match gallery) | Bastan et al., arXiv 1911.07440 | Đúng khung: detector hiện tại = bước 1; verifier = bước 2 |
| Proxy-based metric learning cho logo | arXiv 1811.08009 | Nền tảng metric learning; không cần train lại |
| Image-text pretraining làm embedding nhạy chữ | Hubenthal & Kumar (Amazon), arXiv 2309.10206: +3,5% zero-shot R@1 trên LogoDet-3K | Logo sponsor rugby đa số là **chữ** (MCP, KLG, AON), nên embedding nhạy chữ quan trọng. SigLIP 2 (text-aligned) là lựa chọn hợp lý |
| Dataset tham chiếu | LogoDet-3K, arXiv 2008.05359 (3.000 class, 200k box) | Chỉ để pretrain/ablation; không cần |

**Chọn:** kNN cosine trên SigLIP 2 / DINOv2-S embedding của crop logo (padding 10%), so với gallery **crop broadcast thật** của từng brand (+ colorway), không dùng render. Có hai ngưỡng:
- sim < τ_low (tức không giống brand nào) → NON_KIT/REVIEW;
- brand gần nhất ≠ brand detector với margin > δ → WRONG_BRAND.

Gallery tự sinh từ detection conf ≥ 0,8 ở trận đầu, cộng 15 phút người duyệt.

---

## 4. Giải pháp đề xuất — Team filter v3 (default-keep + guard)

### 4.1 Đầu ra: 4 bucket thay cho cờ boolean
`KIT_BRADFORD` (tính EMV kit) | `KIT_OTHER` (bỏ) | `NON_KIT` (board/overlay/crowd, báo cáo riêng) | `REVIEW` (vào audit).

Mặc định là **KIT_BRADFORD**. Chỉ guard với bằng chứng mạnh mới chuyển bucket.

### 4.2 Pass 1 — theo frame (2 fps; có thể 5 fps cho tracking, xem E6)
1. **Một model người duy nhất.** `yolo11x-seg` (hoặc `m-seg` nếu cần tốc độ), chạy `track(persist=True)` với BoT-SORT. Model này cho box + mask + id, và thay luôn `yolo11m` detect.
2. **Một lần pose** `yolo11x-pose` (bỏ lần gọi trùng ở `pose.py`). Keypoints dùng cho crop torso và tie-break.
3. **Lưu cho pass 2:**
   - embedding SigLIP của torso crop (đang có);
   - embedding **vành vải**: vòng 1,5–2,5× box logo, đã bỏ pixel logo, cỏ, da;
   - embedding **crop logo** (verifier);
   - mask id chứa logo; depth median (chỉ khi cần, xem 4.3).
4. Nhãn `overlay_mask`, `replay`, `shot_id` lấy từ ingest.

### 4.3 Ownership bằng mask (thay `assign_owner`)
```
pix = pixel trong box logo (thu nhỏ 20% để bỏ viền)
cover[k] = tỉ lệ pix thuộc mask k
if max(cover) ≥ 0.5 và chỉ một mask ≥ 0.3          -> owner = argmax          (≈ 94% ca)
elif ≥2 mask ≥ 0.3:
    if logo nằm trong torso-polygon (vai-hông) của đúng 1 skeleton -> owner = người đó
    else -> owner = mask có depth (Depth-Anything-V2-S, median trong pix) gần camera nhất  (≈ 3%)
else (không mask nào):
    nếu trong overlay_mask -> NON_KIT
    nếu close-up (box logo > 2% frame hoặc không có người nào) -> owner = None, GIỮ (default-keep)
    nếu wide và gần LED-board band -> REVIEW
```
- **Lý do.** Mask modal đã giải quyết 88% ca mơ hồ (đo §2 W3). Depth chỉ cần cho phần còn lại. Memory dự án cho thấy depth sai thứ tự khi dùng làm nguồn chính.
- **Chi phí.** Depth chỉ chạy trên frame có ca ≥2 mask (~3–9% detection). Trung bình < 0,02 s/frame.

### 4.4 Guard (áp ở pass 2, theo thứ tự)
| Guard | Quyết định | Ngưỡng ban đầu | Failure mode nhắm tới |
|---|---|---|---|
| G1 Overlay/replay | logo ∩ overlay_mask > 50% → NON_KIT; replay → giữ nhưng gắn cờ `replay` (báo cáo riêng, vì định giá replay khác live) | — | Badge bảng tỉ số → Top Notch; caption sponsor |
| G2 Brand verifier | max cos tới gallery < τ_low → REVIEW; brand kNN ≠ brand detector với margin > 0,05 → WRONG_BRAND (đổi brand nếu kNN conf cao, ngược lại REVIEW) | τ_low chọn để giữ 99% crop thật trên gallery held-out | MCP→ATM, Chadlaw trên áo Castleford |
| G3 Ownership | §4.3 | — | Logo quần Bradford bị gán trọng tài/đối thủ |
| G4 Kit veto | p_other(vành vải) > 0,9 **và** p_other(torso cửa sổ ±1 s) > 0,9, hoặc chỉ một trong hai > 0,99 → KIT_OTHER. Vành vải là tie-break, không veto logo quần khi đối thủ mặc quần trắng | τ = 0,9 / 0,99 | Logo lạ trên kit đối thủ bị detector nhận nhầm |
| G5 Watchlist | brand có trong roster sponsor của đối thủ/trọng tài/giải, hoặc bị cờ trong dry-run → đảo prior: cần bằng chứng **dương** (p_bradford > 0,9) mới giữ | danh sách per-trận | Sponsor dùng chung (vd giải đấu, kit supplier) |

**Không còn** `team_min_votes`, `TEAM_KEEP_UNKNOWN`, `team_keep_unassigned` như cổng chặn. Thiếu bằng chứng thì **giữ**.

### 4.5 Xử lý close-up (tường minh)
- **Phân loại shot.** Close-up khi owner cao > 0,6 H, hoặc box chạm mép trên, hoặc không có box người mà logo > 1% diện tích frame.
- **Trong close-up:**
  - G4 dùng **vành vải** làm nguồn chính (không cần pose/box sạch);
  - cửa sổ ±1 s **trong cùng shot_id**, không dùng mass tích luỹ;
  - không có bằng chứng thì giữ.
- **Celebration/huddle:** nhiều mask chồng nhau thì ownership theo §4.3. Vì không veto khi thiếu bằng chứng, lỗi duy nhất có thể là giữ logo đối thủ. Mà logo đối thủ chỉ lọt khi detector nhầm brand, và G2 đã chặn trường hợp đó.
- **Kết quả mong đợi.** Lỗi W5/W6 biến mất theo thiết kế, vì không còn khái niệm "chưa đủ phiếu".

### 4.6 Onboarding một CLB mới (đầu vào: logo, ảnh kit, vài video, quy định kit)
| Bước | Việc | Thời gian người |
|---|---|---|
| 1 | Nhập roster sponsor + bảng brand→slot từ quy định kit (dùng chung với doc 05) + roster sponsor đối thủ/giải → watchlist G5 | 30 phút |
| 2 | Chạy pass 1 trên 1–2 video đầu. Tự sinh gallery logo (det conf ≥ 0,8, tối đa 50 crop/brand) → người duyệt lưới ảnh, bỏ crop sai | 15–20 phút |
| 3 | Kit đối thủ: UI hiện 10–20 tracklet bất định nhất (entropy probe cao) → click "CLB/đối thủ/trọng tài". Probe cache theo (đối thủ, kit, mùa), nên trận sau gặp lại kit đó thì 0 click | 3–5 phút/kit mới |
| 4 | Kit CLB: 20–50 click torso từ video đầu. **Không** dùng ảnh render studio (AUROC 0,53) | 5–10 phút |
| 5 | Mask overlay: tự động từ ingest; người xác nhận 1 ảnh/kênh broadcast | 2 phút |
| 6 | Audit 300 detection ngẫu nhiên (§5) | ~45 phút/báo cáo |

Tổng onboarding khoảng **1–1,5 h** người cho CLB đầu tiên, rồi ~1 h/trận (chủ yếu là audit).

### 4.7 Chi phí compute trên MPS (2 fps, trận ~100 phút video ≈ 12.000 frame)
| Thành phần | s/frame | Ghi chú |
|---|---|---|
| yolo11x-seg + BoT-SORT | 0,244 | thay yolo11m (0,142) |
| yolo11x-pose (1 lần) | 0,202 | bỏ lần gọi trùng |
| SigLIP torso + vành vải + logo crop | ~0,03–0,06 | ước tính, ~3–6 crop/frame [chưa đo] |
| Depth-Anything-V2-S | ~0,01–0,02 | chỉ frame có ca ≥2 mask |
| **Tổng** | **~0,49–0,52** | ≈ 1,6–1,7 h/trận; hiện tại ≈ 0,47 + 0,20 pose trùng |

Phương án tiết kiệm: `yolo11m-seg` + `yolo11n-pose` (~0,25 s/frame) nếu E4 cho thấy chất lượng mask/pose đủ.

### 4.8 Phương án dự phòng
- **G2 không đạt** (gallery quá ít crop với brand hiếm): hạ xuống REVIEW thay vì loại, rồi bổ sung gallery qua audit.
- **G4 không đạt leak ≤2% trên trận held-out:** dùng probe 50 click. Phương án tiếp theo là contrastive self-train (Koshkina) trên tracklet wide-shot.
- **Mask hỏng trong ruck:** dùng SAM 2 prompt bằng keypoints, offline chỉ cho frame có ≥2 mask.

### 4.9 Effort & rủi ro
- **Effort** (ngày công): mask ownership 3; G1 consume ingest 1; G2 verifier + gallery tool 3; G4 vành vải + probe cache + UI click 4; G5 1; refactor pass 2 + bucket + báo cáo 2; eval E1–E6 3. **Tổng ~17.**
- **Rủi ro 1.** Probe chỉ kiểm trên cùng trận Castleford, nên kết quả cross-match chưa biết (E3).
- **Rủi ro 2.** Default-keep phụ thuộc vào detector closed-set. Nếu chuyển sang detector open-vocabulary (doc detection), prior thay đổi hoàn toàn, và G4 phải thành guard chính.
- **Rủi ro 3.** Board LED in sponsor Bradford tại Odsal: mask có thể cover logo board khi cầu thủ đứng trước. Cần đo (E5).

---

## 5. Kiểm chứng

| # | Thí nghiệm | Metric | Ngưỡng chấp nhận | Dữ liệu |
|---|---|---|---|---|
| E1 | Ablation trên Castleford (đã có label): 0 no-filter / 1 production / 2 +G3 / 3 +G4 / 4 +G1+G2 | Recall logo Bradford; logo ngoài kit lọt | Recall ≥ 97%; 4 negative bị chặn ≥ 3 | Có sẵn |
| E2 | **Audit held-out**: 300 detection ngẫu nhiên × 4 trận ngoài M01–M08 (Odsal sân nhà có board; đối thủ quần trắng/sponsor trùng; trọng tài đỏ; trận mưa bùn). Label: trên kit Bradford / không trên kit / sai brand | Contamination; recall | Contamination ≤ 2% (0 lỗi/300 → cận trên 95% ≈ 1%); recall ≥ 97% | ~1,5 h label |
| E3 | Leak cấp người cross-match: probe học từ click trận A, test trận B | % người đối thủ giữ | ≤ 2% | 100 tracklet/trận, ~30 phút |
| E4 | Chất lượng mask trong ruck/close-up: 100 crop/loại shot, label owner đúng bằng mắt | Owner accuracy theo shot | ≥ 98% close-up, ≥ 95% ruck | ~1 h |
| E5 | Board/overlay: frame có board/graphic (clip G + 1 trận Odsal) | Logo board/graphic bị gán KIT | 0 trên 50 ca | 30 phút |
| E6 | Tracking 2 fps vs 10 fps trên clip A/E | Tỉ lệ id switch; khác biệt quyết định G4 | Khác biệt recall < 1% (nếu không thì chạy tracking 5 fps) | Không cần label mới |

**Công bố** kèm mỗi báo cáo: số detection audit, số lỗi, và cận trên 95% (quy tắc 3/n).

---

## 6. Lộ trình (3 tháng)
| Tuần | Việc | Phụ thuộc |
|---|---|---|
| 1 | Đổi chính sách: default-keep (G0) + bỏ pose trùng. Đo lại E1 | — |
| 1–2 | G3 mask ownership + E4 | — |
| 2–3 | G1 tiêu thụ overlay/replay mask | Doc ingest (overlay mask, shot_id) |
| 3–4 | G2 brand verifier + gallery tool | Doc detection (crop, class map) |
| 4–6 | G4 vành vải + probe cache + UI click; E3, E6 | — |
| 6 | G5 watchlist; bucket NON_KIT/REVIEW vào báo cáo | Doc valuation (định giá replay/NON_KIT) |
| 7–8 | E2 audit 4 trận held-out; tinh chỉnh τ | Doc evaluation (09) dùng chung protocol audit |
| 9–12 | Onboarding thử 1 CLB khác (chỉ ảnh kit + 1 video) để đo thời gian người thật | — |

---

## 7. Tài liệu tham khảo
- [PR] Somers V. et al. *SoccerNet Game State Reconstruction: End-to-End Athlete Tracking and Identification on a Minimap.* CVPRW 2024. https://arxiv.org/abs/2404.11335
- [PRE] *From Broadcast to Minimap: Achieving State-of-the-Art SoccerNet Game State Reconstruction.* 2025. https://arxiv.org/abs/2504.06357
- [PR] Mansourian A. M., Somers V., De Vleeschouwer C., Kasaei S. *Multi-task Learning for Joint Re-identification, Team Affiliation, and Role Classification for Sports Visual Tracking (PRTReID).* MMSports 2023. https://arxiv.org/abs/2401.09942 — [CODE] https://github.com/VlSomers/Prtreid
- [PR] Koshkina M., Pidaparthy H., Elder J. H. *Contrastive Learning for Sports Video: Unsupervised Player Classification.* CVPRW 2021. https://arxiv.org/abs/2104.10068
- [V] Roboflow. *How to Detect, Track, and Identify Basketball Players with Computer Vision* (SigLIP + UMAP + KMeans). https://blog.roboflow.com/identify-basketball-players/
- [PRE] Tschannen M. et al. *SigLIP 2.* 2025. https://arxiv.org/abs/2502.14786
- [PR] Oquab M. et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024. https://arxiv.org/abs/2304.07193
- [PRE] Balaji B. et al. *Jersey Number Recognition using Keyframe Identification from Low-Resolution Broadcast Videos.* 2023. https://arxiv.org/abs/2309.06285
- [PRE] *Domain-Guided Masked Autoencoders for Unique Player Identification.* 2024. https://arxiv.org/abs/2403.11328
- [PRE] Lin, Ogawa. Jersey number recognition with orientation-guided weight refinement. 2024. https://arxiv.org/abs/2406.01033
- [PR] Ravi N. et al. *SAM 2: Segment Anything in Images and Videos.* ICLR 2025. https://arxiv.org/abs/2408.00714 — [CODE] https://github.com/facebookresearch/sam2
- [PR] Cheng B. et al. *Masked-attention Mask Transformer for Universal Image Segmentation (Mask2Former).* CVPR 2022. https://arxiv.org/abs/2112.01527
- [PR] Zhang S.-H. et al. *Pose2Seg: Detection Free Human Instance Segmentation (OCHuman).* CVPR 2019. https://arxiv.org/abs/1803.10683
- [PR] Yang L. et al. *Depth Anything V2.* NeurIPS 2024. https://arxiv.org/abs/2406.09414 — [CODE] https://github.com/DepthAnything/Depth-Anything-V2 (Small: Apache-2.0; Base/Large: CC-BY-NC-4.0)
- [PR] Lee H., Park J. *InstaOrder* dataset. https://arxiv.org/abs/2111.14562 ; Musacchio P., Lee H., Park J. *Holistic Order Prediction in Natural Scenes (InstaFormer).* NeurIPS 2025. https://arxiv.org/abs/2510.01704
- [PR] Maglo A., Orcesi A., Pham Q.-C. *Efficient tracking of team sport players with few game-specific annotations* (R7 rugby dataset). CVsports 2022. https://arxiv.org/abs/2204.04049
- [PRE] Souček T., Lokoč J. *TransNet V2: An effective deep network architecture for fast shot transition detection.* 2020. https://arxiv.org/abs/2008.04838
- [PRE] Bastan M. et al. *Large Scale Open-Set Deep Logo Detection.* https://arxiv.org/abs/1911.07440
- [PRE] *Scalable Logo Recognition using Proxies.* 2018. https://arxiv.org/abs/1811.08009
- [PRE] Hubenthal, Kumar. *Image-text multimodal pre-training for open-set logo recognition.* 2023. https://arxiv.org/abs/2309.10206
- [PR] Wang J. et al. *LogoDet-3K: A Large-Scale Image Dataset for Logo Detection.* https://arxiv.org/abs/2008.05359
- [V] Ultralytics YOLO11 (detect/seg/pose), AGPL-3.0. https://docs.ultralytics.com
- [IND] Đo trong dự án: `bradford_bulls_deliverables/artifacts/team_filter_eval/` (Castleford, 1.574 logo); `scratchpad/verify/{sim,window,a3}.py`; `scratchpad/zones/{measure,analyse,timing2}.py` (2.624 logo × 7 clip, timing MPS).

---

## 8. Đã làm và đo lại (2026-11-28)

Nhánh `feat/temporal-timeline`. Script: `bradford_bulls_research/notes/2026-11-28-doc04-team-measurements/`. Dữ liệu: `bradford_bulls_data/results/doc04_team_2026-11-28/`. Clip A, D, E, G, H như doc 01–03 (5 × 26 s, kit home, 2 đài; G có thể trùng trận train, 02b L9). §8 đã qua một vòng review độc lập; số dưới đây là bản sau khi sửa.

### 8.1 Trạng thái từng điểm yếu

| # | Trạng thái | Ở đâu |
|---|---|---|
| W1 Mặc định-bỏ | **Đã đo lại, chưa đổi** (§8.5). Production do `backend/.env` của người dùng quyết (`TEAM_KEEP_UNKNOWN=false`); code mặc định `team_keep_unknown=True`, `team_keep_unassigned=False` | 04b T1a, T1b |
| W2 HSV home bỏ trắng | Chưa sửa. Thấy thêm: cả 28 detection bị xếp "đối thủ" trên 5 clip đều là áo Bradford (§8.5), tức nhánh "other" cũng sai. Đó là 28 detection trong 10 frame, chỉ vài cầu thủ | 04b T3 |
| W3 Smallest-bbox | Chưa sửa (cần model seg) | 04b T4 |
| W4 Track mixed | Chưa sửa | 04b T5 |
| W5 Reset ở cú cắt | **Một phần:** reset theo shot cut TransNetV2 của doc 01 (C4) thay luật histogram. Phần mất giây đầu shot chỉ hết khi đổi W1 | 04b T1a |
| W6 Close-up | Phụ thuộc W1, W3 | 04b T1a, T4 |
| W7 Đồ hoạ / nhầm brand | **Phần lớn đồ hoạ xong** qua mask của doc 01 (badge St Helens → Top Notch bị tag `graphic`, kể cả detection team filter đã bỏ). Nhầm brand và board LED còn | 02b L1, 04b T7 |
| W8 BoT-SORT ở 2 fps | Chưa đo (E6) | 04b T6 |
| W9 Auto-bootstrap | Chưa sửa. Thêm một lỗi cùng chỗ, đã sửa (§8.2) | 04b T8 |
| W10 Pose chạy 2 lần | **Xong** (§8.4) | — |
| W11 Kiểm chứng vòng tròn | **Một phần:** kết quả ghi lý do giữ/bỏ (§8.3); spot-check (§8.5). Audit có nhãn vẫn cần | 04b T2 |
| W12 *(mới)* Model người dùng chung giữa các video; lỗi team filter không được báo | **Xong** (§8.2). Cùng lỗi ở backend YOLO cũ còn tiềm ẩn | 04b T12 |

### 8.2 Bug: model người dùng chung giữa các video (mới, đã sửa)

- **Cơ chế (không phụ thuộc clip):**
  - ultralytics 8.3.40 gắn callback tracking vào **object** model ở lần `.track()` đầu tiên (`engine/model.py` → `register_tracker`). Từ đó mọi `.predict()` trên object đó cũng chạy tracker.
  - `registry.get_person_model()` được cache và dùng chung cho tracking (`TeamTracker`) lẫn detect thường: `bootstrap._collect_crops`, và `refbuild.extract_for_labeling` của route dựng mẫu màu áo tay.
  - Backend chạy mọi job tuần tự trong **cùng một process** (`jobs/inprocess.py`, mặc định 1 worker). Vì vậy từ job thứ hai, bootstrap chạy qua BoT-SORT còn trạng thái của video trước. `TeamTracker.__init__` có reset tracker, nhưng chạy **sau** bootstrap.
- **Hậu quả:**
  - Độ phân giải khác video trước (clip A 1280×720, G 1920×1080): GMC (bù chuyển động camera) crash (`cv2.error … prevPyr … size`). Orchestrator bắt exception rồi chạy job **không có team filter**. Trước đây kết quả không có khối `teamFilter`, chỉ có một dòng log.
  - Cùng độ phân giải: box người của bootstrap bị cắt còn box đang được track (và thay bằng box Kalman). Hệ quả "mẫu màu áo dựng sai" là suy luận, chưa đo [SL].
- **Tái hiện** [ĐO-DA, `team_dump.py`]: chạy 5 clip trong một process thì crash ở clip G, clip thứ tư.
- **Sửa:**
  1. `registry.get_person_detector()`: một instance riêng của cùng model, chỉ detect, không bao giờ `.track()`. `bootstrap` và `refbuild` dùng instance này, mọi lời gọi đều bọc trong `PERSON_DETECTOR_LOCK`, vì một job và route `/teamrefs/extract` có thể chạy cùng lúc.
  2. **Không còn tắt lặng lẽ:** khi team filter được bật mà hỏng vì bất kỳ lý do gì, kết quả có `teamFilter = {enabled: false, error: …}` và dashboard hiện "Target-team filter failed".
  - Test: `tests/test_team_filter_state.py` (bootstrap và refbuild không gọi instance tracking; hai instance là hai object khác nhau); `tests/test_api.py::test_failed_team_filter_is_reported_not_silent`. Các test chỉ kiểm cách nối dây, không chạy ultralytics thật.
- **Kiểm sau khi sửa:** chạy lại 5 clip trong một process, cả 5 qua. Số theo chính sách production khớp các lần chạy orchestrator một clip mỗi process (E 19,0 s; G 13,0 s; H 36,5 s; doc 03 §8.3).
- **Giả định còn lại:**
  - `WORKER_CONCURRENCY=1`. Nếu nhiều worker, hai job sẽ dùng chung instance tracking.
  - Backend logo YOLO cũ có cùng lỗi (`infer` gọi `.track()`, preview gọi `.predict()` trên cùng object). Lỗi tiềm ẩn vì mặc định là RF-DETR (04b T12).
- **Analysis cũ:** DB trên Mac có 47/47 analysis có khối `teamFilter`, tức chưa thấy ca crash. Ca "cùng độ phân giải", và mẫu màu áo dựng tay qua UI sau một job trong cùng process, không phát hiện được qua DB. Máy Windows chưa kiểm (04b T9).

### 8.3 Kết quả ghi lý do giữ/bỏ

- Mỗi `Detection` có `team_state`:
  - `target` / `other`: nhãn của người chứa logo;
  - `unknown`: người đó chưa đủ phiếu;
  - `unassigned`: không box người nào chứa logo.
- `result.teamFilter` có thêm `policy` (`keepUnknown`, `keepUnassigned`) và `byState` (số giữ / bỏ theo từng lý do). `types.ts` đã cập nhật. Chữ trên badge dashboard đổi từ "on opponents / refs / boards" thành "not attributed to the target team", vì đo được rằng phần bị bỏ phần lớn là logo Bradford.
- **Vì sao tổng quát:** phần `unknown + unassigned` cho biết, ở **mỗi trận mới**, bao nhiêu số liệu dựa vào chính sách chứ không dựa vào bằng chứng đội. Đây là chỉ số rủi ro không cần nhãn. Trên 5 clip: 393/1 088 detection live (36 %) [ĐO-DA].

### 8.4 Pose chỉ chạy một lần mỗi frame (W10)

- `TeamTracker` giữ kết quả pose thô cùng **chính object frame**. `PoseEstimator.infer(frame, result=…)` dùng lại kết quả đó khi model, imgsz và conf giống nhau (mặc định đều là 960 / 0,35). Nếu cấu hình làm hai bên lệch nhau, log một warning và chạy pose như cũ.
- **Đo** [ĐO-DA, `team_dump.py`]:
  - Kết quả dùng lại so với chạy lần hai: **trùng khớp 256/256 frame**.
  - Lần pose thứ hai tốn 0,08–0,105 s/frame với model pose đang cấu hình. Cho một trận 100 phút ở 2 fps, đó là **tối đa** khoảng 16–21 phút [SL, nhân tuyến tính]: chỉ tiết kiệm được ở frame có người được track (ở 5 clip này: 256/260 frame).
- Test: `tests/test_team_filter_state.py`.

### 8.5 Chính sách "mặc định giữ" (G0) — đo lại, chưa đổi

**Trên nhãn tay Castleford** [ĐO-DA, `team_filter_eval/evaluate.py` chạy lại trên bản sao; 10 fps, detector cũ; logo có chủ đã gán nhãn: 1 070 Bradford, 12 "đối thủ/trọng tài"]:

| Chính sách | Logo Bradford giữ | Logo có chủ "đối thủ" vẫn giữ |
|---|---|---|
| Production (HSV, bỏ khi chưa chắc) | 74,3 % | 0/12 |
| Giữ khi chưa chắc | 100 % | 6/12 |

Nhãn chủ là nhãn của **track người**. Kiểm bằng mắt ở §2 W3 cho thấy 10/12 logo "của đối thủ/trọng tài" thực ra là logo quần Bradford bị gán nhầm chủ. Toàn trận có 4/1 574 logo (0,25 %) thật sự nằm ngoài áo Bradford [ĐO-DA, §2 W1].

**Trên 5 clip, model và pipeline hiện tại** [ĐO-DA, `team_dump.py` + `team_policies.py`; 2 fps, **một pha**; exposure production với floor 0,02; mask đồ hoạ bật]:

| Chính sách (trạng thái được giữ) | A | D | E | G | H | Tổng |
|---|---|---|---|---|---|---|
| prod: `target` | 0 | 0 | 19,0 | 13,0 | 36,5 | **68,5 s** |
| T1a: + `unknown` | 7,5 | 0 | 24,5 (+29 %) | 45,5 (+250 %) | 38,5 (+5 %) | **116,0 s** |
| T1a + T1b: + `unassigned` | 7,5 | 0 | 24,5 | 45,5 | 38,5 | 116,0 s |
| không filter | 8,0 | 0 | 24,5 | 45,5 | 38,5 | 116,5 s |

- **Detection live theo trạng thái** (trên / dưới `visibility_floor`):
  - `target` 173 / 494;
  - `unknown` 122 / 247;
  - `unassigned` 0 / 24 (lớn nhất 0,019);
  - `other` 2 / 26.
- Vì cả 24 ca `unassigned` đều dưới floor, giữ `unassigned` (T1b) **không có lợi ích đo được**. Rủi ro của nó (board LED, khán đài, đồ hoạ mask không bắt) thì chưa đo. Bỏ `other` chỉ bớt 0,5 s, từ đúng 2 ca trên floor.
- **Kiểm bằng mắt** [ĐO-DA, `sheets/*.jpg`, nhãn `sheet_labels.json`; một người, không mù; chỉ xét "logo có nằm trên áo Bradford không", không xét đúng brand]:

| Mẫu | Trên áo Bradford | Trên áo đối thủ / trọng tài | Không đọc được |
|---|---|---|---|
| 30 ca ngẫu nhiên mà T1a/T1b thêm vào | 25 | 0 | 5 |
| 30 ca `unknown` **trên floor** (phần tạo ra giây), mỗi track logo một ca, trong 78 track | 30 | 0 | 0 |
| Toàn bộ 28 ca `other` (10 frame: H 6, E 2, A 2) | 28 | 0 | 0 |

  - Cận trên Wilson 95 % cho tỉ lệ ca đối thủ trong phần tạo ra giây: 11,4 % (0/30). Mẫu không độc lập hoàn toàn: "mỗi track logo một ca" không phải mỗi cầu thủ một ca (ô 1 và 2 là cùng một logo trên cùng người), và mẫu nghiêng về G (20/30, phần lớn từ một hai cảnh ăn mừng; G có thể trùng trận train).
  - Ba mẫu có 4 detection trùng nhau, nên tổng là 79 detection khác nhau trên 83 ô.
  - Reviewer độc lập đã xem lại các ảnh và đồng ý với nhãn.
- **Cơ chế tổng quát:**
  - Detector closed-set chỉ có 17 class sponsor Bradford. Logo đối thủ chỉ lọt vào khi detector nhầm, nên tỉ lệ logo nằm ngoài áo Bradford vốn đã thấp (0,25 % ở Castleford).
  - Ngược lại, filter mặc định-bỏ mất giây **theo cấu trúc**: close-up, đám đông và đầu mỗi shot thiếu bằng chứng đội, mà phần lớn exposure nằm đúng ở những chỗ đó.
  - Mức mất phụ thuộc thành phần shot của từng trận: trên 5 clip từ +5 % (H) đến +250 % (G). Nó không phải một hằng số.
- **Điều kiện chưa phủ (CLAUDE.md §7):**
  - Mới có kit home. Bradford mặc áo khách hay áo tối thì detector (train toàn áo home, doc 02) có thể bắn nhầm lên áo đối thủ trắng; chưa đo (04b T10).
  - Chưa xét sponsor dùng chung với đối thủ hay với giải (G5), trọng tài có sponsor, board LED (E5).
  - Chỉ một pha lấy mẫu: E (+5,5 s) và H (+2 s) gần mức lượng tử 0,5 s.
  - Mọi số giây phụ thuộc floor 0,02 hiện tại. Doc 06/07 đổi floor thì phần `unassigned` / `other` dưới floor sẽ bắt đầu được tính.
  - Chưa có trận đầy đủ.
- **Khuyến nghị:**
  - T1a: bỏ `TEAM_KEEP_UNKNOWN=false` khỏi `.env`. Được dữ liệu ủng hộ.
  - Kèm theo: theo dõi `byState` mỗi trận và audit ngẫu nhiên. Trận áo khách audit bắt buộc cho tới khi có T10.
  - **T1b** (`keep_unassigned`): chờ E5 / ownership bằng mask.
  - Báo cáo đã gửi theo chính sách cũ sẽ không so được với báo cáo mới.
- **Quyết định (2026-11-28):** người dùng giữ chính sách hiện tại cho tới khi đo được trận Bradford mặc áo khách (04b T10); sau đó mới xét T1a.

### 8.6 Chưa làm

Danh sách, lý do và điều kiện xong: [04b-team-backlog.md](04b-team-backlog.md).
