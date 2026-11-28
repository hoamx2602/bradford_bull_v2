# 02. Logo detection & tổng quát hoá sang CLB/áo/nhà tài trợ mới — đánh giá & giải pháp

> **Trạng thái 2026-11-28.** Đã làm phần vệ sinh cấu hình + truy vết model (§4.2 mục 1) và đo lại ngưỡng (§4.2 mục 2) trên nhánh `feat/logo-detection-hygiene`; kết quả ở §8. **Ngưỡng giữ 0.20** vì độ nhạy thấp: trên 5 clip ngắn (130 s), nâng lên 0.35 đổi số báo cáo 0 % khi có team filter, −1 % khi không. Chưa đo trên full match. Phần còn lại (verifier, calibration, vote theo person track, tiling, onboarding…) cần nhãn hoặc dữ liệu chưa có trên Mac; xem [02b](02b-logo-backlog.md).

> **Tóm tắt.**
> - **Điểm yếu lớn nhất.** Detector là closed-set: RF-DETR Small @896 chỉ biết 16 class, tất cả đều là áo trắng sân nhà của Bradford. Nó không có cơ chế nói "không phải logo nào tôi biết". Mọi vật giống logo đều bị ép vào một brand. Ví dụ đo được:
>   - Huy hiệu St Helens trên scoreboard bị gọi là Top Notch: **22/44 (50%)** detection Top Notch ở clip G.
>   - KLG bị đọc thành CCH với conf 0.90.
>   - Ngưỡng production 0.20 thả vào dải conf [0.20, 0.35), nơi **chỉ 9% là đúng**.
>   - Confidence không được calibrate (ECE ≈ 0.15) nhưng vẫn được nhân thẳng vào VQS.
> - **Áo khác, nhà tài trợ mới, CLB mới đều cần label lại thủ công.** Floor Tonic (nhà tài trợ ngực áo sân khách) có 0 nhãn.
> - **Giải pháp chọn.** Giữ RF-DETR closed-set fine-tune theo từng CLB làm detector chính, vì đã thắng YOLO26 16 điểm mAP50 trong cùng giao thức. Thêm ba thứ:
>   1. **Verifier embedding**: SigLIP so với gallery crop broadcast. Đo được AUROC 1.00 khi tách scoreboard khỏi Top Notch thật.
>   2. **Calibration** isotonic trên match validation.
>   3. **Quy trình onboarding CLB mới bán tự động**: localizer class-agnostic → gom cụm crop → người đặt tên cụm → sửa box → fine-tune.
> - **Kỳ vọng**: khoảng 6–8 giờ công người cho mỗi CLB/bộ áo thay vì vài tuần. FP overlay/scoreboard gần bằng 0. VQS dùng xác suất đúng thay cho score thô.
> - **Chi phí**: khoảng 25–30 ngày công trong 3 tháng. Train trên Colab GPU (~2.5 h/lần). Inference verifier trên MPS thêm khoảng 10–20 ms/crop (ước lượng, chưa benchmark).
> - **Open-vocabulary zero-shot (OWLv2, YOLOE) không dùng được làm detector.** Đo được: muốn đạt recall 0.92 thì OWLv2 phải sinh 80 box/frame. Chúng chỉ đáng dùng làm *máy đề xuất* khi auto-label.

Quy ước bằng chứng:
- **[ĐO-DA]**: đã đo trong dự án (dissertation v16/v17, memory).
- **[ĐO-RV]**: đo mới trong review này, ngày 2026-11-22. Script nằm ở scratchpad `s02/`, chi tiết ở §5.0.
- **[SL]**: suy luận, chưa đo.

---

## 1. Công đoạn này làm gì (code hiện tại)

**Luồng chạy.** `orchestrator.py:120` gọi `LogoDetector.infer(frame, t)` cho mỗi frame lấy mẫu 2 fps. Backend được chọn theo `settings.logo_backend` (`detect_track.py:244-250`).

| Thành phần | Code | Tham số production |
|---|---|---|
| Backend RF-DETR | `detect_track.py:190-241` | `.env`: `LOGO_BACKEND=rfdetr`, `RFDETR_MODEL_PATH=bradford_bulls_data/models/runs/rfdetr_matchsplit_r896/checkpoint_best_ema.pth`, `RFDETR_VARIANT=auto` → Small @896 |
| Ngưỡng RF-DETR | `config.py:159` `rfdetr_conf = 0.20`; truyền vào ở `detect_track.py:215` | 0.20 (dòng `RFDETR_CONF` trong `.env` đang comment) |
| Tracker RF-DETR | `_IoUTracker` (`detect_track.py:45-112`) | `iou_thr = 0.2`, `max_age = 3` frame. Brand được majority-vote theo track (`:90-91`) |
| Backend YOLO (dự phòng) | `detect_track.py:115-187` | `imgsz = 1280`, `conf = 0.25`, `iou = 0.5`, ByteTrack (`config.py:174-177`) |
| Chọn weights YOLO | `config.py:20-31` | Tự lấy `best.pt` **mới nhất theo mtime** trong `bradford_bulls_data/models/logo_detection_runs/*` |
| Tên class RF-DETR | `registry.py:113-119`, đọc từ `training_config.json` | 17 id: id 0 = placeholder `Auto-Label-White`, còn lại 16 brand `*_home` |
| Dùng confidence | `visibility.py:35,49` | `VQS = size × position × conf × OBB(=1.0)`. `f_clarity = det.conf` |

**Checkpoint chính** (`bradford_bulls_data/models/runs/rfdetr_matchsplit_r896/training_config.json`):
- Encoder `dinov2_windowed_small`, resolution 896, 60 epoch, có early stopping.
- Augmentation: HFlip, Rotate ±15°, brightness ±0.15, gamma, Blur 3, MotionBlur 3–9 (p = 0.2), CoarseDropout 5% (p = 0.3).
- Dataset `auto_label_white_matchsplit`: 584 ảnh, 1,903 box, chia theo trận [ĐO-DA, dissertation v16 Table 3].

| Split | Nhóm trận | Ảnh | Box |
|---|---|---|---|
| Train | M_HUD_ALT, M_HUD_R18, M_LEE_R20, M_LEI, M_STH_R16, M_WAK_A, M_WAR_R22, M_YOR, **unknown (280 ảnh)** | 460 | 1,611 |
| Val | M_LEE_H, M_WAK_H, M_WAR_A | 63 | 127 |
| Test | M_CAS, M_HFC, M_HKR | 61 | 165 |

**Số liệu đã có** [ĐO-DA, dissertation v16 §5.2–5.5, `bradford_bulls_research/dissertation/v16_data/eval_dump.json`]:
- **RF-DETR Small**:
  - mAP50 0.933 (0.917 khi chỉ tính các class có n ≥ 5), mAP75 0.917, mAP50:95 0.747.
  - mAP_small 0.604, mAP_medium 0.784.
  - Best F1 0.898 tại conf 0.35 (P 0.912 / R 0.885).
- **YOLO26 trên cùng split, cùng 896, cùng scorer**:
  - n: 0.551; s: 0.772; m: 0.747 mAP50.
  - mAP75: 0.485 / 0.673 / 0.618.
- **Theo điều kiện quay**:
  - Recall: close-up 0.897, medium 0.909, **wide 0.500** (chỉ 6 box).
  - Recall theo cạnh √area: < 30 px là 0.667 (n = 6); 80–120 px là 0.762 (n = 21). Dải 80–120 px chủ yếu là logo ngực bị nếp vải/xoay/che.
- **Leakage đã lượng hoá**: trên trận quen, mAP50 = 0.998 / F1 = 0.988; trên trận lạ, 0.933 / 0.898.

**AP50 theo class** (RF-DETR / YOLO26-m; n = số box test):

| Class | n | RF-DETR | YOLO26-m |
|---|---|---|---|
| aon | 18 | 0.984 | 0.866 |
| asc_group | 11 | 0.941 | 0.917 |
| atm | 6 | **0.832** | 0.804 |
| bartercard | 5 | 0.886 | 0.736 |
| ellgren | 7 | 0.947 | 0.818 |
| em_workwear | 6 | 0.857 (AP75 0.661) | 0.847 |
| klg | 31 | 0.947 | 0.941 |
| mcp | 27 | 0.891 | 0.865 |
| paints_lacquers | 18 | 0.941 | 0.910 |
| romantica | 13 | 0.927 | 0.964 |
| top_notch | 16 | 0.935 | 0.905 |
| fairway / mna_cladding / mna_support / chadlaw | 3 / 2 / 1 / 1 | 0.92 / 1.0 / 1.0 / 1.0 | không có ý nghĩa thống kê |
| cch | **0** | không đo được | — |
| floor_tonic (ngực áo khách) | **không có class** | — | — |

---

## 2. Điểm yếu

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới EMV/exposure | Độ chắc |
|---|---|---|---|---|
| W1 | Closed-set không có lớp "từ chối". Overlay, huy hiệu, logo đối thủ bị ép thành brand Bradford | Clip G: 22/44 Top Notch ≥ 0.20 là huy hiệu STH trên scoreboard. mcp → ATM 0.90. Chadlaw trên ngực Castleford. FP audit: 3/14 là lỗi model thật | Thổi phồng đúng brand đắt nhất (Top Notch, ngực áo). Scoreboard tĩnh nên có thể cộng hàng chục giây mỗi trận | ĐO-DA + ĐO-RV |
| W2 | Nhầm brand với conf cao ở class hiếm | KLG → cch 0.90; mcp → cch 0.75/0.81; ATM → em_workwear 0.79; ATM → mna_cladding 0.64 (xem tay 48 crop class hiếm). Class cch chỉ có 8 box train, chadlaw 13 | Chuyển giây từ brand này sang brand khác. Brand nhỏ bị thổi phồng tương đối | ĐO-RV (định tính) |
| W3 | Confidence không calibrate nhưng nằm trong VQS. Ngưỡng 0.20 nằm ở dải gần như toàn FP | Dải [0.20, 0.35) có 23 dự đoán, 2 TP (9%). Dải ≥ 0.75 có 103 dự đoán, 102 TP. ECE ≈ 0.15. Hạ từ 0.35 xuống 0.20 được thêm 2 TP nhưng thêm 21 FP | VQS của cùng một logo đúng dao động 2× theo conf. FP ở 0.2–0.35 vẫn được tính | ĐO-RV (tính từ sweep đã đo) |
| W4 | Domain hẹp: một CLB, một bộ áo trắng, một mùa | 0 ảnh áo đen sân khách. Không có class Floor Tonic. Không đo được cch. Test chỉ có 3 trận, 165 box, 6 box wide | Báo cáo trận sân khách sai hoặc thiếu nhà tài trợ ngực áo. Không thể bán cho CLB khác | ĐO-DA |
| W5 | Thu thập/onboarding hoàn toàn thủ công (Roboflow, một người label) | 584 ảnh. 304 ảnh pre-label rồi sửa tay. 8/14 FP thực ra là GT bị sót, 4/19 FN là GT sai → nhiễu nhãn khoảng 7% | Mỗi CLB mới tốn vài tuần. Metric bị nhiễu khoảng ±3 điểm | ĐO-DA |
| W6 | Rủi ro leakage còn mở | 280/460 ảnh train (61%) thuộc nhóm "unknown/OLD" chưa xác định trận. Clip F (Leeds) và G (St Helens) được gọi là "held-out" theo danh sách M01–M08, nhưng train có M_LEE_R20 và M_STH_R16 | Có thể đang báo cáo độ chính xác lạc quan trên chính các clip dùng để chứng minh | SL (chưa kiểm chứng) |
| W7 | Wide shot / logo nhỏ | Recall wide 0.500. mAP_small 0.604 so với medium 0.784 | Exposure toàn trận bị đếm thiếu một cách hệ thống ở pha wide, mà đó là phần lớn thời lượng broadcast | ĐO-DA |
| W8 | Tracking 2 fps bằng IoU gần như vô hiệu | Ở conf 0.20, 70–84% track chỉ dài 1 frame (F 0.84, G 0.70, H 0.75; độ dài trung bình 1.2–1.5). Clip H là một camera liên tục mà vẫn vậy | Majority-vote brand (`detect_track.py:90`) gần như không chạy. Đếm "lần xuất hiện" bị vỡ | ĐO-RV |
| W9 | Config trôi, dễ chạy nhầm model | Backend YOLO tự chọn `logo_yolo26m_v2_full-2` (train split rò rỉ, imgsz 1280 trong khi matchsplit dùng 896). Đây là kiến trúc tiền-release chỉ chạy trên 8.3.40. `detector_backend` (health) và `logo_backend` (pipeline) là hai cờ khác nhau (`config.py:124` vs `:136`). `BRAND_DISPLAY` viết "romatica" trong khi model ra "romantica" (`config.py:314`). `optimize_for_inference` không tồn tại trong rfdetr 1.11.2 nên bị bỏ qua (`registry.py:120-123`) | Kết quả không tái lập được nếu ai đó đổi env | ĐO-RV (đọc code + log) |
| W10 | Motion blur, nếp vải, che khuất chưa được đo riêng | Dissertation v17: occlusion chỉ có ví dụ định tính. Blur chỉ có trong augmentation | Không biết detector hỏng ở đâu. Không ước lượng được sai số | ĐO-DA |

### W1 — Không có lớp từ chối (open-set failure)
- **Nguyên nhân gốc.** Loss của DETR (sigmoid focal, `ia_bce_loss`) chỉ học "logo Bradford" so với "nền". Tập train không có negative khó: huy hiệu đối thủ, đồ hoạ broadcast, LED board, áo đối thủ có sponsor. Ở inference, một hình tròn trắng-đỏ có chữ (huy hiệu STH) vẫn kích hoạt query Top Notch.
- **Cách hỏng.** Scoreboard là overlay tĩnh nên lặp ở mọi frame. Trong clip G, box (284–381, 931–1016) xuất hiện ở 22 frame lấy mẫu, conf 0.20–0.77 [ĐO-RV, `s02/tn_G.jpg`]. Team filter không cứu được vì 18/22 box nằm trong person box (memory: team-filter-base-rate). Dissertation v17 Fig. 9D cũng ghi nhận "hai logo áo đối thủ bị dự đoán là Top Notch".
- **Hệ quả.** Lỗi này tỉ lệ với thời lượng scoreboard, tức gần cả trận. Đây là lỗi lớn nhất về giá trị tiền, vì Top Notch là vị trí ngực áo.

### W2 — Nhầm brand ở class hiếm
- **Nguyên nhân.** Số box train lệch nặng: klg 279 so với cch 8, chadlaw 13. Logo nhỏ trên tay áo/quần/cổ áo chỉ còn vài token patch-16 ở 896.
- **Bằng chứng định tính.** Trên clip F/G/H [ĐO-RV, `s02/rare.jpg`]:
  - Ba dự đoán "cch" thực ra là KLG/MCP (0.75–0.90).
  - "em_workwear 0.79" và "mna_cladding 0.64" nằm trên logo ATM ở vai áo.
  - Một số "cch" là Cedar Court Hotels. Nếu CCH = Cedar Court thì đúng, cần xác nhận roster.
- **Hệ quả.** Mức nhầm này đủ làm brand nhỏ có exposure ảo cao gấp nhiều lần exposure thật.

### W3 — Calibration và ngưỡng
**Precision theo dải conf.** Tính từ sweep test 61 ảnh (`eval_dump.json`, ghép theo hiệu cộng dồn) [ĐO-RV]:

| conf | n | TP | precision |
|---|---|---|---|
| [0.05, 0.20) | 193 | 10 | 0.05 |
| **[0.20, 0.35)** | **23** | **2** | **0.09** |
| [0.35, 0.60) | 27 | 19 | 0.70 |
| [0.60, 0.75) | 30 | 25 | 0.83 |
| [0.75, 0.95) | 103 | 102 | 0.99 |

- **Phân tích.**
  - Score là thứ hạng tốt (AP cao) nhưng không phải xác suất. Ở dưới thì quá tự tin (conf 0.3, đúng 9%). Ở trên thì thiếu tự tin (conf 0.8, đúng 99%). ECE trên các dự đoán ≥ 0.20 là 0.156.
  - 8/14 FP ở ngưỡng 0.35 là GT bị sót (audit `figure_09_false_positive_audit.json`). Vậy precision thật ở dải cao còn cao hơn nữa.
- **Hệ quả cho VQS.**
  - `visibility.py:35` nhân conf như "clarity". Cùng một logo KLG thật, conf 0.45 và 0.90 cho VQS lệch 2×, dù cả hai chắc chắn là KLG.
  - Một FP ở conf 0.25 vẫn đóng góp 0.25.
  - Ngưỡng production 0.20 (`config.py:159`) được chọn "để tăng recall" nhưng thực tế mua 2 TP với giá 21 FP trên tập test.

### W4/W5 — Domain hẹp và chi phí label
- **Phạm vi dữ liệu.** Mọi ảnh là áo trắng (`dataset_dump.json`). Áo khách đen đảo màu toàn bộ logo và thay Top Notch bằng Floor Tonic (dissertation §5.5). Model không có cách từ chối, nên áo đen sẽ ra box tự tin nhưng sai.
- **Cách thêm một áo/CLB hiện nay.** Label tay khoảng 500 ảnh, mục tiêu ≥ 300–500 instance/class (`docs/08-annotation-training.md`).
- **Phát hiện quan trọng của dissertation** [ĐO-DA, Fig. 8]: số box/class *không* tương quan với AP (Spearman −0.27, p = 0.33). Thêm *trận* có ích hơn thêm *frame*. Điều này định hướng thiết kế onboarding: lấy ít frame nhưng từ nhiều trận và nhiều góc quay.

### W6 — Leakage chưa đóng
- Split theo trận là đúng, và đã đo được khoảng 6.5 điểm leakage.
- **Hai lỗ còn mở:**
  1. Nhóm "unknown/OLD" chiếm 61% train nhưng không rõ là trận nào. Nếu nó là cùng fixture với M_CAS (Castleford), test bị nhiễm. Dataset gốc nằm ở `D:\bradford_bull_v2\datasets\…` (Windows), không có trên Mac. Review này không kiểm chứng được.
  2. Báo cáo "held-out" cho clip F/G chỉ loại M01–M08 theo danh sách CSV. Nhưng split matchsplit có 15 nhóm, trong đó M_LEE_R20 và M_STH_R16 nằm trong train. Clip G (Bradford v St Helens, home, áo trắng) có thể chính là M_STH_R16.
- **Việc cần làm.** Đối chiếu thumbnail như `bradford_bulls_deliverables/artifacts/clip_search/provenance.py` giữa frame dataset và nguồn YouTube.

### W7 — Logo nhỏ / wide shot
- **Hình học.** Median logo là 70 × 48 px trên frame 1080p. Ở 896 còn khoảng 33 px. Logo tay áo/quần trong wide shot chỉ 10–20 px, tức là 1 token patch-16.
- **Lỗi kiểu im lặng.** Precision wide = 1.00, recall = 0.50: detector "im lặng" chứ không bịa. Vì vậy thiếu hụt có hệ thống, không phải ngẫu nhiên.
- **Chưa thử.** Tiling/SAHI và 1280 chưa được thử cho RF-DETR. Thí nghiệm resolution của dissertation chỉ đổi resolution lúc inference trên checkpoint cố định, và có lợi ích giảm dần sau 768.

### W8 — Tracker
- **Nguyên nhân.** Ở 2 fps, một logo trên cầu thủ chạy dịch chuyển nhiều hơn chiều rộng của chính nó giữa hai frame, nên IoU ≥ 0.2 hiếm khi thoả.
- **Đo được** [ĐO-RV]: mô phỏng đúng `_IoUTracker` trên detection ≥ 0.20 của F/G/H cho 70–84% track dài 1 frame.
- **Hệ quả.** Lớp "vote brand theo track" (bảo vệ chống lật klg↔mcp) gần như không hoạt động. Số "appearance" trong báo cáo khách hàng là artefact của tracker.

### W9 — Vệ sinh config
Các chi tiết đã liệt kê trong bảng. Rủi ro lớn nhất: ai đó chạy `LOGO_BACKEND=yolo` sẽ lặng lẽ nhận model train trên split rò rỉ, kiến trúc YOLO26 tiền-release, và chỉ chạy trên ultralytics 8.3.40.

---

## 3. SOTA — các hướng hiện có

### 3.1 Open-vocabulary / open-set detector

| Model | Ý tưởng | Số liệu công bố | Licence / chạy trên Mac | Phù hợp? |
|---|---|---|---|---|
| **OWLv2** (Minderer et al., NeurIPS 2023) | ViT CLIP + head detection, self-train OWL-ST trên 1B+ ảnh web. Có text query và image-guided query | LVIS rare AP 31.2 → 44.6 (L/14) | Apache-2.0, chạy được trên HF transformers (CPU ~4.5 s/frame với 2 tile) | **Không làm detector.** Chỉ làm proposal cho auto-label (xem đo bên dưới) |
| **YOLO-World** (CVPR 2024) / **YOLOE** (ICCV 2025) | YOLO + text embedding, có visual prompt (SAVPE) và prompt-free (LRPC) | YOLOE-v8-S hơn YOLO-Worldv2-S 3.5 AP trên LVIS. YOLOE-v8-L hơn T-Rex2 3.3 APr (visual prompt) | AGPL-3.0 (Ultralytics). Weights `yoloe-11{s,l}-seg.pt` có sẵn trong repo, cần ultralytics ≥ 8.3.9x (env `bradford_bulls` 8.4.33) | Đo được recall thấp, xem bên dưới. Không dùng |
| **Grounding DINO 1.5 Pro/Edge**, 1.6 | DINO + grounding, train 20M+ ảnh | 1.5 Pro: COCO zero-shot 54.3 AP, LVIS-minival 55.7 | **Chỉ qua API trả phí**, không có weights. 1.6 chỉ có công bố vendor [V] (chưa xác minh) | Không: phụ thuộc cloud, không fine-tune được, dữ liệu trận phải gửi ra ngoài |
| **T-Rex2** / **DINO-X** (IDEA) | Text và visual prompt cộng hưởng. DINO-X có universal object prompt | DINO-X Pro: COCO zero-shot 56.0, LVIS-minival 59.8 | API (thương mại) | Ứng viên *ứng dụng* cho visual-prompt auto-label. Chi phí API, không chạy offline |
| **SAM 3** (ICLR 2026) | Promptable Concept Segmentation: noun phrase hoặc exemplar box → mọi instance + track video | LVIS zero-shot mask AP 48.8 (so với 38.5 trước đó) | Weights mở. **Licence riêng của Meta: cần kiểm tra trước khi dùng thương mại** [chưa xác minh]. Nặng cho MPS | Tốt để *khoanh mask/box và lan truyền theo video* sau khi người click exemplar. Không giải bài brand-ID (concept ≠ instance) |
| **Florence-2** (CVPR 2024) | Seq2seq đa nhiệm, có OD/OCR/grounding | — | MIT, nhỏ (0.23B/0.77B) | Hữu ích cho **OCR** text-logo (MCP, KLG, Top Notch đều là chữ). Không phải detector logo chính |
| **LLMDet** (CVPR 2025) | Grounding DINO + LLM caption supervision | LVIS minival 44.5–52.4 (Swin-T → L) | Code mở (licence chưa xác minh) | Mạnh trên khái niệm chung. Logo hiếm/mảnh trên vải không phải thế mạnh. Thấp ưu tiên |

**Đo zero-shot trên chính footage này** [ĐO-RV, `s02/zeroshot_*.json`]:
- **Cách đo.** Pseudo-GT là box RF-DETR có conf ≥ 0.5 (đã bỏ scoreboard), tức logo "dễ" và đã được xác nhận bằng mắt. Match ở IoU ≥ 0.3, không xét brand.
- **Kết quả:**

| Model | Cấu hình | thr | Recall | Box/frame |
|---|---|---|---|---|
| OWLv2-base-ensemble | 4 prompt ("logo", "sponsor logo", "printed logo on shirt", "brand text"), 2 tile 1080 × 1080, 36 frame, 167 GT | 0.05 | 0.916 | 80.4 |
| | | 0.10 | 0.701 | 24.8 |
| | | 0.20 | 0.132 | 4.3 |
| YOLOE-11L-seg | visual prompt từ 1 frame clip H (21 box, class "logo"), test trên F+G, 32 frame, 103 GT | 0.05 | 0.650 | 36.2 |
| | | 0.20 | 0.369 | 9.5 |

- **Kết luận.** Ngay trên logo dễ, zero-shot chỉ đạt recall cao khi đổi lấy precision khoảng 2%. Logo khó (nhỏ/blur) còn tệ hơn. Đối chiếu: RF-DETR fine-tune có R 0.885 / P 0.912. Zero-shot chỉ đáng làm **máy sinh đề xuất ở recall cao**, kèm lọc bằng verifier hoặc người.
- **Ghi chú môi trường.** Text-prompt YOLOE tự cài `clip` + `ftfy` vào base conda (ultralytics AutoUpdate). Review đã gỡ lại hai gói đó. Nếu dùng YOLOE text-prompt, phải đặt `YOLO_AUTOINSTALL=False` và cài trong env riêng.

### 3.2 Few-shot logo detection / logo retrieval
- **Fehérvári & Appalaraju, "Scalable Logo Recognition using Proxies"** (WACV 2019).
  - Kiến trúc: detector class-agnostic "logo-ness" + recognizer kNN, embedding học bằng proxy-triplet.
  - Kết quả: PL2K 2,000 logo, recall 97%, mAP 0.6. FlickrLogos-32 mAP 0.565 không cần fine-tune.
  - **Đây chính là kiến trúc 2 tầng mà `autolabel.md` đề xuất.** Bằng chứng ngoài cho thấy nó scale được về số brand, nhưng mAP thấp hơn nhiều so với closed-set fine-tune.
- **Bastan et al., "Large Scale Open-Set Deep Logo Detection"** (arXiv 1911.07440): open-set với 12.1k class, dùng ảnh tham chiếu mỗi brand. **QMUL-OpenLogo** (Su, Zhu, Gong, arXiv 1807.01964): giao thức open logo detection. **LogoDet-3K** (arXiv 2008.05359; ACM TOMM 2022): 3,000 class, khoảng 194k object.
  - Dùng được làm **pre-train cho localizer class-agnostic "logo"**. Rủi ro: ảnh sản phẩm/web khác xa logo in trên vải broadcast. Licence dataset: phần lớn chỉ cho nghiên cứu (chưa xác minh từng cái).
  - FoodLogoDet-1500, "LogoSSL", "OpenLogoDet": không tìm được nguồn đủ tin cậy trong review này, nên **không trích dẫn**.
- **PP-ShiTu** (Baidu, arXiv 2111.00775): mainbody detector nhẹ (PP-PicoDet) → embedding ArcMargin (PP-LCNet) → vector search. Đây là mẫu "detect-then-retrieve" production. Thêm class = thêm vector. Paddle không hợp stack PyTorch/MPS. Lấy **ý tưởng**, không lấy code.
- **Đo trên footage này: generic embedding có thay được classifier không?** [ĐO-RV, `s02/verify_results.json`]. Dùng 1,050 detection ≥ 0.20 trên F/G/H; nhãn = brand RF-DETR (pseudo-truth); scoreboard đánh nhãn riêng.

| Encoder | 15-way top-1, gallery = file logo chính thức (one-shot) | 15-way top-1, kNN leave-one-clip-out trên crop broadcast | Tách scoreboard vs Top Notch thật (AUROC): gallery file logo | Tách scoreboard vs Top Notch thật (AUROC): gallery crop broadcast |
|---|---|---|---|---|
| SigLIP-base/16-224 | 0.326 | 0.592 | **0.998** | **1.000** (giữ 100% Top Notch thật khi loại 100% scoreboard) |
| DINOv2 ViT-S/14 | 0.117 | 0.630 | 0.036 (đảo ngược) | 0.955 |

- **Kết luận đo:**
  1. Embedding tổng quát chưa fine-tune **không** nhận dạng được 15 brand từ crop broadcast nhỏ/blur. Từ file logo sạch: 12–33%. Từ crop thật: khoảng 60%.
     - Vậy "thêm brand = thêm một vector, không train lại" (`autolabel.md` §4.4) **không đúng với domain này** nếu không có metric learning trên crop thật.
  2. Ngược lại, bài **xác minh nhị phân** "crop này có thật là brand X mà detector nói không" thì SigLIP làm rất tốt, kể cả gallery chỉ là file logo.
  3. Thiết kế đúng: **detector closed-set quyết định brand, embedding chỉ làm gate xác minh.** Brand mới phải đi qua fine-tune.
- **Caveat.** Pseudo-truth lấy từ detector. Chỉ có 22 crop scoreboard, đều từ một clip.

### 3.3 Detect-then-verify với gallery embedding (DINOv2 / SigLIP 2)
- **Nền tảng.** DINOv2 (arXiv 2304.07193). SigLIP 2 (arXiv 2502.14786): cải thiện localization và dense feature, có biến thể NaFlex giữ aspect ratio. Hợp với crop logo dài-dẹt như "TOPNOTCH" hay "Bartercard".
- **Hướng dùng.**
  - Gallery = 30–100 crop broadcast đã duyệt mỗi brand, cộng file logo (render trắng/đen, blur).
  - Thêm gallery **negative**: scoreboard, huy hiệu đối thủ, overlay BullsTV, sponsor đối thủ (Chadlaw-lookalike).
  - Quyết định: `s_pos = max sim(crop, gallery_brand)`, `s_neg = max sim(crop, negatives)`. Giữ detection nếu `s_pos − s_neg > τ_b` với τ theo brand, chọn trên match validation.
- **Fine-tune nhẹ.** Cho bài brand-ID: ArcFace/proxy loss trên khoảng 2–5k crop đã có (Fehérvári 2019), lấy SigLIP-B làm backbone. Chi phí khoảng 1–2 h trên MPS [SL].

### 3.4 Dữ liệu tổng hợp
- **Su, Zhu, Gong, WACV 2017** (arXiv 1612.09322): Synthetic Context Logo (dán logo vào ngữ cảnh). TopLogo-10 là logo trên quần áo. Poster báo cáo 41.8 vs 28.5 mAP (nguồn thứ cấp, chưa đối chiếu bảng).
- **Copy-paste trên áo.** Biến thể nên dùng: dán file logo lên **vùng torso thật** của frame broadcast. Vùng torso lấy từ pose (`pose.py`) hoặc mask SAM. Áp TPS warp theo lưới nếp vải, chuyển shading (nhân với luminance high-pass của vải gốc), motion blur theo optical flow, JPEG re-encode. Chi phí thấp, kiểm soát nhãn tuyệt đối.
- **Diffusion augmentation.** InstaGen (arXiv 2402.05937, CVPR 2024): +1.2–5.2 AP khi thiếu dữ liệu. Gen2Det (arXiv 2312.04566): +2.13 box AP trên LVIS. Nhưng `autolabel.md` §8.1 đã chỉ ra đúng vấn đề: generative tự do **làm méo glyph logo**. Chỉ dùng inpainting *nền/người* quanh logo đã dán, không sinh logo.
- **Render kit 3D → broadcast.** Đã đo trong dự án: render studio **không chuyển** sang broadcast cho probe SigLIP (AUROC 0.49–0.66) và render đã lỗi thời (Betfred/Chadwick so với Bartercard). Bậc 4 (BlenderProc) ưu tiên thấp trong 3 tháng.
- **Bài học từ dissertation.** Đa dạng trận quan trọng hơn số frame. Synthetic chỉ nên lấp *class hiếm* (tay áo/quần/cổ) và *áo mới*, không thay frame thật.

### 3.5 Auto-label bằng foundation model
- **PoC `auto_label/` trên main chỉ còn `__pycache__`.** Mã nguồn đầy đủ nằm ở nhánh `origin/feat/sam3-autolabel-eval`: `owlv2_autolabel.py`, `sam3_exemplar_autolabel.py`, `stage0_error_analysis.py`, `recognizer.py`, `synth_copypaste.py`… Không tìm thấy kết quả số nào được commit. README ghi "chưa kiểm thử với weights SAM 3 thật".
- **Nhận xét.** Đáng chú ý: tên dataset cuối cùng là `auto_label_white_matchsplit`, và 304/584 ảnh được pre-label. Pipeline auto-label đã đóng góp *thực tế*, nhưng không được đo riêng.
- **Vai trò SAM 3 hợp lý:**
  1. Người click 1 box exemplar mỗi brand trên 1 frame → SAM 3 lan truyền theo **video** trong shot. Shot tracking ở 25–30 fps, không phải 2 fps.
  2. Siết box. Tạo mask cho OBB/visible-area (phục vụ VQS).
- **Không** dùng SAM 3 để quyết định brand.
- **Chi phí.** Mô hình khoảng 0.85B tham số (chưa xác minh); nên chạy trên Colab GPU.

### 3.6 Active learning
- **PPAL** (Yang et al., CVPR 2024, arXiv 2211.11612): uncertainty hiệu chỉnh theo độ khó từng class, cộng đa dạng theo instance. Không đổi kiến trúc detector.
- **Áp vào dự án, tín hiệu chọn frame rẻ hơn:**
  1. conf ∈ [0.2, 0.6];
  2. verifier bất đồng với detector;
  3. brand lật trong cùng person-track;
  4. frame wide có cầu thủ Bradford nhưng 0 detection;
  5. shot chưa có trong tập (DINOv2-cluster, đã có trong dissertation).

### 3.7 Small object và motion blur
- **SAHI** (Akyon et al., ICIP 2022, arXiv 2202.06934): cắt tile lúc inference giúp +5–7 AP trên VisDrone/xView; tile cả lúc fine-tune giúp +12–14 AP.
  - Với 1080p, 2 tile 1080 × 1080 @896 tăng độ phân giải hiệu dụng khoảng 1.2×.
  - 3 × 2 tile 640 → 896 tăng khoảng 2.3× nhưng tốn chi phí gấp 6.
  - Chỉ nên kích hoạt khi frame là **wide** (chiều cao person box trung vị < 150 px; có sẵn từ teamid).
- **OBB.** ExposureEngine (arXiv 2510.04739, 2025): bóng đá Thuỵ Điển, 1,103 frame, 670 logo, OBB. mAP50 0.859, P 0.96, R 0.87. Đây là công trình gần nhất với dự án. Họ dùng OBB để đo diện tích thật, tức là `OBB_PENALTY` đang = 1.0 ở `visibility.py:19`.
- **Motion blur.** Repo đã có `bradford_bulls_research/notes/Motion-blur.MD` và 3 nhánh `tier1/burst-selection`, `tier2/single-image-deblur` (NAFNet), `tier3/optical-flow-fusion` (RAFT). Không thấy số đo hợp nhất.
  - Khuyến nghị rẻ nhất: **chọn frame sắc nhất trong cửa sổ ±2 frame quanh mỗi mốc 2 fps** (tier1). Variance-of-Laplacian trên vùng torso tốn khoảng 1 ms.
  - Deblur bằng mạng chỉ khi đo được lợi ích.
- **Calibration detector.** Küppers et al. (CVPRW 2020, arXiv 2004.13546): calibrate đa biến theo conf + vị trí + kích thước box, metric D-ECE. Rất khớp vì độ tin cậy ở đây phụ thuộc kích thước logo.

---

## 4. Giải pháp đề xuất

### 4.1 Kiến trúc mục tiêu ("closed-set + guard + onboarding")

```
frame (2 fps, chọn frame sắc nhất ±2)
  └─► RF-DETR Small @896, fine-tune theo CLB/bộ áo        [giữ, đã thắng YOLO26]
        ├─ tile 2×1 khi frame wide (SAHI-style)            [mới, tuỳ chọn]
        ▼
  candidates conf ≥ 0.15
        ▼
  Guard 1  overlay/static mask (box tĩnh ≥ N frame, vùng scoreboard)   (chung với stage 4)
  Guard 2  Brand verifier: SigLIP(2)-B crop embedding
           s_pos(brand) − s_neg(negatives) > τ_brand   (gallery mỗi CLB)
  Guard 3  Calibrator: isotonic p(đúng | conf, size_bin, verifier_margin)
        ▼
  Detection{brand, p_correct, box}  →  logo ↦ person track (teamid BoT-SORT) + kit slot
        ▼
  majority vote brand theo (person_track, slot), thay cho _IoUTracker
        ▼
  VQS dùng p_correct làm trọng số tồn tại; "clarity" tách riêng (size/blur đo được)
```

**Vì sao không chuyển sang open-vocabulary hay retrieval thuần:**
- Đo được: OWLv2 và YOLOE có precision quá thấp. Embedding tổng quát chỉ nhận đúng brand 33–63%.
- Closed-set fine-tune đạt 0.93 mAP50 với chỉ 460 ảnh.
- Cách tối ưu: giữ thứ đang mạnh, và **biến chi phí fine-tune theo CLB thành vài giờ** bằng auto-label. Open-set chỉ đảm nhận việc *đề xuất* và *từ chối*.

### 4.2 Các thay đổi cụ thể (theo thứ tự ROI)

1. **Vệ sinh và khoá cấu hình** (0.5 ngày)
   - Bỏ auto-pick mtime (`config.py:20-41`). Bắt buộc `MODEL_PATH`/`RFDETR_MODEL_PATH`; nếu thiếu `training_config.json` thì dừng với lỗi.
   - Gộp `detector_backend` vào `logo_backend`.
   - Sửa `romatica` → `romantica`.
   - Ghi `model_sha`, `threshold`, `class_map` vào mỗi analysis.
2. **Ngưỡng.** Không hạ xuống 0.20 nếu chưa có verifier. Đặt 0.35 khi không có verifier. Khi có verifier: candidate ≥ 0.15, verifier quyết định.
3. **Brand verifier** (3–4 ngày)
   - Gallery: crop broadcast ≥ 0.75 conf từ các trận train (khoảng 50/brand); cộng file logo `registry/super_league/clubs/bradford_bulls/logos/` (render trắng/đen/blur); cộng negative bank (scoreboard 5–10 crop/đối thủ, overlay BullsTV, huy hiệu, sponsor đối thủ).
   - Encoder: SigLIP-base (đã cache, đo AUROC 1.0 ở trên); thử SigLIP2-B/16.
   - τ theo brand, chọn trên match val để giữ ≥ 99% TP.
   - Chi phí: chỉ crop nhỏ nên ước lượng khoảng 10–20 ms/crop trên MPS (chưa benchmark).
4. **Calibration** (1 ngày)
   - Isotonic regression trên match validation, feature (conf, √area bin, verifier margin). Báo D-ECE (Küppers 2020).
   - Thay `det.conf` ở `visibility.py:35` bằng `p_correct`. Thống nhất với stage VQS: nên dùng p_correct như *xác suất tồn tại* (kỳ vọng exposure), không như "clarity".
5. **Gắn logo vào person track** (2 ngày, phụ thuộc stage 4)
   - Thay `_IoUTracker` bằng track id của BoT-SORT person + slot kit (`bodyzones.py`).
   - Vote brand theo (track, slot). Tự động sửa lật klg↔mcp và nhầm cch.
6. **Wide-shot tiling** (2 ngày): kích hoạt có điều kiện. Đo lại recall wide trên tập test mở rộng ≥ 50 box wide.
7. **Quy trình onboarding** (§4.3), làm thử trên **áo khách Bradford + Floor Tonic** trước. Đây vừa là nhu cầu thật vừa là "CLB mới" giả lập.
8. **Copy-paste synthetic cho class hiếm và brand mới** (3 ngày). Ablation có/không trên trận held-out.

### 4.3 Quy trình "New club onboarding" (mục tiêu ≤ 8 giờ công người)

**Đầu vào:**
- File logo (vector/PNG, mọi biến thể màu).
- Ảnh kit trước/sau cho home/away/third.
- Kit regulations (vị trí sponsor theo slot; cũng là roster prior).
- **≥ 4 video**: tối thiểu 3 trận cho train/val và **1 trận giữ kín cho nghiệm thu**. Mỗi bộ áo cần ít nhất 2 trận.
- Kinh nghiệm dissertation: nhiều trận quan trọng hơn nhiều frame.

| Bước | Tự động / người | Việc | Thời gian người | Compute |
|---|---|---|---|---|
| 0 | Người | Nhập roster: brand ↔ file logo ↔ slot (từ kit regs), đánh dấu trận nghiệm thu | 0.5 h | — |
| 1 | Tự động | Shot detection + chọn frame đại diện theo cụm DINOv2 (đã có trong dissertation): khoảng 600 frame từ 3 trận, cân close/medium/wide, chọn frame sắc nhất | — | khoảng 30 phút MPS |
| 2 | Tự động | **Đề xuất box class-agnostic** = hợp của: (a) RF-DETR đa-CLB ở chế độ "logo" (mọi class gộp, conf ≥ 0.1); (b) OWLv2 "logo" thr 0.08; (c) SAM 3 exemplar từ 1 click/brand, lan truyền trong shot. Lọc bằng vùng torso/quần từ pose (`pose.py`) | — | khoảng 1–2 h (OWLv2 CPU khoảng 4.5 s/frame; SAM 3 trên Colab) |
| 3 | Tự động | Embed mọi crop đề xuất bằng SigLIP. Gán brand sơ bộ = NN tới file logo + crop đã duyệt. Gom cụm (HDBSCAN) | — | vài phút |
| 4 | **Người** | **Duyệt theo cụm** trong lưới thumbnail: đặt tên cụm, tách/gộp, loại cụm rác (overlay, đối thủ, số áo). Khoảng 1 click/20–50 crop, khoảng 3–5k crop | 2–3 h | — |
| 5 | **Người** | Sửa box trên khoảng 150 frame khó (low conf, wide, class hiếm), dùng Roboflow Label Assist hoặc CVAT | 1.5–2 h | — |
| 6 | Tự động | Copy-paste synthetic (TPS + shading) cho brand < 50 instance, lên khoảng 150 instance/brand | — | 20 phút |
| 7 | Tự động | Fine-tune RF-DETR Small @896 khởi tạo từ checkpoint Bradford (DINOv2 backbone + decoder; head class khởi tạo lại), cosine LR, early stopping | — | khoảng 2.5 h Colab GPU (đã đo cho 460 ảnh); MPS chưa đo, ước lượng 10–20 h |
| 8 | Tự động | Gallery verifier (crop đã duyệt + negative bank của trận), τ_brand, isotonic calibrator trên match val | — | 10 phút |
| 9 | **Người** | **Nghiệm thu**: label 60 frame của trận giữ kín (40 close/medium, 20 wide; khoảng 150 box). Tool tính mAP/recall/wrong-brand/FP-overlay | 1.5 h | 5 phút |
| | | **Tổng** | **khoảng 6–8 h** | |

**Kỳ vọng độ chính xác** [SL, ngoại suy từ Bradford, cần đo ở §5]:

| Đối tượng | Kỳ vọng sau onboarding đầu |
|---|---|
| Sponsor chính ngực/lưng, ≥ 50 instance | mAP50 0.85–0.92; recall close/medium ≥ 0.85 |
| Sponsor tay áo/quần/cổ | AP50 0.6–0.8 |
| Wide shot | recall 0.4–0.6 không tile; +0.1–0.2 nếu tile (SAHI) — chưa đo |
| Precision sau verifier | ≥ 0.95 |
| Wrong-brand | ≤ 2% |

**Lý do kỳ vọng thấp hơn Bradford.** Khoảng 300 frame được duyệt so với 584; nhãn qua cụm có nhiễu.

**Cải thiện theo thời gian.** Mỗi trận mới, active learning lấy 30 frame (khoảng 30 phút người).

**Phương án dự phòng:**
- (a) Nếu bước 2 recall thấp với áo tối màu hoặc logo trên nền hoạ tiết: tăng click exemplar SAM 3 (5/brand) và label tay thêm 100 frame (+2 h).
- (b) Nếu không có GPU: train YOLO26-s trên 8.4.x (mAP50 0.772 trên Bradford) làm bản tạm. Hoặc RF-DETR Nano trên MPS qua đêm.
- (c) Nếu verifier giữ < 99% TP ở một brand: tắt verifier cho brand đó và dùng ngưỡng 0.45.

### 4.4 Chi phí compute trên MPS

| Thành phần | Chi phí | Nguồn số |
|---|---|---|
| RF-DETR Small @896 | khoảng 0.17 s/frame (warm); review này đo 0.67–0.94 s/frame (lạnh, gồm I/O + tracker) | memory / ĐO-RV |
| Verifier | khoảng 5–15 crop/frame × 10–20 ms → +0.1–0.3 s/frame | SL |
| Tiling wide | +1 lượt detector cho khoảng 30–50% frame | SL |
| **Tổng** | khoảng 2× detector hiện tại. Vẫn nhỏ hơn team filter (0.47 s/frame) | |

### 4.5 Effort và rủi ro

**Effort** (khoảng 25–30 ngày công):

| Hạng mục | Ngày công |
|---|---|
| Hạng mục 1–4 | 6 |
| Tracking theo person track | 2 |
| Tiling | 2 |
| Tooling onboarding (cụm + lưới duyệt + nghiệm thu) | 5 |
| Pilot áo khách | 4 |
| Pilot CLB thứ 2 | 4 |
| Synthetic + ablation | 3 |
| Đánh giá cuối | 3 |

**Rủi ro:**
1. Licence SAM 3 và AGPL của YOLOE nếu thương mại hoá. Mặc định dùng OWLv2 (Apache) + RF-DETR (Apache).
2. Dữ liệu gốc nằm trên máy Windows. Phải đồng bộ về Mac trước tuần 1.
3. Verifier overfit vào negative của một trận. Cần negative từ ≥ 3 đối thủ.
4. Brand dùng chung giữa hai CLB (cùng nhà tài trợ, xem team-filter v3 "shared-sponsor watchlist"). Verifier không phân biệt được sở hữu, việc đó là của stage 4.

---

## 5. Kiểm chứng

### 5.0 Thí nghiệm đã chạy trong review (tái lập được)
Thư mục: `/private/tmp/claude-501/-Users-hoamai-Bradford-bradford-bulls-v2-copy-v3/37dfaba5-b52e-4cd0-aa2e-a4243fffc364/scratchpad/s02/`.

| Script | Env | Việc |
|---|---|---|
| `run_rfdetr.py` | `bradford_bulls_rfdetr` | RF-DETR production trên F/G/H, 2 fps, 154 frame, conf ≥ 0.05 → `out/dets.json` |
| `verify_exp.py` | `bradford_bulls_rfdetr` | SigLIP/DINOv2: E1 gallery file logo, E2 leave-one-clip-out → `verify_results.json` |
| `zeroshot_exp.py owlv2` | `bradford_bulls_rfdetr` | → `zeroshot_owlv2.json` |
| `yoloe_vp.py` | `bradford_bulls`, ultralytics 8.4.33, `YOLO_AUTOINSTALL=False` | Không đụng pin 8.3.40 |

- **Calibration**: tính lại từ `bradford_bulls_research/dissertation/v16_data/eval_dump.json`.
- **Track fragmentation**: mô phỏng `_IoUTracker` trên `dets.json`.

### 5.1 Bộ đánh giá cần dựng

| Bộ | Nội dung | Label người |
|---|---|---|
| T-home | Tái dựng test 3 trận (61 ảnh/165 box) trên Mac. Audit lại 8 GT bị sót + 4 GT sai. Bổ sung ≥ 40 box wide từ cùng 3 trận | 2 h |
| T-away | 1 trận áo đen, 60 frame | 1.5 h |
| T-new | 1 trận của CLB pilot, giữ kín, 60 frame | 1.5 h |
| T-neg | 300 frame có scoreboard, overlay, LED, replay, áo đối thủ có sponsor. Không có logo Bradford hợp lệ, hoặc có nhưng đã label | 1 h (chỉ đánh dấu) |
| T-cond | Gắn cờ blur (3 mức), che khuất (3 mức), nếp vải (có/không) cho các box của T-home + T-new. Để đo W10 lần đầu | 1 h |

**Kiểm tra leakage (W6)**: so thumbnail frame dataset với video nguồn (như `provenance.py`) để xác định nhóm "unknown" và nguồn của clip F/G. Khoảng 0.5 ngày.

### 5.2 Metric và ngưỡng nghiệm thu

| Metric | Định nghĩa | Ngưỡng chấp nhận |
|---|---|---|
| mAP50 / mAP75 | per-class, báo kèm support. Mean có n ≥ 5 | T-home: không giảm > 1 điểm so với 0.917. T-new: ≥ 0.85 |
| Recall theo khoảng cách | close / medium / wide | close/med ≥ 0.85. Wide: báo cáo; mục tiêu ≥ 0.65 khi có tiling |
| Wrong-brand rate | TP vị trí nhưng sai brand / tổng TP vị trí | ≤ 2% |
| FP overlay / 10 phút | trên T-neg | ≤ 1 (hiện tại: khoảng 22 trên 26 s trong clip G) |
| Recall giữ lại qua verifier | TP qua gate / TP trước gate | ≥ 99% |
| D-ECE | sau isotonic, trên match test | ≤ 0.05 (hiện khoảng 0.15) |
| Giờ công onboarding | đo bằng đồng hồ trên 2 pilot | ≤ 8 h / bộ áo |
| Sai số exposure | giây theo brand so với đếm tay native fps (phối hợp stage 6) | ≤ 15% cho brand chính |

**Ablation bắt buộc:**
- (verifier on/off) × (ngưỡng 0.20 / 0.35)
- tiling on/off
- synthetic on/off
- vote IoU-track vs person-track

Mỗi ablation chạy trên T-new và T-away, báo cáo kèm khoảng tin cậy bootstrap theo *frame*. Chỉ có 1–3 trận, nên không giả vờ có nhiều mẫu độc lập.

---

## 6. Lộ trình 3 tháng

| Tuần | Việc | Phụ thuộc |
|---|---|---|
| 1 | Đồng bộ dataset về Mac. Kiểm tra leakage (W6). Vệ sinh config (W9). Ngưỡng 0.35. Dựng T-home + T-neg | — |
| 2 | Verifier SigLIP + negative bank. Calibrator isotonic. Đưa `p_correct` vào schema Detection | Stage 3 (VQS) quyết định cách dùng p_correct |
| 3 | Overlay/static mask (dùng chung với stage 4 guard 1). Báo FP overlay trên T-neg | Stage 4 |
| 4–5 | **Pilot onboarding #1: áo khách Bradford + Floor Tonic** theo §4.3, đo giờ công. Dựng T-away | Video trận áo đen (M03/M04/M06 đã có) |
| 6 | Vote theo person-track + slot thay `_IoUTracker` | Stage 4 (BoT-SORT), stage 5 (slot) |
| 7 | Wide-shot tiling có điều kiện. Chọn frame sắc nhất (tier1). Dựng T-cond, đo blur/che/nếp lần đầu | — |
| 8–9 | **Pilot onboarding #2: một CLB đối thủ** (vd Castleford hoặc St Helens; footage đã có sẵn trong video Bradford, chỉ cần thêm 1–2 trận sân nhà của họ). Đây là bằng chứng tổng quát hoá thật | Tuần 4–5 |
| 10 | Copy-paste synthetic cho class hiếm. Active learning 1 vòng | — |
| 11 | Đánh giá cuối trên T-home/T-away/T-new/T-neg/T-cond. Bảng ablation | Stage 6 (sai số exposure) |
| 12 | Viết tài liệu quy trình onboarding + model card (domain hỗ trợ, ngưỡng, giới hạn) | — |

**Không làm trong 3 tháng:**
- Chuyển sang detector open-vocabulary làm chính.
- Mô phỏng 3D kit.
- Retrain YOLO26 trên 8.4.x, trừ khi cần bản dự phòng không có GPU.

---

## 7. Tài liệu tham khảo

**Open-vocabulary / open-set detection**
- [PR] Minderer, Gritsenko, Houlsby. *Scaling Open-Vocabulary Object Detection* (OWLv2). NeurIPS 2023. https://arxiv.org/abs/2306.09683
- [PR] Wang et al. *YOLOE: Real-Time Seeing Anything*. ICCV 2025. https://arxiv.org/abs/2503.07465
- [PR] Cheng et al. *YOLO-World: Real-Time Open-Vocabulary Object Detection*. CVPR 2024. https://arxiv.org/abs/2401.17270 (không tra lại trong review này)
- [PRE] Ren et al. *Grounding DINO 1.5: Advance the "Edge" of Open-Set Object Detection*. https://arxiv.org/abs/2405.10300
- [PRE] Jiang et al. *T-Rex2: Towards Generic Object Detection via Text-Visual Prompt Synergy*. https://arxiv.org/abs/2403.14610
- [PRE] IDEA Research. *DINO-X: A Unified Vision Model for Open-World Object Detection and Understanding*. https://arxiv.org/abs/2411.14347
- [V] DINO-X API. https://github.com/IDEA-Research/DINO-X-API
- [V] Grounding DINO 1.6: chỉ có thông báo vendor/API, chưa xác minh số liệu.
- [PR] Meta SAM 3 team. *SAM 3: Segment Anything with Concepts*. ICLR 2026. https://arxiv.org/abs/2511.16719
- [PR] Xiao et al. *Florence-2*. CVPR 2024. https://arxiv.org/abs/2311.06242 (không tra lại trong review này)
- [PR] Fu et al. *LLMDet: Learning Strong Open-Vocabulary Object Detectors under the Supervision of Large Language Models*. CVPR 2025. https://arxiv.org/abs/2501.18954

**Detector chính, logo detection và tracking**
- [PR] Robinson et al. *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*. ICLR 2026. https://arxiv.org/abs/2511.09554
- [CODE] RF-DETR. https://github.com/roboflow/rf-detr (Apache-2.0)
- [PR] Fehérvári, Appalaraju. *Scalable Logo Recognition using Proxies*. WACV 2019. https://arxiv.org/abs/1811.08009
- [PRE] Bastan et al. *Large Scale Open-Set Deep Logo Detection*. https://arxiv.org/abs/1911.07440
- [PRE] Su, Zhu, Gong. *Open Logo Detection Challenge* (QMUL-OpenLogo). https://arxiv.org/abs/1807.01964
- [PR] Wang et al. *LogoDet-3K: A Large-Scale Image Dataset for Logo Detection*. ACM TOMM 2022. https://arxiv.org/abs/2008.05359
- [PRE] Wei et al. *PP-ShiTu: A Practical Lightweight Image Recognition System*. https://arxiv.org/abs/2111.00775
- [PRE] *ExposureEngine: Oriented Logo Detection and Sponsor Visibility Analytics in Sports Broadcasts*. 2025. https://arxiv.org/abs/2510.04739
- [PR] Zhang et al. *ByteTrack*. ECCV 2022 (trích qua dissertation).

**Embedding cho verifier**
- [PR] Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*. TMLR 2024. https://arxiv.org/abs/2304.07193
- [PRE] Tschannen et al. *SigLIP 2*. https://arxiv.org/abs/2502.14786

**Dữ liệu tổng hợp**
- [PR] Su, Zhu, Gong. *Deep Learning Logo Detection with Data Expansion by Synthesising Context*. WACV 2017. https://arxiv.org/abs/1612.09322
- [PR] Feng et al. *InstaGen: Enhancing Object Detection by Training on Synthetic Dataset*. CVPR 2024. https://arxiv.org/abs/2402.05937
- [PRE] Suri et al. *Gen2Det*. https://arxiv.org/abs/2312.04566

**Small object, active learning, calibration**
- [PR] Akyon, Altinuc, Temizel. *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection* (SAHI). ICIP 2022. https://arxiv.org/abs/2202.06934
- [CODE] SAHI. https://github.com/obss/sahi
- [PR] Yang, Huang, Crowley. *Plug and Play Active Learning for Object Detection*. CVPR 2024. https://arxiv.org/abs/2211.11612
- [PR] Küppers et al. *Multivariate Confidence Calibration for Object Detection*. CVPRW 2020. https://arxiv.org/abs/2004.13546

**Tài liệu nội bộ**
- [IND] `bradford_bulls_research/dissertation/LogoLens_MSc_Dissertation_v16.md` / `v17.md`; `bradford_bulls_research/dissertation/v16_data/*.json`; `bradford_bulls_research/dissertation/v17_data/figure_09_*_audit.json`.
- [IND] `bradford_bulls_data/models/runs/rfdetr_matchsplit_r896/training_config.json`.
- [IND] Nhánh `origin/feat/sam3-autolabel-eval`: `autolabel.md`, `auto_label/*.py`.
- [IND] `bradford_bulls_research/notes/Motion-blur.MD`.

Ghi chú: các bài liên quan khác (FoodLogoDet-1500, "LogoSSL", "OpenLogoDet") không tìm được nguồn xác minh trong review này, nên không trích dẫn.

---

## 8. Đã làm và đo lại (2026-11-28)

Nhánh `feat/logo-detection-hygiene` (tách từ `feat/ingest-sampling-structure`). Script: `bradford_bulls_research/notes/2026-11-28-doc02-logo-measurements/`. Dữ liệu: `bradford_bulls_data/results/doc02_logo_2026-11-28/`. Clip: A, D, E, G, H của doc 01 (130 s, ngoài M01–M08, coi là held-out; **G có thể trùng trận train M_STH_R16**, chưa kiểm được, 02b L9). Detector `rfdetr_matchsplit_r896`. §8 đã qua một vòng review độc lập; số dưới đây là bản sau khi sửa theo review.

### 8.1 Vệ sinh cấu hình và truy vết model (W9) — đã làm

| Việc | Trước | Sau |
|---|---|---|
| Backend mặc định | `logo_backend="yolo"`, `rfdetr_variant="large"`. `.env.example` ghi `LOGO_BACKEND=yolo`, `RFDETR_CONF=0.10`, `RFDETR_VARIANT=large`: ai copy file mẫu sẽ chạy YOLO legacy, hoặc RF-DETR sai biến thể và sai ngưỡng | Mặc định `rfdetr` + `auto` (đọc `training_config.json`); `.env.example` khớp production (`RFDETR_CONF=0.20`). Chọn `yolo` thì có cảnh báo "legacy, chưa kiểm trên match split" |
| Danh sách class legacy | `RFDETR_CLASS_NAMES_SOURCE=config` với model production gắn sai tên (Aon thành `acs_group`, docs/14) | Từ chối nạp khi run có `class_names` riêng |
| Auto-pick theo mtime, cờ `detector_backend` | — | Đã được gỡ trước đó; kiểm lại, không còn. `scripts/run_match_report.py` thôi đặt biến `DETECTOR_BACKEND` chết |
| Tên brand | Model ra `romantica`; `BRAND_DISPLAY` và seed location ghi `romatica`; alias nằm riêng trong `colors.py` | `BRAND_ALIASES` một chỗ trong `config.py`, `normalize_class` áp dụng. Seed sửa thành `romantica`. Khi khởi động, mọi dòng `location_configs` và `video_location_overrides` có alias được đổi sang tên chuẩn; repository ghi tên chuẩn. Kết quả analysis cũ **không** sửa (02b L14) |
| Hai bộ nạp RF-DETR | `models_zoo/detectors.RFDetrBackend` (legacy, không còn đường gọi) | Xoá. `detectors.py` chỉ còn YOLO legacy |
| `optimize_for_inference` | Không có trong rfdetr 1.11 → cảnh báo mỗi lần nạp | Chỉ gọi khi có |
| Truy vết model | Không biết analysis chạy bằng weights nào; `/api/health` trả đường dẫn tuyệt đối | `result.detector`: backend, checkpoint (tương đối trong `models/`, hoặc `<run>/<file>`), SHA-256 16 ký tự đầu (tính một lần mỗi process), ngưỡng, class map, variant và resolution **thực sự đã nạp**. Lỗi ở bước này không làm mất analysis. `/api/health` trả đường dẫn tương đối + `modelSha256` |

- **Kiểm chứng** [ĐO-DA, `e2e.py`]: orchestrator thật trên clip G cho giây theo từng brand **trùng khớp** bản trước khi sửa (9 brand, 13,5 s); `detector` = `runs/rfdetr_matchsplit_r896/checkpoint_best_ema.pth`, sha `de1ba82c71c52765`, conf 0.2, 17 class, small @896.
- Test: `tests/test_detector_config.py` (11 test). `test_api.py` giờ thay detector bằng stub (trước đó nạp checkpoint thật từ data root, trái `CLAUDE.md` §5) và kiểm `result.detector` có mặt. Tổng 95 test pass.

### 8.2 Ngưỡng 0.20 hay 0.35 (W3) — đo lại, **giữ 0.20**

**Tập test 61 ảnh** [ĐO-DA, tính lại từ `eval_dump.json`]: số của §2 W3 đúng. Ở 0.20 có 148 TP / 35 FP; ở 0.35 có 146 TP / 14 FP; dải [0.20, 0.35) có 23 dự đoán, 2 TP (9 %, Wilson 95 % [2; 27] %). Lưu ý: 0.35 là điểm F1 tốt nhất **chọn trên chính tập test**; audit ở 0.35 cho thấy 8/14 FP là GT bị sót, còn dải dưới 0.35 chưa được audit như vậy.

**Tác động lên số báo cáo, 5 clip** [ĐO-DA]:

| Cấu hình | Giây ở 0.20 | Giây ở 0.35 | Quality (∝ EMV) 0.20 → 0.35 |
|---|---|---|---|
| Production, có team filter (`e2e.py`, orchestrator thật, 2 fps pha 0) | 69,0 | 69,0 (0 %) | 2,29 → 2,29 (0 %) |
| Không team filter (`thr.py`, 2 fps trung bình 15 pha, có mask graphic và cut) | 115,4 | 114,3 (−1,0 %) | 4,12 → 4,10 (−0,5 %) |

- Có team filter, chỉ clip H đổi: mất `em_workwear` 0,5 s, `mcp` thêm 0,5 s (tracker vote đổi theo tập detection); E, G trùng khớp.
- **Giới hạn của dòng có team filter:** A và D ra 0 s ở cả hai ngưỡng (team filter và visibility floor loại hết detection), nên "0 %" thực chất chỉ dựa trên E, G, H. Đây là một pha 2 fps, nên thay đổi nhỏ nhất thấy được là 0,5 s: "0 %" nghĩa là không brand nào đổi từ 0,5 s trở lên, yếu hơn phép đo 15 pha. Cả 5 clip chạy với `kit=home` (Bradford áo trắng sân nhà); với áo tối màu, team filter có lỗi đã biết (memory "team filter pose-guided torso"), nên kết quả này không áp dụng cho áo khách.
- Dải [0.20, 0.35) chiếm 19 % detection (3.148 / ~16.400 ở 30 fps, sau khi bỏ detection graphic), nhưng gần như luôn rơi vào frame mà brand đó **đã có** một detection conf cao hơn. Vì đếm theo presence của brand (doc 01 C2), bỏ chúng hầu như không đổi số giây.

**Kiểm bằng mắt** [ĐO-DA, một người gán (Claude), `sheets/band_*.jpg`, `band_labels.json`; mẫu ngẫu nhiên seed 0 từ detection 30 fps]:

| Dải conf | n | Đúng | Sai rõ | Không chắc | Precision (khoảng) | Sai rõ, Wilson 95 % |
|---|---|---|---|---|---|---|
| [0.20, 0.35) | 60 | 35 | 6 (10 %) | 19 | 0,58–0,90 | [5; 20] % |
| [0.35, 0.50) | 30 | 23 | 3 (10 %) | 4 | 0,77–0,90 | [3; 26] % |

- **Giới hạn của phép kiểm này:** một người gán; nhãn **không xét vị trí box** (không có IoU), khác cách chấm của tập test; detection 30 fps liền nhau tương quan nên n hiệu dụng nhỏ hơn 60/30; 33/60 mẫu dải thấp đến từ clip H. Hai dải **không phân biệt được** về thống kê, không phải "đã chứng minh bằng nhau". Đã kiểm 6 ảnh cắt: frame lấy bằng seek trùng frame PTS; box lệch khỏi chữ (vd. mid 18, 28, 29) là do model định vị, không phải do script.
- **Kết luận:** một phép kiểm khác (không xét IoU, trong miền broadcast) **không lặp lại** con số 9 % của tập test, nhưng cũng không đủ để bác nó. Lý do giữ 0.20 là **độ nhạy thấp**: trên 5 clip, đổi ngưỡng thay đổi số báo cáo 0 % (có team filter) đến −1 % (không team filter). Chốt lại khi có tập T-home đã audit và đo trên full match (02b L2, L13).
- **Ca đáng chú ý** (đầu vào cho 02b L1, L3):
  - Emblem giữa ngực dưới cổ áo được gọi `ellgren` (lo 50, 52, 53; mid 21). Lúc đầu gán là sai, sau review đổi thành **không chắc**: Ellgren có thể in đúng ở đó (doc 05 Z6). Cần club xác nhận trước khi coi là lỗi.
  - Top Notch trên scorebug St Helens còn lọt mask ở 30 fps (2/60); doc 01 E4 đo mask bắt ~95 %.
  - Nhầm brand rõ: Top Notch trên logo Cedar Court (quần), ASC trên AON, ASC trên MCP (lo 42: lúc đầu đọc nhầm là đúng, sửa khi dựng báo cáo), MCP trên số áo, KLG trên sọc dọc và trên một emblem hình chim.

### 8.3 Chưa làm

Toàn bộ danh sách, lý do và điều kiện xong: [02b-logo-backlog.md](02b-logo-backlog.md) (L1–L15). Tóm tắt: verifier SigLIP, calibration, vote theo person track, tiling wide, onboarding, synthetic, kiểm leakage W6, độ nhạy ngưỡng trên full match và các bộ test T-* đều cần nhãn người, dataset gốc hoặc video (đang ở máy Windows), hoặc kết quả của doc 04/05.
