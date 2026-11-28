# 03. Temporal logo tracking & segment formation — đánh giá & giải pháp

> **Trạng thái 2026-11-28.** Phần lớn "hotfix tuần 1" (§6) đã được doc 01 làm: exposure đếm theo brand, không theo `track_id` (T2); gap của exposure bằng giây (T7, còn vài gap tính bằng frame); reset tracker và cắt segment ở shot cut (T8). Doc này làm thêm: timeline dưới player không còn vẽ logo trên đồ hoạ broadcast, cả đường 2 fps lẫn đường preview (T9). Vote brand (T10) **đã tắt** sau khi người dùng đồng ý: ở 2 fps nó làm sai số tăng (WAPE 7,1 % → 11,6 %), và trong 30 ca nó đổi brand, nhãn gốc đúng 22 ca còn nhãn vote đúng 0 ca. Tổng giây gần như không đổi: trung bình 15 pha +1,7 % [team filter tắt], một lần chạy orchestrator thật −0,7 %. Brand lớn được thêm giây, còn brand nhỏ bị gán nhầm thì mất giây. Kết quả ở §8; việc còn lại ở [03b](03b-temporal-backlog.md).

> **Tóm tắt.**
> - **Điểm yếu lớn nhất:** ở 2 fps, tracker logo gần như không giữ được danh tính. Đo bằng chính `_IoUTracker` của RF-DETR path trên 3 clip held-out, **62–79 % track chỉ có một hit** và độ dài trung bình là 1.3–2.2 frame. Ở 10 fps con số này là 38–45 %.
>   - Exposure lại nhóm theo `(brand, track_id)`, nên segment bị phân mảnh **2.1×** so với run cấp brand (match1: 3,546 so với 1,665).
>   - Cộng giây theo track over-count **1.6–2.8×** trên clip close-up.
>   - Ở YOLO path, rule kích hoạt của ByteTrack (track chỉ được xuất từ hit thứ hai) **làm mất 39–67 % brand-seconds ở 2 fps** (mô phỏng).
> - **Giải pháp chọn:** tách hai câu hỏi.
>   1. **Presence cấp brand** (đầu vào giá trị, doc 07): HMM hai trạng thái mỗi brand, chạy forward–backward offline trên điểm số đã hiệu chuẩn. Nó reset ở shot cut và không cần danh tính logo.
>   2. **Danh tính instance** (Location Breakdown, ownership): logo "đi nhờ" track người của team filter (BoT-SORT trên người, box lớn hơn nhiều), không chạy MOT trên box logo 30 px.
>   - Bổ sung **adaptive re-sampling**: chạy thêm frame chỉ ở những đoạn mơ hồ.
> - **Lợi ích:** số giây bất biến theo fps và không còn phụ thuộc ID switch; bỏ được over-count.
> - **Chi phí:** khoảng 6–8 ngày công. Compute thêm ≈ 0–40 % thời gian detector (adaptive), không cần model mới.

---

## 1. Công đoạn này làm gì (code hiện tại)

**Lấy mẫu.** `frames.py:18-47`: `step = round(fps / sample_fps)`, `t = idx / fps`. Ở `sample_fps = 2.0` (`config.py:173`), Δ = 0.5 s.

**Detection + tracking** (`detect_track.py`), backend được chọn bởi `LOGO_BACKEND` (`backend/.env`: `rfdetr`):

| Backend | Tracker | Tham số | Ghi chú |
|---|---|---|---|
| RF-DETR (production) | `_IoUTracker` (`detect_track.py:45-112`) | `iou_thr=0.2`, `max_age=3` frame (= 1.5 s ở 2 fps) | Greedy IoU, class-agnostic, không có motion model. Brand của detection = **đa số online** trong track (`:90-91`) |
| YOLO26 | Ultralytics ByteTrack (`detect_track.py:165-176`, `tracker="bytetrack.yaml"`) | Ultralytics 8.3.40: `track_high_thresh=0.25`, `low=0.1`, `new_track_thresh=0.25`, `track_buffer=30`, `match_thresh=0.8`; `frame_rate=30` hard-coded (`ultralytics/trackers/track.py:45`) | Kalman giả định 30 fps; buffer 30 frame = **15 s** ở 2 fps |

**Lọc team.** `orchestrator.py:121-128` bỏ detection không nằm trên áo Bradford, *trước* bước tạo segment. Kết quả là một track có thể bị đục lỗ ở giữa.

**Tạo segment.** `exposure.py:47-103`:
- Gom theo `(brand_key, track_id)`.
- Cắt run khi gap > `max(2.5·Δ, Δ+0.05)` = 1.25 s, tức là bắc qua đúng 1 frame mất.
- Bỏ detection dưới floor nhưng không cắt run.
- `end = last.t + Δ`.
- Chi tiết threshold và weight xem doc 07.

**Ba lớp "thời gian" khác tồn tại song song:**
- **Timeline** (`timeline.py:19-55`): union cấp brand trên detection thô, gap ≤ max(2Δ, 0.25 s).
  - Với video ngắn hơn `preview_max_frames`, timeline dùng **preview detections** (`orchestrator.py:221-227`). Đó là detection full-fps, đã qua `_PreviewStabilizer`, nhưng **không qua team filter**.
- **Preview stabilizer** (`annotate.py:60-200`): IoU 0.3, `coast=4`, `min_hits=2`, Lucas-Kanade flow, brand voting. Chỉ dùng để *vẽ*.
- **Location facts** (`orchestrator.py:151-166`): mỗi detection = Δ giây.

## 2. Điểm yếu

Nguồn đo:
- (i) DB `bradford_bulls_data/backend/app.db`, gồm match1 `7451009139ba`, match2 `26d98363c4bd` (full match, 2 fps) và M05.
- (ii) Một lần chạy mới trong doc này: RF-DETR `rfdetr_matchsplit_r896` ở 10 fps trên clip E (720p, wide↔close), clip H (1080p, một camera liên tục, Doncaster) và clip A (720p, wide). Cả ba thuộc trận **ngoài** M01–M08. Detection được lưu một lần, sau đó subsample xuống 5/2 fps và chạy lại đúng `_IoUTracker` + `exposure.aggregate_logos` của repo. Script nằm ở `scratchpad/expo/detect_dump.py` và `an3.py`; detect mất ~0.37–0.57 s/frame trên MPS.

| # | Điểm yếu | Bằng chứng | Ảnh hưởng | Độ chắc chắn |
|---|---|---|---|---|
| T1 | IoU tracker vỡ ở 2 fps | Track một-hit: E 39 % → **62 %**, H 45 % → **75 %**, A 38 % → **79 %** (10 → 2 fps); độ dài trung bình 1.3–2.2 frame | Danh tính logo gần như vô nghĩa; mọi thứ build trên `track_id` bị nhiễu | **Đo** |
| T2 | Segment theo track nên bị phân mảnh và over-count | match1: 3,546 segment so với 1,665 run cấp brand (2.13×); match2 3,872 so với 1,701 (2.28×). Σ giây theo track, không floor, ở 2 fps: E 85.5 s, H 298.5 s, A 48.5 s, so với brand-union 48.5 / 105.0 / 30.5 s (**1.8× / 2.8× / 1.6×**) | Weight 0.5 phạt oan (doc 07 W3); `totalExposureSeconds` lạm phát ở close-up | **Đo** |
| T3 | ByteTrack (YOLO path) không xuất hit đầu tiên của track mới; track một-frame biến mất | Code: `byte_tracker.py:130-131` (chỉ activate ở frame 1), `:410` (chỉ xuất `is_activated`), `:378-383` (unconfirmed không match thì bị xóa). Mô phỏng trên ID của IoU tracker: brand-union giảm **−12 / −13 / −14 %** ở 10 fps nhưng **−39 / −54 / −67 %** ở 2 fps (E/H/A) | Nếu chuyển về YOLO, exposure mất một nửa hoặc hơn | Code **đo**; mức mất **mô phỏng** (ID của ByteTrack thật sẽ khác) |
| T4 | Quirk của ultralytics: frame có detection nhưng 0 track active thì *toàn bộ* box thô được trả với `id=None` → `track_id=-1` | `track.py:79-82` (`if len(tracks)==0: continue` giữ nguyên results), `detect_track.py:155-161` | Lúc thì bỏ hit đầu, lúc thì giữ tất cả: hành vi không nhất quán; track −1 gộp mọi box cùng brand thành một "track" | **Đo** (code) |
| T5 | Flicker: không có hợp nhất điểm số theo thời gian | Gap giữa hai detection liên tiếp cùng brand (match1/2): 52–59 % liền kề, 9 % mất 1 frame, 3–4 % mất 2 frame, 5–6 % mất 3–5 frame. Gap-limit chỉ bắc 1 frame; singleton conf thấp vẫn được tính (ví dụ scoreboard "Top Notch" 22 det ở clip G) | Chính sách lấp gap / bỏ singleton xê dịch brand-seconds **+8…+17 %** (doc 07 W11) | **Đo** |
| T6 | 2 fps: tổng ổn định nhưng từng brand nhiễu | Brand-union tổng 2 fps so với 10 fps: E 48.5/47.8, H 105.0/104.0, A 30.5/29.5 (lệch ≤ 3.4 %). **Theo brand** (brand ≥ 1 s): sai số trung vị 3 / 5 / 23 %, tối đa 25 / 53 / 62 % | Brand nhỏ / ở sleeve sai lớn; CI phải phản ánh điều này | **Đo** (10 fps làm tham chiếu, không phải GT người) |
| T7 | Kết quả shipped phụ thuộc fps | Cùng clip H: tổng shipped 43.8 s (10 fps) → 64.5 s (2 fps), +47 %; clip A 4.5 → 7.0 s | Tham số tính bằng frame (min_seg, gap 2.5Δ, `max_age=3`) thay vì giây | **Đo** |
| T8 | Không biết shot cut | Gap 1.25 s và `max_age` 1.5 s có thể nối qua một cut; cut detector có sẵn trong team tracker nhưng không dùng ở đây | Nối nhầm hai episode khác camera; số episode sai | Suy luận |
| T9 | Ba pipeline thời gian không nhất quán | Preview stabilizer (flow, min_hits 2) chỉ để vẽ; timeline video ngắn dùng preview dets **chưa lọc team**; analytics không làm mượt | Thanh timeline ≠ con số báo cáo ≠ box trên video | **Đo** (code) |
| T10 | Vote brand online, class-agnostic | `_IoUTracker` khớp mọi class, đa số chỉ tính từ quá khứ (`:90-91`); hit đầu mang class của chính nó | Brand flip đầu track không được sửa hồi tố; hai logo kề nhau (ngực/tay) có thể bị swap | Suy luận |

### T1–T2. Vì sao tracking logo ở 2 fps thất bại

- **Nguyên nhân gốc.** Logo áo trên full match có cạnh ~20–64 px (p10–p90 ở match1, quy về 1280×720; doc 07 §W1). Trong 0.5 s:
  - cầu thủ chạy 5–8 m/s di chuyển 2.5–4 m, tức hàng chục đến hàng trăm px ở camera wide;
  - camera pan;
  - cầu thủ xoay người làm logo đổi hình dạng.
  - IoU ≥ 0.2 giữa hai box 40 px gần như chỉ đạt được khi cầu thủ đứng yên.
- **Văn liệu.** "Towards Frame Rate Agnostic MOT" (arXiv 2209.11404) và ColTrack (arXiv 2308.05911) cho thấy MOTA/HOTA của ByteTrack-style tracker sụt mạnh khi giảm frame rate. Lý do là Kalman + IoU không còn tin cậy với vật chuyển động nhanh.
- **Cách hỏng.** `exposure.py` coi mỗi track là một "exposure event". Khi track vỡ, một lần xuất hiện 3 s liên tục của KLG trên một cầu thủ có thể thành 3–6 segment 0.5 s. Mỗi segment nhận weight 0.5. Nếu nhiều cầu thủ cùng mặc KLG, các segment chồng nhau theo thời gian và được *cộng* lại.

### T3–T4. Hành vi ẩn của Ultralytics ByteTrack ở 2 fps

`STrack.activate` chỉ đặt `is_activated=True` nếu `frame_id == 1` (`byte_tracker.py:130-131`). Track mới ở các frame sau phải được khớp lại ở frame kế tiếp (IoU-distance < 0.7) thì mới được xuất. Unconfirmed không khớp thì bị `mark_removed`. Output chỉ chứa các track `is_activated` (`:410`).

Ở 30 fps điều này chỉ mất 33 ms mỗi track. Ở 2 fps nó mất 0.5 s mỗi track, và mọi logo chỉ hiện một frame được lấy mẫu (75–79 % track ở H/A) **không bao giờ đến được exposure**.

Thêm vào đó, `track.py:79-82`: nếu `tracker.update` trả mảng rỗng, results giữ nguyên box thô với `boxes.id = None`. Khi đó `detect_track.py:161` gán `track_id = -1`. Kết quả là "đôi khi bỏ hit đầu, đôi khi giữ mọi thứ", tùy frame có track active hay không.

Production hiện dùng RF-DETR (`.env: LOGO_BACKEND=rfdetr`), nên lỗi này *tiềm ẩn*. Nhưng `config.py:136` mặc định `yolo`, và các tài liệu (docs/03) mô tả YOLO + ByteTrack.

### T5. Flicker từ missed detections

Phân bố gap cho thấy detector bỏ sót thường xuyên, kể cả trong một lần xuất hiện. Trên tổng số cặp detection liên tiếp cùng brand, khoảng 13 % là gap 1–2 frame. Gap > 3 frame (~28–31 %) phần lớn là vắng thật.

Hiện tại hệ thống:
- không dùng conf để quyết định có lấp gap hay không;
- không hạ trọng số singleton có conf thấp;
- không dùng thông tin hai phía (offline).

Đây đúng là bài toán mà Seq-NMS / T-CNN (hợp nhất điểm số theo chuỗi) và HMM/Viterbi (làm mượt presence) giải.

### T6. Tương tác với 2 fps

2 fps là đủ cho **tổng** brand-seconds: lệch ≤ 3.4 % so với 10 fps trên cả ba clip. Theo lý thuyết lấy mẫu, sai số tổng của union tỉ lệ với số biên (số episode × Δ/2) chứ không với độ dài, và tự triệt tiêu một phần.

Nhưng với từng brand ít xuất hiện, sai số lên 25–62 % trên 26 s footage. Trên một trận 90 phút sai số tương đối sẽ nhỏ hơn nhiều, nhưng episode ngắn (< 1 s) vẫn bị đo thô: ±Δ = ±0.5 s cho mỗi episode.

Kết luận: **giữ 2 fps làm nền** (chi phí MPS ~1.5 h/trận cho team filter, memory brief). Chỉ tăng mật độ ở chỗ mơ hồ (§4.3).

## 3. SOTA — các hướng hiện có

| Hướng | Ý tưởng | Paper / số liệu | Licence | Phù hợp với LogoLens? |
|---|---|---|---|---|
| **ByteTrack** | Liên kết cả box điểm thấp ở lượt 2 | arXiv 2110.06864 (ECCV 2022). MOT17: MOTA 80.3, IDF1 77.3, HOTA 63.1 | MIT [CODE] github.com/ifzhang/ByteTrack | Đang dùng (YOLO path). Ở 2 fps + box logo nhỏ thì Kalman/IoU thất bại (T1, T3). Không nên dùng cho logo |
| **OC-SORT** | Observation-centric re-update, sửa trôi Kalman khi mất dấu | arXiv 2203.14360 (CVPR 2023). MOT17 HOTA 63.2, DanceTrack HOTA 55.1 | MIT [CODE] github.com/noahcao/OC_SORT | Tốt hơn ByteTrack khi chuyển động phi tuyến/bị che. Vẫn dựa IoU nên không cứu được 2 fps |
| **BoT-SORT** | ByteTrack + camera-motion compensation (GMC) + ReID | arXiv 2206.14651. MOT17: MOTA 80.5, IDF1 80.2, HOTA 65.0 | MIT [CODE] | Đã dùng cho **người** trong teamid. GMC hợp với pan của broadcast. Là carrier hợp lý cho logo (§4.2) |
| **Deep OC-SORT** | OC-SORT + appearance động | arXiv 2302.11813 | MIT [CODE] | Appearance của logo ~30 px là yếu; với người thì có ích. Số liệu chưa kiểm lại trong doc này |
| **Deep-EIoU** (sports) | Bỏ Kalman; IoU mở rộng tăng dần + ReID; buffer 60 | arXiv 2306.13074 (WACVW 2024). **SportsMOT HOTA 77.2, SoccerNet-Tracking HOTA 85.4** | [CODE] github.com/hsiangwei0903/Deep-EIoU | Thiết kế cho cầu thủ chuyển động nhanh, không cần Kalman. Ứng viên nâng cấp person tracker nếu BoT-SORT "mixed track" (31 %, memory brief) là vấn đề |
| **SportsMOT** benchmark | Dataset MOT thể thao (bóng rổ, bóng đá, bóng chuyền) | arXiv 2304.05170 (ICCV 2023) | dataset | Tham chiếu đánh giá person tracker, không có logo |
| **Frame-rate-agnostic MOT** | Huấn luyện/đánh giá tracker ở fps thấp | arXiv 2209.11404 (FraMOT); ColTrack arXiv 2308.05911 | — | Xác nhận T1 là hiện tượng đã biết; giải pháp cần train, không đáng với 3 tháng |
| **SAM 2 / SAMURAI** | Lan truyền mask theo video bằng memory; SAMURAI thêm motion-aware memory, zero-shot | SAM 2 arXiv 2408.00714 (Apache-2.0); SAMURAI arXiv 2411.11922 [CODE] github.com/yangchris11/samurai (licence chưa kiểm) | — | Chất lượng cao nhưng đắt: cần full-fps và mỗi object một prompt. **Dùng để tạo GT/pseudo-GT** cho đánh giá (§5), không dùng production trên MPS |
| **SAM 3** (concept prompts, video) | Phát hiện + track theo text/exemplar | Meta 2025, đã có PoC trong `auto_label/` (memory). Chi tiết paper chưa kiểm lại ở doc này | xem PoC | Hợp cho auto-label interval GT; chi phí cao |
| **CoTracker3** | Point tracking dày, offline | arXiv 2410.11831 | **CC-BY-NC 4.0**: không dùng thương mại | Chỉ dùng nghiên cứu; không đưa vào sản phẩm |
| **Seq-NMS** | Liên kết box qua frame, rescore theo chuỗi (trung bình/max), NMS theo chuỗi | Han et al., arXiv 1602.08465 (ImageNet VID) | — | Ý tưởng đúng: hợp nhất conf theo thời gian. Ở 2 fps cần liên kết cấp brand thay vì cấp box |
| **T-CNN** | Propagation + rescoring theo tubelet | Kang et al., arXiv 1604.02532 | — | Như trên |
| **Mutual enhancement (logo, video)** | Tăng cường chéo frame cho logo/text trong video | Liao et al., ICCV 2017 (qua literature review dự án) | — | Là công trình logo-video gần nhất; xác nhận flicker là vấn đề đã biết |
| **ExposureEngine** | OBB YOLOv11 cho sponsor bóng đá; exposure duration + coverage | arXiv 2510.04739 (2025). mAP50 0.859 | — | Abstract không mô tả cách gộp theo thời gian, nên không có baseline tracking để so |
| **HMM / forward–backward** | Presence là chuỗi Markov ẩn; quan sát = điểm detector | Rabiner 1989, Proc. IEEE, doi:10.1109/5.18626 | — | **Chọn.** Rẻ, giải thích được, tham số tính bằng giây (bất biến fps), cho xác suất π dùng cho CI (doc 07) |

**Logo-specific temporal work.** Chỉ có Liao et al. 2017, ExposureEngine 2025 (abstract), blog Malter Analytics (đòi "fully captured in three consecutive frames", không peer-review) và các patent GumGum ("track its location across later frames"). Không có công trình nào được tìm thấy đánh giá tracking logo áo ở fps thấp, cũng như so exposure-seconds với người gán nhãn. Đây là chỗ LogoLens có thể đóng góp (CyberWorlds paper, memory).

## 4. Giải pháp đề xuất

### 4.1 Kiến trúc: tách "brand presence" khỏi "instance identity"

```
detections (2 fps, team-filter v3 → κ_i)          person tracks (BoT-SORT, teamid)
        │                                                   │
        ├─► [A] Brand presence HMM ── π_b(t) ──► exposure v2 (doc 07: S, C, QS, Q)
        │        (per brand, offline, reset tại shot cut)
        │
        └─► [B] Logo-on-person association ── (person_id, zone, brand) instances
                 ──► Location Breakdown, instance-seconds, ownership audit
[C] Adaptive re-sampling: chạy detector thêm ở các đoạn 0.2 < π_b < 0.8 hoặc khi shot = close-up
```

### 4.2 [A] HMM presence cấp brand

- **Trạng thái:** Z_b(t) ∈ {0, 1}, nghĩa là brand b có (không) hiện, đọc được, trên kit Bradford.
- **Quan sát:**
  - x_b(t) = max_i p̂_i, trong đó p̂_i = g(conf_i)·κ_i. g là hiệu chuẩn isotonic; κ_i lấy từ team filter v3.
  - Nếu không có detection: x = 0.
- **Emission:**
  - P(x | Z=1) và P(x | Z=0) là histogram 10-bin. Học trên 50 % clip có nhãn người (doc 07 §5).
  - Trước khi có nhãn, dùng tham số khởi đầu: P(x=0 | Z=1) = m. m là miss-rate, ước tính 0.3–0.4 từ phân bố gap T5. Đây là giả định.
- **Transition theo giây:** λ_on = 1 / (độ dài trung bình episode), λ_off = 1 / (độ dài trung bình vắng mặt), với p = 1 − e^{−λΔ}.
  - Giá trị đầu: episode trung bình 2 s, vắng mặt trung bình 8 s.
  - Vì tham số tính bằng giây, cùng một mô hình chạy được ở 2 fps hay 10 fps (sửa T7).
- **Shot cut:** tại cut, reset prior về π_0. Dùng cut detector sẵn có của team tracker, hoặc histogram-diff (sửa T8).
- **Suy luận:** forward–backward offline cho π_b(t), cộng Viterbi cho episode. Chi phí O(T·4) mỗi brand: < 1 s cho cả trận.
- **Kết quả:**
  - π_b(t) thay cho detection thô trong mọi phép tính giây.
  - Timeline, exposure và facts dùng **cùng một** π (sửa T9).
  - Singleton conf thấp tự bị hạ; gap 1–2 frame giữa hai hit mạnh tự được lấp (sửa T5).
- **Per-brand hay per-instance:** giá trị đếm **brand một lần tại mỗi thời điểm** (wall-clock). Lý do: một quảng cáo trên màn hình = một spot. Đây là cách verification pack đã sửa workbook, và nó cũng khớp với ngành (Relo / Nielsen tính theo thời gian brand trên màn hình). Nhiều instance không làm tăng *giây*. Chúng làm tăng *chất lượng* qua diện tích lớn nhất / share-of-voice (doc 07 §4.2). Instance-seconds vẫn được báo, nhưng dán nhãn phụ.

Thay thế đơn giản hơn nếu thiếu thời gian: hysteresis hai ngưỡng.
- Bật khi x ≥ τ_hi (precision 0.9).
- Giữ khi x ≥ τ_lo hoặc gap ≤ 0.5 s.
- Bỏ episode chỉ có một hit với x < τ_hi.

Cách này gần với HMM nhưng không cho π, nên CI kém hơn.

### 4.3 [B] Logo đi nhờ track người

Danh tính logo = (person_track_id, body_zone, brand).
- Person track lấy từ BoT-SORT của teamid. Box người lớn 5–20× box logo, và có GMC, nên ổn định hơn nhiều ở 2 fps.
- Body zone lấy từ `pose.py`/`bodyzones.py`.

Instance episode = chuỗi frame có cùng bộ ba này. ID switch của người chỉ làm vỡ episode *instance*, không ảnh hưởng giá trị, vì giá trị lấy từ [A].

Phụ thuộc: ownership phải dùng **mask + depth order** (team filter v3, guard 3), vì smallest-bbox `assign_owner` gán sai 10/12 logo quần (memory brief). Ghi chú: 31 % logo nằm trên track BoT-SORT "mixed". Với mục đích *Location Breakdown* thì chấp nhận được. Không dùng track này để đếm số "lần xuất hiện" cho club.

Bỏ `_IoUTracker` khỏi đường exposure. Có thể giữ nó cho preview. Không chuyển YOLO path sang ByteTrack-logo. Nếu cần ID logo thuần (vd. LED board), dùng tracker IoU **không** có rule kích hoạt chậm, kết hợp centre-distance chuẩn hóa theo kích thước box (như `reach=0.6` trong `_PreviewStabilizer`).

### 4.4 [C] Adaptive re-sampling

Sau pass 2 fps, chọn các khoảng mà:
- (a) 0.2 < π_b < 0.8 trong > 0.5 s, hoặc
- (b) shot là close-up (median box logo > 60 px), hoặc
- (c) biên của episode.

Trong các khoảng đó chạy thêm detector ở 6 fps, *chỉ logo detector*, không chạy team models, rồi tái suy luận HMM.

Ước tính chi phí:
- Nếu 15–25 % thời lượng trận rơi vào (a)–(c), detector chạy thêm ~0.45–0.75× số frame gốc, tức +0.5–1 h/trận. RF-DETR Small @896 trên MPS đo được 0.37–0.57 s/frame, kể cả decode.
- Chỉ áp dụng cho trận dùng để báo cáo, không áp cho bản demo.

### 4.5 Effort, compute, rủi ro

| Việc | Ngày công |
|---|---|
| HMM presence + hiệu chuẩn g(conf) + reset shot cut; thay timeline/exposure/facts dùng π | 3 |
| Logo-on-person association (dùng output team tracker sẵn có) | 2 (sau khi mask ownership của doc team filter xong) |
| Adaptive re-sampling | 2 |
| Test bất biến fps, không double-count, regression trên match1/2 | 1 |

Rủi ro:
- (1) Emission học trên ít nhãn. Giảm rủi ro bằng cách gộp emission giữa các brand theo nhóm kích thước.
- (2) HMM có thể "lấp" qua một khoảng logo thật sự bị che. Ghi nhận: theo định nghĩa ngành, logo bị che không được tính, nên ngưỡng lấp phải được chọn trên nhãn người, không trên trực giác.
- (3) Shot-cut detector bỏ sót cut giữa hai shot nhiều cỏ. Verification pack đã thấy ffmpeg bỏ sót, nhưng team tracker thì bắt được.

## 5. Kiểm chứng

**Dữ liệu.** Dùng chung bộ 20 clip × 60 s held-out, gán interval theo brand, với doc 07 §5. Thêm 5 clip (2 wide, 2 close, 1 replay) gán **instance track** bằng CVAT interpolation. Có thể dùng SAM 2/SAM 3 propagation để gợi ý rồi người sửa: ~1–1.5 giờ/clip, tổng ~6 giờ.

**Tham chiếu phụ (miễn phí):** detection 10 fps của chính model làm "dense reference" để đo riêng ảnh hưởng của lấy mẫu, như đã làm ở §2.

| Thí nghiệm | Metric | Ngưỡng chấp nhận |
|---|---|---|
| Presence cấp brand: raw (v1), hysteresis, HMM | F1 theo (t, brand) so với người ở lưới 0.1 s; bias brand-seconds; MAPE | HMM ≥ raw + 5 điểm F1; \|bias\| ≤ 10 % |
| Phân mảnh | Số episode máy / số episode người (cấp brand) | 0.8–1.2 (v1 kỳ vọng ≫ 2) |
| Episode | F1 với tIoU ≥ 0.5 | ≥ 0.70 |
| Bất biến fps | S_b ở 2 fps (HMM) so với 10 fps (HMM) | trung vị \|Δ\| ≤ 5 %, p90 ≤ 15 % |
| Over-count | Σ instance so với union; báo cáo v2 phải dùng union | 0 trường hợp S_b > thời lượng clip |
| Instance identity (logo-on-person) | HOTA, IDF1 bằng TrackEval (Luiten et al., arXiv 2009.07736) trên 5 clip | IDF1 ≥ 0.6 ở 2 fps (so với `_IoUTracker` làm baseline) |
| Adaptive re-sampling | Δ F1 và Δ MAPE so với 2 fps thuần; chi phí giờ/trận | +3 điểm F1 hoặc −30 % MAPE ở brand nhỏ, ≤ +1 h/trận |
| YOLO path (nếu còn dùng) | Brand-union có / không có rule activate | Chứng minh hoặc bác bỏ mất 39–67 % đã mô phỏng |

Nhãn: ~10 giờ interval (chung với doc 07) + ~6 giờ instance.

## 6. Lộ trình (3 tháng)

| Tuần | Việc | Phụ thuộc |
|---|---|---|
| 1 | Hotfix: exposure dùng union cấp brand (bỏ group theo track_id); timeline video ngắn phải qua team filter; tham số bằng giây | — |
| 1–2 | Hysteresis presence (fallback) | — |
| 2–3 | Gán nhãn interval (chung doc 07) | Team filter v3 overlay mask (để GT không lẫn graphics) |
| 3–4 | HMM + hiệu chuẩn; so raw / hysteresis / HMM | Nhãn |
| 5–6 | Logo-on-person + Location Breakdown dùng instance episode | Team filter v3 mask ownership |
| 6–7 | Adaptive re-sampling, đo chi phí trên 1 full match | — |
| 8 | Chạy lại match1/2; công bố bảng so sánh v1/v2 cho club | doc 07 (CI) |
| 9–12 | Club mới: chỉ cần học lại emission từ ~30 cửa sổ audit | Detector cho club mới |

## 7. Tài liệu tham khảo

- [PR] Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022 — https://arxiv.org/abs/2110.06864 ; [CODE] https://github.com/ifzhang/ByteTrack (MIT)
- [PR] Cao et al., "Observation-Centric SORT", CVPR 2023 — https://arxiv.org/abs/2203.14360 ; [CODE] https://github.com/noahcao/OC_SORT
- [PRE] Aharon, Orfaig & Bobrovsky, "BoT-SORT: Robust Associations Multi-Pedestrian Tracking" — https://arxiv.org/abs/2206.14651
- [PRE] Maggiolino et al., "Deep OC-SORT" — https://arxiv.org/abs/2302.11813
- [PR] Huang et al., "Iterative Scale-Up ExpansionIoU and Deep Features Association for Multi-Object Tracking in Sports", WACV Workshops 2024 — https://arxiv.org/abs/2306.13074 ; [CODE] https://github.com/hsiangwei0903/Deep-EIoU
- [PR] Cui et al., "SportsMOT", ICCV 2023 — https://arxiv.org/abs/2304.05170
- [PRE] "Towards Frame Rate Agnostic Multi-Object Tracking" — https://arxiv.org/abs/2209.11404
- [PRE] "Collaborative Tracking Learning for Frame-Rate-Insensitive Multi-Object Tracking" (ColTrack) — https://arxiv.org/abs/2308.05911
- [PRE] Ravi et al., "SAM 2: Segment Anything in Images and Videos" — https://arxiv.org/abs/2408.00714 (Apache-2.0)
- [PRE] Yang et al., "SAMURAI: Adapting Segment Anything Model for Zero-Shot Visual Tracking with Motion-Aware Memory" — https://arxiv.org/abs/2411.11922 ; [CODE] https://github.com/yangchris11/samurai (licence chưa kiểm)
- [PRE] Karaev et al., "CoTracker3" — https://arxiv.org/abs/2410.11831 ; [CODE] https://github.com/facebookresearch/co-tracker (CC-BY-NC 4.0)
- [PRE] Han et al., "Seq-NMS for Video Object Detection" — https://arxiv.org/abs/1602.08465
- [PR] Kang et al., "T-CNN: Tubelets with Convolutional Neural Networks for Object Detection from Videos", IEEE TCSVT 2018 — https://arxiv.org/abs/1604.02532
- [PR] Liao et al., "Mutual Enhancement for Detection of Multiple Logos in Sports Videos", ICCV 2017 — https://openaccess.thecvf.com/content_iccv_2017/html/Liao_Mutual_Enhancement_for_ICCV_2017_paper.html (qua literature review dự án)
- [PRE] Sarkhoosh et al., "ExposureEngine", arXiv 2510.04739 — https://arxiv.org/abs/2510.04739
- [PR] Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition", Proc. IEEE 77(2), 1989, doi:10.1109/5.18626
- [PR] Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking", IJCV 2021 — https://arxiv.org/abs/2009.07736 ; [CODE] https://github.com/JonathonLuiten/TrackEval
- [IND] Malter Analytics, "Corporate Logo Detection in Sports" — https://malteranalytics.github.io/logo-detection (blog)
- [PAT] GumGum / Relo, US 12,124,509 B2 — https://patents.google.com/patent/US12124509B2/en
- [IND] Dự án: `bradford_bulls_deliverables/artifacts/client_verification_2026-10-28/README.md`; memory `exposure-thresholds-fullmatch`, `team-filter-base-rate`; script đo của doc này: `/private/tmp/claude-501/-Users-hoamai-Bradford-bradford-bulls-v2-copy-v3/37dfaba5-b52e-4cd0-aa2e-a4243fffc364/scratchpad/expo/{an1,an2,an3,detect_dump}.py`

---

## 8. Đã làm và đo lại (2026-11-28)

Nhánh `feat/temporal-timeline` (tách từ `feat/logo-detection-hygiene`). Script: `bradford_bulls_research/notes/2026-11-28-doc03-temporal-measurements/`. Dữ liệu: `bradford_bulls_data/results/doc03_temporal_2026-11-28/`. Clip A, D, E, G, H như doc 01/02 (5 × 26 s, kit home; G có thể trùng trận train, 02b L9). §8 đã qua một vòng review độc lập; số dưới đây là bản sau khi sửa theo review.

### 8.1 Trạng thái từng điểm yếu

| # | Trạng thái | Ở đâu |
|---|---|---|
| T1 IoU tracker vỡ ở 2 fps | Còn nguyên nhưng **không còn ảnh hưởng số báo cáo**: exposure không dựa vào `track_id` (doc 01), và vote brand đã tắt (§8.3). Tracker chỉ còn cấp `track_id`, và hiện không có nơi nào dùng `track_id` của logo | 03b M8 |
| T2 Segment theo track, over-count | **Xong** (doc 01 C2): segment cấp brand, giây = union theo frame | doc 01 §8 |
| T3, T4 ByteTrack của YOLO bỏ hit đầu / `id=None` | Chưa sửa: YOLO là backend legacy (doc 02 §8.1, có cảnh báo); không chạy được trong env RF-DETR để đo | 03b M5, 02b L12 |
| T5 Flicker, không hợp nhất điểm theo thời gian | Chưa làm: hysteresis/HMM cần ngưỡng từ calibration (02b L4) và nhãn interval | 03b M1 |
| T6 Nhiễu theo brand ở 2 fps | Đã đo lại ở doc 01 E1 (trung vị 6–19 % theo brand); CI để doc 07 | 01b B9 |
| T7 Kết quả phụ thuộc fps | **Phần lớn xong** (doc 01): gap của exposure bằng giây, bỏ min-segment. Còn tính bằng frame: `max_age = 3` của tracker (không còn ảnh hưởng số khi vote tắt), `gap_limit = 2 × frame_dt` của timeline (`timeline.py`), gap 2,5 × dt của Location Breakdown (`location_breakdown.py`) | 03b M8, M9 |
| T8 Không biết shot cut | **Xong** (doc 01 C4): TransNetV2, reset tracker + team vote, cắt segment ở cut | doc 01 §8 |
| T9 Ba pipeline thời gian lệch nhau | **Một phần**: timeline không còn vẽ detection graphic, cả đường 2 fps lẫn đường preview (§8.2). Còn lệch chủ yếu do visibility floor (doc 06/07), do preview của video ngắn chưa qua team filter, và timeline không cắt ở shot cut | 03b M3, M10 |
| T10 Vote brand online | **Xong**: đo, spot-check rồi tắt (`RFDETR_BRAND_VOTE=false`, §8.3) | §8.3 |
| Location facts = Δ giây mỗi detection | **Một phần**: phía tạo đã ghi `durSec = dt` theo PTS (doc 01); phía dùng (`location_breakdown.py`) vẫn lấy `durSec` của fact đầu tiên cho cả vùng và cộng độ dài run, bỏ qua lỗ PTS / giới hạn giữ hình | 03b M9 |

### 8.2 Timeline không còn vẽ logo trên đồ hoạ broadcast (T9) — đã làm

Timeline dưới player có hai đường, và cả hai đều vẽ logo trên scorebug / watermark, dù những detection này đã bị loại khỏi EMV từ doc 01:
- video dài hơn đoạn preview (mọi trận đầy đủ): timeline dựng từ detection 2 fps, **gồm cả** detection mask đã tag graphic;
- video ngắn (preview phủ hết, ≤ `PREVIEW_MAX_FRAMES` / fps): timeline dựng từ detection full-fps của preview, vốn **không bao giờ** được tag graphic.

- **Sửa:** đường 2 fps dùng detection live; đường preview gọi `structure.tag_preview_graphics` (mỗi frame preview = 1/fps giây, để luật "đứng yên ≥ 1 s" vẫn tính bằng giây; không làm gì nếu structure pass chưa xong; không bao giờ raise). `build_detection_timeline` bỏ qua `context="graphic"`. Test: `tests/test_timeline.py` (4 test). Tổng 99 test pass.
- **Đo** [ĐO-DA, `e2e.py`, orchestrator thật, team filter bật]:

| Đường timeline | Clip | Brand | Timeline trước | Timeline sau | Số báo cáo (không đổi) |
|---|---|---|---|---|---|
| 2 fps (preview tắt; như trận đầy đủ) | G | Top Notch | 8,0 s | 3,5 s | 2,5 s |
| Preview (production cho clip 26 s) | G | Top Notch | 16,6 s | 9,4 s | 2,5 s |
| Cả hai | G | 12–14 brand còn lại | trùng khớp | trùng khớp | — |
| 2 fps | H | cả 9 brand | trùng khớp | trùng khớp | không đổi (0 s graphic) |

- Trên đường preview, timeline vẫn dài hơn số báo cáo nhiều lần vì preview chưa qua team filter và không áp floor; đó là chủ ý "khớp box trên video" (03b M3).

- **Còn lệch:** ở H, Aon 16 s trên timeline nhưng 1,0 s trong báo cáo. Nguyên nhân **chủ yếu** là `VISIBILITY_FLOOR` [ĐO-DA, kiểm ở pha 0, không team filter, nên chỉ là chỉ báo]: Aon còn 4/30 frame trên floor; Paints & Lacquers, Romantica, Ellgren, EM Workwear còn 0 (Romantica và Ellgren: 6,5 s trên timeline, 0 s báo cáo). Phần nhỏ còn lại do timeline nối khoảng mất 1 mẫu và cộng thêm `frame_dt` ở cuối mỗi interval. Bỏ floor cứng là việc của doc 06/07.

### 8.3 Vote brand (T10) — đo, kiểm bằng mắt, đã tắt

[ĐO-DA, `vote.py`; chuẩn = cùng pipeline ở 30 fps với cùng kiểu vote; 2 fps, 15 pha; brand ≥ 2 s; mask + cut bật, team filter tắt]

| Kiểu vote | Bias 2 fps (TB 15 pha) | Bias từng pha (min – max) | WAPE 2 fps theo brand |
|---|---|---|---|
| Online (production: đa số các frame đã qua của track) | −4,7 % | −10,7 % – +0,5 % | 11,6 % |
| Offline (đa số trên cả track, sửa hồi tố) | −4,3 % | −9,3 % – +1,4 % | 11,7 % |
| Không vote | 0 % (đúng theo cách dựng, kiểm tra tính nhất quán) | −5,6 % – +3,7 % | 7,1 % |

- **Ở 30 fps, vote không đổi gì đáng kể:** mọi brand ≥ 2 s có số giây **trùng khớp** ở cả ba kiểu (tổng 107,5 s); vote chỉ dịch chuyển vài brand < 2 s (vd. G `ellgren` 1,6 / 1,0 / 1,3 s). Vậy giả thuyết cũ ở 01b B1 ("ở 30 fps vote kéo nhãn đọc sai về brand chính") không được dữ liệu ủng hộ.
- **Ở 2 fps, vote làm sai số tăng:** WAPE 7,1 % → 11,6 %, và bias lệch hẳn về phía âm. Cách giải thích hợp lý nhất [SL]: ở 2 fps box nhảy xa, IoU 0,2 nối nhầm detection của hai brand khác nhau vào một track, rồi vote gán lại một brand cho cả hai, làm mất frame của brand kia.
- "Không vote = 0 %" không phải phép đo: trung bình 15 pha của Σ dt đúng bằng tổng ở 30 fps khi nhãn mỗi frame cố định. Vì vậy chỉ số bias chỉ phát hiện được việc vote viết lại nhãn; WAPE và khoảng theo pha mới cho thấy sai số lấy mẫu.
- Doc 01 §8.2 ghi −4,0 % cho vote online; con số đó đo bằng helper map tên class sai (doc 02 review, mục 4). Với tên đúng là −4,7 %. Đã ghi vào 01b B1.
- **Kiểm bằng mắt các ca vote đổi brand** [ĐO-DA, `vote_check.py`; nhãn: `vote_flips_labels.json`, ảnh: `sheets/vote_flips.jpg`, `vote_flips_zoom.jpg`]. Ở 2 fps (15 pha, 5 clip), vote đổi brand của 1 340 detection live trên tổng 16 075 detection live ở 30 fps (mỗi detection thuộc đúng một pha), tức 8,3 % (`vote_live_denom.py`; `vote_check.py` gộp box làm tròn trùng nhau nên đếm 1 333). Con số này đếm **trước** floor và team filter; phần lớn các ca này không lọt vào số báo cáo. Cặp hay gặp nhất: `klg → asc_group` (241), `aon → klg` (113), `asc_group → klg` (60). Chọn ngẫu nhiên 30 ca (seed 0). Theo clip: A 1, G 7, H 22, gần đúng tỷ lệ flip của từng clip (A 100, D 13, E 12, G 261, H 954).

| Kết luận | Số ca |
|---|---|
| Nhãn gốc của detector đúng (đọc rõ logo trong box) | 22 |
| Nhãn vote chắc chắn sai (brand đó nằm ở chỗ khác trên áo), nhãn gốc hợp lý nhưng không đọc rõ | 3 |
| Không đọc được cả hai | 5 |
| **Nhãn vote đúng** | **0** (cận trên Wilson 95 % trên 25 ca đọc được: 13,3 %) |

  Giới hạn của mẫu:
  - Mẫu tập trung ở clip H (KLG/AON trên quần), và các ca không độc lập: vài ô cách nhau dưới 1 s, có thể cùng một track.
  - Người duyệt cũng là người đề xuất thay đổi, và ô ảnh in sẵn cả hai nhãn (không mù).
  - Bảng nhãn không có lựa chọn "nhãn vote đúng" hay "cả hai sai"; con số 0 được suy ra.

  Một reviewer độc lập đã xem lại cả 30 ô và không thấy ô nào nhãn vote đúng.

  Cơ chế thấy trên ảnh: ở 2 fps, IoU tracker nối logo KLG và AON trên cùng một quần, hoặc ACS và KLG kề nhau, vào một track. Vote sau đó ghi đè nhãn đúng, kể cả ca detector chắc 0,9. Lỗi này cùng họ với cơ chế T10 dự đoán (nối logo kề nhau), nhưng không phụ thuộc vote online hay offline (offline cũng có WAPE 11,7 %).
- **Đã tắt:** `Settings.rfdetr_brand_vote = False` (env `RFDETR_BRAND_VOTE`). `_IoUTracker` vẫn cấp `track_id` nhưng trả class của detector; `result.detector.brandVote` ghi lại chế độ đã chạy. Analysis cũ không có trường này đều đã chạy **có** vote. Bật lại chỉ để tái hiện analysis cũ. Preview stabilizer (`annotate.py`) vẫn vote brand ở fps gốc: nó chỉ ảnh hưởng video preview và timeline của video ngắn, không ảnh hưởng số báo cáo; ở 30 fps vote không đổi giây của brand ≥ 2 s nào. Test: 2 test mới trong `tests/test_detector_config.py`, tổng 101 test pass.
- **Ảnh hưởng tới số báo cáo** [ĐO-DA, `e2e.py`, orchestrator thật, team filter bật, cặp `RFDETR_BRAND_VOTE=true/false` trên cùng code]:

| Clip | Giây báo cáo, có vote | Không vote | Brand thay đổi (≥ 0,25 s) |
|---|---|---|---|
| A, D | 0 | 0 | — (team filter loại hết, như doc 02) |
| E | 19,0 s | 19,0 s | không có |
| G | 13,5 s | 13,0 s | ASC Group 1,5 → 1,0 s |
| H | 36,5 s | 36,5 s | KLG 13,0 → 14,0; MCP 4,5 → 5,5; Top Notch 4,5 → 5,0; Paints & Lacquers 2,0 → 0; EM Workwear 0,5 → 0 |
| **Tổng** | **69,0 s** | **68,5 s (−0,7 %)** | |

  Bản trước của mục này dự báo "+5 %", nhưng con số đó có hai giới hạn [ĐO-DA, `vote_why.py`, cùng replay với `vote.py`: team filter tắt, floor bật, 2 fps]:

| Phạm vi | Có vote | Không vote | Thay đổi |
|---|---|---|---|
| Chỉ brand ≥ 2 s, trung bình 15 pha (con số "+5 %" cũ) | 102,5 s | 107,5 s | +4,9 % |
| Mọi brand, trung bình 15 pha | 115,4 s | 117,3 s | **+1,7 %** (chuẩn 30 fps: 117,2 s) |
| Mọi brand, pha 0 | 116,5 s | 115,5 s | −0,9 % |

  - **Chỉ đếm brand ≥ 2 s.** Vote không chỉ làm mất giây (gộp hai brand vào một frame). Nó còn **tạo** giây cho brand nhỏ hoặc brand sai, và chỉ số "≥ 2 s" không thấy phần này.
  - **Một pha không đại diện.** E2E chỉ chạy một pha lấy mẫu. Trong 15 pha, tắt vote làm giảm tổng ở đúng một pha (−1,0 s); các pha còn lại từ 0 đến +4,0 s. Vậy −0,7 % gần với trường hợp xấu nhất, không phải mức điển hình.

  Thay đổi đáng kể là **giây chuyển về đúng brand**: ở H, KLG +7,7 %, MCP +22 %, Top Notch +11 %; Paints & Lacquers và EM Workwear về 0. 2 s Paints & Lacquers khi có vote đến từ detection của brand khác bị vote đổi nhãn: theo cặp flip, chủ yếu từ MCP, AON, KLG, Top Notch (22 / 19 / 18 / 6 ca, gộp mọi clip và pha, team filter tắt). Ví dụ ở ô 17 và 28. Brand này biến mất khi tắt vote, khớp với việc nó không có frame nào trên floor (§8.2).

  EMV chưa đo (`audience_size = 0` nên `emvUsd` = 0). Chỉ 3/5 clip có số khác 0, tổng 130 s; cần đo lại trên trận đầy đủ (01b B2).

### 8.4 Chưa làm

Danh sách, lý do và điều kiện xong: [03b-temporal-backlog.md](03b-temporal-backlog.md).
