# 01. Ingest, lấy mẫu frame & cấu trúc shot/broadcast — đánh giá & giải pháp

> **Tóm tắt.**
> - **Điểm yếu lớn nhất.** Bản thân 2 fps không phải vấn đề. Vấn đề là con số báo cáo hiện tại **không bất biến theo tốc độ lấy mẫu**.
>   - Đo trên 5 clip held-out (130 s, 14 brand), với detection RF-DETR chạy trên **mọi frame 30 fps** làm chuẩn: `totalExposureSeconds` của pipeline ship ở 2 fps lệch **+45 %** so với cùng pipeline ở 30 fps (sai số tuyệt đối có trọng số theo brand, wAPE, 46 %). Ở 3 fps nó lại lệch −8 %. Số sponsor "tìm thấy" cũng đổi theo fps.
>   - Ngược lại, ước lượng **thời gian brand có mặt trên màn hình** (union, không dùng track) ở 2 fps gần như không lệch: −0.1 %, wAPE 5.3 % trên 130 s.
> - **Thiếu cấu trúc broadcast.** Pipeline không có shot boundary, replay, overlay/graphic hay ad-break/studio.
>   - Trong clip G, badge trên **scorebug** bị nhận là "Top Notch" ở **295/780 frame**, chiếm **49 % mọi detection Top Notch** của clip.
>   - Trong clip A, watermark "BULLS TV" sinh 24 FP ATM/Romantica.
>   - Rule cut hiện có (của team tracker) bắt khoảng 5/≈13 cut của clip G.
> - **Timestamp lấy từ `idx/fps` và độ dài lấy từ header.** Trên `short-clips/clip_005_01-25.mp4`, duration báo **7.53 s so với thực 6.03 s (+25 %)**. Với nguồn 25 fps (Sky/BBC), `round(12.5)=12`, nên mọi "giây" lệch hệ thống **+4.2 %**.
> - **Giải pháp chọn.**
>   1. Giữ 2 fps, nhưng đổi sang timestamp theo PTS và estimator theo **brand-presence**.
>   2. Thêm một **"structure pass" rẻ** chạy trên thumbnail full-fps: TransNetV2 để tìm cut; **static-overlay mask** (đo: loại 331/359 FP ở vùng scorebug clip G và 355 FP graphic trên 5 clip, không xoá logo áo nào trong 16,257 detection); phân loại shot bằng SigLIP + linear probe; replay bằng wipe-template; OCR (Apple Vision) cho graphic động.
>   3. Mỗi detection mang nhãn `context ∈ {live, replay, graphic, studio, ad}`. Báo cáo tách riêng từng loại, không trộn.
> - **Trạng thái 2026-11-27.** C1, C2, C3, C4, C8 đã triển khai, review độc lập và đo lại ở §8: bias tổng exposure ở 2 fps từ +38 % xuống −4 % (phần còn lại do vote của tracker, 01b B1; từng brand trên clip 26 s vẫn lệch trung vị ~6 %), thời gian đúng trên 9 loại file thử, logo scorebug được tách khỏi EMV (pilot). Việc chưa làm: [01b](01b-ingest-backlog.md).
> - **Chi phí.** Decode không phải nút thắt: 26 s video 1080p decode xong trong 0.5 s. Structure pass ước ~5–10 phút/trận trên M4 Pro. Effort khoảng 12–15 ngày công, cộng ~6 giờ label.

---

## 1. Công đoạn này làm gì (code hiện tại)

| Bước | Code | Tham số / hành vi |
|---|---|---|
| Kiểm tra đuôi file | `ingest.py:16-22` | `allowed_ext=".mp4,.mov,.avi,.mkv"` (`config.py:259`) |
| Probe metadata | `ingest.py:25-50` | Dùng OpenCV, **không dùng ffprobe** (docstring dòng 26; `docs/03-pipeline.md:13` ghi sai là ffprobe). `fps = CAP_PROP_FPS`, nếu lỗi thì mặc định 25 (`:38-39`). `duration = CAP_PROP_FRAME_COUNT / fps` (`:40`) |
| Lấy mẫu | `frames.py:18-49` | `step = max(1, round(fps / sample_fps))` (`:27`). Gọi `grab()` mọi frame, `retrieve()` frame thứ `step` (`:39-43`). **`t = idx / fps`** (`:45`), không dùng PTS |
| Lọc chất lượng | `frames.py:3-6` | **Cố ý không lọc** blur, wide hay action (theo `bradford_bulls_research/notes/Production-System-Design.MD` §3) |
| Tốc độ | `config.py:173` | `sample_fps = 2.0`; CLI `--fps` (`run_match_report.py:57`) |
| Dùng `dt` ở hạ nguồn | `exposure.py:108`, `orchestrator.py:152-164` | `sample_dt = 1/sample_fps` theo cấu hình, **không phải** khoảng cách thực giữa hai mẫu. Segment: `end = last + dt` (`exposure.py:74`); `gap_limit = 2.5·dt` (`:55`); `min_segment_seconds` (`:76`); facts `durSec = sample_dt` |
| Cấu trúc shot | không có trong luồng analytics | Chỉ team tracker có rule "scene change" (`teamid/tracker.py:119-129`: mean abs diff > 20 **và** Bhattacharyya HSV > 0.28 trên ảnh 64×36). Rule này reset BoT-SORT và vote (`:153-160`) **nhưng không reset tracker logo**. Rule chạy trên frame đã lấy mẫu, tức 2 fps |
| Replay / graphic / ad / studio | không có | `bradford_bulls_research/notes/Production-System-Design.MD:58,111-112,152` đã đặt kế hoạch "Classify: PLAY/REPLAY/ADBREAK/CROWD/INTERVIEW/GRAPHICS" nhưng chưa làm |
| Các pass decode khác | `orchestrator.py:185-310` | Preview full-fps (`preview_max_frames=1800`, `config.py:195`), bodyseg và teamdet video: mỗi pass **decode lại** file |

Luồng chính (`orchestrator.py:119-132`): mỗi frame mẫu đi qua logo detector, visibility, team filter, pose, rồi được nối vào `all_dets`. Sau đó `exposure.aggregate_logos(all_dets, settings.sample_fps)` (`:145`).

---

## 2. Điểm yếu

### Thí nghiệm dùng làm bằng chứng (chạy trong doc này)

- **Detector.** RF-DETR `rfdetr_matchsplit_r896` (cấu hình production qua `backend/.env`), gọi `LogoDetector.detect_boxes` trên **mọi frame** của 5 clip 26 s không thuộc M01–M08:
  - Clip A, D, E: full game Castleford 720p.
  - Clip G (St Helens), H (Doncaster): highlights 1080p.
  - Tốc độ trên MPS: 0.14–0.16 s/frame khi không tranh tài nguyên.
- **Mô phỏng lấy mẫu.** Subsample 30 → 15/10/6/5/3/2/1 fps, **mọi phase**, rồi chạy lại đúng `_IoUTracker` của repo, `visibility.annotate` và logic segment của `exposure.py:47-103`.
- **Hai estimator mới để so sánh:**
  - `union`: số frame có brand × Δt.
  - `uq`: Σ Δt × max visibility của brand trong frame.
- **Chuẩn so sánh** là cùng pipeline ở 30 fps, tức "chân lý của detector", không phải chân lý người gán nhãn.
- **Script:** `<scratchpad>/s01/{extract,analyze,pooled,frames_study,decode_bench}.py`.

**Bảng E1. Gộp 5 clip (130 s, 14 brand có ≥ 2 s), so với 30 fps.** Bias là sai lệch tổng; wAPE là Σ|lỗi brand| / Σ chuẩn, trung bình trên các phase.

| fps | Pipeline ship (floor 0.02, min_seg 0.5): `totalExposure` | ship: `QualityExposure` | Không ngưỡng: Σ theo track | **union (đề xuất)** | **uq (đề xuất)** |
|---|---|---|---|---|---|
| 10 | +5.6 % / wAPE 11.5 % | +4.0 % / 11.9 % | −0.3 % / 2.1 % | **+0.2 % / 2.0 %** | −0.0 % / 3.1 % |
| 5 | −4.8 % / 16.4 % | −9.7 % / 22.4 % | +0.1 % / 4.6 % | +0.0 % / 3.0 % | −0.9 % / 4.9 % |
| 3 | −8.0 % / 21.6 % | −8.6 % / 27.8 % | +0.3 % / 6.9 % | −0.3 % / 4.3 % | −1.2 % / 6.1 % |
| **2** | **+45.3 % / 45.8 %** | **+23.0 % / 31.9 %** | +0.9 % / 8.0 % | **−0.1 % / 5.3 %** | −0.8 % / 7.4 % |
| 1 | +43.7 % / 46.2 % | +59.7 % / 61.1 % | +0.7 % / 9.6 % | +0.4 % / 8.7 % | +0.4 % / 10.8 % |

### Bảng điểm yếu

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới EMV/exposure | Độ chắc chắn |
|---|---|---|---|---|
| W1 | Metric ship **không bất biến theo fps**; ngưỡng tính theo giây tương tác với Δt | E1: +45 % ở 2 fps, −8 % ở 3 fps. Số brand "tìm thấy" ở 2 fps so với 30 fps: H 7.1 vs 5, A 4.3 vs 2, G 11.7 vs 10, E 4.0 vs 3 | Rất lớn: đổi `--fps` (README `bradford_bulls_data/match_input` khuyên 1.0 cho nhanh) là đổi EMV ±40 % | **Đo** |
| W2 | Timestamp `idx/fps` và duration lấy từ header; `step` làm tròn | clip_005: header 226 frame, decode được 178. Duration 7.53 s so với 6.03 s. Ở 25 fps: `round(12.5)=12`, tức 2.083 fps thật trong khi `dt` = 0.5, lệch **+4.2 %** | +4.2 % mọi "giây" trên nguồn 25 fps (Sky/BBC/SL+ UK). VFR hoặc frame drop làm trôi timestamp | **Đo** (clip_005); **suy luận** (25 fps) |
| W3 | Không có shot boundary trong analytics. Tracker logo và segment chạy xuyên cut | G: rule team ở 30 fps bắt 5 cut, ở 2 fps bắt 9 (chỉ 6 khớp). Đếm bằng mắt khoảng 13. ffmpeg `scdet=8` bắt 24 | Segment nối qua cut, duration weight sai, ID nhảy người | **Đo** (đếm bằng mắt là xấp xỉ) |
| W4 | Graphic tĩnh (scorebug, watermark) sinh FP được tính như logo áo | G: badge scorebug thành Top Notch ở 295/780 frame (conf ≤ 0.82), **49 %** detection Top Notch. A: 24 FP trên watermark "BULLS TV" | Inflate brand chính (Top Notch là main sponsor home). Mỗi broadcaster một kiểu | **Đo** |
| W5 | Graphic động ("SPONSORED BY: BARTERCARD", "TRY", lower-third) và replay/ad/studio không được phân biệt | Contact sheet clip G: overlay tài trợ 9–11.3 s, replay góc cột 6–7 s, lower-third 19–25 s | Đếm trùng một khoảnh khắc (live + replay); tính quảng cáo trả tiền thành exposure tài trợ | **Đo** (quan sát); mức ảnh hưởng **suy luận** |
| W6 | Sự kiện ngắn & flicker: 2 fps bỏ lỡ phần lớn run < 1 s | Run < 1 s chiếm 9–35 % brand-time (H 9 %, E 24 %, G 27 %, A 35 %). 2 fps bỏ lỡ 53–72 % số run đó. Flicker 1–5 % ở close-up, 17 % ở wide (D) | Tổng thời gian vẫn không lệch (E1), nhưng **số lần xuất hiện** và **segment dài nhất** thì lệch | **Đo** |
| W7 | Không đo blur hay độ đọc được. "Clarity = confidence" không phản ánh blur | Spearman(Laplacian var của crop, conf) chỉ từ −0.23 đến +0.22, không nhất quán. Frame mờ nhất (quartile 1) có 0.1–0.8 detection/frame, frame nét nhất 3.5–7.9 (A, E) | Exposure lúc action bị đếm thiếu, không kiểm soát được. Lệch so với cảm nhận người xem (concern #3) | **Đo** (bị nhiễu bởi loại shot) |
| W8 | Nhiều pass decode; tài liệu mô tả sai về `grab()` | `docs/12:76-77` nói `grab()` "bỏ qua ~93 % công decode". Thực tế `grab()` vẫn decode đủ, chỉ bỏ chuyển màu: 0.24 s so với 0.62 s (clip A). Decode chiếm < 2 % thời gian job | Thấp; đúng ra cần sửa tài liệu | **Đo** |
| W9 | Không có profile broadcaster | Scorebug G ở góc dưới-trái, H ở góc trên-trái (cùng BullsTV). Highlights cắt 3–5 s (84/138/117 cut, đo trong dự án). Sky/BBC là 50i/25p, có ad break và studio | Không tổng quát hoá được sang Sky/BBC/SL+/YouTube | **Suy luận** + đo một phần |

### W1. Metric ship không bất biến theo fps

**Nguyên nhân gốc.** Ba quy tắc trong `exposure.py` được viết bằng *giây*, nhưng hành vi thật của chúng lại tính bằng *số mẫu*.

1. **`min_segment_seconds = 0.5` là no-op ở 2 fps.** `duration = max(end - start, dt)` với `end = last + dt` (`:74-75`). Run một mẫu có duration đúng 0.5 s, nên qua được `duration < 0.5` (`:76`).
   - Ở 3 fps, run một mẫu chỉ dài 0.333 s và bị loại.
   - Ở 30 fps, logo cần 15 frame liên tiếp vượt floor.
   - Vì vậy 2 fps "mở cửa" cho mọi blip, nên tổng tăng 45 % và số brand tăng.
2. **Mỗi run cộng thêm một Δt** (`:74`). Track càng vỡ thì càng bị cộng nhiều lần.
3. **Track ID quyết định segment.** IoU tracker vỡ rất nặng: clip H có 726 track cho 9 brand trong 26 s ở 30 fps, và 426 track ở 2 fps. Doc 03 (T1–T2) đo chi tiết.

**Ước lượng union thì khác.** Lấy mẫu đều là estimator **không chệch** của thời gian có mặt: mỗi mẫu đại diện cho Δt. Run ngắn có thể trượt (mất) hoặc trúng (được tính 0.5 s, dài hơn thật), và hai sai số này bù nhau trong kỳ vọng. E1 xác nhận bias chỉ −0.1 %.

**Phương sai.** wAPE 5.3 % đo trên 130 s. Sai số lấy mẫu giảm khoảng theo 1/√(số episode độc lập). Một trận 80 phút dài gấp khoảng 37 lần, nên wAPE cấp brand ước **≈ 1–2 %** (suy luận, cần E1 trên full match). Ở 3 fps con số tương ứng là 4.3 %. Lên 3 fps đắt hơn 50 % compute mà chỉ được ~1 điểm %.

**Kết luận.** Giữ 2 fps cho **thời gian có mặt**. Bỏ mọi ngưỡng tính bằng giây mà thực chất tính bằng mẫu. Doc 07 (W4) và doc 03 (T7) độc lập đi tới cùng kết luận, trên DB full match và trên clip H ở 10 fps.

### W2. Timestamp và metadata

- **Duration.** `ingest.probe` tin `CAP_PROP_FRAME_COUNT`. Với MP4 bị cắt hoặc ghép (clip_005: edit list, frame dư), header nói 226 frame nhưng OpenCV chỉ decode được 178. `duration_seconds` trong kết quả vì vậy sai **+25 %**, và `expected_sample_count` cũng sai theo.
- **Timestamp.** `t = idx/fps` (`frames.py:45`) chỉ đúng với CFR không mất frame. Bản ghi HLS/stream (SL+, YouTube) thường VFR. Một file trong `~/Downloads` có `avg_frame_rate 41340/1379 ≈ 29.98` so với `r_frame_rate 30`.
- **Làm tròn step.** `round(fps/2)` dùng banker's rounding:

  | Nguồn fps | step | fps lấy mẫu thật |
  |---|---|---|
  | 25 | 12 | 2.083 |
  | 23.976 | 12 | 2.0 |
  | 29.97 | 15 | 1.998 |
  | 50 | 25 | 2.0 |

  Trong khi đó `exposure.py:108` và `orchestrator.py:152` luôn dùng `dt = 0.5`. Với nguồn 25 fps, facts `durSec` và segment `end` vì vậy inflate **4.2 %**. Tất cả clip trong repo đều 30 fps nên lỗi này chưa lộ ra. Broadcast UK là chuẩn 50 Hz.
- **Interlace.** Bản ghi Sky/BBC từ TV thường là 1080i50. Hiện không có deinterlace, nên combing trên logo nhỏ sẽ làm giảm recall (suy luận, chưa đo).

### W3. Không có shot boundary

- **Bằng chứng.** Bảng dưới so các detector cut. Không có ground truth, nhưng các detector bất đồng tới 5×:

  | Clip | Rule team @30 fps | Rule team @2 fps (khớp) | ffmpeg scdet=8 | Mắt (contact sheet 3 fps) |
  |---|---|---|---|---|
  | A | 9 | 6 (5) | 10 | README: 4 |
  | D | 4 | 3 (3) | 2 | – |
  | E | 8 | 8 (7) | 4 | README: ~7 |
  | G | 5 | 9 (6) | 24 | **≈ 13** (README: ~15); đếm lại 2026-11-27: 6 hard + 1 dissolve, xem §8.3 |
  | H | 0 | 0 | 0 | 0 |

  Trên G, rule team bắt khoảng 5/13, vì các cut cận cảnh trắng → trắng có histogram giống nhau. Ở 2 fps nó thêm 3 "cut" giả do pan nhanh. scdet thì báo dư vì blur và pan.
- **Hệ quả:**
  - (a) `_IoUTracker` (`detect_track.py:45-112`) không reset ở cut. Box của logo khác ở shot mới có thể nhận ID cũ nếu IoU ≥ 0.2, dù hiếm.
  - (b) Segment và duration band chạy xuyên cut.
  - (c) Không thể gán nhãn shot (live/replay) nếu không biết shot bắt đầu và kết thúc ở đâu.
  - (d) VoteTracker của team filter bị reset bởi cut giả ở 2 fps, nên mất vote. Điều này liên quan finding "team filter fails in close-ups".

### W4. Graphic tĩnh: scorebug và watermark

- **Clip G.** Scorebug (góc dưới-trái, badge Bradford cạnh "BRA 8-2 STH") bị RF-DETR nhận là Top Notch ở **295/780 frame**, tức 308 detection (mean conf 0.42, max 0.82). Con số này bằng 49 % toàn bộ Top Notch của clip. Detection của scorebug gián đoạn, vì scorebug biến mất ở khoảng 9–13 s, nên ở 2 fps nó thành nhiều run ngắn. Brief đã ghi 22 detection ở 2 fps, với 18 detection nằm trong box người (nên lọt qua team filter).
- **Clip A.** Watermark "BULLS TV" (góc trên-phải) sinh 24 FP: atm ×12, romantica ×11, mna ×1.
- **Static-overlay mask (thử ngay trong doc này).** Mask = pixel trên ảnh xám 160×90 nằm trong ±10 của median thời gian ở ≥ 90 % frame, ∩ cạnh Canny của median, rồi dilate. Detection bị coi là graphic nếu ≥ 50 % box nằm trong mask.

  | Clip | Mask % khung | Detection bị mask | Logo áo bị mask nhầm |
  |---|---|---|---|
  | G | 2.5 % | 298/308 Top Notch scorebug + 33 khác ở cùng scorebug (mcp/klg/aon) | 0 |
  | A | 3.6 % | 24 (đều ở watermark) | 0 |
  | H, D, E | 4.1 / 3.5 / 2.4 % | 0 | 0 |

  Tổng: **355 FP graphic bị loại, 0 logo áo bị loại nhầm trong 16,257 detection.** Ngược lại, rule theo *vị trí cố định* (vùng góc dưới-trái) sẽ xoá nhầm 93 logo áo thật trên cầu thủ đứng góc dưới clip H. Mask theo *thời gian* an toàn hơn mask theo vị trí.

### W5. Graphic động, replay, ad break, studio

- **Quan sát trên contact sheet clip G:**
  - Overlay "TRY: PHOENIX STEINWEDE / SPONSORED BY: BARTERCARD" ở 9.0–11.3 s.
  - Thanh "TRY" trên scorebug.
  - Replay slow-motion góc sau cột ở 6.0–7.0 s, mờ mạnh.
  - Lower-third tên cầu thủ ở 19–25 s.
  - Chữ "TRY" trên LED.
- **Hệ quả:**
  - Logo trong graphic tài trợ là **broadcast sponsorship** (gói tài trợ khác với kit), không phải exposure trên áo.
  - Replay chiếu lại đúng khoảnh khắc đã được tính live.
  - Bản ghi Sky/ITV-style có ad break; logo trong quảng cáo là *paid media*, không phải sponsorship.
  - Studio pre-match, half-time và post-match có backdrop và áo của pundit.
- **Thực tế ngành.** Hiện pipeline gộp tất cả. Team-filter eval (brief) cho thấy 2/4 logo "off-kit" thật là frame replay/graphic, nên base rate của graphic-FP trong đó thấp. Nhưng clip G cho thấy *highlights* có mật độ graphic cao hơn nhiều.

### W6. Sự kiện ngắn và flicker

Bảng dưới tính trên run cấp brand ở 30 fps, bắc gap ≤ 4 frame:

| Clip | Run | Run < 0.5 s | Run < 1 s | % brand-time trong run < 1 s | Kỳ vọng % run < 1 s bị 2 fps bỏ lỡ |
|---|---|---|---|---|---|
| H | 69 | 46 | 52 | 9 % | 72 % |
| A | 54 | 35 | 44 | 35 % | 63 % |
| G | 142 | 94 | 112 | 27 % | 64 % |
| E | 65 | 55 | 59 | 24 % | 67 % |
| D (wide) | 14 | 9 | 12 | 58 % | 53 % |

- **Phần lớn run < 0.5 s dài 1–4 frame**, gồm FP, flicker, hoặc logo quay qua. Tổng union vẫn không lệch (E1) nhờ bù trừ.
- **Metric đếm sự kiện thì lệch:**
  - `segmentCount` và "số lần xuất hiện" phụ thuộc fps.
  - `longestSegmentSeconds` phụ thuộc vào gap bridging.
  - Ngưỡng tính theo giây (W1).
- **Flicker theo frame**, tức P(miss ở t | thấy ở t±1): close-up 1.4–4.7 %, wide (D) 17 %, có brand tới 100 % (aon trên D). Ở 2 fps, `gap_limit = 1.25 s` bắc qua đúng một mẫu hụt.

### W7. Motion blur và độ đọc được

- **`bradford_bulls_research/notes/Motion-blur.MD`** khảo sát kỹ các nhánh deblur (NAFNet, BSSTNet), lucky-imaging và RIFE. Nhưng **không nhánh nào nằm trong `backend/app`**: chỉ có `bradford_bulls_research/archive/frame_selector/src/frame_selector/sharpness.py` (Tenengrad) dùng để *chọn ảnh train*. Production cố ý không lọc (`frames.py:3-6`). Lý do đó đúng: lọc frame mờ sẽ làm lệch thời gian.
- **Đo:**
  - Spearman giữa Laplacian-variance của crop và confidence: H −0.03, A −0.03, D +0.06, E +0.22, G −0.23. Confidence **không** mã hoá độ nét một cách nhất quán, nên `Clarity = YOLO confidence` (`visibility.py:9`) không đại diện cho "rõ".
  - Theo quartile độ nét toàn frame (Laplacian ở 640×360), số detection/frame:
    - A: 0.11 → 1.27 → 2.28 → 3.48.
    - E: 0.79 → 0.83 → 2.85 → 7.89.
  - Conf trung bình tương ứng: A 0.40 → 0.67, E 0.44 → 0.72.
  - Tác động bị nhiễu bởi loại shot (close-up vừa nét vừa nhiều logo), nhưng hướng đi rõ: **khi blur, detector mất recall.**
- **Theo nhận thức người xem.** Logo mờ thì người cũng khó đọc. Vì vậy việc "mất recall khi blur" *có thể* gần với perception. Nhưng hiện điều này xảy ra ngẫu nhiên, không có đo lường, và không calibrate.

### W8. Decode

Bảng dưới đo decode thuần cho 26 s, chỉ lấy mẫu 2 fps, trên M4 Pro:

| Back-end | 720p (clip A) | 1080p (clip H) |
|---|---|---|
| cv2 `read()` mọi frame | 0.62 s | 1.32 s |
| **cv2 `grab`+`retrieve` (production)** | **0.24 s** | **0.50 s** |
| PyAV `thread_type="AUTO"` | 0.22 s | 0.43 s |
| PyAV `SLICE` | 1.66 s | 2.89 s |
| PyAV VideoToolbox (`HWAccel`) | 1.75 s | 3.19 s |
| ffmpeg CLI `fps=2` (SW) | 0.35 s | 0.49 s |
| ffmpeg CLI `-hwaccel videotoolbox` | 1.47 s | 2.66 s |
| Chỉ keyframe (4 keyframe / 26 s) | 0.05 s | 0.08 s |

- **Decode software chạy khoảng 50× realtime ở 1080p**, tức khoảng 1.8 phút cho trận 93 phút. Trong khi đó inference tốn khoảng 0.15 s/frame (RF-DETR) cộng 0.47 s/frame (team filter), tức **~1.9 giờ**. Decode < 2 %.
- **VideoToolbox chậm hơn** ở bài này, vì phải copy surface từ GPU về CPU và luồng là H.264 nhẹ. Không đáng tối ưu.
- **Keyframe-only không dùng được**, vì GOP khoảng 6.5 s.
- **Việc thật sự lãng phí là 3–4 pass decode** (analytics, preview, bodyseg, teamdet), cộng việc chạy detector lại ở preview.

### W9. Tổng quát hoá broadcaster

Mỗi nguồn khác nhau ở fps, kiểu graphic, có ad break hay không, và nhịp cut.

| Nguồn | Đặc điểm cần xử lý |
|---|---|
| BullsTV / YouTube | 30 fps. Scorebug đổi góc giữa các trận (G dưới-trái, H trên-trái; watermark trên-phải). Highlights cắt mỗi 3–5 s |
| Sky Sports | 25p/50i. Gói graphic riêng, wipe replay có thương hiệu. Bản ghi có ad break và studio dài |
| BBC | 50i, không có quảng cáo, có studio |
| SuperLeague+ | HLS, VFR có thể xảy ra |

Pipeline hiện không có khái niệm "broadcaster profile".

---

## 3. SOTA: các hướng hiện có

### 3.1 Tốc độ lấy mẫu và lấy mẫu thích nghi

- **Lấy mẫu đều làm estimator thời gian.** Đây là estimator Horvitz–Thompson đơn giản: không chệch cho tổng thời gian, phương sai giảm theo số episode. E1 xác nhận trên dữ liệu thật. Đây là lựa chọn của mọi hệ thống sponsor-analytics mà tài liệu công khai mô tả (1–2 fps, `bradford_bulls_research/notes/Production-System-Design.MD:51,106`).
- **Lập lịch keyframe thích nghi**:
  - Zhu et al., "Towards High Performance Video Object Detection" [PRE, arXiv:1711.11577]: adaptive key-frame scheduling, tái dùng feature giữa các keyframe.
  - ApproxDet [PRE, arXiv:2010.10754]: coi khoảng lấy mẫu là "knob" điều khiển accuracy–latency.
  - ExSample [PRE, arXiv:2005.09141]: lấy mẫu thích nghi để *tìm* sự kiện hiếm trong kho video.

  **Phù hợp một phần.** Các phương pháp này tối ưu *mAP per-frame* hoặc *tìm kiếm*, không tối ưu ước lượng thời gian. Với tổng thời gian, E1 cho thấy lợi ích biên nhỏ (wAPE 5.3 % → 3.0 % khi lên 5 fps). Chúng chỉ đáng dùng cho **boundary refinement** (định vị đầu/cuối segment) và **re-sampling vùng mơ hồ**, như doc 03 đề xuất.

### 3.2 Motion blur

- **Benchmark độ bền.** Michaelis et al., "Benchmarking Robustness in Object Detection" [PRE, arXiv:1907.07484]: COCO-C với 15 kiểu corruption, trong đó có motion blur. Detector chuẩn tụt xuống **30–60 %** hiệu năng gốc. Huấn luyện với ảnh stylize hoá giúp tăng robustness.
- **Augmentation blur tổng hợp.** SoccerSynth-Detection [PRE, arXiv:2501.09281]: dataset tổng hợp vượt dataset thật trên ảnh có motion blur. Hướng này nghiêng về augmentation lúc train (thuộc doc 02).
- **Chọn keyframe theo độ đọc được.** Balaji et al., "Jersey Number Recognition using Keyframe Identification from Low-Resolution Broadcast Videos", MMSports'23 [PR, arXiv:2309.06285]: chọn frame có số áo đọc được trước khi nhận dạng. Đây là analog gần nhất với "logo đọc được".
- **MoSA-Det** (Sci. Rep. 2026) và **BSSTNet / NAFNet**: trích từ `bradford_bulls_research/notes/Motion-blur.MD` §3, §4, §8. **Chưa xác minh lại trong doc này** [IND].
- **Phù hợp cho dự án:**
  - *Không* deblur trong production: tốn compute MPS và thay đổi pixel trước khi "đo".
  - Nên (i) ghi lại **độ nét cục bộ** như một factor perception, (ii) augmentation blur ở training, (iii) không lọc frame.

### 3.3 Shot boundary detection (SBD)

| Phương pháp | Số liệu | Mã / licence | Phù hợp |
|---|---|---|---|
| **TransNetV2** (Souček & Lokoč) [PRE, arXiv:2008.04838] | F1: ClipShots 77.9, BBC Planet Earth 96.2, RAI 93.9 (ngưỡng 0.9 chọn trên test set, nên hơi lạc quan) | [CODE] github.com/soCzech/TransNetV2, **MIT**, có bản inference PyTorch | **Chọn.** Chạy trên frame 48×27 nên rất rẻ. Bắt được dissolve và wipe |
| **AutoShot** (Zhu et al., CVPRW 2023) [PR, arXiv:2304.06116] | Hơn TransNetV2 4.2 % F1 trên SHOT; +1.1/+0.9/+1.2 trên ClipShots/BBC/RAI | [CODE] github.com/wentaozhu/AutoShot, MIT. Weight nằm trên Baidu Pan (khó tải) | Dự phòng. Lợi ích nhỏ, phân phối weight bất tiện |
| **PySceneDetect** `AdaptiveDetector` / `ContentDetector` | Không có benchmark chuẩn | [CODE] BSD-3 | Fallback CPU. Cần tune threshold theo broadcaster |
| ffmpeg `scdet`; rule HSV của team tracker | Đo ở trên: bất đồng 5× | – | Không đủ tin cậy |
| PERSIST (arXiv:2608.29287) | Search trả về là preprint mới về SBD | – | **Chưa xác minh**, không dùng |

### 3.4 Phân loại shot và góc camera

- **SoccerNet-v2** (Deliège et al., CVPRW 2021) [PR, arXiv:2011.13367]: khoảng 300k annotation trên 500 trận. Có task *camera shot segmentation* (13 lớp camera, ví dụ main camera, behind goal) và *replay grounding*. Cung cấp taxonomy và chứng minh task khả thi. Domain là bóng đá, không có weight rugby.
- **CNN cho 4 lớp shot** (long / medium / close-up / out-of-field): Applied Sciences 2019 [PR, doaj.org/article/639e93fb2863400ca22772f9e32b73e3], accuracy tối đa 94.07 %. Cho thấy 4 lớp thô là dễ.
- **Zero-shot bằng CLIP/SigLIP.** MovieCLIP [PRE, arXiv:2210.11065] gán nhãn shot bằng cách trung bình similarity của các frame trong shot. Prompt ảnh hưởng mạnh.
- **Lựa chọn cho dự án.** SigLIP đã có sẵn trong `teamid`. Chạy zero-shot để bootstrap, sau đó linear probe trên khoảng 300 shot label bằng tay. Thêm feature rẻ: tỉ lệ cỏ (HSV xanh), chiều cao median của box người (đã có từ YOLO person), có/không scorebug (từ mask).

### 3.5 Replay và wipe

- **Cổ điển.**
  - Pan, Li & Sezan 2002: phát hiện replay bằng logo trong transition.
  - "Matching logos for slow motion replay detection in broadcast sports video", ICASSP 2012 [PR, DOI 10.1109/ICASSP.2012.6288154]: 28 kiểu logo-transition, 6 môn, 3,907 phút.
  - Phân loại replay bằng local octa-pattern + ELM [PR, FITEE, DOI 10.1631/FITEE.2000414].
  - Hạn chế đã biết: mỗi broadcaster dùng wipe khác nhau, có nơi không dùng wipe.
- **Học sâu.** SoccerNet-v2 replay grounding: CALF đạt 41.8 Average-AP. Đây là bài toán *ghép replay với action gốc*, khó hơn nhu cầu của dự án.
- **Lựa chọn.** Wipe-template theo broadcaster (2–3 mẫu mỗi broadcaster) chạy trên thumbnail ≥ 10 fps, cộng lớp "replay" của shot classifier, cộng cue slow-motion (frame lặp/nội suy, chuyển động trong shot thấp). Rẻ, giải thích được, và khớp yêu cầu "verify mọi bước".

### 3.6 Graphic, overlay, scoreboard, watermark

- **Persistence của cạnh và pixel tĩnh:**
  - EUSIPCO 2009 [PR]: TV-logo trong vùng tĩnh của cạnh trung bình thời gian; kiểm tra persistence ≥ 70 % edge pixel sống sót.
  - ICME 2006 [PR]: tích luỹ gradient theo thời gian.
  - Patent US8396302B2, US10169655 [IND]: overlay bán trong suốt và kiểm tra hội tụ.

  Thí nghiệm W4 ở trên là bản tối giản của hướng này: loại 355 FP, 0 xoá nhầm.
- **Scorebug thay đổi vị trí.** SPIE 2020 [PR, DOI 10.1117/12.2575834]: "almost every broadcast sports video contains a different SB". Cần học template theo video, không hard-code vị trí.
- **OCR:**
  - Apple Vision (`VNRecognizeTextRequest`) qua `ocrmac` [CODE, MIT, PyPI 1.0.1]: chạy native trên Mac, không cần GPU CUDA.
  - Dùng để phát hiện overlay động có chữ ("SPONSORED BY", "TRY", lower-third) và đọc tên sponsor trong overlay. Overlay đó là **một dòng doanh thu riêng** của club/giải.
- **Dataset scorebug:** Roboflow Universe "soccer scoreboard detection" [IND, CC BY 4.0]: 1 lớp, nhỏ, không mô tả. Chỉ dùng làm seed.
- **Open-vocabulary detector** (OWLv2, Grounding DINO, YOLO-World) với prompt "TV graphic / scoreboard": *chưa kiểm chứng* trong doc này.

### 3.7 Live, replay, highlights: thực tế ngành

- **Không tìm thấy chuẩn công khai** quy định replay trong broadcast được tính hay không. Các nguồn:
  - Nielsen [V] mô tả quy trình: AI bắt exposure → trọng số / chiết khấu theo "QI score" độc quyền → audience × ad rate. Không nêu cách xử lý replay.
  - YouGov Sport [V]: highlights, delayed broadcast và magazine show là **exposure bổ sung với audience khác**. Live thường có audience lớn nhất.
  - API4AI và Shikenso [V, marketing]: tuyên bố "điều chỉnh replay / slow-mo để không đếm trùng", không công bố công thức.
  - ExposureEngine (Sarkhoosh et al.) [PRE, arXiv:2510.04739; DOI 10.1109/ISM66958.2025.00059]: OBB logo trên bóng đá Thuỵ Điển, mAP@0.5 0.859. **Không** nêu cách xử lý replay hay fps.
  - Literature review của dự án (`bradford_bulls_research/notes/deep-research/.../exposure_effectiveness_evidence.md:139-142`): không có nghiên cứu so sánh trực tiếp live và replay.
- **Kết luận thực dụng.** Replay *là airtime thật*, nên loại bỏ hoàn toàn thì thiếu cơ sở. Nhưng cộng chung vào live thì không minh bạch. Chuẩn hợp lý nhất là **báo cáo tách riêng** live, replay và graphic, rồi để club/sponsor chọn trọng số. Điều này khớp với concern #2: club không tin công thức.

### 3.8 Decode trên Mac

- **PyAV** hỗ trợ `hwaccel=HWAccel("videotoolbox")` trong wheel ([CODE] `examples/basics/hw_decode.py`). Có issue với H.265 raw (PyAV #1908).
- **FFmpeg VideoToolbox** hỗ trợ H.264, HEVC và ProRes, không hỗ trợ AV1. Đây là điểm cần lưu ý nếu YouTube trả về AV1.
- **Đo W8:** decode SW đa luồng nhanh hơn HW ở bài toán lấy mẫu thưa.

---

## 4. Giải pháp đề xuất

### 4.1 Kiến trúc

```
                   ┌──────────────── PASS 0: STRUCTURE (mới, rẻ) ─────────────────┐
video ─► PyAV decode (thread AUTO, PTS) ─► thumbnails 48×27 & 160×90 @ native fps   │
   │                                        ├─ TransNetV2 → shot list [t0,t1)        │
   │                                        ├─ static-overlay mask (cửa sổ trượt)    │
   │                                        ├─ wipe-template match → replay brackets │
   │                                        └─ SigLIP 3 keyframe/shot → shot class   │
   │                                                                                 │
   └─► PASS 1: ANALYTICS @2 fps theo lưới thời gian PTS (t = k/2 s, frame gần nhất) │
          detector → (mask: box ≥50 % trong mask → context=graphic)                 │
                   → OCR band trên/dưới khi shot-class ∈ {graphic, có chữ}           │
                   → context ∈ {live, replay, graphic, studio, ad} theo shot         │
          → team filter / pose (doc 04/05) → reset tracker ở cut                     │
   PASS 2: AGGREGATE: brand-presence theo (brand × context × shot), Δt = PTS thật   │
```

### 4.2 Các thành phần

**C1. Sửa thời gian (bắt buộc, làm trước). Effort khoảng 2 ngày.**

- `probe`: lấy `stream.duration`/`time_base` và `avg_frame_rate` từ PyAV (hoặc ffprobe). Cảnh báo khi |frame_count/fps − duration| > 2 %. Ghi `field_order`: nếu interlaced thì deinterlace bằng `bwdif` (filter của ffmpeg/PyAV).
- `iter_sampled_frames`: decode bằng PyAV `thread_type="AUTO"` (đo: nhanh bằng hoặc hơn cv2). Chọn frame có **PTS gần nhất với k·0.5 s**, bỏ cách `idx % step`, rồi yield `(pts_seconds, frame)`. Với 25 fps, kết quả là đúng 2.000 fps. Với VFR, không bị trôi.
- **Hợp đồng với hạ nguồn.** Mỗi mẫu mang `dt_i = t_{i+1} − t_i` (thực). `exposure.py` và facts dùng `dt_i`, không dùng `1/sample_fps`.
- Sửa `docs/12:76-77` (về `grab()`).

**C2. Estimator bất biến theo fps (phối hợp với doc 07).**

- Metric chính là `screen_time[brand, context] = Σ_i dt_i · 1[brand có trong frame i, context]`. Kèm `quality_time = Σ_i dt_i · max_vis`.
- Segment chỉ dùng cho mô tả: run cấp brand, bắc gap ≤ 1.0 s (theo giây, không theo Δt), **cắt ở shot boundary**. Không dùng track ID.
- Mọi ngưỡng "tối thiểu" phát biểu theo **số mẫu**, ghi rõ fps trong báo cáo.
- Báo **khoảng tin cậy** cấp brand bằng block-bootstrap theo shot (khoảng 1,000 lần, vài giây CPU).
- E1 cho thấy bias −0.1 %, wAPE 5.3 % trên 130 s cho estimator union *không* có brand vote của tracker; bản ship (có vote) đo −4.0 %, xem §8.2. Doc 03 có HMM làm phiên bản nâng cao.

**C3. Static-overlay mask (guard #1 của team-filter v3). Effort khoảng 2 ngày.**

- Rolling median và độ ổn định trên ảnh xám 160×90 ở 2 fps, cửa sổ **120 s**, cập nhật mỗi 10 s. Cửa sổ trượt để chịu được scorebug ẩn/hiện, đổi vị trí và replay.
- Pixel được giữ khi ổn định ≥ 0.9 **và** có cạnh. Morphology như trong W4.
- Detection có ≥ 50 % diện tích box trong mask thì được gán `context=graphic`.
- Chi phí khoảng 0 so với detector.
- Thêm "graphic memory": template của vùng mask (scorebug, watermark) được lưu vào **broadcaster profile**, dùng lại cho trận sau và cho khoảng đầu trận khi cửa sổ chưa đủ dài.

**C4. Shot boundary bằng TransNetV2. Effort khoảng 2 ngày.**

- PyTorch inference trên MPS (fallback CPU), input 48×27 ở native fps. Thumbnail được tạo ngay trong lúc decode của pass 0.
- Ngưỡng 0.5 cho cut. Kết quả `shots.json` được lưu cạnh analysis.
- **Ngay lập tức:**
  - (i) Reset `_IoUTracker` và state team ở cut thật.
  - (ii) Thay rule `_scene_changed` trong `teamid/tracker.py:119-129` bằng tra cứu shot list. Việc này tránh 3/9 cut giả ở 2 fps trên G.
- **Dự phòng:** PySceneDetect `AdaptiveDetector` ở native fps.

**C5. Phân loại shot. Effort khoảng 3 ngày, cộng 2 giờ label.**

- Lớp: `wide_play`, `tight_play` (mid/close-up trong trận), `replay`, `crowd_bench`, `studio`, `fullscreen_graphic`, `advert`.
- Feature:
  - SigLIP image embedding của 3 keyframe (25 %, 50 %, 75 % của shot), lấy trung bình.
  - Tỉ lệ cỏ.
  - Số người và chiều cao median của box người.
  - Scorebug có mặt hay không (từ C3).
  - Thời lượng shot.
  - Score slow-motion: tỉ lệ cặp frame gần trùng nhau trong shot.
- Bootstrap bằng zero-shot prompt, sau đó **logistic regression** trên khoảng 300 shot label bằng tay. Mỗi shot khoảng 5–10 s để xem, nên khoảng 1.5–2 giờ label.
- Chi phí: trận 80–100 phút có khoảng 120–400 shot. Đó là < 1,200 embedding SigLIP, vài chục giây trên MPS.

**C6. Replay. Effort khoảng 2 ngày, cộng 30 phút label mỗi broadcaster.**

- Wipe-template: owner cắt 2–3 wipe mẫu của mỗi broadcaster (BullsTV, Sky, SL+). So khớp NCC trên thumbnail 160×90 ở 10 fps, vì wipe kéo dài khoảng 0.3–1 s và 2 fps sẽ bỏ lỡ.
- Replay = shot nằm giữa một cặp wipe, **hoặc** `p(replay)` > 0.8 từ C5, **hoặc** slow-mo score cao trong một shot không có scorebug.
- Dự phòng cho broadcaster không dùng wipe: chỉ dùng C5 và cue slow-mo.

**C7. OCR cho graphic động. Effort khoảng 2 ngày.**

- Apple Vision qua `ocrmac`, chạy trên frame 2 fps nhưng **chỉ ở band trên 20 % và dưới 25 %**, và chỉ khi có dấu hiệu chữ mới xuất hiện (cạnh tăng đột ngột trong band).
- Ghi lại sự kiện "broadcast sponsor overlay" (ví dụ "SPONSORED BY: BARTERCARD") như **một loại tài sản riêng**. Detection logo nằm trong box chữ OCR được gán `context=graphic`.
- Chi phí chưa đo. Ước tính vài chục ms/ảnh band trên Apple Silicon, tức < 5 phút/trận (cần xác minh).

**C8. Blur và độ đọc được (feature, không phải filter). Effort khoảng 1 ngày.**

- Mỗi detection ghi `f_sharp` = Tenengrad hoặc Laplacian-variance trên crop **được resize về 64×32** để chuẩn hoá theo kích thước, cộng blur toàn frame.
- Không đưa vào VQS cho tới khi doc 06 calibrate với rating của người. Đây là input cho concern #3.
- Phần training (augmentation blur) thuộc doc 02.

**C9. Một lần decode cho mọi pass. Effort khoảng 1–2 ngày, ưu tiên thấp.** Preview, bodyseg và teamdet đọc từ cùng iterator, hoặc từ một cache thumbnail và frame. Lợi ích chính là sự nhất quán (preview dùng chung nhãn context và team), không phải tốc độ.

**Không làm.**
- Deblur hay frame interpolation trong production: tốn compute và làm thay đổi phép đo.
- Lấy mẫu thích nghi cho tổng thời gian: E1 cho thấy lợi ích nhỏ. Chỉ dùng boundary refinement nếu báo cáo cần "số lần xuất hiện" hoặc "segment dài nhất" chính xác.
- Tăng fps toàn cục.

### 4.3 Chính sách báo cáo context

| Context | Tính vào kit exposure? | Báo cáo |
|---|---|---|
| live (wide/tight/crowd trong trận) | Có | Dòng chính |
| replay | **Tách riêng**. Mặc định *không* cộng vào dòng chính, nhưng hiển thị cạnh | "Replay airtime", club chọn trọng số |
| graphic (scorebug, watermark, overlay) | Không | "Broadcast graphics" (nếu là logo sponsor thật trong overlay, ghi là tài sản broadcast) |
| studio | Không vào kit match exposure | Dòng riêng |
| advert | Không bao giờ | Loại |
| highlights (nguồn khác) | Không trộn với broadcast | Báo cáo theo kênh, audience riêng |

### 4.4 Chi phí compute trên M4 Pro (trận 93 phút, 30 fps, 1080p)

| Hạng mục | Chi phí | Cơ sở |
|---|---|---|
| Decode pass 0 + thumbnail ở native fps | ~3–5 phút | Đo: cv2 read 590–1,260 fps |
| TransNetV2 | chưa đo; ước vài phút | Model nhỏ, input 48×27 (**cần đo**) |
| Mask, wipe NCC, SigLIP mỗi shot | < 2 phút | 160×90; < 1,200 embedding |
| OCR band | < 5 phút (ước) | **cần đo** |
| **Tổng pass 0** | **~5–10 phút**, tức < 10 % job hiện tại (~1.9 h) | |
| Pass 1 | Không đổi (2 fps); bớt FP graphic | |

### 4.5 Rủi ro

- **Static mask có thể xoá logo cố định thật**, ví dụ LED hoặc biển quanh sân ở camera cố định khi camera đứng yên lâu. Ở Odsal, biển LED có thể mang sponsor Bradford. Giảm thiểu:
  - (i) Cửa sổ 120 s; camera broadcast hiếm khi đứng yên lâu như vậy.
  - (ii) Không thể chỉ mask detection nằm ngoài box người, vì brief đo 18/22 FP scorebug nằm *trong* box người. Điều kiện đúng là "trong mask **và** box logo đứng yên ở cùng toạ độ ≥ N mẫu". Logo áo luôn di chuyển, logo trên graphic thì không.
  - (iii) Audit 300 detection (guard #7).
- **TransNetV2 chưa được đánh giá trên rugby.** Cut cận cảnh trắng → trắng có thể khó. Cần E2.
- **Replay không có wipe** (SL+, YouTube re-edit). Phải dựa vào C5, có thể đạt recall < 0.9.
- **Chính sách replay** là quyết định thương mại, không phải kỹ thuật. Cần club đồng ý.

---

## 5. Kiểm chứng

| ID | Thí nghiệm | Dữ liệu và label | Metric | Ngưỡng chấp nhận |
|---|---|---|---|---|
| E1 | Bất biến theo fps (lặp lại thí nghiệm của doc này trên ≥ 10 clip và một đoạn full match 10 phút ở 30 fps) | Không cần label; chỉ chạy detector 30 fps (~15 phút MPS cho 10 phút video) | Bias và wAPE cấp brand: 2 fps so với 30 fps; độ lệch giữa `--fps 1/2/3` | \|bias\| ≤ 2 %; wAPE ≤ 5 % trên 10 phút; báo cáo ở 1, 2, 3 fps lệch nhau ≤ 3 % |
| E2 | SBD | Label cut trên 30 phút full match (Castleford) + 10 phút highlights: ~1 giờ label (đánh dấu frame cut trên contact sheet hoặc trình phát) | F1 hard cut (dung sai ±2 frame); recall gradual/wipe | F1 hard ≥ 0.95; recall gradual ≥ 0.8; trên clip G bắt ≥ 12/13 |
| E3 | Shot class + replay | 300 shot từ ≥ 3 trận/2 broadcaster: ~2 giờ | Macro-F1; recall/precision replay; confusion live↔replay | Macro-F1 ≥ 0.85; replay recall ≥ 0.9, precision ≥ 0.85 |
| E4 | Static/overlay mask | 5 clip hiện có + 3 trận khác; audit 300 detection ngẫu nhiên bị mask + 300 không bị mask: ~1 giờ | Recall FP graphic; tỉ lệ logo áo bị mask nhầm | Recall graphic FP ≥ 90 % (hiện 331/359 = 92 % trên G); logo áo bị mask nhầm ≤ 0.5 % |
| E5 | Timestamp | clip_005, file VFR, nguồn 25/50 fps tổng hợp (ffmpeg `-r 25`) | \|duration báo − duration thật\|; khoảng cách mẫu | ≤ 0.5 %; mọi nguồn cho đúng 2.000 ± 0.01 mẫu/s |
| E6 | OCR overlay | 50 overlay có chữ (lower-third, sponsor) | Recall sự kiện overlay; độ đúng tên sponsor | Recall ≥ 0.9; tên đúng ≥ 0.9 |
| E7 | Blur factor vs perception | Dùng chung bộ rating của doc 06 | Spearman(f_sharp, "đọc được") | ρ ≥ 0.5 thì mới đưa vào VQS |

**Tổng label khoảng 6 giờ.** Mọi tập test lấy từ trận **ngoài M01–M08** và ít nhất 2 broadcaster.

---

## 6. Lộ trình 3 tháng

| Tuần | Việc | Phụ thuộc |
|---|---|---|
| 1 | C1 (PTS, duration, `dt_i`, deinterlace) + E5. Sửa `docs/12` | Không |
| 1–2 | C2 phối hợp doc 07: union/presence là metric chính, ngưỡng theo mẫu, CI bootstrap. Chạy E1 | Doc 07 (định nghĩa giây), doc 03 (bỏ track-ID trong exposure) |
| 2–3 | C3 static mask + guard "trong box người" + broadcaster profile. Chạy E4 | Doc 04 (guard #1 của team-filter v3) |
| 3–4 | C4 TransNetV2, reset tracker/team ở cut. Label và chạy E2 | Doc 03, doc 04 (thay `_scene_changed`) |
| 5–6 | C5 shot classifier (SigLIP + probe), C6 replay wipe. Label và chạy E3 | Doc 04 dùng chung SigLIP |
| 6–7 | C7 OCR overlay, context tagging trong output/Excel | Doc 08 (dòng "broadcast graphics", chính sách replay) |
| 7 | Họp club: chốt chính sách replay/graphic/studio (§4.3) | Doc 08 |
| 8 | C8 f_sharp. Chạy E7 cùng doc 06 | Doc 06 |
| 9–10 | Kiểm thử chéo broadcaster: lấy 1 trận Sky/BBC hoặc SL+ (25/50 fps), tạo profile, chạy E1–E4 | Doc 09 (framework đánh giá) |
| 11 | C9 hợp nhất decode (tuỳ chọn) | Không |
| 12 | Đóng băng, viết phần dissertation | – |

---

## 8. Đã triển khai và đo lại (2026-11-27)

Nhánh `feat/ingest-sampling-structure`. Script đo: `bradford_bulls_research/notes/2026-11-27-doc01-ingest-measurements/` (README liệt kê từng script). Dữ liệu: `bradford_bulls_data/results/doc01_ingest_2026-11-27/`. Vẫn 5 clip held-out A, D, E, G, H (130 s, ngoài M01–M08), detector `rfdetr_matchsplit_r896`. Toàn bộ §8 đã được một agent review độc lập; các số dưới đây là bản **sau** khi sửa theo review (§8.8).

### 8.1 Thành phần đã làm

| Thành phần | Code | Trạng thái |
|---|---|---|
| C1 thời gian | `ingest.py` (PyAV: duration theo stream, cảnh báo khi `nb_frames` lệch, interlaced nếu có frame mang cờ trong 30 frame ở đầu hoặc giữa file); `frames.py` (`PtsClock`: đồng hồ đơn điệu; PTS thiếu → nối tiếp và neo lại khi PTS thật xuất hiện; lùi > `PTS_RESET_SECONDS` → rebase, lùi nhỏ → kẹp, không dời đồng hồ; `FrameSampler`: frame có PTS gần lưới k/fps nhất, deinterlace `bwdif`; `sample_durations`: dt thật trừ "lỗ", tối đa `SAMPLE_MAX_HOLD_SECONDS` = 5 s mỗi mẫu) | Xong. Lỗ chỉ ghi nhận ở MPEG-TS/HLS khi nhảy > 1 s; **upload hiện chỉ nhận .mp4/.mov/.avi/.mkv nên đường này chưa dùng tới**. Ở MP4/MKV khoảng trống = hình đang giữ, chặn ở 5 s; phần dư ghi trong `sampling.longHolds` [SL: chính sách, chưa đo trên bản ghi stream thật, 01b B20] |
| C2 estimator | `exposure.py`: screen time = Σ dt_i theo brand (union), segment theo brand, nối khoảng vắng ≤ `SEGMENT_GAP_SECONDS` = 1 s, cắt ở cut; bỏ `MIN_SEGMENT_SECONDS` | Xong. Trọng số 0.5/1.0/1.2 giữ nguyên (doc 07). CI để doc 07 làm (01b B9) |
| C3 mask graphic | `overlay.py` + `structure.py`: mask trên thumbnail xám 160×90 ở 2 fps, cửa sổ 120 s, bước 10 s; tag `context="graphic"` khi ≥ 50 % box trong mask **và** box cùng chỗ (IoU ≥ 0.7) cộng lại ≥ `OVERLAY_MIN_STATIC_SECONDS` = 1 s màn hình | Xong. Tag trên **mọi** detection, kể cả cái team filter đã loại; kết quả ở `broadcastGraphics`, không vào EMV, trừ khỏi body zone |
| C4 shot cut | `shots.py` (TransNetV2 streaming, test khoá tương đương windowing upstream với n = 1, 24, 49, 50, 51, 137) + `structure.py` (thread nền, CPU; model nạp ở main thread). Ở mỗi cut: reset `_IoUTracker` và vote team | Xong. Ngưỡng 0.3. Chờ tối đa `STRUCTURE_MAX_WAIT_SECONDS` (120 s) mỗi mẫu, quá thì tắt cut cho job và ghi `structure.error` |
| C8 độ nét | `sharpness.py`: `f_sharp` = Laplacian-var trên crop 64×32; lưu trong facts (`sharp`) | Xong, chỉ ghi lại, chưa vào VQS |
| An toàn | Lỗi ở pass 0 không làm hỏng job (`finish_structure`); thread dừng khi job lỗi; trạng thái torch toàn cục (seed, deterministic, cuDNN, env MPS) được trả lại sau khi nạp TransNetV2 | Xong, có test |
| Sửa tài liệu | `docs/12` (grab), `docs/03`, `docs/05`, `docs/09`, `.env.example`, `backend/README.md` | Xong |
| C5, C6, C7, C9 | — | Chưa làm, xem [01b](01b-ingest-backlog.md) |

### 8.2 E1: bất biến theo fps [ĐO-DA]

Chuẩn là cùng pipeline ở 30 fps ("chân lý của detector", không phải của người). Mỗi fps chạy mọi phase qua đúng `_IoUTracker` (vote brand), `visibility.annotate` và aggregate; `dt` = bước cố định, nên E1 kiểm estimator, không kiểm `FrameSampler` (đó là E5). "Cũ" là `exposure.py` của `main`; "mới" là nhánh này (có cut và mask). Brand có ≥ 2 s trong lần chạy 30 fps của chính phương pháp (16 brand).

| fps | Cũ: total bias / wAPE | Cũ: quality bias / wAPE | **Mới: total bias / wAPE** | Mới: quality bias / wAPE |
|---|---|---|---|---|
| 10 | +3.0 % / 12.2 % | +3.0 % / 14.2 % | **−0.3 % / 3.0 %** | −0.2 % / 4.2 % |
| 5 | −6.0 % / 17.9 % | −11.0 % / 24.2 % | **−2.6 % / 5.6 %** | −2.4 % / 7.1 % |
| 3 | −10.6 % / 23.3 % | −10.5 % / 26.6 % | **−4.4 % / 7.7 %** | −2.7 % / 10.5 % |
| **2** | **+38.0 % / 39.4 %** | +19.7 % / 30.0 % | **−4.0 % / 11.0 %** | −1.1 % / 14.8 % |
| 1 | +33.5 % / 39.6 % | +51.4 % / 55.7 % | **−3.5 % / 15.9 %** | +3.3 % / 23.2 % |

- **Bias gộp:** −4.0 % ở 2 fps, CI 95 % bootstrap theo clip [−9.4 %, −1.1 %]; 1 fps −3.5 % [−8.6, −0.4]; 3 fps −4.4 % [−9.2, −1.2]. Chỉ 5 clip, nên CI rộng.
- **Bias gộp giữa 1/2/3 fps lệch nhau 0.9 điểm %, nhưng từng brand thì không** (`e1_v2.py`, một lần chạy thật = phase 0, 16 brand, clip 26 s):

  | So sánh, theo brand | Trung vị | p90 | Max |
  |---|---|---|---|
  | \|2 fps − 30 fps\| / 30 fps | 6.2 % | 20.0 % | 34.2 % |
  | \|1 fps − 2 fps\| | 18.7 % | 35.0 % | 44.6 % |
  | \|2 fps − 3 fps\| | 6.0 % | 19.1 % | 22.8 % |

  Phần lớn có lẽ là sai số ngẫu nhiên của việc lấy mẫu trên 26 s, nên sẽ nhỏ hơn nhiều trên trận 80 phút [SL: giả định, chưa tách được ngẫu nhiên và hệ thống theo brand; 01b B2]. Phần −4 % là **hệ thống**, không giảm theo độ dài.
- **Brand lọt ngoài tập ≥ 2 s:** ở 2 fps 11.5 s (10.7 % của 108 s) so với 9.8 s ở 30 fps; tập brand chọn theo 30 fps nên wAPE trên bỏ qua phần này.
- **Phần −4 % là do brand vote của `_IoUTracker`.** Ablation ở 2 fps (`e1_diag.py`):

  | Biến thể (2 fps) | bias | wAPE |
  |---|---|---|
  | Mới đầy đủ (vote, floor, cut, mask) | −4.0 % | 11.0 % |
  | Bỏ vote | **+0.0 %** | 7.1 % |
  | Bỏ floor 0.02 | −0.9 % | 6.8 % |
  | Bỏ vote, bỏ floor | +0.2 % | 6.1 % |
  | Bỏ vote, floor, cut, mask (= estimator union của §2) | −0.1 % | 5.8 % |

  Đổi `max_age` sang giây (1.0 / 1.5 / 3.0 s) hay hạ IoU 0.2 → 0.1 không đổi được bias (−3.9 % đến −4.8 %, `e1_tracker.py`): ở 30 fps box gần như đứng yên giữa hai frame nên track dài, ở 2 fps box dịch xa nên IoU không nối được. Quyết bỏ hay giữ vote cần nhãn brand của người (01b B1).

### 8.3 E2: shot boundary [ĐO-DA]

Nhãn: gán bằng cặp frame trước/sau cho mọi ứng viên (TransNetV2 p > 0.02 và 14 đỉnh frame-diff mỗi clip), cộng contact sheet 5 fps. **Một người gán (chính agent làm code), chỉ trên ứng viên**; cut mà cả hai nguồn đều sót không có trong nhãn. Tổng: 13 hard cut, 7 chuyển cảnh dần (dissolve, wipe logo Super League vào/ra replay). Clip H không có cut.

| Phương pháp | Hard cut | Dần | Cut giả | Precision (hard + dần) | F1 hard |
|---|---|---|---|---|---|
| TransNetV2, ngưỡng 0.5 (mặc định upstream) | 11/13 | 6/7 | 1 | 0.94 | 0.89 |
| **TransNetV2, ngưỡng 0.3 (chọn)** | **12/13** | **7/7** | **1** | **0.95** | **0.94** |
| TransNetV2, ngưỡng 0.1 | 12/13 | 7/7 | 7 | 0.73 | 0.82 |
| Rule cũ của team tracker @30 fps | 11/13 | 4/7 | 9 | 0.62 | 0.72 |
| Rule cũ @2 fps (dung sai ±1 s) | 13/13 | 6/7 | 7 | 0.73 | 0.84 |

- Ngưỡng 0.3 chọn trên chính tập này; 12/13 có CI 95 % khoảng [0.64, 0.99]. **Kết luận: TransNetV2 tốt hơn rule cũ rõ rệt (ít cut giả hơn 6–8 lần), còn ngưỡng F1 ≥ 0.95 của §5 thì chưa kết luận được.** Precision tính chung hard + dần.
- Cut bị sót: G 2.33 s (p = 0.04, đổi góc máy, cùng màu áo trắng). Cut giả: D 4.43 s.
- **Hiệu chỉnh W3:** clip G có 6 hard cut + 1 dissolve, không phải "≈ 13" (contact sheet 3 fps đếm nhầm cả pan nhanh).
- Tốc độ: TransNetV2 không chạy được trên MPS (BatchNorm3d không có kernel MPS, crash). CPU M4 Pro ~150 frame/s. Chạy 15 fps nhanh gấp đôi nhưng mất 1 hard cut, thêm 1 cut giả, nên giữ native fps.

### 8.4 E4: mask graphic tĩnh — pilot [ĐO-DA]

Đo lại sau khi đổi điều kiện "đứng yên" sang **giây** (`e4_v2.py`), ở 30 fps và ở 2 fps (trung bình mọi phase):

| Clip | Detection / phase (30 → 2 fps) | Trong mask (30 / 2 fps) | **Tag graphic (30 / 2 fps)** | Ở đâu |
|---|---|---|---|---|
| G | 4,019 → 268 | 343 / 22.9 | **323 / 21.7** | badge St Helens trên scorebug (top_notch, mcp, klg) |
| A | 1,404 → 94 | 23 / 1.5 | **0 / 0** | — |
| D, E, H | 10,978 → 732 | 2 / 0.1 | 0 / 0 | — |

- **Không còn phụ thuộc fps:** tỉ lệ tag *trong số detection nằm trong mask* ở G là 94 % ở 30 fps và 95 % ở 2 fps. Mẫu số này bỏ qua detection scorebug mà mask không phủ; so với cả vùng scorebug (~340 detection badge ở 30 fps, đếm bằng mắt ở vòng đầu) thì 323/340 ≈ 95 %. Trước khi sửa, điều kiện đếm theo số mẫu (≥ 3) cho 15 tag ở A ở 30 fps nhưng 0 ở 2 fps.
- **Watermark "BULLS TV" ở A giờ không được tag ở fps nào.** Các nhầm lẫn trên watermark chỉ cộng lại ~0.75 s / 26 s (~1.5 detection ở 2 fps), dưới ngưỡng 1 s. Hạ ngưỡng sẽ tag nhầm logo áo thật nằm dưới watermark (thấy rõ trên crop của clip A). Nhầm lẫn này đi vào EMV nhưng nhỏ; xem 01b B13.
- **Độ chính xác:** 24/24 crop lấy đều từ các detection bị tag đều là graphic. 0/24 chỉ cho cận trên 95 % ≈ 12 % số detection bị tag là nhầm, tức ≤ 0.2 % tổng detection. Đây là **pilot**: một đài (BullsTV), clip 26 s nên cửa sổ 120 s chưa bao giờ trượt, chưa có audit 300 + 300 của §5. **Chưa nghiệm thu E4.**

### 8.5 E5: thời gian và metadata [ĐO-DA]

File thử tạo từ clip H bằng ffmpeg (`e5_v2.py`). "Nội dung" là số giây có hình thật; Σdt là tổng thời gian các mẫu đại diện.

| File | Nội dung | Cũ: duration / Σdt sai | **Mới: duration / số mẫu / Σdt sai** | Khoảng cách mẫu (std / max) | Lỗ |
|---|---|---|---|---|---|
| CFR 25 fps | 26.08 s | 26.08 / **+5.4 %** | 26.08 / 53 / **0.00 %** | 0.020 / 0.52 s | 0 |
| CFR 50 fps | 26.00 s | 26.00 / 0.0 % | 26.00 / 52 / 0.00 % | 0 / 0.50 s | 0 |
| 29.97 fps | 26.03 s | 26.03 / −0.1 % | 26.03 / 53 / 0.00 % | 0.005 / 0.50 s | 0 |
| 1080i25 (tff) | 26.00 s | 26.00 / **+5.8 %** | 26.00 / 52 / 0.00 %, deinterlace | 0.020 / 0.52 s | 0 |
| VFR, bỏ ngẫu nhiên 20 % frame (MP4) | 26.00 s | 26.03 / +1.9 % | 26.00 / 52 / 0.00 % | 0.024 / 0.57 s | 0 |
| MP4, hình đứng 3 s (5–8 s) | 26.00 s | 26.00 / +1.9 % | 26.00 / 47 / 0.00 % | 0.375 / 3.07 s | 0 |
| MPEG-TS, mất 5 s nội dung | 21.00 s | 25.93 / 0.0 %, nhưng timestamp sau lỗ sai 5 s | 25.93 / 44 / **0.00 %** | 0.678 / 4.97 s | 1 |
| MPEG-TS, PTS reset ở 13 s | 26.00 s | 13.00 / 0.0 % | probe 13.00; sampler 26.00 / 52 / 0.00 % | 0 / 0.50 s | 0 (1 rebase) |
| clip_005 (edit list) | 6.00 s | **7.53 (+25.6 %)** / 0.0 % | 6.03 / 12 / 0.00 % | 0 / 0.50 s | 0 |

- Σdt = 0.00 % một phần là theo định nghĩa (tổng các khoảng = độ dài timeline trừ lỗ). Cái E5 thật sự kiểm là: số mẫu = ⌈2·T⌉, khoảng cách mẫu đúng 0.5 s khi nguồn đều, lỗ TS bị trừ, PTS reset được nối, và MP4 giữ hình được tính.
- Với file PTS reset, `probe` vẫn báo 13 s (duration của container); kết quả cuối dùng `end_time` của sampler (26 s). Với file TS mất 5 s, `videoDurationSeconds` báo 25.93 s (độ dài timeline) dù chỉ có 21 s hình; số giây hở nằm ở `sampling.holeSeconds`.
- Hai file TS chỉ kiểm được bằng script: upload hiện không nhận `.ts`. Bản ghi stream thường được remux sang MP4/MKV, khi đó khoảng hở được coi là hình giữ và bị chặn ở 5 s mỗi mẫu.
- bwdif trên 25i: combing 4.62 → 1.15, sampling 1.2 → 1.3 s / 26 s video. Tác động lên recall **chưa đo** (01b B8).

### 8.6 Chi phí và tác động lên số báo cáo [ĐO-DA]

- **Thời gian chạy** (orchestrator thật, DB tạm, clip G 1080p, team filter bật, tắt video overlay; 2 lần mỗi cấu hình): 42.8–43.0 s không có structure pass, 44.3–44.5 s có (+3.5 %). Pass 0 tự nó 8.6–9.3 s nhưng chạy song song trên CPU. Analytics không phải chờ ở clip này; trên trận đầy đủ hoặc máy CUDA (analytics nhanh hơn, TransNetV2 vẫn CPU) thì chưa biết [SL, 01b B2].
- **Graphic:** trên G, 21 detection Top Notch trên scorebug (10.5 s) giờ nằm ở `broadcastGraphics`. Trước khi sửa thứ tự (tag sau team filter) chỉ có 11.
- **Số báo cáo đổi thế nào** (`emv_before_after.py`, 2 fps, phase 0 = đúng các frame production lấy):

  | Clip | Giây cũ → mới | EMV (∝ quality) |
  |---|---|---|
  | A | 8.0 → 7.5 (−6 %) | −3 % |
  | D | 0 → 0 (floor 0.02 bỏ hết) | — |
  | E | 24.5 → 24.0 (−2 %) | +12 % |
  | G | 57.5 → 45.0 (−22 %) | +20 % |
  | H | 63.0 → 38.5 (−39 %) | −11 % |
  | **Tổng** | **153.0 → 115.0 (−25 %)** | **+7 %** |

  Giây giảm vì không còn cộng trùng khi nhiều cầu thủ cùng mang một sponsor. EMV có thể **tăng** vì segment cấp brand dài hơn nên nhiều segment rơi vào bậc trọng số 1.0/1.2 thay vì 0.5. Báo cáo gửi khách ngày 2026-10-28 sẽ không khớp số mới; trọng số bậc thang là việc của doc 07.

### 8.7 So với ngưỡng chấp nhận ở §5

| ID | Ngưỡng | Kết quả | Đạt? |
|---|---|---|---|
| E1 | \|bias\| ≤ 2 % ở 2 fps | −4.0 %, CI [−9.4, −1.1] (vote của tracker; không vote: 0.0 %) | Chưa, chờ 01b B1 |
| E1 | 1/2/3 fps lệch nhau ≤ 3 % | Bias gộp: 0.9 điểm %. Từng brand trên 26 s: trung vị 6–19 % | Đạt cho gộp; **chưa** cho từng brand |
| E1 | wAPE ≤ 5 % trên 10 phút full match | Chưa đo (01b B2) | — |
| E2 | F1 hard ≥ 0.95; recall dần ≥ 0.8 | 0.94 (CI rộng); 7/7 | Chưa kết luận; đạt (nhãn một người) |
| E4 | Recall FP graphic ≥ 90 %; nhầm logo áo ≤ 0.5 % | Scorebug G ≈ 95 % (323/340 ở 30 fps); watermark A 0 %; nhầm: 0/24 crop | Pilot, chưa nghiệm thu |
| E5 | Sai số ≤ 0.5 %; 2.000 ± 0.01 mẫu/s | Đạt trên 7 file tổng hợp mà upload nhận được (MP4); 2 file TS (lỗ, PTS reset) đúng nhưng chưa upload được | Đạt (file tổng hợp, MP4) |
| E3, E6, E7 | — | Chưa làm (C5, C7, C8 calibrate) | — |

### 8.8 Review độc lập (2026-11-27)

Một agent đóng vai chuyên gia video analytics review toàn bộ code và số đo. Đã sửa: tag graphic trên cả detection bị team filter loại; điều kiện "đứng yên" theo giây; nạp TransNetV2 ở main thread và trả lại cả cờ cuDNN, `warn_only`; giới hạn thời gian chờ; xử lý PTS thiếu/lùi/lỗ; tìm cùng-chỗ bằng bisect; bọc hậu xử lý pass 0; guard body zone; không chạy thread khi tắt cả hai phần; lưới thumbnail theo `floor`; đưa hằng số vào `Settings`; thêm test (windowing TransNetV2, start_time ≠ 0, B-frame libx264, đường bwdif, PTS clock, chờ quá hạn, thứ tự tag); đính chính các nhận định quá tay (bias −0.1 % trong docstring, E1 "≤ 3 %", E4 "đạt", E2 "gần đạt", nguyên nhân +38 % trong docs/05). Phần chưa sửa được đưa vào 01b.

Vòng 2 (cùng ngày) sửa thêm: chặn thời gian mỗi mẫu ở 5 s cho mọi container (`sampling.longHolds`); dừng worker khi quá hạn chờ và `join` có timeout; PTS lùi nhỏ chỉ bị kẹp, không dời đồng hồ; neo đồng hồ khi PTS xuất hiện sau các frame không có PTS; dò interlace ở đầu và giữa file; đính chính mẫu số của E4 và phạm vi của E5. Reviewer kết luận: sẵn sàng commit sau các sửa này.

### 8.9 Việc tiếp theo

Danh sách đầy đủ việc chưa làm, lý do và điều kiện xong: [01b-ingest-backlog.md](01b-ingest-backlog.md).

1. 01b B1: nhãn brand của người để quyết brand vote, rồi chạy lại E1.
2. 01b B2: một trận full match trên Mac: E1 10 phút, thời gian pass 0 trên 93 phút, mask với cửa sổ 120 s thật.
3. 01b B3: người thứ hai gán nhãn cut; chọn ngưỡng và chấm trên hai nửa khác nhau.
4. C5/C6/C7 khi có nhãn, wipe mẫu và chính sách của club.

---

## 7. Tài liệu tham khảo

**Peer-reviewed / preprint**

- [PRE] Souček, T., Lokoč, J. *TransNet V2: An effective deep network architecture for fast shot transition detection.* arXiv:2008.04838. https://arxiv.org/abs/2008.04838
- [PR] Zhu, W. et al. *AutoShot: A Short Video Dataset and State-of-the-Art Shot Boundary Detection.* CVPR Workshops 2023, pp. 2238–2247. arXiv:2304.06116. https://openaccess.thecvf.com/content/CVPR2023W/NAS/html/Zhu_AutoShot_A_Short_Video_Dataset_and_State-of-the-Art_Shot_Boundary_Detection_CVPRW_2023_paper.html
- [PR] Deliège, A. et al. *SoccerNet-v2: A Dataset and Benchmarks for Holistic Understanding of Broadcast Soccer Videos.* CVPR Workshops 2021. arXiv:2011.13367. https://arxiv.org/abs/2011.13367
- [PRE] Michaelis, C. et al. *Benchmarking Robustness in Object Detection: Autonomous Driving when Winter is Coming.* arXiv:1907.07484. https://arxiv.org/abs/1907.07484
- [PRE] *SoccerSynth-Detection: A Synthetic Dataset for Soccer Player Detection.* arXiv:2501.09281. https://arxiv.org/abs/2501.09281
- [PR] Balaji, B. et al. *Jersey Number Recognition using Keyframe Identification from Low-Resolution Broadcast Videos.* MMSports'23 (ACM MM workshop). arXiv:2309.06285. https://arxiv.org/abs/2309.06285
- [PRE] Zhu, X. et al. *Towards High Performance Video Object Detection.* arXiv:1711.11577. https://arxiv.org/abs/1711.11577
- [PRE] Xu, R. et al. *ApproxDet: Content and Contention-Aware Approximate Object Detection for Mobiles.* arXiv:2010.10754. https://arxiv.org/abs/2010.10754
- [PRE] Moll, O. et al. *ExSample: Efficient Searches on Video Repositories through Adaptive Sampling.* arXiv:2005.09141. https://arxiv.org/abs/2005.09141
- [PRE] Bose, D. et al. *MovieCLIP: Visual Scene Recognition in Movies.* arXiv:2210.11065. https://arxiv.org/abs/2210.11065
- [PRE] Sarkhoosh, M. H. et al. *ExposureEngine: Oriented Logo Detection and Sponsor Visibility Analytics in Sports Broadcasts.* arXiv:2510.04739 (DOI 10.1109/ISM66958.2025.00059). https://arxiv.org/abs/2510.04739
- [PR] *Matching logos for slow motion replay detection in broadcast sports video.* ICASSP 2012. DOI 10.1109/ICASSP.2012.6288154
- [PR] Pan, H., Li, B., Sezan, M. I. *Automatic detection of replay segments in broadcast sports programs by detection of logos in scene transitions.* ICASSP 2002. (Trích qua tài liệu thứ cấp; chưa mở bản gốc.)
- [PR] Replay/non-replay bằng local octa-pattern + ELM. *Frontiers of Information Technology & Electronic Engineering.* DOI 10.1631/FITEE.2000414. https://link.springer.com/article/10.1631/FITEE.2000414
- [PR] Phân loại shot long/medium/close-up/out-of-field bằng CNN (AlexNet-based), *Applied Sciences* 2019, 94.07 %. https://doaj.org/article/639e93fb2863400ca22772f9e32b73e3
- [PR] *Detection and localization of scorebox in long duration broadcast sports videos.* Proc. SPIE 11574 (2020). DOI 10.1117/12.2575834
- [PR] TV-logo detection bằng cạnh trung bình thời gian và persistence. EUSIPCO 2009. https://new.eurasip.org/Proceedings/Eusipco/Eusipco2009/contents/papers/1569186727.pdf
- [PR] Theo vết TV-logo bằng gradient đa phổ tích luỹ thời gian. ICME 2006. https://www.cecs.uci.edu/~papers/icme06/pdfs/0001041.pdf
- [IND] MoSA-Det (Sci. Rep. 2026), BSSTNet, NAFNet: trích từ `bradford_bulls_research/notes/Motion-blur.MD`, **chưa xác minh lại**.

**Code**

- [CODE] TransNetV2, MIT: https://github.com/soCzech/TransNetV2
- [CODE] AutoShot, MIT: https://github.com/wentaozhu/AutoShot
- [CODE] PySceneDetect, BSD-3: https://github.com/Breakthrough/PySceneDetect; docs https://www.scenedetect.com/docs/api/detectors.html
- [CODE] PyAV hardware decode example: https://sources.debian.org/src/python-av/14.2.0-1/examples/basics/hw_decode.py; issue #1908: https://github.com/PyAV-Org/PyAV/issues/1908
- [CODE] ocrmac (Apple Vision), MIT: https://github.com/straussmaximilian/ocrmac
- [CODE] Robust detection benchmark: https://github.com/bethgelab/robust-detection-benchmark

**Vendor / khác**

- [V] Nielsen, *Sponsorship Media Value Benchmarking Report.* https://www.nielsen.com/report/sponsorship-media-value-benchmarking-report/
- [V] YouGov Sport, *How to measure sports audiences accurately for sponsorship valuation.* https://yougov.com/articles/55169-how-to-measure-sports-audiences-accurately-for-sponsorship-valuation
- [V] API4AI, *Sponsorship ROI with Logo Tracking.* https://medium.com/@API4AI/sponsorship-roi-from-live-sports-feeds-bd9b686038f9
- [V] Shikenso, *Sponsorship Measurement guide.* https://shikenso.com/blog/sponsorship-measurement-how-to-measure-full-impact-and-roi
- [IND] Patent US8396302B2 (static overlay bằng edge persistence): https://patents.google.com/patent/US8396302B2/en; US10169655: https://patents.google.com/patent/US10169655
- [IND] Roboflow Universe, *soccer scoreboard detection* (CC BY 4.0): https://universe.roboflow.com/bus-door-labeling-thjz4/soccer-scoreboard-detection
- [IND] SuperLeague+ launch (IBC): https://www.ibc.org/ott-streaming/news/rugby-league-launches-streaming-service-superleague/20646

**Đo trong dự án:** brief chung (team-filter eval, Top Notch scorebug, chi phí MPS); `bradford_bulls_deliverables/artifacts/client_verification_2026-10-28/README.md` (số cut highlights, 720p so với 1080p); doc 03 và doc 07 trong thư mục này.
