# 07. Exposure aggregation — đánh giá & giải pháp

> **Tóm tắt.**
> - **Điểm yếu lớn nhất.** Con số "QualityExposure" không có đơn vị diễn giải được, và nó phụ thuộc vào một ngưỡng sai thang đo. Đo trên hai trận full-match trong DB (match1, match2, 2 fps), `VISIBILITY_FLOOR=0.02` bỏ **80–82 %** detection. Trên clip A (10 fps) con số này là 94 %.
>   - Nguyên nhân chính trên full match **không phải position factor**: median position là 0.64–0.70. Nguyên nhân là tích size × conf (median 0.031 × 0.5 ≈ 0.016) đã nằm dưới floor.
>   - Kết quả: báo cáo chỉ giữ **24 %** brand-seconds mà detector thực sự thấy (2,103 s so với 8,617 s ở match1).
> - **Các điểm yếu khác.**
>   - Trọng số 0.5/1.0/1.2 không có cơ sở. Nó rơi vào 83–85 % segment là segment một-frame, nên thực chất đo độ phân mảnh của tracker chứ không đo người xem.
>   - `MIN_SEGMENT_SECONDS=0.5` là **no-op ở 2 fps**.
>   - "Giây" được định nghĩa ba kiểu khác nhau trong cùng một báo cáo: timeline, exposure và location facts.
>   - Không có thành phần clutter.
> - **Giải pháp chọn.** Mô hình hai lớp:
>   1. **Presence** theo brand và theo thời gian: xác suất đã hiệu chuẩn, làm mượt bằng HMM (xem doc 03).
>   2. **Chất lượng** q ∈ [0,1] có thang tuyệt đối: legibility theo pixel, share-of-voice, và position mềm. Bỏ step-weight.
>   - Báo cáo ba số minh bạch: *Screen seconds*, *Clean seconds*, *Qualified episodes ≥ 1 s*. Mỗi số đi kèm **CI 95 % bằng cluster-bootstrap** trên một audit người-gán-nhãn.
> - **Chi phí.** Khoảng 6–8 ngày code, ~10–14 giờ gán nhãn interval (hai người). Compute không đáng kể: chỉ hậu xử lý.
>
> **Trạng thái 2026-11-28.**
> - Giây đếm theo brand (W5) và bỏ `min_segment` (W4) đã xong qua doc 01.
> - **Screen seconds** đã thêm (người dùng chọn): giây có mặt của brand, không ngưỡng visibility, mỗi brand một lần mỗi frame. Hiện **bên cạnh** giây và EMV hiện tại, không thay thế.
> - Trên 5 clip [ĐO-DA]: Screen 176 s so với 68,5 s giây báo cáo (Screen là detector presence; precision dưới floor chưa kiểm). Nếu bỏ floor, quality (đầu vào EMV) +59 %; thêm trọng số tuyến tính +41 %; bỏ thêm confidence +91 %.
> - Đổi số chính chờ nhãn người trên clip held-out (§5). Việc còn lại ở [07b](07b-exposure-backlog.md); kết quả ở §8.

---

## 1. Công đoạn này làm gì (code hiện tại)

Luồng: `orchestrator.py:118-145` → `exposure.aggregate_logos(all_dets, settings.sample_fps)` → `pricing.price_logos` (`pricing.py:56-68` dùng `_qualityRaw`) → `aggregate.build_analysis_result`.

| Bước | Code | Tham số |
|---|---|---|
| VQS per detection | `visibility.py:22-36`: `sqrt(area/frame)` × `exp(-d²/(0.3W)²)` × conf × OBB(=1) | — |
| Nhóm theo (brand_key, track_id) | `exposure.py:110-123` | track_id từ tracker (doc 03) |
| Bỏ detection dưới floor | `exposure.py:60-61` (`d.visibility <= floor` → `continue`, **không** cắt run) | `visibility_floor=0.02` (`config.py:266`) |
| Cắt run khi gap > 2.5·dt | `exposure.py:55,62` | 2 fps → gap_limit 1.25 s: bắc qua đúng 1 frame mất |
| Duration của run | `exposure.py:74-75`: `end = last.t + dt`, `duration = max(end-start, dt)` | — |
| Min segment | `exposure.py:76` | `min_segment_seconds=0.5` (`config.py:267`) |
| Trọng số thời lượng | `exposure.py:21-26`: <1 s → 0.5; ≤5 s → 1.0; >5 s → 1.2 | theo `bradford_bulls_research/notes/LOGOS_Exposure_Pricing_Algorithm.md` §Tầng 2 dòng 64-70 |
| Quality per segment | `exposure.py:100`: `mean_vis × weight × duration` | — |
| Tổng theo brand | `exposure.py:128-130`: `totalExposureSeconds = Σ duration` (cộng qua **mọi track**); `avgVisibilityScore` = trung bình **không trọng số** theo segment | — |
| Tổng toàn video | `aggregate.py:33-38`: `avg_vis` = trung bình không trọng số theo brand | — |
| Timeline (UI) | `timeline.py:19-55`: hợp (union) theo brand trên detection **thô**, gap ≤ max(2·dt, 0.25) = 1.0 s | không floor |
| Location facts | `orchestrator.py:151-166`: mỗi detection = `durSec = dt` | đếm theo **instance** |

Tài liệu thiết kế (`bradford_bulls_research/notes/LOGOS_Exposure_Pricing_Algorithm.md:57-61`) ghi floor **0.1** và lý do cho step-weight là "Quá ngắn, người xem khó nhớ / Sustained exposure, giá trị cao hơn". Đây là các khẳng định không kèm trích dẫn nào.

## 2. Điểm yếu

Dữ liệu đo (doc này, 2026-11-22) lấy từ `bradford_bulls_data/backend/app.db`, bảng `analyses`, cột `facts_json` + `result_json`:
- match1 `7451009139ba`: 5,880 s, 11,759 frame @2 fps, 23,415 detection.
- match2 `26d98363c4bd`: 5,608 s, 26,809 detection.
- M05 `d07164e65cce`.
- clip E `e0ed2e1c7e82`: 10 fps, tuned.

Script nằm ở `scratchpad/expo/an1.py`, `an2.py`.

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới exposure/EMV | Độ chắc chắn |
|---|---|---|---|---|
| W1 | Floor 0.02 sai thang so với VQS | Bỏ 80.0 % (match1), 81.5 % (match2), 67.9 % (M05), 94 % (clip A) | Seconds bị cắt ×4; xếp hạng brand bị méo | **Đo** |
| W2 | VQS không có thang tuyệt đối; QE ≈ 2.8 % số giây | QE/union = 0.0279 (m1), 0.0265 (m2), 0.0293 (M05) | EMV = QE × CPM… nên con số tiền là ~1/36 "giây"; không ai diễn giải được | **Đo** |
| W3 | Step-weight 0.5/1.0/1.2 không có căn cứ, và phụ thuộc tracker | 82.8 % / 84.6 % segment nhận 0.5 (61 % / 64 % số giây); 1.2 chỉ 0.3 % / 0.2 % segment | Giảm ~30–35 % QE; tách 1 run thành 2 làm mất một nửa giá trị | **Đo** + suy luận |
| W4 | `min_segment_seconds` là no-op ở 2 fps | `duration = max(end-start, dt) ≥ 0.5` (`exposure.py:75`); histogram run-length bắt đầu từ 1 frame | Tham số "chống flicker" không chống gì; ở 10 fps lại cắt mạnh: hành vi đổi theo fps. Cùng clip H, tổng shipped là 43.8 s ở 10 fps và 64.5 s ở 2 fps (doc 03 T7) | **Đo** (code + dữ liệu) |
| W5 | Cộng giây theo instance/track, không theo brand | Σ segment 2,408 s so với union 2,103 s (+14.5 %, m1); +14.1 % (m2); clip E +56 %. Khi không có floor, ở 2 fps (doc 03): 1.6× / 1.8× / 2.8× trên clip A / E / H | Over-count khi nhiều cầu thủ cùng hiện logo; có thể vượt thời lượng video | **Đo** |
| W6 | Ba định nghĩa "giây" cùng tồn tại | Timeline (raw union) 8,617 s; exposure 2,408 s; facts (instance) 11,707 s, đều trên match1 | Dashboard tự mâu thuẫn ×5; client mất niềm tin (owner concern #2) | **Đo** |
| W7 | Không có clutter / share-of-voice | Trung bình 2.9–3.2 brand/frame, p90 = 6; 27–29 % cặp (frame, brand) có >1 instance | Logo một mình và logo giữa 6 logo khác được tính như nhau; trái với Relo/YouGov/Nielsen | **Đo** (tần suất) + văn liệu |
| W8 | Confidence của detector nằm trong giá trị | `visibility.py:35`; median conf 0.49–0.54 | Train lại model là EMV đổi, dù footage không đổi | Suy luận (rõ) |
| W9 | Trung bình không trọng số | `exposure.py:130`, `aggregate.py:34-36` | Segment 0.5 s nặng ngang segment 10 s trong "avgVisibility" | **Đo** (code) |
| W10 | Không có bất định / CI | Không có trường nào | Không bảo vệ được số trước club | — |
| W11 | Kết quả nhạy với chính sách thời gian | Lấp gap ≤ 2 frame: +17 % brand-seconds; bỏ thêm singleton conf <0.5: +8–9 % | Chọn tham số "hợp lý" nào cũng xê dịch ±10–20 % | **Đo** |

### W1. Floor 0.02: nguyên nhân thực sự là thang đo, không riêng position

**Root cause.** VQS là tích ba hệ số trong [0,1] (`visibility.py:35`). Size dùng `sqrt(area/frame_area)`. Logo áo có cạnh ~30 px trên frame 1280×720 cho size ≈ 0.03. Vậy ngay cả khi logo ở chính giữa và conf = 1, VQS cũng chỉ cỡ 0.03.

**Đo được** trên match1 / match2 (percentile 10/50/90):

| Hệ số | match1 | match2 |
|---|---|---|
| size | 0.021 / 0.032 / 0.067 (cạnh ≈ 20 / 30 / 64 px nếu 1280×720) | 0.020 / 0.031 / 0.067 |
| position | 0.17 / 0.64 / 0.95 | 0.18 / 0.70 / 0.96 |
| conf | 0.23 / 0.54 / 0.87 | 0.23 / 0.49 / 0.86 |
| VQS median | 0.0092 | 0.0089 |
| VQS p99 | 0.065 | 0.060 |
| VQS max | 0.116 | 0.147 |

Phần trăm detection bị bỏ theo từng mức floor:

| floor | match1 | match2 | M05 | clip E |
|---|---|---|---|---|
| 0.002 | 9.0 % | 8.7 % | 12.1 % | 5.3 % |
| 0.005 | 29.0 % | 28.2 % | 32.9 % | 14.6 % |
| 0.01 | 53.4 % | 54.4 % | 49.3 % | 39.6 % |
| **0.02 (shipped)** | **80.0 %** | **81.5 %** | **67.9 %** | 69.2 % |
| 0.1 (design doc) | 100.0 % | 100.0 % | 99.6 % | 100 % |

**Quy nguyên nhân.** Trong số detection bị floor 0.02 loại:
- nếu đặt position = 1, chỉ **27.6 % / 21.8 %** qua được floor;
- nếu conf = 1: 34.5 % / 38.4 %;
- nếu size ×2: 33 %.

Không hệ số đơn lẻ nào "là nguyên nhân". Điều này **hiệu chỉnh** phát biểu trước đây rằng "position factor is the cause". Phát biểu đó đúng cho clip A (median position 0.137, camera wide lệch tâm), nhưng không đúng cho toàn trận. Nguyên nhân chung là: một ngưỡng tuyệt đối được đặt trên một tích không có thang chuẩn.

Hệ quả là floor hoạt động như bộ lọc "logo to + giữa khung + model tự tin", chứ không phải bộ lọc nhiễu. Việc lọc nhiễu là việc của doc 03 (presence) và doc về detector.

### W2. QualityExposure không có đơn vị

Trên ba video, QE / brand-seconds lần lượt là 0.028, 0.027 và 0.029. Một "quality second" vì vậy tương đương ~36 giây màn hình. Hệ số này nằm ở đâu là tùy ý: nó đến từ `sqrt` và thang 0.3W. Nó bị nhân thẳng vào EMV (`pricing.py:5`).

Văn liệu ngành (bradford_bulls_research/notes/deep-research-md/…, §Layer 2) yêu cầu q có nghĩa là *phần trăm* của "100 % media value". q = 1 phải ứng với một logo "tốt nhất có thể": to, rõ, một mình. Hiện tại không frame nào có q > 0.15, nên "100 %" là không thể đạt.

### W3. Trọng số 0.5 / 1.0 / 1.2

- **Căn cứ.** Tài liệu thiết kế không trích nguồn nào. Literature review của dự án (bradford_bulls_research/notes/deep-research-md/…, bảng dòng 231) kết luận chỉ có bằng chứng **chiều hướng**: Breuer & Rumpf 2012 cho thấy thời lượng tăng thì attention tăng. Blinkfire nói "one long appearance > several short". **Không có dose–response curve nào.**
- **Cách nó hỏng.**
  1. Ở 2 fps, "< 1 s" nghĩa là đúng *một* frame được lấy mẫu. Weight 0.5 vì vậy phạt mọi run một-frame. Mà 83–85 % segment là một-frame, do floor cắt lỗ chỗ và tracker đổi ID (doc 03 đo 2.1× phân mảnh). Weight đo độ phân mảnh của pipeline.
  2. Hàm bậc thang không liên tục. Run 1.0 s có giá trị 1.0 × 1.0. Tách nó thành hai run 0.5 s thì còn 2 × 0.5 × 0.5 = 0.5. Một lần ID switch làm mất 50 %.
  3. Weight 1.2 cho > 5 s là uplift, trái nguyên tắc ngành là "chỉ discount" (brief, literature review). Thực tế nó gần như không bao giờ kích hoạt: 0.2–0.3 % segment.
  4. Một hiệu ứng ngược có cơ sở là "wear-out" / burn-out: GumGum patent có "decay factor". Nghĩa là giây thứ 20 liên tục *ít* giá trị hơn giây thứ 2. Điều này ngược hẳn với 1.2.

### W4. `MIN_SEGMENT_SECONDS=0.5` là no-op ở 2 fps

`duration = max(end − start, sample_dt)` với `end = last.t + dt` (`exposure.py:74-75`). Một run một-frame có duration = dt = 0.5 s, mà `0.5 < 0.5` là False, nên run được giữ.

Dữ liệu xác nhận điều này: histogram run-length ở match1 bắt đầu từ 1 frame (2,935 segment), không có segment nào bị loại vì độ dài.

Ở 10 fps (verification pack, `README.md` §6 `--fps 10`), cùng tham số này lại bỏ mọi run < 5 frame. **Cùng một video cho kết quả khác nhau theo fps** là lỗi thiết kế. Nhận định "min_seg drops intermittent runs" trong verification pack chỉ đúng ở 10 fps.

### W5–W6. Per-instance hay per-brand, và ba định nghĩa "giây"

`totalExposureSeconds = Σ_segments duration` (`exposure.py:128`), trong đó segment được tạo **theo từng track**. Ba cầu thủ cùng mặc KLG trong 10 s cho 30 s. Verification pack đã sửa điều này trong workbook xuất ra (`export_sponsor_tracking.py:148,203-208` có "Logo-seconds (all instances summed)" tách riêng). **API/dashboard vẫn cộng.**

Trên match1, cùng một trận cho ba con số:

| Định nghĩa | Nguồn | match1 | match2 |
|---|---|---|---|
| Raw brand union (timeline) | `timeline.py` | 8,617 s | 9,539 s |
| Exposure (Σ segment, floor) | `exposure.py:128` | 2,408 s | 2,573 s |
| Exposure nếu union | — | 2,103 s | 2,256 s |
| Instance-seconds (Location Breakdown facts) | `orchestrator.py:151` | 11,707 s | 13,404 s |

Tỷ lệ cao nhất trên thấp nhất là 5.6×. Owner nói "the club distrusts the value formula"; đây là lý do dễ thấy nhất.

### W7. Không có clutter

Mỗi frame có ≥1 detection có trung bình 2.9–3.2 brand, p90 = 6 brand. Kit Bradford có ~17 sponsor, nên clutter là trạng thái thường trực chứ không phải ngoại lệ. Relo ("share of voice"), YouGov ("clutter/solus"), Nielsen ("impact factor/clutter") và GumGum patent ("more competing logos lower the score") đều có thành phần này. Cornwell et al. 2000 và Breuer & Rumpf (exclusivity) cho bằng chứng chiều hướng (bradford_bulls_research/notes/deep-research-md/…, bảng dòng 232).

### W8. Confidence trong giá trị

Conf đo độ chắc chắn *của model*, không đo độ rõ đối với người xem. Literature review cũng kết luận như vậy (bảng dòng 230). Hệ quả: chuyển YOLO26 sang RF-DETR, hoặc fine-tune thêm, làm đổi EMV trên cùng footage. Conf chỉ nên vào xác suất presence, và chỉ sau khi được hiệu chuẩn.

### W11. Nhạy với chính sách thời gian

Không có ground truth, nên mọi lựa chọn "hợp lý" đều đổi số. Làm trên brand-frame presence của match1, chính sách gap-fill ≤ 2 frame cho +17 %. Thêm bước bỏ singleton có conf < 0.5 thì kết quả là +8 % so với raw. Vì vậy bất định do chính sách là ±10–20 %, và **phải** được chốt bằng so sánh với người gán nhãn (§5), không thể chốt bằng lập luận.

## 3. SOTA — định nghĩa ngành và bằng chứng tri giác

### 3.1 Định nghĩa ngành

| Nguồn | Định nghĩa | Ngưỡng thời lượng | Clutter | Ghi chú |
|---|---|---|---|---|
| Relo Metrics / GumGum Sports [V] | Media value = spot-equivalent × quality % (ví dụ 22 %). Quality gồm visibility, prominence, share of voice, clarity, placement, size | Có tin nói logo được nhận "within three-second frames", **chưa xác minh** (research_notes industry_vendors.md dòng 22) | Có (share of voice) | Trọng số độc quyền |
| GumGum patent US 12,124,509 B2 [PAT] | Floor: một lần xuất hiện ≥ "short five second highlight" có thể tính bằng spot ngắn nhất. Có decay factor, focal-point proximity | Không có ngưỡng tối thiểu tri giác | "more competing logos lower the score" | Cơ chế lạm phát (floor) |
| Nielsen Sports QI [V] | Exposure × audience × ad rate × QI. QI có 5 yếu tố: size, location, duration, number of hits, impact factor/clutter | Không công bố; PDF nguồn (UEFA) đã 410 | Có | Chỉ có từ search summary |
| YouGov Sport [V] | GAV (audience × duration), giảm bởi BIS. BIS có clutter/solus, location, size, duration, frequency | Không công bố | "solus" cao hơn | Ví dụ minh họa 40 % |
| Blinkfire [V] | CPM/CPE/CPV × time on screen; "one long appearance > several short"; time devaluation | Không công bố | Screen share/clarity | Trọng số ẩn |
| MRC/IAB Viewable Impression [STD] | ≥ 50 % pixel trong vùng nhìn, **≥ 1 giây liên tục (display), ≥ 2 giây (video)**. Mobile newsfeed có "sub-second" 0.5–1 s, báo riêng, **không** tính là viewable | 1 s / 2 s | Không | Đây là gốc thực tế của quy ước "1 giây = ngưỡng". Nó là chuẩn **quảng cáo số**, không phải chuẩn tài trợ |
| ExposureEngine (Sarkhoosh et al. 2025) [PRE] | OBB YOLOv11 trên bóng đá Thụy Điển; exposure duration + on-screen coverage. mAP50 0.859, P 0.96, R 0.87 trên 1,103 frame | Abstract không mô tả cách gộp theo thời gian | Không rõ | Là công trình học thuật gần nhất; dùng HBB/OBB để tính coverage |

Kết luận. **Không có định nghĩa công khai, có số, của "clean exposure"** từ Nielsen, Relo, GumGum hay Blinkfire. Tìm kiếm của doc này cũng không thấy, và literature review trước đó xác nhận trọng số là độc quyền.
- "Clean/clear" trong thực hành là: logo hiện đủ, đọc được, không bị che, thường là "solus". Đây là quy ước của từng vendor.
- Quy ước "1 s" có nguồn chính thức duy nhất là MRC viewability: 50 % pixel và 1 s liên tục.

LogoLens nên **mượn cấu trúc MRC** gồm (a) điều kiện pixel/legibility và (b) điều kiện liên tục. Nhưng phải ghi rõ đó là một *định nghĩa báo cáo*, và báo luôn cả số không có ngưỡng.

### 3.2 Tri giác: ngưỡng tối thiểu

- **Nhận diện brand rất nhanh khi đã nhìn vào.** Pieters & Wedel 2012 cho thấy ad gist, kể cả product/brand, được nhận ra trên mức may rủi với exposure < 100 ms, tức một fixation [PR]. Potter et al. 2014 cho thấy ý nghĩa ảnh được nhận ở 13 ms/ảnh trong RSVP [PR]. Fixation khi xem cảnh kéo dài ~0.2–0.33 s (Rayner 1998, review) [PR].
- **Nút thắt là xác suất được nhìn, không phải độ dài.** Người xem bóng đá chỉ fixate biển quảng cáo < 4 % thời gian (d'Ydewalle & Tamsin 1993, theo Higgins et al. 2014) [PR, secondary]. Theo Mondt et al. 2025, số fixation dự báo trí nhớ [PR, abstract]. Boronczyk et al. 2022 đo 36,604 quan sát theo từng giây, và attention phụ thuộc game state [PR, abstract].
- **Hệ quả thiết kế.**
  1. Ngưỡng 0.5 s / 1 s **không** phải ngưỡng tri giác. Một logo đọc được trong 0.5 s *có thể* được nhận ra nếu được nhìn. Ngưỡng ≥ 1 s chỉ nên là một *metric phụ* theo quy ước MRC.
  2. Mỗi giây thêm vào làm tăng xác suất có ít nhất một fixation. Với xác suất nhìn mỗi giây là p, ta có P(≥1 fixation | d) = 1 − (1−p)^d. Đây là hàm **lõm, bão hòa**, đúng ngược với bậc 1.2 cho > 5 s. Đây là lập luận mô hình; tham số p chưa được đo cho rugby.
  3. Legibility (pixel) là điều kiện cần. Brand quen thuộc được nhận ở kích thước nhỏ hơn: Boronczyk 2018 cho thấy familiarity làm tăng attention (owner concern #3). Nhưng recall survey bị thiên lệch "constructive guessing" về brand nổi tiếng (Johar & Pham 1999). Vì vậy familiarity phải là một **lớp riêng, tùy chọn**, không trộn vào exposure seconds.

### 3.3 Uncertainty trong đo lường đếm thời gian

| Hướng | Ý tưởng | Phù hợp? |
|---|---|---|
| Bootstrap i.i.d. theo detection | Resample detection | **Không.** Detection tự tương quan mạnh theo thời gian nên CI quá hẹp |
| Moving/block bootstrap (Künsch 1989) [PR] | Resample các khối thời gian liền kề | Có, cho biến thiên *nội trận* (vd. tỷ lệ theo phút). Không trả lời được sai số đo |
| Cluster bootstrap trên cửa sổ audit + ratio estimator | Hiệu chỉnh T_det bằng tỷ lệ người/máy đo trên K cửa sổ audit; resample cửa sổ | **Chọn.** Trả lời đúng câu hỏi: "giây thật nằm trong khoảng nào" |
| Prediction-powered inference (Angelopoulos et al. 2023, Science) [PR] | Kết hợp nhiều dự đoán máy với ít nhãn người để có CI hợp lệ cho một tổng/trung bình | **Rất hợp**, vì ít nhãn. Ước lượng = Σ máy + hiệu chỉnh trung bình (người − máy) trên mẫu audit ngẫu nhiên |
| Poisson-binomial từ P_b(t) | Var = Σ Δt² P(1−P) | Chỉ phản ánh bất định của mô hình, coi P là đã hiệu chuẩn; dùng như thành phần phụ |

## 4. Giải pháp đề xuất: mô hình exposure v2

### 4.1 Nguyên tắc

1. **Đơn vị là brand-second wall-clock.** Mỗi brand tại mỗi thời điểm được đếm tối đa một lần. Instance-seconds chỉ là chỉ số phụ, ghi nhãn rõ.
2. **Tách presence khỏi quality.** Confidence chỉ vào presence, sau khi hiệu chuẩn. Quality chỉ chứa đặc tính *người xem thấy được*.
3. **Mọi hệ số ∈ [0,1], có thang tuyệt đối,** và q = 1 có nghĩa vật lý ("logo lớn, rõ, một mình").
4. **Ngưỡng chỉ dùng để định nghĩa metric báo cáo,** không dùng để lọc giá trị. Luôn báo cả số không ngưỡng.
5. **Độc lập với fps.** Mọi tham số tính bằng giây và được nội suy, không tính bằng số frame.

### 4.2 Công thức

Lưới thời gian t_k = k·Δ với Δ = 1/f_s, trong đó f_s là analysis fps, hiện 2. Với mỗi brand b:

**(a) Presence xác suất** (từ doc 03, HMM/forward–backward):

  e_b(t) = 1 − Π_{i∈I_b(t)} (1 − p̂_i)

  - I_b(t) là các instance của b trong frame, sau khi qua team filter v3.
  - p̂_i = g(conf_i) · κ_i, với g là hàm hiệu chuẩn isotonic/Platt của detector, ước lượng trên nhãn held-out.
  - κ_i ∈ [0,1] là xác suất "trên áo Bradford, không phải overlay", lấy từ team filter v3.

  π_b(t) = P(Z_b(t)=1 | e_b(1..T)): posterior HMM hai trạng thái, với p_on→off và p_off→on tính theo **giây** rồi quy đổi theo Δ.

**(b) Legibility.** Gọi h_b(t) là chiều ngắn của bbox lớn nhất của b, tính theo pixel *chuẩn hóa về 1080p*.

  ℓ_b(t) = clip((h_b(t) − h_0) / (h_1 − h_0), 0, 1)

  - Đề xuất ban đầu: h_0 = 10 px, h_1 = 40 px (ở 1080p). Giá trị chính xác **phải được hiệu chuẩn** trên câu hỏi "người gán nhãn có đọc được brand không" (§5). Đây là giả định, chưa đo.
  - Tuỳ chọn: nhân thêm hệ số blur, tính bằng variance of Laplacian của crop rồi chuẩn hóa theo percentile trên footage của club.

**(c) Share of voice / clutter.**

  sov_b(t) = A_b(t) / Σ_{k} A_k(t)

  - A là tổng diện tích các logo sponsor *đọc được* (ℓ > 0) trong frame, kể cả LED boards nếu detector có lớp đó.
  - c_b(t) = sov_b(t)^β với β = 0.5 (lõm, để tránh phạt quá nặng). Logo một mình có c = 1.

**(d) Position mềm (tùy chọn, mặc định tắt khi báo cáo chính).**

  p_b(t) = 1 − (1 − p_min) · (r/r_max)², với r là khoảng cách tới tâm và p_min = 0.6.

  Bằng chứng ủng hộ centre-bias chỉ là gián tiếp. Boronczyk 2022 còn cho thấy attention vào sponsor *giảm* khi play nằm sát khung thành. Vì vậy không dùng Gaussian σ = 0.3W, vốn kéo góc khung xuống ~0.1.

**(e) Quality:**

  q_b(t) = ℓ_b(t) · c_b(t) · p_b(t) ∈ [0,1]

**Các metric báo cáo** (mỗi brand, mỗi video):

| Metric | Công thức | Diễn giải |
|---|---|---|
| **Screen seconds** S_b | Σ_k Δ · π_b(t_k) | Kỳ vọng số giây brand có trên màn hình (kit Bradford) |
| **Clean seconds** C_b | Σ_k Δ · π_b(t_k) · 1[ℓ_b(t_k) ≥ 0.5 ∧ sov_b(t_k) ≥ 0.25] | Giây "rõ và không chìm". Định nghĩa có số, công bố được |
| **Qualified episodes** E_b, QS_b | Episode = run liên tục của 1[π>0.5 ∧ ℓ≥0.5] sau khi đóng gap ≤ 0.5 s; giữ episode có độ dài ≥ 1.0 s (quy ước MRC display). E_b = số episode, QS_b = tổng giây | "Viewable-style" exposures, so được với chuẩn MRC |
| **Quality-equivalent seconds** Q_b | Σ_k Δ · π_b(t_k) · q_b(t_k) | Số giây "tương đương logo lớn, một mình". Đây là đầu vào EMV |
| Logo-instance seconds (phụ) | Σ_k Δ · Σ_{i∈I_b} p̂_i | Cho Location Breakdown; dán nhãn rõ "không dùng định giá" |
| Duration profile | Histogram độ dài episode (0.5–1, 1–2, 2–5, > 5 s) | Thay cho step-weight; client tự thấy frequency và duration |

**Thời lượng (thay 0.5/1.0/1.2).** Mặc định là **tuyến tính**, không có trọng số: mỗi giây đều được tính. Nếu club muốn một đường cong có cơ sở hơn, dùng hàm lõm bão hòa theo episode:

  w(d) = τ · (1 − e^{−d/τ}) / d,  τ = 5 s,

với Q_episode = w(d) · Σ Δ π q. Hàm này giảm dần, liên tục, w(0) → 1, và **không bao giờ > 1**. Nó phản ánh "wear-out" (GumGum decay factor) và mô hình xác suất fixation 1 − (1−p)^d. τ là giả định, phải chạy sensitivity τ ∈ {2, 5, 10, ∞}. Tính liên tục làm mất lỗi "một ID switch làm mất 50 %". Hơn nữa, vì episode được tính ở mức **brand** (union) chứ không theo track, ID switch không còn ảnh hưởng.

**EMV** (giao diện với doc pricing): thay QE bằng Q_b. Có thể tính hai biến thể: CPM per second, hoặc spot-equivalent (Q_b / 30 × giá spot 30 s). Đây là việc của doc pricing. Lợi ích phía exposure là Q_b có thang: Q_b ≤ S_b ≤ thời lượng video.

### 4.3 Uncertainty: CI 95 % cho seconds

**Nguồn sai số**, xếp theo độ lớn dự kiến:
1. Detector bỏ sót / báo nhầm và team filter (sai số đo hệ thống).
2. Chính sách thời gian (W11: ±10–20 %).
3. Lấy mẫu 2 fps (doc 03 đo).
4. Bất định của mô hình presence.

**Thủ tục** (cho mỗi báo cáo; chạy offline sau pass chính):

1. **Mẫu audit.** Chia video thành cửa sổ w = 10 s. Lấy ngẫu nhiên phân tầng K cửa sổ, phân tầng theo shot type wide/close/replay và theo mật độ detection. K = 30 cho một trận (5 phút footage). Người gán nhãn đánh dấu interval presence + legible cho từng brand: ~10× real-time, tức ~50 phút mỗi trận.
2. **Ước lượng PPI / ratio.** Với mỗi metric M ∈ {S, C, QS}:

   M̂_b = M_b^machine(toàn trận) + (N_w / K) · Σ_{w∈audit} [M_b^human(w) − M_b^machine(w)]

   Đây là bộ ước lượng *prediction-powered* (Angelopoulos et al. 2023) cho tổng trên N_w cửa sổ. Nó không chệch nếu mẫu audit ngẫu nhiên. Biến thể ratio (R̂_b = Σ_w M^h / Σ_w M^m; M̂_b = R̂_b · M^m) có phương sai thấp hơn khi máy tỷ lệ thuận với người.
3. **Cluster bootstrap.** Resample K cửa sổ audit có hoàn lại (B = 2,000), tính lại M̂_b, lấy percentile 2.5 / 97.5. Khi số brand nhiều và mỗi brand ít cửa sổ, **gộp hệ số hiệu chỉnh** theo nhóm vị trí áo (chest / sleeve / shorts / back), vì sai số chủ yếu đến từ kích thước. Dùng shrinkage kiểu empirical Bayes: R̃_b = (n_b R̂_b + n_0 R̂_group) / (n_b + n_0).
4. **Policy band.** Chạy lại với 3 cấu hình HMM (chặt / mặc định / lỏng) và báo khoảng min–max như một "sensitivity band" riêng. Không gộp band này vào CI.
5. **Báo cáo:** ví dụ "KLG: Screen 690 s (95 % CI 610–760), Clean 240 s (CI 200–285)". Với n = 30 cửa sổ, nửa-độ-rộng CI kỳ vọng cỡ ±8–15 % cho brand lớn. Đây là suy luận; brand nhỏ sẽ rộng hơn và phải hiện đúng như vậy.

Nếu chưa có audit, CI chỉ còn thành phần mô hình: Var(S_b) ≈ Σ Δ² π(1−π), cộng policy band. Phải ghi rõ "chưa hiệu chỉnh bằng người".

### 4.4 Phương án dự phòng

Nếu HMM của doc 03 chưa sẵn sàng, dùng tạm presence nhị phân: union theo brand (`timeline.py` đã có logic) với gap-close ≤ 0.5 s. Bỏ floor, thay bằng `conf ≥ τ_cal`, với τ_cal chọn tại precision 0.9 trên nhãn held-out. Q_b vẫn tính như trên. Bỏ hẳn step-weight.

### 4.5 Chi phí và effort

| Việc | Ngày công |
|---|---|
| `exposure_v2.py`: brand-union, ℓ, sov, Q, episodes, duration profile; giữ API cũ song song (flag `EXPOSURE_MODEL=v2`) | 2 |
| Thống nhất timeline/facts/exposure theo cùng một presence; facts dán nhãn instance | 1 |
| Hiệu chuẩn g(conf) (isotonic) trên nhãn held-out có sẵn từ Roboflow + team_filter_eval | 1 |
| Audit sampler + tool gán interval (CVAT/ELAN export) + PPI/bootstrap | 2–3 |
| Unit test: tính bất biến theo fps (10 fps vs 2 fps cho cùng S_b ±5 %), không double-count | 1 |

Compute trên MPS: không đáng kể. Bootstrap 2,000 × 30 cửa sổ chạy < 1 s. Blur (Laplacian) trên crop ~25k detection/trận: < 1 phút CPU.

### 4.6 Rủi ro

- h_0 / h_1 và ngưỡng sov là giả định cho tới khi §5 chạy xong. Phải báo kèm sensitivity.
- Clutter cần detector thấy *mọi* logo trong frame, kể cả opponent và LED. Closed-set 17 lớp Bradford sẽ đánh giá thấp clutter. Khi mở rộng sang club khác, cần thêm lớp "other-logo" class-agnostic (vd. từ SAM3 auto-label PoC, `auto_label/`) để ước lượng Σ A_k.
- Q_b sẽ **lớn hơn nhiều** QE cũ (~×20–30), vì q có thang tuyệt đối và không còn floor. Pricing phải được cân lại đồng thời, nếu không EMV sẽ nhảy vọt. Cần truyền thông rõ với club.

## 5. Kiểm chứng

**Dữ liệu.**
- 20 clip × 60 s từ **≥ 3 trận ngoài M01–M08**: Castleford full game, St Helens, Doncaster, Leeds đã có trong `bradford_bulls_deliverables/artifacts/client_verification_2026-10-28/clips`, cộng thêm 1–2 trận mới.
- Phân tầng: 8 wide, 6 close/celebration, 3 replay, 3 mixed. Không dùng highlights làm tập đánh giá chính (memory `exposure-thresholds-fullmatch`).
- Tổng 20 phút footage.

**Gán nhãn.**
- Hai coder độc lập. Với mỗi brand: interval [start, end] khi logo *có trên áo Bradford và người coder đọc được brand* ở tốc độ phát bình thường. Thêm cờ "khó đọc nhưng nhận ra" để hiệu chuẩn ℓ.
- Công cụ: ELAN hoặc CVAT (video, chế độ track).
- Ước lượng ~15× real-time × 17 brand gộp: ~5 giờ/coder, 10 giờ cho hai người. Thêm 2 giờ cho phân xử.

**Metric và ngưỡng chấp nhận:**

| Metric | Cách tính | Ngưỡng |
|---|---|---|
| Inter-coder agreement | ICC(2,1) trên S_b theo (clip, brand); Krippendorff α interval-level | Đây là trần; nếu ICC < 0.8 thì định nghĩa chưa đủ rõ, phải sửa guideline |
| Agreement máy–người, Screen seconds | ICC(2,1); Bland–Altman bias và 95 % LoA; MAPE theo brand-clip có S ≥ 2 s | ICC ≥ 0.85; \|bias\| ≤ 10 %; LoA nằm trong ±25 % |
| Agreement máy–người, Clean seconds | như trên | ICC ≥ 0.75 |
| Frame-level presence | F1 theo (t, brand) ở 10 fps người-gán | ≥ 0.80 (wide), ≥ 0.90 (close) |
| Episode-level | F1 với tIoU ≥ 0.5 cho episode ≥ 1 s | ≥ 0.70 |
| Xếp hạng brand | Spearman ρ của S_b theo clip-gộp | ≥ 0.9 |
| **CI coverage** | Dựng CI theo §4.3 dùng 30 % cửa sổ làm audit; kiểm tra giá trị người trên 70 % còn lại có rơi vào CI không | Coverage thực nghiệm 90–97 % |
| So với v1 | Cùng các metric cho QE/total v1 | v2 phải tốt hơn rõ (kỳ vọng: v1 bias −70 % vì W1) |
| Bất biến fps | S_b ở 2 fps so với 10 fps | \|Δ\| ≤ 5 % trung vị |

Thí nghiệm phụ (tuỳ chọn, nếu có 10–15 người xem): sau mỗi clip hỏi recognition list có foils (theo Wakefield 2007), để kiểm tra Clean seconds dự báo recognition tốt hơn Screen seconds. Đây là bằng chứng cho owner concern #3. Vẫn phải xử lý constructive-guessing bias bằng foils.

## 6. Lộ trình (3 tháng)

| Tuần | Việc | Phụ thuộc |
|---|---|---|
| 1 | Sửa nhanh không phá API: totalExposureSeconds = union; bỏ step-weight (flag); tạm floor = 0 + conf ≥ τ | — |
| 1–2 | `exposure_v2` (S, C, QS, Q, profile); thống nhất timeline/facts | doc 03 (presence) có thể dùng bản union trước |
| 2–3 | Gán nhãn 20 clip held-out (song song) | Team filter v3 nên chạy trước để κ ổn định |
| 3–4 | Hiệu chuẩn g(conf), h_0/h_1, ngưỡng sov trên 50 % clip; đánh giá trên 50 % còn lại | Nhãn |
| 4–5 | Audit sampler + PPI/bootstrap; kiểm tra coverage | Nhãn |
| 6 | Cân lại pricing với Q_b (doc pricing); sensitivity τ, β, p_min | Doc pricing |
| 7–8 | Áp lên 2 full match; báo cáo kèm CI; trình club | — |
| 9–12 | Lặp với club mới (generalisation): chỉ cần audit 30 cửa sổ/trận đầu | Detector/team filter cho club mới |

## 7. Tài liệu tham khảo

- [IND] Dự án: `bradford_bulls_research/notes/deep-research-md/Sports sponsorship valuation methods.md`; `bradford_bulls_research/notes/deep-research/Sports sponsorship valuation methods/industry_vendors.md`, `exposure_effectiveness_evidence.md`.
- [V] Relo Metrics, "Deals to Dollars" — https://insights.relometrics.com/deals-to-dollars-the-brand-guide-to-optimizing-sponsorship-performance
- [PAT] GumGum, US 12,124,509 B2 — https://patents.google.com/patent/US12124509B2/en ; US 10,303,951 B2 — https://patents.google.com/patent/US10303951B2/en
- [V] Nielsen Sports, Sponsorship Media Value Benchmarking — https://www.nielsen.com/report/sponsorship-media-value-benchmarking-report/ (5 yếu tố QI chỉ từ search summary; nguồn UEFA đã 410)
- [V] YouGov Sport — https://yougov.com/en-gb/guides/53559-how-to-amplify-sponsorship-value-with-fan-data
- [V] Blinkfire valuation settings — https://blinkfire-analytics.helpscoutdocs.com/article/105-valuation-settings ; video valuation — https://blinkfire-analytics.helpscoutdocs.com/article/25-video-valuation
- [STD] MRC, Viewable Ad Impression Measurement Guidelines (2014/2015) — https://www.iab.com/wp-content/uploads/2015/06/MRC-Viewable-Ad-Impression-Measurement-Guideline.pdf ; MRC Mobile Viewability Interim Guidance (2015) — https://mediaratingcouncil.org/sites/default/files/News/Audit-activity/050415_Mobile%20Viewability%20Interim%20Guidance_final.pdf ; IAB, Anatomy of a Video Impression (2024) — https://www.iab.com/wp-content/uploads/2024/12/IAB_Anatomy_of_a_Video_Impression_December_2024.pdf
- [PRE] Sarkhoosh et al., "ExposureEngine: Oriented Logo Detection and Sponsor Visibility Analytics in Sports Broadcasts", arXiv:2510.04739 (2025) — https://arxiv.org/abs/2510.04739
- [PR] Pieters, R. & Wedel, M. (2012), "Ad Gist: Ad Communication in a Single Eye Fixation", Marketing Science 31(1):59–73, doi:10.1287/mksc.1110.0673 — https://pubsonline.informs.org/doi/10.1287/mksc.1110.0673
- [PR] Potter, M.C. et al. (2014), "Detecting meaning in RSVP at 13 ms per picture", Attention, Perception & Psychophysics 76:270–279, doi:10.3758/s13414-013-0605-z (doc này trích từ trí nhớ, link chưa mở lại)
- [PR] Rayner, K. (1998), "Eye movements in reading and information processing: 20 years of research", Psychological Bulletin 124(3):372–422, doi:10.1037/0033-2909.124.3.372 (doc này trích từ trí nhớ, link chưa mở lại)
- [PR] Higgins, Leinenger & Rayner (2014), "Eye movements when viewing advertisements", Frontiers in Psychology — https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2014.00210/full (nguồn thứ cấp cho d'Ydewalle & Tamsin 1993)
- [PR] Boronczyk, Rumpf & Breuer (2022), "Game play and the effectiveness of sponsor signage", IJSMS 23(5):950–965, doi:10.1108/IJSMS-03-2021-0063 (abstract)
- [PR] Boronczyk, Rumpf & Breuer (2018), IJSMS, doi:10.1108/IJSMS-09-2016-0063 (abstract)
- [PR] Mondt, Morse & Evans (2025), IJSMS 26(1):124–140, doi:10.1108/IJSMS-03-2024-0053 (abstract)
- [PR] Breuer & Rumpf (2012), JSM 26(6):521–531, doi:10.1123/jsm.26.6.521 (abstract)
- [PR] Cornwell et al. (2000), IJSMS 2(2) — clutter (secondary)
- [PR] Johar & Pham (1999), JMR 36(3):299–312 — constructive sponsor identification (abstract)
- [PR] Wakefield, Becker-Olsen & Cornwell (2007), J. Advertising 36(4):61–74, doi:10.2753/JOA0091-3367360405
- [PR] Angelopoulos, Bates, Fannjiang, Jordan & Zrnic (2023), "Prediction-powered inference", Science 382(6671):669–674, doi:10.1126/science.adi6000; arXiv:2301.09633 — https://arxiv.org/abs/2301.09633 (doc này trích từ trí nhớ)
- [PR] Künsch, H.R. (1989), "The jackknife and the bootstrap for general stationary observations", Annals of Statistics 17(3):1217–1241, doi:10.1214/aos/1176347265 (doc này trích từ trí nhớ)
- [PR] Efron, B. & Tibshirani, R. (1993), *An Introduction to the Bootstrap*, Chapman & Hall (sách)

---

## 8. Đã làm và đo lại (2026-11-28)

Nhánh `feat/temporal-timeline`. Script: `bradford_bulls_research/notes/2026-11-28-doc07-exposure-measurements/` (`variants.py`, `e2e.py`). Dữ liệu: `bradford_bulls_data/results/doc07_exposure_2026-11-28/`. Dùng dump của doc 04 (5 clip × 26 s, kit home; RF-DETR, vote tắt, mask đồ hoạ, dt theo PTS, team filter production).

### 8.1 Trạng thái từng điểm yếu

| # | Trạng thái | Ở đâu |
|---|---|---|
| W1 Floor 0,02 sai thang | Đo lại (doc 06 §8.2), **chưa đổi**. Đã thêm Screen seconds để thấy floor bỏ bao nhiêu (§8.2) | 07b X1, 06b V1 |
| W2 QE không có đơn vị | Chưa đổi (§8.3 có số) | 07b X1 |
| W3 Trọng số 0,5 / 1,0 / 1,2 | Đo (§8.3), chưa đổi | 07b X1 |
| W4 `min_segment` no-op | **Xong** (doc 01: bỏ min-segment, gap tính bằng giây) | — |
| W5 Cộng theo instance | **Xong** (doc 01: mỗi brand một lần mỗi frame) | — |
| W6 Ba định nghĩa "giây" | **Một phần:** timeline không vẽ đồ hoạ (doc 03); AI % location theo brand và facts gồm mọi detection (doc 05); Screen seconds trùng định nghĩa với timeline (không floor) nhưng đếm theo frame. Exposure vẫn có floor | 07b X1 |
| W7 Clutter / share-of-voice | Chưa làm (cần detector thấy cả logo ngoài 17 class) | 07b X5 |
| W8 Confidence trong giá trị | Đo (doc 06 §8.2, §8.3 ở đây), chưa đổi | 07b X1 |
| W9 Trung bình không trọng số | Chưa làm | 07b X6 |
| W10 Không có CI | Chưa làm (cần audit có nhãn) | 07b X3 |
| W11 Nhạy với chính sách thời gian | Chưa làm (cần nhãn người) | 07b X2 |

### 8.2 Screen seconds (người dùng chọn) — đã làm

- **Định nghĩa:** Σ dt trên các frame mẫu mà brand có ít nhất một detection live đã qua team filter, **không ngưỡng visibility**, mỗi brand một lần mỗi frame.
  - Đây là **detector presence**: precision của phần dưới floor chưa được kiểm, ngoài 30 ca ở doc 06 §8.2 (15 rõ, 11 khớp vị trí, 4 không đọc được). Vì vậy Screen − Exposure **không** phải là "số giây floor bỏ nhầm".
  - Gần với phương án dự phòng §4.4 nhưng khác ba điểm: không có HMM; không đóng gap ≤ 0,5 s (cộng theo frame, nên lệch timeline tới 1,5 s trên clip H, AON 16,0 so với 14,5 s); ngưỡng là confidence chưa hiệu chuẩn của detector (`RFDETR_CONF=0.20`) thay cho `conf ≥ τ_cal` tại precision 0,9.
- **Ở đâu:**
  - mỗi logo có `screenSeconds`;
  - kết quả có khối `screenSummary` (`definition`, `total`, `brands`), gồm cả brand không có detection nào trên ngưỡng (những brand này vắng khỏi `logos`);
  - file CSV (cả `/export.csv` của API lẫn nút Export CSV trên dashboard) có cột Screen ở cuối;
  - bảng báo cáo trên dashboard có cột "Screen", kèm một dòng liệt kê brand chỉ thấy dưới ngưỡng. Khi gộp nhiều trận, cột lấy từ `screenSummary` của từng trận, và để trống nếu có trận phân tích trước 2026-11-28.
- **Không đổi:** `totalExposureSeconds`, quality và EMV.
- **Vì sao tổng quát:** cột này cho thấy, ở **mỗi trận mới**, floor đang bỏ bao nhiêu giây của từng brand, mà không cần nhãn. Người đọc báo cáo thấy được cả hai con số.
- **Kiểm:**
  - `tests/test_screen_seconds.py`: không theo floor, một lần mỗi frame, dùng dt theo PTS, Screen ≥ Exposure mỗi logo, brand dưới ngưỡng vẫn có trong khối tổng;
  - `test_api` kiểm khối có mặt;
  - orchestrator thật trên clip H [ĐO-DA, `e2e.py`]: Screen 99,5 s, giây báo cáo 36,5 s, khớp số của `variants.py`.

### 8.3 Các phương án thay floor / trọng số — đo, chưa đổi

[ĐO-DA, `variants.py`; exposure production, chỉ đổi floor, `_duration_weight` và trường visibility]

| Phương án | Tổng giây | Quality (đầu vào EMV) | Quality share: KLG / AON / MCP |
|---|---|---|---|
| V0 hiện tại (floor 0,02, bậc thang, vis gồm confidence) | 68,5 s | 2,27 | 41,3 / 0,5 / 9,3 % |
| V1 bỏ floor | 176,0 s | 3,59 (+59 %) | 29,0 / 8,5 / 12,8 % |
| V2 V1 + trọng số tuyến tính | 176,0 s | 3,19 (+41 %) | 27,9 / 8,2 / 12,7 % |
| V3 V2 + bỏ confidence | 176,0 s | 4,33 (+91 %) | 24,6 / 9,4 / 11,9 % |

- **Đọc kết quả:**
  - Bỏ floor đổi giây nhiều hơn quality, vì detection dưới floor có visibility thấp nên đóng góp ít quality.
  - Trọng số tuyến tính làm quality **giảm** trong cả hai trường hợp: −6 % khi có floor (2,27 → 2,12), −11 % khi không (3,59 → 3,19). Phần lớn quality nằm trong segment > 5 s (61 % khi có floor, 75 % khi không), nơi bậc thang cho 1,2 còn tuyến tính chỉ cho 1,0. Segment < 1 s được tăng từ 0,5 lên 1,0 nhưng chỉ mang khoảng 5 % quality.
  - Trong +59 % của việc bỏ floor, khoảng +50 điểm là vis × dt của detection được thêm vào (chưa nhân trọng số: 2,12 → 3,19); phần còn lại do segment dài ra và rơi vào mức 1,2.
- **Chưa đổi:** người dùng chọn chờ nhãn người. Bộ nhãn §5 (20 clip held-out, ~10 giờ gán nhãn) cần để chọn định nghĩa nào khớp người xem.
- **Điều kiện chưa phủ:**
  - 5 clip 720p kit home, một pha lấy mẫu; chạy orchestrator thật mới có clip H;
  - chưa đo trên trận đầy đủ (doc 06 thấy floor loại 81 % trên 2 trận đầy đủ, so với 74 % trên 5 clip);
  - bất biến theo fps của Screen seconds chưa chạy lại riêng; doc 01 đo bản tương đương (không floor, vote tắt) chỉ lệch −0,1 % giữa 2 fps và 30 fps;
  - giá trị EMV tuyệt đối còn phụ thuộc pricing (doc 08), và pricing phải cân lại nếu đổi quality.

### 8.4 Chưa làm

Danh sách, lý do và điều kiện xong: [07b-exposure-backlog.md](07b-exposure-backlog.md).
