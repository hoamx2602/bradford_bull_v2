# 09. Đánh giá end-to-end, kiểm chứng & MLOps cho tổng quát hoá — đánh giá & giải pháp

> **Tóm tắt.**
> - **Điểm yếu lớn nhất.** Hệ thống chưa từng được so với người trên chính con số nó bán: *exposure seconds* và EMV theo brand theo trận. Mọi con số đang có đều dừng ở tầng detection (61 ảnh / 165 box / 3 trận, toàn áo trắng, 40/61 là close-up), hoặc là kiểm tra vòng tròn (nhãn gán lên track do chính hệ thống tạo; kiểm tra "0 logo của đối thủ"; developer tự xem overlay). Không con số nào có khoảng tin cậy.
> - **Giải pháp chọn.**
>   - Benchmark **LL-Bench**, ba tầng. T0 là golden clips để chống regression. T1 là bộ ảnh detection đã có, đóng băng lại. T2 là 3 trận full-match held-out cộng 1 trận dev, gán nhãn *brand-presence* ở 2 fps trên các cửa sổ 10 s lấy mẫu phân tầng theo shot type.
>   - Metric bốn tầng L1→L4: mAP → logo-instance P/R → sai số exposure-seconds (Bland–Altman, CCC) → sai số share-of-EMV.
>   - Mỗi báo cáo kèm một **audit hai phía**: 300 detection lấy theo PPS để đo precision, 60 frame mù để đo recall. Con số trong báo cáo được hiệu chỉnh bằng **prediction-powered inference (PPI)** để in kèm khoảng tin cậy 95%.
> - **Lợi ích.** Câu nói "hệ thống chính xác" được thay bằng một câu có thể bác bỏ, ví dụ "exposure KLG = 412 s [95% CI 371–455], sai lệch so với người ≤10%". Câu đó trả lời trực tiếp mối lo "club không tin công thức". Golden clips bắt được các lỗi im lặng đã từng xảy ra: ultralytics 8.4 không detect gì, RF-DETR auto-pick sai checkpoint, ngưỡng visibility loại 94% detection trên full match.
> - **Chi phí.** Khoảng 25–30 giờ gán nhãn trong 3 tháng và khoảng 6 giờ MPS cho mỗi lần chạy full benchmark (chỉ chạy 3 lần). Golden clips mất khoảng 3 phút mỗi lần đổi code. Không cần cài gói nặng: Label Studio, DVC, FiftyOne đều pip được trên Mac.
>
> **Trạng thái 2026-11-29.** Phần không cần nhãn đã làm (§8):
> - **Golden clips** (clip G, H): model RF-DETR thật + pipeline đầy đủ so với snapshot, `pytest -m golden`, khoảng 80 s. Bắt được checkpoint / class map / tham số / số giây bị đổi; lỗi của ultralytics chỉ bắt gián tiếp qua model người của team filter.
> - **Thẻ sức khoẻ** mỗi analysis (`health`): cờ đỏ/vàng cho các lỗi im lặng từng gặp.
> - **Manifest** mỗi lần chạy (`runManifest`).
>
> Đánh giá so với người (LL-Bench T2, audit, CI) vẫn cần 25–30 giờ nhãn; xem [09b](09b-evaluation-backlog.md).

---

## 1. Công đoạn này làm gì (hiện trạng đánh giá trong repo)

Đây là công đoạn xuyên suốt. Nó không có "code production" riêng, nên mục này kiểm kê những gì đang được dùng làm bằng chứng.

| Nguồn | Nội dung | Đo cái gì | Không đo được gì |
|---|---|---|---|
| `backend/tests/` (10 file, 634 dòng) | 43 unit test, tất cả pass trên cả `bradford_bulls_logo` lẫn `bradford_bulls_rfdetr` (đo lại 2026-11-22). `test_api.py` lỗi collection vì env thiếu `openpyxl`. | Logic cục bộ trên dữ liệu tổng hợp: `test_exposure.py:18-50` (gộp segment, floor), `test_pricing.py:7-24` (công thức EMV), `test_cv_regressions.py:10-149` (unknown policy, pose, broadcast cut, preview stabilizer) | Không có test nào chạy model thật trên video thật |
| `tests/` (root) | `test_color_filter.py`, `test_sharpness.py` | Blur tier | **Lỗi collection, 2 errors**. `TESTING_GUIDE.md:19` vẫn ghi "Expected: 32 passed", tức tài liệu đã lỗi thời |
| `TESTING_GUIDE.md` | Hướng dẫn so 3 tier deblur bằng mắt cộng nhãn g/b | Độ nét | Không liên quan tới exposure/EMV |
| `eval_frames/` | **Rỗng** | — | — |
| `bradford_bulls_data/models/training-result/metrics.csv`, `bradford_bulls_data/models/runs/rfdetr_matchsplit_r896.log` | RF-DETR Small @896. Test: mAP50 0.938, mAP50:95 0.744, F1 0.777 (P 0.786, R 0.776) theo bảng của rf-detr (`log:1633-1660`). Dissertation chấm lại bằng pycocotools: mAP50 0.933, best F1 0.898 @conf 0.35 | Detection trên frame | Exposure, team, ownership |
| `bradford_bulls_data/models/runs/yolo26m_matchsplit.log:341-400` | YOLO26m cùng split: test **61 ảnh, 165 GT box, 21 background**. Ultralytics val cho mAP50 0.805, script riêng cho 0.747. Có bảng confidence sweep | Detection | — |
| `training/prepare_roboflow_v2.py:43-96` | Split theo nhóm `M\d+` / `clip_\d+`, tìm seed trong 300 seed để cân class | Chống leakage | Xem W5 |
| `bradford_bulls_deliverables/artifacts/team_filter_eval/` | 1,574 logo detection có nhãn tay trên 4 clip Castleford (home, YouTube `NxdX4U8A8Q4`, không thuộc M01–M08). Cấu trúc: `extract.py` → `evaluate.py` ở ba mức frame/track/logo | Team filter | Recall của detector; ownership không có trong GT |
| `bradford_bulls_deliverables/artifacts/client_verification_2026-10-28/` + `LogoLens_verification_for_supervisor/` | 7 clip 26 s (A,C,D,E full game 720p; F,G,H highlights 1080p), xlsx 2 sheet, overlay. Clip H được kiểm bằng mắt: "mọi sponsor đọc được đều được tìm thấy; 8 dấu bị sót là logo tay áo/cổ áo/quần rộng vài px" | Kiểm tra định tính | Không định lượng, không mù, một người kiểm |
| `docs/13-cv-review-and-club-demo.md:36-38` | Tự thừa nhận: "No quantified accuracy improvement is claimed without a labelled evaluation set." | — | — |
| `bradford_bulls_research/dissertation/LogoLens_MSc_Dissertation_v16.md:55` | Tự thừa nhận: duration accuracy và Logo Visibility Score "implemented but not yet validated" | — | — |

Các tham số chi phối kết quả end-to-end, cần được ghi vào mỗi run manifest:
- `backend/app/config.py:173` `sample_fps=2.0`
- `config.py:159` `rfdetr_conf=0.20`
- `config.py:244` `team_keep_unknown=True`. Lưu ý brief mô tả trường hợp `false`, tức default đã đổi theo thời gian, nên manifest phải ghi giá trị thực khi chạy.
- `config.py:266-267` `visibility_floor=0.02`, `min_segment_seconds=0.5`
- `exposure.py:60` và `exposure.py:76`, nơi hai ngưỡng trên được áp dụng
- `pricing.py:37-53`, công thức EMV nhân thuần

Đánh giá đã làm tốt và nên giữ. Dissertation đã chuyển sang split theo trận và đo được độ thổi phồng do leakage: 0.998 trên dữ liệu quen so với 0.933 held-out. Nó báo cáo mAP giới hạn vào các class có n≥5 (0.917) và có dẫn Clopper–Pearson cho class chỉ có một box. Đó là nền móng đúng. Doc này mở rộng nó từ *frame* lên *giây* và *tiền*.

---

## 2. Điểm yếu

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới số EMV/exposure | Độ chắc chắn |
|---|---|---|---|---|
| W1 | Không có metric end-to-end nào cho exposure-seconds hay EMV so với người | dissertation:55; docs/13:36-38; không có file GT thời lượng nào trong repo | **Rất cao.** Sản phẩm bán đúng con số chưa được đo | Đo (kiểm kê) |
| W2 | Test detection nhỏ và lệch so với phân bố sử dụng thật | 61 ảnh/165 box/3 trận. 40 close, 13 medium, 8 wide. Chỉ áo trắng. Ánh sáng trùng với trận (dissertation Table 4). Recall ở wide "giảm một nửa còn 0.500" | Cao. Full match chủ yếu là wide, nên recall thật của sản phẩm có thể thấp hơn nhiều so với 0.885 | Đo |
| W3 | Test set đã bị dùng lặp để ra quyết định (adaptive reuse) | Cùng 61 ảnh được dùng để so RF-DETR với 3 YOLO26, chọn resolution, và báo 3 "evaluation path" | Trung bình. Con số 0.933 lạc quan một lượng chưa biết | Suy luận |
| W4 | Nhãn được gán có model hỗ trợ, nên thiên về những logo model nhìn thấy | `docs/08:24-31` (Roboflow Label Assist); thư mục dataset `auto_label_white_matchsplit` (`rfdetr_matchsplit_r896.log:1`) | Trung bình–cao. Recall bị đánh giá cao | Suy luận (cần xác minh quy trình) |
| W5 | Rủi ro leakage vẫn còn trong cơ chế split | `prepare_roboflow_v2.py:43-51`: file không khớp regex thành nhóm riêng. Clip từ cùng trận không được nối với `M\d+`. Re-upload `h6xwPMgQOek`, `wdCovg4__AM`, `sCNukABlFw0` là "training-adjacent". Không có kiểm tra near-duplicate bằng hash | Trung bình | Đo (code), suy luận (tác động) |
| W6 | Team-filter eval có tính vòng tròn và chỉ có một annotator | GT gán theo *track id của hệ thống* (`evaluate.py:1-9`), track mixed/unclear bị loại. Chỉ có logo mà detector đã thấy. Chỉ có 4 negative. Không có IAA | Cao cho các quyết định ở doc 04 | Đo |
| W7 | Client verification là kiểm bằng mắt, không mù, trên overlay | memory `client-verification-clip-report`. Người kiểm là developer, đã nhìn thấy box (anchoring) | Trung bình. Nó tạo niềm tin giả | Đo |
| W8 | Không có khoảng tin cậy ở bất kỳ báo cáo/dashboard nào | `export_sponsor_tracking.py`, xlsx: chỉ có point estimate | Cao về niềm tin của club | Đo |
| W9 | Không có regression test trên video thật. Các lỗi im lặng đã xảy ra | ultralytics 8.4.x: `best.pt` detect 0. Auto-pick `rfdetr_large` không có `training_config.json` (`config.py:41,142,274`) nên brand id lệch (MCP→floor_tonic). Ngưỡng floor 0.02 loại 94% detection full-match | **Rất cao** khi xảy ra (EMV có thể về 0 hoặc sai brand) | Đo |
| W10 | Lấy mẫu 2 fps chưa được kiểm so với thời lượng thật | Đo mới (mục 2.10): tổng lệch +2.0% so với 10 fps, nhưng độ dao động theo pha trung vị 18.7% (max 81%) cho từng cặp brand×clip | Thấp ở mức trận, cao ở mức clip ngắn | Đo |
| W11 | Không giám sát drift giữa trận/kit/broadcaster | 720p BullsTV, 1080p highlights, 1440p, floodlit. HSV rule abstain 55–63% | Cao khi sang club mới | Suy luận + đo một phần |
| W12 | Không có model card, datasheet hay eval artifact có version. Dataset nằm trên ổ `D:\` Windows | `bradford_bulls_data/models/runs/*.log:1`, `args.yaml` đều trỏ `D:\bradford_bull_v2\datasets\...`. Không có bản sao trên Mac | Trung bình. Không tái lập được | Đo |
| W13 | Không có định nghĩa "accuracy" để so với vendor | Relo ghi "95% accuracy", không định nghĩa. Không tìm thấy nguồn nào cho "~99%" | Thấp về kỹ thuật, cao về truyền thông | Đo (web) |

### 2.1 W1 — Không có ground truth cho đơn vị bán hàng

*Nguyên nhân gốc.* Toàn bộ đánh giá được thiết kế quanh đơn vị *box trên ảnh*. Đơn vị club thanh toán là *giây brand X hiện rõ trên áo Bradford* (union theo brand, xem memory `client-verification-clip-report`), sau đó nhân giá. Giữa hai đơn vị này có tới 6 công đoạn: sampling, tracking, team filter, ownership, visibility floor, segment min-length. Mỗi công đoạn có thể làm sai số tích luỹ hoặc triệt tiêu.

*Nó hỏng như thế nào.* Ví dụ đã đo: detector "khoẻ" (median conf 0.76, 11 brand trong 1 clip), nhưng báo cáo trả 1/1/**0** sponsor vì `visibility_floor` (memory `exposure-thresholds-fullmatch`). mAP không thể phát hiện loại lỗi này.

*Bằng chứng.* Dissertation:55 nêu "duration accuracy … implemented but not yet validated"; docs/13:38.

### 2.2 W2 — Test detection không đại diện cho full match

*Nguyên nhân.* Frame test được chọn bằng shot-aware sampling (DINOv2 cluster, mỗi shot lấy một frame) cộng bộ lọc "đếm cầu thủ đội nhà" (dissertation §3.2). Cách này tối đa hoá đa dạng *cảnh có logo*, nên nó lệch khỏi phân bố *thời gian phát sóng*. Kết quả: 40/61 ảnh là close-up. Trong một trận 80 phút, phần lớn thời gian là wide camera. README client verification ghi trung bình 1 cut / 49 s trên full game.

*Số liệu.* Recall ở best-F1 = 146/165 = 0.885, CP 95% [0.826, 0.929]. Recall ở wide = 0.500, nhưng trên 8 ảnh wide. Nếu số box wide khoảng 10 thì CP 95% là [0.19, 0.81]; nếu khoảng 20 thì [0.27, 0.73]. Nói cách khác, ta **không biết** recall trên wide nằm ở 0.3 hay 0.7. Đây là đại lượng quyết định exposure của full match.

*Hệ quả.* Không thể suy ra sai số exposure từ 0.885. Cần đo trên mẫu lấy theo thời gian, phân tầng theo shot type (§4.2).

### 2.3 W3 — Test set đã thành dev set

Ba YOLO26 (n/s/m), RF-DETR Small ở nhiều resolution và "ba evaluation path" đều chấm trên cùng 61 ảnh (dissertation §5.1–5.2; `bradford_bulls_data/models/runs/yolo26*_matchsplit.log`). Quyết định chọn kiến trúc và ngưỡng conf 0.35 đã được đưa ra *dựa trên test*. Đây là adaptive overfitting kinh điển. Mức thổi phồng có lẽ nhỏ (chỉ vài lựa chọn rời rạc), nhưng nó **phải được công bố**, và cần một test set mới chưa ai nhìn.

### 2.4 W4 — Nhãn có model hỗ trợ

`docs/08:24-31` mô tả quy trình Label Assist: model gợi ý box, người accept/sửa. Thư mục dataset của checkpoint tốt nhất tên là `auto_label_white_matchsplit`. Nếu nhãn test cũng sinh theo cách này, những logo model *không* đề xuất có xác suất bị bỏ sót cao hơn (anchoring), nên recall bị đánh giá cao. Hướng sai lệch biết trước, độ lớn chưa biết. **Chưa xác minh** test split có được kiểm tay toàn bộ hay không. Cần hỏi chủ dự án hoặc kiểm `datasets/` trên máy Windows.

### 2.5 W5 — Rủi ro leakage tồn dư

- `group_key` (`prepare_roboflow_v2.py:43-51`) trả về chính `file_name` khi không khớp `M\d+` hay `clip_\d+`. Một ảnh đặt tên lạ trở thành nhóm riêng và có thể rơi vào val trong khi các frame liền kề của nó nằm ở train.
- Dissertation §3.1 đã phát hiện 30 "clip" thực ra từ cùng một video 11.5 phút. Regex hiện tại vẫn không thể biết `clip_007` thuộc trận nào.
- Re-upload cùng fixture (memory: `h6xwPMgQOek`, `wdCovg4__AM`, `sCNukABlFw0`) là leakage *giữa các video ID*. Split theo ID không bắt được trường hợp này.
- Chọn split tốt nhất trong 300 seed (`:92`) theo tiêu chí cân class. Đây là selection nhẹ, chấp nhận được, nhưng cần ghi lại.
- **Không có kiểm tra pHash/embedding near-duplicate** giữa các split. Đây là cách duy nhất để chứng minh không có leakage, thay vì chỉ giả định là không.

### 2.6 W6 — Team-filter eval có cấu trúc vòng tròn

- `extract.py` chạy *production* `TeamTracker` rồi xuất observation theo `(segment, tid)`. Người gán nhãn gán đội cho từng *track id của hệ thống* (`labels_raw.txt`, `evaluate.py:1-9`). Track `m` (identity switch) và `u` bị loại. Như vậy GT phụ thuộc vào output của hệ thống. Những gì tracker làm hỏng (31% logo nằm trên track "mixed") bị *loại khỏi mẫu số*.
- Chỉ những logo detector đã bắt được mới có mặt. Logo bị miss hoàn toàn vô hình đối với eval này.
- Có một annotator duy nhất, không có agreement.
- Chỉ có 4 negative trên 1,574, nên tỉ lệ leak có CP 95% là [0.07%, 0.65%]. Như memory đã ghi: "never claim the leak rate is measured".
- Probe veto 99.2% được huấn luyện và đo trên cùng trận.
- Check "0 kept logos owned by an opponent" có tính vòng tròn theo định nghĩa (memory `team-filter-pose-torso`).

### 2.7 W7 — Kiểm tra bằng mắt không mù

Clip H "every readable sponsor found": người kiểm vừa là developer vừa nhìn overlay có sẵn box. Không có tiêu chí "readable" được viết ra, không đếm, không có người thứ hai. Một lỗi số liệu ("VQS 2–8" trong khi thực tế là 1.5–5) đã suýt lọt vào báo cáo (memory). Kiểu kiểm tra này chỉ có giá trị *demo*, không có giá trị *bằng chứng*.

### 2.8 W8 — Không có khoảng tin cậy

Tất cả xlsx/dashboard in point estimate EMV. Với mẫu nhỏ như ở trên, CI rộng hơn chênh lệch giữa các brand. Ví dụ: hai brand có exposure 8.0 s và 7.2 s trong một clip (Top Notch vs MCP, đo lại bên dưới) không phân biệt được về mặt thống kê, nhưng báo cáo vẫn xếp hạng chúng.

### 2.9 W9 — Lỗi im lặng không có lưới bắt

Có ba sự cố thật, cả ba đều cho ra báo cáo "trông hợp lệ":
1. ultralytics 8.4.x khiến `best.pt` detect 0. Đáng chú ý là YOLO26 matchsplit lại được *train* trên 8.4.117 (`yolo26m_matchsplit.log:4`), nên cặp env/model rất dễ bị trộn nhầm.
2. `RFDETR_MODEL_PATH` để trống thì auto-pick `rfdetr_large` (`config.py:41`), checkpoint này không có `training_config.json`, nên brand id bị lệch.
3. Ngưỡng tuning trên highlights loại 94% detection trên full match.

43 unit test không bắt được lỗi nào trong ba lỗi này vì chúng không chạy model thật.

### 2.10 W10 — Sai số do sampling 2 fps (đo mới)

Script `scratchpad/eval09/fps_sampling.py` lấy 1,574+ detection ở 10 fps trong `bradford_bulls_deliverables/artifacts/team_filter_eval/data/clip*_obs.json`, conf ≥0.20. Với mỗi brand×clip, nó tính on-screen time dạng union (gap 2.5×dt như `exposure.py:55`), rồi subsample xuống 2 fps với 5 pha khác nhau:

- Tổng 42 cặp brand×clip: 10 fps cho 106.6 s, 2 fps (trung bình 5 pha) cho 108.7 s, tức **+2.0%**.
- 15 cặp có ≥2 s: bias trung vị **+2.6%** (IQR +0.6%…+4.6%). Độ trải giữa các pha: trung vị **18.7%**, max **81%** (ATM clip C: 2.5–5.5 s so với ref 3.7 s).

Kết luận: 2 fps gần như không bias ở mức trận. Dù vậy, sai số *ngẫu nhiên* ở mức clip ngắn hoặc brand ít xuất hiện là lớn, và phải nằm trong error budget. Lưu ý đây là so 2 fps với 10 fps detection, chưa phải với người ở 25 fps.

### 2.11 W11–W13 (tóm tắt)

- **W11.** Không có thẻ "sức khoẻ" theo trận (phân bố confidence, tỉ lệ UNKNOWN, tỉ lệ abstain HSV, mix shot type). Vì thế không biết khi nào một trận mới nằm ngoài phân bố huấn luyện.
- **W12.** Dataset, split manifest và nhãn test không nằm trong repo. Chỉ có đường dẫn `D:\`, nên không tái lập được trên Mac.
- **W13.** Brief nhắc tới "~99%" của vendor, nhưng tôi không tìm thấy nguồn công khai nào cho con số này. Relo công khai "95% accuracy rate" mà không định nghĩa metric, dữ liệu hay cách kiểm (relometrics.com, truy cập 2026-11-22). Nielsen chỉ nói "accurately detects … whenever a sponsor's logo is visible to the human eye" (2017) và "expert human analysis". Không vendor nào công bố CI hay giao thức.

---

## 3. SOTA — các hướng hiện có

### 3.1 Đo agreement giữa hệ thống và người (và giữa người với người)

- **Krippendorff's α.** Áp dụng cho số coder bất kỳ, dữ liệu thiếu, và thang nominal/interval/ratio (Hayes & Krippendorff 2007). Hợp với nhãn *brand-presence* (nominal) và *readability 0/1/2* (ordinal). Quy ước thường dùng: α ≥ 0.80 thì tin được, 0.667–0.80 thì tạm. Quy ước này từ sách Krippendorff, tôi chưa kiểm trang. **Phù hợp:** dùng cho IAA trên 20% mẫu double-label.
- **ICC.** Koo & Li (2016) hướng dẫn chọn ICC theo model/type/definition. Với hệ thống so với người trên exposure-seconds, nên dùng *two-way, absolute agreement, single rater*, tức ICC(A,1). Ngưỡng của họ: >0.90 là excellent, 0.75–0.90 là good. **Phù hợp**, nhưng ICC phụ thuộc biên độ giữa các brand, nên chỉ dùng kèm Bland–Altman.
- **Bland–Altman.** Đo bias và 95% limits of agreement (bias ± 1.96·SD của hiệu). Đây là chuẩn cho bài toán "hai phương pháp đo cùng một đại lượng" (Bland & Altman 1986). Exposure-seconds có sai số *tỉ lệ* (brand nhiều giây sai nhiều giây), nên làm trên log hoặc trên hiệu tương đối. CI của LoA có nửa độ rộng ≈ 1.96·√(3/n)·SD: n=30 cho 0.62·SD, n=80 cho 0.38·SD. **Đây là metric chính của L3.**
- **Lin's CCC** gộp precision và accuracy thành một số (Lin 1989). Hữu ích làm số tóm tắt cho dashboard. Tôi chưa kiểm lại link trong phiên này, xem mục tham khảo.

### 3.2 Audit dựa trên lấy mẫu: bound nhị thức và acceptance sampling

- **Clopper–Pearson** (exact) và **Wilson** (Brown, Cai & DasGupta 2001 khuyến nghị Wilson/Jeffreys cho n nhỏ vì Wald có coverage tệ). Với audit, dùng CP one-sided upper bound vì nó bảo thủ.
- **Quy tắc "300 detection, 0 lỗi → ≤1%".** Đây là *rule of three* (Hanley & Lippman-Hand 1983): 0 sự kiện trong n lần thì cận trên 95% ≈ 3/n. Tính chính xác: 0/300 cho upper one-sided 95% = **0.99%**, two-sided CP = 1.22%. Nếu có 1, 2, 3 lỗi thì cận trên two-sided là 1.84%, 2.39%, 2.89%. Số mẫu cần để chứng minh p ≤ p₀ ở 95% one-sided:

  | p₀ | c=0 lỗi | c=1 | c=2 | c=3 |
  |---|---|---|---|---|
  | 1% | 299 | — | — | — |
  | 2% | 149 | 236 | 313 | 386 |
  | 5% | 59 | 93 | 124 | 153 |

  **Ba điều kiện thường bị quên.**
  1. Mẫu phải *độc lập*. Detection trong cùng track hay cùng shot có tương quan, và design effect 1+(m−1)ρ với m=20 detection/track, ρ=0.3 bằng 6.7. Khi đó "300 detection" chỉ tương đương khoảng 45 mẫu độc lập. Giải pháp: lấy tối đa 1 detection mỗi track/segment.
  2. Rule này giới hạn *tỉ lệ detection sai*, không phải *giây sai* hay *tiền sai*.
  3. Nó **không nói gì về logo bị bỏ sót**, vì audit precision không thấy được recall.
- **Acceptance sampling** (ISO 2859-1, AQL) là khung công nghiệp cho kế hoạch (n, c). Tôi không truy cập được bản chuẩn, chỉ dùng như khái niệm [IND].
- **Stratified sampling** (Cochran). Phân tầng theo shot type (wide/medium/close/replay/graphic) giảm phương sai khi sai số khác nhau giữa các tầng. Ở dự án này recall chênh 0.9 so với 0.5 giữa close và wide, nên đúng là trường hợp đó. Dùng phân bổ Neyman: n_h ∝ N_h·σ_h.
- **PPS / monetary-unit sampling** (kiểm toán tài chính). Lấy mẫu với xác suất tỉ lệ với giá trị, nên lỗi trên segment đắt tiền được tìm thấy trước. Đây là khái niệm chuẩn trong kiểm toán; tôi không dẫn nguồn cụ thể (chưa kiểm).

### 3.3 Đánh giá tiết kiệm nhãn: PPI và active testing

- **Prediction-Powered Inference** (Angelopoulos et al., *Science* 2023, arXiv 2301.09633). Ta có N đơn vị có dự đoán của model (mọi cửa sổ 10 s của trận) và n ≪ N đơn vị có nhãn người. Ước lượng θ̂ = mean(f(X) trên N) + mean(Y − f(X) trên n). CI chỉ phụ thuộc phương sai của "rectifier" Y − f(X). CI luôn hợp lệ dù model sai, và hẹp hơn CI chỉ dùng n nhãn khi model tốt. **Rất phù hợp.** Nó biến audit 30–60 cửa sổ thành "exposure KLG = X [CI]" cho *toàn trận*. Cài đặt được trong khoảng 30 dòng numpy (có package `ppi_py`, giấy phép chưa kiểm).
- **Active testing** (Kossen et al., ICML 2021). Chọn điểm test có lợi nhất để gán nhãn, dùng trọng số để khử bias. Hữu ích về sau, nhưng làm phức tạp audit. Với 3 tháng, stratified + PPI đơn giản hơn và dễ giải thích cho club hơn.

### 3.4 Phân tích lỗi detection

- **TIDE** (Bolya et al., ECCV 2020). Tách mAP thành lỗi cls/loc/both/dupe/background/missed. Dự án đã biết các lỗi "cls" (mcp→ATM, Top Notch trên scoreboard) và "background" (graphic). TIDE định lượng chúng; package `tidecv` thay thế được COCO eval. **Phù hợp, rẻ.**
- **FiftyOne** (Voxel51, lõi Apache-2.0). Duyệt prediction so với GT, lọc theo conf/brand/shot, tìm near-duplicate bằng embedding (đúng thứ cần cho W5) và mistakenness. Chạy local trên Mac.

### 3.5 Tracking

**HOTA** (Luiten et al., IJCV 2021, arXiv 2009.07736) cân bằng detection, association và localisation. Với dự án này chỉ cần dạng nhẹ: ID-switch rate trên 5 cửa sổ có nhãn track. Lý do là business metric (union theo brand) ít nhạy với ID switch *trong cùng đội*. Ngược lại, ID switch *giữa hai đội* thì quan trọng (doc 03, doc 04).

### 3.6 Conformal prediction cho detection

- Nền tảng: Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction" (arXiv 2107.07511). Conformal risk control (arXiv 2208.02814) kiểm soát một loss bất kỳ, ví dụ tỉ lệ FP, ở mức α.
- Detection: Timans et al., ECCV 2024 (arXiv 2403.07263) đưa ra two-step conformal cho label set và box interval. SeqCRC (arXiv 2505.24038) mở rộng conformal risk control cho detection.
- **Phù hợp một phần.** Interval của toạ độ box không phải đại lượng club quan tâm. Có hai chỗ dùng được: (a) hiệu chỉnh ngưỡng conf để đảm bảo FP-rate ≤ α trên calibration match; (b) báo cáo khoảng cho exposure. Tuy nhiên conformal cần *exchangeability*, mà giả định này **bị phá giữa các trận** (kit, ánh sáng, broadcaster). PPI với nhãn audit *của chính trận đó* không cần giả định này. Vì vậy chọn PPI cho báo cáo, conformal chỉ là thí nghiệm phụ.

### 3.7 Drift và tổng quát hoá

- **Failing Loudly** (Rabanser et al., NeurIPS 2019). Kiểm định hai mẫu trên biểu diễn giảm chiều từ model pretrained là cách phát hiện shift tốt nhất trong nghiên cứu của họ. Dự án đã có sẵn embedding SigLIP/DINOv2, nên chỉ cần MMD hoặc KS trên embedding cùng phân bố confidence.
- **WILDS** (Koh et al., ICML 2021). Bài học chính: OOD luôn thấp hơn ID đáng kể, và phải đánh giá trên *domain thật bị giữ lại* (bệnh viện, camera, địa điểm). Với dự án này, domain gồm club, kit, broadcaster và ánh sáng. Từ đó suy ra thiết kế leave-one-domain-out ở §4.6.

### 3.8 Tài liệu hoá và leakage

- **Model Cards** (Mitchell et al., FAT* 2019) và **Datasheets for Datasets** (Gebru et al., arXiv 1803.09010) ghi intended use, kết quả theo nhóm điều kiện, và giới hạn.
- **Kapoor & Narayanan** (Patterns 2023). Leakage đã gây lỗi tái lập ở ít nhất 294 bài thuộc 17 ngành; nhóm tác giả đề xuất "model info sheets". Đây là dạng checklist đúng cho W5.

### 3.9 Công cụ (local trên Mac)

| Công cụ | Vai trò | Giấy phép | Ghi chú |
|---|---|---|---|
| DVC | Version cho dataset/nhãn/benchmark; `dvc metrics diff` | Apache-2.0 (theo hiểu biết của tôi, chưa kiểm LICENSE trong phiên này) | Remote là ổ ngoài hoặc Google Drive |
| W&B | Đã dùng cho RF-DETR (`rfdetr_matchsplit_r896.log:24-29`) | SaaS | Giữ cho training. Kết quả eval thì lưu local |
| MLflow (file store) | Phương án thay W&B, offline | Apache-2.0 | Chỉ cần nếu muốn bỏ hẳn cloud |
| FiftyOne | Error analysis, dedup | Apache-2.0 (lõi) | pip, chạy local |
| Label Studio | Gán nhãn brand-presence/readability theo frame | Apache-2.0 (theo awesome-open-data-annotation, chưa kiểm repo) | pip, không cần Docker. **Chọn** |
| CVAT | Gán nhãn box/video track | MIT (cùng nguồn) | Cần Docker. Dùng khi cần nhãn track |
| Roboflow | Đang dùng cho box train | SaaS | Giữ cho train. **Nhãn benchmark không được nằm ở đây** (tránh Label Assist + export lẫn split) |

### 3.10 Hệ thống tương tự và cách vendor "tuyên bố accuracy"

- **ExposureEngine** (Sarkhoosh et al., arXiv 2510.04739, 2025, bóng đá Thuỵ Điển). Dùng OBB, 1,103 frame, 670 logo; mAP@0.5 0.859, P 0.96, R 0.87. Cũng **không** công bố so sánh thời lượng exposure với người. Khoảng trống W1 là chung của lĩnh vực, không riêng dự án này, nên lấp được nó là đóng góp có thể công bố.
- **Relo Metrics:** "95% accuracy rate", không định nghĩa.
- **Nielsen (vBrand):** "frame-by-frame … visible to the human eye", và "expert human analysis" cho định giá.
- **EDO** (whitepaper): "90% … found and logged correctly prior to human review". Câu này ngầm định quy trình *AI + người sửa*, tức con số cuối cùng là con số đã qua người.
- **Diễn giải.** Khi vendor nói "~95–99%", gần như chắc chắn đó là (a) precision ở mức detection hoặc segment, (b) *sau* bước human QC, (c) không có CI và không có recall. Báo cáo của LogoLens nên nói rõ hơn: precision CI, recall CI, sai số giây, theo đúng §4.3. Như vậy nó minh bạch hơn vendor chứ không chỉ "ngang".

---

## 4. Giải pháp đề xuất

### 4.1 Kiến trúc đánh giá: LL-Bench ba tầng

```
T0  golden clips (6 × 26–30 s, frozen)  → chạy mỗi commit, ~3 phút MPS, so với snapshot
T1  detection frame set (61 ảnh cũ = "T1-legacy", đóng băng + 300 ảnh mới lấy theo thời gian)
T2  end-to-end full matches: 1 dev + 3 test + 1 cross-club pilot, nhãn brand-presence 2 fps
    trên cửa sổ 10 s phân tầng theo shot type
```

Code mới nằm trong một package `eval/`: `eval/run.py`, `eval/metrics.py`, `eval/audit.py`, `eval/ppi.py`. Package chỉ *đọc* output của analysis (JSON detection/segment, như `export_sponsor_tracking.py` đã làm) và không chạm vào pipeline.

### 4.2 Giao thức benchmark

**Chọn trận (đơn vị độc lập là trận).**

| Vai trò | Trận | Lý do |
|---|---|---|
| Dev (được phép tune) | Bradford v Castleford (H), `NxdX4U8A8Q4`, 720p | Đã "bị đốt": team-filter eval, clip A–E, chọn ngưỡng. Chỉ dùng để tune |
| Test-1 | 1 full match áo trắng, BullsTV, ban ngày, **chưa ai mở** | Điều kiện chuẩn |
| Test-2 | 1 full match floodlit hoặc broadcaster khác (Sky nếu có) | Shift về ánh sáng/encoder |
| Test-3 | 1 full match kit khác (away/black hoặc alternate) | Leave-one-kit-out: checkpoint hiện tại là `auto_label_white` |
| Pilot cross-club | 1 trận của club khác, chỉ có "inputs của club mới" (logo + ảnh kit + 1 video) | Mô phỏng onboarding (§4.6) |

Quy tắc loại trừ:
- Mọi video ID trong M01–M08 và ba ID "training-adjacent" đều bị loại.
- Thêm kiểm tra *cùng fixture* (đối thủ + ngày) chứ không chỉ kiểm tra ID.
- Chạy dedup FiftyOne/pHash giữa frame test với toàn bộ train. Bất kỳ cặp nào có Hamming ≤ 6 (pHash 64-bit) đều phải xem tay.

**Lấy mẫu trong trận.**
1. Ingest (doc 01) đã có hoặc sẽ có shot boundary. Mỗi shot được gán shot type tự động: wide/medium/close theo chiều cao person-box trung vị, replay/graphic theo mask overlay của doc 04. Người chỉ sửa nhãn shot type trong lúc gán nhãn.
2. Chia trận thành các cửa sổ 10 s. Lấy **30 cửa sổ mỗi trận**, phân tầng theo shot type chiếm ưu thế. Phân bổ theo Neyman với σ_h ước lượng từ dev match, nhưng mỗi tầng ít nhất 4 cửa sổ. Thêm một tầng "high-value" PPS theo QualityExposure của hệ thống (khoảng 6 cửa sổ) để bắt lỗi tại nơi tập trung tiền.
3. Mỗi cửa sổ có 20 frame ở 2 fps. Gán nhãn ở đúng timestamp hệ thống lấy mẫu (`frames.py`), để tách sai số model khỏi sai số sampling. Riêng 5 cửa sổ/trận gán thêm ở 10 fps để đo sai số sampling so với người (W10).

**Đơn vị nhãn (granularity).** Đây là lựa chọn chính để giữ ngân sách nhãn thấp.

| Trường | Kiểu | Thời gian ước tính |
|---|---|---|
| `shot_type` | 1 trong 6 (wide/medium/close/replay/graphic/other) | ~1 s/frame (thường giữ nguyên cả cửa sổ) |
| Với mỗi brand trong roster, **trên áo Bradford** | `readability ∈ {0 không thấy, 1 nhận ra được brand, 2 đọc rõ}` cộng `count` (số instance) | 6–12 s/frame |
| Brand xuất hiện **ngoài áo Bradford** (board, overlay, đối thủ, scoreboard) | cờ | ~1 s |
| Box | **Chỉ** trên 150 frame/trận lấy ngẫu nhiên trong các cửa sổ, cho T1/L1 | ~45–60 s/frame |

- *Định nghĩa "countable"* (viết vào hướng dẫn gán nhãn, đồng bộ với `docs/08`): readability ≥1, tức một người xem bình thường ở 1080p nhận ra được brand. readability 2 là "đọc được chữ hoặc nhận diện logo không cần đoán". Thang 0/1/2 cũng là dữ liệu cho doc 06 (VQS so với cảm nhận) và mối lo số 3 của chủ dự án (familiarity).
- *Gán nhãn mù.* Người gán nhãn **không thấy** prediction ở lượt brand-presence. Lý do là tránh anchoring (W4, W7). Box ở T1 có thể dùng pre-annotation, nhưng chỉ *sau* khi có lượt mù trên cùng frame.
- *IAA.* 20% số cửa sổ (6/trận) do người thứ hai gán độc lập: bạn cùng lớp, supervisor, hoặc nhân viên club. Ngưỡng Krippendorff α (nominal, brand-presence) ≥ 0.80. Nếu thấp hơn thì sửa hướng dẫn rồi gán lại.

**Ngân sách gán nhãn.**

| Hạng mục | Khối lượng | Giờ |
|---|---|---|
| Brand-presence + readability, 4 trận (dev+3 test) × 600 frame × ~10 s | 2,400 frame | ~6.7 h |
| 10 fps sampling-check, 4 trận × 5 cửa sổ × 100 frame × ~6 s | 2,000 frame | ~3.3 h |
| Double-label 20% | 480 frame | ~1.4 h (người thứ hai) |
| Box T1, 4 trận × 150 frame × ~50 s | 600 frame | ~8.3 h |
| Pilot cross-club (presence + 100 box) | 600 + 100 | ~3 h |
| Audit trên 3 báo cáo (§4.5) | 3 × ~45 phút | ~2.3 h |
| **Tổng** | | **~25 h** (+ ~3 h dự phòng) |

### 4.3 Hệ metric L1 → L4

| Tầng | Câu hỏi | Metric | Báo cáo kèm |
|---|---|---|---|
| **L1 Detection** | Model có định vị và nhận đúng brand trên frame? | mAP@0.5 (mọi class và class n≥5), AP/class kèm support, P/R tại conf *đang deploy*, TIDE breakdown | Phân tầng theo shot type; cluster-bootstrap CI theo *trận/shot* |
| **L2 Logo-instance** | Ở frame t, brand b có hiện trên áo Bradford không, và hệ thống có báo đúng không (sau team filter + ownership)? | Precision và recall theo (frame, brand) với readability ≥1; tách riêng cho readability = 2 | Wilson/CP CI; ma trận lỗi: wrong-brand / off-kit / graphic / miss |
| **L3 Exposure-seconds** | Tổng giây (union) theo brand × trận có khớp với người? | Bias tương đối, Bland–Altman LoA (trên log), Lin CCC, ICC(A,1); sai số tổng trận | Ước lượng theo tầng và PPI cho toàn trận ± CI |
| **L4 EMV** | Tiền và *tỉ trọng* giữa các brand có khớp? | Sai số tương đối EMV theo brand (giữ CPM/audience cố định). **Share-of-value error** (điểm %) và Kendall τ của thứ hạng brand | Tách khỏi sai số *giá* (doc 08) |

Hai ghi chú thiết kế:
- Với giá cố định, EMV tỉ lệ thuận với QualityExposure (`pricing.py:37-53`). Vì vậy L4 *không* đo được tính đúng của công thức giá. Nó chỉ đo việc đo lường lan truyền vào tiền như thế nào. Tính hợp lệ của giá là câu hỏi của doc 08: so với rate card, hoặc khảo sát recall.
- QualityExposure = Σ giây × VQS × weight. Người không đo được VQS trực tiếp. L3 vì vậy đo *giây thô* với người, còn *trọng số chất lượng* được kiểm qua tương quan Spearman giữa VQS và readability 0/1/2 (doc 06).

### 4.4 Ngưỡng chấp nhận (đề xuất ban đầu, sẽ chỉnh sau khi có baseline tuần 4)

| Metric | Ngưỡng "đạt để giao báo cáo" | Ngưỡng "đạt để claim tổng quát hoá" |
|---|---|---|
| L1 mAP@0.5 (n≥5) held-out | ≥0.90 trên test-1 | ≥0.80 trên test-3 / pilot |
| L1 recall tại conf deploy, theo shot type | close/medium ≥0.85; wide báo cáo kèm CI, cận dưới ≥0.50 | ≤1.5× tỉ lệ miss của test-1 |
| L2 precision (frame,brand) | cận dưới CP 95% ≥0.95 | ≥0.92 |
| L2 recall (readability ≥1) | ≥0.80 toàn trận; readability=2 ≥0.90 | ≥0.70 |
| L3 bias tương đối theo brand | \|bias\| ≤10% | ≤15% |
| L3 95% LoA (brand có ≥30 s) | trong ±25% | trong ±35% |
| L3 tổng trận | trong ±10%, CI PPI chứa giá trị người | — |
| L3 CCC | ≥0.90 | ≥0.80 |
| L4 share-of-value | ≤3 điểm % mỗi brand; Kendall τ ≥0.8 | ≤5 điểm %; τ ≥0.7 |
| IAA α (brand-presence) | ≥0.80 | ≥0.80 |
| Audit precision mỗi báo cáo (§4.5) | ≤3 lỗi / 300 (cận trên ≤2.9%) | — |
| T0 golden clips | Mỗi brand ±5% giây; không brand nào xuất hiện hay biến mất; class-map hash khớp | — |

Lập luận cho ±10%: sai số sampling 2 fps ở mức trận đo được +2% (W10). Sai số chênh giữa hai người gán nhãn trong các thiết kế kiểu này thường vài phần trăm (cần đo ở tuần 3). ±10% cho model là chặt nhưng khả thi khi floor được chỉnh (doc 07). ±25% LoA thể hiện thực tế là brand nhỏ dao động mạnh (độ trải pha 18.7%).

### 4.5 Quy trình audit cho mỗi báo cáo (club có thể tin)

Mục tiêu: mỗi xlsx giao cho club có thêm một block "Kiểm chứng" ba dòng. Người không chuyên đọc được, và bên thứ ba lặp lại được.

1. **Đóng băng.** Ghi `run_manifest.json`: git SHA, SHA256 của checkpoint, `class_names` (hash), env lock, toàn bộ `settings`, SHA256 video, `sample_fps`. Thiếu manifest thì không giao báo cáo.
2. **A1, audit precision (300 mẫu).** Lấy từ các detection *được giữ*. Tối đa 1 mẫu mỗi (track, segment) để khử tương quan. Xác suất chọn tỉ lệ với `duration × visibility` của segment (PPS), cộng 20% mẫu đều để không bỏ quên segment rẻ. Seed ghi trong manifest.
   - Reviewer xem crop cùng ±1 s context và chọn: đúng / sai brand / không trên áo Bradford (đối thủ, board, LED) / graphic-replay / không phải logo.
   - UI là Label Studio, hoặc sheet có ảnh như `bradford_bulls_deliverables/artifacts/client_report` đã làm. Khoảng 6 s/mẫu, tổng ~30 phút.
   - 0 lỗi thì in "tỉ lệ sai ≤1.0% (95%)". 1–3 lỗi thì in cận trên CP và sửa các segment sai. Hơn 3 lỗi thì **không giao**: tìm nguyên nhân, thêm guard (doc 04) và chạy lại.
   - *Ghi rõ trong báo cáo:* bound này áp dụng cho *detection được giữ*, có trọng số theo giá trị.
3. **A2, audit recall (60 frame mù).** Lấy 60 timestamp đều theo thời gian và phân tầng theo shot type. Reviewer đánh dấu brand-presence và readability *không thấy output*. So với output thì ra tỉ lệ miss có CI (n≈60 frame × ~3 brand thấy được, khoảng ±6–8 điểm). Khoảng 15 phút.
4. **A3, hiệu chỉnh và CI (PPI).**
   - Với mỗi brand, θ̂ = exposure hệ thống + (trung bình của [giây người − giây hệ thống] trên các frame A2, quy ra giây).
   - Phương sai được tính theo tầng. In "Exposure (đo) X s; ước lượng hiệu chỉnh Y s [CI 95%]".
   - Nếu CI hiệu chỉnh không chứa X, gắn cờ "hệ thống lệch có hệ thống" trong báo cáo.
5. **Chữ ký.** Ghi tên reviewer, ngày, file kết quả audit (DVC-tracked). Lý tưởng nhất là reviewer bên club làm A2, vì cách đó trực tiếp xây niềm tin.

Theo memory `report-style-concise`, block này chỉ gồm *3 dòng* dưới bảng Summary: precision bound, miss-rate CI, exposure CI. Không thêm sheet.

### 4.6 Test tổng quát hoá cho club mới (leave-one-club/kit-out)

Hiện chưa có dữ liệu club khác, nên mô phỏng theo bốn trục:

| Test | Thiết kế | Đo | Ghép với |
|---|---|---|---|
| **G1 Leave-one-kit-out** | Checkpoint white-only chạy trên test-3 (kit khác) | L1/L2/L3 | doc 02, doc 04 (HSV rule chỉ dành cho kit trắng) |
| **G2 Held-out brands** | Train lại detector bỏ 3 brand: một brand chữ (Romantica), một brand có mark (Fairway), một brand hay nhầm (ATM). Đưa chúng vào bằng đường "logo image → gallery/verifier" của doc 02 | Recall/precision riêng cho 3 brand trên dev/test | doc 02 (open-set), `auto_label/` |
| **G3 Leave-one-opponent-out** (team filter) | Probe veto huấn luyện trên 10–20 click của đối thủ A, đo trên đối thủ B chưa thấy | L2 off-kit precision | doc 04 |
| **G4 Pilot club mới** | Một trận club khác. Chỉ dùng inputs club cung cấp: logo PNG, ảnh kit, quy định kit, 1 video. Thời gian setup tính bằng giờ người | L2/L3 với 30 cửa sổ; **setup-time ≤ 1 ngày** | toàn pipeline |

Tiêu chí "generalises": sai số L3 trên G1/G4 ≤1.5× sai số trên test-1, và không có lỗi im lặng (T0-style sanity pass). Nếu không đạt thì model card ghi "chưa kiểm chứng cho club/kit khác", không claim.

### 4.7 Golden clips và giám sát drift

**T0 golden clips** (6 clip): A (dense close), D (wide steady), E (wide↔close), F (Leeds), G (St Helens, có Top Notch scoreboard FP), H (Doncaster, liên tục). Tất cả đã có sẵn trong `bradford_bulls_deliverables/artifacts/client_verification_2026-10-28/clips/`. Snapshot lưu theo từng clip:
- số detection mỗi brand, giây union mỗi brand, QE mỗi brand
- hash của `class_names`
- 5 detection "sentinel" (ví dụ KLG conf 0.92 trên clip try-celebration)
- **test âm**: Top Notch trên scoreboard clip G phải bị loại *sau khi* có overlay mask (doc 04)

Ước tính thời gian: khoảng 52 frame mỗi clip × (0.17 s RF-DETR + 0.47 s team filter) ≈ 35 s, nên 6 clip mất khoảng 3.5 phút trên MPS. Chạy bằng `pytest -m golden` trước mỗi merge.

Sanity trước khi chạy bất kỳ phân tích nào (assert, không chỉ warning):
- model path tồn tại
- `training_config.json` có mặt
- `class_names` khớp registry
- clip H phải có ≥N detection (bắt lỗi ultralytics 8.4 và auto-pick)

**Thẻ drift theo trận** (sinh tự động cùng báo cáo; không có chữ ký A2 thì cờ đỏ chặn việc giao):
- MMD trên embedding SigLIP/DINOv2 của 200 frame so với tập train (Rabanser). Cờ khi p<0.01 *và* MMD vượt phân vị 95 của các trận train.
- KS trên phân bố confidence của detection so với dev
- detection/phút theo brand so với trung vị lịch sử (±50%)
- tỉ lệ UNKNOWN/abstain của team filter; tỉ lệ HSV abstain
- mix shot type; độ phân giải/encoder

Bất kỳ cờ nào bật lên cũng bắt buộc A2 dùng 120 frame thay vì 60.

### 4.8 Experiment tracking nhẹ trên Mac

```
eval/
  benchmark/          # DVC-tracked: manifests (video SHA, cửa sổ, seed), nhãn Label Studio export (JSON)
  golden/             # snapshot T0 (JSON, git)
  results/<run_id>/   # metrics.json, per_window.csv, bland_altman.png, run_manifest.json
dvc.yaml              # stage: analyse → score ; `dvc metrics diff main` so sánh
MODEL_CARD.md, DATASHEET.md   # sinh một phần từ results/
```

- **DVC** (remote: ổ ngoài) cho dataset và nhãn, giải quyết W12. Đưa bản sao `datasets/` từ `D:\` về.
- **W&B** giữ cho training (đã dùng). Eval *không* phụ thuộc cloud.
- **FiftyOne** để xem lỗi L1/L2 và dedup (W5).
- **Label Studio** (pip, local) cho nhãn T2/A2. Có hai template: "frame brand-presence" và "audit crop".
- **Model card** một trang: intended use (Bradford, áo trắng, broadcast ≥720p), bảng L1–L4 có CI theo shot type và theo trận, known failure modes (Top Notch scoreboard, mcp→ATM, black kit chưa kiểm, LED board), env pin.
- **Datasheet:** nguồn video, quy tắc split, kết quả dedup, quy trình gán nhãn, IAA.

### 4.9 Phương án dự phòng, chi phí, rủi ro

- *Không lấy được full match mới:*
  - Dùng các full game sẵn có ngoài M01–M08, chỉ chọn trận chưa từng dùng để tune.
  - Nếu chỉ có highlights thì vẫn làm được, nhưng metric tách riêng và *không* claim cho full match.
  - Cách tệ nhất: dùng nửa sau của trận dev làm test. Cách này kém vì cùng điều kiện, phải ghi rõ.
- *Không có người thứ hai cho IAA:* chính chủ dự án gán lại 6 cửa sổ sau 2 tuần (intra-rater, test–retest). Cách này yếu hơn và phải ghi rõ.
- *Thiếu thời gian gán nhãn:* giảm xuống 20 cửa sổ/trận. CI L3 rộng thêm khoảng 22% (√(30/20)).
- *Compute:* full benchmark (4 trận) khoảng 6 h MPS, chạy qua đêm, chỉ 3 lần (tuần 4, 8, 12). Golden khoảng 3.5 phút. Nếu cần nhanh hơn thì cache detection theo hash (model, video) để eval tầng sau mà không chạy lại detector.
- *Rủi ro chính:*
  1. Định nghĩa "countable" của người khác với định nghĩa ngầm của nhãn train, gây bias hệ thống. Giảm bằng cách tách kết quả theo readability 1 và 2.
  2. Ngưỡng ±10% có thể không đạt ngay. Lúc đó báo cáo kèm CI rộng vẫn trung thực hơn point estimate.
  3. Overfit lên test do lặp: test chỉ được *chạy chấm* đúng 2 lần (tuần 4 baseline, tuần 12 final). Mọi tuning làm trên dev.
- *Effort:*
  - Code `eval/` (metrics, PPI, audit sampler, golden): khoảng 5–6 ngày công
  - Thiết lập Label Studio và hướng dẫn gán nhãn: 1 ngày
  - Model card/datasheet: 1 ngày
  - Gán nhãn: khoảng 25 h, tức khoảng 4 ngày công
  - Phân tích và viết: 3 ngày
  - **Tổng khoảng 15 ngày công** trên 12 tuần

---

## 5. Kiểm chứng (của chính hệ thống đánh giá)

| Thí nghiệm | Metric | Ngưỡng chấp nhận | Dữ liệu |
|---|---|---|---|
| E1 IAA | Krippendorff α brand-presence; α ordinal readability | ≥0.80 / ≥0.67 | 6 cửa sổ/trận double-label |
| E2 Sampling 2 fps so với người 10 fps | Bias và LoA của giây | \|bias\| ≤3%, LoA ±15% ở mức trận | 5 cửa sổ/trận ở 10 fps |
| E3 Dedup leakage | Số cặp pHash ≤6 giữa test và train | 0 cặp chưa giải thích | Toàn bộ dataset (cần chép từ `D:\`) |
| E4 Kiểm coverage của PPI | Coverage thực nghiệm của CI 95% khi lấy lại mẫu cửa sổ từ trận dev đã gán nhãn đủ (bootstrap 1,000 lần với n=30 trong 60 cửa sổ dev) | 0.92–0.98 | Dev match: 60 cửa sổ |
| E5 Baseline end-to-end | L1–L4 cho config "as-shipped" và "tuned" (floor 0.002, min_seg 0.2) | Không có ngưỡng. Đây là đường "trước" cho mọi doc | Dev + test (lần chấm test thứ nhất) |
| E6 Golden bắt lỗi | Cố ý cài 3 lỗi đã biết (ultralytics 8.4 env; `RFDETR_MODEL_PATH` rỗng; floor 0.1) | T0 fail cả 3 | T0 |
| E7 Audit dry-run | A1/A2/A3 trên báo cáo dev; thời gian thực hiện | ≤60 phút người; kết quả A3 nằm trong CI của T2 | Dev |
| E8 Drift card | Thẻ có cờ trên test-3 (kit khác) và không cờ trên test-1 | Đúng 2/2 | Test-1, test-3 |

---

## 6. Lộ trình 3 tháng (nối các doc 01–08)

| Tuần | Việc của doc 09 | Phụ thuộc / phục vụ |
|---|---|---|
| **1** | `eval/` khung; `run_manifest`; T0 golden clips cùng sanity assert (E6); sửa `tests/` root, cập nhật `TESTING_GUIDE.md`; model card v0 | **02** (hash checkpoint, class map); **01** (ghi `sample_fps`, timestamp chính xác) |
| **2** | Chọn và khoá trận dev/test; dedup (E3); viết hướng dẫn "countable/readability"; dựng Label Studio; gán nhãn pilot 1 cửa sổ | **01** (shot boundary và shot type tự động để phân tầng); **04** (overlay mask dùng làm nhãn replay/graphic) |
| **3** | Gán nhãn dev (60 cửa sổ) cùng double-label; E1; 10 fps check (E2) | **01** (quyết định giữ 2 fps hay đổi dựa trên E2) |
| **4** | Gán nhãn test-1/2/3 (lượt mù); **chấm test lần 1: baseline E5** (as-shipped vs tuned); E4 (PPI coverage) | Số "trước" cho **02–08** |
| **5** | L1 phân tầng và TIDE cho các ứng viên detector; L2 cho team filter v3 | **02** (detector, verifier); **04** (default-keep + guards). Mọi tuning chỉ trên dev |
| **6** | Đo nhẹ ID-switch và track "mixed" trên 5 cửa sổ có nhãn track (CVAT) | **03** (tracking); **04** (mask + depth ownership) |
| **7** | Độ đúng body-zone: 200 logo lấy mẫu → confusion 18 slot; nghiên cứu readability: Spearman(VQS, readability) | **05** (body zones); **06** (VQS so với cảm nhận) |
| **8** | Tune lại `visibility_floor`, `min_segment_seconds`, trọng số duration **chỉ trên dev**; chạy full benchmark lần 2 (trên dev, không chấm test) | **07** (exposure) |
| **9** | L4: share-of-value, Kendall τ; đưa CI (PPI) vào xlsx; tách sai số đo và sai số giá | **08** (valuation, clutter, discount) |
| **10** | Tổng quát hoá G1–G4: train lại bỏ 3 brand (Colab GPU nếu cần), pilot club mới | **02** (open-set), **04** (probe từ 10–20 click) |
| **11** | Dry-run audit A1–A3 trên một báo cáo đầy đủ (E7); drift card (E8); hoàn thiện model card và datasheet | Toàn pipeline |
| **12** | **Chấm test lần 2 (final, duy nhất)**; báo cáo cuối với CI; buffer | Tất cả |

Đường găng: shot type (01) → lấy mẫu phân tầng → gán nhãn T2 (tuần 3–4) → mọi so sánh của 02–08. Nếu tuần 4 chưa có baseline, các doc khác chỉ còn so được bằng mAP, tức là quay lại đúng vấn đề W1.

---

## 7. Tài liệu tham khảo

**Thống kê, agreement, lấy mẫu**
- [PR] Hayes, A. F., & Krippendorff, K. (2007). Answering the call for a standard reliability measure for coding data. *Communication Methods and Measures* 1(1):77–89. https://doi.org/10.1080/19312450709336664
- [PR] Koo, T. K., & Li, M. Y. (2016). A guideline of selecting and reporting intraclass correlation coefficients for reliability research. *J Chiropr Med* 15(2):155–163. https://doi.org/10.1016/j.jcm.2016.02.012 (PMC4913118)
- [PR] Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet* 327(8476):307–310. Trích dẫn kinh điển, không mở lại trong phiên này.
- [PR] Lin, L. I. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics* 45(1):255–268. Trích dẫn kinh điển, không mở lại trong phiên này.
- [PR] Brown, L. D., Cai, T. T., & DasGupta, A. (2001). Interval estimation for a binomial proportion. *Statistical Science* 16(2):101–133. https://doi.org/10.1214/ss/1009213286
- [PR] Hanley, J. A., & Lippman-Hand, A. (1983). If nothing goes wrong, is everything all right? Interpreting zero numerators. *JAMA* 249(13):1743–1745. https://jamanetwork.com/journals/jama/article-abstract/389714
- [PR] Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika* 26(4):404–413. Kinh điển, không mở lại.
- [IND] ISO 2859-1, Sampling procedures for inspection by attributes. Không truy cập bản chuẩn; chỉ dùng như khái niệm.
- [IND] Cochran, W. G., *Sampling Techniques* (Wiley): stratified sampling, phân bổ Neyman. Không kiểm số trang.

**Đánh giá tiết kiệm nhãn, conformal**
- [PR] Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T. (2023). Prediction-powered inference. *Science* 382(6671):669–674. https://doi.org/10.1126/science.adi6000 · arXiv https://arxiv.org/abs/2301.09633
- [CODE] `ppi_py`: https://github.com/aangelopoulos/ppi_py (giấy phép chưa kiểm)
- [PR] Kossen, J., Farquhar, S., Gal, Y., & Rainforth, T. (2021). Active testing: Sample-efficient model evaluation. *ICML 2021*. https://proceedings.mlr.press/v139/kossen21a.html · https://arxiv.org/abs/2103.05331
- [PRE] Angelopoulos, A. N., & Bates, S. A gentle introduction to conformal prediction and distribution-free uncertainty quantification. https://arxiv.org/abs/2107.07511
- [PRE] Angelopoulos, A. N., et al. Conformal risk control. https://arxiv.org/abs/2208.02814
- [PR] Timans, A., Straehle, C.-N., Sakmann, K., & Nalisnick, E. (2024). Adaptive bounding box uncertainties via two-step conformal prediction. *ECCV 2024*. https://arxiv.org/abs/2403.07263
- [PRE] Sequential conformal risk control for object detection (SeqCRC), 2025. https://arxiv.org/abs/2505.24038 (chỉ đọc abstract)

**Lỗi detection, tracking, shift, leakage**
- [PR] Bolya, D., Foley, S., Hays, J., & Hoffman, J. (2020). TIDE: A general toolbox for identifying object detection errors. *ECCV 2020*. https://arxiv.org/abs/2008.08115 · [CODE] https://github.com/dbolya/tide
- [PR] Luiten, J., et al. (2021). HOTA: A higher order metric for evaluating multi-object tracking. *IJCV*. https://arxiv.org/abs/2009.07736 (không mở lại trong phiên này)
- [PR] Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). Failing loudly: An empirical study of methods for detecting dataset shift. *NeurIPS 2019*. https://arxiv.org/abs/1810.11953 · [CODE] https://github.com/steverab/failing-loudly
- [PR] Koh, P. W., et al. (2021). WILDS: A benchmark of in-the-wild distribution shifts. *ICML 2021*. https://arxiv.org/abs/2012.07421
- [PR] Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9):100804. https://doi.org/10.1016/j.patter.2023.100804

**Tài liệu hoá**
- [PR] Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\* 2019*. https://arxiv.org/abs/1810.03993
- [PRE] Gebru, T., et al. Datasheets for datasets. https://arxiv.org/abs/1803.09010 (không mở lại trong phiên này)

**Công cụ**
- [CODE] FiftyOne (Voxel51), Apache-2.0 core: https://github.com/voxel51/fiftyone
- [CODE] Label Studio: https://github.com/HumanSignal/label-studio · CVAT: https://github.com/cvat-ai/cvat. Giấy phép (Apache-2.0 / MIT) lấy theo https://github.com/zenml-io/awesome-open-data-annotation, chưa kiểm LICENSE gốc.
- [CODE] DVC: https://github.com/iterative/dvc (giấy phép chưa kiểm trong phiên này)

**Hệ thống tương tự và vendor**
- [PRE] Sarkhoosh, M. H., et al. (2025). ExposureEngine: Oriented logo detection and sponsor visibility analytics in sports broadcasts. https://arxiv.org/abs/2510.04739
- [V] Relo Metrics, trang chủ: "95% accuracy rate", không định nghĩa (truy cập 2026-11-22). https://relometrics.com
- [V] Nielsen (2017). Nielsen acquires AI-powered sports marketing startup vBrand. https://www.nielsen.com/news-center/2017/nielsen-acquires-artificial-intelligence-powered-sports-marketing-startup-vbrand
- [V] EDO whitepaper, Sponsored Ad Outcomes: "90% … found and logged correctly prior to human review". https://www.edo.com/hubfs/Reports/EDO%20Whitepaper%20-%20Sponsored%20Ad%20Outcomes.pdf (chỉ đọc qua kết quả search)

**Đo trong dự án này**
- `bradford_bulls_research/dissertation/LogoLens_MSc_Dissertation_v16.md` §3.1–3.2, §5.1–5.2 (split, Table 3–4, Table 7)
- `bradford_bulls_data/models/runs/rfdetr_matchsplit_r896.log`, `bradford_bulls_data/models/runs/yolo26m_matchsplit.log`
- `bradford_bulls_deliverables/artifacts/team_filter_eval/` (1,574 detection Castleford)
- `bradford_bulls_deliverables/artifacts/client_verification_2026-10-28/README.md`
- Đo mới 2026-11-22:
  - `scratchpad/eval09/fps_sampling.py` (2 fps so với 10 fps: +2.0% tổng, độ trải pha trung vị 18.7%)
  - bảng CP/sample-size ở §3.2
  - `backend/tests` 43 pass; `tests/` root lỗi collection

---

## 8. Đã làm (2026-11-29)

Nhánh `feat/temporal-timeline`.

### 8.1 Trạng thái từng điểm yếu

| # | Trạng thái | Ở đâu |
|---|---|---|
| W1 Không có metric end-to-end so với người | Chưa làm (cần nhãn T2) | 09b E1 |
| W2, W3 Test detection nhỏ, bị dùng lặp | Chưa làm | 09b E1, E3 |
| W4 Nhãn có model hỗ trợ | Chưa làm | 09b E1 |
| W5 Leakage | Chưa làm (cần dataset gốc ở máy Windows) | 02b L9 |
| W6 Team-filter eval vòng tròn | **Một phần:** doc 04 kiểm bằng mắt cả hai chiều; kết quả có `teamFilter.byState` | 04b T2 |
| W7 Kiểm tra không mù | Chưa làm | 09b E8 |
| W8 Không có khoảng tin cậy | **Một phần:** thẻ sức khoẻ cảnh báo khi số không nên tin nguyên trạng. CI cần audit có nhãn | 09b E2, 07b X3 |
| W9 Lỗi im lặng | **Phần lớn xong:** golden clips, thẻ sức khoẻ, provenance detector (doc 02), lỗi team filter được báo (doc 04) | 09b E6 |
| W10 Sai số do 2 fps | Đã đo (doc 01, 03); phép kiểm bất biến fps không cần nhãn có trong `notebooks/01_ingest_sampling.ipynb` | — |
| W11 Drift | **Một phần:** thẻ sức khoẻ bắt các dạng drift hay gặp (team filter bỏ phần lớn, quyết định dựa vào chính sách, floor bỏ phần lớn). Drift trên embedding (MMD/KS) chưa làm | 09b E5 |
| W12 Model card, manifest | **Một phần:** `runManifest` và `detector` trong mỗi kết quả. Model card, datasheet chưa có; dataset ở máy Windows | 09b E4 |
| W13 Định nghĩa "accuracy" | Chưa làm | 09b E9 |

### 8.2 Golden clips (W9)

- `backend/tests/test_golden.py`, marker `golden` (đăng ký trong `pyproject.toml`, mặc định loại khỏi `pytest`).
- **Chạy:** model RF-DETR thật, team filter, structure pass và exposure production trên clip G (St Helens, có scorebug Top Notch) và H (Doncaster). Không chạy pose, preview hay video phụ.
- **Cố định trong fixture:** chính sách team filter (`team_keep_unknown` / `team_keep_unassigned` = false, chính sách production hiện tại), tắt ghi refs debug vào data root. Vì vậy kết quả không phụ thuộc `backend/.env` của từng máy.
- **So với `tests/golden/snapshots.json`:**
  - manifest (tham số chính) phải trùng; đổi tham số thì báo "settings changed" thay vì "seconds moved";
  - hash class map và SHA của checkpoint;
  - không có cờ đỏ; tập cờ vàng trùng (G hiện có `team_decided_by_policy`);
  - cùng tập brand cho giây báo cáo và Screen seconds; từng brand trong khoảng max(1 s, 15 %); tổng trong 10 %;
  - tập brand bị tag đồ hoạ (G phải có Top Notch).
- **Kiểm** [ĐO-DA]: tạo snapshot, chạy lại một lần → pass, 2 clip khoảng 80 s trên MPS. Số của G khớp các lần đo trước (giây báo cáo 13,0 s).
- **Khi nào chạy:** `pytest -m golden` trước khi merge thay đổi pipeline; `UPDATE_GOLDEN=1` khi cố ý đổi số (ghi lý do vào commit).
- **Giới hạn:** chỉ 2 clip home kit; không có detection "sentinel" từng ca; snapshot là số của máy, không phải nhãn người. Nó bắt **thay đổi**, không chứng minh **đúng**.

### 8.3 Thẻ sức khoẻ và manifest (W8, W9, W11, W12)

- `app/pipeline/health.py`; kết quả có `health = [{code, level, message}]` và `runManifest`.
- **Cờ** (ngưỡng là field `health_*` trong `Settings`):

| Code | Mức | Khi nào |
|---|---|---|
| `no_detections` | đỏ | không có logo nào được giữ trong cả video (model không detect gì, như lỗi ultralytics 8.4 từng gặp; team filter bỏ hết). Checkpoint **sai nhưng vẫn detect** không bị cờ này bắt; golden test bắt qua SHA (09b E10) |
| `team_filter_failed` | đỏ | team filter được bật nhưng hỏng |
| `team_filter_drops_most` | vàng | team filter bỏ ≥ 60 % detection **vì xếp là đội kia** (`other`); phần bỏ theo chính sách nằm ở cờ dưới |
| `team_decided_by_policy` | vàng | ≥ 50 % quyết định của team filter dựa vào chính sách (unknown + unassigned) |
| `floor_drops_most` | vàng | giây báo cáo < 30 % Screen seconds |
| `structure_error` | vàng | shot cut / mask đồ hoạ không xong |
| `detector_unverified` | vàng | thiếu hash checkpoint |
| `no_audience` | info | khán giả 0 nên EMV = 0 |

- `runManifest`: các **tham số chính** làm đổi số: phiên bản code (`git describe`, hoặc `Settings.code_version` cho bản deploy không có `.git`), fps lấy mẫu, floor, gap segment, ngưỡng detector, vote brand, structure, chính sách team filter. Chưa gồm `shot_threshold`, deinterlace, các ngưỡng vote của team filter, model người, variant/resolution RF-DETR (phần sau đã có trong `detector`).
- Dashboard hiện cờ đỏ và vàng trên trang trận ("Check before use: …", "Note: …"); riêng team filter hỏng đã có badge riêng nên không lặp.
- **Vì sao tổng quát:** mọi cờ tính từ chính kết quả, không cần nhãn, nên chạy được trên mọi trận mới. Ba trong số đó tương ứng đúng các lỗi im lặng đã gặp (W9).
- **Test:** `tests/test_health.py`; `test_api` kiểm cờ `no_detections` trên video không có logo và có `runManifest`.
- **Giới hạn:** ngưỡng 60 / 50 / 30 % là lựa chọn ban đầu, chưa hiệu chỉnh. Với chính sách team filter hiện tại, nhiều trận sẽ bật cờ vàng `team_decided_by_policy` / `floor_drops_most`, và đó là đúng thực trạng doc 04 và doc 06 đo được.

### 8.4 Chưa làm

Danh sách, lý do và điều kiện xong: [09b-evaluation-backlog.md](09b-evaluation-backlog.md).
