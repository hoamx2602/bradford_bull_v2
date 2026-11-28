# 06. Visibility / VQS và mức khớp với cảm nhận của con người — đánh giá & giải pháp

> **Tóm tắt.**
> - **Vấn đề lớn nhất.** VQS hiện tại là tích của 4 thừa số không có đơn vị: `sqrt(area) × Gaussian(tâm màn hình) × YOLO conf × 1.0`. Thang đo của tích này tuỳ ý: median trên 2 trận đầy đủ chỉ là **0,0090**. Vì thế ngưỡng cứng 0,02 loại **81 %** detection (clip A: 94 %) và làm méo thị phần giữa các brand: EM Workwear giảm từ 2,4 % xuống 0,3 %, Aon từ 10,1 % xuống 5,5 %.
> - **Confidence không đo độ hiển thị.** Ở cùng một dải kích thước, median conf dao động từ **0,28 (Bartercard)** đến **0,74 (KLG)**. Như vậy brand nào được train tốt hơn thì "được nhìn thấy" nhiều hơn.
> - **Lỗi trong Gaussian vị trí.** Tài liệu ghi giá trị ở góc ≈ 0,1, thực tế là **0,026**. Gaussian này cũng mô hình hoá tâm màn hình chứ không phải nơi người xem nhìn, tức pha bóng.
> - **OBB penalty bị viết ngược.** Công thức HBB/OBB luôn ≥ 1, và hiện thừa số này luôn bằng 1,0.
> - **Giải pháp chọn: VQS v2.** VQS v2 là một xác suất có nghĩa vật lý: *P(một người xem nhìn vào pha bóng nhận ra được logo trong cửa sổ 0,5 s)*, bằng tích L × O × Q:
>   - **L — legibility** theo góc nhìn (độ) và độ lệch tâm so với điểm nhìn dự đoán, dạng psychometric function;
>   - **O — tỉ lệ không bị che**;
>   - **Q — độ nét / tương phản**.
>
>   Clutter, ngữ cảnh (replay/kịch tính) và **độ quen thuộc của brand** nằm ở lớp "impact/valuation" tách riêng, mặc định tắt và được công khai. Không còn ngưỡng cứng. Mức thời lượng (duration step) được thay bằng xác suất tích luỹ 1−Π(1−p).
> - **Hiệu chỉnh theo người thật.** Làm một nghiên cứu online với fan:
>   - nhận diện 4AFC có kiểm soát góc nhìn qua virtual chinrest;
>   - so sánh cặp kết hợp Bradley–Terry/ASAP;
>   - gaze qua webcam (WebGazer).
> - **Chi phí.** Khoảng 18–20 ngày công cộng 2–4 tuần chờ ethics approval. Compute thêm trên MPS gần như bằng 0 với gaze proxy hình học; UNISAL là tuỳ chọn.
>
> **Trạng thái 2026-11-28.** Đo lại W1/W2 trên pipeline hiện tại (5 clip, RF-DETR, mask, team filter production) [ĐO-DA]:
> - Floor 0,02 loại **74 %** detection live đã qua team filter (59–100 % theo clip). Bỏ floor thì tổng giây báo cáo 68,5 → 176 s.
> - Thị phần **giây** báo cáo đổi mạnh: KLG 34,3 → 17,6 %, AON 1,5 → 13,1 %.
> - Kiểm bằng mắt 30 detection dưới floor (mỗi track một ca): 15 rõ là logo đúng brand, 11 khớp vị trí của brand trên áo, 4 không đọc được.
>
> **Chưa đổi:** thay floor là quyết định chung với doc 07 (định nghĩa "giây"), cần người dùng duyệt. Đã sửa các mô tả sai trong code và docs (góc khung 0,026 chứ không phải 0,1; chiều của OBB penalty; confidence không phải độ nét; comment ngưỡng). VQS v2 và nghiên cứu với người xem nằm ở [06b](06b-visibility-backlog.md). Kết quả ở §8.

---

## 1. Công đoạn này làm gì (code hiện tại)

### 1.1 Công thức

`backend/app/pipeline/visibility.py`:

| Thừa số | Code | Công thức | Ghi chú |
|---|---|---|---|
| Size | `visibility.py:22-24` | `sqrt(min(1, area_HBB / (W·H)))` | diện tích HBB của logo |
| Position | `visibility.py:27-31` | `exp(-d² / (0.3·W)²)`, d = khoảng cách tâm box tới tâm khung hình (px) | σ dùng **W cho cả hai trục**; không có hệ số 2 ở mẫu nên σ hiệu dụng = 0,212·W |
| Clarity | `visibility.py:49` | `det.conf` (YOLO hoặc RF-DETR) | ngưỡng detector 0,25 cho YOLO (`config.py:175`), 0,20 cho RF-DETR (`config.py:159`) |
| OBB | `visibility.py:19`, `:50` | hằng `1.0` | docstring `:10-11` và `bradford_bulls_research/notes/LOGOS_Exposure_Pricing_Algorithm.md:33` ghi `area_HBB/area_OBB` |
| Tích | `visibility.py`, `annotate` | clamp [0,1] của tích 4 thừa số | `visibility_score()` từng lặp lại logic này (đã bỏ 2026-11-28, §8.3); số dòng trong bảng là của bản trước 2026-11-28 |

Các thành phần được lưu riêng trên `Detection` (`datatypes.py:30-38`). Chúng cũng được lưu thành "facts" theo từng detection có body zone (`orchestrator.py:149-165`), để tính lại AI % (`location_breakdown.py:49-60`). Hàm `annotate` được gọi **trước** team filter (`orchestrator.py:121`).

### 1.2 Hạ nguồn dùng VQS

- **Exposure** (`exposure.py`):
  - detection có `visibility <= 0.02` bị bỏ (`:60`, `config.py:266`);
  - run ngắn hơn 0,5 s bị bỏ (`:76`);
  - `quality = mean(vis) × w(d) × d` với w = 0,5 / 1,0 / 1,2 theo các ngưỡng 1 s và 5 s (`:21-26`, `:100`).
- **Location breakdown** (`location_breakdown.py:90-112`) dùng cùng tích thừa số và cùng duration weight, nhưng **không áp floor 0,02 và không áp min_segment**. Kết quả là AI % và EMV được tính trên hai tập detection khác nhau.
- **Bản đặc tả gốc** (`bradford_bulls_research/notes/LOGOS_Exposure_Pricing_Algorithm.md:58`) đặt floor = 0,1. Comment ở `config.py:262-265` nói rằng logo thật "scores ~0.03-0.08". Đo thực tế (mục 2) cho thấy median chỉ là 0,009.

### 1.3 Phân bố đo được trên artifact hiện có

Dữ liệu là `facts_json` trong `bradford_bulls_data/backend/app.db`, gồm các detection đã giữ sau team filter và có body zone. Script: scratchpad `vqs/dist.py`.

| Tập | n detection | size p50 | area % p50 | pos p50 | conf p50 | **VQS p50** | VQS p95 | VQS max | % bị floor 0,02 loại |
|---|---|---|---|---|---|---|---|---|---|
| 2 trận đầy đủ (match1 + match2, 3,2 h) | 50 224 | 0,031 | 0,097 % | 0,671 | 0,507 | **0,0090** | 0,036 | 0,116 | **80,8 %** |
| Highlights M01–M11 (9 video) | 13 950 | 0,033 | 0,110 % | 0,562 | 0,683 | 0,0094 | 0,047 | — | 74,2 % |
| 7 clip xác minh 26 s (A,C,D,E,F,G,H) | 6 246 | 0,037 | 0,137 % | 0,652 | 0,723 | 0,0114 | 0,044 | — | 72,3 % |
| Clip A riêng | 205 | — | — | **0,137** | 0,762 | 0,0047 | — | 0,0297 | **94 %** |
| Clip D riêng | 55 | — | — | 0,237 | 0,457 | 0,0032 | — | 0,0082 | **100 %** |

**Phân rã phương sai của log VQS** trên 2 trận đầy đủ:

| Thành phần | var(log) |
|---|---|
| position | 0,49 |
| conf | 0,24 |
| size | 0,21 |
| tổng | 1,01 |

Ba thừa số gần như độc lập. Spearman size–conf = 0,20, pos–conf = 0,04, size–pos = 0,00.

**Phản thực tế tại floor 0,02** trên 2 trận đầy đủ:

| Giả định | % detection vẫn bị loại |
|---|---|
| đặt pos = 1 | 61 % |
| đặt conf = 1 | 51 % |
| chuẩn hoá size thành `min(1, sqrt(area)/0,1)` | 8,8 % |

> **Ghi chú đối chiếu với memory.** Memory ghi rằng "position factor là nguyên nhân" của việc mất 94 %. Điều đó đúng cho clip A (pos p50 = 0,137). Trên cả trận, nguyên nhân chính là **thang đo nhân tuỳ ý**: riêng size đã có median 0,031, nên bất kỳ floor tuyệt đối nào cũng vô nghĩa. Position là nguồn phương sai lớn nhất, không phải nguồn duy nhất.

---

## 2. Điểm yếu

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới EMV/exposure | Độ chắc chắn |
|---|---|---|---|---|
| W1 | Thang VQS tuỳ ý cộng với floor cứng 0,02 | VQS p50 = 0,009; floor loại 72–100 %; thị phần brand bị méo (bảng 2.1) | **Rất lớn.** Báo cáo trận đầy đủ gần như trống; xếp hạng sponsor thay đổi | Đo |
| W2 | Confidence bị coi là "clarity" | Cùng dải size 40–60 %: median conf 0,28 (Bartercard) đến 0,74 (KLG); conf không hiệu chỉnh; ngưỡng phụ thuộc backend | **Lớn.** Bỏ conf thì KLG giảm từ 25,2 % xuống 21,2 %, Floor Tonic tăng từ 3,3 % lên 4,5 % | Đo |
| W3 | Gaussian theo tâm màn hình, sai tham số tài liệu, không phải gaze | Góc = 0,026 (tài liệu ghi 0,1); mép ngang = 0,062; center prior chỉ đạt CC 0,41 so với 0,83 của model nội dung (NTIRE 2026) | **Lớn.** Đây là nguồn phương sai số 1; phạt logo ở cánh, nơi rugby league hay có pha bóng | Đo + tài liệu |
| W4 | Size = sqrt(area HBB), tuyến tính, không có ngưỡng đọc được, không bão hoà, không gắn điều kiện xem | Legibility là hàm sigmoid theo log góc nhìn (CPS ≈ 0,2° x-height); HBB phóng đại diện tích (ExposureEngine) | Trung bình. Logo to được cộng điểm vô hạn, logo dưới ngưỡng vẫn được tính | Suy luận + tài liệu |
| W5 | OBB penalty viết ngược và không hoạt động | `area_HBB/area_OBB` ≥ 1 vì HBB ⊇ OBB; hằng 1,0 (`visibility.py:19`) | Hiện = 0. Nếu bật đúng tài liệu sẽ thành **uplift** | Chắc chắn (toán) |
| W6 | Thiếu yếu tố: che khuất, blur, tương phản, legibility, clutter, saliency, liên tục, ngữ cảnh, thiết bị | So với vendor (Nielsen QI, YouGov BIS, Relo, Zoomph) và tài liệu học thuật | Lớn, chưa định lượng | Tài liệu |
| W7 | Duration weight dạng bậc thang | Segment 0,99 s cho 0,495 quality-s; segment 1,0 s cho 1,0 quality-s, tức gấp 2× vì 0,01 s | Trung bình | Chắc chắn (code) |
| W8 | Không có ground truth con người | Không có nghiên cứu, MOS hay gaze nào; AI % và EMV dựa trên thừa số chưa kiểm chứng | Nền tảng. Club không tin công thức | Chắc chắn |
| W9 | Brand familiarity chưa được xử lý | Mối lo của chủ dự án (Coca-Cola so với Pepsi); tài liệu cho thấy familiarity tác động mạnh lên recall | Chưa có. Rủi ro nếu làm sai | Tài liệu |
| W10 | Hai đường tính không nhất quán | Floor và min_seg áp ở `exposure.py:60,76`, không áp ở `location_breakdown.py:90-112` | AI % và EMV mâu thuẫn nhau | Chắc chắn (code) |

### 2.1 W1 — Thang đo tuỳ ý và floor cứng

**Nguyên nhân gốc.** Mỗi thừa số nằm trong [0,1] nhưng có thang riêng:

- size bằng √(tỉ lệ diện tích). Một logo chiếm 1 % khung hình chỉ được 0,1.
- Một logo ngực trong cảnh rộng chiếm khoảng 0,1 % khung hình (≈ 78×26 px ở 1080p), nên size ≈ 0,03.

Nhân thêm pos (≈ 0,67) và conf (≈ 0,5) cho ra 0,009. Con số này **không có đơn vị và không có nghĩa** ("0,009 visible-seconds per second"?). Floor 0,02, và 0,1 trong đặc tả, là ngưỡng trên một thang vô nghĩa.

**Cách nó hỏng.** Floor là phép phi tuyến cắt theo từng detection, nên nó không chỉ làm giảm tổng mà còn **thay đổi thứ tự sponsor**. Bảng dưới là thị phần Σ VQS trên 2 trận đầy đủ, tính theo detection, chưa áp min_seg:

| Brand | Không floor | Floor 0,02 | Không conf | Chỉ size |
|---|---|---|---|---|
| KLG | 25,2 % | **30,4 %** | 21,2 % | 20,6 % |
| MCP | 11,6 % | 9,1 % | 13,0 % | 13,0 % |
| Aon | 10,1 % | **5,5 %** | 9,9 % | 9,5 % |
| Top Notch | 9,3 % | 11,9 % | 8,2 % | 9,5 % |
| Paints & Lacquers | 8,5 % | **3,8 %** | 8,2 % | 8,0 % |
| Bartercard | 4,5 % | 6,7 % | 4,3 % | 4,4 % |
| Floor Tonic | 3,3 % | 4,3 % | 4,5 % | 4,6 % |
| EM Workwear | 2,4 % | **0,3 %** | 2,8 % | 3,3 % |

Logo nhỏ ở vị trí cố định (sleeve, shorts, sock) bị cắt có hệ thống. Kết quả là sponsor ở các vị trí đó gần như biến mất khỏi báo cáo. Điều này không phản ánh việc người xem không nhìn thấy; nó phản ánh việc tích các thừa số rơi dưới một hằng số tuỳ ý. Đây đúng là kiểu kết quả khiến club không tin công thức.

### 2.2 W2 — Detector confidence không phải là visibility

**Nguyên nhân gốc.** Confidence là điểm phân loại/định vị của detector, chưa hiệu chỉnh. Nó phản ánh ba thứ lẫn lộn:
- (a) độ khó của class, tức mẫu train nhiều hay ít và logo có giống nền hay không;
- (b) domain shift, tức match nằm ngoài M01–M08;
- (c) một phần chất lượng ảnh (blur, che khuất).

Chỉ (c) liên quan tới cảm nhận của người xem.

**Bằng chứng đo trong dự án.**
- **Lệch theo class.** Trong cùng dải size (phân vị 40–60 %) trên 2 trận đầy đủ, median conf theo brand:

  | Brand | Median conf |
  |---|---|
  | KLG | 0,74 |
  | Paints & Lacquers | 0,65 |
  | Aon | 0,60 |
  | MCP | 0,44 |
  | Top Notch | 0,42 |
  | Floor Tonic | 0,29 |
  | Bartercard | 0,28 |

  Hệ số chênh 2,6× này đi thẳng vào VQS. Với cùng một pixel trên màn hình, KLG được "nhìn thấy" nhiều gấp 2,6 lần Bartercard.
- **Liên hệ yếu với kích thước.** Spearman size–conf chỉ là 0,20. Theo các dải size, conf median đi 0,39 → 0,53 → 0,55 → 0,61 → 0,53, tức không đơn điệu. Conf không đo "rõ hơn khi to hơn".
- **Tự tin cao ở false positive.** "mcp" bị nhận thành ATM Hospitality với conf 0,90; badge scoreboard bị nhận thành "Top Notch" với conf ≤ 0,77. Cả hai đã đo trong dự án.
- **Phụ thuộc backend.** Ngưỡng là 0,25 (YOLO) so với 0,20 (RF-DETR), và hai model có phân bố điểm khác nhau. Đổi backend sẽ đổi EMV dù video không đổi.

**Hiệu chỉnh (calibration).** Detector hiện đại thường miscalibrated. Küppers và cộng sự (CVPRW 2020) cho thấy miscalibration của detector còn **phụ thuộc vị trí và kích thước box**. Vì vậy, kể cả khi hiệu chỉnh, conf chỉ nên được dùng như **P(đúng brand)**, một trọng số kỳ vọng nằm trong cột riêng. Không được dùng nó làm thước đo "rõ".

**Floor và conf.** Conf p5 là 0,21 và p25 là 0,30. Với size ≈ 0,03 và pos ≈ 0,67, chỉ cần conf < 1 thì VQS đã < 0,02. Đó là vì sao đặt conf = 1 vẫn làm 51 % bị loại, còn đặt pos = 1 thì 61 % bị loại: cả hai cùng góp phần, và thủ phạm chung là thang đo.

### 2.3 W3 — Gaussian vị trí

**Tham số thực.** Với 16:9 và σ = 0,3·W trong `exp(-d²/σ²)`:

| Vị trí | Giá trị pos |
|---|---|
| tâm | 1,0 |
| đường 1/3 (W/3, H/3) | 0,666 |
| mép trên/dưới giữa | 0,415 |
| mép trái/phải giữa | **0,062** |
| góc | **0,026** |

Docstring (`visibility.py:8`) và đặc tả (`LOGOS…md:31`) ghi "góc ≈ 0,1", tức sai khoảng 4×. Vì σ tính theo W mà chiều dọc chỉ bằng 0,56 W, phạt theo chiều dọc rất nhẹ còn phạt theo chiều ngang rất nặng. Ở cảnh rộng, camera rugby pan theo chiều ngang, nên cầu thủ ở cánh bị phạt 10–16×.

**Bằng chứng về center bias.** Center bias khi xem video là có thật. Tseng và cộng sự (JoV 2009) đo trên 17 người xem và cho thấy nó chủ yếu đến từ **photographer bias**, tức người quay đặt chủ thể ở giữa khung, và từ chiến lược nhìn khi cảnh mới bắt đầu. Bản thân "tâm màn hình" chỉ đóng góp nhỏ.

Trong broadcast thể thao, camera bám pha bóng, nên tâm khung là một *proxy* cho pha bóng. Proxy đó hỏng khi:
- pha bóng nằm lệch, ví dụ cảnh rộng hoặc set piece;
- đang chiếu replay hoặc close-up.

Benchmark NTIRE 2026 Video Saliency cho thấy:

| Model | CC | NSS |
|---|---|---|
| "Center Prior" (một Gaussian fit) | 0,41 | 1,31 |
| top team, mô hình theo nội dung | 0,83 | 3,32–3,46 |

Nghĩa là center prior giải thích được khoảng một nửa gaze, phần còn lại phụ thuộc nội dung.

**Bằng chứng từ eye-tracking sponsor.**
- d'Ydewalle và cộng sự cho thấy biển quảng cáo trong bóng đá **không** thu hút gaze đáng kể: chưa tới 4 % thời gian, recall khoảng 1,2/42 brand.
- Boronczyk, Rumpf & Breuer (2022), với 36 604 quan sát theo giây, thấy sponsor nhận ít attention hơn khi đội tấn công giữ bóng gần khung thành.

Như vậy biến đúng cần dùng là **khoảng cách tới điểm nhìn (pha bóng)** và **trạng thái trận**, không phải khoảng cách tới tâm màn hình.

**Cách nó hỏng trong dữ liệu.** Ở clip A (wide camera), pos p50 = 0,137, tức position một mình đã chia VQS cho khoảng 7. Logo trên ngực cầu thủ đang cầm bóng ở cánh nằm đúng chỗ người xem đang nhìn, nhưng lại nhận gần mức điểm tối thiểu.

### 2.4 W4 — Size

Có bốn vấn đề:

1. **Hình dạng hàm sai.** Khả năng đọc/nhận diện là một **psychometric function**: gần 0 dưới ngưỡng, tăng nhanh quanh ngưỡng, rồi bão hoà. √area ∝ kích thước tuyến tính, không có ngưỡng và không bão hoà. Một logo 10 % khung hình được 0,32 điểm, còn logo 1 % được 0,1 điểm, trong khi cả hai đều đọc được hoàn toàn.
2. **Không gắn điều kiện xem.** Ngưỡng đọc được định nghĩa theo **góc nhìn**:
   - Legge & Bigelow (2011): critical print size (CPS) ≈ **0,2° x-height** ở hố mắt;
   - Chung, Mansfield & Legge (1998): CPS tăng từ ≈ 0,16° ở fovea lên ≈ **2,22° ở độ lệch tâm 20°**.

   **Ước lượng cho dự án.** Đây là suy luận, giả định x-height ≈ 50 % chiều cao box. Trên 1 574 logo đã gán nhãn (clip A/C/D/E, 720p):

   | Điều kiện xem | Chiều cao logo p50 | % đạt ≥ 0,2° x-height khi nhìn thẳng |
   |---|---|---|
   | TV 55" ở 2,7 m (14,5° dọc) | 0,65° | 93 % |
   | TV 55" ở 4 m | — | 65 % |
   | Điện thoại 6,1" ngang ở 35 cm (12,4° dọc) | 0,56° | 86 % |

   Nhưng ở độ lệch tâm 5°, CPS ước lượng ≈ 0,16·(1+5/1,55) ≈ 0,7°; hệ số E2 ≈ 1,55° là ngoại suy tuyến tính từ hai điểm của Chung 1998, cần kiểm chứng. Khi đó gần như mọi logo vai/tay/quần đều **không đọc được bằng thị giác ngoại vi**. Kết luận: **kích thước và vị trí phải kết hợp qua độ lệch tâm so với gaze, không thể nhân riêng rẽ.**
3. **HBB phóng đại diện tích.** HBB gồm cả nền áo. ExposureEngine (arXiv 2510.04739) dùng OBB chính vì lý do này. Mask của logo, hoặc cạnh ngắn của min-area-rect, đo đúng hơn.
4. **Độ phân giải luồng.** Tỉ lệ diện tích không đổi giữa 720p và 1080p, nhưng số pixel thật, cùng với nén và blur, thì đổi. Q phải phản ánh điều đó (mục 4).

### 2.5 W5 — OBB penalty

Đặc tả ghi `area_HBB / area_OBB`, "< 1,0 nếu nghiêng". Vì OBB nằm trong HBB, tỉ số này **luôn ≥ 1**, nên đây sẽ là một **phần thưởng** cho logo nghiêng. Công thức đúng nếu muốn phạt là `area_OBB/area_HBB`. Tuy vậy, mục đích thật của nó là sửa diện tích HBB phóng đại; việc đó nên giải quyết bằng cách đo diện tích từ mask/OBB ngay trong L, không cần một thừa số riêng.

Xoay **trong mặt phẳng** ít ảnh hưởng tới nhận diện logo quen. Thứ làm giảm khả năng đọc là **foreshortening ngoài mặt phẳng**, tức áo cong hoặc người quay nghiêng, và nó đã làm co chiều cao/diện tích chiếu. Hiện tại `OBB_PENALTY = 1.0` (`visibility.py:19`), nên lỗi chưa gây hại, nhưng không được bật theo đặc tả.

### 2.6 W6 — Các yếu tố bị thiếu

| Yếu tố | Vì sao quan trọng (bằng chứng) | Có thể đo rẻ trên MPS? |
|---|---|---|
| **Che khuất (occlusion)** | Logo bị tay/cầu thủ khác che một nửa vẫn được tính đủ diện tích HBB; tackle trong rugby che khuất rất nhiều | Có: mask người + thứ tự độ sâu (team-filter v3 guard 3), hoặc độ phủ bởi box người khác có chân thấp hơn |
| **Motion blur / sharpness** | Conf giảm khi blur, nhưng lẫn với lệch class (W2) | Có: variance of Laplacian trên crop resample về 32 px chiều cao, chuẩn hoá theo phân phối crop sạch cùng brand (<1 ms/crop) |
| **Tương phản với nền** | Boronczyk 2018: tương phản màu giữa các sponsor cùng lúc làm tăng attention | Có: RMS/ΔE trong CIELAB giữa mask logo và vành xung quanh |
| **Legibility (OCR)** | Logo chữ cần đọc được; Pieters & Wedel (2012): brand trong ad điển hình nhận được sau 100 ms | Tuỳ chọn: PARSeq (ECCV 2022) cho logo chữ; dùng làm nhãn phụ trong study, không bắt buộc trong runtime |
| **Clutter** | Breuer & Rumpf (2011): clutter trên màn hình làm giảm recall đáng kể; YouGov BIS, Nielsen QI ("impact factor") và Relo đều có hạng mục này | Một phần: detector closed-set không thấy brand ngoài Bradford (biển LED, đối thủ). Cần detector "logo" class-agnostic (SAM3 PoC trong `auto_label/`) hoặc Feature Congestion (Rosenholtz 2007) |
| **Saliency** | NTIRE 2026: center prior CC 0,41 so với 0,83 | Proxy hình học miễn phí (tâm cụm người/bóng); UNISAL nhẹ (tuỳ chọn) |
| **Liên tục thời lượng** | Step weight sai hình dạng (W7); Mondt et al. 2025: số fixation, không phải số giây, dự báo trí nhớ | Có: 1−Π(1−p_i) |
| **Ngữ cảnh** (live/stoppage/replay/kịch tính) | Carrillat 2015: ở congruence cao, recall dự báo trên TV giảm từ 0,35 (arousal 1) xuống 0,05 (arousal 7); Rumpf 2015: context intensity làm giảm attention; Boronczyk 2022: possession × vị trí bóng | Một phần: overlay/replay mask (team v3 guard 1); độ ồn khán giả từ audio; shot type theo kiểu SoccerNet-v2 |
| **Màn hình / thiết bị** | Góc nhìn TV 55"@2,7 m (14,5°) và phone@35 cm (12,4°) gần nhau. Khác biệt lớn nằm ở **độ phân giải/bitrate** và bối cảnh chú ý | Có: tham số điều kiện xem tham chiếu; báo cáo độ nhạy |
| **Brand familiarity** | Breuer & Rumpf 2011, Boronczyk 2018, Carrillat 2015: familiarity dự báo recall và attention; Johar & Pham 1999: prominence bias | Không từ video: cần khảo sát → lớp valuation (mục 4.4) |

### 2.7 W7 — Duration weight dạng bậc thang

`exposure.py:21-26`:

| Thời lượng segment | Quality-s nhận được |
|---|---|
| 0,99 s | 0,495 |
| 1,00 s | 1,0 |
| 5,00 s | 5,0 |
| 5,01 s | 6,01 |

Ở 2 fps, thời lượng chỉ nhận các bội số 0,5 s, nên bước nhảy 2× tại 1 s ảnh hưởng đến mọi segment 1–2 frame. Không tài liệu nào ủng hộ một bước nhảy như vậy. Tài liệu nhận thức ủng hộ **bão hoà**: thông tin gist có được sau 1 fixation (~100–250 ms), sau đó lợi ích cận biên giảm dần.

### 2.8 W8 — Không có ground truth con người

Toàn bộ VQS, AI % và EMV chưa từng được so với bất kỳ phán đoán nào của người xem. Chủ dự án yêu cầu "metric khớp cảm nhận con người", nên cần một nghiên cứu hiệu chỉnh nhỏ (mục 5). Nếu không có nó, mọi công thức, kể cả công thức đề xuất ở mục 4, chỉ là giả thuyết.

### 2.9 W9 — Brand familiarity

Xem lập luận ở mục 4.4.

### 2.10 W10 — Hai đường tính không nhất quán

AI % (`location_breakdown.py`) không áp floor/min_seg; EMV (`exposure.py`) thì áp. Một zone có thể có AI % đáng kể nhưng EMV ≈ 0. Ví dụ: sock có VQS p50 = 0,0051–0,0055, nên gần như toàn bộ bị floor loại.

---

## 3. SOTA — các hướng hiện có

### 3.1 Video saliency prediction (dự đoán nơi người xem nhìn)

| Model | Ý tưởng | Con số / trạng thái | Phù hợp? |
|---|---|---|---|
| **TMFI-Net** (Zhou et al., IEEE TCSVT 2023) | Encoder Video Swin đa tỉ lệ + decoder phân cấp | SOTA trên 4 dataset video saliency theo tác giả (con số DHF1K chưa kiểm chứng trực tiếp); ~61 M tham số, 234 MB (theo bảng so sánh AIM 2024). Code `wusonghe/TMFI-Net`; weight trên Baidu Netdisk; **licence chưa ghi** | Chính xác nhưng nặng; chỉ dùng offline để phân tích study. Licence và weight là rủi ro |
| **ViNet** (Jain et al., IROS 2021) | Encoder S3D (action recognition) + decoder conv; causal | Real-time 60 fps (GPU theo paper); vượt SOTA audio-visual trên 9 dataset mà không dùng audio. Code `samyak0210/ViNet` | Ứng viên runtime tốt; cần đo trên MPS (chưa kiểm chứng) |
| **UNISAL** (Droste et al., ECCV 2020) | Encoder-RNN-decoder nhẹ; domain-adaptive priors, học Gaussian prior | SOTA trên DHF1K/Hollywood-2/UCF-Sports tại thời điểm công bố; nhỏ hơn 5–20× | **Ứng viên chọn** cho runtime trên Mac (nhẹ); licence repo `rdroste/unisal` cần kiểm tra |
| **DHF1K** (Wang et al., CVPR 2018) | Benchmark 1 000 video, eye-tracking | Benchmark chuẩn; ít nội dung thể thao broadcast | Dùng để hiểu thang CC/NSS. Không có dataset sponsor-rugby nào |
| **NTIRE 2026 VSP challenge** | 2 000 video, mouse-tracking crowdsourced (>5 000 người) | Top CC 0,828; center prior CC 0,410 | Cho thấy mouse/crowd tracking đủ để huấn luyện; là căn cứ cho study gaze rẻ |
| Dataset có cảnh thể thao | SFU (CIF, có clip Soccer, 15 người), UCF-Sports, DIEM | Không có broadcast rugby | → Phải tự thu gaze (mục 5) |

**Nhận định.** Saliency model chung được train trên free-viewing, không phải trên người xem thể thao có mục tiêu theo dõi bóng. Một proxy hình học như "tâm khối cầu thủ / bóng" có thể đạt phần lớn lợi ích với chi phí bằng 0. Câu hỏi này phải trả lời bằng gaze thật (Study C).

### 3.2 Đánh giá chất lượng ảnh (IQA)

| Phương pháp | Ghi chú | Phù hợp? |
|---|---|---|
| **BRISQUE** (Mittal, Moorthy, Bovik, IEEE TIP 2012) | Thống kê cảnh tự nhiên, không cần tham chiếu | Được train cho ảnh cả khung; crop logo 20–60 px quá nhỏ cho NSS features → không phù hợp cho crop |
| **MUSIQ** (Ke et al., ICCV 2021) | Transformer đa tỉ lệ, chạy được với mọi độ phân giải | Có trong `pyiqa`; điểm cho cả khung → tốt cho "chất lượng luồng" (nén/720p), không cho từng logo |
| **CLIP-IQA(+)** (Wang et al., AAAI 2023) | Prompt CLIP "good/bad photo" | Zero-shot; cũng mức khung hình |
| **pyiqa / IQA-PyTorch** [CODE] | Toolbox chứa BRISQUE, MUSIQ, CLIP-IQA, MANIQA… | Dễ thử trên MPS |

**Nhận định.** Ở cấp logo, thước đo vật lý đơn giản (sharpness của crop đã chuẩn hoá tỉ lệ, tương phản ΔE, tỉ lệ visible) diễn giải được và rẻ hơn. Chúng cũng không phụ thuộc brand. IQA học sâu chỉ dùng ở cấp khung/luồng, như một thừa số "stream quality" cho từng nguồn video.

### 3.3 Legibility và ngưỡng nhận diện

- **Legge & Bigelow (2011), "Does print size matter for reading?"**:
  - CPS ≈ 0,2° x-height;
  - tốc độ đọc tối đa trong khoảng 0,2–2°;
  - chữ acuity 20/20 = 5 arcmin.
- **Chung, Mansfield & Legge (1998):** CPS tăng theo độ lệch tâm, từ 0,16° (fovea) lên 2,22° (20°).
- **Pieters & Wedel (2012), "Ad gist":** sau 100 ms, product và brand trong ad điển hình được nhận diện trên mức may rủi. Nghĩa là logo quen và điển hình có thể được nhận ra **mà không cần đọc chữ**, nhờ màu và hình dạng. Đây là cơ chế qua đó familiarity hạ ngưỡng nhận diện.
- **Pieters & Wedel (2004), J. Marketing**, 1 363 ad, > 3 600 người:
  - element brand là "attention transfer";
  - attention vào text tỉ lệ với diện tích;
  - theo thông cáo của trường, +1 % diện tích text cho +0,15 % attention tổng (chưa kiểm chứng trên bản gốc).

  Ngữ cảnh là quảng cáo in, không phải broadcast, nhưng nó ủng hộ việc dùng hàm **bão hoà** theo kích thước.
- **PARSeq** (Bautista & Atienza, ECCV 2022): OCR scene text, mạnh với chữ nghiêng; code `baudm/parseq`. Dùng được để gắn nhãn "đọc được bằng máy" cho logo chữ, như một proxy phụ.

### 3.4 Yếu tố quyết định recall sponsor

Effect size chỉ có ở một số nghiên cứu, phần lớn là **directional**:

| Yếu tố | Hướng | Bằng chứng (con số khi có) |
|---|---|---|
| Size, thời lượng, exclusivity | + | Breuer & Rumpf 2011/2012 (lab, Bundesliga); Breuer et al. 2021 tóm tắt "logo size, duration, exclusivity positively influence attention" |
| Clutter | − | Breuer & Rumpf 2011 "significantly … negative"; Cornwell et al. 2000; **không có effect size số** |
| Tần suất exposure, familiarity, involvement | + | Carrillat et al. 2015 (n = 88, 31 sponsor, GEE): đều là predictor dương có ý nghĩa; TV recall trung bình 14,8 %, recognition 28,9 %; foil recognition tới 23 % |
| Arousal / kịch tính | − | Carrillat 2015: B = −0,31 (recognition), P(recall) 0,35 → 0,05; Rumpf 2015; Boronczyk 2022 |
| Màu tương phản với sponsor cùng lúc | + | Boronczyk et al. 2018 (n = 92) |
| Prominence (brand lớn) | + kể cả khi **không** tài trợ | Johar & Pham 1999 (3 thí nghiệm): nhận diện sponsor mang tính "constructive", thiên về brand nổi tiếng và liên quan; relatedness mạnh hơn prominence |
| Fixation count | + | Mondt et al. 2025 (Olympic swim trials): số fixation dự báo trí nhớ explicit |
| Benchmark rugby league | — | Pope & Voges 1997 (qua Carrillat): TV recall 4,83 %, recognition 10 % |
| Meta-analysis | — | Kim, Lee, Magnusen & Kim 2015 (259 effect size, 58 469 người): brand thật cho hiệu ứng mạnh hơn brand giả, phù hợp với việc familiarity thổi phồng kết quả |

### 3.5 Vendor cân trọng số thế nào

Tất cả đều là VENDOR CLAIM; không ai công bố trọng số.

- **Nielsen Sports QI:** QI Media Value = media value 100 % × QI score. Theo tóm tắt (bản PDF UEFA đã 410, chưa kiểm chứng trực tiếp), QI gồm 5 yếu tố: size, location, duration, số lần xuất hiện và "impact factor" (clutter/co-exposure).
- **YouGov BIS:** clutter/solus, location ("central 50 % of the screen"), size, duration, frequency. **BIS-X** thêm dữ liệu cảm nhận brand (BrandIndex) với "up to 15 % uplift" lên NSV. Điểm then chốt: **vendor lớn đặt perception/familiarity ở lớp valuation riêng và có trần**, không trộn vào visibility.
- **Relo Metrics:** số lần, thời lượng, "prominently in view", số sponsor khác trong khung (CEO trên AdExchanger). Relo ghép với survey SponsorPulse cho brand impact.
- **Zoomph:** clarity, size, centrality, clutter, duration.
- **ExposureEngine** (Simula, arXiv 2510.04739): OBB YOLOv11, mAP@0.5 0,859 trên 1 103 khung Allsvenskan; đo duration và coverage. **Không** có mô hình perception.

**Nhận định.** Ngành chỉ đồng thuận về *danh sách* yếu tố, không có trọng số công khai hay kiểm chứng với người xem. Một VQS **được hiệu chỉnh với người xem và công bố tham số** sẽ là điểm khác biệt có thể bảo vệ được, cả trong luận văn lẫn với club.

### 3.6 Hiệu chỉnh với con người

- **Pairwise comparison → scale:** Pérez-Ortiz & Mantiuk 2017 (pwcmp: Thurstone Case V, CI, outlier, prior cho ít người). **ASAP** (Mikhailiuk et al., ICPR 2020) chọn cặp có thông tin nhất để giảm số so sánh.
- **Kiểm soát góc nhìn online:** **Virtual Chinrest** (Li et al., Sci. Rep. 2020) đo khoảng cách qua điểm mù, sai số trung bình 3,25 cm, đã tái lập crowding trên 1 153 người. Có plugin jsPsych.
- **Gaze qua webcam:** WebGazer có độ chính xác khoảng **3–4°** (Semmelmann & Weigelt 2018; Papoutsaki 2016); deep model tốt nhất đạt 2,4° (Saxena 2023). Effect size online co lại 20–27%; phù hợp cho "ít ROI lớn". Màn TV/laptop có vùng nhìn dọc ≈ 12–15°, nên 3–4° đủ để phân biệt "gần pha bóng" và "xa pha bóng", nhưng **không** đủ để biết logo nào cụ thể được fixate.

---

## 4. Giải pháp đề xuất: VQS v2 — "xác suất nhận diện được"

### 4.1 Nguyên tắc thiết kế

1. **Có đơn vị.** Mỗi detection i ở khung t (dt = 0,5 s) có p_i ∈ [0,1] = *xác suất một người xem điển hình, đang nhìn theo pha bóng, nhận diện được brand trong cửa sổ dt*. Tổng Σ p_i·dt là **"legible exposure seconds" (LES)**, một đại lượng mà club hiểu được.
2. **Không phụ thuộc brand.** Hai brand ở cùng vị trí, cùng footage phải có cùng visibility, để club định giá được tài sản (asset). Detector conf và familiarity đều nằm ngoài p_i.
3. **Mọi tham số có prior từ tài liệu, sau đó được fit bằng dữ liệu người.**
4. **Không có ngưỡng cứng.** Detection kém tự đóng góp ≈ 0, không cần floor.
5. **Một đường tính duy nhất** cho EMV, AI % và timeline (sửa W10).

### 4.2 Công thức

```
p_i  = L_i × O_i × Q_i                                  (stimulus visibility, brand-agnostic)

L_i  = σ( (ln θ_i − ln θ50(e_i)) / β )                  legibility, psychometric logistic
       θ_i   = chiều cao logo theo độ = (h_i / H_frame) × Θ_ref
               h_i = cạnh ngắn của min-area-rect của mask/OBB (fallback: chiều cao HBB × 0,85)
               Θ_ref = góc nhìn dọc của điều kiện xem tham chiếu
                       (TV 55"@2,7 m = 14,5°; phone 6,1"@35 cm = 12,4°; mix theo audience nếu có)
       θ50(e) = θ50_0 × (1 + e / E2)                    ngưỡng tăng tuyến tính theo độ lệch tâm
       e_i   = khoảng cách (độ) từ tâm logo tới điểm nhìn dự đoán g_t
       prior: θ50_0 = 0,35°, E2 = 2°, β = 0,25           (từ CPS 0,2° x-height, Chung 1998; FIT ở Study A)

O_i  = 1 − (phần diện tích logo bị che bởi người đứng trước + phần nằm ngoài khung)

Q_i  = σ( a_s·z_sharp + a_c·z_contrast + b ) × S_stream
       z_sharp    = z-score của log var(Laplacian) trên crop resample về cao 32 px
       z_contrast = z-score của ΔE_Lab (mask logo vs vành 4 px)
       S_stream   = hệ số chất lượng luồng/khung (MUSIQ, chuẩn hoá theo nguồn; mặc định 1)
```

**Điểm nhìn dự đoán g_t.** Có ba cấp; hệ thống dùng cấp rẻ nhất mà Study C chứng minh là đủ tốt.

| Cấp | Cách tính | Chi phí |
|---|---|---|
| 0 | tâm màn hình | tương đương hiện tại, nhưng dùng như proxy gaze trong L thay vì thừa số nhân |
| 1 | tâm có trọng số của các box người từ teamid (trọng số theo kích thước và chuyển động optical flow); nếu bắt được bóng thì dùng vị trí bóng | ≈ 0 compute vì box đã có |
| 2 | kỳ vọng tọa độ trên saliency map của UNISAL (hoặc ViNet) ở 2 fps | cần benchmark MPS |

Nếu khung có nhiều điểm nhìn khả dĩ, L tính kỳ vọng trên phân bố gaze: L_i = Σ_k w_k·L(e_ik).

**Lớp segment / duration.** Thay floor, min_seg và step weight bằng:

```
LES_brand      = Σ_i p_i · dt                              (legible exposure seconds)
P_seg          = 1 − Π_{i∈seg} (1 − p_i)^{1/κ}             (xác suất nhận diện ít nhất 1 lần trong segment)
                 κ ≥ 1 hiệu chỉnh tương quan giữa các frame liền nhau (prior κ = 2; FIT ở Study B/D)
Identified_seg = Audience × P_seg                           (đầu vào cho pricing, stage 07)
```

P_seg bão hoà tự nhiên theo thời lượng: chuỗi dài nhưng mờ tăng chậm, chuỗi ngắn nhưng rõ đạt mức cao nhanh. Đây đúng là hình dạng mà tài liệu về gist và fixation ủng hộ, và nó thay thế bước nhảy 0,5/1,0/1,2. Đơn vị cuối cùng ("số lượt nhận diện kỳ vọng") cũng khớp tự nhiên với CPM, tức giá trên một nghìn impression.

**Detector correctness.** π_i = P(đúng brand | conf, class, size), hiệu chỉnh per-class bằng isotonic regression trên 300 detection audit mỗi báo cáo (team-filter v3, guard 7). π_i dùng làm **trọng số kỳ vọng ở cột riêng** (E[LES] = Σ π_i·p_i·dt) và luôn được báo cáo tách bạch với p_i. Nếu chưa đủ audit, π = 1 cho detection đã qua brand verifier.

### 4.3 Lớp "impact" (tách khỏi visibility, mặc định tắt)

| Thừa số | Định nghĩa | Bật khi |
|---|---|---|
| Clutter share K_t | `1/(1 + γ·(N_t − 1))`, N_t = số brand phân biệt có p > 0,1 trong khung, kể cả brand không phải Bradford nhờ detector logo class-agnostic; prior γ = 0,3 | Study B cho thấy hệ số này cải thiện ρ ≥ 0,03 |
| Ngữ cảnh C_t | replay / graphic overlay / stoppage / live; arousal từ năng lượng âm thanh khán giả | Study D có tín hiệu; prior theo hướng của Carrillat 2015 (kịch tính → giảm), **không** dùng con số 0,35→0,05 làm trọng số vì đó là một sự kiện duy nhất |
| Familiarity F_b | xem 4.4 | Có dữ liệu khảo sát |

Báo cáo luôn trình bày **cả hai con số**: Visibility (LES, P_seg) và Impact-adjusted. Không bao giờ chỉ trình bày con số đã điều chỉnh.

### 4.4 Brand familiarity: điều chỉnh valuation, **không** điều chỉnh visibility

Chủ dự án đúng ở chỗ người xem nhận ra Coca-Cola từ một mảng đỏ nhỏ và rất nhanh: hiệu ứng ad gist 100 ms, cộng với mere exposure và perceptual fluency. Nhưng đưa familiarity vào visibility là sai, vì năm lý do.

1. **Visibility đo cái mà tài sản (asset) mang lại.** Club bán vị trí (ngực, tay áo, quần) theo bảng giá. Nếu cùng một footage cho "visibility" khác nhau chỉ vì tên sponsor, club không thể định giá tài sản và không thể so sánh giữa các mùa khi sponsor thay đổi. Điều này cũng mâu thuẫn với mục tiêu "generalise sang club khác chỉ từ ảnh logo và kit".
2. **Familiarity thổi phồng cả nhận diện sai.** Johar & Pham (1999) cho thấy người xem "nhận ra" brand nổi tiếng là sponsor cả khi nó không có mặt: nhận diện mang tính constructive. Carrillat (2015) ghi nhận foil recognition tới 23 %. Kim et al. (2015) thấy brand thật cho hiệu ứng mạnh hơn brand giả. Một khoản "bonus familiarity" vì vậy một phần trả tiền cho **trí nhớ sẵn có** của brand, không phải cho exposure.
3. **Dấu của hiệu ứng lên *giá trị* không rõ ràng.** Brand quen được nhận diện dễ hơn (+), nhưng exposure tạo ra ít awareness *cận biên* hơn vì awareness đã gần trần (−). Với sponsor địa phương như KLG, Top Notch, MCP hay Floor Tonic (awareness thấp), mỗi lượt nhận diện có giá trị xây dựng awareness lớn hơn. Chọn bên nào là câu hỏi về **mục tiêu tài trợ** (awareness hay reminder), tức thuộc về valuation và hợp đồng.
4. **Không đo được từ video.** Familiarity là thuộc tính của (người xem × brand), cần khảo sát (aided awareness trong fan base). Nó không có trong đầu vào của một club mới.
5. **Thực hành ngành đặt nó ở lớp riêng và có trần.** YouGov BIS-X dùng BrandIndex với uplift tối đa 15 % lên NSV. Relo ghép với survey SponsorPulse.

**Cách làm đề xuất:**

- **Visibility** (p_i, LES, P_seg) giữ nguyên, không phụ thuộc brand.
- **Recognition model** (tuỳ chọn, phụ lục): `logit P(recognise_b) = α + β₁·ln(LES_b) + β₂·fam_b + β₃·fam_b·ln(LES_b)`. Mô hình này được fit trên Study D (recall/recognition có foil, chấm theo signal detection d′), với fam_b là aided awareness đo trong cùng mẫu fan. Nếu β₂ và β₃ không có ý nghĩa, familiarity **không được dùng**.
- **Valuation adjustment** (tuỳ chọn, hợp đồng): `F_b = clamp(1 + δ·(fam_b − fam_ref), 0,85, 1,15)`, công khai, có trần ±15 % như BIS-X, và chiều của δ do club và sponsor thống nhất (awareness-building hay reminder).
- **Có thể tính θ50 riêng cho brand quen.** Study A đo được θ50 cho từng brand trong mẫu. Đây là **dữ liệu cảm nhận thật** để trả lời câu hỏi "Coca-Cola và Pepsi" của chủ dự án một cách định lượng. Kết quả chỉ hiển thị trong lớp impact.

### 4.5 Chi phí compute trên MPS

| Thành phần | Chi phí ước tính | Ghi chú |
|---|---|---|
| L (hình học) + g_t cấp 1 | ≈ 0 | dùng box người đã có |
| O (che khuất) | ≈ 0 nếu dùng box + thứ tự độ sâu; +10–20 % thời gian team filter nếu đổi sang YOLO11-seg | **ước lượng, chưa đo** |
| Q (sharpness, ΔE) | <1 ms/crop (OpenCV) | |
| S_stream (MUSIQ) | 1 khung / 10 s là đủ | pyiqa; cần đo |
| g_t cấp 2 (UNISAL) | **chưa đo**; model nhỏ, kỳ vọng < 0,1 s/khung ở 2 fps | chỉ bật nếu Study C chứng minh có lợi |
| TMFI-Net | nặng (61 M tham số, Video Swin) | chỉ offline cho phân tích |

Toàn bộ v2 cấp 1 không làm tăng đáng kể mức ~1,5 h/trận hiện tại.

### 4.6 Effort (ngày công)

| Việc | Ngày |
|---|---|
| Module `visibility_v2.py` (L, O, Q, g_t cấp 1) sau feature flag; lưu thành phần vào facts | 3 |
| Bỏ floor/min_seg/step weight; thêm LES, P_seg; một đường tính chung cho exposure, location_breakdown và timeline | 2 |
| Hiệu chỉnh π per-class từ audit | 1 |
| Benchmark UNISAL/ViNet trên MPS | 2 |
| Hồ sơ ethics (University of Bradford) | 0,5 (rồi chờ 2–4 tuần) |
| App nghiên cứu jsPsych + virtual chinrest + WebGazer + ASAP | 4 |
| Chuẩn bị stimulus (trận ngoài M01–M08) | 2 |
| Fit mô hình, phân tích, báo cáo | 3 |
| Lớp impact (clutter, context, familiarity) | 2 |
| **Tổng** | **≈ 19,5** |

### 4.7 Rủi ro và phương án dự phòng

- **Ethics chậm.** Nộp ngay tuần 1. Dự phòng: làm pilot nội bộ (n = 5–8, không cần tuyển công khai, nếu quy định cho phép) và dùng prior từ tài liệu.
- **Study không đủ người.** Dự phòng: Study A cần khoảng 25 người; tuyển qua newsletter club và nhóm sinh viên.
- **E2 và θ50 từ tài liệu đọc chữ không khớp với nhận diện logo** (logo nhận bằng màu/hình). Đây chính là lý do phải fit. Mô hình vẫn đúng *dạng*, chỉ cần đổi tham số.
- **Proxy gaze cấp 1 sai ở replay/close-up.** Khi shot là close-up (box người > 25 % khung), dùng center prior.
- **Detector closed-set không đếm được clutter ngoài Bradford.** Clutter mặc định tắt cho đến khi có detector logo class-agnostic.
- **Thay đổi lớn về số liệu báo cáo.** LES khác hẳn quality-seconds cũ. Trong 1 mùa cần chạy song song và báo cáo cả hai, kèm bảng chuyển đổi.

---

## 5. Kiểm chứng

### 5.1 Dữ liệu stimulus

- **Nguồn.** Lấy 300–400 sự kiện logo từ **các trận ngoài M01–M08** (Castleford full match, St Helens, Doncaster, Leeds), theo memory "client verification must use a match outside M01–M08".
- **Phân tầng** trên lưới: θ (4 mức) × e (3) × blur (2) × occlusion (2) × số brand trong khung (2). Tất cả ~17 brand đều có mặt.
- **Nhãn bổ sung.** Gắn trong 300 detection audit của team-filter v3: occluded % (0/25/50/75), blur (có/không), legible-to-annotator (có/không). Thêm khoảng 1 phút/detection, tổng ≈ 5 giờ.

### 5.2 Study A — ngưỡng nhận diện (psychometric, kiểm soát góc nhìn)

- **Thiết lập.** Online, jsPsych + Virtual Chinrest để quy đổi px sang độ.
- **Trình tự trial.** Hiện dấu fixation tại một điểm, sau đó flash khung hình thật trong 500 ms (bằng dt) với logo ở độ lệch tâm e định trước, rồi mask. Người xem chọn 4AFC: brand đúng, 2 sponsor Bradford khác và 1 foil.
- **Quy mô.** 25–30 fan × 150 trial (~20 phút) ≈ 4 000 trial.
- **Fit.** θ50_0, β, E2 và a_s, a_c (cho Q) bằng hierarchical logistic, với random effect theo người và theo brand. Random effect theo brand chính là số đo familiarity trên cảm nhận.
- **Chấp nhận.**
  - Trên trial giữ lại (held-out), Brier score của p_i thấp hơn ít nhất 20 % so với VQS hiện tại sau khi VQS này được map qua một logistic fit trên cùng dữ liệu (so sánh công bằng).
  - AUC ≥ 0,75.

### 5.3 Study B — so sánh cặp (MOS-style), xếp hạng segment

- **Câu hỏi.** "Trong clip nào sponsor X *dễ thấy* hơn?". Mỗi clip 2–3 s, phát tự do, không highlight.
- **Thiết kế.** 200 segment, chọn cặp bằng ASAP. Mục tiêu khoảng 3 000 so sánh (≈ 15/segment): 30 fan × 100 cặp (~20 phút). Scale bằng Thurstone/Bradley–Terry (pwcmp).
- **Chấp nhận.**
  - Spearman ρ giữa P_seg (hoặc LES_seg) và BT scale ≥ 0,75.
  - Bootstrap CI của Δρ so với VQS hiện tại (mean vis × w × d) không chứa 0.
  - Trần tham chiếu: độ tin cậy split-half giữa hai nửa người xem (kỳ vọng ≥ 0,8).
- **Ablation.** Mỗi thừa số (O, Q, K, g_t cấp 0/1/2) chỉ được giữ nếu tăng ρ ≥ 0,03.

### 5.4 Study C — gaze rẻ qua webcam

- **Thiết lập.** WebGazer (3–4°). 20–30 fan xem 3 × 3 phút footage trận đầy đủ trên laptop, có kiểm tra calibration mỗi 3 phút.
- **Đo.** Đánh giá các proxy g_t bằng CC/NSS và bằng sai số khoảng cách (độ): center prior, action-centroid cấp 1, UNISAL, TMFI-Net (offline).
- **Chấp nhận.** Chọn proxy rẻ nhất có CC trong khoảng 0,05 so với proxy tốt nhất.
- **Sản phẩm phụ.** Phân bố e thực tế của logo so với gaze. Đây là con số mà club chưa từng có ("bao nhiêu % thời gian logo ngực nằm trong vùng 5° quanh điểm nhìn").

### 5.5 Study D (tuỳ chọn) — recall/recognition và familiarity

- **Thiết lập.** Sau Study C, cho làm free recall rồi recognition với foil (chấm bằng d′). Đo aided awareness của 17 brand trước khi xem.
- **Fit.** Mô hình ở mục 4.4. Kết quả quyết định có bật F_b hay không.
- **Lưu ý.** n ≈ 30 chỉ đủ phát hiện hiệu ứng lớn. Phải trình bày như một pilot.

### 5.6 Kiểm thử hồi quy kỹ thuật (không cần người)

- Cùng footage ở 720p và 1080p: LES lệch < 10 %, và chênh lệch phải đến từ Q, không phải L.
- Đổi YOLO sang RF-DETR: thị phần LES theo brand thay đổi < 2 điểm phần trăm, vì conf đã bị loại khỏi p.
- Không còn ngưỡng cứng: tỉ lệ detection bị loại = 0 %. Detection có p < 0,01 phải chiếm < 5 % LES.
- AI % và EMV dùng cùng tập facts. Tổng LES theo zone khớp tổng theo brand với sai số ≤ 0,1 %.

---

## 6. Lộ trình 3 tháng

| Tuần | Việc | Phụ thuộc |
|---|---|---|
| 1 | Nộp ethics; viết `visibility_v2.py` (L với g_t cấp 0/1, Q, O dạng box) sau flag; tính lại trên facts của match1/2 | box người (teamid) |
| 2 | Thay floor/min_seg/step weight bằng LES/P_seg; hợp nhất đường tính exposure và location_breakdown | phối hợp với stage Exposure/Pricing (07) |
| 3–4 | Chọn và cắt stimulus (trận ngoài M01–M08); xây app jsPsych (chinrest, 4AFC, ASAP, WebGazer); pilot n = 3 | brand verifier / overlay mask (team v3) để loại graphic |
| 4 | Benchmark UNISAL/ViNet trên MPS; hiệu chỉnh π từ audit 300 detection | audit của team v3 |
| 5–7 | Chạy Study A + B (+ C) khi ethics duyệt | ethics |
| 8–9 | Fit tham số; ablation; báo cáo ρ, Brier, CC | |
| 10 | Nâng g_t lên cấp 2 nếu Study C ủng hộ; O dùng mask/depth (team v3 guard 3) | mask ownership |
| 11 | Lớp impact: clutter (nếu có detector logo class-agnostic), context (replay/overlay), familiarity (nếu Study D ủng hộ) | auto_label SAM3 PoC |
| 12 | Chạy song song v1/v2 trên 2 trận đầy đủ; tài liệu tham số cho club; cập nhật docs/05 và docs/11 | |

Các phụ thuộc cần lưu ý:
- **Detection.** Mask/OBB từ detector (stage 02) giúp h_i và O_i chính xác hơn, nhưng v2 chạy được với HBB.
- **Pricing (stage 07).** Cần chuyển đơn vị từ "quality-seconds" sang "identified impressions". Thay đổi này cũng giải quyết vấn đề "mỗi giây = 1 impression" (thổi phồng khoảng 30×) đã nêu trong review valuation.

---

## 7. Tài liệu tham khảo

**Đo trong dự án** (script ở scratchpad `vqs/dist.py`):
- `bradford_bulls_data/backend/app.db` (facts_json: match1, match2, M01–M11, clip A–H)
- `bradford_bulls_deliverables/artifacts/team_filter_eval/data/clip{A,C,D,E}_obs.json`

**Saliency & gaze**
- [PR] Zhou et al., "Transformer-based Multi-scale Feature Integration Network for Video Saliency Prediction", IEEE TCSVT 2023 — https://dblp.dagstuhl.de/rec/journals/tcsv/ZhouWSZWYZY23.html ; [CODE] https://github.com/wusonghe/TMFI-Net (licence chưa ghi; weight qua Baidu)
- [PR] Jain et al., "ViNet: Pushing the limits of Visual Modality for Audio-Visual Saliency Prediction", IROS 2021 — https://arxiv.org/abs/2012.06170 ; [CODE] https://github.com/samyak0210/vinet
- [PR] Droste, Jiao, Noble, "Unified Image and Video Saliency Modeling" (UNISAL), ECCV 2020 — https://arxiv.org/abs/2003.05477 ; [CODE] https://github.com/rdroste/unisal
- [PR] Wang et al., "Revisiting Video Saliency: A Large-scale Benchmark and a New Model" (DHF1K), CVPR 2018 — https://arxiv.org/abs/1801.07424
- [PRE] NTIRE 2026 Challenge on Video Saliency Prediction: Methods and Results — https://arxiv.org/abs/2604.14816 (bảng: top CC 0,828; Center Prior CC 0,410)
- [PRE] AIM 2024 Challenge on Video Saliency Prediction — https://arxiv.org/abs/2409.14827
- [PR] Tseng, Carmi, Cameron, Munoz, Itti, "Quantifying center bias of observers in free viewing of dynamic natural scenes", J. Vision 9(7):4, 2009 — https://ilab.usc.edu/publications/Tseng_etal09jov.html
- [PR] Li, Joo, Yeatman, Reinecke, "Controlling for Participants' Viewing Distance … Virtual Chinrest", Sci. Rep. 2020 — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6976612/
- [PR] Semmelmann & Weigelt 2018 (WebGazer online) và các nghiên cứu theo sau (3–4°) — https://link.springer.com/article/10.3758/s13428-023-02221-2 ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11627531/ ; Saxena et al. 2023 (2,4°) — https://link.springer.com/10.3758/s13428-023-02190-6

**Eye-tracking & recall sponsor**
- [PR] Breuer & Rumpf, "Memorization of sport sponsorship activities: the case of the German Bundesliga", Sport, Business and Management 1(3), 2011 — https://www.emerald.com/insight/content/doi/10.1108/20426781111162684/full/html (năm/tạp chí có xung đột giữa các nguồn; xem research_notes)
- [PR] Breuer & Rumpf 2012, "The Viewer's Reception and Processing of Sponsorship Information in Sport Telecasts" — https://www.researchgate.net/publication/255702643 (chưa đọc toàn văn)
- [PR] Breuer & Rumpf 2015, "The Impact of Color and Animation on Sports Viewers' Attention to Televised Sponsorship Signage", J. Sport Management — https://econbiz.de/Record/the-impact-of-color-and-animation-on-sports-viewers-attention-to-televised-sponsorship-signage-breuer-christoph/10010526499
- [PR] Boronczyk, Rumpf & Breuer 2018, IJSMS (n = 92; màu, familiarity, involvement) — https://emerald.com/insight/content/doi/10.1108/IJSMS-09-2016-0063/full/html
- [PR] Boronczyk, Rumpf & Breuer 2022, "Game play and the effectiveness of sponsor signage", IJSMS — https://emerald.com/insight/content/doi/10.1108/IJSMS-03-2021-0063
- [PR] Breuer, Boronczyk & Rumpf 2021, J. Business Research (World Cup 2018, eye-tracking + nhịp tim) — https://ideas.repec.org/a/eee/jbrese/v133y2021icp309-316.html ; Breuer et al. 2021, Psychology & Marketing — https://onlinelibrary.wiley.com/doi/full/10.1002/mar.21481
- [PR] Rumpf, Noël, Breuer & Memmert 2015, "The Role of Context Intensity and Working Memory Capacity…", Psychology & Marketing — https://onlinelibrary.wiley.com/doi/pdf/10.1002/mar.20816
- [PR] d'Ydewalle & Tamsin 1993, xử lý biển quảng cáo trong bóng đá (qua bản tóm tắt; tên đồng tác giả chưa thống nhất) — https://www.taylorfrancis.com/books/9781482272352/chapters/10.1201/9781482272352-43 ; tổng quan Higgins et al. 2014 — https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2014.00210/full
- [PR] Carrillat, d'Astous, Bellavance & Eid 2015, Eur. J. Marketing — https://opus.lib.uts.edu.au/bitstream/10453/122013/4/2013004342%20am.pdf
- [PR] Mondt et al. 2025, "Did you notice us? An eye-tracking investigation of sponsorship at the US Olympic swim trials", IJSMS — https://www.emerald.com/ijsms/article-abstract/26/1/124/1243782/
- [PR] Johar & Pham 1999, "Relatedness, prominence, and constructive sponsor identification", JMR 36(3) — https://columbia.demo.elsevierpure.com/en/publications/relatedness-prominence-and-constructive-sponsor-identification-5
- [PR] Kim, Lee, Magnusen & Kim 2015, meta-analysis, J. Sport Management 29(4) — https://www.researchgate.net/publication/281323548
- [PR] Cornwell, Relyea, Irwin & Maignan 2000, clutter — https://research.rug.nl/en/publications/understanding-long-term-effects-of-sports-sponsorship-role-of-exp/

**Nhận thức, legibility, attention**
- [PR] Legge & Bigelow 2011, "Does print size matter for reading?" (CPS ≈ 0,2°) — https://legge.dl8.umn.edu/sites/legge.psych.umn.edu/files/2020-08/Legge%20Bigelow%202011%20Does%20size%20matter%20for%20reading%3F%20A%20review%20of%20findings%20from%20vision%20science%20and%20typography.pdf
- [PR] Chung, Mansfield & Legge 1998, Psychophysics of reading XVIII (CPS theo độ lệch tâm) — https://legge.dl8.umn.edu/sites/legge.psych.umn.edu/files/2020-08/psychophysics_of_reading._xviii._the_effect_of_print_size_on_reading_speed_in_normal_peripheral_vision_chung_mansfield_legge_1998.pdf
- [PR] Pieters & Wedel 2004, "Attention Capture and Transfer in Advertising", J. Marketing 68(2) — https://doi.org/10.1509/jmkg.68.2.36.27794 ; thông cáo — https://news.umich.edu/print-ad-pictures-less-is-more
- [PR] Pieters & Wedel 2012, "Ad Gist: Ad Communication in a Single Eye Fixation", Marketing Science 31(1) — https://pubsonline.informs.org/doi/10.1287/mksc.1110.0673
- [PR] Rosenholtz, Li & Nakano 2007, "Measuring visual clutter", J. Vision 7(2):17 — https://dspace.mit.edu/handle/1721.1/37593
- [PR] Bernardic & Scheibehenne, reaction time dự báo familiarity — https://aisel.aisnet.org/bled2021/8 ; Morgan, Fajardo & Townsend 2021 (familiarity × định dạng logo) — https://digitalcommons.usf.edu/mai_facpub/8

**IQA, OCR, detector**
- [PR] Mittal, Moorthy & Bovik, "No-Reference Image Quality Assessment in the Spatial Domain" (BRISQUE), IEEE TIP 2012 (trích từ hiểu biết sẵn có; có trong pyiqa)
- [PR] Ke et al., "MUSIQ: Multi-scale Image Quality Transformer", ICCV 2021 — https://arxiv.org/abs/2108.05997
- [PR] Wang, Chan & Loy, "Exploring CLIP for Assessing the Look and Feel of Images" (CLIP-IQA), AAAI 2023 — https://arxiv.org/abs/2207.12396
- [CODE] IQA-PyTorch / pyiqa — https://github.com/chaofengc/IQA-PyTorch
- [PR] Bautista & Atienza, "Scene Text Recognition with Permuted Autoregressive Sequence Models" (PARSeq), ECCV 2022 — https://arxiv.org/abs/2207.06966 ; [CODE] https://github.com/baudm/parseq
- [PR] Küppers et al., "Multivariate Confidence Calibration for Object Detection", CVPRW 2020 — https://arxiv.org/abs/2004.13546 ; [CODE] https://github.com/fabiankueppers/calibration-framework
- [PRE/PR] ExposureEngine: Oriented Logo Detection and Sponsor Visibility Analytics in Sports Broadcasts, IEEE ISM 2025 — https://arxiv.org/abs/2510.04739
- [PR] Deliège et al., "SoccerNet-v2" (camera shot segmentation, replay grounding), CVPRW 2021 — https://arxiv.org/abs/2011.13367

**Hiệu chỉnh với con người**
- [PRE] Pérez-Ortiz & Mantiuk, "A practical guide and software for analysing pairwise comparison experiments" — https://arxiv.org/abs/1712.03686
- [PR] Mikhailiuk et al., "Active Sampling for Pairwise Comparisons via Approximate Message Passing and Information Gain Maximization" (ASAP), ICPR 2020 — https://arxiv.org/abs/2004.05691

**Vendor**
- [V] Nielsen, Sponsorship Media Value Benchmarking Report — https://www.nielsen.com/report/sponsorship-media-value-benchmarking-report/ (5 yếu tố của QI lấy từ tóm tắt; PDF UEFA đã 410, chưa kiểm chứng)
- [V] YouGov, "How to amplify sponsorship value with fan data" (BIS, BIS-X ≤ 15 %) — https://yougov.com/en-gb/guides/53559-how-to-amplify-sponsorship-value-with-fan-data
- [V] Relo Metrics qua AdExchanger — https://www.adexchanger.com/tv/how-this-analytics-startup-a-spinoff-of-gumgum-tackles-sports-sponsorship-measurement/ ; SVG 2023 — https://www.sportsvideo.org/2023/11/09/relo-metrics-offers-tool-to-help-sponsor-valuation-across-multiple-teams-placements/
- [V] Zoomph FAQ — https://zoomph.com/?p=56493

---

## 8. Đã làm và đo lại (2026-11-28)

Nhánh `feat/temporal-timeline`. Script: `bradford_bulls_research/notes/2026-11-28-doc06-visibility-measurements/vis_floor.py`, chạy trên dump của doc 04 (5 clip × 26 s, kit home; RF-DETR, vote tắt, mask đồ hoạ, dt theo PTS). Dữ liệu: `bradford_bulls_data/results/doc06_visibility_2026-11-28/vis_floor.json`.

### 8.1 Trạng thái từng điểm yếu

| # | Trạng thái | Ở đâu |
|---|---|---|
| W1 Thang tuỳ ý + floor cứng | **Đo lại trên pipeline hiện tại, chưa đổi** (§8.2). Thay floor đổi số báo cáo rất lớn và phụ thuộc cách doc 07 định nghĩa "giây" | 06b V1, doc 07 |
| W2 Confidence ≠ visibility | Đo lại tác động lên thị phần (§8.2), chưa đổi; quyết cùng W1 | 06b V1 |
| W3 Gaussian vị trí | **Một phần:** docstring sửa đúng giá trị thật (góc 0,026, mép trái/phải 0,062), có test. Thay bằng proxy điểm nhìn cần dữ liệu gaze | 06b V5, V4 |
| W4 Size tuyến tính | Chưa làm (cần fit ngưỡng nhận diện ở Study A) | 06b V5, V4 |
| W5 OBB penalty ngược | **Một phần:** docstring nói rõ công thức trong đặc tả là phần thưởng, không bật; hằng vẫn là 1,0 | 06b V5 |
| W6 Thiếu yếu tố | Độ nét crop (`f_sharp`) đã được ghi từ doc 01, chưa dùng. Che khuất, tương phản, clutter chưa làm | 06b V6, V7, V10 |
| W7 Duration weight bậc thang | Chưa đổi; thuộc doc 07 | doc 07 |
| W8 Không có ground truth người | Chưa làm (ethics + app nghiên cứu) | 06b V2–V4 |
| W9 Brand familiarity | Chưa làm (lớp valuation riêng) | 06b V10 |
| W10 Hai đường tính | Còn: AI % location (doc 05, giờ theo brand) không áp floor, exposure thì áp | 06b V1, 03b M9 |

### 8.2 Floor và confidence trên pipeline hiện tại (W1, W2) — đo, chưa đổi

[ĐO-DA, `vis_floor.py`; giây = exposure production (mỗi brand đếm một lần mỗi frame); không có nhãn người]

| Chính sách team filter | Detection live | ≤ floor | Giây có floor (hiện tại) | Giây không floor |
|---|---|---|---|---|
| production (`target`) | 667 | 74,1 % | 68,5 s | 176,0 s |
| T1a (`target` + `unknown`, doc 04) | 1 036 | 71,5 % | 116,0 s | 266,0 s |

- Theo clip (production): A 0 → 11,0 s; D 0 → 0,5 s (chỉ 1 detection); E 19,0 → 36,5 s; G 13,0 → 28,5 s; H 36,5 → 99,5 s. Tỉ lệ dưới floor: A 100 %, D 100 %, E 67 %, G 59 %, H 76 %.
- "Production" ở đây là `TEAM_KEEP_UNKNOWN=false` trong `backend/.env`. Clone mới không có `.env` sẽ chạy theo mặc định của code, tức hàng T1a.

**Thị phần giây báo cáo** (cái báo cáo hiển thị), production:

| Brand | Có floor (hiện tại) | Không floor |
|---|---|---|
| KLG | 34,3 % | 17,6 % |
| ASC Group | 25,5 % | 12,8 % |
| MCP | 10,9 % | 13,6 % |
| Top Notch | 10,9 % | 7,7 % |
| Paints & Lacquers | 9,5 % | 11,6 % |
| AON | 1,5 % | 13,1 % |
| Romantica | 1,5 % | 7,4 % |
| EM Workwear | 0 % | 2,8 % |

**Thị phần Σ vis × dt** (đầu vào quality; Σ theo detection nên đếm trùng khi nhiều cầu thủ cùng mang một brand trong một frame):

| Brand | Có floor | Không floor | Không floor, bỏ confidence |
|---|---|---|---|
| KLG | 38,6 % | 29,2 % | 25,9 % |
| ASC Group | 23,0 % | 17,2 % | 16,2 % |
| MCP | 8,7 % | 14,9 % | 14,1 % |
| AON | 0,9 % | 7,9 % | 9,2 % |
| Romantica | 1,8 % | 4,1 % | 5,5 % |
| EM Workwear | 0 % | 1,1 % | 1,7 % |

- **Cơ chế:**
  - VQS là tích các thừa số không đơn vị, nên một ngưỡng tuyệt đối cắt theo cả **kích thước vị trí** lẫn **confidence của từng class**.
  - Trên 5 clip, size p50 chỉ chênh 0,019–0,045 giữa các brand, còn conf p50 chênh 0,30–0,84. EM Workwear (conf 0,30) bị cắt chủ yếu vì confidence; AON (size 0,025, conf 0,63) bị cắt 98 % vì cả hai.
  - Brand nào thiệt vì vậy phụ thuộc detector (độ tự tin của từng class) và thành phần shot của trận. Chiều của hiệu ứng giống nhau trên hai pipeline và hai tập dữ liệu (2 trận đầy đủ, DB cũ ở §2.1: AON 10,1 % không floor → 5,5 % có floor; 5 clip ở đây). 5 clip này là một phần của 7 clip chẩn đoán ở §1.3, nên đây chưa phải bằng chứng độc lập, và chưa kiểm trên trận held-out.
- **Confidence riêng** (so cột "không floor" với "không floor, bỏ confidence"): bỏ confidence đổi thị phần ít hơn bỏ floor, và không cùng chiều với mọi brand (KLG 29,2 → 25,9 %, AON 7,9 → 9,2 %, MCP 14,9 → 14,1 %).
- **Floor đang loại gì** [ĐO-DA, `below_floor_sheet.py`, nhãn `below_floor_labels.json`; một người, không mù]: 30 detection dưới floor, mỗi track một ca, trong 374 track. Kết quả: 15 rõ là logo đúng brand, đúng vị trí trên áo Bradford; 11 mờ hoặc nhỏ nhưng khớp vị trí của brand; 4 không đọc được hoặc có thể không phải logo. Tức floor chủ yếu loại **logo thật nhỏ hoặc mờ**, không phải nhận diện sai. Nhưng 24/30 ca đến từ clip H.
- **Vì sao chưa đổi:**
  - Bỏ floor làm tổng giây tăng ×2,6 trên 5 clip này, và đổi nghĩa của "giây" trong báo cáo.
  - Doc 07 đề xuất Screen / Clean / Episodes; doc 06 §4 đề xuất LES và P_seg. Cần chọn một định nghĩa rồi mới bỏ floor, và người dùng phải duyệt.
  - Floor hiện cũng không áp cho AI % location (W10), nên hai số đang dùng hai tập detection khác nhau.
- **Điều kiện chưa phủ:**
  - 5 clip 720p, kit home, một đài, 2 fps; vài brand chỉ có ít detection (EM Workwear 13, ATM 12, Bartercard 7);
  - chưa có nhãn người cho "nhìn thấy được" (W8);
  - phần dưới floor mới kiểm 30 ca, phần lớn ở một clip.

### 8.3 Sửa mô tả sai trong code (không đổi số)

- `visibility.py`, docstring:
  - giá trị thật của hệ số vị trí trên khung 16:9: tâm 1,0; mép trên/dưới 0,415; mép trái/phải 0,062; góc 0,026 (đặc tả ghi ≈ 0,1);
  - "clarity" là confidence của detector, chưa hiệu chỉnh và lệch theo brand;
  - công thức OBB trong đặc tả (`area_HBB / area_OBB` ≥ 1) là phần thưởng, không phải phạt, nên không bật.
- `config.py`: comment của `visibility_floor` ghi số đo thật (median ≈ 0,009; floor loại khoảng 3/4 detection: 74 % trên 5 clip, 81 % trên 2 trận đầy đủ, 59–100 % theo clip) thay cho "logo thật đạt 0,03–0,08".
- Bỏ `visibility_score()`, hàm trùng với `annotate` mà chỉ test gọi. Test giờ đi qua `annotate`, cộng thêm một test cho các giá trị vị trí ghi trong docstring. Tổng 119 test pass.

### 8.4 Chưa làm

Danh sách, lý do và điều kiện xong: [06b-visibility-backlog.md](06b-visibility-backlog.md).
