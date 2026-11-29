# 08. Định giá / EMV (pricing) — đánh giá & giải pháp

> **Tóm tắt.**
> - **Lỗi đơn vị không còn là giả thuyết; nó đang chạy trên `main` local.** `pricing.py:46-53` nhân *mỗi* quality-second với giá của một spot đầy đủ. Bản sửa `/30` (`time-normalised-v2`) chỉ có trên `origin/main` (commit `cb4e5bd`) và bị mất khi lịch sử rẽ nhánh. Mọi analysis trong `bradford_bulls_data/backend/app.db` lại được tính bằng bản v2. Vì vậy chạy lại trận "Full Match" trên code hiện tại sẽ ra **$1,691,184** thay vì **$56,374** (đúng 30×).
> - **Audience mặc định 2,4 triệu không có nguồn.** Con số này gấp 5,3 lần Grand Final 2025 (455k) và gấp 7 lần đỉnh kỷ lục của một trận vòng bảng (340k). Nó được dùng cho cả highlight lẫn các trận Championship 2025 vốn chỉ stream qua 247.tv.
> - **VQS đang đóng vai "discount" mà chưa được hiệu chỉnh.** Mean của nó là 0,014–0,03, tức giảm 97–98%. PlacementMultiplier lại là hệ số tăng (×1,4). Không có clutter, không có khoảng bất định, và cùng một logo bị đếm nhiều lần khi xuất hiện trên nhiều cầu thủ (+10,9% đo được).
> - **Giải pháp chọn.** Tách 3 lớp: (1) exposure audit không có tiền; (2) **30-second-equivalent adjusted impacts**, dùng một quality score q ≤ 1 công khai (size bão hoà, position nhẹ, SOV, legibility gate), audience riêng cho từng kênh; (3) tiền = impacts × CPT có nguồn, chạy Monte Carlo và báo cáo P5/P50/P95 dưới tên "Media Value Index (£)", không gọi là ROI.
> - **Kết quả trên trận Full Match** (cùng dữ liệu, giả định Sky exclusive): gross P50 ≈ £107k, adjusted P50 ≈ £27k (P5–P95: £9k–£82k). Nếu chỉ là stream Sky Sports+/SL+: adjusted P50 ≈ £2,8k.
> - **Chi phí:** khoảng 12–16 ngày công, không cần GPU. Validation cần khoảng 5 giờ label pairwise và một survey khoảng 200 người.
>
> **Trạng thái 2026-11-28.**
> - **Lỗi ×30 (W1) đã được sửa trong code từ trước:** `pricing.py` chia cho spot 30 s (`time-normalised-v2`), test khẳng định đúng công thức. Gạch đầu dòng đầu của tóm tắt này đã cũ. `docs/05` còn công thức cũ, đã sửa; tài liệu LOGOS và notebook cũ ở repo research vẫn sai (W13, 08b P8).
>
> Người dùng duyệt các thay đổi sau:
> - bỏ số khán giả mặc định 2,4 triệu; bắt buộc nhập kèm nguồn;
> - bắt buộc nhập CPM (bỏ mặc định 22);
> - hệ số highlight 1,4 → 1,0;
> - chọn tiền tệ khi upload (mặc định GBP); analysis cũ được gán GBP vì CPM cũ không có đơn vị;
> - đổi tên KPI "EMV / Second".
>
> Analysis cũ giữ nguyên số, chỉ ký hiệu $ thành £. Kết quả ở §8; việc còn lại ở [08b](08b-valuation-backlog.md).

---

## 1. Công đoạn này làm gì (code hiện tại, file:line, tham số)

### 1.1 Luồng tính tiền

| Bước | Code | Nội dung |
|---|---|---|
| Visibility per detection | `backend/app/pipeline/visibility.py:22-36` | `V = sqrt(area/frame) × exp(-d²/(0.3W)²) × conf × OBB(=1.0)` |
| Lọc + segment | `exposure.py:47-103` | Bỏ `V ≤ VISIBILITY_FLOOR=0.02` (`config.py:266`). Tách run khi gap > 2,5 sample. `duration = end−start+dt`. Bỏ < `MIN_SEGMENT_SECONDS=0.5` (`config.py:267`) |
| Duration weight | `exposure.py:21-26` | <1 s → 0,5; 1–5 s → 1,0; >5 s → 1,2 |
| Quality exposure | `exposure.py:100, 128-129` | `_quality = mean_vis × weight × duration`, rồi **cộng mọi segment của mọi track** trong brand |
| EMV | `pricing.py:37-53` | `EMV = Q_s × CPM/1000 × Audience × placement × category(1) × prime(1)`, **không chia 30** |
| Placement | `pricing.py:22-34` | live TV 1,00 · stream 0,85 · **highlight 1,40** · social 0,70 |
| Gọi hàm | `orchestrator.py:171-176`; tổng hợp ở `aggregate.py:32, 46-51` | `totalEmvUsd = Σ emvUsd` |
| Input | `routes_jobs.py:64-66` (`cpmBase=22.0` mặc định), `db/models.py:47-49`; UI `dashboard/app/page.tsx:36,38` (`audience='2400000'`, `cpm='22'`) | Người dùng tự gõ, không có trường nguồn |
| Hiển thị | `dashboard/lib/utils.ts:16-21` (format **USD**); `app/dashboard/page.tsx:718, 872` ("Match EMV", "**EMV / Second**") | |
| Test khoá lỗi | `backend/tests/test_pricing.py:15-21` | `10 s × $20 CPM × 1M = $200,000`. Test này **khẳng định** công thức per-second |

### 1.2 Ba phiên bản không nhất quán trong repo

1. **`main` local** (`pricing.py`, docs/05 dòng 37, `bradford_bulls_research/notes/LOGOS_Exposure_Pricing_Algorithm.md:97-102`) dùng per-second, không có `/30`.
2. **`origin/main`** (`git show cb4e5bd:backend/app/pipeline/pricing.py`) có `REFERENCE_SPOT_SECONDS = 30.0` và `emvModelVersion: time-normalised-v2`. `git rev-list --left-right --count main...origin/main` = `29 15`: hai nhánh đã rẽ, và commit sửa **không nằm trong** `main` (`git merge-base --is-ancestor cb4e5bd HEAD` → false).
3. **`pricing/Sponsor_Pricing_Model.ipynb`** là một mô hình khác hẳn: `QI = area_frac × pos × clarity` (area tuyến tính), `CPeS = CPM×viewers_k/30 × 0.30`, `VIEWERS_K=250`, `CPM_GBP=18`. Notebook ghi "Nielsen benchmarks 25–35%". Literature review **không tìm thấy nguồn** cho con số này (xem report §"What the vendor evidence shows"). Notebook còn có `sponsor_ROI_x = EMV / (EMV×0.75) ≡ 1,33` cho mọi sponsor, một phép tính lặp lại chính giả định.

---

## 2. Điểm yếu

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới số EMV | Độ chắc chắn |
|---|---|---|---|---|
| W1 | Unit basis per-second (mỗi giây = 1 spot) | `pricing.py:46-53`. Full Match: $1,691,184 (main) vs $56,374 (v2) | **×30** | Đo được |
| W2 | Audience 2,4M mặc định, không nguồn, dùng cho mọi kênh | `page.tsx:36`; `app.db` jobs: 2.400.000 cho cả highlight và clip 2025 | ×5–×1000 tuỳ kênh | Đo được (input) / suy luận (giá trị thật) |
| W3 | PlacementMultiplier là uplift (highlight ×1,4) trên **cùng** audience | `pricing.py:26-27`; M06 highlight: $18,771 = 1,4× | +40% | Đo được |
| W4 | VQS dùng làm discount nhưng chưa hiệu chỉnh (≈98%); có conf của model trong giá trị | Castleford GT 1.574 logo: VQS median 0,010; 76,2% ≤ floor 0,02 | Hệ số ×0,014–0,03, không có căn cứ | Đo được |
| W5 | Đếm trùng instance (nhiều cầu thủ cùng logo) | Full Match: Σ segment 1.366,5 s vs union theo brand 1.232,5 s (KLG 467 vs 400,5) | +10,9% (KLG +17%) | Đo được |
| W6 | Duration weight 0,5/1,0/1,2 không có căn cứ; 85% segment nhận 0,5 | 1.739/2.046 segment; 42% Q đến từ segment weight 0,5 | ±20–40% | Đo được / literature |
| W7 | Không có clutter/SOV | Mean 2,8 brand Bradford/khung có logo; 49,5% khung ≥3 brand; area-SOV mean 0,36 | Thiếu discount khoảng ×0,6 (γ=0,5) | Đo được |
| W8 | Point estimate, không có khoảng tin cậy; không truyền sai số detector/team filter | Team filter giữ 66,6% logo thật (đo trong dự án) | Hệ số ẩn ×1,1–1,7 | Đo được |
| W9 | Tiền tệ USD cho câu lạc bộ UK; CPM 22 không nguồn | `utils.ts:19`; bảng "$15–25" trong LOGOS doc §CPM không trích nguồn | Sai nhãn, sai thị trường | Đo được |
| W10 | Một audience × multiplier cho mọi kênh; không mô hình riêng replay/YouTube/social | `price_logos` nhận 1 `audience_size` | Không định danh được | Đo được |
| W11 | Category (1,25 exclusivity) và prime-time (1,3) được đặc tả là uplift | LOGOS doc §113-127 | Tiềm năng +60% | Literature (Carrillat 2015 ngược chiều) |
| W12 | Đóng khung "EMV", KPI "EMV / Second", "Sponsor ROI (x)" | `dashboard/page.tsx:872`; notebook cell 14 | Club không tin (concern #2) | Đo được |
| W13 | Ba implementation lệch nhau, docs/05 vẫn là per-second | §1.2 | Không tái lập được | Đo được |

### W1 — Lỗi đơn vị: chứng minh bằng code và số thật

**Root cause.** CPM là giá của 1.000 *impacts*, mỗi impact là một lần xem trọn một spot (30 s là chuẩn UK). Thinkbox ghi rõ: "TV is traded in Cost Per Thousand… the cost of buying 1,000 impacts", và time-length factor của 30 s = 1,00, 60 s = 2,00 [IND, Thinkbox, cập nhật 28/07/2026]. Như vậy `CPM/1000 × Audience` = giá **một spot 30 s** cho toàn bộ khán giả, gọi là R₃₀. Code nhân R₃₀ với *số giây*, nên mỗi giây được tính như một spot 30 s.

**Ví dụ số thật.** Analysis `baf066216539` ("Full Match", `videoplayback.mp4`, 6.235 s, kit home, 12.471 frame). Dữ liệu lấy từ `bradford_bulls_data/backend/app.db`.

```
Input (jobs): Audience = 2,400,000 ; CPM = 22.0 ; placement = Live Broadcast TV (×1.0)
R30 = 22/1000 × 2,400,000 = $52,800   (giá 1 spot 30 s, nếu input đúng)

KLG: totalExposureSeconds = 467.0 ; qualityExposureSeconds = 9.53
  main (pricing.py:46-53): 9.53 × 52,800             = $503,184
  v2  (origin/main)      : 9.53 / 30 × 52,800        = $16,773   (DB lưu 16,764.12 — chênh do làm tròn Q)
Toàn trận: ΣQ = 32.03 quality-s
  main: 32.03 × 52,800      = $1,691,184
  v2  : 32.03/30 × 52,800   = $56,374   (DB: totalEmvUsd = 56,353.85)
```

Kiểm tra độ hợp lý (sanity check):
- Bản main cho ra $1,69M cho **một trận**, nhân 27 trận ≈ **$45,7M/mùa**. Doanh thu toàn câu lạc bộ là **£2,131M** (năm tài chính kết thúc 30/11/2023, theo club statement [IND]).
- Toàn bộ quyền phát Super League của Sky chỉ khoảng £20–21,5M/năm cho khoảng 170 trận, tức khoảng **£120k/trận**, và con số đó là cho cả chương trình chứ không riêng logo áo một đội.
- Một trận theo bản main bằng khoảng 14 lần giá trị quyền phát của trận đó.

Test `test_pricing.py:15-21` đang khoá lỗi này. Phải đổi test trước khi sửa code.

**Lưu ý thứ hai.** Bản v2 đúng đơn vị nhưng **vẫn sai mức**, vì input audience sai (W2) và "discount" là VQS chưa hiệu chỉnh (W4). Hai lỗi này tình cờ bù trừ nhau: audience quá cao khoảng 17×, discount quá sâu khoảng 10×.

### W2 — Audience

**Root cause.** Không có nguồn dữ liệu audience nào được nối vào. UI điền sẵn `2400000`, script CLI mặc định `--audience 0` (`run_match_report.py:66`), nên 23/47 analysis trong DB có EMV = 0.

**Dữ liệu công khai thực sự truy cập được** (chi tiết ở §3.2):
- Grand Final 2025: trung bình 455k, đỉnh 530k (cả Sky và BBC).
- Trận vòng bảng kỷ lục trên Sky (Las Vegas, Wigan v Warrington, 2025): **đỉnh** 340k.
- Trận BBC vòng bảng: trung bình 270k–334k.
- Trung bình Sky cho một trận thường **không được công bố**. Năm 2026 Sky chỉ chiếu 2 trận/vòng trên kênh linear, các trận còn lại đưa lên Sky Sports+. Bradford có 4 lần được chọn phát sóng (2 Sky, 2 BBC) trong vòng 1–15.
- Năm 2025 Bradford đá Championship, các trận stream qua 247.tv, khán giả có lẽ ở mức nghìn người (suy luận; câu lạc bộ có số thật).

Kết luận: 2,4M là sai với mọi kênh mà dự án đang có video.

### W3 — PlacementMultiplier

Highlight ×1,4 được áp lên *cùng* audience của trận live. Đây là hai lỗi chồng lên nhau:
- Highlight có khán giả **khác** (YouTube views × retention), nên phải đo riêng chứ không nhân hệ số.
- Bằng chứng ngược chiều: trên TV, arousal làm giảm recall từ 0,35 xuống 0,05 (Carrillat 2015, đã có trong literature review). Mọi hệ số chất lượng của vendor đều ≤ 1, trừ BIS-X của YouGov (+15%, dựa trên survey).

### W4 — VQS không phải là "tỷ lệ giá trị của spot"

**Đo trên 1.574 logo đã label tay** (Castleford, clip A/C/D/E, 1280×720), script ở `scratchpad/emv/clutter.py`:

| Đại lượng | p10 | p50 | p90 | mean |
|---|---|---|---|---|
| area % khung | 0,061 | 0,170 | 0,432 | 0,234 |
| position Gaussian | 0,094 | 0,448 | 0,939 | 0,511 |
| conf | 0,25 | 0,66 | 0,89 | 0,61 |
| **VQS** | 0,002 | **0,010** | 0,032 | 0,014 |

Ba vấn đề:
1. **`sqrt(area)` neo tại 100% khung.** Một logo ngực rõ nét, chiếm 1% khung, chỉ được 0,10 giá trị. Không vendor hay paper nào đề xuất mốc này.
2. **Position Gaussian rất dốc.** σ = 0,3W và không có hệ số ½, nên logo ở ¼ chiều rộng tính từ tâm còn 0,50, ở góc còn 0,03. Bằng chứng chỉ ủng hộ *chiều hướng* (Boronczyk 2022: người xem nhìn theo hành động chứ không nhìn tâm hình học).
3. **`conf` là độ chắc chắn của model,** nên retrain model là giá trị đổi.

Kết quả: q ≈ 2% gross, trong khi ví dụ duy nhất công khai của Relo là 22%. 76% logo thật có VQS ≤ 0,02, khớp với finding "floor bỏ 94% detection" đã đo trong dự án.

### W5 — Đếm trùng instance

`aggregate_logos` nhóm theo `(brand, track_id)` (`exposure.py:115, 122-123`) rồi cộng tất cả segment (`:128-129`). Mười ba cầu thủ cùng mặc quần KLG trong một khung hình thì thành 13 lần exposure. Vendor (Blinkfire "time on screen", ExposureEngine `E = Δt·Σz` với z là *presence* của brand) đếm **thời gian brand có mặt**. Đo trên Full Match (`scratchpad/emv/fm.py`): tổng 1.366,5 s, union theo brand 1.232,5 s, tức +10,9%. KLG 467 vs 400,5 (+17%), Bartercard +18%.

### W6 — Duration weight

Trên Full Match, 1.739/2.046 segment (85%) có độ dài 0,5–1 s (một hoặc hai frame ở 2 fps) và nhận weight 0,5. Chỉ 11 segment nhận 1,2. Vì vậy weight phụ thuộc chủ yếu vào **SAMPLE_FPS và độ ổn định của tracker**, không phải nhận thức người xem: tracker đứt id là segment ngắn lại và weight giảm một nửa. Literature chỉ cho chiều hướng (Breuer & Rumpf 2012) và không có đường cong dose–response.

### W7 — Clutter

Trên clip Castleford có trung bình 2,8 brand Bradford trong mỗi khung có logo, và 49,5% khung có ≥3 brand. Area share-of-voice trung bình là 0,36: Top Notch 0,77, KLG 0,57, MCP 0,14, Ellgren 0,11. Đây mới là **cận trên**, vì detector closed-set không thấy board LED, logo đối thủ hay graphic, nên SOV thật còn thấp hơn. Clutter có tác động âm nhất quán lên recall (Cornwell 2000; Breuer & Rumpf 2011, exclusivity) và vendor nào cũng có thành phần này (Nielsen "impact factor", YouGov "solus", Relo "share of voice").

### W8 — Bất định

Không có khoảng tin cậy nào được báo cáo, dù:
- audience chưa biết tới một bậc độ lớn;
- CPT dao động khoảng ×3;
- team filter giữ 66,6% logo thật (đo trong dự án);
- floor và min_seg bỏ phần lớn detection.

Tornado ở §4.6 cho thấy chỉ riêng q đã kéo kết quả trong khoảng £9,8k–£58k.

### W9–W13 (ngắn)

- **W9.** `formatCurrency` hard-code USD. CPM 22 không có nguồn. Tài liệu UK (Thinkbox, ITV, Sky) đều tính bằng £ CPT.
- **W10.** Mỗi job chỉ có một audience. Không có retention curve, không có impressions social.
- **W11.** Category 1,25 (exclusivity) là uplift, trong khi SOV phải là discount. Prime-time 1,3 cho 15 phút đầu/cuối mâu thuẫn với kết quả arousal và attention giảm dần theo thời gian trận (Boronczyk 2022). May là cả hai chưa được bật.
- **W12.** "EMV / Second" (`dashboard/page.tsx:872`) khuyến khích đọc con số như giá bán. Barcelona Principles 3.0: "AVEs are not the value of communication". ANA/MASB 2018 gọi media equivalency là "table stakes", không phải ROI.
- **W13.** Docs/05 dòng 37 và LOGOS doc vẫn mô tả công thức per-second. Notebook dùng mô hình thứ ba.

---

## 3. SOTA — các hướng hiện có

### 3.1 Cách định giá (tiếp nối literature review, không lặp lại)

| Hướng | Ý tưởng | Nguồn | Phù hợp với dự án? |
|---|---|---|---|
| Spot-equivalence + discount độc quyền | Giây/30 × R₃₀ × %QI | Relo (22%), GumGum US 10,303,951 / 12,124,509, Nielsen QI, YouGov GAV→BIS (40%) | **Cấu trúc thì có**, nhưng trọng số phải công khai (dự án không thể "proprietary") |
| Impressions × CPM (digital) | Impressions/1000 × CPM, hoặc CPV × views | Blinkfire KB; Relo + VideoAmp | Có, cho YouTube/social với số liệu kênh sở hữu |
| CPE × engagements | Social không sở hữu | Blinkfire default CPE: Twitter image $0.75, IG image $0.60, FB video $0.35 (không ghi ngày) | Chỉ làm fallback cho kênh không sở hữu, độ tin cậy thấp |
| Gross + adjusted + sensitivity | Báo cáo hai số và một dải | Report §"Proposed method" Layer 4; Nielsen gọi là "Gross Media Value" | **Có**, đây là cốt lõi của đề xuất |
| Attention-weighted (saliency/eye-tracking) | Dự đoán fixation, nhân với exposure | Hosseini et al. 2024 (arXiv 2403.02336, saliency cho logo trên bao bì, không có code); Boronczyk 2018/2022 (eye-tracking, không có hệ số công khai) | **Chưa phù hợp**: không có model cho broadcast thể thao, không có dữ liệu eye-tracking. Để dành làm future work |
| Recall/recognition survey có foil | Đo hiệu quả thay vì exposure | Carrillat 2015; signal-detection scoring (ResearchGate 389084623); Relo+SponsorPulse; YouGov BrandIndex | **Có**, cho validation (§5.4) |
| Fee comparables / FMV | So với deal tương đương | IEG Valuation Next (không có công thức) | Chỉ làm sanity anchor, vì không có phí Super League công khai |

### 3.2 Nguồn audience cho rugby league UK: cái gì thực sự truy cập được

| Nguồn | Có công khai? | Độ hạt | Ngày | Ghi chú |
|---|---|---|---|---|
| **BARB, dashboard four-screen "weekly top 15 by channel"** và "weekly top 50" | **Có**, miễn phí trên barb.co.uk | Average audience theo chương trình, nhưng **chỉ khi trận lọt top 15 của kênh** (ví dụ Sky Sports Main Event/Arena) | Weekly từ 2018 | Fan site đã dùng đúng cách này để lập bảng top 40 trận Sky 2019. Không áp dụng được cho stream Sky Sports+. **Đây là nguồn chính thức duy nhất có thể dùng ngay** |
| BARB đầy đủ (minute-by-minute) | Không, cần thuê bao hoặc bureau | Phút | — | Xin qua Sky/RL Commercial: câu lạc bộ có quan hệ với RL Commercial |
| Báo rugby league (TotalRL, Love RL, SARL, All Out RL) và X @RugbyLeagueonTV | Có | Average/peak từng trận nổi bật | 2024–2026 | Không trích BARB trực tiếp. Số 2024 GF mâu thuẫn (374k vs 414k). Chỉ dùng làm prior |
| Thông cáo RL Commercial | Có | % tăng trưởng (Sky+BBC +52% năm 2025), không có số tuyệt đối | 2025 | Không dùng được làm audience |
| **SuperLeague+** | Không có số subscriber | — | 2025: Round Pass £12,99, annual £129,99 | Câu lạc bộ phải xin RL Commercial |
| Sky Sports+ (red button/stream) | Không | — | 2026: 5/7 trận mỗi vòng | Xin Sky. Prior rộng (§4.4) |
| 247.tv (stream câu lạc bộ 2025) | Không công khai, **câu lạc bộ có số** | Số vé stream bán ra | 2025 | Lấy từ club |
| **YouTube Analytics API** (Bulls TV) | **Có cho chủ kênh** | `views`, `averageViewDuration`, `audienceWatchRatio` theo `elapsedVideoTimeRatio` | Live | Cho phép tính audience tại *đúng thời điểm logo xuất hiện* |
| Kênh YouTube Super League / Sky Sports | Chỉ có view count công khai | Video | — | Không có retention, nên phải giả định retention (prior rộng) |
| Social (Meta/X/TikTok của club) | Chủ tài khoản xem được impressions/reach | Post | — | Cấp league: 201M video views ở 14 vòng đầu 2025 (+63%); vòng Vegas 18,2M impressions, 9,8M views (số cấp league, không cấp club) |
| **Attendance** | Có | Trận | 2025 | Bradford 2025: 3.355 (Rugby League Project), 3.696 (SARL, thiếu vài trận), khoảng 3.500 (AORL). 2026: các bài báo nói Odsal liên tục lập kỷ lục. **Định giá riêng, không cộng vào TV** (Carrillat 2015: hai nhóm khán giả xử lý sponsor khác nhau) |

### 3.3 CPM / rate card cho UK

| Kênh | Con số | Nguồn, ngày | Tier |
|---|---|---|---|
| TV linear+BVOD trung bình | khoảng £8 / 1.000 exposures | Thinkbox "inflation in context" (không ghi ngày, qua search summary) | [IND/SB], chưa đọc trực tiếp |
| TV trung bình | £7,32 / 1.000 | MediaCat UK (không ghi năm) | [IND] |
| Adult linear CPT lịch sử | £4,70 (2010); £5,12 (2019); dự báo £6,13 (2023) | Thinkbox; Marketing Week | [IND] |
| Cơ chế giá | CPT = giảm giá so với Station Average Price; 30 s = 1,00, 60 s = 2,00, spot ngắn có "slight premium" | Thinkbox "cost of TV advertising", cập nhật 28/07/2026 | [SB/IND] |
| Time-length factor | 10 s ≈ 0,5; 20 s ≈ 0,8–0,85 | Thinkbox time lengths (qua search summary). ITV đổi TLF sau quyết định CMA 04/10/2022 | [IND]; chưa xác minh trên bảng gốc |
| Sky Sports | **Không có rate card công khai.** Sky Media Sports Marketplace (03/2025, nâng cấp 08/2025) bán theo event/impression packs, có đấu giá spot 30 s | skymedia.co.uk; Advanced Television | [V] |
| YouTube UK | £2–£12 CPM; median khoảng $6,50–7,60 | Blog 2025–2026 (Revix, Edge Digital, TubeAnalytics, DIW) | [IND, chất lượng thấp] |
| **Google Ads Reach Planner / Meta Reach & Frequency** | CPM dự báo cho đúng nhóm khán giả UK, truy cập được bằng tài khoản Ads miễn phí | Tool | [V], **nguồn tốt nhất cho digital**: cụ thể, có ngày, tái lập được |
| Meta UK | Dao động $4,35–$9,82 CPM (09/05–14/07/2024) | Statista | [IND] |
| Instagram (US) | $9,46 (Q2 2025, dự báo) | eMarketer | [IND], không phải UK |

**Kết luận.** Không có CPT công khai, có ngày, riêng cho Sky Sports. Mô hình phải (a) dùng một **prior rộng** có nguồn, (b) cho phép thay bằng giá đàm phán thật khi club hoặc sponsor cung cấp (Barcelona 2.0: "use negotiated advertising rates relevant to the client").

---

## 4. Giải pháp đề xuất

### 4.1 Nguyên tắc

1. **Tách đo lường khỏi định giá.** Lớp exposure không chứa giả định tiền. Lớp impacts không chứa giá. Lớp tiền chỉ là impacts × CPT.
2. **Mọi hệ số chất lượng đều ≤ 1** và được công bố. Không có uplift nào.
3. **Kênh khác nhau thì audience khác nhau**, không dùng multiplier giữa các kênh.
4. **Mọi tham số đều có phân phối và nguồn.** Báo cáo P5/P50/P95.
5. Tên gọi là **Media Value Index (MVI, £)**: "chi phí mua lượng hiển thị quảng cáo tương đương". Không gọi là ROI hay giá trị tài trợ.

### 4.2 Công thức

Ký hiệu: brand b, kênh c, frame lấy mẫu t với Δt = 1/fps. Tập instance của brand b trong frame t là I_b(t). Mỗi instance i có diện tích A_i (tỷ lệ khung, ưu tiên OBB), cạnh ngắn h_i (px quy về 1080p) và khoảng cách tâm d_i (chuẩn hoá theo W).

**(1) Legibility gate**, nhị phân và không dùng confidence trong giá trị:

```
L_i = 1[ h_i ≥ h_min ] · 1[ i ∉ overlay/replay mask ] · 1[ det_conf_i ≥ τ_det ]
```

`τ_det` chỉ để quyết định có tồn tại detection hay không, không nhân vào giá trị.

**(2) Prominence, bão hoà tại một logo tham chiếu "rõ hoàn toàn":**

```
s_i = min(1, sqrt(A_i / A_ref))
p_i = 1 − w_pos · (1 − exp(−d_i² / σ²)),   σ = 0.3   → p ∈ [1−w_pos, 1]
```

**(3) Share of voice**, tính trên mọi logo thương mại phát hiện được trong frame (sponsor Bradford, logo đối thủ, board, graphic khi có detector):

```
SOV_b(t) = Σ_{i∈I_b(t)} A_i / Σ_{j∈frame} A_j
```

**(4) Quality theo brand–frame**, lấy max chứ không cộng các instance (sửa W5):

```
q_b(t) = max_{i∈I_b(t)} [ L_i · s_i · p_i ] · SOV_b(t)^γ          ∈ [0,1]
```

**(5) Exposure audit**, không có tiền:

```
E_b^raw = Δt · |{t : ∃ i∈I_b(t), L_i = 1}|        (giây brand có mặt, legible)
E_b^adj = Δt · Σ_t q_b(t)                          (giây quality-adjusted)
```

Không còn duration weight. Thay vào đó có tuỳ chọn sensitivity "dwell gate" ≥ 1 s. Phải tính trên track đã được làm mượt (tracking trong stage 2) để không phụ thuộc fps.

**(6) Hiệu chỉnh sai số pipeline**, ước lượng từ audit 300 detection/report (team-filter design v3, mục 7):

```
Ê_b = E_b · π̂ / ρ̂        (π̂ precision, ρ̂ recall của detector×team filter, có phân phối Beta)
```

**(7) 30-second-equivalent impacts**, đơn vị trung tâm, không có tiền:

```
EI_{b,c}^adj = Σ_t q_b(t) · Δt · Aud_c(t) / 30         [impacts 30 s]
EI_{b,c}^gross = cùng công thức với q ≡ 1
```

- **Live linear** (Sky/BBC): Aud_c(t) = BARB average audience của chương trình (hằng số theo trận). Khi có minute-by-minute thì dùng theo phút.
- **Live stream** (Sky Sports+/SL+/247.tv): Aud = concurrent streams × co-viewing k (k ∈ [1,0; 1,5], giả định).
- **Replay/highlight trên kênh sở hữu:** Aud_c(t) = views × audienceWatchRatio(t/T) từ YouTube Analytics API. Mỗi logo được nhân với số người *thực sự đang xem* tại giây đó, nên không cần multiplier highlight.
- **Highlight trên kênh không sở hữu:** views công khai × r̄, với r̄ ~ U(0,3; 0,7) (giả định, ghi rõ).
- **Social clip:** chạy CV trên chính clip (thường là bản crop dọc, nên q khác bản broadcast), Aud = impressions hoặc views của post (owned analytics). Fallback cho kênh không sở hữu: CPE × engagements × q̄ (Blinkfire), báo cáo riêng, gắn nhãn độ tin cậy thấp.

**(8) Tiền:**

```
MVI_{b,c} = EI_{b,c} / 1000 × CPT_c          (£; CPT_c là giá 1000 impacts 30 s của kênh c)
MVI_b     = Σ_c MVI_{b,c}                    (cộng theo kênh, không có hệ số chéo)
```

Dạng này tương đương `Ê/30 × R₃₀` (report Layer 3), nên **đơn vị được kiểm bằng unit test**: 30 s, q=1, Aud=1.000, CPT=£10 thì MVI phải bằng đúng £10.

**(9) Attendance**, báo cáo riêng, không quy ra tiền:

```
OTS_b^onsite = attendance × (thời lượng logo trên sân ≈ 80 phút) → chỉ báo "attendee-minutes"
```

Tiền chỉ được tính nếu club có giá in-stadium thật (ví dụ giá board LED).

**(10) Không có:** placement multiplier, highlight bonus, exclusivity uplift, prime-time, familiarity bonus, "minimum spot floor".

### 4.3 Brand familiarity (Coca-Cola vs Pepsi): có nên điều chỉnh không, và cách làm

- **Không nhân familiarity vào MVI.** MVI là *chi phí* của lượng hiển thị tương đương, và một spot 30 s có giá như nhau dù thương hiệu nổi tiếng hay không. Familiarity làm thay đổi *hiệu quả*, không thay đổi chi phí.
- Bằng chứng cũng cảnh báo thêm: familiarity và prominence thổi phồng recognition qua việc đoán. Johar & Pham 1999 cho thấy điều này; foil recognition lên tới 23% (Carrillat 2015). Meta-analysis Kim 2015 thấy hiệu ứng mạnh hơn với brand thật. Một "bonus familiarity" vì vậy sẽ thưởng cho sai số đo.
- **Nơi familiarity được vào mô hình một cách hợp lý: ngưỡng nhận biết** (perceptual legibility). Brand quen được nhận ra ở kích thước nhỏ hơn và trong thời gian ngắn hơn. Đề xuất `h_min,b` theo brand, ước lượng bằng một thí nghiệm nhỏ (§5.3): cho người xem crop logo ở các mức thu nhỏ dần, tìm kích thước đạt 50% nhận đúng. Đây là gate có đo đạc, áp dụng như nhau cho mọi brand, không phải hệ số tuỳ ý. Với sponsor Bradford (phần lớn là SME địa phương: Top Notch, KLG, MNA), dự kiến `h_min,b` cao hơn mặc định.
- Trong survey (§5.4), familiarity là **covariate** (hỏi trước mùa hoặc ở một block riêng). Sau đó báo cáo "recognition uplift sau khi trừ baseline và foil".

### 4.4 Bảng tham số

| Tham số | Giá trị trung tâm | Phân phối MC | Nguồn / căn cứ | Trạng thái |
|---|---|---|---|---|
| Spot chuẩn | 30 s | cố định | Thinkbox TLF 30 s = 1,00 | Có nguồn [IND] |
| A_ref (logo "rõ hoàn toàn") | 1,0% khung | {0,5; 0,75; 1; 1,5; 2}% | Giả định. p50 area GT = 0,17%, p90 = 0,43% (đo) | **Hiệu chỉnh bằng pairwise (§5.3)** |
| w_pos | 0,25 | {0; 0,25; 0,5} | Chỉ có chiều hướng (YouGov "central > corners"; Boronczyk 2022 ngược với tâm hình học) | Giả định, có giới hạn |
| γ (độ mạnh SOV) | 0,5 | {0; 0,5; 1} | Chiều hướng (Cornwell 2000; Breuer & Rumpf 2011). Không có dose–response | Giả định |
| h_min | 18 px @1080p | {12, 18, 24} | Giả định. Đo GT: p10 cạnh ngắn = 19,9 px | Hiệu chỉnh (§5.3) |
| ρ̂ recall pipeline | 0,75 | U(0,6; 0,9) → Beta từ audit | Team filter giữ 66,6% (đo). Recall của detector chưa đo trên full match | Đo từ audit |
| π̂ precision | 0,97 | Beta từ audit | 0,25% off-kit (đo). FP kiểu Top Notch/scoreboard (đo) | Đo từ audit |
| Aud Sky exclusive | 140k | lognormal, P95/P50 = 2 | **Giả định có giới hạn**: dưới đỉnh kỷ lục 340k, dưới BBC avg 270–334k. Chưa có trung bình Sky công khai | Thay bằng BARB top-15 nếu trận lọt bảng |
| Aud Sky Sports+/SL+ | 15k | lognormal, ×3 | Giả định thuần tuý | **Xin Sky/RL Commercial** |
| Aud 247.tv 2025 | 2k | lognormal, ×2,5 | Giả định. Attendance 2025 khoảng 3,4–3,7k làm thang tham chiếu | **Club có số thật** |
| Aud YouTube | views × audienceWatchRatio(t) | dữ liệu | YouTube Analytics API | Đo |
| CPT TV (£/1000 impacts 30 s) | £12 | tam giác(6; 12; 25) | Thinkbox/MediaCat £7,3–8 trung bình tất cả TV. Thể thao premium thì cao hơn (Thinkbox: "live sport" làm tăng giá). Cận trên là giả định | Thay bằng giá Sky Media nếu có |
| CPM YouTube UK | £6 | tam giác(2; 6; 12) | Blog 2025–26 [IND, thấp]. **Ưu tiên Google Ads Reach Planner** | Thay bằng tool |
| CPM Meta UK | £6 | tam giác(3,5; 6; 8,5) | Statista 2024 ($4,35–9,82) | [IND] |
| co-viewing k (stream) | 1,2 | U(1,0; 1,5) | Giả định | — |

Mọi tham số được lưu trong `valuation/params_2026-11.yaml`, có `source_url`, `retrieved` và `status ∈ {measured, sourced, assumption}`. File này được hash vào report.

### 4.5 Báo cáo cho câu lạc bộ: 3 sheet

Theo memory của dự án: workbook 10 sheet đã bị từ chối, 3 sheet được chấp nhận.

1. **Exposure audit (không có tiền):** theo sponsor gồm `E_raw` (s), `E_adj` (s), số lần xuất hiện, area mean/max, SOV mean, vị trí trên kit (18 slot). Kèm chỉ số pipeline: precision/recall audit, và độ phủ của video (phút đã phân tích / phút phát sóng).
2. **Impacts & MVI:** theo sponsor × kênh gồm `EI_gross`, `EI_adj`, **MVI adjusted P50 và [P5–P95]**. Cột gross đặt cạnh để đối chiếu. Tiêu đề sheet: *"Media Value Index — cost of equivalent advertising exposure; not ROI, not sponsorship value"*.
3. **Assumptions:** bảng tham số §4.4 cùng nguồn, ngày, trạng thái, và tornado chart top-4 driver.

Dashboard cần sửa theo: bỏ "EMV / Second", đổi sang £ GBP, hiển thị dải thay cho một số duy nhất, ô audience bắt buộc chọn nguồn (BARB / club / giả định), và một badge "assumption" khi audience không có nguồn.

### 4.6 Kết quả mô phỏng trên dữ liệu thật

Chạy bằng `scratchpad/emv/mc.py`:
- q được ước lượng trên 1.574 logo GT Castleford (có box thật), lấy max theo brand–frame.
- Exposure lấy từ union giây theo brand của Full Match (`baf066216539`, 1.232,5 s).
- 20.000 mẫu.

**q trung bình theo brand–frame:**

| Cấu hình | q̄ |
|---|---|
| Trung tâm (A_ref = 1%, w_pos = 0,3, γ = 0,5, h_min = 18) | 0,237 |
| A_ref = 0,5% | 0,315 |
| A_ref = 2% | 0,170 |
| γ = 0 (không có SOV) | 0,398 |
| γ = 1 | 0,165 |
| Toàn lưới | 0,107–0,631 |
| VQS hiện tại, để so sánh | 0,014 |

q̄ trung tâm ≈ 0,24 nằm gần mức 22% của Relo. Đây là **cross-check, không phải validation**: Relo chỉ công bố một ví dụ duy nhất.

**MVI toàn trận** (17 sponsor, £):

| Kịch bản kênh | Gross P5 / P50 / P95 | Adjusted P5 / P50 / P95 | KLG adjusted P50 |
|---|---|---|---|
| Sky exclusive linear | 44.925 / 107.186 / 250.410 | **8.779 / 26.661 / 82.073** | 8.664 |
| Sky Sports+ / SL+ | 3.353 / 11.414 / 38.171 | 681 / 2.822 / 11.595 | 917 |
| Stream câu lạc bộ (2025) | 533 / 1.522 / 4.321 | 107 / 381 / 1.363 | 124 |

Hiện tại hệ thống báo $56.374 (v2) hoặc $1.691.184 (main) cho cùng trận.

**Tornado** (Sky exclusive, các tham số khác giữ ở mức trung tâm = £22.365):

| Tham số | Khoảng | MVI |
|---|---|---|
| q (lưới) | 0,107–0,631 | £9.821–£58.076 |
| audience | P10–P90 | £13.033–£38.379 |
| CPT | £7,5–£20 | £13.978–£37.275 |
| ρ | 0,63–0,87 | £26.625–£19.280 |

Hai việc rẻ nhất để thu hẹp dải là **hiệu chỉnh q bằng đánh giá của người** và **lấy audience thật**, chứ không phải thêm thuật toán.

Lưu ý: giây exposure ở đây đã bị floor 0,02 cắt bớt (finding "94% detection bị bỏ"), nên cả dải là **cận dưới**. Sau khi bỏ floor (stage 6), E_raw sẽ tăng.

**Sanity theo mùa** (minh hoạ, giả sử 4 trận linear và 23 trận Sky Sports+): 4 × £26,7k + 23 × £2,8k ≈ **£172k** adjusted cho toàn bộ 17 sponsor áo. Con số này dưới phí title sponsor Betfred của cả league (khoảng £850–900k/năm theo báo chí), dưới doanh thu club (£2,13M), và dưới giá trị quyền phát (khoảng £120k/trận × 27). Đây là thứ tự độ lớn có thể bảo vệ được. Bản main hiện tại cho **khoảng $45,7M/mùa**.

### 4.7 Lựa chọn, phương án dự phòng, chi phí

- **Vì sao chọn mô hình này:** giữ cấu trúc ngành (spot-equivalence rồi discount), nhưng mọi thành phần đều công khai, ≤ 1, có đơn vị kiểm được và có dải bất định. Nó trả lời trực tiếp concern #2 (club không tin công thức) và #3 (khớp cảm nhận của người, nhờ hiệu chỉnh bằng pairwise và survey).
- **Phương án dự phòng:** nếu không lấy được audience thật, báo cáo **chỉ đến lớp (7) EI tính theo "mỗi 1.000 khán giả"** (impacts / 1.000 viewers), để club tự nhân với số của mình. Nếu việc hiệu chỉnh q thất bại (Spearman < 0,4), dùng `E_raw` cùng một discount phẳng có dải [10%; 40%], trích Relo 22% và YouGov 40% như ví dụ minh hoạ, gắn nhãn assumption.
- **Compute:** CPU thuần. SOV và union chạy trên detection đã có. MC 20k mẫu < 2 s. Sobol (SALib, MIT licence) 2^12 mẫu < 1 phút. Không thêm tải cho MPS.
- **Effort:** 12–16 ngày công (§6).
- **Rủi ro:**
  - (a) SOV bị chệch lên vì detector closed-set không thấy board/đối thủ. Giảm nhẹ: dùng open-vocab detector (stage 2) hoặc ghi rõ "SOV within detected sponsors".
  - (b) Club không chia sẻ được số stream hoặc phí, khi đó chỉ báo được dải rộng.
  - (c) Survey có tỷ lệ phản hồi thấp.
  - (d) Hiệu chỉnh q trên chính các trận M01–M08 bị leakage, nên phải dùng trận ngoài tập train (theo memory: client verification clip).

---

## 5. Kiểm chứng

### 5.1 Đơn vị và hồi quy (ngày 1)

- `test_mvi_unit`: 30 s, q = 1, Aud = 1.000, CPT = £10 phải cho MVI = £10,00. Thay test `test_emv_formula` (`test_pricing.py:15-21`).
- `test_no_instance_double_count`: 13 instance cùng brand trong 1 frame phải cho E_raw = Δt.
- `test_q_bounded`: mọi q ∈ [0, 1]; không có multiplier nào > 1 trong `params.yaml` (lint).
- Golden test: Full Match tái tạo đúng các số trong §4.6 với seed cố định.

### 5.2 Sanity anchors (ngưỡng cảnh báo tự động)

| Kiểm tra | Ngưỡng báo động | Nguồn |
|---|---|---|
| Σ MVI adjusted / trận ÷ giá trị quyền phát / trận (khoảng £120k) | > 0,5 | Sportcal: Sky £20–21,5M/năm |
| Σ MVI adjusted / trận ÷ giá trị inventory quảng cáo của chính trận đó (số spot nghỉ × R₃₀) | > 1 | Tự tính được: khoảng 12 phút quảng cáo ≈ 24 spot |
| Σ MVI mùa, mọi sponsor áo ÷ phí title sponsor league | > 1 | Betfred khoảng £0,85–0,9M/năm [IND] |
| Σ MVI mùa ÷ doanh thu club | > 0,5 | £2,131M (FY 11/2023) |
| MVI sponsor ÷ phí thực của sponsor (club cung cấp, nội bộ) | chỉ báo cáo nội bộ, không công bố | Club |
| E_raw sponsor ÷ phút phát sóng | > 0,5 với logo ngoài ngực | Kiểm tra vật lý |

### 5.3 Hiệu chỉnh q bằng cảm nhận của người (concern #3)

- **Dữ liệu:**
  - 300 cặp brand–frame (hoặc snippet 2 s) từ **một trận ngoài M01–M08**, phân tầng theo area, vị trí và số brand trong khung.
  - 3 người chấm, câu hỏi "logo nào nổi bật / dễ nhận ra hơn?".
  - Ước tính 300 × 3 × 6 s ≈ 1,5 giờ mỗi người, khoảng 5 giờ tổng.
- **Model:** fit Bradley–Terry cho điểm prominence, rồi tối ưu (A_ref, w_pos, γ) bằng maximum likelihood trên P(i > j) = σ(β·(log q_i − log q_j)).
- **Chấp nhận:**
  - Spearman(q, BT score) ≥ 0,6 trên 30% cặp held-out;
  - inter-rater Kendall W ≥ 0,6;
  - q mới thắng VQS hiện tại (ΔSpearman ≥ 0,1).
- **Ngưỡng legibility theo brand** (§4.3): 17 brand × 6 mức thu nhỏ × 10 người, hiển thị 1 s, ghi có nhận đúng không. Fit logistic để lấy h_min,b ở mức 50%. Khoảng 20 phút mỗi người.

### 5.4 Thiết kế survey recall/recognition

- **Mẫu:** khán giả của một trận cụ thể, tuyển qua newsletter/social của club trong 24–72 giờ sau trận, có prize draw. Chia hai cell: **xem TV/stream** và **có mặt tại sân** (Carrillat: phải tách). Mục tiêu n ≥ 200 người xem, lặp lại 3–4 trận để có khoảng 60 điểm brand × trận.
- **Wave baseline trước khi xem** (hoặc block familiarity tách riêng): "Trước trận này bạn đã biết công ty X chưa?", hỏi cho 17 sponsor và 8 foil.
- **Instrument:**
  1. Unaided: "Bạn nhớ công ty nào trên áo Bradford?"
  2. Aided: danh sách 17 sponsor thật + **8 foil**, gồm: SME địa phương cùng ngành (roofing, cladding, workwear), sponsor của đối thủ, sponsor league (Betfred), và một brand quốc gia cùng ngành với Aon. Thang 4 mức (chắc chắn có … chắc chắn không).
  3. Hỏi thời lượng đã xem, thiết bị (TV/điện thoại), số trận đã đến sân trong mùa.
- **Chấm điểm:** hit rate H_b; false-alarm FA từ foil cùng ngành. Tính `d' = z(H) − z(FA)` và `Pr = H − FA` (signal detection).
- **Phân tích:**

  ```
  recog_{r,b} ~ log1p(EI_adj_{b,match} × watched_frac_r) + familiarity_{r,b} + device_r + (1|r) + (1|b)
  ```

  So sánh ΔAIC giữa EI_adj và EI_raw để biết q có giải thích recognition tốt hơn giây thô không. Benchmark rugby league: recall 4,83%, recognition 10% (Pope & Voges 1997, trích qua Carrillat). Dự kiến hiệu ứng nhỏ, nên cần gộp nhiều trận.
- **Chấp nhận:** hệ số EI_adj > 0 với p < 0,05 sau khi gộp các trận. Nếu không đạt, báo cáo trung thực rằng "exposure không dự báo recognition" và MVI chỉ còn là chỉ số chi phí.
- **Đạo đức/GDPR:** cần ethics approval của University of Bradford trước wave đầu tiên. Thời gian chờ 2–4 tuần, phải nộp sớm.

---

## 6. Lộ trình (3 tháng)

| Tuần | Việc | Phụ thuộc | Ngày công |
|---|---|---|---|
| 1 | **Hotfix:** cherry-pick `/30` từ `cb4e5bd` vào `main`; đổi `test_pricing.py`; đổi nhãn sang GBP; bỏ mặc định 2,4M (bắt buộc nhập và chọn nguồn); ghi `emvModelVersion` vào mọi result. Cập nhật docs/05 và LOGOS doc. Đánh dấu notebook pricing là deprecated | — | 1 |
| 1 | Nộp ethics application cho survey | — | 0,5 |
| 2 | `backend/app/pipeline/valuation.py` mới: `ValuationParams` (pydantic, load YAML) và các hàm thuần (1)–(8). `exposure.py` thêm union theo brand–frame, max-q và SOV. Giữ `legacy_emv` song song để so sánh | Stage 6 (bỏ floor/min_seg) | 3 |
| 2–3 | Module MC + Sobol (SALib), output `{gross, adj: {p5,p50,p95}, tornado, params_hash}` trong `aggregate.py` | — | 2 |
| 3 | Tái định giá các analysis cũ từ `facts_json` (`orchestrator.py:153-166` đã lưu `size`, `pos`, `clarity` theo detection: area = size²) mà không cần chạy lại detection. Thêm brand/frame để tính SOV | — | 1 |
| 3–4 | Thu audience: BARB top-15 cho các trận linear của Bradford 2026; xin club số 247.tv, SL+ và YouTube Analytics (OAuth chủ kênh); Google Ads Reach Planner cho CPM | Club | 2 (chủ yếu là chờ) |
| 4 | Kênh replay: connector YouTube Analytics (`audienceWatchRatio`) → Aud(t) | OAuth club | 1,5 |
| 5–6 | Label pairwise (§5.3), fit Bradley–Terry, hiệu chỉnh A_ref, w_pos, γ, h_min | Clip ngoài M01–M08; stage 3 (OBB area nếu có) | 2 + 5 h label |
| 6 | UI: 3-sheet export, dải P5–P95, badge assumption, bỏ "EMV/Second" | — | 1,5 |
| 7–10 | Survey 3–4 trận (sau khi có ethics), phân tích mixed model | Ethics | 2 |
| 11–12 | Viết chương dissertation: so sánh legacy, v2 và MVI; sanity anchors; giới hạn | Tất cả | 1 |

**Phụ thuộc vào các stage khác:**
- Stage 6 (exposure: bỏ floor theo VQS) và tracking ổn định thì E_raw mới không phụ thuộc fps.
- Team filter v3 (overlay mask, audit 300 detection) cung cấp L_i và π̂/ρ̂.
- Detector open-vocab/board giúp SOV không bị chệch.
- OBB (stage 3) giúp A_i chính xác hơn. Theo ExposureEngine, HBB có thể phóng đại diện tích tới khoảng 2,5×.

---

## 7. Tài liệu tham khảo

Các nguồn học thuật cốt lõi (Carrillat 2015, Breuer & Rumpf, Boronczyk 2018/2022, Johar & Pham 1999, Kim 2015, Cornwell 2000, Olson & Thjømøe, Barcelona Principles, ANA/MASB 2018, patent GumGum/Relo) đã có đầy đủ trong `bradford_bulls_research/notes/deep-research-md/Sports sponsorship valuation methods.md`, nên không lặp lại ở đây. Dưới đây chỉ liệt kê các nguồn **mới** dùng trong tài liệu này.

**Peer-reviewed / preprint**
- [PRE] Hosseini, A. et al. (2024). *Brand Visibility in Packaging: A Deep Learning Approach for Logo Detection, Saliency-Map Prediction, and Logo Placement Analysis.* arXiv:2403.02336. https://arxiv.org/abs/2403.02336 (không có code công khai)
- [PR] Boronczyk, Rumpf & Breuer (2022). Game play and the effectiveness of sponsor signage. IJSMS 23(5). https://emerald.com/insight/content/doi/10.1108/IJSMS-03-2021-0063
- [PR/không rõ venue] *Beyond a simple yes or no: using signal detection theory to measure sponsorship identification accuracy.* https://www.researchgate.net/publication/389084623 (chỉ đọc qua literature review, chưa xác minh venue)

**Standards / industry bodies, giá TV UK**
- [IND/SB] Thinkbox, "Cost of TV advertising" (cập nhật 28/07/2026). https://www.thinkbox.tv/getting-on-tv/tv-advertising-basics/cost-of-tv-advertising
- [IND/SB] Thinkbox, "TV advertising time lengths". https://www.thinkbox.tv/how-to-use-tv/spots/tv-advertising-time-lengths (giá trị TLF lấy qua search summary, **chưa xác minh trên bảng gốc**)
- [IND/SB] Thinkbox, "Inflation in context". https://www.thinkbox.tv/research/nickable-charts/trends-in-tv/inflation-in-context (khoảng £8/1000, qua search summary)
- [SB] CMA (04/10/2022). ITV advertising time-length factors, final decision. https://assets.publishing.service.gov.uk/media/633bf9618fa8f5410feff3fe/ITV_final_decision_.pdf
- [IND] MediaCat UK, "11 things I learned from Thinkbox's TV Masters" (£7,32/1000). https://mediacat.uk/?p=42665
- [SB] BARB, Four screen viewing / weekly top programmes. https://www.barb.co.uk/?p=20215 ; https://www.barb.co.uk/viewing-data/most-viewed-programmes/
- [V] Sky Media Sports Marketplace (03/2025; nâng cấp 08/2025). https://skymedia.co.uk/smp ; https://www.advanced-television.com/2025/08/05/sky-media-upgrades-sports-marketplace/

**Digital CPM / analytics**
- [V] YouTube Analytics API, metrics (`audienceWatchRatio`, `averageViewDuration`). https://developers.google.com/youtube/analytics/metrics
- [IND] Statista, Facebook & Instagram CPM UK, 05–07/2024. https://statista.com/statistics/1114986/facebook-cost-per-mille-uk
- [IND] eMarketer, US social ad CPMs forecast 2025. https://www.emarketer.com/content/us-social-ad-cpms-forecast-2025
- [IND, chất lượng thấp] Blog về YouTube CPM UK: Revix 2025, Edge Digital, TubeAnalytics, DIW 08/2025 (link trong `bradford_bulls_research/notes/deep-research/.../social_digital_rugby_uk.md` §2)

**Audience và thị trường rugby league**
- [IND] TotalRL, viewing figures trận Las Vegas (đỉnh Sky 340k; vòng 3 > 1M; 18,2M impressions). https://www.totalrl.com/?p=2904219
- [IND] Love Rugby League, BBC Wakefield v Leigh: avg 270k, peak 382k; Leeds v Wakefield 334k/418k (06/2025, nguồn X @RugbyLeagueonTV). https://www.loverugbyleague.com/post/bbc-viewing-figures-for-latest-super-league-contest-disclosed
- [OFFICIAL] RL Commercial via Leeds Rhinos, cuối mùa 2025 (+52% broadcast averages Sky+BBC; 1,62M khán giả). https://www.therhinos.co.uk/article/22455/
- [OFFICIAL] Super League digital, 14 vòng đầu 2025 (201M video views, 5,5M engagements). https://www.therhinos.co.uk/article/23517/
- [OFFICIAL] SuperLeague+ 2025 Round Pass £12,99. https://sl-aws.rugby-league.com/article/4825/superleague+-is-back-for-2025-with-a-new-round-pass
- [IND] RugbyLeagueOnTV, contracts 2026 (Sky 2 trận linear/vòng, còn lại Sky Sports+; BBC 10 + 5 iPlayer). https://www.rugbyleagueontv.com/contracts
- [IND] Love Rugby League, xếp hạng số lần được chọn phát sóng 2026 (Bradford 2 Sky, 2 BBC ở vòng 1–15). https://www.loverugbyleague.com/post/ranking-each-super-league-club-by-2026-broadcast-selections-november-2025
- [IND] Rugby League Project, Bradford 2025 avg 3.355. https://www.rugbyleagueproject.org/competitions/2905/bradford-bulls/summary.html ; SARL 3.696: https://www.seriousaboutrl.com/rugby-league-news-where-every-super-league-team-ranked-for-2025-attendance-with-worrying-lows-and-huge-highs-111152/
- [OFFICIAL] Bradford Bulls, accounts đến 11/2023 (turnover £2,131M). https://www.bradfordbulls.co.uk/article/2729/bulls-file-accounts-up-to-nov-2023
- [OFFICIAL] Bradford Bulls, 2025 stream qua 247.tv. https://www.bradfordbulls.co.uk/article/3222/bulls-vs-halifax-to-be-streamed
- [IND] Wikipedia, English rugby league sponsorship (Betfred khoảng £850–900k/năm, theo ước tính báo chí). https://en.wikipedia.org/wiki/English_rugby_league_sponsorship
- [IND] Sportcal, giá trị quyền phát Sky 2024–26. https://www.sportcal.com/analyst-comment/rugby-codes-tackling-the-fall-in-media-rights-value/

**Code / tool**
- [CODE] SALib, sensitivity analysis (MIT licence). https://github.com/SALib/SALib
- [V] Google Ads Reach Planner; Meta Reach & Frequency (forecast CPM, cần tài khoản Ads)

**Artefact đo trong dự án** (không phải trích dẫn ngoài)
- `bradford_bulls_data/backend/app.db`, analyses `baf066216539` (Full Match), `1e25d6071d51` (M06 highlight), `69159b46ffc7` (M01)
- `bradford_bulls_deliverables/artifacts/team_filter_eval/data/clip{A,C,D,E}_obs.json` (1.574 logo GT)
- Script: `/private/tmp/claude-501/-Users-hoamai-Bradford-bradford-bulls-v2-copy-v3/37dfaba5-b52e-4cd0-aa2e-a4243fffc364/scratchpad/emv/{fm.py, clutter.py, mc.py}`

---

## 8. Đã làm và đo lại (2026-11-28)

Nhánh `feat/temporal-timeline`. Không có script đo riêng; số kiểm bằng code và DB (chỉ đọc).

### 8.1 Trạng thái từng điểm yếu

| # | Trạng thái | Ở đâu |
|---|---|---|
| W1 Per-second (×30) | **Đã sửa từ trước** trong code (`REFERENCE_SPOT_SECONDS = 30`, `time-normalised-v2`). DB lưu `totalEmvUsd` = 56 353,85 cho trận "Full Match" (`baf066216539`, Q chưa làm tròn ≈ 32,02), không phải 1 691 184. `docs/05` sửa công thức (§8.2) | — |
| W2 Audience 2,4 triệu mặc định | **Xong** (người dùng duyệt, §8.2) | 08b P3 |
| W3 Highlight ×1,4 | **Xong:** 1,0 (người dùng duyệt) | 08b P3 |
| W4 VQS làm discount | Chưa đổi; quyết cùng doc 06/07 khi có nhãn người | 07b X1 |
| W5 Đếm trùng instance | **Xong** qua doc 01 (mỗi brand một lần mỗi frame) | — |
| W6 Duration weight | Chưa đổi | 07b X1 |
| W7 Clutter / SOV | Chưa làm | 07b X5 |
| W8 Không có khoảng bất định | Chưa làm (cần khoảng giá trị có nguồn cho audience, CPT) | 08b P1 |
| W9 USD, CPM không nguồn | **Phần lớn xong:** tiền tệ chọn khi upload (`Settings.default_currency` = GBP), lưu trong kết quả, dashboard và cả hai file CSV ghi đúng tiền tệ; analysis cũ gán GBP; CPM bắt buộc nhập trên dashboard. API và CLI vẫn mặc định 22 cho script cũ; chưa có bảng CPT có nguồn | 08b P2 |
| W10 Một audience cho mọi kênh | Chưa làm | 08b P3 |
| W11 Category / prime-time là uplift | Chưa bật (vẫn 1,0); nếu làm phải là discount | 08b P5 |
| W12 Đóng khung "EMV / Second" | **Một phần:** KPI đổi thành "Media value / exposure s", phụ đề "Media equivalency, not a sale price or ROI"; cột "EMV / s" → "Value / s". Tên "EMV" ở các chỗ khác còn | 08b P6 |
| W13 Ba implementation lệch nhau | **Một phần:** `docs/05` đúng công thức. `LOGOS_Exposure_Pricing_Algorithm.md` (research) và notebook pricing cũ chưa sửa | 08b P8 |

### 8.2 Đã làm

- **Docs/05:** công thức EMV có `/ 30` và giải thích vì sao (CPM là giá 1 000 lượt xem một spot 30 s).
- **Số khán giả (W2):**
  - Dashboard bỏ giá trị điền sẵn 2 400 000. Người upload phải nhập số khán giả và **nguồn** (vd. BARB, số của club).
  - Nguồn lưu ở `jobs.audience_source` và `result.metadata.audienceSource`, hiện cạnh số khán giả trên trang trận ("… viewers (nguồn)"; không có thì ghi "source not recorded").
  - API từ chối số khán giả âm (422).
  - CLI `run_match_report.py` có thêm `--audience-source`.
  - **Vì sao tổng quát:** cách này áp cho mọi trận và kênh. Số khán giả không còn mặc định một con số không có nguồn, và báo cáo luôn cho biết số đó lấy từ đâu.
- **Highlight (W3):** `PLACEMENT_MULTIPLIERS` cho highlight = 1,0. Khác biệt giữa highlight và live nằm ở số khán giả nhập riêng. EMV của analysis highlight mới bằng 1/1,4 ≈ 71 % so với cách cũ, với cùng số khán giả.
- **Tiền tệ (W9):**
  - Upload chọn `currency` (mặc định `Settings.default_currency` = GBP; USD, EUR; khác → 422), lưu ở `jobs.currency` và `result.metadata.currency`.
  - Đây là tiền tệ của CPM và của mọi giá trị EMV, kể cả các trường mang tên lịch sử `emvUsd` / `totalEmvUsd` (không đổi tên để khỏi vỡ API).
  - **Analysis cũ = GBP** (người dùng quyết): CPM 22 cũ chưa từng có tiền tệ, và W9 cho thấy USD là nhãn sai cho club UK. Migration đặt `GBP` cho các job cũ; analysis cũ không có `metadata.currency` cũng được đọc là GBP. Số không đổi, chỉ đổi ký hiệu.
  - Dashboard hiện ký hiệu theo từng view; số thuộc một trận dùng tiền tệ của trận đó. Nếu sau này có trận USD/EUR, các view gộp sẽ hiện số kèm "(mixed currencies)"; khi đó các phép cộng và thị phần vẫn cộng lẫn không quy đổi, nên cần bộ lọc tiền tệ (08b P10).
  - CSV: nút Export CSV ghi `EMV (<tiền tệ>)`; `/export.csv` thêm cột `currency` (cột `emv_usd` giữ tên cũ).
- **CPM:** dashboard bỏ giá trị điền sẵn 22, bắt buộc nhập CPM > 0 theo tiền tệ đã chọn; API từ chối CPM ≤ 0. API và CLI vẫn mặc định 22 cho script cũ.
- **Tên KPI (W12):** xem bảng §8.1.
- **Analysis cũ không đổi số.** [ĐO-DA, truy vấn chỉ đọc `select audience_size, placement_type, cpm_base, count(*) from jobs group by …` trên `bradford_bulls_data/backend/app.db`, 2026-11-28]: 49 job; 25 dùng 2 400 000 khán giả, 24 dùng 0 (EMV = 0); 8 là "Highlight Clip" (×1,4: M02–M08, M11); tất cả CPM 22. Các số này vẫn hiện như cũ, ký hiệu £.
- **Kiểm:**
  - `test_pricing` (highlight 1,0);
  - `test_api`: tiền tệ và nguồn khán giả đi vào `metadata`; CSV có cột `currency`; từ chối tiền tệ lạ, khán giả âm, CPM ≤ 0;
  - `test_currency_migration`: `init_db` trên bảng `jobs` kiểu cũ thêm `currency = GBP`, nguồn rỗng;
  - tổng 123 test pass, `tsc` sạch. Dashboard không có test runner, nên `currencyOf` / MIXED chưa có test.

### 8.3 Chưa làm

Danh sách, lý do và điều kiện xong: [08b-valuation-backlog.md](08b-valuation-backlog.md).
