# Pipeline review — mục lục, thứ tự ưu tiên và lộ trình 3 tháng

Bộ tài liệu này đánh giá từng công đoạn của LogoLens. Với mỗi công đoạn, nó chỉ ra điểm yếu kèm bằng chứng đo được, khảo sát SOTA, rồi chọn giải pháp phù hợp với dự án: chạy trên Mac MPS, ít thời gian label, broadcast rugby, phải tổng quát hoá sang CLB mới. Mỗi doc tự đứng được. File này nối chúng lại: giải quyết chỗ các doc chồng nhau và xếp việc vào 3 tháng.

> **Lưu ý về con số.** Phần lớn con số trong các doc được đo trong repo (`app.db`, `bradford_bulls_deliverables/artifacts/team_filter_eval/`, clip held-out). Nhiều phép đo dùng chính output của detector làm "chuẩn", nên chúng cho biết **chiều hướng**, chưa phải độ chính xác tuyệt đối. Doc 09 mô tả benchmark có nhãn người để chốt các con số này.

## 1. Các doc

| # | Doc | Điểm yếu lớn nhất (đo được) | Giải pháp chọn | Effort |
|---|---|---|---|---|
| 01 | [Ingest, lấy mẫu, shot/broadcast](01-ingest-sampling-shots.md) | Tổng exposure ở 2 fps lệch +45 % so với 30 fps. Scorebug bị đọc thành Top Notch ở 295/780 frame. Timestamp `idx/fps` sai tới +25 %, và lệch +4,2 % với nguồn 25 fps. | Giữ 2 fps, dùng PTS, đếm presence theo brand. "Structure pass" gồm TransNetV2, mask overlay tĩnh, SigLIP shot-type, replay wipe, Apple Vision OCR. **2026-11-27:** C1–C4, C8 đã làm, review độc lập, đo lại ở §8 (bias 2 fps: +38 % → −4 %; giây báo cáo −25 %, EMV +7 % trên 5 clip). | 12–15 ngày |
| 01b | [Ingest: việc chưa làm](01b-ingest-backlog.md) | Chưa đo trên full match (bias do brand vote đã xử lý 2026-11-28, B1); nhãn cut một người; C5–C7 cần nhãn và chính sách club. | Danh sách B1–B25: lý do chặn, cần gì, điều kiện xong. | — |
| 02 | [Logo detection & tổng quát hoá](02-logo-detection-generalisation.md) | Detector closed-set không có lựa chọn "không phải logo của ta". Dải conf 0,20–0,35 chỉ đúng 9 %, ECE ≈ 0,15. Toàn bộ dữ liệu train là áo home; Floor Tonic có 0 nhãn. | Giữ RF-DETR fine-tune theo CLB, thêm verifier SigLIP với gallery crop broadcast (AUROC 1,00 trên ca scoreboard), calibrate isotonic, onboarding CLB mới bán tự động (~6–8 giờ người). **2026-11-28:** vệ sinh config + truy vết model đã làm; đo lại ngưỡng, giữ 0.20 (trên 5 clip ngắn, 0.35 đổi số báo cáo 0 % có team filter, −1 % không team filter; chưa đo full match), §8. | 25–30 ngày |
| 02b | [Logo detection: việc chưa làm](02b-logo-backlog.md) | Verifier, calibration, vote theo person track, tiling, onboarding cần nhãn, dataset gốc (máy Windows) hoặc doc 04/05. | Danh sách L1–L15: lý do chặn, cần gì, điều kiện xong. | — |
| 03 | [Logo tracking theo thời gian](03-logo-tracking-temporal.md) | 62–79 % track logo chỉ có 1 hit ở 2 fps. Segment bị phân mảnh 2,1×, cộng giây theo track over-count 1,6–2,8×. | HMM 2 trạng thái cho presence mỗi brand. Danh tính instance đi theo track **người**. Re-sample thích ứng ở đoạn mơ hồ. **2026-11-28:** T2, T8 xong và T7 phần lớn xong qua doc 01; timeline không còn vẽ logo graphic (T9); vote brand đã tắt sau đo và spot-check (WAPE 2 fps 11,6 % → 7,1 %; nhãn vote đúng 0/30; tổng giây 5 clip gần như không đổi, giây chuyển về đúng brand) (T10), §8. | 6–8 ngày |
| 03b | [Temporal: việc chưa làm](03b-temporal-backlog.md) | HMM/hysteresis cần calibration + nhãn; logo theo track người chờ doc 04/05. | Danh sách M1–M10 (M2 xong): lý do chặn, cần gì, điều kiện xong. | — |
| 04 | [Team filter & ownership](04-team-filter-ownership.md) | Chỉ giữ 66,6 % logo Bradford, trong khi chỉ 0,25 % logo thật sự nằm ngoài kit. 76 % logo nằm trong close-up. Smallest-bbox mơ hồ ở 27 % ca. | Thiết kế v3: mặc định giữ, cộng mask overlay, brand verifier, ownership bằng mask (giải 88 % ca mơ hồ), probe veto τ cao, watchlist. Audit 300 detection. **2026-11-28:** sửa bug model người dùng chung giữa các video (team filter có thể bị tắt từ job thứ hai); kết quả ghi lý do giữ/bỏ; pose một lần mỗi frame. Lỗi team filter giờ luôn được báo. Đo lại W1 trên 5 clip: giữ `unknown` làm tổng giây 68,5 → 116 s (theo clip +5 % đến +250 %), 79/79 ca bị bỏ đã kiểm đều trên áo Bradford; chưa đổi chính sách: người dùng chờ đo trận áo khách trước (04b T10), §8. | 15–18 ngày |
| 04b | [Team filter: việc chưa làm](04b-team-backlog.md) | Đổi sang mặc định giữ chờ người dùng; audit có nhãn, ownership bằng mask, guard verifier/watchlist, kit khách cần nhãn, video ở máy Windows hoặc doc 07/08. | Danh sách T1a–T12: lý do chặn, cần gì, điều kiện xong. | — |
| 05 | [Body zones / pose](05-body-zones-pose.md) | Slot theo pose chỉ khớp quy định kit 50–60 %, lật trước/sau 19–25 %. AI % theo location bỏ qua brand (`routes_analyses.py:113-133`). | Lấy slot từ bảng brand→slot trong quy định kit. Pose chỉ dùng tách brand ở ≥2 slot và cắm cờ ca vô lý. Tiết kiệm 0,2 s/frame. **2026-11-28:** AI % / Visibility % location giờ tính theo brand (Z1; trên 18 video [ĐO-DA]: Sleeve 3/Bartercard 14,8 → 4,8 %, Top Back/MCP 2,5 → 11,1 %); pose một lần mỗi frame (Z9), §8. | 3–4 ngày |
| 05b | [Body zones: việc chưa làm](05b-zones-backlog.md) | Bảng `kit_slots` và Lawrence / Cedar Court cần club; cờ slot_conflict, audit, β của AI Adjusted cần nhãn hoặc doc 04. | Danh sách K1–K10: lý do chặn, cần gì, điều kiện xong. | — |
| 06 | [Visibility & cảm nhận con người](06-visibility-perception.md) | VQS không có thang (median 0,009), floor 0,02 loại 81 % detection và làm méo thị phần brand. Conf ≠ visibility. Gaussian góc = 0,026, không phải 0,1. OBB viết ngược. | VQS v2 = P(người xem nhận ra logo trong 0,5 s) = L×O×Q, với L là legibility theo góc nhìn, O là tỉ lệ không bị che, Q là độ nét/tương phản. Brand familiarity tách sang lớp định giá, trần ±15 %, mặc định tắt. Hiệu chỉnh bằng nghiên cứu với fan. **2026-11-28:** đo lại trên pipeline hiện tại (5 clip) [ĐO-DA]: floor loại 74 % detection, phần lớn là logo thật nhỏ hoặc mờ; bỏ floor giây 68,5 → 176 s, thị phần giây AON 1,5 → 13,1 %; chưa đổi, quyết cùng doc 07. Sửa mô tả sai trong code và docs, §8. | 18–20 ngày + ethics |
| 06b | [Visibility: việc chưa làm](06b-visibility-backlog.md) | Bỏ floor + tách confidence chờ quyết cùng doc 07; VQS v2 và nghiên cứu với fan cần ethics, app, người tham gia. | Danh sách V1–V11: lý do chặn, cần gì, điều kiện xong. | — |
| 07 | [Exposure aggregation](07-exposure-aggregation.md) | Báo cáo chỉ giữ 24 % brand-seconds detector thấy. Trọng số 0,5/1,0/1,2 thực chất đo độ phân mảnh của tracker. Có 3 định nghĩa "giây" khác nhau. | Presence (doc 03) × chất lượng q ∈ [0,1]. Báo Screen / Clean / Episodes ≥1 s, kèm CI 95 % bằng cluster-bootstrap. **2026-11-28:** thêm Screen seconds (không floor) bên cạnh số cũ, theo lựa chọn của người dùng; đo các phương án thay floor/trọng số (quality +41 % đến +91 % trên 5 clip [ĐO-DA]), chờ nhãn người, §8. | 6–8 ngày |
| 07b | [Exposure: việc chưa làm](07b-exposure-backlog.md) | Định nghĩa giây chính, CI, HMM, clutter cần nhãn người hoặc doc 03/08. | Danh sách X1–X7: lý do chặn, cần gì, điều kiện xong. | — |
| 08 | [Định giá / EMV](08-valuation-emv.md) | ~~**Lỗi ×30 đang chạy trên `main` local.**~~ (đã sửa trong code từ trước, 2026-11-28) Audience mặc định 2,4M không có nguồn. PlacementMultiplier ×1,4. Logo trên nhiều cầu thủ bị đếm lặp (+10,9 %). | Tách 3 lớp: exposure → 30-s-equivalent impacts (q ≤ 1, audience theo kênh) → £ theo CPT có nguồn. Monte Carlo P5/P50/P95, gọi là "Media Value Index", không gọi là ROI. **2026-11-28:** lỗi ×30 đã sửa trong code từ trước (docs/05 sửa theo); người dùng duyệt: bắt buộc nhập audience (kèm nguồn) và CPM; highlight 1,0; chọn tiền tệ (GBP, analysis cũ gán GBP); đổi tên KPI theo giây, §8. | 12–16 ngày |
| 08b | [Định giá: việc chưa làm](08b-valuation-backlog.md) | Monte Carlo, CPT có nguồn, audience theo kênh cần dữ liệu từ club/kênh; quality q chờ doc 06/07. | Danh sách P1–P11: lý do chặn, cần gì, điều kiện xong. | — |
| 09 | [Đánh giá & kiểm chứng](09-evaluation-verification.md) | Chưa từng so exposure seconds hay EMV với người. Các kiểm tra hiện có vòng tròn. Không con số nào có CI. Không có regression test trên video thật. | LL-Bench 3 tầng: golden clips, ảnh đóng băng, 3 trận held-out. Metric L1→L4. Audit 2 phía + PPI cho CI. Kiểm tra leave-one-kit/club-out. **2026-11-29:** golden clips (G, H, `pytest -m golden`), thẻ sức khoẻ mỗi analysis và run manifest; đánh giá so với người còn chờ nhãn, §8. | ~15 ngày + 25–30 h label |
| 09b | [Đánh giá: việc chưa làm](09b-evaluation-backlog.md) | LL-Bench, audit + CI, dedup, model card, drift card cần nhãn người hoặc dataset ở máy Windows. | Danh sách E1–E10: lý do chặn, cần gì, điều kiện xong. | — |
| 10 | [Nền tảng generic / cold start CLB mới](10-generic-cold-start-platform.md) | CLB mới chưa có video thì không chạy được: detector closed-set, team refs và gallery đều cần video. | Localizer class-agnostic đa CLB, matcher tham chiếu × prior kit regulation × OCR, team clustering đặt tên bằng kit + lịch kit RFL, Kit Twin, tự học sau mỗi trận. Football là Sport Pack thứ hai. | 55–70 ngày (+15–20 football). Kế hoạch: [doc 11](11-plan-generic-platform.md). **2026-11-29:** chưa bắt đầu; tiền đề T1 (dữ liệu Windows) chưa, T2 một phần, xem đầu doc 11. |
| 12 | [Brand analytics và scene clips](12-brand-analytics-scenes.md) | Dashboard chỉ có exposure/EMV; không có số đo kiểu ExposureEngine (coverage, SoV, clutter, vị trí). Cắt theo "có detection" ra toàn cảnh rộng, logo vài pixel. | Metric theo brand tính theo Σ dt, không floor. Cảnh 6–20 s dựng từ nguyên shot quanh shot có logo rõ (cạnh ngắn ≥ 2 % chiều cao khung), lùi một shot để lấy ngữ cảnh; reel mỗi brand. Clip cắt khi được mở, cache. **2026-12-08:** backend + API + test xong; dashboard, agent hỏi đáp và kiểm trên trận đầy đủ chưa làm. | ~6–8 ngày |
| 13 | [Registry: League / Club / Fixture Pack](13-registry-packs.md) | Brand→slot của Bradford nằm rải ở seed location, danh sách class và comment; key `lawrence`/`cedar_court` lệch class `chadlaw`/`cch` nên 2 location luôn 0. Không có cách mô tả CLB mới. | Phase 3a doc 11: schema pack có version theo ngày, lookup tập brand ứng viên theo (CLB, kit, slot), validator 30 mã lỗi, API upload zip, pack Super League (RFL 2025) + Bradford. **2026-12-09:** xong 3a.1–3a.4: backend, test, màn onboarding `/registry`, artefact (gallery, màu kit LAB, sheet duyệt) dựng ở nền sau upload. Pack Bradford còn 2 lỗi thiếu/hỏng artwork. | ~5 ngày |
| 14 | [E0: nhận dạng brand day-0 từ file logo](14-e0-day0-matcher.md) | Chưa biết CLB mới chỉ có Club Pack (logo, ảnh kit, brand→slot) thì nhận dạng được bao nhiêu, tức cổng G0 của doc 11. | Matcher B0: SigLIP 2 đóng băng + gallery render kiểu phát sóng (màu kit đã bỏ phông, ám đèn, motion blur, bản một màu) + prior slot **mềm** theo vùng pose + OCR. **2026-12-09 [ĐO-DA]:** ngực/lưng 0,78 (CI theo block 0,61–0,84; n = 181 nhưng chỉ 9 block, 2 clip), macro theo brand 0,52. **G0 quanh 70%, chưa phân định**; chưa bán day-0. Chưa có đội kia/none, nhãn là pseudo-label, chưa đo trên trận đầy đủ (review 02). | ~3 ngày |
| 15 | [Logo giả lập trên kit, bước 1](15-synthetic-kit-logos.md) | Chưa có cách tạo ảnh logo giống lúc in trên áo lên sóng từ Club Pack để thử từng bước mà không cần video. | `app/generic/synth/`: vải thật lấy từ ảnh kit + hình trụ + nếp gấp + ánh sáng của vải + chọn mực in đọc được. **2026-12-09 [ĐO-DA]:** làm tham chiếu cho matcher không train thì không tốt hơn gallery hiện tại (ngực/lưng 0,62 so với 0,78; hiệu ở `open` −0,06, CI chứa 0), xu hướng kém do hub (Fairway hút 179 lỗi; bỏ cỡ 16 px thì hub chuyển sang Cedar Court); không bật. Chưa đo công dụng làm dữ liệu train. | ~1 ngày |
| 16 | [Frame giả: vẽ logo lên cầu thủ trong frame thật](16-synthetic-frames.md) | Logo dán trên mảnh vải tự tạo mang cỡ, góc, nền riêng; logo thật trên áo không nhãn dạy model sai; logo giả nét gấp ~2 lần thật. | Sơn lại thân áo cầu thủ thật (xoá logo thật), in logo Club Pack đúng slot theo pose, che khuất từ mask, cả frame qua H.264; quy ước nhãn có vùng bỏ qua. 65 frame → 590 logo; tương phản/độ nét/bão hoà khớp thật ±20 % theo cỡ [ĐO-DA]. Chưa train, chưa có tập đánh giá. | — |
| 17 | [Commercial insights](17-commercial-insights.md) | Dashboard nói brand lên hình bao lâu, không nói vị trí nào trên kit đáng giá bao nhiêu so với thị trường. | Gộp EMV về vị trí kit theo registry, so tỉ trọng với benchmark của giải (index không cần audience), phí CLB so với median, audience theo vòng/đài/kết quả, chiếu mùa chỉ từ trận đầy đủ. Benchmark là data, không vào git. **2026-12-12:** backend, dashboard, test xong; chưa chạy trận đầy đủ có audience có nguồn; thang tiền chờ hiệu chỉnh doc 08. | ~2 ngày |
| 18 | [Đoạn video có logo](18-logo-segments.md) | Video có box chỉ dựng khoảng 60 giây đầu, nên không xem lại được detection ở phần còn lại của trận. | Chia cả trận theo shot thành đoạn ≤ 20 giây, giữ mọi đoạn có logo, dựng box ở nền sau phân tích và lưu lại. **2026-12-12:** backend, dashboard, test xong; chưa chạy trận đầy đủ. | ~1 ngày |
| 19 | [Bản đồ kit](19-kit-map.md) | CLB muốn số theo từng vị trí ngay trên ảnh kit, bằng phần trăm, với vị trí tự định nghĩa. | Section do người dùng vẽ ở Kit Setup, gắn với slot của registry; tỉ trọng, trung bình, cao nhất, mũi tên so với các trận cùng model hoặc giải. **2026-12-12:** xong; chờ thêm trận đầy đủ để có trung bình thật. | ~1 ngày |
| 20 | [QI valuation](20-qi-valuation.md) | Ngành báo giá trị bằng media value × điểm chất lượng 0–100 %; điểm visibility của dự án không có thang đó. | Phương pháp thứ hai, chọn ở Settings, tính từ facts đã lưu. **2026-12-13:** xong; trọng số là của dự án, **chưa hiệu chỉnh**. | ~0,5 ngày |

**Tổng effort ước tính khoảng 112–134 ngày công, trong khi 3 tháng chỉ có khoảng 60 ngày.** Vì vậy mục 3 chia việc thành phải làm, nên làm và để sau.

## 2. Chỗ các doc chồng nhau — quy ước chung

1. **Nguyên nhân floor 0,02 loại phần lớn detection.** Doc 06 và 07 đo cùng hiện tượng và thống nhất về kết luận. Trên full match, nguyên nhân chính là tích **size × conf**: median ≈ 0,031 × 0,5 ≈ 0,016, đã dưới floor trước khi nhân position. Position chỉ là thủ phạm chính trên clip A. Hướng xử lý là **bỏ floor cứng**, không phải chỉnh Gaussian.
2. **Một định nghĩa duy nhất cho điểm chất lượng q.** Ba doc đề xuất ba công thức gần giống nhau. Quy ước:
   - **Doc 06 sở hữu q cho từng detection**: L×O×Q, không phụ thuộc brand, không có conf.
   - **Doc 07 sở hữu phần gộp theo thời gian**: presence HMM, episodes, share-of-voice/clutter.
   - **Doc 08 chỉ dùng kết quả của 07**: impacts → £. Familiarity và ngữ cảnh (replay/kịch tính) nằm ở doc 08 với trần ±15 %, mặc định tắt.
   - Trong lúc chờ nghiên cứu với fan của doc 06, dùng bản q tạm của doc 07/08: size bão hoà, position nhẹ, legibility gate.
3. **Confidence.** Không nhân conf thô vào bất cứ đâu. Conf đi qua calibration isotonic (doc 02), thành xác suất "đúng brand", rồi làm *emission* cho HMM presence (doc 03). Nó không phải một thừa số của visibility.
4. **Tracking.** Doc 02, 03 và 04 cùng kết luận không track box logo ở 2 fps: logo đi theo track người của BoT-SORT. Vote brand (doc 02) và ownership (doc 04) dùng chung track người này.
5. **Overlay/scorebug mask.** Doc 01 sở hữu phần này. Doc 02 và 04 chỉ tiêu thụ nó. Rủi ro chung: mask có thể xoá logo trên biển LED cố định. Biển LED vốn không tính vào giá trị kit, nhưng nếu sau này muốn báo cáo board thì phải xem lại.
6. **Đổi thang EMV phải làm đồng thời.** Q mới lớn hơn QualityExposure cũ khoảng 20–30× (doc 07). Vì vậy sửa lỗi /30 (doc 08), bỏ floor (06/07) và đổi q phải đi cùng một release, kèm số "trước/sau" trên cùng trận. Nếu làm lẻ từng việc, số EMV sẽ nhảy lung tung trước mặt club.
7. **Kết quả đo mới đính chính hai kết luận trước.** Note cũ "position factor là nguyên nhân floor" chỉ đúng với clip A. Con số "0,25 % logo ngoài kit" vẫn giữ, nhưng chỉ có 4 mẫu âm, nên không được phát biểu là đã đo được leak rate.

## 3. Thứ tự ưu tiên (≈60 ngày công)

### P0 — tuần 1–2: sửa lỗi rẻ, tác động lớn (~8 ngày)
| Việc | Doc | Ghi chú |
|---|---|---|
| Đồng bộ `main` với `origin/main` để lấy lại bản sửa /30 (`cb4e5bd`). Sửa `test_pricing.py` đang assert công thức sai. | 08 | Phải làm trước mọi demo. |
| `TEAM_KEEP_UNKNOWN=true` (default-keep) như bước đầu của v3. | 04 | Recall dự kiến 66,6 % → ~97 %. |
| Bỏ `VISIBILITY_FLOOR` cứng và trọng số 0,5/1,0/1,2; báo Screen seconds theo brand presence. | 06, 07 | Đi cùng release với bản sửa /30 (mục 2.6). |
| ~~Nâng ngưỡng conf từ 0,20 lên ~0,35~~ **Đã quyết 2026-11-28: giữ 0,20** (doc 02 §8.2: đổi ngưỡng gần như không đổi số báo cáo trên 5 clip). Calibrate vẫn mở (02b L4). | 02 | Tập test: dải 0,20–0,35 đúng 9 % (n = 23); kiểm bằng mắt trên clip không lặp lại con số này. |
| Static overlay mask cho scorebug và watermark. | 01 | Loại 355 FP, không xoá logo áo nào. |
| Timestamp theo PTS; duration lấy từ stream. | 01 | |
| Slot = bảng brand→slot; sửa AI % theo location cho đúng brand. | 05 | |
| Dựng 6 golden clips làm regression test. | 09 | ~3 phút mỗi lần đổi code. |
| **Nộp hồ sơ ethics** cho survey/nghiên cứu fan. | 06, 08 | Thời gian chờ 2–4 tuần, nên phải nộp sớm. |

### P1 — tuần 3–6: đo được và giải thích được (~22 ngày)
- **Label benchmark T2.** 3 trận held-out cộng 1 trận dev, lấy cửa sổ 10 s phân tầng theo shot type, ~25 h label. Chọn trận theo doc 04 §5: sân Odsal có biển quảng cáo, đối thủ quần trắng hoặc có sponsor trùng, trọng tài áo đỏ, trận mưa bùn. Phải kiểm tra leakage: doc 02 nghi clip F/G trùng fixture với tập train. (doc 09)
- **Brand verifier** SigLIP + gallery, calibrate isotonic. (doc 02 + 04)
- **HMM presence**, logo đi theo track người, CI bằng bootstrap. (doc 03 + 07)
- **Mô hình định giá 3 lớp + Monte Carlo**, audience/CPT có nguồn; xin số BARB và YouTube Analytics từ club. (doc 08)

### P2 — tuần 7–10: chất lượng và tổng quát hoá (~20 ngày)
- Ownership bằng mask và probe veto τ cao, cùng quy trình click cho mỗi kit đối thủ. (doc 04)
- Nghiên cứu với fan: 4AFC, so sánh cặp, WebGazer; fit L×O×Q để thay q tạm. (doc 06)
- Structure pass: TransNetV2, shot-type, replay. Báo live / replay / graphic tách riêng. (doc 01)
- Chạy thử onboarding CLB mới cho kit away (Floor Tonic) như một bài leave-one-kit-out, ghi lại số giờ người thực tế. (doc 02 + 09)

### P3 — tuần 11–12: chốt số (~10 ngày)
- Chạy full LL-Bench 2 lần (trước và sau) và báo cáo L1→L4 có CI. Dùng Bland–Altman cho exposure seconds. (doc 09)
- Áp quy trình audit 300 + 60 lên một báo cáo trận thật cho club. (doc 09)
- Viết chương kết quả cho dissertation.

### Để sau (ngoài 3 tháng)
- Auto-label bằng SAM3: cần kiểm tra licence trước.
- Mô hình saliency video (UNISAL/TMFI).
- Re-sample thích ứng full.
- Khảo sát recall ~200 người, nếu ethics chậm.
- Thành phần clutter đầy đủ: cần detector biết cả logo không phải của Bradford.

## 4. Dữ liệu và quyết định cần từ club

1. **Video:** ít nhất 3 trận full-match chưa dùng để train. Ưu tiên có 1 trận sân khách, mặc kit away.
2. **Audience:** số BARB/Sky cho các trận Bradford, YouTube/Bulls TV Analytics, CPT hoặc rate card mà sponsor thực trả (doc 08 §3).
3. **Quy định kit:** vị trí từng sponsor trên home/away/third kit, dùng cho bảng brand→slot (doc 05).
4. **Quyết định chính sách:** replay có tính vào giá trị không? Brand familiarity có bật không? Biển LED có báo cáo riêng không?

## 5. Rủi ro mở chung
- Leakage giữa tập train và clip test chưa kiểm chứng được, vì dataset nằm trên máy Windows (doc 02).
- Probe team filter mới chỉ test trong cùng một trận (doc 04).
- Các ngưỡng legibility và clutter là giả định cho đến khi có nghiên cứu với fan (doc 06, 07).
- Không có số audience công khai cho trận Super League thường, nên phần £ phải trình bày như khoảng phụ thuộc giả định (doc 08).
- Licence: YOLOE là AGPL; licence của SAM 3 cần kiểm tra trước khi dùng thương mại (doc 02).

Script đo của các doc nằm trong scratchpad của phiên làm việc. Chúng không nằm trong repo; nếu cần tái lập kết quả thì nên copy vào `scripts/review/`.
