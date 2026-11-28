# 01b. Ingest, sampling, shot — việc chưa làm

> Đi kèm [doc 01](01-ingest-sampling-shots.md). Phần đã làm và số đo nằm ở doc 01 §8 (2026-11-27).
> File này chỉ liệt kê việc **chưa làm**: vì sao chưa làm, cần gì để làm, và đo thế nào thì coi là xong.
> Cập nhật lần cuối: 2026-11-28 (B13–B21 từ hai vòng review độc lập; B22–B25 là phần còn dở khi kết thúc nhánh `feat/ingest-sampling-structure`).

## Tổng quan

| # | Việc | Chặn bởi | Cần gì | Ước lượng | Ưu tiên |
|---|---|---|---|---|---|
| B1 | ~~Bias −4,7 % ở 2 fps do brand vote của tracker~~ | **Xong 2026-11-28:** vote đã tắt sau spot-check (nhãn gốc đúng 22/30, nhãn vote đúng 0/30); tổng giây 5 clip gần như không đổi (+1,7 % trung bình 15 pha [team filter tắt], −0,7 % một lần chạy thật), giây chuyển về đúng brand (doc 03 §8.3) | — | — | — |
| B2 | E1 trên full match 10 phút; thời gian structure pass trên trận 93 phút | Không có video full match trên Mac (tiền đề T1, doc 11) | Đồng bộ 1 trận full match từ máy Windows | 0,5 ngày sau khi có video | Cao |
| B3 | Nhãn cut theo đúng giao thức E2 | Nhãn hiện do một người gán, chỉ trên ứng viên | Người thứ hai gán 5 clip + 30 phút full match | ~1,5 giờ label | Trung bình |
| B4 | C5 phân loại shot (SigLIP + linear probe) | Chưa có nhãn shot | ~300 shot gán nhãn, ≥ 3 trận, ≥ 2 đài | 3 ngày + 2 giờ label | Trung bình |
| B5 | C6 phát hiện replay | Chỉ có 3 replay trong dữ liệu (A, D, E); chưa có chính sách tính replay | Wipe mẫu của từng đài (BullsTV, Sky, SL+); club chốt chính sách §4.3 | 2 ngày + 30 phút/đài | Trung bình |
| B6 | C7 OCR overlay tài trợ ("SPONSORED BY …") | Chưa có tập đánh giá; chưa rõ đây có là dòng doanh thu riêng | 50 overlay gán nhãn (E6); club xác nhận | 2 ngày | Thấp |
| B7 | C3 broadcaster profile / "graphic memory" | Mới có 1 đài (BullsTV) | Bản ghi của ≥ 2 đài khác | 1–2 ngày | Thấp |
| B8 | Tác động của deinterlace lên recall logo | Không có bản ghi 1080i thật | 1 trận Sky/BBC 1080i50 | 0,5 ngày | Thấp |
| B9 | CI cho screen time | Phải thống nhất với CI theo audit người của doc 07 | Quyết định chung với doc 07 | 1 ngày | Thấp |
| B10 | Hiệu chỉnh `f_sharp` theo cảm nhận người (E7) | Chưa có rating người (doc 06) | Bộ rating của doc 06 | 1 ngày | Thấp |
| B11 | C9 một lần decode cho preview / bodyseg / teamdet | Ưu tiên thấp; lợi ích là nhất quán, không phải tốc độ | — | 1–2 ngày | Thấp |
| B12 | Chính sách báo cáo replay / graphic / studio / backdrop | Quyết định thương mại | Họp club | — | Cao (chặn B5, B6, B14) |
| B13 | Watermark nhấp nháy không được tag (clip A) | Ở 2 fps chỉ ~1.5 detection / 26 s, không phân biệt được với logo áo dưới watermark bằng luật "đứng yên ≥ 1 s" | Template watermark theo đài (gộp với B7) hoặc verifier crop (doc 02) | 1 ngày | Thấp |
| B14 | Backdrop tài trợ tĩnh (phỏng vấn, biển ở camera cố định) sẽ bị tag "graphic" | Là exposure tài trợ nhưng không phải áo, cũng không phải đồ hoạ của đài | Chính sách (B12) + lớp `backdrop` riêng | 1 ngày | Trung bình |
| B15 | Mask biến mất quanh replay / quảng cáo dài | Replay hay ad > ~12 s trong cửa sổ 120 s kéo độ ổn định dưới 0.9 | Luật "ổn định khi có mặt", hysteresis, hoặc graphic memory (B7); đo trên full match (B2) | 1–2 ngày | Trung bình |
| B16 | Preview và timeline vẫn dùng `idx/fps` | Analytics dùng PTS; hai thời gian lệch nhau trên file edit list / VFR | Chuyển `annotate.py`, `bodyseg*`, `teamdet_video.py` sang `PtsClock` (gộp với B11) | 1 ngày | Trung bình |
| B17 | Môi trường production | Mới cập nhật `setup_mac.sh`; env `bradford_bulls_logo` và máy Windows chưa có `av`, `transnetv2-pytorch`; chưa đo TransNetV2 trên CPU/CUDA ở Windows | Cài và kiểm tra trên từng máy | 0,5 ngày | Cao |
| B18 | Phân bố trọng số duration đổi khi segment thành cấp brand | EMV 5 clip +7 % dù giây −25 % (doc 01 §8.6) | Thiết kế lại trọng số (doc 07) | — | Cao (doc 07) |
| B19 | Đổi resolution giữa stream làm hỏng graph bwdif | Chưa có file thử | Dựng lại graph khi kích thước frame đổi | 0,5 ngày | Thấp |
| B20 | Chính sách khoảng hở trên bản ghi stream thật | Lỗ chỉ nhận ở MPEG-TS/HLS (upload chưa nhận `.ts`); MP4/MKV remux từ HLS hoặc OBS thì khoảng hở = hình giữ, chặn 5 s | Vài bản ghi SL+ / YouTube / OBS thật; quyết định có nhận `.ts` không | 0,5 ngày | Trung bình |
| B21 | Seed MPS/CUDA bị TransNetV2 đặt lại khi nạp | `torch.manual_seed` cũng seed generator MPS/CUDA; chỉ khôi phục generator CPU | Lưu/khôi phục thêm generator CUDA/MPS (vô hại cho inference) | 0,5 giờ | Thấp |
| B22 | Báo cáo mới và cũ mang cùng `emvModelVersion` | Cách tính giây/EMV đã đổi (giây −25 %, EMV +7 %) nhưng `aggregate.py` vẫn ghi `time-normalised-v2`; tên phiên bản mới nên chốt cùng doc 07 | Đặt tên phiên bản mới, ghi ngày đổi trong báo cáo gửi club | 0,5 giờ | Cao |
| B23 | Nghiệm thu mask graphic (E4) | Mới là pilot: 5 clip × 26 s, 1 đài, 24 crop kiểm bằng mắt bởi một người | Gán nhãn graphic trên full match (cùng B2), ≥ 2 đài (cùng B7) | 1 ngày | Trung bình |
| B24 | Các bản sửa vòng 2 (R1–R5) chưa được review lại | Reviewer kết luận "commit được sau khi sửa", chưa chạy vòng 3 để kiểm chính các bản sửa | Một vòng review ngắn trên diff R1–R5 | 0,5 giờ | Trung bình |
| B25 | `orchestrator.py` 418 dòng, vượt mức ~400 của `CLAUDE.md` | Thêm structure pass, sampling và graphic vào vòng lặp chính; tách file là refactor ngoài phạm vi doc 01 | Tách phần hậu xử lý (dt, structure, graphic, facts) ra module riêng, làm cùng B11/B16 | 0,5 ngày | Thấp |
| B26 | Logo cạnh hoặc dưới đồ hoạ động (caption tên cầu thủ, scorebug lúc mới hiện) vẫn được tag `live` | Mask chỉ bắt vùng đứng yên trong cửa sổ dài; caption hiện vài giây. Thấy ở 2/30 ô kiểm doc 06 §8.2 | Mask theo đài (B7) hoặc phát hiện caption ngắn hạn | 1 ngày | Thấp |

## Chi tiết

### B1. Brand vote của tracker làm con số phụ thuộc fps

- **Hiện trạng [ĐO-DA].** Ở 2 fps, bias −4,0 % (CI 95 % theo clip [−9,4; −1,1]); tắt vote thì 0,0 % (`e1_diag.py`, `e1_v2.py`). **Cập nhật 2026-11-28 (doc 03 §8.3):** helper của các script này map brand đã vote sai cách; với tên class đúng, bias là −4,7 %. Vote offline (cả track) cho −4,3 %. Ở 30 fps vote không đổi giây của brand ≥ 2 s nào; ở 2 fps vote làm WAPE tăng 7,1 % → 11,6 % (doc 03 §8.3), nên số đo ủng hộ **bỏ vote**.
- **Đã thử, không hiệu quả [ĐO-DA]** (`e1_tracker.py`, 2026-11-27): đổi `max_age` từ 3 frame sang 1,0 / 1,5 / 3,0 giây, và IoU 0,2 → 0,1. Bias ở 2 fps vẫn −3,9 % đến −4,8 %.
- **Lý do (sửa 2026-11-28):** giả thuyết cũ ("ở 30 fps vote kéo nhãn đọc sai về brand chính") sai: ở 30 fps vote không đổi giây của brand ≥ 2 s nào. Lý do hợp lý hơn [SL]: ở 2 fps box nhảy xa, IoU 0,2 nối nhầm detection của hai brand vào một track, vote gán một brand cho cả hai và làm mất frame của brand kia. Đổi tham số thời gian không bù được.
- **Vì sao chưa sửa:** bỏ vote làm số giây báo cáo ở 2 fps tăng ~5 % (5 clip, team filter tắt), tức đổi số gửi khách; cần người dùng đồng ý. Nên kiểm nhanh bằng mắt vài chục ca vote đổi brand ở 2 fps trước khi bỏ (bộ nhãn tay hiện có ở `deliverables/artifacts/team_filter_eval/` là nhãn đội, không phải nhãn brand).
- **Cần (cập nhật 2026-11-28, khớp 03b M2):** người dùng đồng ý đổi số + kiểm bằng mắt ~30 ca vote đổi brand ở 2 fps (~30 phút). Bộ ~300 nhãn brand (~2 giờ) giờ chỉ là tuỳ chọn để xác nhận thêm, không còn chặn.
- **Xong khi:** vote tắt ở đường analytics, E1 cho bias 2 fps = 0 theo cách dựng và WAPE ≈ 7 % (doc 03 §8.3), spot-check không thấy vote đang sửa đúng nhiều brand.

### B2. Đo trên trận đầy đủ

- E1 trên 130 s cho wAPE 11 % ở 2 fps. Doc 01 ước tính trên trận 80 phút sẽ còn ~1–2 % nhưng chưa đo.
- TransNetV2 chạy CPU ~150 frame/s, nhanh hơn analytics nhiều lần, nhưng chưa đo trên 93 phút. Nếu structure pass thành nút thắt, hướng xử lý là export ONNX/CoreML. MPS không dùng được (thiếu kernel BatchNorm3d).
- Sai khác theo từng brand trên clip 26 s còn lớn (trung vị 6–19 %); clip quá ngắn nên chưa biết bao nhiêu là nhiễu lấy mẫu.
- **Xong khi:** E1 10 phút có |bias| ≤ 2 %, wAPE ≤ 5 %; structure pass không làm job chậm thêm > 10 %.

### B3. Nhãn cut

- Nhãn hiện có: 13 hard cut + 7 chuyển cảnh dần, một người gán (Claude), chỉ xét ứng viên từ TransNetV2 p > 0,02 và 14 đỉnh frame-diff mỗi clip. Ngưỡng 0,3 được chọn trên chính tập này.
- **Cần:** người thứ hai gán độc lập (không xem nhãn cũ), thêm 30 phút full match Castleford. Chọn ngưỡng trên một nửa, chấm trên nửa còn lại.
- **Xong khi:** F1 hard ≥ 0,95 và recall chuyển cảnh dần ≥ 0,8 trên phần test.

### B4–B6. Phân loại shot, replay, OCR

- Cả ba cần nhãn hoặc mẫu từ người, và B5/B6 còn phụ thuộc chính sách thương mại (B12).
- Dữ liệu hiện có quá ít để làm mà không overfit: 3 replay (A 11,5–18,7 s; D từ 22,6 s; E từ 25,2 s), cùng một kiểu wipe logo Super League, và 2 overlay tài trợ (G 9,0–11,3 s; H từ 10,8 s).
- Thứ tự đề xuất: B12 → B4 (shot class dùng cho cả B5) → B5 → B6.

### B7. Broadcaster profile

- Mask cần cửa sổ 120 s; ~60 s đầu của mỗi video dùng cửa sổ chưa đầy. Profile lưu template scorebug/watermark theo đài để dùng ngay từ đầu trận.
- Chỉ đáng làm khi có ≥ 2 đài, vì phải chứng minh profile của đài này không xoá nhầm logo ở đài khác.

### B8–B11

- **B8:** bwdif giảm combing 4,62 → 1,15 trên file 25i tổng hợp, nhưng chưa biết recall logo thay đổi bao nhiêu trên bản ghi thật.
- **B9:** CI bootstrap theo shot chỉ đo sai số lấy mẫu; doc 07 sẽ có CI theo audit người. Làm một lần, ở doc 07.
- **B10:** `f_sharp` đã được ghi trong facts, chưa vào VQS. Chỉ đưa vào khi Spearman với rating người ≥ 0,5.
- **B11:** preview, bodyseg, teamdet vẫn decode lại video. Không ảnh hưởng số EMV.

### B13–B19 (thêm sau review)

- **B13:** trước review, luật cũ (≥ 3 mẫu) tag được 15 detection watermark ở 30 fps nhưng 0 ở 2 fps; luật mới theo giây cho 0 ở cả hai. Phần lọt vào EMV nhỏ (~0,75 s / 26 s ở clip A).
- **B14, B15:** cả hai chỉ lộ ra trên trận đầy đủ; clip 26 s nằm trọn trong một cửa sổ nên chưa kiểm được.
- **B16:** khác biệt chỉ xuất hiện ở file VFR hoặc có edit list; với file CFR thường gặp thì hai thời gian trùng nhau.
- **B17:** pipeline vẫn chạy khi thiếu TransNetV2 (không có cut, có cảnh báo), nhưng thiếu `av` thì `ingest` lỗi ngay.

### B22–B25 (còn dở khi kết thúc nhánh)

- **B22:** dashboard và người đọc báo cáo không phân biệt được số trước và sau 2026-11-27. Chưa đổi vì tên phiên bản nên đặt một lần cùng thay đổi trọng số của doc 07 (B18).
- **B23:** số E4 (~95 % scorebug, 0 tag nhầm) chỉ đúng trên tập pilot; chưa có nhãn graphic để tính precision/recall.
- **B24:** các bản sửa R1–R5 có test riêng và 84 test pass, nhưng chưa có người thứ hai đọc lại.
- **B25:** không ảnh hưởng kết quả; chỉ là nợ cấu trúc code.
