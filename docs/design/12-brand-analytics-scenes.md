# 12. Brand analytics và scene clips

Ngày: 2026-12-08. Trạng thái: backend xong (module, test, API); dashboard và kiểm trên trận đầy đủ chưa làm.

## 1. Bối cảnh

Buổi họp với khách cuối tháng 12/2026 cần hai thứ mới ngoài số exposure/EMV hiện có:

1. **Số đo theo brand kiểu ExposureEngine** [NGOÀI: [arXiv 2510.04739](https://arxiv.org/html/2510.04739v1) §IV-D]. Họ báo theo brand: thời gian lên hình, số detection, độ phủ màn hình (trung bình khi có mặt, trung bình cả video, tối đa). Dashboard của họ có hai player đồng bộ (mọi box / một brand), timeline top brand, xếp hạng brand, và agent LLM trả lời câu hỏi.
2. **Tự cắt trận dài thành cảnh ngắn** thấy được trận đấu và logo, không phải chỉ cảnh rộng. ExposureEngine không có phần phân loại shot hay cắt cảnh: Highlight Agent của họ chỉ lấy đoạn có exposure vượt ngưỡng, và bài không nói ranh giới đoạn chọn thế nào.

Người dùng chọn (2026-12-08): cảnh 6–20 s và một reel cho mỗi brand; agent hỏi đáp bản đơn giản cho buổi họp.

## 2. Brand analytics (`pipeline/brand_metrics.py`)

Chạy trên detection live đã qua team filter, **không** áp floor visibility: số này mô tả cái gì lên hình, không phải cái gì được định giá. Mọi thời gian là Σ `dt` (khoảng PTS thật mỗi mẫu đại diện), nên không đổi theo fps lấy mẫu (test `test_metrics_do_not_depend_on_sampling_rate`).

| Trường | Định nghĩa |
|---|---|
| `detections` | số box (nhiều cầu thủ mang cùng logo thì đếm nhiều). Là số đếm, **có** phụ thuộc fps. |
| `screenSeconds` | Σ dt các mẫu có ≥ 1 box của brand (= `exposure.screen_seconds`) |
| `coveragePresentPct` / `coverageOverallPct` / `coverageMaxPct` | mỗi mẫu c = min(1, Σ diện tích box của brand / diện tích khung). Trung bình theo thời gian lúc có mặt, trung bình trên cả video, và giá trị lớn nhất. Giống ExposureEngine nhưng tính theo thời gian thay vì theo frame. |
| `sovPct` | phần trăm của tổng screen seconds mọi brand |
| `cleanSeconds` | giây brand lên hình **một mình** |
| `avgOtherBrands` | số brand khác trung bình cùng lúc (clutter) |
| `appearances`, `longestSeconds` | các run có mặt, cùng luật với segment exposure (nối vắng ≤ `SEGMENT_GAP_SECONDS`, ngắt ở cut) |
| `overTime` | screen seconds mỗi `ANALYTICS_BUCKET_SECONDS` |
| `heatmap` | tỉ lệ screen seconds có tâm box lớn nhất rơi vào từng ô lưới `COLS × ROWS` |

**Giới hạn đã biết.** Box của ta thẳng trục (HBB). Logo bị nghiêng thì box lớn hơn logo, nên coverage cao hơn thật. ExposureEngine dùng OBB vì lý do này: tỉ lệ diện tích OBB/HBB xuống tới khoảng 0,40 ở góc 55–60° [NGOÀI, §V-D]. Box chồng nhau của cùng một brand được cộng, như trong bài.

## 3. Scene clips (`pipeline/scenes.py`, `pipeline/clips.py`, `api/routes_scenes.py`)

### 3.1 Cơ chế

Trong shot rộng toàn sân, detector vẫn thấy nhiều logo. Nhưng mỗi logo chỉ vài pixel: có mặt với detector, không đọc được với người xem. Vì vậy cắt theo "có detection" sẽ ra toàn cảnh rộng. Cảnh phải neo vào **shot** mà ở đó một brand **rõ** đủ lâu.

- **Logo rõ:** cạnh ngắn của box ≥ `SCENE_MIN_LOGO_HEIGHT_PCT` (2 %) chiều cao khung, tức 22 px ở 1080p. Trên TV xem từ 2,5 m, cỡ này khoảng 15 arcmin, gần ngưỡng đọc được chữ [SL].
- **Vì sao không dùng diện tích:** logo dài với chữ nhỏ có diện tích lớn mà vẫn không đọc được (test `test_a_long_thin_logo_is_not_clear_however_large_its_area`). Bản đầu dùng diện tích ≥ 0,2 %. Trên clip H (toàn close-up), logo lớn nhất (KLG) chỉ phủ tối đa 0,59 % khung, nên chỉ 1 s được tính là rõ [ĐO-DA, 2026-12-08, chạy `run_match_report.py` vào DB nháp]. Diện tích sai đơn vị cho câu hỏi "đọc được không".
- **Shot neo:** một brand rõ ≥ `SCENE_MIN_LOGO_SECONDS` (1 s) trong shot.
- **Loại shot:** trung vị chiều cao người cao nhất mỗi mẫu, chia cho chiều cao khung. ≥ 0,45 là close-up, ≥ 0,2 là medium, còn lại là wide. Lấy từ person track của team filter (hoặc pose), không cần model mới. Không có dữ liệu người thì loại là `unknown`. Hiện chỉ dùng để hiển thị và thống kê, **không** dùng để chọn cảnh.

### 3.2 Dựng cảnh

1. Duyệt shot theo thời gian (cut từ TransNetV2, `structure.cutTimes`). Gặp shot neo chưa nằm trong cảnh nào thì mở cảnh mới.
2. Nuốt các shot neo kế tiếp, miễn tổng ≤ `SCENE_MAX_SECONDS`.
3. Nới tới `SCENE_MIN_SECONDS`: **lùi trước** (pha bóng dẫn tới close-up là ngữ cảnh người xem cần), rồi tiến, mỗi lần một shot nguyên.
4. Shot láng giềng không vừa nguyên thì cắt bớt: lấy đuôi shot trước, đầu shot sau. Một shot neo dài hơn tối đa thì lấy cửa sổ có nhiều giây logo rõ nhất.
5. Các cảnh không chồng nhau.
6. **Reel của brand:** các cảnh của brand đó, xếp theo giây logo rõ của brand, lấy tới `SCENE_REEL_MAX_SECONDS` (60 s), rồi phát theo thứ tự trận.

### 3.3 File video

Danh sách cảnh tính trong analysis. File chỉ cắt khi có người mở, từ video upload còn giữ, rồi cache ở `clips/<analysis id>/`. Analysis không ai mở thì không tốn gì.

Clip được encode lại (H.264 + AAC), không stream-copy. Copy chỉ bắt đầu được ở keyframe, mà keyframe trong file broadcast thường cách vài giây, nên clip sẽ bắt đầu lẫn vào shot trước. Mọi clip cùng một encoding, nên reel là concat không encode lại. Test tạo nguồn có keyframe 10 s một lần, cắt [3, 7) và kiểm độ dài.

### 3.4 Kiểm tra đã làm [ĐO-DA, 2026-12-08]

- Test cơ chế (tổng hợp, không cần video): shot rộng logo nhỏ không thành cảnh; logo dài mảnh không tính là rõ; shot trước được thêm làm ngữ cảnh, nguyên shot hoặc chỉ phần đuôi; close-up liền nhau gộp tới 20 s; các cảnh không chồng nhau; shot dài lấy cửa sổ tốt nhất; kết quả không đổi giữa 2 fps và 10 fps.
- Clip F, G, H (3 × 26 s) chạy hết pipeline với TransNetV2 và team filter. Clip G có 6 cut và ra một cảnh 7,2–25,17 s gồm 3 shot close-up. Đã xem bằng mắt: cảnh bắt đầu đúng ở cut 7,2 s. Shot trước đó là cầu thủ đối phương sau cột, không có logo Bradford; shot đầu cảnh là Bradford ăn mừng, đọc rõ KLG và MCP.

### 3.5 Chưa kiểm chứng

- **Trận đầy đủ.** Ba clip trên là highlight 26 s, gần như toàn close-up. Chưa biết cảnh rộng chiếm bao nhiêu, ra bao nhiêu cảnh, và reel có đúng là cảnh thấy logo không. Video full match không có trên máy Mac (2026-12-08); cần người dùng cung cấp.
- **Ngưỡng 2 % chiều cao.** Chưa có phân tích độ nhạy. Cần quét 1,5 / 2 / 3 % trên trận đầy đủ và xem bằng mắt khoảng 30 cảnh.
- **Ngưỡng loại shot** (0,45 / 0,2) chưa so với nhãn người.
- **Không có cut** (structure pass tắt hoặc lỗi): cả video là một shot, nên chỉ ra một cảnh 20 s. Khi đó cần cửa sổ trượt thay cho shot, chưa làm.
- **Replay và đồ hoạ:** cảnh có thể là replay. Phân loại replay là việc B5 của doc 01b.

## 4. Việc còn lại

| Việc | Cần |
|---|---|
| Dashboard: bảng metric theo brand, heatmap, exposure theo phút, player theo brand, tab Scenes (thumbnail, phát, tải, reel) | — |
| Agent hỏi đáp đơn giản trên `brandAnalytics` + `scenes` | chọn LLM / API key |
| Chạy trận đầy đủ, quét độ nhạy, xem cảnh bằng mắt | video trận từ người dùng |
| Kiểm chứng pipeline cho buổi họp: spot-check precision/recall có CI (doc 09) | ~2–3 giờ nhãn người |
