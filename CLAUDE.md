# LogoLens (Bradford Bulls) — quy tắc cho repo source

Repo này **chỉ chứa source**. Đọc thêm `tools/workspace/CLAUDE.md` để biết bố cục
toàn workspace (data / deliverables / research). Khi luật dưới đây xung đột với
thói quen chung, luật này thắng.

## 1. Cái gì để ở đâu

| Loại file | Nơi đặt | Git |
|---|---|---|
| Code production: `backend/app`, `dashboard/`, script train `training/` | repo này | ✓ |
| Script vận hành (CLI mỏng gọi vào `app.*`) | `backend/scripts/` | ✓ |
| Notebook đọc / chạy pipeline từng bước (chứa nguyên văn code `app/`, không commit output) | `notebooks/` | ✓ |
| Cấu hình CLB/giải: kit, logo, YAML slot/sponsor | `registry/<league>/clubs/<club>/` | ✓ |
| Tài liệu sản phẩm (`docs/0x-*.md`), thiết kế (`docs/design/NN-*.md`) | `docs/` | ✓ |
| Weights, runs, dataset, DB, upload, video, báo cáo xlsx | `../bradford_bulls_data/` | ✗ |
| Demo, showcase, video marketing, deck, output gửi khách | `../bradford_bulls_deliverables/` | local |
| Paper, luận văn, ghi chú, PDF, prototype không còn dùng | `../bradford_bulls_research/` | local |
| Script thử một lần, output tạm | scratchpad hoặc thư mục tạm, **không** để trong repo | ✗ |

- Không tạo thư mục cấp 1 mới hoặc file lẻ ở root khi chưa hỏi. Root chỉ có README, CLAUDE.md và file config.
- Không đặt tên kiểu `_v2`, `_new`, `_copy`, `_old`, `final`. Git đã giữ lịch sử.

## 2. Git, commit và hook (tự động kiểm)

Mỗi clone chạy một lần: `sh tools/setup_workspace.sh`. Hook dùng chung cho cả 3 repo
(`tools/git-hooks/` → `tools/repo_guard.py`):

| Luật | Khi nào | Hook làm gì |
|---|---|---|
| R1 file lớn | file > 5 MB (`git config repoguard.maxMB`) | file **mới**: gỡ khỏi commit, thêm vào `.gitignore`, dừng commit và báo. File **đã track**: chặn |
| R2 file data | `.pt .pth .onnx .pkl .npz .db .mp4 .zip .pptx .docx .xlsx .pdf …` | như R1 |
| R3 secret | token, key, password, file `.env` | chặn |
| R4 sót lại | conflict marker, `breakpoint()`, `pdb` | chặn |
| R5 lint | `ruff check` trên file `.py` đã stage (theo `ruff.toml`) | chặn |
| R6 message | không đúng `type(scope): mô tả` | chặn |

Khi hook dừng commit:
1. Đọc thông báo rồi báo lại cho người dùng: file nào bị gỡ hoặc chặn, và vì sao.
2. Sửa đúng gốc. Ví dụ: chuyển file sang data root, hoặc đọc secret qua `app/config.py`.
3. Chạy lại đúng lệnh commit.

**Không bao giờ** dùng `--no-verify`, `git add -f` file bị ignore, hay sửa `.repo-guard-allow` khi người dùng chưa đồng ý.

Quy ước git:
- Chỉ commit hoặc push khi người dùng yêu cầu. Không force-push và không xoá nhánh remote khi chưa hỏi.
- Làm việc trên nhánh `feat/<chủ-đề>` hoặc `fix/<chủ-đề>`, không commit thẳng lên `main` cho tính năng mới.
- Conventional Commits: `feat|fix|refactor|perf|test|docs|build|ci|chore|style|revert`. Subject ngắn, body giải thích *vì sao*.
- Mỗi commit một thay đổi logic. Đổi format hoặc EOL hàng loạt thì để commit riêng.
- Trước khi kết thúc một task: `python3 tools/repo_guard.py audit --workspace` phải sạch.

## 3. Đường dẫn, cấu hình, model

- **Không** hard-code đường dẫn tuyệt đối (`/Users/…`, `C:\…`, `D:\…`). **Không** dùng `Path(__file__).parents[n]` để với sang thư mục khác.
- Thay vào đó dùng:
  - backend: `app.config` → `REPO_ROOT`, `DATA_ROOT`, `APP_DATA_DIR`, `MODELS_DIR`, `WEIGHTS_DIR`, `REGISTRY_DIR`, `resolve_repo_path()`, `resolve_weights()`;
  - training: `training/_paths.py`;
  - deliverables: `scripts/_paths.py`.
- Data root = `LOGOLENS_DATA_DIR`, mặc định là `../bradford_bulls_data`.
- Tham số mới (ngưỡng, fps, kích thước…) khai báo là field trong `Settings` (`app/config.py`) để override được bằng env. Không viết số "ma thuật" trong code pipeline. Chỉ `config.py` được đọc `os.environ`.
- Secret chỉ nằm trong `.env` (đã ignore). Thêm biến mới thì ghi **tên** biến vào `backend/.env.example`.
- Checkpoint luôn **ghim tường minh**, không bao giờ tự chọn theo thời gian sửa file. Model production hiện tại: `models/runs/rfdetr_matchsplit_r896`.
- Checkpoint mới: lưu ở `DATA_ROOT/models/runs/<tên>/`, kèm `training_config.json` và một model card ngắn (split, metric, ngày).
- Đổi model mặc định phải kèm số đo trên tập held-out. Với generic platform, đó là LOCO, xem `docs/design/11`.

## 4. Code

- Python ≥ 3.11 (`target-version` trong `ruff.toml`), `from __future__ import annotations`, type hint cho hàm public. Mỗi module có docstring nói nó là stage nào và làm gì.
- Phân lớp và chiều phụ thuộc:
  - `api/` chỉ lo HTTP.
  - `pipeline/` chứa các stage xử lý, ưu tiên hàm thuần.
  - `models_zoo/` lo nạp và cache model.
  - `db/` lo lưu trữ.
  - `api` không import `cv2`, `torch`. `pipeline` không import `fastapi`, `sqlalchemy`.
- Code generic platform (plan `docs/design/11`) nằm trong `backend/app/generic/`. Đường specialist của Bradford phải tiếp tục chạy (route theo `pipeline_mode`).
- **Mỗi việc một cài đặt.** Trước khi viết thêm, grep xem đã có chưa.
  - RF-DETR chỉ có một bộ nạp: `models_zoo/registry.get_rfdetr_logo_model` + `pipeline/detect_track._RFDETRBackend` (bản legacy trong `detectors.py` đã xoá 2026-11-28).
  - IoU của box chỉ có một hàm: `pipeline/geometry.box_iou` (trước 2026-11-28 có 5 bản riêng).
- `logging` trong `app/`. `print` chỉ dùng trong `scripts/`.
- `scripts/` là CLI mỏng (argparse + gọi hàm trong `app`), không chép logic nghiệp vụ.
- `notebooks/` chứa nguyên văn code production trong các ô `%%module app.x.y`, để đọc và chạy từng bước mà không phải mở file. Nguồn đúng vẫn là `backend/app`:
  - Sửa `app/` thì chạy `python notebooks/sync_code.py` trong cùng commit. `tests/test_notebooks_sync.py` báo đỏ nếu notebook lệch production.
  - Thêm module vào pipeline thì thêm ô `%%module` vào notebook 00.
  - Commit notebook đã xoá output (`jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`).
- Import nặng (`torch`, `rfdetr`, `ultralytics`, `transformers`) đặt lazy trong hàm, ở những module mà API có import.
- Module mới nên dưới khoảng 400 dòng; tách theo trách nhiệm.
- Không để code chết, khối comment-out, hay TODO không có tên người và ngày.
- Dashboard: `dashboard/lib/types.ts` phản chiếu `backend/app/api/schemas.py`, sửa cả hai trong cùng commit. Sửa dashboard thì chạy `cd dashboard && npx tsc --noEmit`.

## 5. Test và chất lượng

- Env: `conda run -n bradford_bulls_rfdetr …` (Mac). Không dùng Python hệ thống cho backend.
- Trước mỗi commit: `cd backend && conda run -n bradford_bulls_rfdetr python -m pytest -q` phải pass. Ngày 2026-11-29: 126 test.
- Đổi pipeline (detector, team filter, exposure…) thì chạy thêm `pytest -m golden` (model thật trên clip G, H, ~80 s; design/09 §8.2). Cố ý đổi số thì `UPDATE_GOLDEN=1` và ghi lý do vào commit.
- Sửa bug thì viết test tái hiện trước. Module mới phải có unit test.
- Test không được phụ thuộc data root, GPU hay mạng. Dùng `tmp_path`, `monkeypatch`, mảng tổng hợp nhỏ. Test cần weights hoặc video thật thì gắn marker đã đăng ký trong `backend/pyproject.toml` (hiện có `golden`, mặc định bị loại) và tự skip khi thiếu file.
- Lint: `ruff check backend training`. Mở rộng `select` trong `ruff.toml` thì sửa toàn bộ code trong cùng commit.

## 6. Tài liệu và số liệu

- Thay đổi hành vi, đường dẫn, env hay API thì cập nhật docs **trong cùng commit**: `docs/0x`, `backend/README.md`, `.env.example`.
- Con số trong docs phải gắn nhãn:
  - `[ĐO-DA]`: đo trong dự án, ghi kèm script và data;
  - `[SL]`: ước lượng;
  - `[NGOÀI]`: từ nguồn ngoài, có link.
- Dùng ngày tuyệt đối (2026-11-26), không viết "hôm qua".
- Doc thiết kế mới: `docs/design/NN-chủ-đề.md`, và thêm một dòng vào `docs/design/00-index.md`.

## 7. Cải tiến phải tổng quát, không khớp riêng với clip test

Clip đang có (5 × 26 s, kit sân nhà, một đài) chỉ đủ để **phát hiện** lỗi, không đủ để **chốt** giải pháp. Giải pháp phải vẫn đúng với video, kit, đài và trận mới. Mỗi cải tiến cần:

1. **Cơ chế.** Viết nguyên nhân thành cơ chế kèm điều kiện xảy ra (fps, cỡ logo, số logo gần nhau, loại đồ hoạ của đài…). Không viết kiểu "clip H bị X".
2. **Giải pháp nhắm vào cơ chế.** Ưu tiên bỏ hẳn cơ chế dễ vỡ, hoặc dùng đơn vị bất biến (giây, kích thước tương đối) thay cho số frame, pixel. Tham số buộc phải chỉnh thì kèm phân tích độ nhạy. Không chọn ngưỡng chỉ vì nó cho số đẹp trên clip test.
3. **Test cơ chế.** Unit test bằng dữ liệu tổng hợp dựng đúng tình huống gây lỗi, không cần video (theo §5).
4. **Kiểm tra không cần nhãn**, chạy được trên mọi video mới:
   - 2 fps so với 30 fps;
   - kết quả không đổi theo pha lấy mẫu;
   - số không nhảy khi tham số đổi trong khoảng hợp lý.
5. **Tách chẩn đoán và đánh giá.** Kết luận trên dữ liệu không dùng lúc chẩn đoán (kit khách, đài khác, trận đầy đủ). Chưa có dữ liệu đó thì ghi rõ là chưa có.
6. **Ghi rõ phạm vi.** Doc và báo cáo phải nói những điều kiện nào bằng chứng **chưa** phủ.

Ví dụ: tắt vote brand (design/03 §8.3). Cơ chế: lấy mẫu thưa làm việc nối box bằng IoU không tin được, nên mọi luật lan nhãn theo track đều khuếch đại lỗi nối. Điều này đúng với mọi áo có nhiều sponsor đặt gần nhau, không riêng gì clip H.

## 8. Định nghĩa "xong" (báo lại cho người dùng)

1. Test pass. `ruff` sạch trên file đã đổi. `python3 tools/repo_guard.py audit --workspace` sạch.
2. Docs và `.env.example` đã cập nhật nếu có liên quan.
3. Không có file lớn hay file data mới trong repo; output nằm đúng chỗ theo §1.
4. Cải tiến đã qua §7: đã nêu cơ chế, có test cơ chế, và ghi các điều kiện chưa kiểm.
5. Tóm tắt cho người dùng: đã làm gì, **chưa kiểm chứng được gì**, có việc nào người dùng cần tự làm không.
