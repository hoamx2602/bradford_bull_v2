# Notebooks

Notebook để đọc, chạy và thử từng bước của pipeline mà không phải mở file nào khác.

| Notebook | Nội dung | Thời gian (Mac, MPS) |
|---|---|---|
| `00_pipeline_walkthrough.ipynb` | **Toàn bộ code pipeline** (nguyên văn `backend/app`, ~3 800 dòng), chia theo 10 bước từ video đến EMV. Mỗi bước: giải thích → code → chạy thử trên video | 2–4 phút |
| `01_ingest_sampling.ipynb` | Doc 01: số giây có phụ thuộc fps lấy mẫu không; shot cut và mask đồ hoạ | vài phút |
| `02_logo_detection.ipynb` | Doc 02: provenance, độ nhạy theo ngưỡng confidence, kiểm bằng mắt theo dải | vài phút |
| `03_temporal_tracking.ipynb` | Doc 03: cơ chế lỗi của vote brand (dữ liệu tổng hợp), đo có/không vote, timeline bỏ logo đồ hoạ | vài phút |

## Code nằm ở đâu

- **Ô `%%module app.x.y`:** nguyên văn file `backend/app/x/y.py`. Ô được chạy như một module thật, nên các dòng `from app… import …` bên trong dùng đúng code trong notebook. Notebook không import gì từ `backend/app`. Sau ô đó, tên ngắn (vd. `exposure`) dùng được ở các ô sau.
- **Notebook 01–03:** ô `load_pipeline_code()` nạp các ô `%%module` của notebook 00. Không chạy video, chỉ định nghĩa code.
- **Ô bắt đầu bằng `# nbcode: <file>`:** code dùng chung giữa các notebook, không phải code production. Mỗi ô là nguyên văn một file trong thư mục này:
  - `nbsetup.py`: chuẩn bị môi trường, magic `%%module`, `load_pipeline_code`;
  - `nbdraw.py`: vẽ box, crop, lưới ảnh;
  - `nbmeasure.py` (chỉ notebook 01–03): dump detection, replay, phép kiểm bất biến theo fps. Mọi phép kiểm trong đó **không cần nhãn người**, nên chạy được trên video mới (CLAUDE.md §7).
- **Các ô còn lại** là code chạy và đo, viết thẳng trong notebook.

## Thử thay đổi

1. Sửa code trong một ô `%%module`, chạy lại ô đó và các bước sau. Notebook 01–03 nạp code từ file notebook 00, nên phải **lưu** notebook 00 trước.
2. **Muốn bỏ thay đổi:** từ thư mục gốc repo, chạy `python notebooks/sync_code.py`; các ô `%%module` sẽ khớp lại production.
3. **Muốn đưa thay đổi vào production:** sửa file trong `backend/app` (kèm test, theo CLAUDE.md), rồi chạy `sync_code.py`.

`backend/tests/test_notebooks_sync.py` báo đỏ khi một ô `%%module` hay `# nbcode:` lệch với file nguồn. Vì vậy notebook không thể cũ đi mà không ai biết. Muốn sửa code dùng chung thì sửa file `nb*.py` rồi chạy `sync_code.py`.

## Chạy

```bash
conda activate bradford_bulls_rfdetr
cd notebooks && jupyter lab        # kernel: Python 3 của env bradford_bulls_rfdetr
```

- Ô đầu tiên chuyển cwd sang `backend/`, để `backend/.env` (cấu hình production) có hiệu lực.
- Clip test lấy từ `bradford_bulls_deliverables/artifacts/client_verification_2026-10-28/clips/`. Muốn dùng video khác thì gán `VIDEO = Path(...)`.
- Cache dump detection mọi frame nằm ở `DATA_ROOT/results/notebook_cache/`, đặt tên theo video, hash checkpoint và ngưỡng.

## Quy ước

- **Không commit output.** Trước khi commit, chạy `jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`.
- **Đổi code production thì chạy `python notebooks/sync_code.py` trong cùng commit.** Test sẽ nhắc nếu quên. Thêm module mới vào pipeline thì thêm ô `%%module` vào notebook 00.
- **Số trong notebook là để tham khảo.** Số chính thức, có nhãn [ĐO-DA], nằm trong `docs/design/`.
