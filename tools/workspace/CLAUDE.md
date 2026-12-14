# Bradford_Bulls_Project — workspace

File này được `tools/setup_workspace.sh` link ra thư mục gốc workspace. Bản gốc
nằm ở `bradford_bulls/tools/workspace/CLAUDE.md` (có version); sửa ở đó.

```
Bradford_Bulls_Project/
├── bradford_bulls/                repo SOURCE (GitHub hoamx2602/bradford_bull_v2): backend, dashboard, training, registry, docs, notebooks
├── bradford_bulls_data/           DATA ROOT, không git: models/, backend/ (DB, uploads, anchors), datasets/, media/, match_*
├── bradford_bulls_deliverables/   git local: video Remotion, artifacts gửi khách, deck, script demo
├── bradford_bulls_research/       git local: luận văn, paper, notes, literatures (PDF không track), archive/
└── bradford_bulls_backup/         bundle git lịch sử cũ (trước 2026-11-26), chỉ đọc
```

## Luật chung cho cả workspace

- **Sửa source** thì đọc và tuân thủ `bradford_bulls/CLAUDE.md`.
- **Mỗi file chỉ có một chỗ đúng.** Trước khi tạo file, xác định nó là source, data, deliverable hay research, rồi đặt vào thư mục tương ứng ở trên.
  - Không chép code từ `research/archive/` hoặc `deliverables/scripts/` vào source. Muốn dùng lại thì port vào `backend/app/` kèm test.
- **Hook dùng chung** (R1–R6) chạy ở cả 3 repo: file > 5 MB hoặc file data bị gỡ khỏi commit và đưa vào `.gitignore`; secret bị chặn; message phải đúng chuẩn.
  - Kiểm tra toàn bộ: `python3 bradford_bulls/tools/repo_guard.py audit --workspace`, hoặc dùng skill `/repo-hygiene`.
- **Không** commit, push, xoá hay di chuyển file của người dùng khi chưa được yêu cầu. Hai repo deliverables và research là git local, không có remote.

## Từng thư mục

- **data**
  - Không git. Không sửa tay `backend/app.db`; nếu phải sửa thì copy backup trước.
  - Thêm data mới vào đúng nhánh: `models/runs/<tên>`, `datasets/<tên>`, `media/`.
  - Sao lưu lên Drive: `python bradford_bulls/tools/drive_sync.py --data <data root>` (rclone, một chiều; chép cả video có box và clip, **không** chép video trận gốc nên phải giữ bản riêng). `… schedule --at 18:00` để chạy hằng ngày.
- **deliverables**
  - Script lấy đường dẫn từ `scripts/_paths.py` (`MAIN`, `DATA`, `DELIV`).
  - Output ghi vào `artifacts/<deliverable>_<YYYY-MM-DD>/`, kèm `README.md` ghi nguồn, model và ngày.
  - Media nặng không track. Hỏi người dùng định dạng đầu ra trước khi làm.
- **research**
  - `literatures/` không track (bản quyền).
  - `archive/` chỉ đọc.
  - Ghi chú mới đặt trong `notes/`, tên có ngày.
- **backup**
  - Không sửa.
  - Chỉ xoá khi người dùng xác nhận lịch sử mới đã ổn.

Môi trường Python trên Mac: `conda run -n bradford_bulls_rfdetr …`.
