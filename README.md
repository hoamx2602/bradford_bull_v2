# Bradford Bulls — Sponsor Logo Analytics (LogoLens)

Đo lường sponsor logo exposure trên video broadcast và tính EMV (Equivalent
Media Value) per brand, kèm dashboard phân tích.

**📚 Tài liệu: [`docs/`](docs/README.md)** — bắt đầu từ
[Tổng quan](docs/01-overview.md) → [Cài đặt](docs/02-setup.md).
Thiết kế generic platform + kế hoạch: [`docs/design/`](docs/design/00-index.md).

## Cấu trúc

```
bradford_bulls/                 ← repo này (chỉ source)
├── backend/      FastAPI + pipeline (app/), tests/, scripts/ vận hành
├── dashboard/    Frontend Next.js
├── training/     Chuẩn bị dataset + train model logo
├── registry/     Cấu hình CLB / giải (kit, logo sponsor)
└── docs/         Tài liệu sản phẩm + docs/design/

Thư mục anh em (ngoài repo):
../bradford_bulls_data/          data root, KHÔNG git (weights, runs, DB, uploads, video)
../bradford_bulls_deliverables/  git local: video Remotion, artifacts, deck, script demo
../bradford_bulls_research/      git local: luận văn, paper, notes, literatures, prototype cũ
```

Data root mặc định là `../bradford_bulls_data`. Đổi bằng biến môi trường
`LOGOLENS_DATA_DIR`. Bố cục chi tiết: [`backend/README.md`](backend/README.md#data-root-outside-git).

## Quy tắc & thiết lập (bắt buộc, một lần mỗi clone)

```bash
sh tools/setup_workspace.sh     # bật git hook dùng chung cho cả 3 repo + link CLAUDE.md/skill ra workspace
```

Quy tắc code, git và vị trí file nằm trong [`CLAUDE.md`](CLAUDE.md). Hook
(`tools/repo_guard.py`) tự làm những việc sau:
- gỡ file > 5 MB hoặc file data khỏi commit và thêm vào `.gitignore`;
- chặn secret, conflict marker, lỗi ruff và commit message sai chuẩn.

Rà soát toàn workspace: `python3 tools/repo_guard.py audit --workspace`, hoặc dùng skill `/repo-hygiene`.

## Chạy nhanh

```bash
# Backend — model production: <DATA_ROOT>/models/runs/rfdetr_matchsplit_r896 (LOGO_BACKEND=rfdetr)
conda activate bradford_bulls_rfdetr
cd backend
pip install -e ".[team,rfdetr]"
python scripts/make_kit_anchors.py        # một lần
uvicorn app.main:create_app --factory --port 8000

# Frontend
cd dashboard
npm install && npm run dev                # http://localhost:3000
```

| Thành phần | Đường dẫn | Docs |
|---|---|---|
| Backend pipeline (FastAPI) | `backend/` | [Pipeline](docs/03-pipeline.md) · [API](docs/07-api.md) |
| Dashboard (Next.js) | `dashboard/` | [Dashboard](docs/06-dashboard.md) |
| Training model logo | `training/` | [Annotation & Training](docs/08-annotation-training.md) |
| Team filter | `backend/app/pipeline/teamid/` | [Team filter](docs/04-team-filter.md) |
| Full-match report (CLI) | `backend/scripts/run_match_report.py` | [Full match](docs/12-full-match-report.md) |

> ⚠️ Checkpoint YOLO26 legacy chỉ load đúng trên ultralytics **8.3.40**. RF-DETR không phụ thuộc pin này.
