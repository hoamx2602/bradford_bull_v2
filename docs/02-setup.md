# 2. Cài đặt & chạy

Hai môi trường đã được test: **macOS Apple Silicon (M4, MPS)** và
**Windows + NVIDIA RTX (CUDA)**. Code chung — chỉ khác `.env`.

## Yêu cầu chung

- Python 3.11+ (khuyến nghị conda env — trên Mac đang dùng env `bradford_bulls_logo`)
- Node 18+ (frontend)
- Weights logo model tại `bradford_bulls_data/models/logo_detection_runs/*/weights/best.pt`

> ⚠️ **ultralytics phải đúng 8.3.40** — bản 8.4.x load `best.pt` này
> không detect được gì. Đã pin trong `backend/pyproject.toml`, đừng nâng cấp tay.

## Windows + NVIDIA (RTX 4500 Ada, CUDA 12.8)

```bat
:: 1. PyTorch CUDA 12.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

:: 2. Backend + team-filter extras
cd backend
pip install -e . -e ".[team]"

:: 3. Kiểm tra GPU
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

> `pip install torch` không kèm `--index-url` trên Windows cài **bản CPU**: mọi thứ vẫn chạy
> nhưng rất chậm và không báo lỗi. Với env `bradford_bulls_rfdetr` (Python 3.12, driver 596) bộ
> đã chạy được ngày 2026-12-12 là:
> `pip install --no-deps torch==2.15.0+cu132 torchvision==0.29.1+cu132 --index-url https://download.pytorch.org/whl/cu132`.

`.env` (tạo file `backend/.env`):

```ini
DEVICE=0
TEAM_FILTER_ENABLED=true
TEAM_PERSON_MODEL=yolo11m.pt
TEAM_PERSON_IMGSZ=960
```

## macOS Apple Silicon (M-series)

```bash
cd backend
pip install -e . -e ".[team]"
```

`.env` — preset nhẹ cho M4:

```ini
DEVICE=auto                 # tự resolve sang mps
TEAM_FILTER_ENABLED=true
TEAM_PERSON_MODEL=yolo11n.pt
TEAM_PERSON_IMGSZ=640
TEAM_SIGLIP_EVERY=8
TEAM_BOOTSTRAP_FRAMES=24
```

Ghi chú MPS: SigLIP chạy fp32 (fp16 chỉ bật trên CUDA); ultralytics sẽ in
cảnh báo "MPS known Pose bug" — vô hại, body zones vẫn ra đúng.

## Sinh kit anchors (một lần, cả 2 nền tảng)

```bash
python scripts/make_kit_anchors.py
```

Cắt áo từ `registry/super_league/clubs/bradford_bulls/kits/home.jpg` + `registry/super_league/clubs/bradford_bulls/kits/away.jpg` → `bradford_bulls_data/backend/kit_anchors/{home,away}/`.
Bước team-identify sẽ chọn đúng cluster Bradford theo ảnh kit thật.
Chỉ chạy lại khi đổi thiết kế kit.

## Máy mới: khôi phục từ Google Drive (Windows + NVIDIA)

Viết ngày 2026-12-14 theo máy đang chạy. **Chưa thử trên máy sạch.**

Cần có sẵn: Git (kèm Git Bash), Miniconda, Node 24, driver NVIDIA, khoảng 30 GB trống. Lần cài đầu cần mạng (pip, npm, model SigLIP tải từ Hugging Face).

### 1. Code

Chạy trong PowerShell. Đặt workspace ở đâu cũng được, ví dụ `D:\Bradford_Bulls_Project`.

```powershell
mkdir D:\Bradford_Bulls_Project; cd D:\Bradford_Bulls_Project
git clone git@github.com:hoamx2602/bradford_bull_v2.git bradford_bulls
cd bradford_bulls
git checkout feat/synth-kit-regions      # bỏ dòng này sau khi nhánh đã merge vào main
```

Rồi trong Git Bash, ở thư mục `bradford_bulls`: `sh tools/setup_workspace.sh` (git hook).

### 2. Dữ liệu

Tải rclone từ <https://rclone.org/downloads/>, giải nén và đặt `rclone.exe` vào `%LOCALAPPDATA%\Programs\rclone`. Đăng nhập **đúng tài khoản Google đã dùng để đồng bộ**:

```powershell
$rclone = "$env:LOCALAPPDATA\Programs\rclone\rclone.exe"
& $rclone config create gdrive drive scope=drive.file
cd D:\Bradford_Bulls_Project
& $rclone copy gdrive:LogoLens/data bradford_bulls_data --progress --transfers 8
& $rclone copy gdrive:LogoLens/deliverables bradford_bulls_deliverables --progress
```

- Đặt đúng tên `bradford_bulls_data` cạnh repo thì không phải cấu hình gì. Đặt chỗ khác thì `setx LOGOLENS_DATA_DIR <đường dẫn>` rồi mở cửa sổ mới (biến này không đọc từ `.env`).
- Với `drive.file`, rclone chỉ thấy file do nó tạo. Giữ `client_id` mặc định như lúc đồng bộ; đổi sang `client_id` riêng thì có thể không thấy file cũ.
- Thư mục Drive chứa `benchmarks/` (số liệu mật). Đừng chia sẻ.

### 3. Backend

```powershell
conda create -n bradford_bulls_rfdetr python=3.12 -y
conda activate bradford_bulls_rfdetr
pip install torch==2.15.0 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
cd D:\Bradford_Bulls_Project\bradford_bulls\backend
pip install -e ".[dev,team,structure,rfdetr]"
pip install rfdetr==1.13.1 supervision==0.33.2 transformers==5.27.1 transnetv2-pytorch==1.0.5
python -c "import torch; print(torch.cuda.get_device_name(0))"
python -m uvicorn app.main:create_app --factory --port 8000
```

### 4. Dashboard

Mở cửa sổ thứ hai:

```powershell
cd D:\Bradford_Bulls_Project\bradford_bulls\dashboard
npm ci
npm run dev
```

Vào <http://localhost:3000>.

### 5. Cái gì có, cái gì không

| Có | Không |
|---|---|
| Kết quả phân tích, dashboard, định giá, xuất Excel | Video trận gốc |
| Video có khung nhận diện | Phân tích lại hoặc cắt clip mới, trừ khi tải video trận lên lại |
| Clip đã lưu | Ảnh thu nhỏ của clip (dashboard ẩn khi không có video gốc) |
| Model, dataset | Clip chưa lưu trước lúc đồng bộ (ngày 2026-12-14: trận Toulouse mới có 22/432) |

### 6. Sao lưu từ máy mới

**Chỉ một máy được chạy đồng bộ.** `rclone copy` ghi đè file khác nhau kể cả khi bản trên Drive mới hơn, nên máy cũ có thể đè `app.db` cũ lên bản mới. Trước khi bật trên máy mới, tắt ở máy cũ:

```powershell
Disable-ScheduledTask -TaskName "LogoLens Drive sync"   # trên máy CŨ
python tools\drive_sync.py schedule --at 18:00          # trên máy MỚI
```

## Chạy backend

```bash
cd backend
uvicorn app.main:create_app --factory --reload --port 8000
```

Trên Windows, bấm chuột vào cửa sổ console cổ điển sẽ bắt đầu bôi đen (QuickEdit) và chặn mọi
lệnh ghi log, nên server đứng im dù cổng vẫn mở. Server tự tắt QuickEdit lúc khởi động
(`app/console.py`). Nếu vẫn gặp, bấm Esc trong cửa sổ đó.

## Chạy frontend

```bash
cd dashboard
npm install
npm run dev          # http://localhost:3000
```

Frontend trỏ backend qua `NEXT_PUBLIC_API_URL` (mặc định `http://localhost:8000`).
Không có backend → dashboard hiện mock data kèm lý do (chưa chạy / chạy nhưng không trả lời /
chưa có video nào) và tự kết nối lại mỗi 5 giây.

## Âm thanh video output

Preview/bodyseg video giữ audio gốc nhờ ffmpeg — tự tìm trong PATH, nếu không
có thì dùng binary bundled trong package `imageio-ffmpeg` (đã nằm trong deps).
Không cần cài gì thêm trên Windows.

## Kiểm tra cài đặt

```bash
cd backend && pytest -q        # 27 tests: unit + HTTP smoke (load model thật)
```
