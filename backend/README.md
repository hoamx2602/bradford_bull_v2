# Logo Analytics Backend

Production pipeline that turns an uploaded broadcast video into sponsor-exposure
analytics for the `dashboard/` (Next.js): **logo detection → tracking →
visibility scoring → exposure aggregation → body-zone attribution → EMV pricing**.

Pricing (EMV) is documented in `../docs/05-exposure-emv.md`.

## Data root (outside git)

Weights, training runs, the SQLite DB, uploads and match videos are **not** in
the repo. They live in one data root, default `../../bradford_bulls_data`
(sibling of the repo), override with `LOGOLENS_DATA_DIR`:

```
bradford_bulls_data/
  backend/        app.db, uploads/, output/, kit_anchors/, team_refs.pkl, auto_refs/
  benchmarks/     kit_benchmarks.yaml: market figures for Commercial Insights (confidential, design/17)
  models/runs/    rfdetr_matchsplit_r896/ (production), yolo26/, ...
  models/logo_detection_runs/   legacy YOLO26 runs
  models/weights/ yolo11*.pt (pose / seg / person)
  match_input/  match_reports/  media/
```

Relative paths in `.env` (e.g. `RFDETR_MODEL_PATH=runs/rfdetr_matchsplit_r896/checkpoint_best_ema.pth`)
are resolved against cwd, repo, `backend/`, the data root and `models/`.

## Pipeline

```
upload ─▶ ingest ─▶ sample frames (2fps) ─▶ RF-DETR logo detect + IoU tracker ┐
                                            YOLO11-pose person + keypoints ──┤
                                                                            ▼
        EMV pricing ◀─ exposure aggregation ◀─ visibility scoring   body-zone attribution
              │                                                              │
              └──────────────────────▶ AnalysisResult (JSON) ◀──────────────┘
```

Stage code lives in `app/pipeline/`. Logo detection uses the pinned RF-DETR
checkpoint `models/runs/rfdetr_matchsplit_r896` (default, `LOGO_BACKEND=rfdetr`) or the
legacy YOLO26m `models/logo_detection_runs/logo_yolo26m/weights/best.pt`.
No checkpoint is auto-picked by modification time. Every analysis records the
weights it used in `result.detector` (checkpoint, SHA-256 prefix, threshold, class map).

Body-zone attribution uses a **separate** stock **YOLO11-pose** model for human
keypoints — the logo model is detect-only and can't produce a skeleton, and
YOLO26 has no pose variant in ultralytics yet. Set `POSE_MODEL` /
`ENABLE_POSE=false` to change or disable it; it never touches logo detection.

## ⚠️ ultralytics version is pinned to 8.3.40

The fine-tuned `best.pt` was trained against a **pre-release** YOLO26 architecture
that only loads correctly on **ultralytics 8.3.40**. On 8.4.x (the official YOLO26
release) the weights load without error but **detect nothing** (silent break) —
verified on both 8.4.33 and 8.4.62. Keep this env on 8.3.40 until the logo model
is retrained on 8.4.x. (Retraining on 8.4.x is also the prerequisite for using
`yolo26*-pose.pt`; see the pose note above.)

## Logo detector backend — RF-DETR (.pth) or YOLO (.pt)

Stage 3 is pluggable via `LOGO_BACKEND`:

- `rfdetr` (default) — fine-tuned RF-DETR `checkpoint_best_ema.pth` (from
  `training/train_colab_rfdetr.ipynb`) via the `rfdetr` package, with a small
  IoU tracker for track ids. Its per-track brand vote is off by default
  (`RFDETR_BRAND_VOTE=false`): at 2 fps it overwrote correct brand labels
  (docs/design/03 §8.3). The preview stabilizer still votes, at native fps, for
  the preview video only.
- `yolo` — legacy fine-tuned YOLO26m `best.pt` via ultralytics ByteTrack (needs
  ultralytics 8.3.40; not validated on the match split; logs a warning).

`.env` for the production model (all optional, these are the defaults):

```env
LOGO_BACKEND=rfdetr
RFDETR_MODEL_PATH=runs/rfdetr_matchsplit_r896/checkpoint_best_ema.pth
RFDETR_VARIANT=auto      # read from training_config.json next to the checkpoint
RFDETR_CONF=0.20
RFDETR_BRAND_VOTE=false
```

Then install the extra deps (the YOLO path needs none of these):

```bash
pip install -e ".[rfdetr]"
```

Notes: RF-DETR resizes internally to the variant's default resolution, so
`IMGSZ` / `PREVIEW_IMGSZ` don't apply to it (leave `RFDETR_RESOLUTION=0`). The
class id → brand mapping comes from `RFDETR_BRAND_ORDER` in `config.py` (the
COCO category order used at train time); `RFDETR_CLASS_OFFSET=1` because the
training COCO had a placeholder category at id 0. The DINOv2 backbone has no MPS
path — on Apple Silicon RF-DETR (rfdetr >= 1.9) runs on MPS; see docs/14-mac-migration.md.

## Run locally

The project uses a dedicated conda env `bradford_bulls_logo` (a clone of
`bradford_bulls` with ultralytics pinned to 8.3.40 + the web deps):

```bash
conda activate bradford_bulls_logo
cd backend
cp .env.example .env             # optional; defaults work out of the box
python -m uvicorn app.main:app --reload --port 8000
```

To recreate that env from scratch:

```bash
conda create --clone bradford_bulls -n bradford_bulls_logo -y
conda activate bradford_bulls_logo
pip install "ultralytics==8.3.40" fastapi "uvicorn[standard]" python-multipart \
            pydantic-settings SQLAlchemy lapx
```

API docs at http://localhost:8000/docs. Then run the frontend with
`NEXT_PUBLIC_API_URL=http://localhost:8000` (see `../dashboard`).

### Docker

```bash
docker compose up --build        # serves on :8000, mounts the trained weights
```

## API

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/jobs` | multipart upload (`video` + `eventName,audienceSize,audienceSource,placementType,cpmBase,currency`) → `{jobId}` |
| GET  | `/api/jobs/{id}` | poll `{status, progress, stage, stageDetail, analysisId?, error?}` |
| GET  | `/api/analyses` | list (dashboard match selector) |
| GET  | `/api/analyses/{id}` | full `AnalysisResult` (matches `lib/types.ts`) |
| GET  | `/api/analyses/{id}/video` | annotated preview MP4 (logo boxes drawn), HTTP-Range enabled |
| GET  | `/api/analyses/{id}/export.csv` | per-brand CSV |
| GET  | `/api/health` | device / model info |

## Body-part segmentation — optional stage (two engines)

The Body tab can show a body-part overlay video (every player pixel coloured by
region, 8 groups). `ENABLE_BODYSEG=false` turns the stage off. Pick the engine
with `BODYSEG_ENGINE`:

- **`yolo`** (default) — `app/pipeline/bodyseg_yolo.py`: YOLO11-seg person masks
  + YOLO11-pose, each mask pixel labelled by nearest skeleton bone. Runs on
  **MPS / CUDA**, fast enough to segment **every frame → smooth**, multi-person.
  Part boundaries are skeleton-derived (not pixel-perfect). No extra install.
- **`densepose`** — `app/pipeline/bodyseg.py`: pixel-perfect 24-part DensePose.
  **CUDA/CPU only — no Apple-MPS path** (≈1s/frame on Mac CPU), so it's sampled
  (`BODYSEG_FPS`, default 3, overlay held between → output still native fps) and
  needs the build below.

### DensePose install (only for `BODYSEG_ENGINE=densepose`)

```bash
git clone --depth=1 https://github.com/facebookresearch/detectron2 /tmp/detectron2_repo
# macOS only: newer Xcode/clang rejects torch headers — suppress that one error:
export CFLAGS="-Wno-invalid-specialization -Wno-error=invalid-specialization"
export CXXFLAGS="$CFLAGS"
pip install --no-build-isolation -e /tmp/detectron2_repo
pip install --no-build-isolation /tmp/detectron2_repo/projects/DensePose
```

The DensePose config is bundled (`app/models_zoo/densepose_configs/`), so it
works after the clone is gone. Override the model via `BODYSEG_CONFIG` /
`BODYSEG_WEIGHTS`.

## Team filter — count only logos on the TARGET team (optional stage)

Shared sponsors appear on both teams' kits. This stage tracks every person
(YOLO person model + BoT-SORT), classifies each track's jersey against
pre-built kit references (colour histogram + SigLIP, fused), stabilises the
label with temporal voting, then keeps only logo detections whose owner is the
target team. Code: `app/pipeline/teamid/`.

### Windows + NVIDIA GPU setup (RTX 4500 Ada, CUDA 12.8)

```bat
:: 1. PyTorch with CUDA 12.8 wheels
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

:: 2. Backend + team-filter extras (SigLIP + clustering)
cd backend
pip install -e . -e ".[team]"

:: 3. Verify the GPU is seen
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### Kit anchors — fully automatic target picking (recommended, one-time)

```bash
python scripts/make_kit_anchors.py
```

Slices the official kit sheets (`registry/super_league/clubs/bradford_bulls/kits/{home,away}.jpg`)
into jersey crops under `<DATA_ROOT>/backend/kit_anchors/{home,away}/`. With anchors present the
per-upload bootstrap picks the target cluster by similarity to the REAL kit
instead of the luminance heuristic — no manual confirmation step anywhere.
Re-run only when the kit design changes.

### Build kit references (once per kit)

```bat
:: Auto-cluster a short clip (~30-60s with both teams + referee visible):
python scripts\build_team_refs.py --video path\to\clip.mp4 --device 0

:: Collages are written to <DATA_ROOT>\backend\team_refs_review\cluster_*.jpg — open them,
:: then enter the Bradford cluster id at the prompt (or re-run with --pick N).
:: Output: <DATA_ROOT>\backend\team_refs.pkl
```

Build one refs file per kit and switch per match:
`python scripts\build_team_refs.py --video away_clip.mp4 --out <DATA_ROOT>\backend\team_refs_away.pkl`
then set `TEAM_REFS_PATH=backend/team_refs_away.pkl`.

### macOS — Apple Silicon (M-series) preset

The same flow runs on MPS out of the box (`DEVICE=auto` resolves to `mps`);
SigLIP runs fp32 on MPS, fp16 on CUDA. Recommended `.env` for a MacBook Pro
M4 — smaller person model + sparser SigLIP keep the team stage cheap:

```ini
DEVICE=auto
TEAM_FILTER_ENABLED=true
TEAM_PERSON_MODEL=yolo11n.pt    # nano person model (yolo11m on desktop GPUs)
TEAM_PERSON_IMGSZ=640
TEAM_SIGLIP_EVERY=8             # re-embed each track every 8 sampled frames
TEAM_BOOTSTRAP_FRAMES=24
```

`pip install transformers` in the conda env enables SigLIP (optional — the
colour histogram alone separates black/white/referee kits well); without it
the stage runs colour-only automatically.

### Enable in `.env`

```ini
DEVICE=0
TEAM_FILTER_ENABLED=true
# TEAM_REFS_PATH=backend/team_refs_away.pkl   # default: <DATA_ROOT>/backend/team_refs.pkl
```

Knobs (see `app/config.py`): `TEAM_PERSON_MODEL` (yolo11m.pt; bump to
yolo11l.pt on the RTX 4500), `TEAM_SIGLIP_EVERY` (5 — SigLIP refresh interval
per track), `TEAM_MIN_VOTES` / `TEAM_KEEP_UNKNOWN` (when an OTHER label is
trusted enough to drop logos), `TEAM_KEEP_UNASSIGNED` (logos not attached to
any person, e.g. LED boards — default dropped).

The analysis result gains a `teamFilter` summary (`kept` / `dropped` /
`dropRate`, plus the `policy` that ran and `byState`: kept/dropped per reason
target / other / unknown / unassigned, docs/design/04 §8.3). The ref bootstrap
uses its own person-model instance that never tracks (`get_person_detector`).
The body-zone stage reuses the team filter's pose pass instead of running the
pose model a second time. If the refs file is missing or transformers isn't installed the
stage degrades gracefully (skipped / colour-only) and the pipeline still runs.

## Tests

```bash
pytest -q              # 16 fast unit tests + 1 HTTP smoke test (loads the model)
pytest tests/test_exposure.py -q   # just the Tier-2 logic, no model needed
```

## Tuning

Everything is env-driven (`app/config.py`). Common knobs:

- `SAMPLE_FPS` (default 2.0) — lower for faster/cheaper runs.
- `IMGSZ` (default 1280) — lower (e.g. 960) for speed; the model was trained at 1280.
- `DEVICE` — `auto` picks CUDA → Apple MPS → CPU.
- `ENABLE_POSE` — set `false` to skip body-zone attribution.
- `VISIBILITY_FLOOR` (default 0.02) — minimum per-frame visibility to count.
- `SEGMENT_GAP_SECONDS` (default 1.0) — exposure segments bridge absences up to
  this long and always break at shot cuts. Seconds come from real frame PTS.
- `STRUCTURE_ENABLED` (default true) — background pass for shot cuts
  (TransNetV2, `pip install -e ".[structure]"`) and the static-graphic mask that
  moves scorebug / watermark logos to `broadcastGraphics`. See
  `docs/design/01-ingest-sampling-shots.md`.
- Output videos (annotated preview, body-seg overlay) keep the ORIGINAL
  upload's audio: after rendering, the audio stream is muxed back in via
  ffmpeg (system PATH or the bundled `imageio-ffmpeg`). Silent uploads and
  missing ffmpeg degrade gracefully to video-only.
- `PREVIEW_ENABLED` (default true) — render the annotated detection video by
  detecting on **every frame** at native fps (smooth, like `model.predict(...,
  stream=True)`), separate from the sampled analytics pass. Tune `PREVIEW_WIDTH`
  (960), `PREVIEW_IMGSZ` (960, detection size for speed) and `PREVIEW_MAX_FRAMES`
  (1800 ≈ first ~60–72s — caps full-fps inference on long matches).

- `SEGMENT_AUTO_RENDER` (default true): after each analysis, store every piece of
  the video that contains a logo as a clip with boxes (`docs/design/18`). The
  detector runs `SEGMENT_DETECT_FPS` (10) times per second of clip;
  `SEGMENT_WIDTH` (1280) sets the size.

## Scaling to full production

The infra is behind interfaces so promotion is config-only:

| Concern | Now | Production | Swap |
|---------|-----|------------|------|
| DB | SQLite | Postgres/TimescaleDB | set `DB_URL` |
| Storage | local FS | S3/MinIO | add `app/storage/s3.py`, `STORAGE_BACKEND=s3` |
| Queue | in-process threads | Celery + Redis | add `app/jobs/celery_app.py`, `QUEUE_BACKEND=celery` |
| Compute | 1 node | autoscaled GPU workers | scale the `worker` service |

The pipeline (`app/pipeline/orchestrator.run_analysis`) is the single entry point
both the in-process worker and a future Celery task call, so none of this touches
the analysis logic. See the commented services in `docker-compose.yml`.

## Notes / future work (per Production-System-Design.MD)

- **Brand names**: the model emits raw classes (`bartercard_home`); `app/config.py`
  `BRAND_DISPLAY` maps them to clean names and collapses `_home/_away` kits.
- **OBB penalty** is `1.0` (the model is horizontal-box). Train an OBB model and
  set it in `visibility.py` to discount angle-skewed logos.
- Not yet implemented (architected for, but out of scope): scene classification
  (play/replay/ad-break), OCR text logos, LED-board cycling, multi-tenant auth,
  real-time/livestream ingestion.
