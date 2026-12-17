# training

Train the sponsor-logo detector (YOLO26 here; RF-DETR via
`train_colab_rfdetr.ipynb`; RF-DETR on synthetic frames only via
`train_colab_synth_rfdetr.ipynb`), plus dataset tools (`merge_home_away.py`,
`resplit_data.py`).

Datasets and runs are **not** in git. All paths come from `_paths.py`:

| What | Default location (`LOGOLENS_DATA_DIR` overrides the root) |
|---|---|
| Roboflow COCO export | `bradford_bulls_data/datasets/logo-dataset/` |
| YOLO dataset (`data.yaml`) | `bradford_bulls_data/datasets/logo_detection/` |
| Training runs | `bradford_bulls_data/models/logo_detection_runs/<name>/` |

## Pipeline

```
conda activate bradford_bulls          # has ultralytics + ffmpeg + cv2
cd training

python prepare_data.py                 # COCO -> YOLO, clip-aware split -> <DATA_ROOT>/datasets/logo_detection
python train.py                        # yolo26m @ imgsz 1280
```

On Windows you can use `train.bat ...` instead of `python train.py ...`.

## Train chỉ trên dữ liệu synthetic (Colab T4)

`train_colab_synth_rfdetr.ipynb` train RF-DETR Small 896 trên frame synthetic (docs/design/16), rồi đo trên tập Roboflow thật, gộp mọi brand thành lớp `logo`: AP và recall theo cỡ logo. Tập synthetic sinh trên Mac (từ `backend/`):

```
python scripts/synth_frames.py --every-sec 0.5 --renders 6 --workers 6 --out <DATA_ROOT>/datasets/synth_train_2026-12-10
python scripts/synth_export_rfdetr.py --src <DATA_ROOT>/datasets/synth_train_2026-12-10 --valid clipG --zip
```

Upload file zip lên Drive (`MyDrive/bradford_synth/`) rồi chạy notebook. Notebook chạy được cả trong VS Code (extension Google Colab), nhưng code vẫn chạy trên máy Colab: dữ liệu phải nằm trên Drive hoặc ở một link tải được.

## Phân loại brand chỉ bằng logo synthetic (docs/design/15)

`train_brand_classifier.py` train ConvNeXt-Tiny (và một linear head trên SigLIP 2) trên mẫu của `backend/scripts/synth_kit_paste.py`, rồi đo trên crop thật đã gán nhãn. Có nhánh train bằng crop thật (2 fold theo nguồn video) để so sánh. Số bước train cố định, không chọn model theo tập thử.

```
python train_brand_classifier.py --synth <DATA_ROOT>/datasets/<tập synth>/samples \
    --real <DATA_ROOT>/results/<crop thật> --out <DATA_ROOT>/models/runs/<tên>
```

`--real` là thư mục có `crops.json` (`label`, `file`, `source`) và `crops/`. Kết quả ghi vào `report.json`.

## prepare_data.py

Converts `<DATA_ROOT>/datasets/logo-dataset/train/_annotations.coco.json` (COCO)
into YOLO format under `<DATA_ROOT>/datasets/logo_detection/{train,val}/{images,labels}`
and writes its `data.yaml`.

- **Clip-aware split**: whole clips go to train or val (never split a clip), so
  near-duplicate frames don't leak across the split and inflate val mAP.
- **Seed search**: with ~30 tiny, imbalanced clips, it tries many splits and
  picks the one that keeps each logo's instances mostly on the train side, so
  every class is actually learnable. Override with `--seed`.
- Keeps `category_id == YOLO class index` (Roboflow's class 0 `Bradford-Bulls`
  is an unused placeholder; 17 real logo classes follow).

## train.py

yolo26m @ imgsz 1280 with small-object/small-dataset friendly settings
(cos_lr, close_mosaic, no vertical flip). Outputs to `<DATA_ROOT>/models/logo_detection_runs/<name>/weights/best.pt`.

## Caveats for this dataset (281 imgs / 1099 boxes / 17 classes)

- **Severe class imbalance**: `klg_home` ~197 boxes down to `aon_away`/`cch_home`
  ~4. The 3 rarest logos (`aon_away`, `cch_home`, `chadlaw_home`, <10 train
  instances) will not learn reliably — collect more crops for them. The
  track-propagation trick (annotate a logo once, propagate across the tracked
  player) is the cheapest way to grow these.
- Judge the model on the **common logos** + **false-positive rate**, not the
  rare-class AP.
- Validation has no instances of the rarest classes by design (too few to both
  train and validate).
