#!/usr/bin/env python3
"""Synthetic frames (docs/design/16): a club's sponsor logos drawn onto the
players of real broadcast frames, with COCO labels (positive boxes + ignore masks),
review sheets and realism statistics against real crops.

Each video is first profiled without labels (OUT/profiles/<video>.json: CRF
calibrated on its keyframes, ink colour and contrast of its real kit prints;
design/16 §2.8), unless --no-profile.

Writes OUT/images/*.jpg, OUT/ignore/*.png (ignore mask per image),
OUT/annotations.json (COCO; ignore pieces are iscrowd=1 with RLE masks),
OUT/review/ (frames with boxes and ignore tint, synthetic vs real crop sheet)
and OUT/summary.json. No model is trained here.

Usage (from backend/):
    python scripts/synth_frames.py                       # clips A D E G H, a frame every 2 s
    python scripts/synth_frames.py --every-sec 1 --max-frames 40
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import DATA_ROOT, REGISTRY_DIR, REPO_ROOT, get_settings, resolve_weights  # noqa: E402
from app.generic import gallery as G  # noqa: E402
from app.generic.registry import load_registry  # noqa: E402
from app.generic.registry.validator import image_problem  # noqa: E402
from app.generic.synth import coco, degrade, frame_render, people, realism  # noqa: E402
from app.generic.synth import profile as R  # noqa: E402

# The diagnosis clips (design/14). Clips C and F stay out: held back for evaluation.
CLIPS = REPO_ROOT.parent / "bradford_bulls_deliverables" / "artifacts" / "client_verification_2026-10-28" / "clips"
DEFAULT = ["clipA_196-222_logo_dense.mp4", "clipD_3674-3700_steady.mp4", "clipE_5185-5211_best.mp4",
           "clipG_sthelens_sFgakTDb1e0_191-217.mp4", "clipH_doncaster_gb2etlBnsFs_215-241.mp4"]


def frames(path: Path, every_sec: float):
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(every_sec * fps))
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i, bgr
        i += 1
    cap.release()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videos", nargs="+", type=Path, default=[CLIPS / f for f in DEFAULT])
    ap.add_argument("--every-sec", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all sampled frames")
    ap.add_argument("--club", default="bradford_bulls")
    ap.add_argument("--kit", default="home")
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "datasets" / "synth_frames_2026-12-09")
    ap.add_argument("--real", type=Path, default=DATA_ROOT / "results" / "e0_2026-12-09",
                    help="E0 folder with crops/ (real crops for the realism check)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-profile", action="store_true",
                    help="settings ranges instead of each video's render profile (design/16 §2.8)")
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    from app.models_zoo.registry import device as pick_device

    s = get_settings()
    reg = load_registry(REGISTRY_DIR)
    entry = reg.club_entry(args.club)
    if entry is None:
        sys.exit(f"no club pack {args.club!r}")
    pack, base = entry.pack, entry.base_dir
    slots = reg.slots_for(pack)
    logos = {k: [G.load_logo(base / f) for f in b.logos if not image_problem(base / f)]
             for k, b in pack.brands.items()}
    seg = YOLO(resolve_weights(s.generic_synth_frame_seg_model))
    pose = YOLO(resolve_weights(s.generic_synth_frame_pose_model))
    dev = pick_device()
    rng = np.random.default_rng(args.seed)

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "review").mkdir(exist_ok=True)
    (args.out / "ignore").mkdir(exist_ok=True)
    images, anns, crops, chains = [], [], [], Counter()
    sizes, sizes_in, visible, slots_seen, weak = [], [], [], Counter(), 0
    ignore_share = []
    detect = lambda bgr: people.detect_people(bgr, seg, pose, dev, s.generic_synth_frame_imgsz,  # noqa: E731
                                              s.generic_synth_frame_conf, s.generic_synth_frame_ignore_conf)
    profiles, drawn = {}, {}
    for video in args.videos:
        prof = None
        if not args.no_profile:
            path = args.out / "profiles" / f"{video.stem}.json"
            prof = R.Profile.load(path) if path.exists() else R.build(
                video, frames(video, s.generic_synth_profile_every_sec), detect, s)
            prof.save(path)
            profiles[video.name] = prof
            print(f"  profile {video.name}: crf {prof.crf}, {len(prof.prints)} real prints on {prof.shirts} shirts")
        drawn[video.name] = []
        for fno, bgr in frames(video, args.every_sec):
            if args.max_frames and len(images) >= args.max_frames:
                break
            ppl, extra = detect(bgr)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            r = frame_render.render_frame(rgb, ppl, extra, pack, slots, args.kit, logos, rng, s, prof)
            labels = [lb for lb in r.labels if lb.kind == "logo"]
            weak += len(r.labels) - len(labels)
            out, info = degrade.broadcast(r.frame, rng, s, prof.crf if prof else None)
            for lb, (x0, y0, st) in zip(r.labels, r.strokes):     # contrast after the chain
                if lb.kind == "logo":
                    hh, ww = st.shape
                    got = R.print_contrast(out[y0:y0 + hh, x0:x0 + ww], st, ~r.ignore[y0:y0 + hh, x0:x0 + ww])
                    if got:
                        drawn[video.name].append((min(lb.box[2] - lb.box[0], lb.box[3] - lb.box[1]), got[0]))
            chains[info["codec"]] += 1
            name = f"{video.stem.split('_')[0]}_{fno:05d}.jpg"
            Image.fromarray(out).save(args.out / "images" / name, quality=95)
            Image.fromarray(r.ignore.astype(np.uint8) * 255).save(args.out / "ignore" / name.replace(".jpg", ".png"))
            ignore_share.append(float(r.ignore.mean()))
            iid = len(images) + 1
            h, w = out.shape[:2]
            images.append({"id": iid, "file_name": name, "width": w, "height": h, "video": video.name,
                           "frame": fno, "people": len(ppl), "unused_persons": len(extra), "chain": info})
            for ig in coco.ignore_annotations(r.ignore):
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1, **ig})
            for lb in labels:
                x0, y0, x1, y1 = lb.box
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1,
                             "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0),
                             "iscrowd": 0, "brand": lb.brand, "slot": lb.slot,
                             "visible": round(lb.visible, 3), "ink": round(lb.ink, 1),
                             "contrast": lb.contrast})
                short = min(x1 - x0, y1 - y0)
                sizes.append(short)
                sizes_in.append(short * s.generic_synth_model_input_px / max(w, h))
                visible.append(lb.visible)
                slots_seen[lb.slot] += 1
                m = 0.1 * max(x1 - x0, y1 - y0)
                c = out[max(0, int(y0 - m)):int(y1 + m) + 1, max(0, int(x0 - m)):int(x1 + m) + 1]
                if min(c.shape[:2]) >= 6:
                    crops.append((short, c))
            if len(images) <= 8:
                review(out, labels, r.ignore).save(args.out / "review" / f"frame_{name}", quality=90)
            print(f"  {name}: {len(ppl)} people (+{len(extra)} unused), {len(labels)} logos, "
                  f"ignore {100 * r.ignore.mean():.1f} % of the frame")
    (args.out / "annotations.json").write_text(json.dumps(
        {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "logo"}],
         "info": {"design": "docs/design/16", "club": args.club, "kit": args.kit, "seed": args.seed}}))
    meta = args.real / "crops.json"
    real = ([(c["short_px"], np.asarray(Image.open(args.real / "crops" / c["file"]).convert("RGB")))
             for c in json.loads(meta.read_text())] if meta.exists() else [])
    sheet([c for _, c in crops], [c for _, c in real]).save(args.out / "review" / "compare.jpg", quality=90)
    pct = lambda a: [round(float(v), 1) for v in np.percentile(a, [10, 50, 90])] if len(a) else []  # noqa: E731
    summary = {
        "frames": len(images), "logos": len(sizes), "weakPrintsIgnored": weak,
        "ignorePieces": sum(a["iscrowd"] for a in anns),
        "ignoreShareOfFrame": [round(float(v), 4) for v in np.percentile(ignore_share, [10, 50, 90])]
        if ignore_share else [],
        "logoShortPx": pct(sizes), "logoShortPxAtModelInput": pct(sizes_in),
        "visible": pct(visible), "slots": dict(slots_seen), "chains": dict(chains),
        "realism": {"synthetic": realism.by_size(crops), "real": realism.by_size(real),
                    "note": "medians per logo short side, low-saturation shirts only (realism.by_size)"},
        "videos": [v.name for v in args.videos], "everySec": args.every_sec,
        "profiles": {name: {"crf": p.crf, "realPrints": len(p.prints), "shirts": p.shirts, "frames": p.frames,
                            "contrast": {"real": R.contrast_by_size([(q.short_px, q.contrast) for q in p.prints]),
                                         "drawnAfterChain": R.contrast_by_size(drawn[name])}}
                     for name, p in profiles.items()},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


def review(frame: np.ndarray, labels, ignore: np.ndarray) -> Image.Image:
    """Positives boxed green, the ignore mask tinted red."""
    a = frame.astype(np.float32)
    a[ignore] = 0.6 * a[ignore] + 0.4 * np.array([255, 0, 0])
    im = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for lb in labels:
        d.rectangle(lb.box, outline=(0, 255, 0), width=2)
    return im


def sheet(synthetic: list[np.ndarray], real: list[np.ndarray], n: int = 48, cell: int = 64) -> Image.Image:
    """Left: synthetic logo crops, right: real broadcast crops, `n` each."""
    cols = 8
    rows = (n + cols - 1) // cols
    out = Image.new("RGB", (2 * cols * cell + 24, rows * cell + 20), (24, 24, 24))
    d = ImageDraw.Draw(out)
    d.text((4, 4), "synthetic (drawn on real players)", fill=(230, 230, 230))
    d.text((cols * cell + 28, 4), "real broadcast crops", fill=(230, 230, 230))
    for side, group in ((0, synthetic), (1, real)):
        pick = [group[int(i)] for i in np.linspace(0, len(group) - 1, min(n, len(group)))] if group else []
        for i, c in enumerate(pick):
            t = Image.fromarray(c)
            t.thumbnail((cell - 4, cell - 4))
            x = side * (cols * cell + 24) + (i % cols) * cell
            out.paste(t, (x + (cell - t.width) // 2, 20 + (i // cols) * cell + (cell - t.height) // 2))
    return out


if __name__ == "__main__":
    sys.exit(main())
