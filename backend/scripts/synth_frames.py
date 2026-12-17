#!/usr/bin/env python3
"""Synthetic frames (docs/design/16): a club's sponsor logos drawn onto the
players of real broadcast frames, with COCO labels (positive boxes + ignore masks),
review sheets and realism statistics against real crops.

Each video is first profiled without labels (OUT/profiles/<video>.json: CRF
calibrated on its keyframes, ink colour and contrast of its real kit prints;
design/16 §2.8), unless --no-profile.

Writes OUT/images/*.jpg, OUT/ignore/*.png (ignore mask per image),
OUT/annotations.json (COCO; ignore pieces are iscrowd=1 with RLE masks),
OUT/review/ (frames with boxes and ignore tint) and OUT/review/compare/
(synthetic next to real logos at the same pixel scale, per brand, in context,
erased prints before and after, with metrics.json: design/16 §5.2; the sheets
the visual reviewer reads), and OUT/summary.json. No model is trained here.

Usage (from backend/):
    python scripts/synth_frames.py                       # clips A D E G H, a frame every 2 s
    python scripts/synth_frames.py --every-sec 1 --max-frames 40
    python scripts/synth_frames.py --every-sec 0.5 --renders 6 --workers 6 --out ...   # a training set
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
from app.generic.synth import coco, compare, jobs, people, realism  # noqa: E402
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


def cut(img: np.ndarray, box, pad: float) -> np.ndarray:
    """`box` (x0, y0, x1, y1) grown by `pad` x its long side on each side."""
    x0, y0, x1, y1 = box
    m = pad * max(x1 - x0, y1 - y0)
    return img[max(0, int(y0 - m)):int(y1 + m) + 1, max(0, int(x0 - m)):int(x1 + m) + 1]


def real_crops(folder: Path, clips_dir: Path) -> list[compare.Crop]:
    """E0's real logo crops (old detector, conf >= 0.5) with their context
    cut from the clip frame they came from."""
    import cv2

    meta, params = folder / "crops.json", folder / "crops_params.json"
    if not meta.exists():
        return []
    names = json.loads(params.read_text())["clips"] if params.exists() else {}
    rows = json.loads(meta.read_text())
    out = []
    for clip in sorted({r["clip"] for r in rows}):
        video = clips_dir / names.get(clip, "")
        cap = cv2.VideoCapture(str(video)) if video.is_file() else None
        for r in [r for r in rows if r["clip"] == clip]:
            ctx = None
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
                ok, bgr = cap.read()
                ctx = cut(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), r["box"], 1.0) if ok else None
            img = np.asarray(Image.open(folder / "crops" / r["file"]).convert("RGB"))
            tag = Path(names[clip]).stem.split("_")[0] if clip in names else clip
            out.append(compare.Crop(img, r["short_px"], r["label"], tag, ctx))
        if cap is not None:
            cap.release()
    return out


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
    ap.add_argument("--renders", type=int, default=1,
                    help="renders per sampled frame, each with its own draws (layout, inks, chain)")
    ap.add_argument("--workers", type=int, default=0, help="render processes; 0 = in this process")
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
    if args.kit not in pack.kits:
        sys.exit(f"{args.club} has no kit {args.kit!r}; kits: {', '.join(pack.kits)}")
    logos = {k: [G.load_logo(base / f) for f in files if not image_problem(base / f)]
             for k, files in pack.artwork_on(args.kit).items()}
    seg = YOLO(resolve_weights(s.generic_synth_frame_seg_model))
    pose = YOLO(resolve_weights(s.generic_synth_frame_pose_model))
    dev = pick_device()

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "review").mkdir(exist_ok=True)
    (args.out / "ignore").mkdir(exist_ok=True)
    images, anns, crops, chains = [], [], [], Counter()
    syn_crops, erase_pairs = [], []
    sizes, sizes_in, visible, slots_seen, weak, faint = [], [], [], Counter(), 0, 0
    ignore_share = []
    detect = lambda bgr: people.detect_people(bgr, seg, pose, dev, s.generic_synth_frame_imgsz,  # noqa: E731
                                              s.generic_synth_frame_conf, s.generic_synth_frame_ignore_conf)
    profiles, drawn = {}, {v.name: [] for v in args.videos}
    for video in args.videos:
        if args.no_profile:
            break
        path = args.out / "profiles" / f"{video.stem}.json"
        prof = R.Profile.load(path) if path.exists() else R.build(
            video, frames(video, s.generic_synth_profile_every_sec), detect, s)
        prof.save(path)
        profiles[video.name] = prof
        print(f"  profile {video.name}: crf {prof.crf}, {len(prof.prints)} real prints on {prof.shirts} shirts")

    def todo():
        """Jobs, detected lazily (the detector stays in this process)."""
        n = 0
        for video in args.videos:
            tag = video.stem.split("_")[0]
            for fno, bgr in frames(video, args.every_sec):
                if args.max_frames and n >= args.max_frames:
                    return
                n += 1
                ppl, extra = detect(bgr)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                for k in range(args.renders):
                    name = f"{tag}_{fno:05d}" + (f"_r{k}" if args.renders > 1 else "") + ".jpg"
                    yield jobs.Job(name, video.name, fno, rgb, ppl, extra,
                                   jobs.job_seed(args.seed, video.name, fno, k))

    def collect(job: jobs.Job, d: jobs.Done) -> None:
        nonlocal weak, faint
        out, labels, tag = d.image, d.labels, d.name.split("_")[0]
        weak += d.weak
        faint += d.faint
        drawn[d.video] += d.drawn
        chains[d.chain["codec"]] += 1
        for box in d.erased[:3]:                      # a few erased prints per frame, before / after
            erase_pairs.append((cut(job.rgb, box, 0.3), cut(out, box, 0.3), tag))
        Image.fromarray(out).save(args.out / "images" / d.name, quality=95)
        Image.fromarray(d.ignore.astype(np.uint8) * 255).save(args.out / "ignore" / d.name.replace(".jpg", ".png"))
        ignore_share.append(float(d.ignore.mean()))
        iid = len(images) + 1
        h, w = out.shape[:2]
        images.append({"id": iid, "file_name": d.name, "width": w, "height": h, "video": d.video,
                       "frame": d.frame, "people": len(job.people), "unused_persons": len(job.extra),
                       "chain": d.chain})
        for ig in coco.ignore_annotations(d.ignore):
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1, **ig})
        for lb in labels:
            x0, y0, x1, y1 = lb.box
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1,
                         "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0),
                         "iscrowd": 0, "brand": lb.brand, "slot": lb.slot,
                         "visible": round(lb.visible, 3), "ink": round(lb.ink, 1),
                         "contrast": lb.contrast, "blur": round(lb.blur, 2), "inkSource": lb.ink_source})
            short = min(x1 - x0, y1 - y0)
            sizes.append(short)
            sizes_in.append(short * s.generic_synth_model_input_px / max(w, h))
            visible.append(lb.visible)
            slots_seen[lb.slot] += 1
            c = cut(out, lb.box, 0.1)
            if min(c.shape[:2]) >= 6:
                crops.append((short, c))
                syn_crops.append(compare.Crop(c, short, lb.brand, tag, cut(out, lb.box, 1.0)))
        if len(images) <= 8:
            review(out, labels, d.ignore).save(args.out / "review" / f"frame_{d.name}", quality=90)
        print(f"  {d.name}: {len(job.people)} people (+{len(job.extra)} unused), {len(labels)} logos, "
              f"ignore {100 * d.ignore.mean():.1f} % of the frame", flush=True)

    ctx = (pack, slots, args.kit, logos, s, profiles)
    if args.workers <= 0:
        jobs.init(*ctx)
        for job in todo():
            collect(job, jobs.run(job))
    else:
        import multiprocessing as mp
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=jobs.init, initargs=(*ctx, True)) as pool:
            pending = {}
            for job in todo():
                pending[pool.submit(jobs.run, job)] = job
                while len(pending) >= 2 * args.workers:   # bounded: frames and masks are large
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for f in done:
                        collect(pending.pop(f), f.result())
            for f in list(pending):
                collect(pending.pop(f), f.result())
    (args.out / "annotations.json").write_text(json.dumps(
        {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "logo"}],
         "info": {"design": "docs/design/16", "club": args.club, "kit": args.kit, "seed": args.seed,
                  "renders": args.renders}}))
    real_c = real_crops(args.real, CLIPS)
    real = [(c.short_px, c.image) for c in real_c]
    cmp_dir = args.out / "review" / "compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    for kind, pages in (("brands", compare.brand_sheets(syn_crops, real_c)),
                        ("context", compare.context_sheets(syn_crops, real_c)),
                        ("erase", compare.erase_sheets(erase_pairs))):
        for i, pg in enumerate(pages, 1):
            pg.save(cmp_dir / f"{kind}_{i:02d}.jpg", quality=92)
    (cmp_dir / "metrics.json").write_text(json.dumps(compare.metrics(syn_crops, real_c), indent=1))
    pct = lambda a: [round(float(v), 1) for v in np.percentile(a, [10, 50, 90])] if len(a) else []  # noqa: E731
    summary = {
        "frames": len(images), "logos": len(sizes), "weakPrintsIgnored": weak,
        "fadedByChainIgnored": faint,
        "ignorePieces": sum(a["iscrowd"] for a in anns),
        "ignoreShareOfFrame": [round(float(v), 4) for v in np.percentile(ignore_share, [10, 50, 90])]
        if ignore_share else [],
        "logoShortPx": pct(sizes), "logoShortPxAtModelInput": pct(sizes_in),
        "visible": pct(visible), "slots": dict(slots_seen), "chains": dict(chains),
        "realism": {"synthetic": realism.by_size(crops), "real": realism.by_size(real),
                    "note": "medians per logo short side, low-saturation shirts only (realism.by_size)"},
        "videos": [v.name for v in args.videos], "everySec": args.every_sec, "renders": args.renders,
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


if __name__ == "__main__":
    sys.exit(main())
