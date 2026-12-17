#!/usr/bin/env python3
"""E0 go/no-go (plan docs/design/11 Phase 0): day-0 brand recognition from logo files only.

Crops: high-confidence detections of the specialist detector in the per-frame
dumps of doc 01 (clips A D E G H), every 15th frame (2 fps). Gallery: the club's
logo files from the registry, plain and broadcastised. Matchers: frozen SigLIP
(v1, v2) and Apple Vision OCR, alone and combined. Candidate sets from the
registry: every brand on the kit ("open") or only brands in the crop's coarse
region ("region", region of the true brand = an oracle for a perfect region
step). Writes report.json / report.md / sheets to the output folder.

Usage (from backend/):
    python scripts/e0_constrained.py                    # defaults below
    python scripts/e0_constrained.py --out DIR --models google/siglip2-base-patch16-naflex
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
from app.config import DATA_ROOT, REGISTRY_DIR, REPO_ROOT, get_settings  # noqa: E402
from app.generic import gallery as G  # noqa: E402
from app.generic import artefacts as artefacts_mod  # noqa: E402
from app.generic.artefacts import club_galleries  # noqa: E402
from app.generic import ocr  # noqa: E402
from app.generic.evaluate import (Crop, crops_to_json, frame_size, match_fact,  # noqa: E402
                                  sample_crops, summarise)  # noqa: E402
from app.generic.matcher_b0 import Embedder, Gallery, decide, match_normalise  # noqa: E402
from app.generic.registry import load_registry  # noqa: E402
from app.generic.synth import kit_paste  # noqa: E402
from app.models_zoo.registry import resolve_device  # noqa: E402

DUMPS = DATA_ROOT / "results" / "doc01_ingest_2026-11-27" / "dets"
CLIPS = REPO_ROOT.parent / "bradford_bulls_deliverables" / "artifacts" / "client_verification_2026-10-28" / "clips"
CLIP_FILES = {"A": "clipA_196-222_logo_dense.mp4", "D": "clipD_3674-3700_steady.mp4",
              "E": "clipE_5185-5211_best.mp4", "G": "clipG_sthelens_sFgakTDb1e0_191-217.mp4",
              "H": "clipH_doncaster_gb2etlBnsFs_215-241.mp4"}
MODELS = ["google/siglip-base-patch16-224", "google/siglip2-base-patch16-naflex"]
# the configuration design/14 reports (fixed before the run, not picked from it)
HEADLINE = "siglip2-base-patch16-naflex|broadcast|image|pose~soft"


def load_crops(out: Path, every_n: int, min_conf: float, pad: float) -> list[Crop]:
    """Crops of every clip, cached in OUT. The crop list, crop OCR and crop
    embeddings are all keyed by these parameters: a mismatch with the cache stops
    the run instead of silently reusing crops cut another way."""
    meta = out / "crops.json"
    params = {"every_n": every_n, "min_conf": min_conf, "pad": pad, "clips": CLIP_FILES}
    pfile = out / "crops_params.json"
    if meta.exists():
        if pfile.exists() and json.loads(pfile.read_text()) != params:
            sys.exit(f"{out} holds crops cut with {pfile.read_text()}; use another --out")
        pfile.write_text(json.dumps(params))
        return [Crop(**d) for d in json.loads(meta.read_text())]
    pfile.write_text(json.dumps(params))
    crops: list[Crop] = []
    for clip, fname in CLIP_FILES.items():
        got = sample_crops(DUMPS / f"{clip}.json", CLIPS / fname, clip, out / "crops",
                           every_n, min_conf, pad)
        print(f"  clip {clip}: {len(got)} crops")
        crops += got
    meta.write_text(json.dumps(crops_to_json(crops)))
    return crops


def build_galleries(reg, club_id: str, kit: str, s):
    """brand -> plain renders, brand -> broadcast renders, the brands without
    artwork, and the kit background colours used (app.generic.artefacts)."""
    gal = club_galleries(reg.club_entry(club_id), sorted(reg.candidates(club_id, kit)), s)
    for f in gal.skipped_files:
        print(f"  skip {f}: unreadable (see registry_validate)")
    return gal.plain, gal.renders, gal.no_artwork, gal.colours


def _cached(path: Path, make) -> dict:
    """npz cache of embeddings (crops and renders are deterministic)."""
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    data = make()
    np.savez(path, **data)
    return data


def contact_sheet(out: Path, crops: list[Crop], captions: list[str], name: str,
                  cols: int = 10, cell: int = 128) -> None:
    rows = (len(crops) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 26)), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for i, (c, cap) in enumerate(zip(crops, captions)):
        im = Image.open(out / "crops" / c.file).convert("RGB")
        im.thumbnail((cell, cell))
        x, y = (i % cols) * cell, (i // cols) * (cell + 26)
        sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        d.text((x + 2, y + cell + 1), f"{i} {cap}"[:22], fill=(255, 255, 0))
        d.text((x + 2, y + cell + 13), f"{c.clip} {c.short_px:.0f}px", fill=(180, 180, 180))
    sheet.save(out / name, quality=90)


def main() -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "results" / "e0_2026-12-09")
    ap.add_argument("--club", default="bradford_bulls")
    ap.add_argument("--kit", default="home", help="kit worn in all dump clips (all are home)")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--every-n", type=int, default=15)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--audit", type=int, default=100, help="random crops on the label-audit sheet")
    ap.add_argument("--norm-min-crops", type=int, default=30,
                    help="per-match normalisation variant (+norm); measured regardless of the "
                         "GENERIC_MATCH_NORM_MIN_CROPS default")
    ap.add_argument("--galleries", nargs="+", default=["plain", "broadcast"],
                    choices=["plain", "broadcast", "kitpaste", "broadcast+kitpaste"],
                    help="reference galleries to measure; kitpaste = logos printed on the kit's "
                         "fabric (design/15)")
    ap.add_argument("--facts", nargs="*", default=["G", "H"],
                    help="clips with OUT/facts_<clip>.json (pose zone per detection) for the "
                         "region-from-pose candidate set")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    print("crops ...")
    crops = load_crops(out, args.every_n, args.min_conf, s.generic_crop_pad)
    images = [Image.open(out / "crops" / c.file).convert("RGB") for c in crops]
    reg = load_registry(REGISTRY_DIR)
    plain, bcast, missing, plain_colours = build_galleries(reg, args.club, args.kit, s)
    brands = sorted(bcast)
    galleries = {"plain": plain, "broadcast": bcast}
    if "kitpaste" in args.galleries or "broadcast+kitpaste" in args.galleries:
        print("kit-pasted views (design/15) ...")
        # the fabric of the kit worn in these clips (a Fixture Pack gives it per match)
        kp, fabric = kit_paste.club_kit_views(reg.club_entry(args.club), brands, s, kits=[args.kit])
        print(f"  fabric: {fabric}; brands without a printable view: "
              f"{sorted(set(brands) - set(kp))}")
        galleries["kitpaste"] = {b: kp.get(b, []) for b in brands}
    print(f"{len(crops)} crops; {len(brands)} brands with artwork; no artwork: {missing}")
    print(f"backgrounds: {plain_colours}")
    # gallery cache key part: the artwork bytes and the code that renders them
    entry = reg.club_entry(args.club)
    art = hashlib.sha1(Path(G.__file__).read_bytes() + Path(artefacts_mod.__file__).read_bytes()
                       + Path(kit_paste.__file__).read_bytes()
                       + (Path(kit_paste.__file__).parent / "view_pose.py").read_bytes()
                       + (Path(kit_paste.__file__).parent / "print_on.py").read_bytes())
    for b in brands:
        for f in entry.pack.brands[b].logos:
            fp = entry.base_dir / f
            art.update(fp.read_bytes() if fp.is_file() else b"")
    art_digest = art.hexdigest()
    # the kit pictures and the per-brand print surfaces (their photos included)
    surfaces = {name: {b: p.model_dump() for b, p in k.print_on.items()} for name, k in entry.pack.kits.items()}
    pictures = [img.file for k in entry.pack.kits.values() for img in k.images]
    pictures += sorted({w.file for k in entry.pack.kits.values() for p in k.print_on.values() for w in p.windows})
    kit_digest = hashlib.sha1(json.dumps(surfaces, sort_keys=True).encode()
                              + b"".join((entry.base_dir / f).read_bytes() for f in pictures)).hexdigest()

    # OCR: words per brand from names + logo files, text per crop
    words, crop_texts = {}, [[] for _ in crops]
    if ocr.available():
        print("ocr ...")
        club = reg.club(args.club)
        for b in brands:
            logo_texts = ocr.recognise(plain[b][:: max(1, len(plain[b]) // 2)], upscale=1)
            words[b] = ocr.brand_words(club.brands[b].name, logo_texts)
        words = ocr.distinct_words(words)
        cache = out / "crop_ocr.json"
        if cache.exists():
            crop_texts = json.loads(cache.read_text())
        else:
            crop_texts = ocr.recognise(images)
            cache.write_text(json.dumps(crop_texts))
    ocr_scores = [ocr.text_scores(t, words) for t in crop_texts]

    # candidate sets
    open_set = [list(brands)] * len(crops)
    region_set = []
    for c in crops:
        regions = reg.regions_of(args.club, args.kit, c.label)
        region_set.append([b for b in reg.region_candidates(args.club, args.kit, regions) if b in brands]
                          or list(brands))
    has_art = [c.label in brands for c in crops]
    # G0 scope (design/11): logos whose true brand sits on the shirt front or back
    chest_back = [bool(reg.regions_of(args.club, args.kit, c.label) & {"shirt_front", "shirt_back"})
                  for c in crops]
    # region from the POSE zone the pipeline gave the same detection (clips with facts only)
    pose_set: list[list[str] | None] = [None] * len(crops)
    for clip in args.facts:
        fp = out / f"facts_{clip}.json"
        if not fp.exists():
            continue
        facts = json.loads(fp.read_text())
        w, h = frame_size(CLIPS / CLIP_FILES[clip])
        for i, c in enumerate(crops):
            if c.clip != clip:
                continue
            f = match_fact(c, facts, w, h)
            if f is not None:
                regions = reg.regions_for_zone(args.club, f["zone"])
                pose_set[i] = [b for b in reg.region_candidates(args.club, args.kit, regions)
                               if b in brands] or list(brands)
    n_pose = sum(p is not None for p in pose_set)
    print(f"region from pose: {n_pose} crops matched to a pipeline fact with a zone")

    results, sheets, raw_by = {}, {}, {}
    device = resolve_device(s.device)
    for model in args.models:
        tag = model.split("/")[-1]
        print(f"embed {tag} on {device} ...")
        emb = Embedder(model, device=device)
        crop_e = _cached(out / f"emb_{tag}_crops.npz", lambda: {"x": emb.embed(images)})["x"]
        cfg = hashlib.sha1(json.dumps([s.generic_gallery_sizes_px, s.generic_gallery_per_size,
                                       s.generic_gallery_mono, s.generic_gallery_motion, s.generic_gallery_cast,
                                       s.generic_gallery_min_visible, s.generic_gallery_mono_max_solidity,
                                       plain_colours, brands, art_digest]).encode()).hexdigest()[:8]
        synth_cfg = hashlib.sha1(json.dumps([cfg, s.generic_synth_bend_max, s.generic_synth_fold_amp,
                                             s.generic_synth_fold_shade, s.generic_synth_print_visible,
                                             s.generic_synth_views_per_size, s.generic_crop_pad, args.kit,
                                             s.generic_synth_logo_width, s.generic_synth_patches_per_picture,
                                             s.generic_synth_fabric_colour_tol, s.generic_synth_sizes_px,
                                             s.generic_synth_roll_sd_deg, s.generic_synth_roll_wide_share,
                                             s.generic_synth_roll_max_deg, s.generic_synth_yaw_max_deg,
                                             s.generic_synth_pitch_max_deg, s.generic_synth_view_focal,
                                             s.generic_synth_soften,
                                             kit_digest]
                                            ).encode()).hexdigest()[:8]
        embs = {}
        for gname in ("plain", "broadcast", "kitpaste"):
            if gname not in galleries:
                continue
            gal = galleries[gname]
            key = synth_cfg if gname == "kitpaste" else cfg
            embs[gname] = _cached(out / f"emb_{tag}_{gname}_{key}.npz",
                                  lambda gal=gal: {b: emb.embed(gal[b]) if gal[b] else
                                                   np.zeros((0, crop_e.shape[1]), np.float32)
                                                   for b in brands})
        if "broadcast+kitpaste" in args.galleries:
            embs["broadcast+kitpaste"] = {b: np.concatenate([embs["broadcast"][b], embs["kitpaste"][b]])
                                          for b in brands}
        for gname in args.galleries:
            ge = embs[gname]
            g = Gallery(brands, [ge[b] for b in brands])
            raw = g.scores(crop_e, top_k=s.generic_gallery_top_k)
            raw_by[(tag, gname)] = raw
            # normalisation per match (clip); labels are not used
            normed = raw.copy()
            for clip in sorted({c.clip for c in crops}):
                idx = [i for i, c in enumerate(crops) if c.clip == clip]
                normed[idx] = match_normalise(raw[idx], args.norm_min_crops)
            score_sets = [("", raw), ("+norm", normed)]
            for (hname, sc), (cname, cands) in itertools.product(
                    score_sets, (("open", open_set), ("region", region_set),
                                 ("pose", pose_set), ("open@pose", open_set),
                                 ("region~soft", region_set), ("pose~soft", pose_set))):
                if hname and cname.endswith("~soft"):
                    continue        # the penalty is in cosine units, z-scores are not
                variants = {"image": None, "image+ocr": s.generic_ocr_min_similarity}
                if gname == "broadcast":
                    variants |= {f"image+ocr@{t}": t for t in (0.7, 0.9)}
                if gname not in ("plain", "broadcast"):        # synthetic galleries: image only
                    variants = {"image": None}
                # "pose" and "open@pose" are scored on the crops with a pose zone only,
                # so the two are comparable (same crops, different candidate sets)
                in_scope = ([p is not None for p in pose_set] if "pose" in cname
                            else [True] * len(crops))
                for vname, thr in variants.items():
                    pen = (s.generic_prior_outside_penalty
                           if cname.endswith("~soft") and s.generic_prior_outside_penalty >= 0
                           else None)
                    ds = [decide(sc[i], brands, cands[i] or [],
                                 ocr_scores[i] if thr is not None else None,
                                 thr or 1.0, outside_penalty=pen) for i in range(len(crops))]
                    key = f"{tag}|{gname}{hname}|{vname}|{cname}"
                    preds = [d.brand for d in ds]
                    srcs = [d.source for d in ds]
                    results[key] = {
                        "all": summarise(crops, preds, srcs, in_scope),
                        "with_artwork": summarise(crops, preds, srcs,
                                                  [a and b for a, b in zip(has_art, in_scope)]),
                        "chest_back": summarise(crops, preds, srcs,
                                                [a and b and cb for a, b, cb
                                                 in zip(has_art, in_scope, chest_back)])}
                    sheets[key] = preds
                    print(f"  {key:62} top1={results[key]['with_artwork']['top1']}"
                          f"  chest/back={results[key]['chest_back']['top1']}")

    # sensitivity of the per-match normalisation (design/14 §5.5), open set, image only
    sweep = {}
    for (tag, gname), raw in raw_by.items():
        if gname != "broadcast":
            continue
        for min_crops in (0, 15, 30, 60, 120):
            for eps in (0.01, 0.02, 0.05):
                sc = raw.copy()
                for clip in sorted({c.clip for c in crops}):
                    idx = [i for i, c in enumerate(crops) if c.clip == clip]
                    sc[idx] = match_normalise(raw[idx], min_crops, eps) if min_crops else raw[idx]
                preds = [brands[int(j)] for j in sc.argmax(1)]
                r = summarise(crops, preds, ["image"] * len(crops), has_art)
                sweep[f"{tag}|min_crops={min_crops}|eps={eps}"] = {
                    "top1": r["top1"], "clip": {k: v["top1"] for k, v in r["clip"].items()}}
    for k, v in sweep.items():
        print(f"  sweep {k:58} top1={v['top1']}  {v['clip']}")

    # soft prior (design/14 §5.3): penalty for brands outside the candidate set, None = hard
    prior_sweep = {}
    pose_scope = [p is not None for p in pose_set]
    for (tag, gname), raw in raw_by.items():
        if gname != "broadcast":
            continue
        for cname, cands, scope in (("region", region_set, [True] * len(crops)),
                                    ("pose", pose_set, pose_scope)):
            for pen in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, None):
                ds = [decide(raw[i], brands, cands[i] or [], outside_penalty=pen)
                      for i in range(len(crops))]
                preds = [d.brand for d in ds]
                m = [a and b for a, b in zip(has_art, scope)]
                mcb = [a and b for a, b in zip(m, chest_back)]
                prior_sweep[f"{tag}|{cname}|penalty={pen}"] = {
                    "top1": summarise(crops, preds, ["image"] * len(crops), m)["top1"],
                    "chest_back": summarise(crops, preds, ["image"] * len(crops), mcb)["top1"]}
    for k, v in prior_sweep.items():
        print(f"  prior {k:58} top1={v['top1']}  chest/back={v['chest_back']}")

    # OCR alone (no image fallback)
    for cname, cands in (("open", open_set), ("region", region_set)):
        preds, srcs = [], []
        for i in range(len(crops)):
            ok = {b: v for b, v in ocr_scores[i].items()
                  if b in cands[i] and v >= s.generic_ocr_min_similarity}
            preds.append(max(ok, key=ok.get) if ok else None)
            srcs.append("ocr" if ok else "none")
        results[f"ocr-only|{cname}"] = {"all": summarise(crops, preds, srcs),
                                        "with_artwork": summarise(crops, preds, srcs, has_art)}

    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(crops), size=min(args.audit, len(crops)), replace=False))
    contact_sheet(out, [crops[i] for i in pick], [crops[i].label for i in pick], "audit_labels.jpg")
    (out / "audit_index.json").write_text(json.dumps([int(i) for i in pick]))
    best = max((k for k in results if k.count("|") == 3 and k.endswith("|open")),
               key=lambda k: results[k]["with_artwork"]["top1"] or 0)
    head = HEADLINE if HEADLINE in sheets else best
    wrong = [i for i, p in enumerate(sheets[head]) if p != crops[i].label and has_art[i]
             and (pose_set[i] is not None or "pose" not in head)]
    contact_sheet(out, [crops[i] for i in wrong[:200]],
                  [f"{crops[i].label}>{sheets[head][i]}" for i in wrong[:200]], "errors_headline.jpg")

    # abstention: reject when the winner's margin is small. Crops of brands with no
    # artwork stand in for "not one of our brands" (a proxy: few, one kit maker).
    reject = {}
    tag2, gname2 = HEADLINE.split("|")[0], HEADLINE.split("|")[1]
    if (tag2, gname2) in raw_by:
        raw = raw_by[(tag2, gname2)]
        pen = s.generic_prior_outside_penalty if s.generic_prior_outside_penalty >= 0 else None
        ds = [decide(raw[i], brands, pose_set[i] or open_set[i], outside_penalty=pen)
              for i in range(len(crops))]
        known = [i for i in range(len(crops)) if has_art[i] and pose_set[i] is not None]
        proxy = [i for i in range(len(crops)) if not has_art[i]]
        for q in (0.0, 0.5, 0.8, 0.9):
            thr = float(np.quantile([ds[i].margin for i in proxy], q)) if proxy and q else 0.0
            acc_ = [i for i in known if ds[i].margin > thr]
            reject[f"proxy_rejected={q}"] = {
                "margin": round(thr, 4), "kept": round(len(acc_) / len(known), 4),
                "correct_and_kept": round(sum(ds[i].brand == crops[i].label for i in acc_) / len(known), 4),
                "precision_kept": round(sum(ds[i].brand == crops[i].label for i in acc_) / len(acc_), 4)
                if acc_ else None, "proxy_n": len(proxy), "known_n": len(known)}
        for k, v in reject.items():
            print(f"  reject {k:24} {v}")

    report = {"crops": len(crops), "brands_with_artwork": brands, "no_artwork": missing,
              "words": words, "best": best, "settings": {
                  "sizes_px": s.generic_gallery_sizes_px, "per_size": s.generic_gallery_per_size,
                  "top_k": s.generic_gallery_top_k, "ocr_min_similarity": s.generic_ocr_min_similarity,
                  "every_n": args.every_n, "min_conf": args.min_conf, "kit": args.kit},
              "headline": HEADLINE, "results": results, "norm_sweep": sweep,
              "prior_sweep": prior_sweep, "reject_curve": reject}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"\nbest: {best}  -> {results[best]['with_artwork']['top1']}\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
