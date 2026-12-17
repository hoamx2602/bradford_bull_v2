#!/usr/bin/env python3
"""Train a brand classifier on synthetic kit logos and test it on real crops.

Question (docs/design/15): can a model trained only on logos printed on the kit
(scripts/synth_kit_paste.py) name the brand on real broadcast crops, and do
those samples add anything to real training crops?

Arms, all scored on the same real crops:
    zeroshot_broadcast, zeroshot_kitpaste  untrained SigLIP 2, nearest reference
    linear_synth     linear head on frozen SigLIP 2 embeddings of synthetic views
    cnn_synth        ConvNeXt-Tiny fine-tuned on synthetic views only
    cnn_real         same, fine-tuned on real crops (two folds by video source)
    cnn_synth_real   same, half of every epoch synthetic and half real

The schedule is fixed in advance: no epoch or setting is picked from test scores.

Usage (from training/, LOGOLENS_DATA_DIR set):
    python train_brand_classifier.py --synth DATA/datasets/<synth>/samples \
        --real DATA/results/<real crops> --out DATA/models/runs/<name>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from _paths import DATA_ROOT, REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "backend"))

SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CNN_ARMS = ("cnn_synth", "cnn_real", "cnn_synth_real")
ARMS = ("zeroshot_broadcast", "zeroshot_kitpaste", "linear_synth", *CNN_ARMS)


def block_of(source: str) -> str:
    """The stretch of video a crop comes from: crops of one stretch show the
    same players in the same light, so they are split and resampled together."""
    m = re.match(r"(clip_\d+_\d+-\d+)", source) or re.match(r"(stratum_\d+)_frame_\d+_(\d+m)", source)
    return "_".join(m.groups()) if m else source


def fold_of(source: str) -> int:
    """0 for short-clip frames, 1 for full-match samples: two different
    extractions of video, so a fold never trains on a neighbour of a test frame."""
    return 1 if source.startswith("stratum") else 0


def letterbox(im: Image.Image, size: int = SIZE) -> Image.Image:
    """`im` scaled into a square without changing its aspect, padded with its
    mean colour (a logo's shape is part of its identity)."""
    im = im.convert("RGB")
    f = size / max(im.size)
    w, h = max(1, round(im.width * f)), max(1, round(im.height * f))
    fill = tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(axis=0))
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(im.resize((w, h), Image.Resampling.BICUBIC), ((size - w) // 2, (size - h) // 2))
    return canvas


def scores(pred: np.ndarray, true: np.ndarray, classes: list[str]) -> dict:
    """Accuracy over crops, mean recall over the brands present, and per brand."""
    per = {c: (float((pred[true == i] == i).mean()), int((true == i).sum()))
           for i, c in enumerate(classes) if (true == i).any()}
    return {"n": int(len(true)), "accuracy": float((pred == true).mean()),
            "balanced": float(np.mean([r for r, _ in per.values()])), "per_brand": per}


def paired_ci(a: np.ndarray, b: np.ndarray, true: np.ndarray, blocks: list[str],
              n_boot: int = 2000, seed: int = 0) -> list[float]:
    """accuracy(a) - accuracy(b) with a 95 % block bootstrap interval."""
    idx: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(blocks):
        idx[k].append(i)
    d = (a == true).astype(float) - (b == true).astype(float)
    sums = np.array([d[v].sum() for v in idx.values()])
    ns = np.array([len(v) for v in idx.values()])
    pick = np.random.default_rng(seed).integers(len(sums), size=(n_boot, len(sums)))
    boot = sums[pick].sum(axis=1) / ns[pick].sum(axis=1)
    return [float(d.mean()), *(float(q) for q in np.quantile(boot, [0.025, 0.975]))]


class CropSet:
    """(tensor, class) of image files; `train` adds what a broadcast varies."""

    def __init__(self, items: list[tuple[Path, int]], train: bool):
        self.items, self.train, self._tf = items, train, None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        from torchvision.transforms import v2

        if self._tf is None:
            import torch
            last = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
            aug = [v2.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.8, 1.15), shear=6),
                   v2.RandomPerspective(0.2, p=0.3),
                   v2.ColorJitter(0.3, 0.3, 0.25, 0.02), v2.RandomGrayscale(0.05),
                   v2.RandomApply([v2.GaussianBlur(5, (0.1, 2.0))], 0.3),
                   v2.RandomApply([v2.JPEG((30, 90))], 0.5)] if self.train else []
            erase = [v2.RandomErasing(p=0.3, scale=(0.02, 0.2))] if self.train else []
            self._tf = v2.Compose(aug + last + erase)
        path, y = self.items[i]
        with Image.open(path) as im:
            im = im.convert("RGB")
        if self.train and np.random.rand() < 0.5:           # fewer real pixels, as far players
            f = np.random.uniform(0.4, 1.0)
            im = im.resize((max(8, round(im.width * f)), max(8, round(im.height * f))),
                           Image.Resampling.BOX)
        return self._tf(letterbox(im)), y


def build_cnn(n_classes: int):
    import torch
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

    m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    m.classifier[2] = torch.nn.Linear(m.classifier[2].in_features, n_classes)
    return m


def train_cnn(items: list[tuple[Path, int]], weights: np.ndarray, n_classes: int, *,
              steps: int, batch: int, lr: float, workers: int, seed: int, device: str):
    """ConvNeXt-Tiny after `steps` batches drawn with `weights`."""
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_cnn(n_classes).to(device)
    head = list(model.classifier.parameters())
    body = [p for p in model.features.parameters()]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": 10 * lr}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, 10 * lr], total_steps=steps, pct_start=0.1)
    sampler = WeightedRandomSampler(torch.as_tensor(weights), num_samples=steps * batch, replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(CropSet(items, train=True), batch_size=batch, sampler=sampler,
                        num_workers=workers, pin_memory=True, drop_last=True)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    model.train()
    for step, (x, y) in enumerate(loader):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            loss = loss_fn(model(x.to(device, non_blocking=True)), y.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0 or step == steps - 1:
            print(f"    step {step:5d}/{steps} loss {loss.item():.3f}", flush=True)
    return model.eval()


def predict(model, paths: list[Path], device: str, batch: int, workers: int) -> np.ndarray:
    """(N, classes) probabilities."""
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(CropSet([(p, 0) for p in paths], train=False), batch_size=batch, num_workers=workers)
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(model(x.to(device)).float().softmax(dim=1).cpu().numpy())
    return np.concatenate(out)


def balance(labels: np.ndarray) -> np.ndarray:
    """Sampling weights summing to 1 that damp class imbalance (1/sqrt(count))."""
    w = 1.0 / np.sqrt(np.bincount(labels)[labels])
    return w / w.sum()


def fit_linear(x: np.ndarray, y: np.ndarray, n_classes: int, device: str, seed: int):
    import torch

    torch.manual_seed(seed)
    xt, yt = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    head = torch.nn.Linear(x.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.05, weight_decay=1e-3)
    for _ in range(300):
        loss = torch.nn.functional.cross_entropy(head(xt), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lambda q: head(torch.from_numpy(q).to(device)).detach().cpu().numpy()


def read_crops(folder: Path, classes: list[str]) -> list[dict]:
    """crops.json rows whose brand the classifier knows, with their file paths."""
    rows = json.loads((folder / "crops.json").read_text())
    return [{**r, "path": folder / "crops" / r["file"]} for r in rows if r["label"] in classes]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synth", type=Path, required=True, help="samples/<brand>/ of synth_kit_paste.py")
    ap.add_argument("--real", type=Path, required=True,
                    help="human-labelled crops: crops.json (label, file, source) + crops/")
    ap.add_argument("--extra", type=Path, help="a second crop folder to test on (e.g. an E0 run)")
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "models" / "runs" / "brand_cls_synth")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--club", default="bradford_bulls")
    ap.add_argument("--kit", default="home")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch

    from app.config import REGISTRY_DIR, get_settings
    from app.generic.artefacts import club_galleries
    from app.generic.matcher_b0 import Embedder, Gallery
    from app.generic.registry import load_registry

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    classes = sorted(d.name for d in args.synth.iterdir() if d.is_dir())
    synth = [(p, i) for i, c in enumerate(classes) for p in sorted((args.synth / c).glob("*.jpg"))]
    real = read_crops(args.real, classes)
    sets = {"real": real} | ({"extra": read_crops(args.extra, classes)} if args.extra else {})
    true = {k: np.array([classes.index(r["label"]) for r in v]) for k, v in sets.items()}
    paths = {k: [r["path"] for r in v] for k, v in sets.items()}
    folds = np.array([fold_of(r["source"]) for r in real])
    print(f"{len(classes)} brands; {len(synth)} synthetic; " + ", ".join(f"{k} {len(v)}" for k, v in sets.items())
          + f"; real per fold {np.bincount(folds).tolist()}", flush=True)
    pred: dict[str, dict[str, np.ndarray]] = {}

    if {"zeroshot_broadcast", "zeroshot_kitpaste", "linear_synth"} & set(args.arms):
        s = get_settings()
        emb = Embedder(s.generic_embed_model, device=device)

        def embed(ps: list[Path]) -> np.ndarray:
            out = []
            for k in range(0, len(ps), 512):
                out.append(emb.embed([Image.open(p).convert("RGB") for p in ps[k:k + 512]]))
            return np.concatenate(out)

        test_e = {k: embed(v) for k, v in paths.items()}
        synth_e = embed([p for p, _ in synth])
        synth_y = np.array([y for _, y in synth])
        refs = {"zeroshot_kitpaste": [synth_e[synth_y == i] for i in range(len(classes))]}
        if "zeroshot_broadcast" in args.arms:
            reg = load_registry(REGISTRY_DIR)
            gal = club_galleries(reg.club_entry(args.club), sorted(reg.candidates(args.club, args.kit)), s)
            refs["zeroshot_broadcast"] = [emb.embed(gal.renders[c]) for c in classes]
        for arm in ("zeroshot_broadcast", "zeroshot_kitpaste"):
            if arm in args.arms:
                g = Gallery(classes, refs[arm])
                pred[arm] = {k: g.scores(e).argmax(axis=1) for k, e in test_e.items()}
        if "linear_synth" in args.arms:
            head = fit_linear(synth_e, synth_y, len(classes), device, args.seed)
            pred["linear_synth"] = {k: head(e).argmax(axis=1) for k, e in test_e.items()}
        del emb
        torch.cuda.empty_cache()

    kw = dict(steps=args.steps, batch=args.batch, lr=args.lr, workers=args.workers, seed=args.seed,
              device=device)
    for arm in [a for a in CNN_ARMS if a in args.arms]:
        prob = {k: np.zeros((len(v), len(classes))) for k, v in sets.items()}
        for fold in ([None] if arm == "cnn_synth" else [0, 1]):
            items, weights = [], []
            if arm != "cnn_real":
                items += synth
                weights.append(balance(np.array([y for _, y in synth])))
            if fold is not None:                             # train on the other fold
                keep = np.flatnonzero(folds != fold)
                items += [(paths["real"][i], int(true["real"][i])) for i in keep]
                weights.append(balance(true["real"][keep]))
            w = np.concatenate(weights) / len(weights)
            print(f"  {arm} fold {fold}: {len(items)} training images", flush=True)
            model = train_cnn(items, w, len(classes), **kw)
            name = arm if fold is None else f"{arm}_fold{fold}"
            torch.save({"state_dict": model.state_dict(), "classes": classes, "arch": "convnext_tiny",
                        "input": SIZE}, args.out / f"{name}.pt")
            for k in sets:
                p = predict(model, paths[k], device, args.batch, args.workers)
                if fold is None:
                    prob[k] = p
                elif k == "real":                            # each crop from the model that never saw it
                    prob[k][folds == fold] = p[folds == fold]
                else:
                    prob[k] += p / 2
            del model
            torch.cuda.empty_cache()
        pred[arm] = {k: v.argmax(axis=1) for k, v in prob.items()}

    blocks = {k: [block_of(r.get("source") or r["clip"] + str(r["frame"] // 150)) for r in v]
              for k, v in sets.items()}
    report = {"classes": classes, "n_synth": len(synth),
              "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "results": {a: {k: scores(p[k], true[k], classes) for k in sets} for a, p in pred.items()},
              "predictions": {a: {k: p[k].tolist() for k in sets} for a, p in pred.items()}, "paired": {}}
    for a, b in [("cnn_synth", "zeroshot_broadcast"), ("linear_synth", "zeroshot_broadcast"),
                 ("cnn_synth_real", "cnn_real"), ("zeroshot_kitpaste", "zeroshot_broadcast")]:
        if a in pred and b in pred:
            report["paired"][f"{a} - {b}"] = {k: paired_ci(pred[a][k], pred[b][k], true[k], blocks[k])
                                              for k in sets}
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    for a, r in report["results"].items():
        print(f"{a:20} " + "  ".join(f"{k}: acc {v['accuracy']:.3f} balanced {v['balanced']:.3f}"
                                     for k, v in r.items()))
    for name, r in report["paired"].items():
        print(f"{name:36} " + "  ".join(f"{k}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for k, (d, lo, hi) in r.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
