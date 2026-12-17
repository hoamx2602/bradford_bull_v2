"""Day-0 brand matcher "B0" (design/10 §3.4): frozen image embedding + OCR, no training.

A crop's brand is chosen among a CANDIDATE SET only (the brands the registry
allows on that club's kit, optionally in that region; design/10 §3.2):
1. OCR override: if the text read in the crop matches a candidate's words with
   similarity >= ocr_min_similarity, that candidate wins (text is precise when
   legible; see app.generic.ocr).
2. Otherwise the candidate whose gallery renders are most similar to the crop
   (cosine, best `top_k` renders averaged) wins.
The image score is kept as a calibratable confidence; ABSTAIN is the resolver's
job (Phase 3b), not this module's.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image


class Embedder:
    """Frozen image tower of a SigLIP-family model; L2-normalised embeddings."""

    def __init__(self, model_name: str, device: str = "cpu", batch: int = 64):
        # resolve_device gives ultralytics' bare GPU index, which torch rejects
        device = f"cuda:{device}" if device.isdigit() else device
        self.model_name, self.device, self.batch = model_name, device, batch
        self._model = self._proc = None

    def _load(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._proc = AutoImageProcessor.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).eval().to(self.device)
        self._torch = torch

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        if self._model is None:
            self._load()
        torch = self._torch
        out = []
        for k in range(0, len(images), self.batch):
            chunk = [im.convert("RGB") for im in images[k:k + self.batch]]
            inputs = self._proc(images=chunk, return_tensors="pt")
            inputs = {n: v.to(self.device) for n, v in inputs.items()}
            try:
                with torch.no_grad():
                    f = self._model.get_image_features(**inputs)
            except NotImplementedError:
                # an op missing on this device (NaFlex's antialiased resize on MPS):
                # run this model on the CPU from now on
                self.device = "cpu"
                self._model = self._model.to("cpu")
                inputs = {n: v.to("cpu") for n, v in inputs.items()}
                with torch.no_grad():
                    f = self._model.get_image_features(**inputs)
            if not isinstance(f, torch.Tensor):        # newer transformers return an output object
                f = f.pooler_output
            f = f / f.norm(dim=-1, keepdim=True)
            out.append(f.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


@dataclass
class Gallery:
    """brand -> (M, D) embeddings of its renders."""

    brands: list[str]
    embs: list[np.ndarray]

    def scores(self, crops: np.ndarray, top_k: int = 3) -> np.ndarray:
        """(N, B): per crop and brand, mean of the top_k cosine similarities."""
        cols = []
        for e in self.embs:
            if len(e) == 0:                                     # no reference: never the best
                cols.append(np.full(len(crops), -1.0, np.float32))
                continue
            sim = crops @ e.T                                   # (N, M)
            k = min(top_k, sim.shape[1])
            cols.append(np.sort(sim, axis=1)[:, -k:].mean(axis=1))
        return np.stack(cols, axis=1) if cols else np.zeros((len(crops), 0))


def match_normalise(scores: np.ndarray, min_crops: int, eps: float = 0.02) -> np.ndarray:
    """Per-brand z-score over the crops of ONE match (query-bank normalisation,
    Bogolin et al. 2022).

    Mechanism: some brands' renders (colourful blobs, busy marks) sit close to
    almost every crop in embedding space ("hubs") and win crops of other brands.
    A hub is high on every crop, so its column has a high mean and a small spread;
    a real brand is high only on its own crops. Scoring each crop by how far it
    stands above that brand's level in the same match removes the hub advantage
    without labels. `eps` floors the spread so a flat column scores ~0, not
    +-inf. Matches with fewer than `min_crops` crops are left as they are (too
    few to estimate a level)."""
    if scores.shape[0] < max(min_crops, 2):
        return scores
    mu = scores.mean(axis=0, keepdims=True)
    sd = np.maximum(scores.std(axis=0, keepdims=True), eps)
    return (scores - mu) / sd


@dataclass(frozen=True)
class Decision:
    brand: str | None
    source: str                 # "ocr" | "image" | "none"
    image_score: float          # cosine of the chosen brand (nan when none)
    margin: float               # chosen minus best other candidate (image score)


def decide(image_scores: np.ndarray, brands: list[str], candidates: Iterable[str],
           ocr_scores: dict[str, float] | None = None,
           ocr_min_similarity: float = 0.8,
           outside_penalty: float | None = None) -> Decision:
    """Pick one brand for one crop (row of Gallery.scores).

    `candidates` is the prior of design/10 §3.2. With `outside_penalty=None` it is
    a hard filter: brands outside it are never returned. With a number, brands
    outside it stay possible but lose that much similarity: a soft prior. The
    soft form matters when the candidate set comes from an estimate (pose zone),
    because a logo on a slot boundary falls into the neighbouring zone and a
    hard filter then removes the true brand outright. OCR overrides only within
    `candidates`."""
    cand = {b for b in candidates if b in brands}
    if outside_penalty is None:
        idx = [brands.index(b) for b in brands if b in cand]
        sc = image_scores[idx]
    else:
        idx = list(range(len(brands)))
        sc = image_scores - np.array([0.0 if b in cand else outside_penalty for b in brands])
    if not idx:
        return Decision(None, "none", float("nan"), float("nan"))

    def margin(i: int) -> float:
        others = [sc[j] for j in range(len(idx)) if j != i]
        return float(sc[i] - max(others)) if others else float("inf")

    if ocr_scores:
        allowed = {b: v for b in cand if (v := ocr_scores.get(b, 0.0)) >= ocr_min_similarity}
        if allowed:
            best = max(allowed, key=lambda b: (allowed[b], image_scores[brands.index(b)]))
            j = idx.index(brands.index(best))
            return Decision(best, "ocr", float(sc[j]), margin(j))
    j = int(np.argmax(sc))
    return Decision(brands[idx[j]], "image", float(sc[j]), margin(j))
