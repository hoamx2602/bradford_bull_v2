"""Text evidence for the day-0 matcher: read text in a crop, match it to brand words.

Mechanism: most kit sponsors are word marks (KLG, AON, Bartercard...). When the
letters are legible, reading them names the brand directly, with no gallery and
no training, and a misread rarely lands on another sponsor's name. When they are
not (small, blurred, a pictogram), OCR returns nothing useful and the image
embedding decides. So OCR is used as a high-precision override, not as a vote.

Recognition is Apple Vision through a Swift script (macOS only; elsewhere
`available()` is False and the matcher runs on images alone). Brand words come
from the pack (brand names) plus whatever Vision reads on the logo files.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

_SWIFT = Path(__file__).with_name("vision_ocr.swift")
_BATCH = 200
# Words of 3 letters or fewer must match a whole token: "EM" or "AON" inside a
# longer misread string is too likely by chance.
_SHORT = 3
# Words that say nothing about the sponsor.
_STOP = {"LTD", "LIMITED", "GROUP", "THE", "AND", "OF", "UK", "PLC", "CO", "WWW", "COM"}


def available() -> bool:
    return shutil.which("swift") is not None and _SWIFT.is_file()


def recognise(images: list[Image.Image], upscale: int = 4, timeout_s: float = 600) -> list[list[str]]:
    """Texts Vision reads in each image (upscaled first: crops are tiny)."""
    if not images:
        return []
    out: list[list[str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, im in enumerate(images):
            p = Path(tmp) / f"{i:06d}.png"
            im.convert("RGB").resize((im.width * upscale, im.height * upscale),
                                     Image.Resampling.LANCZOS).save(p)
            paths.append(str(p))
        found: dict[str, list[str]] = {}
        for k in range(0, len(paths), _BATCH):
            res = subprocess.run(["swift", str(_SWIFT), *paths[k:k + _BATCH]],
                                 capture_output=True, text=True, timeout=timeout_s, check=True)
            for line in res.stdout.splitlines():
                rec = json.loads(line)
                found[rec["path"]] = [t["text"] for t in rec["texts"]]
        out = [found.get(p, []) for p in paths]
    return out


def norm(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def tokens(text: str) -> list[str]:
    return [t for t in (norm(w) for w in re.split(r"[\s&/\-_.,]+", text)) if t]


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def partial_similarity(word: str, text: str) -> float:
    """Best 1 - edit/len(word) of `word` against any same-length window of `text`."""
    if not word or not text:
        return 0.0
    if len(text) <= len(word):
        return max(0.0, 1 - levenshtein(word, text) / len(word))
    return max(1 - levenshtein(word, text[i:i + len(word)]) / len(word)
               for i in range(len(text) - len(word) + 1))


def brand_words(name: str, logo_texts: list[list[str]], min_logo_token: int = 3) -> list[str]:
    """Words that identify a brand: its name's tokens and the text on its logo files.

    Tokens read from the logo artwork need `min_logo_token` characters: OCR of
    stylised artwork yields fragments ("M", "TH", "IN") that then match other
    brands' text. Tokens of the brand's own name are kept at any length ("EM")."""
    words = set(tokens(name)) | {norm(name)}
    for texts in logo_texts:
        for t in texts:
            words |= {w for w in tokens(t) if len(w) >= min_logo_token}
            if len(norm(t)) >= min_logo_token:
                words.add(norm(t))
    return sorted(w for w in words if w and w not in _STOP and not w.isdigit())


def text_scores(texts: list[str], words: dict[str, list[str]]) -> dict[str, float]:
    """brand -> best similarity of any of its words to the text read in a crop."""
    whole = [norm(t) for t in texts]
    toks = {tok for t in texts for tok in tokens(t)}
    out: dict[str, float] = {}
    for brand, ws in words.items():
        best = 0.0
        for w in ws:
            if len(w) <= _SHORT:
                s = 1.0 if w in toks else 0.0
            else:
                s = max((partial_similarity(w, t) for t in whole), default=0.0)
            best = max(best, s)
        if best > 0:
            out[brand] = best
    return out


def distinct_words(words: dict[str, list[str]], max_cross: float = 0.8) -> dict[str, list[str]]:
    """Drop words that would also match another brand (e.g. YORKSHIRE on two
    sponsors' logos): such a word cannot tell the brands apart."""
    out = {}
    for brand, ws in words.items():
        others = [w for b, o in words.items() if b != brand for w in o]
        out[brand] = [w for w in ws
                      if not any((w == o) if min(len(w), len(o)) <= _SHORT
                                 else partial_similarity(w, o) >= max_cross
                                 or partial_similarity(o, w) >= max_cross
                                 for o in others)]
    return out
