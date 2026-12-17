"""Synthetic step 1 (design/15): a logo bent like printed cloth on the club's kit.

Mechanism: on air, a shirt logo is not a flat file on a flat colour (what
gallery.render draws). It is printed on fabric that wraps a torso, so the
mark is compressed towards the sides of the body (cylinder foreshortening),
displaced and shaded by folds, and takes on the fabric's own lighting and
texture. Those changes shift the logo's shape and contrast, which an image
embedding sees. We model them from the club pack alone:

1. `fabric_patches`: plain windows of the kit pictures (no backdrop, no
   printed logos or stripes), i.e. the club's real fabric with its rendered
   lighting.
2. `surface`: a cloth surface over the patch, a cylinder (torso curvature,
   random arc and axis offset) plus a few sinusoidal folds; returns where each
   pixel's print comes from and how folds shade it.
3. `paste`: the logo printed on that surface, shaded by the fabric's relative
   luminance and the folds; a light logo on a light patch is swapped for the
   single-ink variant that contrasts (as clubs print white marks on dark kits).
4. `views`: turned to a random view angle (`view_pose`), cut like a detection
   crop and passed through `gallery.camera`.

Every size is relative (logo height, patch width), so the result does not
depend on the resolution of the files. Pure image functions (numpy, PIL,
cv2 imported lazily).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.generic import gallery as G
from app.generic.synth import print_on
from app.generic.registry.loader import Entry
from app.generic.registry.validator import image_problem

log = logging.getLogger(__name__)

# Keep the cylinder's visible arc inside (-pi/2, pi/2): the axis offset is up to
# half the half-arc, so the arc edge reaches 1.5 x theta.
_MAX_THETA = (np.pi / 2 - 0.05) / 1.5
# Soft floor (0-255 luminance) of the fabric's relative-lighting gain: on fabric
# at luminance ~13 a 3-level JPEG wobble would otherwise swing the print +-25 %.
_LUM_FLOOR = 20.0
_REF_TILT = 0.5          # sin(30 deg): tilt at which folds shade by the full FOLD_SHADE


@dataclass(frozen=True)
class Surface:
    """Per patch pixel: the flat print coordinates it shows and a shading gain."""

    flat_x: np.ndarray          # (H, W) float32, print-plane x of each pixel
    flat_y: np.ndarray          # (H, W) float32
    shade: np.ndarray           # (H, W) float32, fold shading, 1 = none
    flat_width: float           # width of the print plane the patch shows


@dataclass(frozen=True)
class KitSample:
    image: Image.Image          # the patch with the logo printed on it (RGB)
    box: tuple[int, int, int, int]   # logo bounding box in `image`
    ink: str                    # "file" or "mono" (single-ink variant used)
    alpha: np.ndarray           # (H, W) float32 0-1, the print's coverage of `image`
    fabric: Image.Image         # `image` without the print (same lighting and folds)


def fabric_patches(kit_image: Path, n: int, rng: np.random.Generator, size_frac: float = 0.09,
                   max_edge: float = 0.01, work_px: int = 1200, min_found: int = 4,
                   colour_tol: float = 40.0, min_plain: float = 0.99,
                   swallowed: float = 0.85) -> tuple[list[Image.Image], str]:
    """Up to `n` plain-fabric windows of a kit picture: square, `size_frac` of
    the picture's long side, entirely off the backdrop, with at most `max_edge`
    of their pixels on an edge and `min_plain` within `colour_tol` of their
    median colour (no printed logo, number, stripe, trim or seam).

    Returns (patches, source):
    - "kit": windows on the kit;
    - "backdrop-coloured kit": the backdrop mask covers at least `swallowed` of
      the picture, i.e. the kit has the backdrop's colour (a black kit on a
      near-black product sheet) and no colour separates them. Plain windows of
      that shared colour are used; they look like the kit's fabric;
    - "none": fewer than `min_found` windows otherwise (a busy or striped kit).
      Nothing is returned rather than backdrop passed off as fabric."""
    import cv2

    with Image.open(kit_image) as im:
        full = im.convert("RGB")
    f = work_px / max(full.size)
    small = full.resize((round(full.width * f), round(full.height * f)), Image.Resampling.BOX)
    a = np.asarray(small, dtype=np.float32)
    fg = ~G.sheet_background(a)
    gray = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 30, 90) > 0
    k = max(8, round(size_frac * work_px))

    def integral(m: np.ndarray) -> np.ndarray:
        return np.pad(m.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    ifg, ied = integral(fg), integral(edges)
    stride = max(2, k // 4)
    ys, xs = np.mgrid[0:a.shape[0] - k:stride, 0:a.shape[1] - k:stride]
    ys, xs = ys.ravel(), xs.ravel()

    def box_sum(ii: np.ndarray) -> np.ndarray:
        return ii[ys + k, xs + k] - ii[ys, xs + k] - ii[ys + k, xs] + ii[ys, xs]

    plain = box_sum(ied) <= max_edge * k * k
    # one colour: no stripe or trim cutting a corner without many edge pixels
    for i in np.flatnonzero(plain):
        w = a[ys[i]:ys[i] + k:2, xs[i]:xs[i] + k:2].reshape(-1, 3)
        plain[i] = (np.abs(w - np.median(w, axis=0)).max(axis=1) < colour_tol).mean() >= min_plain
    ok = plain & (box_sum(ifg) == k * k)
    source = "kit"
    if ok.sum() < min_found:
        if (~fg).mean() >= swallowed:
            ok, source = plain & (box_sum(ifg) == 0), "backdrop-coloured kit"
        else:
            log.warning("%s: %d plain kit windows (< %d); no fabric taken from it",
                        kit_image.name, int(ok.sum()), min_found)
            return [], "none"
    ys, xs = ys[ok], xs[ok]
    if not len(ys):
        return [], source
    pick = rng.choice(len(ys), size=min(n, len(ys)), replace=False)
    out = []
    for i in pick:
        x0, y0 = xs[i] / f, ys[i] / f
        out.append(full.crop((round(x0), round(y0), round(x0 + k / f), round(y0 + k / f))))
    return out, source


def surface(h: int, w: int, rng: np.random.Generator, bend_max: float,
            fold_amp_px: float, fold_len_px: float, fold_shade: float,
            n_folds: int = 3) -> Surface:
    """Cloth over an h x w patch: a cylinder whose visible arc is up to
    2 x `bend_max` radians (axis offset at random; the arc stays inside +-pi/2),
    plus `n_folds` sinusoidal folds of amplitude up to `fold_amp_px` and
    wavelength around `fold_len_px`. Folds move the print along their height
    field and shade it by their tilt towards a random light direction:
    +-`fold_shade` where the cloth tilts 30 degrees or more, proportionally
    less for gentler folds, none without folds."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = float(rng.uniform(0.0, min(bend_max, _MAX_THETA)))
    if theta < 1e-3:
        flat_x, flat_width = xx, float(w)
    else:
        c = float(rng.uniform(-0.5, 0.5)) * theta          # torso axis off the patch centre
        lo, hi = np.sin(c - theta), np.sin(c + theta)
        r = w / (hi - lo)                                  # cylinder radius in pixels
        ang = np.arcsin(np.clip(xx / r + lo, -1.0, 1.0))
        flat_x = ((ang - (c - theta)) * r).astype(np.float32)
        flat_width = float(2 * theta * r)
    z = np.zeros((h, w), np.float32)
    gx = np.zeros((h, w), np.float32)
    gy = np.zeros((h, w), np.float32)
    for _ in range(n_folds):
        amp = fold_amp_px * float(rng.uniform(0.3, 1.0))
        lam = max(4.0, fold_len_px * float(rng.uniform(0.5, 1.5)))
        alpha = float(rng.uniform(0, np.pi))
        ph = float(rng.uniform(0, 2 * np.pi))
        arg = 2 * np.pi * (xx * np.cos(alpha) + yy * np.sin(alpha)) / lam + ph
        z += amp * np.sin(arg)
        d = amp * 2 * np.pi / lam * np.cos(arg)
        gx += d * np.cos(alpha)
        gy += d * np.sin(alpha)
    beta = float(rng.uniform(0, 2 * np.pi))
    slope = gx * np.cos(beta) + gy * np.sin(beta)
    tilt = slope / np.sqrt(1.0 + slope ** 2)                  # sine of the surface tilt
    shade = 1.0 + fold_shade * np.clip(tilt / _REF_TILT, -1.0, 1.0)
    return Surface(flat_x, (yy + z).astype(np.float32), shade.astype(np.float32), flat_width)


def choose_ink(logo: Image.Image, bg: tuple[int, int, int], print_visible: float,
               max_solidity: float, min_contrast: float = 60.0, side: int = 0) -> tuple[Image.Image, str] | None:
    """The logo as printed on a `bg` kit: the file when most of it stands out
    (`print_visible` of its opaque pixels) and, with `side` -1 / +1, its ink is
    mostly darker / lighter than `bg` as the video's real prints on this kit
    are (review 13: 60 % of file-path prints on mid-tone shirts were on the
    wrong side); else the single-ink variant with the most contrast on that
    side, else None. Clubs print the version that reads on the shirt: a file
    whose word mark is white keeps only its icon on a white kit."""
    if G.visible_share(logo, bg, min_contrast) >= print_visible:
        a = np.asarray(logo.convert("RGBA"), np.float32)
        ink = a[..., :3][a[..., 3] > 128]
        luma = lambda c: c[..., 0] * 0.299 + c[..., 1] * 0.587 + c[..., 2] * 0.114   # noqa: E731
        darker = float(np.mean(luma(ink) < luma(np.float32(bg)))) if len(ink) else 0.5
        if side == 0 or (darker >= 0.5) == (side < 0):
            return logo, "file"
    return mono_ink(logo, bg, max_solidity, min_contrast, side=side)


def mono_ink(logo: Image.Image, bg: tuple[int, int, int], max_solidity: float,
             min_contrast: float = 60.0, side: int = 0) -> tuple[Image.Image, str] | None:
    """The logo's mark in the single ink that contrasts most with a `bg` kit
    (screen prints and heat transfers are mostly one colour), or None. With
    `side` -1 / +1, only inks darker / lighter than `bg` when there are any:
    the side the video's real prints take on this kit (`profile.ink_side`)."""
    luma = lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]   # noqa: E731
    opts = []
    for v in G.mono_variants(logo, max_solidity=max_solidity):
        ink = tuple(int(c) for c in np.asarray(v)[..., :3].reshape(-1, 3)[0])
        c = G.contrast(ink, bg)
        if c >= min_contrast:
            opts.append((c, (luma(ink) < luma(bg)) == (side < 0), v))
    if side != 0 and any(ok for _, ok, _ in opts):
        opts = [o for o in opts if o[1]]
    return (max(opts, key=lambda o: o[0])[2], "mono") if opts else None


def paste(logo: Image.Image, patch: Image.Image, rng: np.random.Generator, *, bend_max: float,
          fold_amp: float, fold_shade: float, print_visible: float, max_solidity: float,
          width_frac: tuple[float, float] = (0.4, 0.75), min_patch_px: int = 640) -> KitSample | None:
    """Print `logo` on `patch` over a random `surface`. The logo spans
    `width_frac` of the print plane; folds scale with the logo (`fold_amp` x its
    height, wavelength about its width). None when the logo cannot be printed
    visibly on this fabric."""
    import cv2

    up = 1.0
    if min(patch.size) < min_patch_px:                      # print at a resolution above the
        up = min_patch_px / min(patch.size)                   # largest view, not below it
        patch = patch.resize((round(patch.width * up), round(patch.height * up)),
                             Image.Resampling.BICUBIC)
    pa = np.asarray(patch.convert("RGB"), dtype=np.float32)
    h, w = pa.shape[:2]
    bg = tuple(int(v) for v in np.median(pa.reshape(-1, 3), axis=0))
    chosen = choose_ink(logo, bg, print_visible, max_solidity)
    if chosen is None:
        return None
    art, ink = chosen
    lw = float(rng.uniform(*width_frac)) * w
    lh = lw * art.height / art.width
    if lh > 0.6 * h:                                         # tall marks: limit by height
        lh = 0.6 * h
        lw = lh * art.width / art.height
    art = art.resize((max(2, round(lw)), max(2, round(lh))), Image.Resampling.LANCZOS)
    s = surface(h, w, rng, bend_max, fold_amp_px=fold_amp * lh, fold_len_px=lw,
                fold_shade=fold_shade)
    ox = float(rng.uniform(0, max(0.0, s.flat_width - lw)))
    oy = float(rng.uniform(0.1 * h, max(0.1 * h, 0.9 * h - lh)))
    la = np.asarray(art, dtype=np.float32)
    pre = la.copy()
    pre[..., :3] *= la[..., 3:4] / 255.0                      # premultiplied: no dark fringes
    src = cv2.remap(pre, s.flat_x - ox, s.flat_y - oy, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    alpha = src[..., 3:4] / 255.0
    rgb = np.where(alpha > 1e-3, src[..., :3] / np.maximum(alpha, 1e-3), 0.0)
    # the print takes on the fabric's lighting and texture: relative luminance,
    # smoothed at the source picture's pixel scale (not the upsampled one) and
    # with a soft floor so JPEG noise on near-black fabric is not amplified
    lum = cv2.GaussianBlur(pa @ np.array([0.299, 0.587, 0.114], np.float32), (0, 0), up)
    fabric = np.clip((lum + _LUM_FLOOR) / (float(np.median(lum)) + _LUM_FLOOR), 0.3, 1.6)[..., None]
    shade = s.shade[..., None]
    out = pa * shade * (1 - alpha) + rgb * fabric * shade * alpha
    mask = alpha[..., 0] > 0.5
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return KitSample(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), box, ink,
                     alpha[..., 0].astype(np.float32),
                     Image.fromarray(np.clip(pa * shade, 0, 255).astype(np.uint8)))


def crop_view(sample: KitSample, short_px: int, rng: np.random.Generator, pad: float,
              motion: float, cast: float, soften: float = 1.0) -> Image.Image:
    """The sample cut like a detection crop (`pad` x the box's long side around
    it) and passed through the camera chain to a logo short side of `short_px`.
    No extra perspective jitter: the view angles are already in the sample
    (`view_pose.turn`)."""
    x0, y0, x1, y1 = sample.box
    m = round(pad * max(x1 - x0, y1 - y0))
    W, H = sample.image.size
    crop = sample.image.crop((max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)))
    return G.camera(crop, short_px / max(1, min(x1 - x0, y1 - y0)), rng, motion=motion, cast=cast,
                    perspective=0.0, soften=soften)


def views(logo: Image.Image, fabrics: list[list[Image.Image]], sizes_px: list[int], per_size: int,
          seed: int, settings, tries: int = 4,
          width_frac: tuple[float, float] | None = None) -> list[Image.Image]:
    """`per_size` kit-pasted camera views of one logo file per size. Each view
    picks a fabric group (one kit picture) uniformly, then a patch in it, so a
    picture with more plain windows does not get more views. Patches the logo
    cannot be printed on visibly are skipped."""
    from app.generic.synth import view_pose as VP           # imports KitSample from here

    rng = np.random.default_rng(seed)
    out = []
    groups = [g for g in fabrics if g]
    if not groups:
        return out
    for size in sizes_px:
        for _ in range(per_size):
            for _ in range(tries):
                group = groups[int(rng.integers(len(groups)))]
                patch = group[int(rng.integers(len(group)))]
                smp = paste(logo, patch, rng, bend_max=settings.generic_synth_bend_max,
                            fold_amp=settings.generic_synth_fold_amp,
                            fold_shade=settings.generic_synth_fold_shade,
                            print_visible=settings.generic_synth_print_visible,
                            max_solidity=settings.generic_gallery_mono_max_solidity,
                            width_frac=width_frac or tuple(settings.generic_synth_logo_width))
                if smp is not None:
                    smp = VP.turn(smp, VP.sample_angles(rng, settings), settings.generic_synth_view_focal)
                if smp is not None:
                    out.append(crop_view(smp, size, rng, settings.generic_crop_pad,
                                         settings.generic_gallery_motion, settings.generic_gallery_cast,
                                         float(rng.uniform(*settings.generic_synth_soften))))
                    break
    return out


def club_kit_views(entry: Entry, brands: list[str], settings, kits: list[str] | None = None,
                   seed: int = 0) -> tuple[dict[str, list[Image.Image]], dict[str, str]]:
    """Kit-pasted views of `brands` of one club pack version on the fabric of
    `kits` (all kits when None; a match's Fixture Pack says which one is worn):
    brand -> views, and per kit picture where its fabric came from.

    A kit's artwork (`ClubPack.artwork_on`) is printed on that kit's fabric
    only: home colours never land on the away shirt, and a brand that is not
    worn on a kit gets no view of it. A brand with `Kit.print_on` is printed on
    those windows (with their keyline) instead of the kit's plain fabric."""
    pack, base = entry.pack, entry.base_dir
    rng = np.random.default_rng(seed)
    fabrics: dict[str, list[list[Image.Image]]] = {}
    sources: dict[str, str] = {}
    for name, kit in pack.kits.items():
        if kits is not None and name not in kits:
            continue
        for img in kit.images:
            got, src = fabric_patches(base / img.file, settings.generic_synth_patches_per_picture, rng,
                                      colour_tol=settings.generic_synth_fabric_colour_tol)
            fabrics.setdefault(name, []).append(got)
            sources[img.file] = f"{src}:{len(got)}"
    out: dict[str, list[Image.Image]] = {}
    worn = {name: pack.artwork_on(name) for name in fabrics}
    for key in brands:
        prints = [(name, f) for name in fabrics for f in worn[name].get(key, [])
                  if not image_problem(base / f)]
        ims = []
        for i, (name, f) in enumerate(prints):
            art, groups, width = G.load_logo(base / f), fabrics[name], None
            if surf := pack.kits[name].print_on.get(key):
                groups, width = print_on.windows(base, surf, rng), surf.logo_width
                if surf.keyline:
                    art = print_on.keyline(art, surf.keyline)
            ims += views(art, groups, settings.generic_synth_sizes_px,
                         settings.generic_synth_views_per_size, seed=seed + i, settings=settings,
                         width_frac=width)
        if ims:
            out[key] = ims
    return out, sources


def compare_sheet(synthetic: dict[str, list[Image.Image]], real: dict[str, list[Image.Image]],
                  per_side: int = 6, cell: int = 64) -> Image.Image:
    """One row per brand: `per_side` synthetic views (left) and real crops of the
    same brand (right), each scaled to fit a cell, for a person to judge whether
    the synthetic ones look like broadcast."""
    rows = sorted(synthetic)
    gap = cell // 2
    sheet = Image.new("RGB", (150 + (2 * per_side) * cell + gap, max(1, len(rows)) * (cell + 6) + 20),
                      (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    d.text((150, 4), "synthetic (kit-pasted)", fill=(230, 230, 230))
    d.text((150 + per_side * cell + gap, 4), "real broadcast crops", fill=(230, 230, 230))
    for r, key in enumerate(rows):
        y = 20 + r * (cell + 6)
        d.text((6, y + cell // 2 - 6), key[:22], fill=(230, 230, 230))
        syn = synthetic[key]
        picks = [syn[int(i)] for i in np.linspace(0, len(syn) - 1, min(per_side, len(syn)))] if syn else []
        for side, ims in ((0, picks), (1, real.get(key, [])[:per_side])):
            for c, im in enumerate(ims):
                t = im.convert("RGB").copy()
                t.thumbnail((cell - 4, cell - 4))
                x = 150 + side * (per_side * cell + gap) + c * cell
                sheet.paste(t, (x + (cell - t.width) // 2, y + (cell - t.height) // 2))
    return sheet
