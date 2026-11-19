"""Body-part overlay rendered from per-player 3D body meshes.

The two image-space engines each fail one way: the pose engine is smooth but
its part boundaries are geometric guesses from a skeleton, and DensePose reads
parts from the image but re-guesses them every frame. A fitted body mesh fixes
both. Every mesh vertex carries a fixed part label (from the rig's skinning),
so part boundaries are anatomical and travel with the body; and a mesh is a
handful of smooth surfaces, so filtering it over time is straightforward.

Inputs come from a mesh-recovery model (SAM 3D Body / MHR): per player,
camera-space vertices plus the camera focal length. This module only needs
numpy and OpenCV, so it can run in that model's environment.

Rendering: instead of a per-triangle Python loop (~37k triangles per player),
each triangle is sampled at a fixed set of barycentric points and the samples
are splatted into a z-buffer, nearest sample wins. At broadcast player sizes
(~250-300 px tall) a triangle covers 1-3 pixels, so the samples close the
surface; a 3x3 closing within the player's own silhouette fills what remains.
"""
from __future__ import annotations

import numpy as np
import cv2

from app.pipeline.bodyseg import GROUP_COLOR_RGB

GROUPS = ["head", "torso", "upper_arm", "lower_arm", "hand",
          "upper_leg", "lower_leg", "foot"]
_GROUP_BGR = np.array([GROUP_COLOR_RGB[g][::-1] for g in GROUPS], dtype=np.uint8)

# Barycentric sample points per triangle: corners, edge midpoints, centroid and
# three interior points -- dense enough for triangles of a few pixels.
_BARY = np.array([
    [1, 0, 0], [0, 1, 0], [0, 0, 1],
    [.5, .5, 0], [0, .5, .5], [.5, 0, .5],
    [1 / 3, 1 / 3, 1 / 3],
    [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3],
], dtype=np.float32)


def face_groups(faces: np.ndarray, vertex_groups: np.ndarray) -> np.ndarray:
    """Part of each triangle: the majority part of its three vertices."""
    g = vertex_groups[faces]                                    # (F, 3)
    out = g[:, 0].copy()
    out[g[:, 1] == g[:, 2]] = g[g[:, 1] == g[:, 2], 1]
    return out


def project(verts_cam: np.ndarray, focal: float, cx: float, cy: float):
    """Pinhole projection (OpenCV axes: x right, y down, z forward)."""
    z = np.maximum(verts_cam[:, 2], 1e-3)
    u = focal * verts_cam[:, 0] / z + cx
    v = focal * verts_cam[:, 1] / z + cy
    return np.stack([u, v], 1), z


def render_parts(shape, people, faces, fgroups, counts=None):
    """Part-label image (uint8, 255 = background) for all players at once.

    `people`: list of (verts_cam (V,3), focal). One shared z-buffer, so the
    nearer player owns the pixels where two overlap -- the occlusion order
    image-space engines had to guess.
    """
    h, w = shape[:2]
    all_pix, all_z, all_lab, all_pid = [], [], [], []
    for pid, (verts, focal) in enumerate(people):
        uv, z = project(verts, focal, w / 2.0, h / 2.0)
        tri_uv = uv[faces]                                      # (F, 3, 2)
        tri_z = z[faces]                                        # (F, 3)
        su = np.einsum("sk,fkd->fsd", _BARY, tri_uv)            # (F, S, 2)
        sz = np.einsum("sk,fk->fs", _BARY, tri_z)               # (F, S)
        x = np.rint(su[..., 0]).astype(np.int64).ravel()
        y = np.rint(su[..., 1]).astype(np.int64).ravel()
        zz = sz.ravel()
        lab = np.repeat(fgroups, _BARY.shape[0])
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        all_pix.append(y[ok] * w + x[ok]); all_z.append(zz[ok])
        all_lab.append(lab[ok]); all_pid.append(np.full(int(ok.sum()), pid))
    out = np.full(h * w, 255, dtype=np.uint8)
    owner = np.full(h * w, -1, dtype=np.int32)
    if not all_pix:
        return out.reshape(h, w), owner.reshape(h, w)
    pix = np.concatenate(all_pix); zz = np.concatenate(all_z)
    lab = np.concatenate(all_lab); pid = np.concatenate(all_pid)
    order = np.lexsort((zz, pix))                               # by pixel, then nearest
    pix, lab, pid = pix[order], lab[order], pid[order]
    first = np.ones(len(pix), dtype=bool)
    first[1:] = pix[1:] != pix[:-1]
    out[pix[first]] = lab[first]
    owner[pix[first]] = pid[first]
    out = out.reshape(h, w); owner = owner.reshape(h, w)

    # Close sub-pixel gaps between samples, but only inside a player's own
    # silhouette so the fill never bleeds onto the background or a neighbour.
    filled = out.copy()
    for p in range(len(people)):
        m = (owner == p).astype(np.uint8)
        if not m.any():
            continue
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        holes = closed & (out == 255)
        if holes.any():
            src = np.where(owner == p, out, 0).astype(np.uint8)
            dil = cv2.dilate(src, np.ones((3, 3), np.uint8))
            filled[holes] = dil[holes]
            owner[holes] = p
    filled = _mode_filter(filled)
    if counts is not None:
        for gi, g in enumerate(GROUPS):
            counts[g] = counts.get(g, 0) + int((filled == gi).sum())
    return filled, owner


def render_people_masked(shape, people, faces, fgroups, masks, counts=None,
                         fill_px: int = 8):
    """Like render_parts, but image instance masks decide who owns a pixel.

    Each player's mesh depth comes from a monocular estimate made for that
    player alone, so the order BETWEEN players can be wrong: a York player
    bent over behind Bradford's #9 had his head painted on #9's back. The
    segmentation masks come from the image itself, where the nearer player
    visibly covers the other. So: render each player on their own (their
    mesh z-buffer still handles self-occlusion -- an arm across the chest),
    then give each mask's pixels to that mask's player only.

    `masks`: one boolean mask per player, or None where no mask matched;
    pass them most-confident first. Mask pixels the mesh does not reach take
    the nearest part label within `fill_px`; players without a mask fill
    only what no mask claimed.
    """
    h, w = shape[:2]
    out = np.full((h, w), 255, dtype=np.uint8)
    taken = np.zeros((h, w), dtype=bool)
    solo = [render_parts(shape, [pp], faces, fgroups)[0] for pp in people]
    for lab, mask in zip(solo, masks):
        if mask is None:
            continue
        m = mask & ~taken
        if not m.any():
            continue
        own = np.where(m, lab, 255).astype(np.uint8)
        gap = m & (own == 255)
        if gap.any() and (own != 255).any():
            # Nearest labelled pixel, not a max-filter (which would always
            # favour the higher-numbered part at a boundary).
            empty = (own == 255).astype(np.uint8)
            dist, near = cv2.distanceTransformWithLabels(
                empty, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
            seeds = np.flatnonzero(empty.ravel() == 0)
            src = own.ravel()[seeds[near.ravel() - 1]].reshape(own.shape)
            fill = gap & (dist <= fill_px)
            own[fill] = src[fill]
        keep = m & (own != 255)
        out[keep] = own[keep]
        taken |= m
    for lab, mask in zip(solo, masks):
        if mask is None:
            free = (lab != 255) & ~taken
            out[free] = lab[free]
    out = _mode_filter(out)
    if counts is not None:
        for gi, g in enumerate(GROUPS):
            counts[g] = counts.get(g, 0) + int((out == gi).sum())
    return out


def _mode_filter(labels: np.ndarray, k: int = 5) -> np.ndarray:
    """Majority label over a k x k window, on body pixels only.

    Where a posed mesh folds (hip crease of a running player) skinning makes
    the pelvis and thigh surfaces interpenetrate at near-equal depth, and the
    z-buffer alternates between them sample by sample: a fine diagonal stipple
    across the shorts. Parts are large regions, so a small majority filter
    removes the stipple without moving real boundaries.
    """
    body = labels != 255
    best = np.zeros(labels.shape, np.float32)
    out = labels.copy()
    for gi in range(len(GROUPS)):
        cnt = cv2.boxFilter((labels == gi).astype(np.float32), -1, (k, k), normalize=False)
        upd = body & (cnt > best)
        best[upd] = cnt[upd]
        out[upd] = gi
    return out


def colourise(labels: np.ndarray) -> np.ndarray:
    """BGR overlay (0 where no player) from a part-label image."""
    overlay = np.zeros(labels.shape + (3,), dtype=np.uint8)
    m = labels != 255
    overlay[m] = _GROUP_BGR[labels[m]]
    return overlay


class OneEuro:
    """One Euro filter over an array (e.g. all vertices of one player).

    Strong smoothing while the signal is still (kills mesh jitter), opening up
    as it moves fast (no lag on a sprinting limb). Speed is taken per element.
    """

    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, dt):
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x
