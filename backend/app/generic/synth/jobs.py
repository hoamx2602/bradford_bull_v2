"""Synthetic step 1-3 in bulk (design/16 §2): one render of one frame as a
self-contained job, so many renders of many frames can run in worker
processes while the person detector (GPU) stays in the parent.

A job carries its own seed (from the run seed, the video, the frame and the
render index), so a frame's draws do not depend on which worker ran it or on
how many renders came before it: a change to one part of the generator no
longer reshuffles the layout of every later frame (review 12).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

_CTX: dict = {}


@dataclass
class Job:
    name: str                       # output image name
    video: str
    frame: int
    rgb: np.ndarray
    people: list
    extra: list
    seed: int


@dataclass
class Done:
    name: str
    video: str
    frame: int
    image: np.ndarray               # after the broadcast chain
    labels: list                    # positives (frame_render.Label, kind "logo")
    ignore: np.ndarray
    erased: list
    chain: dict
    weak: int                       # drawn prints left below the positive bar
    faint: int                      # positives the chain washed out (demoted)
    drawn: list = field(default_factory=list)   # (short px, contrast) per positive


def job_seed(run_seed: int, video: str, frame: int, k: int) -> int:
    """A stable 63-bit seed for render `k` of `frame` of `video`."""
    h = hashlib.sha256(f"{run_seed}|{video}|{frame}|{k}".encode()).digest()
    return int.from_bytes(h[:8], "little") >> 1


def init(pack, slots, kit: str, logos: dict, settings, profiles: dict, single_thread: bool = False) -> None:
    """Worker initializer: what every render shares (`profiles` by video name).
    With `single_thread`, OpenCV runs on one thread: the workers are the
    parallelism, and each one spawning a thread per core oversubscribes."""
    _CTX.update(pack=pack, slots=slots, kit=kit, logos=logos, settings=settings, profiles=profiles)
    if single_thread:
        import cv2

        cv2.setNumThreads(1)


def run(job: Job) -> Done:
    """One render: draw, broadcast chain, demote what the chain washed out."""
    from app.generic.synth import degrade, frame_render

    c = _CTX
    s, prof = c["settings"], c["profiles"].get(job.video)
    rng = np.random.default_rng(job.seed)
    r = frame_render.render_frame(job.rgb, job.people, job.extra, c["pack"], c["slots"], c["kit"],
                                  c["logos"], rng, s, prof)
    out, info = degrade.broadcast(r.frame, rng, s, prof.crf if prof else None)
    n_pos = sum(lb.kind == "logo" for lb in r.labels)
    r = frame_render.demote_faint(r, out, s.generic_synth_min_print_contrast)   # contrast after the chain
    labels = [lb for lb in r.labels if lb.kind == "logo"]
    drawn = [(min(lb.box[2] - lb.box[0], lb.box[3] - lb.box[1]), lb.contrast) for lb in labels]
    return Done(job.name, job.video, job.frame, out, labels, r.ignore, list(r.erased), info,
                weak=len(r.labels) - len(labels), faint=n_pos - len(labels), drawn=drawn)
