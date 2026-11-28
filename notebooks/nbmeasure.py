# nbcode: nbmeasure.py
# ruff: noqa: F821
# Công cụ đo dùng chung cho notebook 01-03 (không phải code production). sync_code.py chép nguyên văn
# notebooks/nbmeasure.py vào ô này; sửa ở file đó. Các tên config, ingest, structure, detect_track,
# visibility, exposure, registry, datatypes là module pipeline đã nạp ở ô load_pipeline_code().
#
# - frame_dump(video): chạy RF-DETR trên MỌI frame một lần, cache JSON.
# - replay(...): chạy lại pass analytics trên dump theo thứ tự của orchestrator:
#   tracker (reset ở shot cut) -> visibility -> tag đồ hoạ; brand_logos() = exposure production.
# - fps_check(...): phép kiểm không cần nhãn: lấy mẫu thưa có cho cùng số giây như mọi frame không.
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

CACHE = config.DATA_ROOT / "results" / "notebook_cache"


# ── model ─────────────────────────────────────────────────────────────────
def class_names() -> list[str]:
    """Tên brand theo class id của checkpoint RF-DETR production (training_config.json)."""
    path = config.get_settings().resolved_rfdetr_model_path()
    return list(config.rfdetr_checkpoint_meta(path)["class_names"])


def _model_tag() -> str:
    s = config.get_settings()
    sha = registry.checkpoint_sha256(s.resolved_rfdetr_model_path()) or "nosha"
    return f"{sha[:8]}_c{s.rfdetr_conf:.2f}"


# ── dump detection mọi frame (có cache) ───────────────────────────────────
def frame_dump(video: Path, refresh: bool = False) -> list[dict]:
    """RF-DETR trên MỌI frame, không tracker: [{t, w, h, dets: [[cls, name, xyxy, conf]]}].

    Cache ở DATA_ROOT/results/notebook_cache, khoá theo video + hash checkpoint +
    ngưỡng confidence. Lần đầu ~1-3 phút cho clip 26 s trên Apple MPS.
    """
    video = Path(video)
    out = CACHE / f"{video.stem}__{_model_tag()}.json"
    if out.exists() and not refresh:
        return json.loads(out.read_text())
    import av

    det = detect_track.LogoDetector()
    dump = []
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for f in c.decode(s):
            img = f.to_ndarray(format="bgr24")
            t = float(f.pts * f.time_base)
            ds = det.detect_boxes(img, t)
            dump.append({"t": t, "w": img.shape[1], "h": img.shape[0],
                         "dets": [[d.class_id, d.raw_name, [round(v, 1) for v in d.xyxy], round(d.conf, 4)]
                                  for d in ds]})
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dump))
    return dump


def source_fps(dump: list[dict]) -> float:
    """fps gốc của dump, từ bước PTS trung vị."""
    ts = np.array([f["t"] for f in dump])
    return float(1.0 / np.median(np.diff(ts)))


# ── structure pass (shot cut + mask đồ hoạ tĩnh) ──────────────────────────
_STRUCTURE: dict = {}


def structure_of(video: Path):
    """Chạy pass 0 tới hết, một lần cho mỗi video (cache trong kernel)."""
    video = Path(video)
    if video not in _STRUCTURE:
        sp = structure.StructurePass.create(video, ingest.probe(video), config.get_settings()).start()
        sp.join()
        _STRUCTURE[video] = sp
    return _STRUCTURE[video]


# ── chạy lại pass analytics ───────────────────────────────────────────────
def sample_indices(dump: list[dict], fps: float, phase: int = 0) -> tuple[list[int], float]:
    """Cứ k frame lấy một, bắt đầu từ `phase` (k = fps gốc / fps), và dt mỗi mẫu đại diện."""
    src = source_fps(dump)
    step = max(1, round(src / fps))
    return list(range(phase, len(dump), step)), step / src


def replay(dump: list[dict], idx: list[int], dt: float, sp=None, vote: bool = False,
           conf: float | None = None, names: list[str] | None = None) -> list:
    """Detection của một lần lấy mẫu: IoU tracker (reset ở cut), visibility, tag đồ hoạ.

    vote=True tái hiện vote brand của tracker mà production dùng trước 2026-11-28.
    Mỗi Detection mang thêm `raw_brand` (nhãn của detector). `conf` bỏ detection dưới
    ngưỡng TRƯỚC tracker, như khi production tăng ngưỡng.
    """
    names = names or class_names()
    cuts = sp.final_cuts() if sp is not None else []
    tr, t_prev, dets = detect_track._IoUTracker(vote=vote), None, []
    for i in idx:
        fr = dump[i]
        t = fr["t"]
        if structure.cut_between(cuts, t_prev, t):
            tr = detect_track._IoUTracker(vote=vote)
        t_prev = t
        raw = [r for r in fr["dets"] if conf is None or r[3] >= conf]
        out = tr.update([(tuple(b), c) for c, _, b, _ in raw])
        for (c, n, b, cf), (tid, vc) in zip(raw, out):
            rn = names[vc] if 0 <= vc < len(names) else n
            d = datatypes.Detection(t=t, class_id=vc, raw_name=rn, brand_key=config.normalize_class(rn),
                                    brand_name=config.display_name(rn), conf=cf, xyxy=tuple(b), track_id=tid,
                                    frame_w=fr["w"], frame_h=fr["h"])
            d.dt = dt
            d.raw_brand = config.normalize_class(names[c] if 0 <= c < len(names) else n)
            dets.append(d)
    visibility.annotate(dets)
    if sp is not None:
        sp.tag_graphics(dets)
    return dets


def brand_logos(dets: list, dt: float, sp=None) -> list[dict]:
    """Kết quả exposure production theo brand (chỉ detection live): giây, segment, giây chất lượng…"""
    live = [d for d in dets if d.context == "live"]
    return exposure.aggregate_logos(live, 1.0 / dt, cuts=sp.final_cuts() if sp is not None else [])


def brand_seconds(dets: list, dt: float, sp=None) -> dict[str, float]:
    """Giây báo cáo theo brand."""
    return {lg["class"]: lg["totalExposureSeconds"] for lg in brand_logos(dets, dt, sp)}


# ── phép kiểm không cần nhãn: lấy mẫu thưa có cho cùng số giây? ───────────
def fps_check(dumps: dict, sps: dict, fps: float, vote: bool = False, conf: float | None = None,
              min_seconds: float = 2.0) -> dict:
    """So `fps` với cùng pipeline trên mọi frame, qua mọi pha lấy mẫu.

    bias = trung bình theo pha của tổng/chuẩn - 1, kèm khoảng theo pha; WAPE = Σ|sai số|/chuẩn
    trên brand có >= `min_seconds` giây chuẩn. Không vote thì trung bình mọi pha đúng bằng
    tổng mọi frame theo cách dựng, nên bias ~0 là kiểm tra nhất quán; WAPE và khoảng theo pha
    mới là sai số lấy mẫu thật. `per_brand` = {(clip, brand): giây trung bình theo pha} cho
    MỌI brand, để so theo brand mà không phải chạy lại.
    """
    names = class_names()
    truth, big = {}, []
    for k, dump in dumps.items():
        idx, dt = sample_indices(dump, source_fps(dump))
        truth[k] = brand_seconds(replay(dump, idx, dt, sps.get(k), vote, conf, names), dt, sps.get(k))
        big += [(k, b) for b, v in truth[k].items() if v >= min_seconds]
    total_truth = sum(truth[k][b] for k, b in big)
    n_phases = max(1, round(min(source_fps(d) for d in dumps.values()) / fps))
    totals, wapes, per_brand = [], [], Counter()
    for ph in range(n_phases):
        est = {}
        for k, dump in dumps.items():
            idx, dt = sample_indices(dump, fps, ph)
            est[k] = brand_seconds(replay(dump, idx, dt, sps.get(k), vote, conf, names), dt, sps.get(k))
        for k in est:
            for b, v in est[k].items():
                per_brand[(k, b)] += v / n_phases
        totals.append(sum(est[k].get(b, 0.0) for k, b in big))
        wapes.append(sum(abs(est[k].get(b, 0.0) - truth[k][b]) for k, b in big) / max(total_truth, 1e-9))
    return {"fps": fps, "vote": vote, "phases": n_phases, "truth_s": round(total_truth, 2),
            "bias": float(np.mean(totals) / total_truth - 1), "bias_min": min(totals) / total_truth - 1,
            "bias_max": max(totals) / total_truth - 1, "wape": float(np.mean(wapes)),
            "phase_totals": [round(x, 2) for x in totals], "per_brand": dict(per_brand)}


def vote_flips(dumps: dict, sps: dict, fps: float = 2.0) -> list[dict]:
    """Detection live bị vote của tracker đổi brand ở `fps`, qua mọi pha."""
    names, out = class_names(), []
    for k, dump in dumps.items():
        n_phases = max(1, round(source_fps(dump) / fps))
        for ph in range(n_phases):
            idx, dt = sample_indices(dump, fps, ph)
            for d in replay(dump, idx, dt, sps.get(k), vote=True, names=names):
                if d.context == "live" and d.brand_key != d.raw_brand:
                    out.append({"clip": k, "t": d.t, "raw": d.raw_brand, "voted": d.brand_key,
                                "conf": d.conf, "xyxy": d.xyxy})
    return out


def pair_counts(flips: list[dict]) -> Counter:
    return Counter((f["raw"], f["voted"]) for f in flips)


