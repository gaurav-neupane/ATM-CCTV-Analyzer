"""Dense pass: face detection, assignment and alignment on confirmed (or gallery) tracks.

Detection runs on the detection view of an upper-body crop. Alignment, crops
and all scoring use ORIGINAL pixels.
"""

from __future__ import annotations

import logging
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .detview import detview, frame_p95_luma
from .persons import intersect_windows, iou, merge_windows
from .types import FaceObs, PersonTrack

log = logging.getLogger(__name__)
HEAD_IDX = (0, 1, 2, 3, 4)


@dataclass
class DenseStats:
    frames: int = 0
    frames_with_face: int = 0
    dropped_inconsistent: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def face_visible_frac(self) -> float:
        return self.frames_with_face / self.frames if self.frames else 0.0


class _Interp:
    """Linear interpolation of xyxy boxes and keypoints from coarse samples."""

    def __init__(self, track: PersonTrack, hold_s: float):
        self.t = np.array([s.pts for s in track.samples], np.float64)
        self.b = np.stack([s.bbox for s in track.samples]).astype(np.float64)
        self.k = np.stack([s.kpts for s in track.samples]).astype(np.float64)
        fb = [s.face_bbox if s.face_bbox is not None else s.bbox for s in track.samples]
        self.f = np.stack(fb).astype(np.float64)
        self.hold = hold_s
        self.source = track.source

    def at(self, pts: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
        t = self.t
        if pts < t[0]:
            mode = "hold" if t[0] - pts <= self.hold else "extrapolated"
            return self.b[0], self.k[0], self.f[0], mode
        if pts > t[-1]:
            mode = "hold" if pts - t[-1] <= self.hold else "extrapolated"
            return self.b[-1], self.k[-1], self.f[-1], mode
        i = int(np.searchsorted(t, pts))
        if i < len(t) and abs(t[i] - pts) < 1e-6:
            return self.b[i], self.k[i], self.f[i], "sample"
        i0, i1 = max(0, i - 1), min(len(t) - 1, i)
        if t[i1] - t[i0] > 2.5:  # long gap in the track: treat as hold of the nearer sample
            j = i0 if pts - t[i0] < t[i1] - pts else i1
            return self.b[j], self.k[j], self.f[j], "gap"
        a = (pts - t[i0]) / max(1e-9, t[i1] - t[i0])
        b = (1 - a) * self.b[i0] + a * self.b[i1]
        k = self.k[i0].copy() if a < 0.5 else self.k[i1].copy()
        k[:, :2] = (1 - a) * self.k[i0][:, :2] + a * self.k[i1][:, :2]
        k[:, 2] = np.minimum(self.k[i0][:, 2], self.k[i1][:, 2])
        f = (1 - a) * self.f[i0] + a * self.f[i1]
        return b, k, f, "interp"


def _clip_box(b, W, H):
    x0, y0, x1, y1 = b
    return int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))


def _expand(b, f):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w, h = (b[2] - b[0]) * f, (b[3] - b[1]) * f
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def crop_with_margin(frame: np.ndarray, bbox, margin: float = 0.25, square: bool = False) -> np.ndarray:
    return crop_with_origin(frame, bbox, margin, square)[0]


def crop_with_origin(
    frame: np.ndarray, bbox, margin: float = 0.25, square: bool = False
) -> tuple[np.ndarray, tuple[int, int]]:
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    w, h = x1 - x0, y1 - y0
    if square:
        s = max(w, h)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x0, x1, y0, y1 = cx - s / 2, cx + s / 2, cy - s / 2, cy + s / 2
        w = h = s
    x0, y0 = max(0, int(x0 - margin * w)), max(0, int(y0 - margin * h))
    x1, y1 = min(W, int(x1 + margin * w)), min(H, int(y1 + margin * h))
    return frame[y0:y1, x0:x1].copy(), (x0, y0)


def align(frame: np.ndarray, lmk5: np.ndarray) -> np.ndarray:
    from uniface.face_utils import face_alignment

    aligned, _ = face_alignment(frame, lmk5.astype(np.float32), image_size=112)
    return aligned


def is_valid_face_geometry(bbox: np.ndarray, lmk5: np.ndarray) -> bool:
    """Fast anatomical sanity check on 5-point SCRFD landmarks to reject legs, hands, road patches & glare."""
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    w, h = x1 - x0, y1 - y0
    if w <= 1.0 or h <= 1.0:
        return False
    ar = w / h
    if not (0.50 <= ar <= 1.70):
        return False
    pts = np.asarray(lmk5, np.float64)
    if pts.shape != (5, 2) or not np.isfinite(pts).all():
        return False
    le, re, nose, lm, rm = pts
    eye_vec = re - le
    iod = float(np.linalg.norm(eye_vec))
    if iod < 4.0:
        return False
    # Rotate landmarks so the eye line is horizontal (handles tilted/rolled heads cleanly).
    angle = float(np.arctan2(eye_vec[1], eye_vec[0]))
    if abs(angle) > np.deg2rad(65.0):
        return False
    c, s = float(np.cos(-angle)), float(np.sin(-angle))
    rot = np.array([[c, -s], [s, c]], np.float64)
    rp = (pts - le) @ rot.T
    r_le, r_re, r_nose, r_lm, r_rm = rp
    eye_y = 0.5 * (r_le[1] + r_re[1])
    mouth_y = 0.5 * (r_lm[1] + r_rm[1])
    # In a valid face (roll-normalised): left eye left of right eye, eyes above nose, nose above mouth.
    if r_re[0] <= r_le[0]:
        return False
    if not (eye_y < r_nose[1] < mouth_y):
        return False
    mouth_w = float(np.linalg.norm(rm - lm))
    eye_to_mouth = mouth_y - eye_y
    if not (0.35 <= mouth_w / iod <= 2.00):
        return False
    if not (0.45 <= eye_to_mouth / iod <= 2.50):
        return False
    return True


def _below_shoulder_line(cy: float, box: np.ndarray, kpts: np.ndarray) -> bool:
    """Return True when a candidate face center sits clearly below the person's shoulder line."""
    bh = max(1.0, float(box[3] - box[1]))
    sh_ys = [float(kpts[i, 1]) for i in (5, 6) if len(kpts) > i and float(kpts[i, 2]) >= 0.3]
    if sh_ys:
        return cy > (max(sh_ys) + 0.15 * bh)
    return cy > (float(box[1]) + 0.55 * bh)


def _region_and_anchor(box, kpts, fbox, source: str, mode: str, W: int, H: int, cfg):
    bh = max(1.0, float(box[3] - box[1]))
    if source == "face":
        region = _expand(fbox, 2.0 if mode in ("sample", "interp") else 2.6)
        anchor = ((fbox[0] + fbox[2]) / 2, (fbox[1] + fbox[3]) / 2)
        norm_h = max(1.0, float(fbox[3] - fbox[1])) * 2.5
        head_visible = True
    else:
        top = box.copy()
        top[3] = box[1] + float(cfg.dense.upper_body_frac) * bh
        m = float(cfg.dense.margin)
        w = top[2] - top[0]
        h = top[3] - top[1]
        region = np.array([top[0] - m * w, top[1] - m * h, top[2] + m * w, top[3] + m * h])
        if mode == "extrapolated":
            region = _expand(region, 1.5)
        vis = [(kpts[i, 0], kpts[i, 1]) for i in HEAD_IDX if kpts[i, 2] >= 0.3]
        head_visible = bool(vis)
        if vis:
            a = np.asarray(vis)
            anchor = (float(a[:, 0].mean()), float(a[:, 1].mean()))
        else:
            anchor = ((box[0] + box[2]) / 2, box[1] + 0.12 * bh)
        norm_h = bh
    return region, anchor, norm_h, head_visible


def _decode_ahead_all(src, windows: list[tuple[float, float]], step: int, maxsize: int = 16):
    """Decode `iter_all` across active track intervals on a background thread."""
    q: queue.Queue = queue.Queue(maxsize=maxsize)
    stop = threading.Event()
    err: list[BaseException] = []

    def run():
        try:
            for a, b in windows:
                for item in src.iter_all(a, b, step=step):
                    if stop.is_set():
                        return
                    q.put(item)
        except BaseException as e:  # noqa: BLE001
            err.append(e)
        finally:
            q.put(None)

    th = threading.Thread(target=run, daemon=True, name="dense-decode")
    th.start()

    def gen():
        try:
            while True:
                item = q.get()
                if item is None:
                    if err:
                        raise err[0]
                    return
                yield item
        finally:
            stop.set()
            while th.is_alive():
                try:
                    q.get_nowait()
                except Exception:
                    th.join(timeout=0.05)

    return gen()


def dense_pass(
    src,
    tracks: list[PersonTrack],
    registry,
    cfg,
    t0: float | None = None,
    t1: float | None = None,
    step: int = 1,
    progress: Callable[[float, str], None] | None = None,
) -> dict[int, tuple[list[FaceObs], DenseStats]]:
    """Decode the active track intervals once and process every track whose (padded) span covers the frame."""
    if not tracks:
        return {}
    fdet = registry.face_det()
    pad = float(cfg.dense.pad_s)
    spans = {t.track_id: (t.t_start - pad, t.t_end + pad) for t in tracks}
    interps = {t.track_id: _Interp(t, float(cfg.dense.hold_s)) for t in tracks}
    sources = {t.track_id: t.source for t in tracks}
    windows = merge_windows(list(spans.values()), gap=2.0, lo=0.0)
    if t0 is not None or t1 is not None:
        lo = max(0.0, min(s[0] for s in spans.values())) if t0 is None else t0
        hi = max(s[1] for s in spans.values()) if t1 is None else t1
        windows = intersect_windows(windows, [(lo, hi)])
    out: dict[int, tuple[list[FaceObs], DenseStats]] = {tid: ([], DenseStats()) for tid in spans}
    face_ids: dict[int, list[int]] = {tid: [] for tid in spans}
    last_box: dict[int, np.ndarray | None] = {tid: None for tid in spans}
    next_fid = {tid: 0 for tid in spans}
    max_d = float(cfg.dense.max_anchor_dist)
    min_iod_skip = float(cfg.dense.get("min_iod_skip", 8.0))
    main_face_conf = float(cfg.dense.face_conf)
    fallback_face_conf = float(cfg.dense.get("fallback_face_conf", min(main_face_conf, 0.35)))
    dense_sz = int(cfg.dense.get("face_input_size", 320))
    fdet_lock = getattr(registry, "_lock", None)
    fdet_size = None
    fdet_conf = None
    if fdet_lock is not None:
        fdet_lock.acquire()
    try:
        if dense_sz > 0 and hasattr(fdet, "input_size"):
            fdet_size = fdet.input_size
            fdet.input_size = (dense_sz, dense_sz)
        if hasattr(fdet, "confidence_threshold"):
            fdet_conf = fdet.confidence_threshold
            fdet.confidence_threshold = min(main_face_conf, fallback_face_conf)
    except Exception:
        if fdet_lock is not None:
            fdet_lock.release()
        raise
    total = max(1, int(sum(max(0.0, b - a) for a, b in windows) * src.fps / step))
    n_threads = max(1, int(cfg.coarse.get("face_threads", 2)))
    pool = ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="dense-faces") if len(spans) > 1 else None
    n = 0
    try:
        for pts, idx, frame in _decode_ahead_all(src, windows, step=step):
            n += 1
            H, W = frame.shape[:2]
            p95 = None
            prepared = []
            for tid, (s0, s1) in spans.items():
                if not (s0 <= pts <= s1):
                    continue
                r = interps[tid].at(pts)
                if r is None:
                    continue
                box, kpts, fbox, mode = r
                stats = out[tid][1]
                stats.frames += 1
                region, anchor, norm_h, head_visible = _region_and_anchor(
                    box, kpts, fbox, sources[tid], mode, W, H, cfg
                )
                x0, y0, x1, y1 = _clip_box(region, W, H)
                if x1 - x0 < 16 or y1 - y0 < 16:
                    continue
                crop_raw = frame[y0:y1, x0:x1]
                ch, cw = crop_raw.shape[:2]
                # Adaptive 2x cubic upscale for small/distant/crouching crops so SCRFD catches partial faces.
                scale = 2.0 if (max(ch, cw) < 200) else 1.0
                if scale > 1.0:
                    import cv2

                    crop_in = cv2.resize(crop_raw, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)
                else:
                    crop_in = crop_raw
                view, corrected = detview(crop_in, cfg)
                prepared.append((tid, box, kpts, fbox, anchor, norm_h, head_visible, x0, y0, scale, view, corrected, stats))
            if not prepared:
                if progress and n % 10 == 0:
                    progress(min(0.99, n / total), f"dense pass {n}/{total} frames")
                continue
            det_lists = (
                list(pool.map(lambda p: fdet.detect(p[10]), prepared))
                if (pool and len(prepared) > 1)
                else [fdet.detect(p[10]) for p in prepared]
            )
            # Global greedy 1:1 face-to-track assignment so two overlapping tracks
            # cannot claim the exact same face detection in one frame.
            candidates = []
            for pi, ((tid, box, kpts, fbox, anchor, norm_h, head_visible, x0, y0, scale, _view, corrected, stats), dets) in enumerate(
                zip(prepared, det_lists)
            ):
                if not dets:
                    continue
                ebox = _expand(box, 1.2) if sources[tid] == "person" else _expand(fbox, 3.0)
                for d in dets:
                    b = (d.bbox[:4] / scale) + np.array([x0, y0, x0, y0])
                    lmk = (d.landmarks / scale) + np.array([x0, y0])
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    if not (ebox[0] <= cx <= ebox[2] and ebox[1] <= cy <= ebox[3]):
                        continue
                    if sources[tid] == "person" and _below_shoulder_line(float(cy), box, kpts):
                        continue
                    if not is_valid_face_geometry(b, lmk):
                        continue
                    dist = float(np.hypot(cx - anchor[0], cy - anchor[1]) / norm_h)
                    conf = float(d.confidence)
                    # Require main confidence normally; allow fallback confidence only tightly at head anchor.
                    if conf < main_face_conf and not (conf >= fallback_face_conf and dist <= 0.25):
                        continue
                    if dist <= max_d:
                        candidates.append((dist, -conf, pi, d, b, lmk))

            candidates.sort(key=lambda item: (item[0], item[1]))
            assigned: dict[int, tuple] = {}
            claimed_boxes: list[np.ndarray] = []
            for _dist, _neg_c, pi, d, b, lmk in candidates:
                if pi in assigned:
                    continue
                if any(iou(b, cb) >= 0.40 for cb in claimed_boxes):
                    continue
                assigned[pi] = (d, b, lmk)
                claimed_boxes.append(b)

            for pi, (d, b, lmk) in assigned.items():
                tid, box, _kpts, fbox, anchor, norm_h, head_visible, x0, y0, _scale, _view, corrected, stats = prepared[pi]
                if float(np.linalg.norm(lmk[1] - lmk[0])) < min_iod_skip:
                    continue
                # face-level IoU identity for temporal consistency
                lb = last_box[tid]
                if lb is None or iou(lb, b) < 0.2:
                    next_fid[tid] += 1
                last_box[tid] = b
                face_ids[tid].append(next_fid[tid])
                if p95 is None:
                    p95 = frame_p95_luma(frame)
                touches_top = bool(box[1] <= 2)
                edge = bool(b[0] <= 2 or b[1] <= 2 or b[2] >= W - 2 or b[3] >= H - 2)
                fcrop, forigin = crop_with_origin(frame, b, 0.15, square=True)
                obs = FaceObs(
                    track_id=tid,
                    frame_idx=idx,
                    pts=float(pts),
                    bbox=b.astype(np.float32),
                    lmk5=lmk.astype(np.float32),
                    det_conf=float(d.confidence),
                    aligned=align(frame, lmk),
                    raw_crop=crop_with_margin(frame, b, 0.25),
                    head_out_of_frame=bool(touches_top and not head_visible and sources[tid] == "person"),
                    frame_shape=(H, W),
                    touches_edge=edge,
                    detview_corrected=corrected,
                    frame_p95_luma=float(p95),
                    face_crop=fcrop,
                    face_crop_origin=forigin,
                )
                out[tid][0].append(obs)
                stats.frames_with_face += 1
            if progress and n % 10 == 0:
                progress(min(0.99, n / total), f"dense pass {n}/{total} frames")
    finally:
        if pool:
            pool.shutdown(wait=True)
        try:
            if fdet_size is not None:
                fdet.input_size = fdet_size
            if fdet_conf is not None:
                fdet.confidence_threshold = fdet_conf
        finally:
            if fdet_lock is not None:
                fdet_lock.release()

    for tid, (obs, stats) in out.items():
        ids = face_ids[tid]
        keep = []
        for i, o in enumerate(obs):
            if 0 < i < len(obs) - 1 and ids[i - 1] == ids[i + 1] != ids[i]:
                stats.dropped_inconsistent += 1
                stats.frames_with_face -= 1
                continue
            keep.append(o)
        out[tid] = (keep, stats)
    return out
