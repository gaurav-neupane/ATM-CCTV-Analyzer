"""Per-video automatic scene anchor detection (ATM + door) and inside-ATM scoring.

Runs once per video on a median background frame (erasing moving people) to locate
the ATM machine and door, then scores each track using:
  1. Manual `atm_zone` polygon (highest priority if configured)
  2. Mode A — Dual-anchor (ATM + Door): relative distance, inward trajectory, door-dwell guard
  3. Mode B — ATM proximity (ATM only): normalised distance + dwell + low horizontal speed
  4. Mode C — Fascia fallback (neither detected): relative height + face IOD + dwell + speed

Tracks below threshold are soft-tagged `outside_zone=True` (never hard-deleted).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .linking import point_in_polygon

log = logging.getLogger(__name__)

ATM_PROMPTS = ["atm machine", "cash machine", "bank kiosk"]
DOOR_PROMPTS = ["glass door", "entrance door", "door", "door frame", "glass entrance", "entrance"]


def _scene_cfg(cfg) -> dict[str, Any]:
    s = cfg.get("scene") if hasattr(cfg, "get") else {}
    return dict(s or {})


def build_median_frame(src, n_samples: int = 7) -> np.ndarray | None:
    """Build a per-pixel median frame across evenly spaced timestamps to erase moving people."""
    dur = float(getattr(src, "duration", 0.0) or 0.0)
    st = float(getattr(src, "start_time", 0.0) or 0.0)
    if dur <= 0.1:
        return src.get(st)
    n = max(1, min(11, int(n_samples)))
    lo = st + min(0.5, dur * 0.05)
    hi = st + max(dur * 0.95, dur - 0.5)
    times = [lo] if n == 1 else np.linspace(lo, hi, n).tolist()
    frames: list[np.ndarray] = []
    for t in times:
        f = src.get(float(t))
        if f is not None and f.size:
            frames.append(f)
    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]
    ref_h, ref_w = frames[0].shape[:2]
    aligned = [f for f in frames if f.shape[:2] == (ref_h, ref_w)]
    if len(aligned) == 1:
        return aligned[0]
    return np.median(np.stack(aligned, axis=0), axis=0).astype(np.uint8)


def _norm_box(xyxy, W: int, H: int) -> list[float]:
    return [
        round(max(0.0, min(1.0, float(xyxy[0]) / W)), 4),
        round(max(0.0, min(1.0, float(xyxy[1]) / H)), 4),
        round(max(0.0, min(1.0, float(xyxy[2]) / W)), 4),
        round(max(0.0, min(1.0, float(xyxy[3]) / H)), 4),
    ]


def _box_dist(px: float, py: float, box: list[float]) -> float:
    """Shortest Euclidean distance from point (px, py) to axis-aligned box [x0, y0, x1, y1]."""
    x0, y0, x1, y1 = box
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return float(np.hypot(dx, dy))


def _in_box(px: float, py: float, box: list[float], pad: float = 0.0) -> bool:
    x0, y0, x1, y1 = box
    return (x0 - pad) <= px <= (x1 + pad) and (y0 - pad) <= py <= (y1 + pad)


def detect_scene_anchors(src, registry, cfg) -> dict[str, Any]:
    """Detect `atm_box` and `door_box` once per video using YOLO-World (optional)."""
    sc = _scene_cfg(cfg)
    if not bool(sc.get("auto_detect", True)):
        return {"mode": "fascia_fallback", "atm_box": None, "door_box": None, "atm_conf": 0.0, "door_conf": 0.0}

    loader = getattr(registry, "yolo_world", None)
    model = loader() if callable(loader) else None
    if model is None:
        return {"mode": "fascia_fallback", "atm_box": None, "door_box": None, "atm_conf": 0.0, "door_conf": 0.0}

    frame = build_median_frame(src, int(sc.get("median_samples", 7)))
    if frame is None:
        return {"mode": "fascia_fallback", "atm_box": None, "door_box": None, "atm_conf": 0.0, "door_conf": 0.0}

    H, W = frame.shape[:2]
    atm_prompts = list(sc.get("atm_prompts") or ATM_PROMPTS)
    door_prompts = list(sc.get("door_prompts") or DOOR_PROMPTS)
    prompts = atm_prompts + door_prompts
    conf_thr = float(sc.get("det_conf", 0.20))

    try:
        model.set_classes(prompts)
        results = model.predict(frame, conf=conf_thr, imgsz=640, verbose=False, device=registry.device)
    except Exception as e:
        log.warning("YOLO-World scene anchor detection failed; falling back to fascia heuristics: %s", e)
        return {"mode": "fascia_fallback", "atm_box": None, "door_box": None, "atm_conf": 0.0, "door_conf": 0.0}

    atm_box, atm_conf = None, 0.0
    door_box, door_conf = None, 0.0
    n_atm = len(atm_prompts)

    if results and results[0].boxes is not None and len(results[0].boxes):
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for b, c, k in zip(xyxy, confs, clss):
            area_frac = float((b[2] - b[0]) * (b[3] - b[1])) / max(1.0, float(W * H))
            if area_frac < 0.01 or area_frac > 0.85:
                continue
            if 0 <= k < n_atm and float(c) > atm_conf:
                atm_box = _norm_box(b, W, H)
                atm_conf = round(float(c), 4)
            elif k >= n_atm and float(c) > door_conf:
                door_box = _norm_box(b, W, H)
                door_conf = round(float(c), 4)

    if atm_box and door_box:
        mode = "dual_anchor"
    elif atm_box:
        mode = "atm_proximity"
    else:
        mode = "fascia_fallback"

    log.info("Scene anchors detected: mode=%s atm=%s(%.2f) door=%s(%.2f)", mode, atm_box, atm_conf, door_box, door_conf)
    return {
        "mode": mode,
        "atm_box": atm_box,
        "door_box": door_box,
        "atm_conf": atm_conf,
        "door_conf": door_conf,
    }


def _track_points(track, W: int, H: int) -> list[tuple[float, float, float]]:
    """Return [(t, nx, ny), ...] normalised anchor points (footpoint for full body, hip/torso if cropped)."""
    pts: list[tuple[float, float, float]] = []
    for s in track.samples:
        x0, y0, x1, y1 = [float(v) for v in s.bbox]
        if track.source == "face":
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        elif y1 >= H - 4:
            cx, cy = (x0 + x1) / 2.0, y0 + 0.65 * (y1 - y0)
        else:
            # Footpoint is the most reliable indoor/outdoor boundary anchor under perspective.
            cx, cy = (x0 + x1) / 2.0, y1
        pts.append((float(s.pts), cx / max(1.0, float(W)), cy / max(1.0, float(H))))
    return pts


def score_track_inside_atm(
    track,
    anchors: dict[str, Any] | None,
    rois: dict[str, Any] | None,
    W: int,
    H: int,
    cam: str,
    cfg,
) -> tuple[bool, float, str, str]:
    """Return `(inside, score_0_to_1, reason, mode)` for one coarse track."""
    if not track.samples or W <= 0 or H <= 0:
        return False, 0.0, "empty track", "none"

    sc = _scene_cfg(cfg)
    coarse_cfg = cfg.coarse
    pts = _track_points(track, W, H)
    dur = max(0.0, float(track.t_end - track.t_start))
    heights = [float(s.bbox[3] - s.bbox[1]) / max(1.0, float(H)) for s in track.samples]
    max_h = max(heights)
    max_iod = max((float(getattr(s, "face_iod", 0.0) or 0.0) for s in track.samples), default=0.0)

    # Mean horizontal pass-by speed (normalised frame widths per second).
    xs = [p[1] for p in pts]
    if len(pts) >= 2 and dur > 0.1:
        span_x = max(xs) - min(xs)
        horiz_speed = span_x / dur
    else:
        horiz_speed = 0.0

    # 1. Manual atm_zone polygon always wins when configured.
    poly = (rois or {}).get("atm_zone")
    if poly and len(poly) >= 3:
        min_frac = float(coarse_cfg.get("atm_zone_min_frac", 0.30))
        min_inside_s = float(sc.get("atm_zone_min_inside_s", 1.0))
        inside_flags = [point_in_polygon(nx, ny, poly) for _t, nx, ny in pts]
        frac = sum(1 for v in inside_flags if v) / max(1, len(inside_flags))
        inside_s = dur * frac
        ok = frac >= min_frac and (inside_s >= min_inside_s or dur < min_inside_s)
        reason = f"inside atm_zone ({frac:.0%}, {inside_s:.1f}s)" if ok else f"footpoint outside atm_zone ({frac:.0%})"
        return ok, round(frac, 4), reason, "atm_zone_polygon"

    anchors = anchors or {}
    atm_box = anchors.get("atm_box")
    door_box = anchors.get("door_box")
    min_dwell_s = float(sc.get("min_dwell_s", 2.0))
    max_passby_speed = float(sc.get("max_passby_speed", 0.25))
    thr = float(sc.get("inside_atm_thresh", 0.45))

    # 2. Mode A — Dual-anchor (ATM + Door).
    if atm_box and door_box:
        d_atm = [_box_dist(nx, ny, atm_box) for _t, nx, ny in pts]
        d_door = [_box_dist(nx, ny, door_box) for _t, nx, ny in pts]
        closer_atm_frac = sum(1 for da, dd in zip(d_atm, d_door) if da <= dd) / max(1, len(pts))
        in_door_frac = sum(1 for _t, nx, ny in pts if _in_box(nx, ny, door_box, pad=0.02)) / max(1, len(pts))

        k = max(1, len(d_atm) // 4)
        start_d = float(np.median(d_atm[:k]))
        end_d = float(np.median(d_atm[-k:]))
        min_d = float(min(d_atm))
        atm_h = max(0.05, float(atm_box[3] - atm_box[1]))
        moved_toward_atm = (start_d - end_d) > 0.04 or min_d <= atm_h * 0.65

        dwell_score = min(1.0, dur / max(0.5, min_dwell_s))
        prox_score = max(0.0, 1.0 - min_d / max(0.15, atm_h * 1.4))
        speed_penalty = 0.25 if (dur < min_dwell_s and horiz_speed > max_passby_speed) else 0.0
        door_penalty = 0.35 if (in_door_frac >= 0.65 and not moved_toward_atm) else 0.0

        score = 0.40 * closer_atm_frac + 0.35 * prox_score + 0.25 * dwell_score + (0.15 if moved_toward_atm else 0.0)
        score = max(0.0, min(1.0, score - speed_penalty - door_penalty))
        ok = score >= thr or (track.source == "face" and max_iod >= 25.0)
        reason = (
            f"dual-anchor score={score:.2f} (atm_side={closer_atm_frac:.0%}, door_hold={in_door_frac:.0%})"
            if not ok
            else f"near ATM (score={score:.2f})"
        )
        return ok, round(score, 4), reason, "dual_anchor"

    # 3. Mode B — ATM proximity only (door not detected).
    if atm_box:
        d_atm = [_box_dist(nx, ny, atm_box) for _t, nx, ny in pts]
        min_d = float(min(d_atm))
        atm_h = max(0.05, float(atm_box[3] - atm_box[1]))
        prox_radius = atm_h * float(sc.get("proximity_radius_h", 1.35))
        prox_score = max(0.0, 1.0 - min_d / max(0.15, prox_radius))
        dwell_score = min(1.0, dur / max(0.5, min_dwell_s))
        size_score = min(1.0, max_h / 0.35)
        speed_penalty = 0.30 if (dur < min_dwell_s and horiz_speed > max_passby_speed) else 0.0

        score = max(0.0, min(1.0, 0.50 * prox_score + 0.30 * dwell_score + 0.20 * size_score - speed_penalty))
        ok = score >= thr or (track.source == "face" and max_iod >= 25.0)
        reason = f"outside ATM proximity (score={score:.2f}, d={min_d:.2f})" if not ok else f"near ATM (score={score:.2f})"
        return ok, round(score, 4), reason, "atm_proximity"

    # 4. Mode C — Fascia / no-anchor fallback (relative height + face IOD + dwell + speed).
    key = "min_person_h_frac_lobby" if cam == "lobby" else "min_person_h_frac_fascia"
    min_h_frac = float(coarse_cfg.get(key, 0.15 if cam == "lobby" else 0.22))
    if track.source == "face":
        return True, 1.0, "direct face track", "fascia_fallback"

    size_score = min(1.0, max_h / max(0.05, min_h_frac * 1.6))
    iod_score = min(1.0, max_iod / 28.0) if max_iod > 0 else 0.0
    dwell_score = min(1.0, dur / max(0.5, min_dwell_s))
    speed_penalty = 0.30 if (dur < min_dwell_s and horiz_speed > max_passby_speed) else 0.0

    # Fast short pass-through far from camera gets soft-tagged likely_outside.
    # Also reject boxes whose bottom edge (y1) stays in the top 35% of the frame (background legs behind door),
    # or upper-half lateral passersby that never reach the foreground ATM zone.
    med_y1_frac = float(np.median([float(s.bbox[3]) / max(1.0, float(H)) for s in track.samples]))
    max_y1_frac = float(max(float(s.bbox[3]) / max(1.0, float(H)) for s in track.samples))
    far_top_edge = med_y1_frac < float(sc.get("min_y1_frac", 0.35))
    lateral_upper = max_y1_frac < 0.55 and (horiz_speed > 0.18 or dur < 1.5)
    score = max(0.0, min(1.0, 0.50 * max(size_score, iod_score) + 0.30 * dwell_score + 0.20 * size_score - speed_penalty))
    ok = (not far_top_edge) and (not lateral_upper) and (max_h >= min_h_frac) and score >= float(sc.get("fallback_thresh", 0.38))
    if not ok:
        if far_top_edge:
            reason = f"likely outside/background (y1={med_y1_frac:.2f}<0.35)"
        elif lateral_upper:
            reason = f"likely outside/lateral pass-by (max_y1={max_y1_frac:.2f}, speed={horiz_speed:.2f})"
        elif max_h < min_h_frac:
            reason = f"likely outside (h={max_h:.2f}<{min_h_frac:.2f})"
        else:
            reason = f"brief pass-by (dur={dur:.1f}s, speed={horiz_speed:.2f})"
    else:
        reason = f"foreground ATM track (score={score:.2f})"
    return ok, round(score, 4), reason, "fascia_fallback"
