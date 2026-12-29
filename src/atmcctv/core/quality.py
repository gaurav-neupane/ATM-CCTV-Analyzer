"""Per-face quality: learned FIQA + interpretable sub-scores, caps and grade.

All measures use original pixels (aligned crop / face crop). Normalisations use
fixed bounds so scores are comparable across clips.
"""

from __future__ import annotations

import logging
import math
from typing import Callable

import cv2
import numpy as np

from . import flags as flagmod
from .types import FaceObs, QualityResult, ScoredFace

log = logging.getLogger(__name__)

# CelebAMask-HQ 19-class order (verified against uniface.draw.FACE_PARSING_LABELS)
(
    SKIN,
    L_BROW,
    R_BROW,
    L_EYE,
    R_EYE,
    EYE_G,
    L_EAR,
    R_EAR,
    EAR_R,
    NOSE,
    MOUTH,
    U_LIP,
    L_LIP,
    NECK,
    NECK_L,
    CLOTH,
    HAIR,
    HAT,
) = range(1, 19)
VISIBLE = (SKIN, L_BROW, R_BROW, L_EYE, R_EYE, NOSE, MOUTH, U_LIP, L_LIP)

DEFAULT_FIQA_BOUNDS = (-0.15, 0.65)  # CCTV-realistic defaults (overhead/angled faces score -0.10 to +0.30)
PARSE_UNRELIABLE_HAT = 0.6
UNKNOWN_VISIBLE = 0.5  # neutral occlusion value when parsing is unreliable


def clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


# ------------------------------------------------------------------ pure maths


def sub_scores(raw: dict, cfg) -> dict[str, float]:
    lo, hi = (
        cfg.quality.fiqa_bounds
        if cfg.quality.fiqa_bounds and cfg.quality.fiqa_bounds[0] is not None
        else DEFAULT_FIQA_BOUNDS
    )
    s = {}
    s["fiqa"] = clip01((raw["fiqa_raw"] - lo) / max(1e-9, hi - lo))
    v = max(raw["lap_var"], 1e-6)
    s["sharpness"] = clip01((math.log10(v) - math.log10(20)) / (math.log10(500) - math.log10(20)))
    s["pose"] = clip01(1 - math.sqrt((raw["yaw"] / 60) ** 2 + (raw["pitch"] / 40) ** 2))
    mu, c, r = raw["mean_luma"], raw["clip_frac"], raw["lr_ratio"]
    e = 1 - clip01((abs(mu - 0.5) - 0.25) / 0.25)
    k = 1 - clip01(c / 0.2)
    y = 1 - clip01((r - 1.2) / 0.8)
    s["illumination"] = float((e * k * y) ** (1 / 3)) if e * k * y > 0 else 0.0
    s["occlusion"] = clip01((raw["visible_frac"] - 0.3) / 0.6)
    s["resolution"] = clip01((raw["iod_px"] - 15) / 45)
    return s


def grade_of(total: float, cfg) -> str:
    if total >= float(cfg.quality.grade_a):
        return "A"
    if total >= float(cfg.quality.grade_b):
        return "B"
    return "C"


def finalize(raw: dict, flags: list[str], cfg, *, touches_edge: bool, head_out_of_frame: bool) -> QualityResult:
    sub = sub_scores(raw, cfg)
    w = dict(cfg.quality.weights)
    total = 100.0 * sum(float(w[k]) * sub[k] for k in w)
    caps = []
    cap_val = float(cfg.quality.grade_b) - 1.0  # 54 with default grade_b=55
    if raw["iod_px"] < float(cfg.quality.iod_min_px):
        caps.append(f"IOD < {cfg.quality.iod_min_px} px")
    if touches_edge:
        caps.append("face box touches frame edge")
    if head_out_of_frame:
        caps.append("head out of frame")
    if raw["visible_frac"] < 0.35:
        caps.append("visible face fraction < 0.35")
    if "NON_FACE" in flags:
        caps.append("semantic face features missing (non-face)")
        total = min(total, 15.0)
    elif caps:
        total = min(total, cap_val)
    total = round(total, 2)
    grade = grade_of(total, cfg)
    searchable = (
        grade != "C"
        and raw["visible_frac"] >= float(cfg.search.min_visible_frac)
        and "FULL_COVER" not in flags
        and "NON_FACE" not in flags
    )
    return QualityResult(
        total=total,
        grade=grade,
        sub={k: round(v, 4) for k, v in sub.items()},
        raw={k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in raw.items()},
        flags=list(flags),
        caps=caps,
        searchable=bool(searchable),
    )


# ------------------------------------------------------------------ measurements


def laplacian_var(aligned: np.ndarray) -> float:
    g = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    m = int(0.1 * h)
    inner = g[m : h - m, m : w - m]
    return float(cv2.Laplacian(inner, cv2.CV_64F).var())


def face_region_polygon(lmk: np.ndarray) -> np.ndarray:
    """Approximate brow-to-chin face region from 5 landmarks (same coordinates as lmk)."""
    le, re, nose, lm, rm = [np.asarray(p, np.float64) for p in lmk]
    eye_c = (le + re) / 2
    mouth_c = (lm + rm) / 2
    v = mouth_c - eye_c
    d = max(1.0, float(np.linalg.norm(v)))
    up = -v / d
    iod_vec = re - le
    iod = max(1.0, float(np.linalg.norm(iod_vec)))
    side = iod_vec / iod
    pts = [
        le + up * 0.55 * d - side * 0.35 * iod,
        re + up * 0.55 * d + side * 0.35 * iod,
        re + side * 0.45 * iod,
        rm + side * 0.25 * iod,
        mouth_c - up * 0.55 * d + side * 0.15 * iod,
        mouth_c - up * 0.55 * d - side * 0.15 * iod,
        lm - side * 0.25 * iod,
        le - side * 0.45 * iod,
    ]
    return np.asarray(pts, np.float32)


def parse_measures(mask: np.ndarray, crop: np.ndarray, lmk_crop: np.ndarray) -> dict:
    """mask: class ids for crop; lmk_crop: landmarks in crop coordinates."""
    poly = face_region_polygon(lmk_crop)
    hull = cv2.convexHull(poly.astype(np.int32))
    region = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(region, hull, 1)
    region = region.astype(bool)
    area = max(1, int(region.sum()))
    m = mask[region]

    def frac(classes):
        return float(np.isin(m, classes).sum()) / area

    eye_y = float((lmk_crop[0][1] + lmk_crop[1][1]) / 2)
    mouth_y = float((lmk_crop[3][1] + lmk_crop[4][1]) / 2)
    brow_y = int(max(0, eye_y - 0.25 * max(1.0, mouth_y - eye_y)))
    above = mask[:brow_y] if brow_y > 0 else mask[:1]
    hat_above = float((above == HAT).sum()) / max(1, above.size)

    luma = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    skin = (mask == SKIN) & region
    if skin.sum() < 30:
        skin = region
    vals = luma[skin]
    mu = float(vals.mean()) if vals.size else 0.0
    clip_frac = float(((vals < 0.03) | (vals > 0.97)).mean()) if vals.size else 1.0
    cx = float((lmk_crop[0][0] + lmk_crop[1][0]) / 2)
    xs = np.arange(mask.shape[1])[None, :].repeat(mask.shape[0], 0)
    left, right = luma[skin & (xs < cx)], luma[skin & (xs >= cx)]
    if left.size > 10 and right.size > 10:
        ml, mr = float(left.mean()), float(right.mean())
        lr = max(ml, mr) / max(1e-3, min(ml, mr))
    else:
        lr = 2.0
    hat_in_region = frac((HAT,))
    parse_unrel = hat_in_region > PARSE_UNRELIABLE_HAT
    eyes_f = frac((L_EYE, R_EYE))
    lower_f = frac((NOSE, MOUTH, U_LIP, L_LIP))
    skin_f = frac((SKIN,))
    non_face_cover_f = frac((0, HAIR, HAT, CLOTH))
    feature_f = frac((L_BROW, R_BROW, L_EYE, R_EYE, NOSE, MOUTH, U_LIP, L_LIP))
    # Reject:
    #   (1) obvious feature-less regions (legs, hands, road patches, glare), OR
    #   (2) central face oval dominated by hair/hijab/hat/cloth/bg with very little skin
    #       (deterministically stops SCRFD hallucinations on hijabs & backs of black hair).
    no_features = feature_f < 0.015 and eyes_f <= 0.0 and lower_f < 0.010
    oval_covered = non_face_cover_f > 0.55 and skin_f < 0.28
    non_face = (not parse_unrel) and (no_features or oval_covered)
    return {
        # BiSeNet's failure mode on blurred / silhouetted faces is to label the whole face "hat".
        # A hat covering the eyes-nose-mouth hull is implausible, so the parse is treated as unreliable.
        "parse_unreliable": parse_unrel,
        "hat_in_region": hat_in_region,
        "visible_frac": frac(VISIBLE),
        "skin_frac": skin_f,
        "non_face_cover_frac": non_face_cover_f,
        "feature_frac": feature_f,
        "non_face": non_face,
        "oval_covered": oval_covered,
        "lower_face_frac": lower_f,
        "eyes_frac": eyes_f,
        "cover_frac": frac((HAT, HAIR, CLOTH, NECK, NECK_L)),
        "eyeglass_frac": frac((EYE_G,)),
        "hat_above_brow": hat_above,
        "mean_luma": mu,
        "clip_frac": clip_frac,
        "lr_ratio": lr,
    }


def _fiqa_batch(registry, aligned: list[np.ndarray], batch: int) -> list[float]:
    m = registry.fiqa()
    blobs = [m.preprocess(a) for a in aligned]
    outs = registry.run_batched(m.session, m.input_name, [m.output_name], blobs, batch)
    return [float(np.squeeze(o)) for o in outs]


def _parse_batch(registry, crops: list[np.ndarray], batch: int) -> list[np.ndarray]:
    m = registry.parser()
    blobs = [m.preprocess(c) for c in crops]
    outs = registry.run_batched(m.session, m.input_name, m.output_names, blobs, min(batch, 8))
    masks = []
    for o, c in zip(outs, crops):
        pm = o.argmax(0).astype(np.uint8)
        masks.append(cv2.resize(pm, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST))
    return masks


def _pose(registry, crops: list[np.ndarray], batch: int = 32) -> list[tuple[float, float, float]]:
    m = registry.head_pose()
    # Batch via run_batched when the wrapper exposes dynamic ONNX session + postprocess hooks.
    if all(hasattr(m, attr) for attr in ("session", "preprocess", "input_name", "output_names", "postprocess")):
        try:
            blobs = [m.preprocess(c) for c in crops]
            outs = registry.run_batched(m.session, m.input_name, m.output_names, blobs, batch)
            out: list[tuple[float, float, float]] = []
            for o in outs:
                r = m.postprocess(o)
                out.append((float(r.yaw), float(r.pitch), float(r.roll)))
            if len(out) == len(crops):
                return out
        except Exception as e:  # noqa: BLE001
            log.debug("HeadPose batched path unavailable, falling back to per-crop estimate: %s", e)
    out = []
    for c in crops:
        r = m.estimate(c)
        out.append((float(r.yaw), float(r.pitch), float(r.roll)))
    return out


def _xseg_visible_frac(registry, crops: list[np.ndarray], indices: list[int], lmks: list[np.ndarray]) -> dict[int, float]:
    """Run XSeg only on BiSeNet-unreliable crops to estimate visible face fraction."""
    if not indices:
        return {}
    try:
        xs = registry.xseg()
    except Exception as e:  # noqa: BLE001
        log.debug("XSeg unavailable for parse_unreliable fallback: %s", e)
        return {}
    out: dict[int, float] = {}
    for i in indices:
        try:
            crop = crops[i]
            m = xs.predict(crop) if hasattr(xs, "predict") else None
            if m is None:
                continue
            mask = np.asarray(m, np.float32)
            if mask.ndim == 3:
                mask = mask[..., 0]
            if mask.shape[:2] != crop.shape[:2]:
                mask = cv2.resize(mask, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
            poly = face_region_polygon(lmks[i])
            hull = cv2.convexHull(poly.astype(np.int32))
            region = np.zeros(mask.shape[:2], np.uint8)
            cv2.fillConvexPoly(region, hull, 1)
            vals = mask[region.astype(bool)]
            if vals.size:
                out[i] = clip01(float((vals > 0.5).mean()))
        except Exception as e:  # noqa: BLE001
            log.debug("XSeg fallback failed for face %d: %s", i, e)
    return out


def score_faces(
    obs: list[FaceObs], registry, cfg, progress: Callable[[float, str], None] | None = None
) -> list[ScoredFace]:
    """Measure, flag and grade every observation (accessories are described per person in appearance/)."""
    if not obs:
        return []
    batch = int(cfg.dense.batch)
    out: list[ScoredFace] = []
    for i0 in range(0, len(obs), 256):
        chunk = obs[i0 : i0 + 256]
        crops = [o.face_crop for o in chunk]
        # Give BiSeNet & HeadPose a CLAHE-brightened copy ONLY for very dark/backlit crops
        # so shadowed real faces aren't misparsed as black hair or background; measurements stay on original pixels.
        from .detview import correct as _clahe_correct

        parse_crops = [
            _clahe_correct(c, 0.65)
            if (c.size > 0 and float(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).mean()) / 255.0 < 0.28)
            else c
            for c in crops
        ]
        fq = _fiqa_batch(registry, [o.aligned for o in chunk], batch)
        masks = _parse_batch(registry, parse_crops, batch)
        poses = _pose(registry, parse_crops, batch)
        lmks_crop = [o.lmk5 - np.array(o.face_crop_origin, np.float32) for o in chunk]
        pms = [parse_measures(mk, o.face_crop, lmk_c) for o, mk, lmk_c in zip(chunk, masks, lmks_crop)]
        unrel_idx = [j for j, pm in enumerate(pms) if pm["parse_unreliable"]]
        xseg_vis = _xseg_visible_frac(registry, crops, unrel_idx, lmks_crop) if unrel_idx else {}
        for j, (o, q, pm, (yaw, pitch, roll)) in enumerate(zip(chunk, fq, pms, poses)):
            iod = float(np.linalg.norm(o.lmk5[1] - o.lmk5[0]))
            if pm["parse_unreliable"]:
                vis = xseg_vis.get(j, UNKNOWN_VISIBLE)
            else:
                vis = pm["visible_frac"]
            raw = {
                "yaw": yaw,
                "pitch": pitch,
                "roll": roll,
                "iod_px": iod,
                "lap_var": laplacian_var(o.aligned),
                "mean_luma": pm["mean_luma"],
                "clip_frac": pm["clip_frac"],
                "lr_ratio": pm["lr_ratio"],
                "visible_frac": vis,
                "fiqa_raw": q,
                "parse_unreliable": float(pm["parse_unreliable"]),
            }
            fl = flagmod.basic_flags(raw, pm, o, cfg)
            qr = finalize(raw, fl, cfg, touches_edge=o.touches_edge, head_out_of_frame=o.head_out_of_frame)
            out.append(ScoredFace(o, qr, {}, pm))
        if progress:
            progress(min(0.99, (i0 + len(chunk)) / len(obs)), f"scored {i0 + len(chunk)}/{len(obs)} faces")
    return out


def _landmark_frontal_proxy(lmk5: np.ndarray) -> float:
    """Cheap frontalness proxy in [0.55, 1.0] from 5-point eye/nose symmetry."""
    le, re, nose = lmk5[0], lmk5[1], lmk5[2]
    iod = float(np.linalg.norm(re - le))
    if iod < 1e-3:
        return 0.55
    eye_mid_x = 0.5 * (float(le[0]) + float(re[0]))
    sym = abs(float(nose[0]) - eye_mid_x) / iod
    return float(max(0.55, min(1.0, 1.0 - 0.9 * sym)))


def prefilter(obs: list[FaceObs], n: int, n_bins: int = 8) -> list[FaceObs]:
    """Select the n most promising observations using time-stratified buckets.

    Each observation is ranked by
    `confidence * min(60, IOD) * sqrt(clamp(lap_var, 10, 400)/100) * frontal_proxy`.
    Splitting the track across time bins guarantees that a cluster of close-up side views cannot
    starve a slightly smaller, sharper frontal frame from another moment in the clip.
    """
    if len(obs) <= n:
        return obs
    scores = []
    for o in obs:
        iod = min(60.0, float(np.linalg.norm(o.lmk5[1] - o.lmk5[0])))
        sharp = math.sqrt(max(10.0, min(400.0, laplacian_var(o.aligned))) / 100.0)
        frontal = _landmark_frontal_proxy(o.lmk5)
        scores.append(o.det_conf * iod * sharp * frontal)

    t_vals = [float(o.pts) for o in obs]
    t_min, t_max = min(t_vals), max(t_vals)
    span = t_max - t_min
    if span <= 1e-3 or n_bins <= 1:
        keep = sorted(np.argsort(scores)[::-1][:n])
        return [obs[i] for i in keep]

    bins: list[list[int]] = [[] for _ in range(n_bins)]
    for i, t in enumerate(t_vals):
        b = min(n_bins - 1, int((t - t_min) / span * n_bins))
        bins[b].append(i)
    for b in bins:
        b.sort(key=lambda idx: -scores[idx])

    chosen: list[int] = []
    chosen_set: set[int] = set()
    # Always preserve the single sharpest & single most-frontal valid frame so an instantaneous flash isn't starved.
    if obs:
        sharpest_i = max(range(len(obs)), key=lambda i: laplacian_var(obs[i].aligned) if float(np.linalg.norm(obs[i].lmk5[1] - obs[i].lmk5[0])) >= 12.0 else -1.0)
        frontal_i = max(range(len(obs)), key=lambda i: _landmark_frontal_proxy(obs[i].lmk5) * obs[i].det_conf)
        for must_i in (sharpest_i, frontal_i):
            if must_i not in chosen_set and len(chosen) < n:
                chosen.append(must_i)
                chosen_set.add(must_i)
    per_bin = max(1, n // max(1, sum(1 for b in bins if b)))
    for b in bins:
        for idx in b[:per_bin]:
            if len(chosen) >= n:
                break
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)

    if len(chosen) < n:
        rest = sorted((i for i in range(len(obs)) if i not in chosen_set), key=lambda idx: -scores[idx])
        chosen.extend(rest[: n - len(chosen)])

    chosen.sort()
    return [obs[i] for i in chosen]


def score_with_oom_retry(obs: list[FaceObs], ctx, progress) -> list[ScoredFace]:
    """`score_faces` with the job's registry/config; on CUDA OOM halve `dense.batch` and retry once."""
    try:
        return score_faces(obs, ctx.registry, ctx.cfg, progress)
    except Exception as e:
        if "out of memory" not in str(e).lower() and type(e).__name__ != "OutOfMemoryError":
            raise
        log.warning("CUDA OOM while scoring; halving batch and retrying once")
        try:
            ctx.registry.torch.cuda.empty_cache()
        except Exception:
            pass
        ctx.cfg.dense["batch"] = max(1, int(ctx.cfg.dense.batch) // 2)
        return score_faces(obs, ctx.registry, ctx.cfg, progress)
