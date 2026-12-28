"""Intra-video 2-signal (Face + Body/Clothing) deduplication.

IMPORTANT: Body/clothing descriptors are ONLY used to merge duplicate appearances
of the same person within a SINGLE video clip. Cross-video / database matching in
Milvus Lite stays strictly face-only (AdaFace).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from . import embed as emb


def body_descriptor(img_bgr: np.ndarray | None) -> np.ndarray | None:
    """Compute a fast, L2-normalised upper+lower clothing HSV histogram descriptor."""
    if img_bgr is None or img_bgr.size == 0:
        return None
    h, w = img_bgr.shape[:2]
    if h < 16 or w < 12:
        return None
    resized = cv2.resize(img_bgr, (64, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    # Crop central 70% width to suppress background wall pixels along bbox edges.
    x0, x1 = int(64 * 0.15), int(64 * 0.85)
    upper = hsv[int(128 * 0.16) : int(128 * 0.56), x0:x1]
    lower = hsv[int(128 * 0.56) : int(128 * 0.94), x0:x1]

    parts: list[np.ndarray] = []
    for region, weight in ((upper, 1.3), (lower, 0.9)):
        h_hist = cv2.calcHist([region], [0], None, [18], [0, 180]).ravel().astype(np.float32)
        s_hist = cv2.calcHist([region], [1], None, [8], [0, 256]).ravel().astype(np.float32)
        v_hist = cv2.calcHist([region], [2], None, [8], [0, 256]).ravel().astype(np.float32)
        for hist in (h_hist, s_hist, v_hist):
            s = float(hist.sum())
            if s > 0:
                hist /= s
            parts.append(hist * weight)

    vec = np.concatenate(parts, axis=0)
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 0 else None


def body_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    return float(np.dot(a, b))


def segments_overlap_s(segs_a: list[dict[str, float]], segs_b: list[dict[str, float]]) -> float:
    total = 0.0
    for sa in segs_a:
        a0, a1 = float(sa["t_start"]), float(sa["t_end"])
        for sb in segs_b:
            b0, b1 = float(sb["t_start"]), float(sb["t_end"])
            ov = min(a1, b1) - max(a0, b0)
            if ov > 0:
                total += ov
    return total


def _norm_vec(v: np.ndarray) -> np.ndarray | None:
    a = np.asarray(v, np.float32).ravel()
    n = float(np.linalg.norm(a))
    return (a / n) if n > 0 else None


def _max_face_sim(vecs_a: list[np.ndarray], vecs_b: list[np.ndarray]) -> float | None:
    if not vecs_a or not vecs_b:
        return None
    mat_a = np.stack(vecs_a, axis=0)
    mat_b = np.stack(vecs_b, axis=0)
    return float((mat_a @ mat_b.T).max())


def _min_gap_s(segs_a: list[dict[str, float]], segs_b: list[dict[str, float]]) -> float:
    best = 1e9
    for sa in segs_a:
        a0, a1 = float(sa["t_start"]), float(sa["t_end"])
        for sb in segs_b:
            b0, b1 = float(sb["t_start"]), float(sb["t_end"])
            if b0 >= a1:
                best = min(best, b0 - a1)
            elif a0 >= b1:
                best = min(best, a0 - b1)
            else:
                return 0.0
    return best


def _box_iou(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != 4 or len(b) != 4:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def _has_quality_face(entry: dict[str, Any]) -> bool:
    return any(f.get("searchable") and f.get("grade") in ("A", "B") for f in (entry.get("faces") or []))


def dedup_tracks(
    entries: list[dict[str, Any]],
    emb_arrays: dict[str, np.ndarray],
    body_descs: dict[int, np.ndarray],
    *,
    face_sim_auto: float = 0.48,
    face_sim_low_q: float = 0.65,
    face_sim_min: float = 0.30,
    body_sim_auto: float = 0.78,
    body_conflict_sim: float = 0.65,
    face_override_sim: float = 0.68,
    possible_dup_sim: float = 0.35,
    max_overlap_s: float = 1.0,
    max_faces: int = 5,
) -> list[dict[str, Any]]:
    """Merge duplicate appearances of the same person inside ONE clip.

    Rules:
      - Hard time-overlap guard: never merge tracks overlapping > `max_overlap_s`
        (checked complete-link against every member already in the target group).
      - Hard clothing-conflict veto: if both tracks have a valid body descriptor and
        `body_sim < body_conflict_sim`, NEVER auto-merge (stops white vs red false merges)
        unless both tracks have high-quality Grade A/B faces with `face_sim >= 0.65`.
      - Quality-aware face threshold:
          * Grade A/B pair: auto-merge if `face_sim >= face_sim_auto` (no clothing conflict).
          * Grade C / low-res pair: auto-merge if `face_sim >= face_sim_low_q` (no conflict)
            OR (`face_sim >= face_sim_auto` AND `body_sim >= 0.72`).
      - Strong clothing match: auto-merge if `body_sim >= body_sim_auto` AND
        (no face embedding on at least one side OR `face_sim >= face_sim_min`).
      - Short-gap same-spot merge: if `gap <= 10 s`, bbox IoU >= 0.45,
        `body_sim >= 0.72`, and (`face_sim is None` OR `face_sim >= 0.25`).
      - Borderline matches are kept separate and flagged in `possible_duplicates`.
      - Outside-zone tracks are passed through untouched (never merged into inside tracks).
    """
    inside_idxs = [i for i, e in enumerate(entries) if not e.get("outside_zone")]
    outside_entries = [e for e in entries if e.get("outside_zone")]
    if len(inside_idxs) <= 1:
        return entries

    # Collect normalised per-track face embeddings (every individual face + template fallback).
    face_vecs: dict[int, list[np.ndarray]] = {}
    for i in inside_idxs:
        e = entries[i]
        vs: list[np.ndarray] = []
        for f in e.get("faces") or []:
            ek = f.get("emb_key")
            if ek and ek in emb_arrays:
                nv = _norm_vec(emb_arrays[ek])
                if nv is not None:
                    vs.append(nv)
        if not vs:
            tk = e.get("template_key")
            if tk and tk in emb_arrays:
                nv = _norm_vec(emb_arrays[tk])
                if nv is not None:
                    vs.append(nv)
        face_vecs[i] = vs

    # Precompute pairwise scores between inside tracks.
    pairs: list[tuple[float, int, int, float | None, float | None, bool]] = []
    possible_dups: dict[int, list[dict[str, Any]]] = {i: [] for i in inside_idxs}

    for ii in range(len(inside_idxs)):
        i = inside_idxs[ii]
        ei = entries[i]
        ti = int(ei["track_no"])
        bi = body_descs.get(ti)
        qi = _has_quality_face(ei)
        segs_i = ei.get("segments") or []
        for jj in range(ii + 1, len(inside_idxs)):
            j = inside_idxs[jj]
            ej = entries[j]
            tj = int(ej["track_no"])
            qj = _has_quality_face(ej)
            segs_j = ej.get("segments") or []
            if segments_overlap_s(segs_i, segs_j) > max_overlap_s:
                continue

            f_sim = _max_face_sim(face_vecs[i], face_vecs[j])
            b_sim = body_similarity(bi, body_descs.get(tj))
            gap_s = _min_gap_s(segs_i, segs_j)
            spot_iou = _box_iou(ei.get("ref_bbox"), ej.get("ref_bbox"))

            # Clothing-conflict veto: stop different-outfit false merges on noisy/angled CCTV faces.
            clothing_conflict = (b_sim is not None) and (b_sim < body_conflict_sim)
            if clothing_conflict and not (qi and qj and f_sim is not None and f_sim >= face_override_sim):
                if f_sim is not None and f_sim >= possible_dup_sim:
                    possible_dups[i].append({"track_no": tj, "face_sim": round(f_sim, 3), "body_sim": round(b_sim, 3), "reason": "clothing_conflict"})
                    possible_dups[j].append({"track_no": ti, "face_sim": round(f_sim, 3), "body_sim": round(b_sim, 3), "reason": "clothing_conflict"})
                continue

            both_high_q = qi and qj
            strong_face = (f_sim is not None) and (
                (both_high_q and f_sim >= face_sim_auto)
                or ((not both_high_q) and f_sim >= face_sim_low_q)
                or ((not both_high_q) and f_sim >= face_sim_auto and b_sim is not None and b_sim >= 0.75)
            )
            # NEVER auto-merge on clothing alone without a corroborating face match (HSV washes out under IR/backlight).
            strong_body = (
                (b_sim is not None)
                and (b_sim >= body_sim_auto)
                and (f_sim is not None and f_sim >= face_sim_min)
            )
            clothing_only_match = (b_sim is not None) and (b_sim >= body_sim_auto) and (f_sim is None)
            same_spot = (
                gap_s <= 10.0
                and spot_iou >= 0.45
                and (b_sim is not None and b_sim >= 0.75)
                and (f_sim is not None and f_sim >= face_sim_min)
            )
            if strong_face or strong_body or same_spot:
                rank = (f_sim if f_sim is not None else 0.0) + 0.5 * (b_sim if b_sim is not None else 0.0) + 0.3 * spot_iou
                pairs.append((rank, i, j, f_sim, b_sim, strong_face))
            elif clothing_only_match:
                possible_dups[i].append({"track_no": tj, "body_sim": round(b_sim, 3), "reason": "clothing_only"})
                possible_dups[j].append({"track_no": ti, "body_sim": round(b_sim, 3), "reason": "clothing_only"})
            elif f_sim is not None and f_sim >= possible_dup_sim:
                possible_dups[i].append({"track_no": tj, "face_sim": round(f_sim, 3)})
                possible_dups[j].append({"track_no": ti, "face_sim": round(f_sim, 3)})

    # Complete-link greedy merge (highest confidence first, never chain two overlapping tracks).
    pairs.sort(key=lambda x: -x[0])
    group_of = {i: i for i in inside_idxs}
    members: dict[int, list[int]] = {i: [i] for i in inside_idxs}

    for _rank, i, j, _f_sim, _b_sim, _sf in pairs:
        gi, gj = group_of[i], group_of[j]
        if gi == gj:
            continue
        mi, mj = members[gi], members[gj]
        # Verify NO temporal overlap between ANY pair across the two groups.
        conflict = False
        for a in mi:
            sa = entries[a].get("segments") or []
            for b in mj:
                if segments_overlap_s(sa, entries[b].get("segments") or []) > max_overlap_s:
                    conflict = True
                    break
            if conflict:
                break
        if conflict:
            continue
        keep_g, drop_g = (gi, gj) if len(mi) >= len(mj) else (gj, gi)
        for m in members[drop_g]:
            group_of[m] = keep_g
        members[keep_g].extend(members[drop_g])
        del members[drop_g]

    merged: list[dict[str, Any]] = []
    for member_idxs in members.values():
        if len(member_idxs) == 1:
            idx = member_idxs[0]
            e = dict(entries[idx])
            if possible_dups.get(idx):
                stats = dict(e.get("stats") or {})
                stats["possible_duplicates"] = possible_dups[idx][:5]
                e["stats"] = stats
            merged.append(e)
            continue

        canon_i = max(
            member_idxs,
            key=lambda i: (
                sum(1 for f in entries[i].get("faces", []) if f.get("searchable")),
                max((float(f.get("total", 0.0)) for f in entries[i].get("faces", [])), default=0.0),
                1 if entries[i].get("body_file") else 0,
            ),
        )
        canon = dict(entries[canon_i])
        segs: list[dict[str, float]] = []
        for i in member_idxs:
            segs.extend(entries[i].get("segments") or [])
        segs.sort(key=lambda s: float(s["t_start"]))
        canon["segments"] = segs
        canon["merged_track_nos"] = [int(entries[i]["track_no"]) for i in member_idxs if i != canon_i]

        pooled_faces = [f for i in member_idxs for f in entries[i].get("faces", [])]
        pooled_faces.sort(
            key=lambda f: (1 if f.get("searchable") else 0, float(f.get("total", 0.0))),
            reverse=True,
        )
        canon["faces"] = pooled_faces[:max_faces]

        vec_list, tot_list = [], []
        for f in canon["faces"]:
            ek = f.get("emb_key")
            if ek and ek in emb_arrays:
                vec_list.append(emb_arrays[ek].astype(np.float32))
                tot_list.append(float(f.get("total", 50.0)))
        if vec_list:
            t_vec, _ = emb.template(np.stack(vec_list), tot_list)
            t_key = f"t{canon['track_no']}_tmpl"
            emb_arrays[t_key] = t_vec.astype(np.float32)
            canon["template_key"] = t_key

        for field in ("body_file", "body_frame_file", "head_file", "head_frame_file"):
            if not canon.get(field):
                for i in member_idxs:
                    if entries[i].get(field):
                        canon[field] = entries[i][field]
                        break

        merged_tnos = {int(entries[i]["track_no"]) for i in member_idxs}
        p_dups = [
            d
            for i in member_idxs
            for d in possible_dups.get(i, [])
            if int(d["track_no"]) not in merged_tnos
        ]
        stats = dict(canon.get("stats") or {})
        stats["segments"] = segs
        stats["merged_from"] = canon["merged_track_nos"]
        if p_dups:
            stats["possible_duplicates"] = p_dups[:5]
        canon["stats"] = stats
        merged.append(canon)

    return merged + outside_entries
