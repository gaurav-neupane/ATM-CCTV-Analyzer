"""Simplified Case -> Video -> People -> Run Face Match API endpoints."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlmodel import Session, select

from ... import paths
from ...core.index import FaceIndex, band_of, effective_bands
from ...db.models import Case, Clip, FaceRow, Template, Track, User
from ...settings import get_config
from ..deps import APIError, clip_or_404, get_db, media_user, viewer

router = APIRouter(tags=["people-view"])

MIN_MATCH_SCORE = 0.15
MAX_MATCHES = 50


def _face_brief(f: FaceRow, sim: float | None = None) -> dict[str, Any]:
    return {
        "face_id": f.id,
        "pts": round(float(f.pts), 3),
        "wall_time": f.wall_time,
        "total": round(float(f.total), 2),
        "grade": f.grade,
        "searchable": bool(f.searchable),
        "flags": list(f.flags_json or []),
        "score": round(float(sim), 4) if sim is not None else None,
        "crop_url": f"/media/face/{f.id}/crop",
        "aligned_url": f"/media/face/{f.id}/aligned",
        "frame_url": f"/media/face/{f.id}/frame" if f.frame_path else None,
    }


def _build_track_person(s: Session, tr: Track, clip: Clip) -> dict[str, Any]:
    faces = s.exec(
        select(FaceRow).where(FaceRow.track_id == tr.id).order_by(FaceRow.searchable.desc(), FaceRow.total.desc())
    ).all()
    tmpl = s.exec(select(Template).where(Template.track_id == tr.id)).first()
    stats = tr.stats_json or {}
    segments = stats.get("segments") or [{"t_start": round(tr.t_start, 2), "t_end": round(tr.t_end, 2)}]
    bp = paths.absp(stats.get("body_path"))
    has_body = bool(bp and bp.exists())
    bfp = paths.absp(stats.get("body_frame_path"))
    has_body_frame = bool(bfp and bfp.exists())
    hp = paths.absp(stats.get("head_path"))
    has_head = bool(hp and hp.exists())
    hfp = paths.absp(stats.get("head_frame_path"))
    has_head_frame = bool(hfp and hfp.exists())
    body_frame_url = f"/media/track/{tr.id}/body_frame" if has_body_frame else None
    head_frame_url = f"/media/track/{tr.id}/head_frame" if has_head_frame else None
    return {
        "track_id": tr.id,
        "track_no": tr.track_no,
        "clip_id": clip.id,
        "clip_name": clip.orig_name,
        "source": tr.source,
        "t_start": round(float(tr.t_start), 2),
        "t_end": round(float(tr.t_end), 2),
        "segments": segments,
        "indexed": bool(tr.indexed),
        "has_embedding": tmpl is not None,
        "low_quality_query": bool(stats.get("low_quality_query", False)),
        "outside_zone": bool(stats.get("outside_zone", False)),
        "outside_reason": stats.get("outside_reason") or "",
        "inside_atm_score": stats.get("inside_atm_score"),
        "possible_duplicates": stats.get("possible_duplicates") or [],
        "body_url": f"/media/track/{tr.id}/body" if has_body else None,
        "body_frame_url": body_frame_url,
        "head_url": f"/media/track/{tr.id}/head" if has_head else None,
        "head_frame_url": head_frame_url,
        "frame_url": head_frame_url or body_frame_url,
        "frame_pts": stats.get("frame_pts"),
        "merged_from": stats.get("merged_from") or [],
        "note": stats.get("note"),
        "faces": [_face_brief(f) for f in faces],
    }


@router.get("/clips/{clip_id}/detected-people")
def clip_detected_people(
    clip_id: str,
    include_outside: bool = False,
    u: User = Depends(viewer),
    s: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return every deduplicated detected person in a clip with best faces and body fallback."""
    clip = clip_or_404(s, u, clip_id)
    tracks = s.exec(select(Track).where(Track.clip_id == clip.id).order_by(Track.t_start, Track.id)).all()
    people = [_build_track_person(s, tr, clip) for tr in tracks]
    n_outside = sum(1 for p in people if p["outside_zone"])
    if not include_outside:
        people = [p for p in people if not p["outside_zone"]]
    from ...db.models import Atm

    atm = s.get(Atm, clip.atm_id) if clip.atm_id else None
    has_atm_zone = bool(atm and (atm.rois_json or {}).get("atm_zone") and len((atm.rois_json or {})["atm_zone"]) >= 3)
    scene_mode = ((clip.tracks_meta_json or {}).get("scene") or {}).get("mode")
    return {
        "clip_id": clip.id,
        "case_id": clip.case_id,
        "orig_name": clip.orig_name,
        "status": clip.status,
        "scene_mode": scene_mode,
        "has_atm_zone": has_atm_zone,
        "outside_filtered_count": n_outside,
        "people": people,
    }


@router.get("/cases/{case_id}/detected-people")
def case_detected_people(
    case_id: str,
    include_outside: bool = False,
    u: User = Depends(viewer),
    s: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return all detected people across every video in a case."""
    from ..deps import case_or_404

    case = case_or_404(s, u, case_id)
    clips = s.exec(select(Clip).where(Clip.case_id == case.id).order_by(Clip.created_at)).all()
    people: list[dict[str, Any]] = []
    for clip in clips:
        tracks = s.exec(select(Track).where(Track.clip_id == clip.id).order_by(Track.t_start, Track.id)).all()
        for tr in tracks:
            people.append(_build_track_person(s, tr, clip))
    n_outside = sum(1 for p in people if p["outside_zone"])
    if not include_outside:
        people = [p for p in people if not p["outside_zone"]]
    return {
        "case_id": case.id,
        "ref_no": case.ref_no,
        "title": case.title,
        "outside_filtered_count": n_outside,
        "people": people,
    }


@router.get("/media/track/{track_id}/body")
def track_body_image(track_id: int, u: User = Depends(media_user), s: Session = Depends(get_db)):
    tr = s.get(Track, track_id)
    if not tr:
        raise HTTPException(status_code=404, detail="Track not found")
    clip_or_404(s, u, tr.clip_id)
    bpath = (tr.stats_json or {}).get("body_path")
    p = paths.absp(bpath)
    if not p or not p.exists():
        raise HTTPException(status_code=404, detail="Body crop not available")
    return FileResponse(str(p), media_type="image/jpeg")


@router.get("/media/track/{track_id}/head")
def track_head_image(track_id: int, u: User = Depends(media_user), s: Session = Depends(get_db)):
    tr = s.get(Track, track_id)
    if not tr:
        raise HTTPException(status_code=404, detail="Track not found")
    clip_or_404(s, u, tr.clip_id)
    hpath = (tr.stats_json or {}).get("head_path")
    p = paths.absp(hpath)
    if not p or not p.exists():
        raise HTTPException(status_code=404, detail="Head crop not available")
    return FileResponse(str(p), media_type="image/jpeg")


@router.get("/media/track/{track_id}/body_frame")
def track_body_frame_image(track_id: int, u: User = Depends(media_user), s: Session = Depends(get_db)):
    tr = s.get(Track, track_id)
    if not tr:
        raise HTTPException(status_code=404, detail="Track not found")
    clip_or_404(s, u, tr.clip_id)
    fpath = (tr.stats_json or {}).get("body_frame_path")
    p = paths.absp(fpath)
    if not p or not p.exists():
        raise HTTPException(status_code=404, detail="Body full frame not available")
    return FileResponse(str(p), media_type="image/jpeg")


@router.get("/media/track/{track_id}/head_frame")
def track_head_frame_image(track_id: int, u: User = Depends(media_user), s: Session = Depends(get_db)):
    tr = s.get(Track, track_id)
    if not tr:
        raise HTTPException(status_code=404, detail="Track not found")
    clip_or_404(s, u, tr.clip_id)
    fpath = (tr.stats_json or {}).get("head_frame_path")
    p = paths.absp(fpath)
    if not p or not p.exists():
        raise HTTPException(status_code=404, detail="Head full frame not available")
    return FileResponse(str(p), media_type="image/jpeg")


@router.post("/tracks/{track_id}/match")
def match_track_in_db(track_id: int, u: User = Depends(viewer), s: Session = Depends(get_db)) -> dict[str, Any]:
    """Instant local Milvus Lite similarity search for one detected person across ALL cases & videos."""
    tr = s.get(Track, track_id)
    if not tr:
        raise APIError(404, "NOT_FOUND", f"Track {track_id} not found")
    clip = clip_or_404(s, u, tr.clip_id)
    tmpl = s.exec(select(Template).where(Template.track_id == tr.id)).first()
    if not tmpl or not tmpl.vector:
        raise APIError(409, "NO_EMBEDDING", "This person has no searchable face embedding to match against the database.")

    q_vec = np.frombuffer(tmpl.vector, np.float32)
    cfg = get_config()
    bands, calibrated = effective_bands(dict(cfg.search.bands))

    idx = FaceIndex()
    n_faces = idx.faces.ntotal
    n_tmpls = idx.templates.ntotal
    if n_faces == 0 and n_tmpls == 0:
        return {"track_id": tr.id, "bands": bands, "calibrated": calibrated, "matches": []}

    f2t = {f.id: f.track_id for f in s.exec(select(FaceRow).where(FaceRow.embedding.is_not(None))).all()}
    face_sims: dict[int, float] = {}
    raw = idx.search(q_vec, f2t, k_faces=max(2000, n_faces), face_sims_out=face_sims)

    # Prepare cohort matrix for AS-Norm hubness cancellation (pure NumPy, <1 ms).
    from ...core.index import as_norm_z, quality_adjust_match

    all_tmpls = s.exec(select(Template).where(Template.vector.is_not(None))).all()
    tmpl_by_tid = {}
    for tm in all_tmpls:
        v = np.frombuffer(tm.vector, np.float32)
        n = float(np.linalg.norm(v))
        if n > 0:
            tmpl_by_tid[tm.track_id] = v / n
    q_norm = q_vec / max(1e-8, float(np.linalg.norm(q_vec)))
    use_asnorm = len(tmpl_by_tid) >= 8
    cohort_tids = list(tmpl_by_tid.keys())
    cohort_mat = np.stack([tmpl_by_tid[k] for k in cohort_tids], axis=0) if use_asnorm else None
    q_cohort = (cohort_mat @ q_norm) if cohort_mat is not None else np.empty(0, np.float32)
    q_lowres = bool((tr.stats_json or {}).get("low_quality_query", False))

    def _load_arc(track_obj: Track) -> np.ndarray | None:
        ap = paths.absp((track_obj.stats_json or {}).get("arcface_path"))
        if not ap or not ap.exists():
            return None
        try:
            v = np.load(ap).astype(np.float32).ravel()
            n = float(np.linalg.norm(v))
            return (v / n) if n > 0 else None
        except Exception:
            return None

    q_arc = _load_arc(tr)

    # Exclude the query track itself so results show other appearances across videos/cases.
    ranked = [
        (tid, r)
        for tid, r in sorted(raw.items(), key=lambda kv: -kv[1]["score"])
        if tid != tr.id and float(r["score"]) >= MIN_MATCH_SCORE
    ][:MAX_MATCHES]

    all_top_fids = {int(fid) for _tid, r in ranked for fid in r.get("top_face_ids", [])}
    faces_by_id = (
        {f.id: f for f in s.exec(select(FaceRow).where(FaceRow.id.in_(list(all_top_fids)))).all()}
        if all_top_fids
        else {}
    )
    cases_by_id = {c.id: c for c in s.exec(select(Case)).all()}
    clips_by_id = {c.id: c for c in s.exec(select(Clip)).all()}
    tracks_by_id = {t.id: t for t in s.exec(select(Track)).all()}

    matches: list[dict[str, Any]] = []
    for tid, r in ranked:
        mtr = tracks_by_id.get(tid)
        mclip = clips_by_id.get(mtr.clip_id) if mtr else None
        if not mtr or not mclip:
            continue
        mcase = cases_by_id.get(mclip.case_id)
        top_rows = [faces_by_id[fid] for fid in r.get("top_face_ids", []) if fid in faces_by_id]
        if not top_rows:
            top_rows = s.exec(
                select(FaceRow)
                .where(FaceRow.track_id == tid, FaceRow.embedding.is_not(None))
                .order_by(FaceRow.total.desc())
                .limit(3)
            ).all()
        face_items = []
        for f in top_rows[:3]:
            sim = face_sims.get(f.id)
            if sim is None and f.embedding is not None:
                sim = float(np.dot(q_vec, np.frombuffer(f.embedding, np.float32)))
            face_items.append(_face_brief(f, sim))
        face_items.sort(key=lambda x: -(x["score"] if x["score"] is not None else -1.0))

        raw_score = float(r["score"])
        g_lowres = bool((mtr.stats_json or {}).get("low_quality_query", False))
        as_z = None
        if use_asnorm and cohort_mat is not None and tid in tmpl_by_tid:
            g_cohort = cohort_mat @ tmpl_by_tid[tid]
            # Exclude self from cohort stats
            keep_mask = np.array([k != tr.id and k != tid for k in cohort_tids], dtype=bool)
            as_z = round(as_norm_z(raw_score, q_cohort[keep_mask], g_cohort[keep_mask]), 3)
        adj_score, unverified_single = quality_adjust_match(
            raw_score,
            q_lowres=q_lowres,
            g_lowres=g_lowres,
            n_face_hits=int(r.get("n_face_hits", len(face_items))),
            top2_mean=r.get("top2_mean"),
            as_z=as_z,
        )
        # Dual-backbone consensus: when both tracks have ArcFace templates, require cross-model agreement.
        arc_sim = None
        if q_arc is not None:
            g_arc = _load_arc(mtr)
            if g_arc is not None and g_arc.shape == q_arc.shape:
                arc_sim = round(float(np.dot(q_arc, g_arc)), 4)
                adj_score = round(
                    0.55 * adj_score + 0.45 * arc_sim if arc_sim >= 0.25 else min(adj_score, arc_sim + 0.10),
                    4,
                )
        band = band_of(adj_score, bands) or "low"
        if unverified_single and band == "strong":
            band = "possible"
        matches.append(
            {
                "track_id": mtr.id,
                "track_no": mtr.track_no,
                "clip_id": mclip.id,
                "clip_name": mclip.orig_name,
                "case_id": mclip.case_id,
                "case_ref": mcase.ref_no if mcase else "",
                "case_title": mcase.title if mcase else "",
                "same_clip": mclip.id == clip.id,
                "same_case": mclip.case_id == clip.case_id,
                "score": round(adj_score, 4),
                "raw_score": round(raw_score, 4),
                "arcface_sim": arc_sim,
                "as_norm_z": as_z,
                "unverified_single": unverified_single,
                "band": band,
                "t_start": round(float(mtr.t_start), 2),
                "t_end": round(float(mtr.t_end), 2),
                "faces": face_items,
            }
        )
    matches.sort(key=lambda m: -float(m["score"]))

    return {
        "track_id": tr.id,
        "clip_id": clip.id,
        "bands": bands,
        "calibrated": calibrated,
        "index_faces": n_faces,
        "index_templates": n_tmpls,
        "matches": matches,
    }
