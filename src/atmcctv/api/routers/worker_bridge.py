"""Token-authenticated HTTP bridge so a remote GPU worker (e.g. Google Colab) can pull jobs,
download clips, report progress, and upload result bundles into local SQLite + Milvus Lite.

All endpoints require:
    Authorization: Bearer <WORKER_SECRET>

Set `WORKER_SECRET` (16+ random chars) in `.env` / environment on both PC and Colab.
The PC remains the single writer to SQLite, Milvus Lite, and `data/`.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, File, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import text
from sqlmodel import select

from .. import audit, paths
from ..core.index import FaceIndex
from ..db.models import Atm, Clip, FaceRow, Job, Template, Track, VideoFaceSearch, now
from ..db.session import read_session, write_session
from ..queue import enqueue
from ..settings import get_config

log = logging.getLogger("atmcctv.worker_bridge")
router = APIRouter(tags=["worker-bridge"])

SUPPORTED_REMOTE_TYPES = ("coarse", "index", "video_face_search")


def _verify_worker(authorization: str | None = Header(default=None)) -> None:
    expected = os.environ.get("WORKER_SECRET", "")
    if len(expected) < 16:
        raise HTTPException(
            status_code=503,
            detail="WORKER_SECRET is not configured on the PC (must be 16+ characters).",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="Invalid worker token")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_rel(name: str) -> str:
    """Prevent zip-slip path traversal inside uploaded bundles."""
    p = Path(name)
    if p.is_absolute() or ".." in p.parts:
        raise HTTPException(status_code=400, detail=f"Unsafe path in bundle: {name}")
    return p.as_posix()


class ProgressIn(BaseModel):
    progress: float = 0.0
    message: str = ""


class FailIn(BaseModel):
    error: str = "Remote worker failed"


@router.get("/health", dependencies=[Depends(_verify_worker)])
def worker_health() -> dict[str, Any]:
    return {"ok": True, "supported_types": list(SUPPORTED_REMOTE_TYPES)}


@router.post("/claim", dependencies=[Depends(_verify_worker)])
def claim_job(response: Response) -> dict[str, Any] | None:
    """Claim the next runnable GPU job for the remote Colab worker."""
    with write_session() as s:
        placeholders = ",".join(f"'{t}'" for t in SUPPORTED_REMOTE_TYPES)
        q = text(
            "SELECT id FROM job WHERE status='queued' "
            f"AND type IN ({placeholders}) "
            "AND (depends_on IS NULL OR depends_on IN (SELECT id FROM job WHERE status='done')) "
            "ORDER BY CASE type WHEN 'video_face_search' THEN 0 WHEN 'coarse' THEN 1 ELSE 2 END, "
            "created_at, id LIMIT 1"
        )
        row = s.exec(q).first()
        if not row:
            response.status_code = 204
            return None
        job = s.get(Job, row[0])
        job.status = "running"
        job.started_at = now()
        job.heartbeat_at = now()
        job.progress = 0.0
        job.message = "claimed by remote Colab worker"
        s.add(job)
        s.flush()

        payload = dict(job.payload_json or {})
        meta: dict[str, Any] = {}
        if job.type in ("coarse", "index") and payload.get("clip_id"):
            clip = s.get(Clip, payload["clip_id"])
            if not clip:
                job.status = "failed"
                job.error = f"Clip {payload['clip_id']} not found"
                response.status_code = 204
                return None
            atm = s.get(Atm, clip.atm_id) if clip.atm_id else None
            probe = clip.probe_json or {}
            meta = {
                "clip_id": clip.id,
                "case_id": clip.case_id,
                "orig_name": clip.orig_name,
                "camera_type": atm.camera_type if atm else "fascia",
                "rotation_deg": 0 if clip.normalised else int(probe.get("rotation_deg") or 0),
                "video_url": f"/internal/worker/clip/{clip.id}/video",
            }
            if job.type == "index":
                tracks = s.exec(select(Track).where(Track.clip_id == clip.id)).all()
                meta["tracks"] = [
                    {
                        "id": t.id,
                        "track_no": t.track_no,
                        "source": t.source,
                        "t_start": t.t_start,
                        "t_end": t.t_end,
                    }
                    for t in tracks
                ]
        elif job.type == "video_face_search" and payload.get("search_id"):
            vfs = s.get(VideoFaceSearch, payload["search_id"])
            if not vfs:
                job.status = "failed"
                job.error = f"VideoFaceSearch {payload['search_id']} not found"
                response.status_code = 204
                return None
            meta = {
                "search_id": vfs.id,
                "video_url": f"/internal/worker/face-search/{vfs.id}/video",
            }

        return {
            "job_id": job.id,
            "type": job.type,
            "case_id": job.case_id,
            "payload": payload,
            "meta": meta,
        }


@router.get("/clip/{clip_id}/video", dependencies=[Depends(_verify_worker)])
def download_clip_video(clip_id: str):
    with read_session() as s:
        clip = s.get(Clip, clip_id)
        if not clip:
            raise HTTPException(status_code=404, detail="Clip not found")
        vp = paths.absp(clip.analysis_path or clip.orig_path)
    if not vp or not vp.exists():
        raise HTTPException(status_code=404, detail="Video file missing on PC")
    return FileResponse(path=str(vp), filename=vp.name, media_type="application/octet-stream")


@router.get("/face-search/{search_id}/video", dependencies=[Depends(_verify_worker)])
def download_face_search_video(search_id: str):
    with read_session() as s:
        vfs = s.get(VideoFaceSearch, search_id)
        if not vfs:
            raise HTTPException(status_code=404, detail="VideoFaceSearch not found")
        vp = paths.absp(vfs.orig_path)
    if not vp or not vp.exists():
        raise HTTPException(status_code=404, detail="Video file missing on PC")
    return FileResponse(path=str(vp), filename=vp.name, media_type="application/octet-stream")


@router.post("/jobs/{job_id}/progress", dependencies=[Depends(_verify_worker)])
def report_progress(job_id: int, body: ProgressIn) -> dict[str, Any]:
    with write_session() as s:
        job = s.get(Job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        job.progress = max(0.0, min(1.0, float(body.progress)))
        job.message = (body.message or "")[:500]
        job.heartbeat_at = now()
        s.add(job)
    return {"ok": True}


@router.post("/jobs/{job_id}/fail", dependencies=[Depends(_verify_worker)])
def report_fail(job_id: int, body: FailIn) -> dict[str, Any]:
    with write_session() as s:
        job = s.get(Job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        job.status = "failed"
        job.error = (body.error or "")[:4000]
        job.finished_at = now()
        payload = dict(job.payload_json or {})
        if job.type == "video_face_search" and payload.get("search_id"):
            vfs = s.get(VideoFaceSearch, payload["search_id"])
            if vfs:
                vfs.status = "failed"
                vfs.error = job.error
                vfs.finished_at = now()
        s.add(job)
    return {"ok": True}


def _ingest_coarse_bundle(s, job: Job, zf: zipfile.ZipFile, manifest: dict[str, Any]) -> dict[str, Any]:
    clip_id = (job.payload_json or {}).get("clip_id")
    clip = s.get(Clip, clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail=f"Clip {clip_id} not found")
    cdir = paths.clip_dir(clip.case_id, clip.id)
    cdir.mkdir(parents=True, exist_ok=True)

    npz_path = cdir / "tracks.npz"
    if "tracks.npz" in zf.namelist():
        npz_path.write_bytes(zf.read("tracks.npz"))
    if "tracks.json" in zf.namelist():
        (cdir / "tracks.json").write_bytes(zf.read("tracks.json"))

    # Remove old tracks for idempotency when re-running coarse.
    for old in s.exec(select(Track).where(Track.clip_id == clip.id)).all():
        s.delete(old)
    s.flush()

    for t in manifest.get("tracks", []):
        s.add(
            Track(
                clip_id=clip.id,
                track_no=int(t["track_no"]),
                source=t.get("source", "person"),
                t_start=float(t["t_start"]),
                t_end=float(t["t_end"]),
                n_samples=int(t.get("n_samples", 0)),
                samples_path=paths.rel(npz_path) if npz_path.exists() else "",
            )
        )
    clip.tracks_meta_json = manifest.get("meta")
    clip.status = "tracked"
    s.add(clip)
    s.flush()

    # Journal-free default: automatically enqueue dense face indexing for every clip.
    cfg = get_config()
    if not bool((cfg.get("pipeline") or {}).get("use_journal", False)) or clip.kind == "gallery":
        enqueue("index", {"clip_id": clip.id}, case_id=clip.case_id, s=s)
    audit.append(
        s,
        "tracked_remote",
        user_id=job.created_by,
        role="system/colab",
        object_type="clip",
        object_id=clip.id,
        details={"n_tracks": len(manifest.get("tracks", []))},
    )
    return {"n_tracks": len(manifest.get("tracks", []))}


def _ingest_index_bundle(s, job: Job, zf: zipfile.ZipFile, manifest: dict[str, Any]) -> dict[str, Any]:
    clip_id = (job.payload_json or {}).get("clip_id")
    clip = s.get(Clip, clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail=f"Clip {clip_id} not found")

    embs = np.load(io.BytesIO(zf.read("embeddings.npz"))) if "embeddings.npz" in zf.namelist() else None
    face_vecs_to_add: dict[int, np.ndarray] = {}
    tmpl_vecs_to_add: dict[int, np.ndarray] = {}
    f2t: dict[int, int] = {}
    n_faces = 0
    n_tmpls = 0

    for te in manifest.get("tracks", []):
        track_no = int(te["track_no"])
        track = s.exec(select(Track).where(Track.clip_id == clip.id, Track.track_no == track_no)).first()
        if not track:
            continue
        track.face_visible_frac = te.get("face_visible_frac")
        track.stats_json = te.get("stats")

        # Clean previous faces / template for this track.
        for old_f in s.exec(select(FaceRow).where(FaceRow.track_id == track.id)).all():
            s.delete(old_f)
        old_t = s.exec(select(Template).where(Template.track_id == track.id)).first()
        if old_t:
            FaceIndex().remove(old_t.face_ids_json, [track.id])
            s.delete(old_t)
        s.flush()

        stored_face_ids: list[int] = []
        stored_weights: list[float] = []
        for fe in te.get("faces", []):
            emb_key = fe.get("emb_key")
            vec = embs[emb_key].astype(np.float32) if (embs is not None and emb_key and emb_key in embs) else None
            fr = FaceRow(
                track_id=track.id,
                clip_id=clip.id,
                frame_idx=int(fe.get("frame_idx", 0)),
                pts=float(fe.get("pts", 0.0)),
                wall_time=fe.get("wall_time"),
                bbox_json=fe.get("bbox", []),
                lmk_json=fe.get("lmk", []),
                crop_origin_json=fe.get("crop_origin", []),
                total=float(fe.get("total", 0.0)),
                grade=fe.get("grade", "C"),
                sub_json=fe.get("sub", {}),
                raw_json=fe.get("raw", {}),
                flags_json=fe.get("flags", []),
                caps_json=fe.get("caps", []),
                searchable=bool(fe.get("searchable", False)),
                selected=True,
                purpose="gallery",
                detview_corrected=bool(fe.get("detview_corrected", False)),
                embedding=vec.tobytes() if vec is not None else None,
            )
            s.add(fr)
            s.flush()

            fdir = paths.face_dir(clip.case_id, clip.id, fr.id)
            fdir.mkdir(parents=True, exist_ok=True)
            for kind in ("crop", "aligned", "frame"):
                arc = fe.get(f"{kind}_file")
                if not arc:
                    continue
                safe = _safe_rel(arc)
                if safe not in zf.namelist():
                    continue
                raw = zf.read(safe)
                out_p = fdir / Path(safe).name
                out_p.write_bytes(raw)
                setattr(fr, f"{kind}_path", paths.rel(out_p))
                setattr(fr, f"{kind}_sha256", _sha256_bytes(raw))

            if vec is not None:
                face_vecs_to_add[fr.id] = vec
                f2t[fr.id] = track.id
                stored_face_ids.append(fr.id)
                stored_weights.append(float(fe.get("weight", (fr.total / 100.0) ** 2)))
            n_faces += 1

        t_key = te.get("template_key")
        if embs is not None and t_key and t_key in embs:
            tv = embs[t_key].astype(np.float32)
            s.add(
                Template(
                    track_id=track.id,
                    n_faces=len(stored_face_ids),
                    weights_json=stored_weights,
                    face_ids_json=stored_face_ids,
                    vector=tv.tobytes(),
                )
            )
            tmpl_vecs_to_add[track.id] = tv
            track.indexed = True
            n_tmpls += 1
        s.add(track)

    clip.status = "indexed"
    s.add(clip)
    s.flush()

    if face_vecs_to_add or tmpl_vecs_to_add:
        FaceIndex().add(face_vecs_to_add, tmpl_vecs_to_add, f2t)

    audit.append(
        s,
        "indexed_remote",
        user_id=job.created_by,
        role="system/colab",
        object_type="clip",
        object_id=clip.id,
        details={"faces": n_faces, "templates": n_tmpls},
    )
    return {"faces": n_faces, "templates": n_tmpls}


@router.post("/jobs/{job_id}/complete", dependencies=[Depends(_verify_worker)])
async def complete_job(job_id: int, bundle: UploadFile = File(...)) -> dict[str, Any]:
    """Ingest a ZIP result bundle from Colab into local data/, SQLite, and Milvus Lite."""
    raw = await bundle.read()
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as e:
        raise HTTPException(status_code=400, detail=f"Invalid result ZIP: {e}") from e

    with zf:
        if "manifest.json" not in zf.namelist():
            raise HTTPException(status_code=400, detail="Bundle missing manifest.json")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))

        with write_session() as s:
            job = s.get(Job, job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            if job.type == "coarse":
                result = _ingest_coarse_bundle(s, job, zf, manifest)
            elif job.type == "index":
                result = _ingest_index_bundle(s, job, zf, manifest)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported bundle job type: {job.type}")
            job.status = "done"
            job.progress = 1.0
            job.message = "completed on remote Colab GPU"
            job.result_json = result
            job.finished_at = now()
            s.add(job)
    return {"ok": True, "result": result}
