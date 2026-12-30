"""Remote GPU worker meant to run on Google Colab (or any CUDA machine).

It polls your local PC's FastAPI worker bridge (`/internal/worker/*`), downloads one clip at a time
to fast local scratch storage (`/content/tmp`), runs the exact same `atmcctv.core` pipeline on GPU,
and uploads a compact ZIP bundle (JSON + PNG/JPG crops + float32 embeddings) back to your PC so
SQLite, Milvus Lite, and `data/` remain 100% local on your PC.

Environment variables:
    PC_API_URL          HTTPS tunnel URL pointing to your PC (e.g. https://xxx.trycloudflare.com)
    WORKER_SECRET       Same 16+ char shared secret configured in the PC's .env
    ATMCCTV_MODELS_DIR  Path to cached models (e.g. /content/drive/MyDrive/atmcctv_models)
    WORK_TMP_DIR        Optional local scratch folder (default: /content/tmp/atmcctv_worker)
"""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atmcctv.core import embed as emb  # noqa: E402
from atmcctv.core.body_reid import body_descriptor, dedup_tracks, osnet_descriptor  # noqa: E402
from atmcctv.core.faces import dense_pass  # noqa: E402
from atmcctv.core.persons import coarse_pass, load_tracks, save_tracks  # noqa: E402
from atmcctv.core.quality import prefilter, score_faces  # noqa: E402
from atmcctv.core.registry import ModelRegistry  # noqa: E402
from atmcctv.core.scene import (  # noqa: E402
    build_dwell_zone,
    build_median_frame,
    detect_scene_anchors,
    is_static_object_against_bg,
    score_track_inside_atm,
)
from atmcctv.core.select import select_best  # noqa: E402
from atmcctv.media.probe import FrameSource  # noqa: E402
from atmcctv.settings import get_config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("colab_worker")


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


def _encode_jpg(img: np.ndarray, quality: int = 88) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


class RemoteWorker:
    def __init__(self, api_url: str, secret: str, tmp_dir: Path):
        self.api_url = api_url.rstrip("/")
        self.tmp_dir = tmp_dir
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {secret}"})
        self.cfg = get_config()
        self.registry = ModelRegistry(self.cfg)
        self._last_prog = 0.0

    def check_connection(self) -> None:
        r = self.session.get(f"{self.api_url}/internal/worker/health", timeout=15)
        r.raise_for_status()
        log.info("Connected to PC worker bridge: %s", r.json())

    def claim(self) -> dict[str, Any] | None:
        r = self.session.post(f"{self.api_url}/internal/worker/claim", timeout=30)
        if r.status_code == 204:
            return None
        r.raise_for_status()
        return r.json()

    def progress(self, job_id: int, frac: float, msg: str, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_prog) < 0.75:
            return
        self._last_prog = now
        try:
            self.session.post(
                f"{self.api_url}/internal/worker/jobs/{job_id}/progress",
                json={"progress": float(frac), "message": msg},
                timeout=15,
            )
        except Exception as e:
            log.debug("progress update failed: %s", e)

    def fail(self, job_id: int, err: str) -> None:
        try:
            self.session.post(
                f"{self.api_url}/internal/worker/jobs/{job_id}/fail",
                json={"error": err},
                timeout=15,
            )
        except Exception as e:
            log.error("failed to report job failure: %s", e)

    def download_video(self, video_url: str, dest: Path) -> Path:
        url = video_url if video_url.startswith("http") else f"{self.api_url}{video_url}"
        with self.session.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
        return dest

    def upload_bundle(self, job_id: int, zip_path: Path) -> dict[str, Any]:
        with open(zip_path, "rb") as f:
            r = self.session.post(
                f"{self.api_url}/internal/worker/jobs/{job_id}/complete",
                files={"bundle": (zip_path.name, f, "application/zip")},
                timeout=600,
            )
        r.raise_for_status()
        return r.json()

    def _classify_inside_atm(
        self, tracks: list, anchors: dict[str, Any] | None, rois: dict, W: int, H: int, cam: str
    ) -> dict[int, dict[str, Any]]:
        """Soft-tag every track with inside_atm_score / outside_zone (never hard-deletes)."""
        flags: dict[int, dict[str, Any]] = {}
        n_out = 0
        for t in tracks:
            inside, score, reason, mode = score_track_inside_atm(t, anchors, rois, W, H, cam, self.cfg)
            flags[t.track_id] = {
                "outside_zone": not inside,
                "inside_atm_score": score,
                "outside_reason": "" if inside else reason,
                "zone_mode": mode,
            }
            if not inside:
                n_out += 1
        if n_out:
            log.info(
                "Inside-ATM filter (%s): %d/%d tracks kept, %d soft-tagged likely_outside",
                (anchors or {}).get("mode", "fallback"),
                len(tracks) - n_out,
                len(tracks),
                n_out,
            )
        return flags

    def _run_coarse(self, job: dict[str, Any], job_dir: Path) -> Path:
        job_id = int(job["job_id"])
        meta_in = job["meta"]
        video_path = self.download_video(meta_in["video_url"], job_dir / "clip.mp4")
        cam = meta_in.get("camera_type", "fascia")
        rois = meta_in.get("rois") or {}
        rot = int(meta_in.get("rotation_deg", 0))

        self.progress(job_id, 0.05, "detecting ATM & door anchors on Colab GPU", force=True)
        with FrameSource(video_path, rot) as src:
            median_frame = build_median_frame(src, int((self.cfg.get("scene") or {}).get("median_samples", 7)))
            anchors = detect_scene_anchors(src, self.registry, self.cfg) if not (rois.get("atm_zone") and len(rois["atm_zone"]) >= 3) else {
                "mode": "atm_zone_polygon",
                "atm_box": None,
                "door_box": None,
                "atm_conf": 0.0,
                "door_conf": 0.0,
            }
            self.progress(job_id, 0.08, "running coarse tracking on Colab GPU", force=True)
            tracks, meta = coarse_pass(
                src,
                self.registry,
                self.cfg,
                cam,
                progress=lambda f, m: self.progress(job_id, 0.08 + 0.82 * f, m),
                focus=None,  # journal-free: always scan full clip
                capture={},
            )
            # Median-background static object filter (kills posters, trash bins, chairs & reflections).
            if median_frame is not None:
                filtered_tracks = []
                n_bg_obj = 0
                for t in tracks:
                    if t.source == "person" and t.samples:
                        best_s = max(t.samples, key=lambda s: float((s.bbox[2] - s.bbox[0]) * (s.bbox[3] - s.bbox[1])))
                        fr = src.get(best_s.pts)
                        if fr is not None:
                            H, W = fr.shape[:2]
                            bx0, by0, bx1, by1 = [max(0, int(v)) for v in best_s.bbox]
                            bx1, by1 = min(W, bx1), min(H, by1)
                            if is_static_object_against_bg(fr[by0:by1, bx0:bx1], median_frame, (bx0, by0, bx1, by1)):
                                n_bg_obj += 1
                                continue
                    filtered_tracks.append(t)
                if n_bg_obj:
                    log.info("Median-bg object filter dropped %d static non-person tracks", n_bg_obj)
                    meta = dict(meta or {})
                    meta["ghost_tracks_dropped"] = int(meta.get("ghost_tracks_dropped", 0)) + n_bg_obj
                tracks = filtered_tracks
            # Automatic dwell-cluster ATM zone fallback when neither polygon nor door_box exists.
            if not (rois.get("atm_zone") and len(rois["atm_zone"]) >= 3) and not anchors.get("door_box"):
                dz = build_dwell_zone(tracks, int(src.width), int(src.height))
                if dz:
                    anchors = dict(anchors)
                    anchors["dwell_zone"] = dz
                    if not anchors.get("atm_box"):
                        anchors["mode"] = "dwell_zone"
            zone_flags = self._classify_inside_atm(tracks, anchors, rois, int(src.width), int(src.height), cam)

        meta = dict(meta or {})
        meta["scene"] = anchors
        meta["zone_flags"] = {str(k): v for k, v in zone_flags.items()}

        tdir = job_dir / "tracks"
        npz_path, js_path = save_tracks(tracks, meta, tdir)
        manifest = {
            "meta": meta,
            "tracks": [
                {
                    "track_no": t.track_id,
                    "source": t.source,
                    "t_start": t.t_start,
                    "t_end": t.t_end,
                    "n_samples": len(t.samples),
                    **zone_flags.get(t.track_id, {}),
                }
                for t in tracks
            ],
        }
        zip_path = job_dir / f"coarse_{job_id}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest))
            zf.write(npz_path, arcname="tracks.npz")
            zf.write(js_path, arcname="tracks.json")
        # Cache tracks on Colab SSD by clip_id so the follow-up `index` job skips re-running coarse.
        cache_dir = self.tmp_dir / "cache" / meta_in["clip_id"]
        cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(npz_path, cache_dir / "tracks.npz")
        shutil.copy2(js_path, cache_dir / "tracks.json")
        return zip_path

    @staticmethod
    def _draw_bbox_frame(
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        label: str = "",
        color: tuple[int, int, int] = (0, 215, 255),
    ) -> np.ndarray:
        """Return a copy of `frame` with a visible bounding box drawn around the cropped region."""
        out = frame.copy()
        H, W = out.shape[:2]
        X0, Y0, X1, Y1 = [int(v) for v in box]
        thickness = max(2, min(6, round(max(W, H) / 360)))
        cv2.rectangle(out, (X0, Y0), (X1, Y1), color, thickness)
        if label:
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = max(0.45, min(0.95, W / 1600.0))
            t_thick = max(1, thickness - 1)
            (tw, th), baseline = cv2.getTextSize(label, font, scale, t_thick)
            ty = max(th + baseline + 4, Y0 - 4)
            cv2.rectangle(out, (X0, max(0, ty - th - baseline - 4)), (min(W, X0 + tw + 8), min(H, ty + 2)), color, -1)
            cv2.putText(out, label, (X0 + 4, ty - baseline - 1), font, scale, (0, 0, 0), t_thick, cv2.LINE_AA)
        return out

    @classmethod
    def _extract_head_crop_with_frame(
        cls, src: FrameSource, track, label: str | None = None, color: tuple[int, int, int] = (0, 215, 255)
    ) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
        """Fallback head/upper-body crop plus the full frame annotated with the exact crop bbox."""
        if not track.samples:
            return None, None, None
        best = max(
            track.samples,
            key=lambda s: float((s.bbox[2] - s.bbox[0]) * (s.bbox[3] - s.bbox[1])) * max(0.1, float(s.conf)),
        )
        frame = src.get(best.pts)
        if frame is None:
            return None, None, None
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = [float(v) for v in best.bbox]
        w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
        if track.source == "face":
            X0 = max(0, int(x0 - 0.65 * w))
            Y0 = max(0, int(y0 - 0.55 * h))
            X1 = min(W, int(x1 + 0.65 * w))
            Y1 = min(H, int(y1 + 0.75 * h))
        else:
            # Broad head-and-shoulders crop with generous margin for visual context on low-res CCTV.
            head_y1 = y0 + 0.50 * h
            X0 = max(0, int(x0 - 0.30 * w))
            Y0 = max(0, int(y0 - 0.22 * h))
            X1 = min(W, int(x1 + 0.30 * w))
            Y1 = min(H, int(head_y1 + 0.15 * h))
        crop = frame[Y0:Y1, X0:X1]
        if not crop.size:
            return None, None, None
        tag = label if label is not None else f"Head crop (Track {track.track_id})"
        annotated = cls._draw_bbox_frame(frame, (X0, Y0, X1, Y1), tag, color=color)
        return crop.copy(), annotated, float(best.pts)

    @classmethod
    def _extract_body_crop_with_frame(
        cls, src: FrameSource, track, label: str | None = None, color: tuple[int, int, int] = (0, 215, 255)
    ) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
        """Return largest person crop plus the full frame annotated with the exact crop bbox."""
        if not track.samples:
            return None, None, None
        best = max(
            track.samples,
            key=lambda s: float((s.bbox[2] - s.bbox[0]) * (s.bbox[3] - s.bbox[1])) * max(0.1, float(s.conf)),
        )
        frame = src.get(best.pts)
        if frame is None:
            return None, None, None
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = [float(v) for v in best.bbox]
        w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
        X0 = max(0, int(x0 - 0.15 * w))
        Y0 = max(0, int(y0 - 0.10 * h))
        X1 = min(W, int(x1 + 0.15 * w))
        Y1 = min(H, int(y1 + 0.10 * h))
        crop = frame[Y0:Y1, X0:X1]
        if not crop.size:
            return None, None, None
        tag = label if label is not None else f"Person (Track {track.track_id})"
        annotated = cls._draw_bbox_frame(frame, (X0, Y0, X1, Y1), tag, color=color)
        return crop.copy(), annotated, float(best.pts)

    @classmethod
    def _extract_head_crop(cls, src: FrameSource, track) -> np.ndarray | None:
        """Fallback head/upper-body crop so even tiny/profile faces always return an image."""
        crop, _frame, _pts = cls._extract_head_crop_with_frame(src, track)
        return crop

    @classmethod
    def _extract_body_crop(cls, src: FrameSource, track) -> np.ndarray | None:
        """Return the largest, highest-confidence person crop from a coarse track (fallback image)."""
        crop, _frame, _pts = cls._extract_body_crop_with_frame(src, track)
        return crop

    @staticmethod
    def _dedup_clip_tracks(
        entries: list[dict[str, Any]],
        emb_arrays: dict[str, np.ndarray],
        sim_thresh: float = 0.50,
        max_faces: int = 5,
    ) -> list[dict[str, Any]]:
        """Merge duplicate tracks of the same person within one video using AdaFace cosine similarity."""
        n = len(entries)
        if n <= 1:
            return entries
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        tmpls: dict[int, np.ndarray] = {}
        for i, e in enumerate(entries):
            tk = e.get("template_key")
            if tk and tk in emb_arrays:
                v = emb_arrays[tk].astype(np.float32)
                norm = float(np.linalg.norm(v))
                if norm > 0:
                    tmpls[i] = v / norm

        idxs = sorted(tmpls.keys())
        for ii in range(len(idxs)):
            i = idxs[ii]
            vi = tmpls[i]
            for jj in range(ii + 1, len(idxs)):
                j = idxs[jj]
                if float(np.dot(vi, tmpls[j])) >= sim_thresh:
                    union(i, j)

        groups: dict[int, list[int]] = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(i)

        merged: list[dict[str, Any]] = []
        for member_idxs in groups.values():
            if len(member_idxs) == 1:
                merged.append(entries[member_idxs[0]])
                continue
            # Pick canonical track with highest searchable face count / best face score.
            canon_i = max(
                member_idxs,
                key=lambda i: (
                    sum(1 for f in entries[i]["faces"] if f.get("searchable")),
                    max((f.get("total", 0.0) for f in entries[i]["faces"]), default=0.0),
                ),
            )
            canon = dict(entries[canon_i])
            # Union all timestamp segments in chronological order.
            segs: list[dict[str, float]] = []
            for i in member_idxs:
                segs.extend(entries[i].get("segments") or [])
            segs.sort(key=lambda s: s["t_start"])
            canon["segments"] = segs
            canon["merged_track_nos"] = [entries[i]["track_no"] for i in member_idxs if i != canon_i]
            # Pool faces across merged tracks and keep the sharpest / highest-scoring ones.
            pooled_faces = [f for i in member_idxs for f in entries[i].get("faces", [])]
            pooled_faces.sort(key=lambda f: (1 if f.get("searchable") else 0, float(f.get("total", 0.0))), reverse=True)
            canon["faces"] = pooled_faces[:max_faces]
            # Recompute merged template from all pooled searchable embeddings.
            vec_list, tot_list = [], []
            for f in canon["faces"]:
                ek = f.get("emb_key")
                if f.get("searchable") and ek and ek in emb_arrays:
                    vec_list.append(emb_arrays[ek].astype(np.float32))
                    tot_list.append(float(f.get("total", 50.0)))
            if vec_list:
                t_vec, _ = emb.template(np.stack(vec_list), tot_list)
                t_key = f"t{canon['track_no']}_tmpl"
                emb_arrays[t_key] = t_vec.astype(np.float32)
                canon["template_key"] = t_key
            if not canon.get("body_file"):
                for i in member_idxs:
                    if entries[i].get("body_file"):
                        canon["body_file"] = entries[i]["body_file"]
                        break
            stats = dict(canon.get("stats") or {})
            stats["segments"] = segs
            stats["merged_from"] = canon["merged_track_nos"]
            canon["stats"] = stats
            merged.append(canon)
        return merged

    def _run_index(self, job: dict[str, Any], job_dir: Path) -> Path:
        job_id = int(job["job_id"])
        meta_in = job["meta"]
        clip_id = meta_in["clip_id"]
        video_path = self.download_video(meta_in["video_url"], job_dir / "clip.mp4")
        cam = meta_in.get("camera_type", "fascia")
        rois = meta_in.get("rois") or {}
        rot = int(meta_in.get("rotation_deg", 0))

        cache_dir = self.tmp_dir / "cache" / clip_id
        if (cache_dir / "tracks.npz").exists() and (cache_dir / "tracks.json").exists():
            tracks, meta = load_tracks(cache_dir)
        else:
            self.progress(job_id, 0.05, "recomputing coarse tracks on Colab GPU", force=True)
            with FrameSource(video_path, rot) as src:
                anchors = (
                    detect_scene_anchors(src, self.registry, self.cfg)
                    if not (rois.get("atm_zone") and len(rois["atm_zone"]) >= 3)
                    else {"mode": "atm_zone_polygon", "atm_box": None, "door_box": None}
                )
                tracks, meta = coarse_pass(
                    src,
                    self.registry,
                    self.cfg,
                    cam,
                    progress=lambda f, m: self.progress(job_id, 0.05 + 0.30 * f, m),
                    focus=None,
                )
                zf_map = self._classify_inside_atm(tracks, anchors, rois, int(src.width), int(src.height), cam)
                meta = dict(meta or {})
                meta["scene"] = anchors
                meta["zone_flags"] = {str(k): v for k, v in zf_map.items()}

        zone_flags_raw = (meta or {}).get("zone_flags") or {}
        def _zflag(tid: int) -> dict[str, Any]:
            return zone_flags_raw.get(str(tid)) or {"outside_zone": False, "inside_atm_score": 1.0, "outside_reason": ""}

        # Split tracks into: outside (soft-tagged, body only), small inside (head+body fallback), big inside (dense).
        # Dynamic height gate (0.12 * H, min 40 px) so crouching/distant partial faces are NOT skipped.
        meta_h = int((meta or {}).get("height") or 0)
        min_h = max(40.0, 0.12 * meta_h) if meta_h > 0 else 48.0
        outside = [t for t in tracks if _zflag(t.track_id).get("outside_zone")]
        inside = [t for t in tracks if not _zflag(t.track_id).get("outside_zone")]
        big = [t for t in inside if t.source == "face" or max(s.bbox[3] - s.bbox[1] for s in t.samples) >= min_h]
        small = [t for t in inside if t not in big]
        max_show = int(self.cfg.search.faces_per_track)

        emb_arrays: dict[str, np.ndarray] = {}
        body_descs: dict[int, np.ndarray] = {}
        track_entries: list[dict[str, Any]] = []
        zip_path = job_dir / f"index_{job_id}.zip"

        with FrameSource(video_path, rot) as src, zipfile.ZipFile(
            zip_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as zf:
            # 0) Soft-tagged outside-the-ATM tracks: save body.jpg + boxed full frame, skip dense/Milvus.
            for pt in outside:
                zf_info = _zflag(pt.track_id)
                body_arc = None
                body_frame_arc = None
                frame_pts = None
                bc, bf, b_pts = self._extract_body_crop_with_frame(
                    src, pt, label=f"Outside ATM (Track {pt.track_id})", color=(60, 80, 255)
                )
                if bc is not None:
                    body_arc = f"body/t{pt.track_id}.jpg"
                    zf.writestr(body_arc, _encode_jpg(bc))
                    frame_pts = b_pts
                if bf is not None:
                    body_frame_arc = f"body/t{pt.track_id}_frame.jpg"
                    zf.writestr(body_frame_arc, _encode_jpg(bf))
                segs = [{"t_start": round(float(pt.t_start), 2), "t_end": round(float(pt.t_end), 2)}]
                track_entries.append(
                    {
                        "track_no": pt.track_id,
                        "face_visible_frac": 0.0,
                        "body_file": body_arc,
                        "body_frame_file": body_frame_arc,
                        "head_file": None,
                        "head_frame_file": None,
                        "frame_pts": round(float(frame_pts), 3) if frame_pts is not None else None,
                        "outside_zone": True,
                        "outside_reason": zf_info.get("outside_reason", ""),
                        "inside_atm_score": zf_info.get("inside_atm_score", 0.0),
                        "segments": segs,
                        "stats": {
                            "segments": segs,
                            "frame_pts": round(float(frame_pts), 3) if frame_pts is not None else None,
                            "outside_zone": True,
                            "outside_reason": zf_info.get("outside_reason", ""),
                            "inside_atm_score": zf_info.get("inside_atm_score", 0.0),
                            "note": zf_info.get("outside_reason") or "likely outside ATM",
                        },
                        "template_key": None,
                        "faces": [],
                    }
                )

            # 1) Small inside tracks: ALWAYS save head + body crops AND boxed full frames.
            for pt in small:
                zf_info = _zflag(pt.track_id)
                body_arc = None
                body_frame_arc = None
                frame_pts = None
                bc, bf, b_pts = self._extract_body_crop_with_frame(
                    src, pt, label=f"Body crop (Track {pt.track_id})", color=(0, 215, 255)
                )
                if bc is not None:
                    body_arc = f"body/t{pt.track_id}.jpg"
                    zf.writestr(body_arc, _encode_jpg(bc))
                    frame_pts = b_pts
                    bd = body_descriptor(bc)
                    if bd is not None:
                        body_descs[pt.track_id] = bd
                if bf is not None:
                    body_frame_arc = f"body/t{pt.track_id}_frame.jpg"
                    zf.writestr(body_frame_arc, _encode_jpg(bf))
                head_arc = None
                head_frame_arc = None
                hc, hf, h_pts = self._extract_head_crop_with_frame(
                    src, pt, label=f"Head crop (Track {pt.track_id})", color=(0, 215, 255)
                )
                if hc is not None:
                    head_arc = f"head/t{pt.track_id}.jpg"
                    zf.writestr(head_arc, _encode_jpg(hc))
                    if frame_pts is None:
                        frame_pts = h_pts
                if hf is not None:
                    head_frame_arc = f"head/t{pt.track_id}_frame.jpg"
                    zf.writestr(head_frame_arc, _encode_jpg(hf))
                segs = [{"t_start": round(float(pt.t_start), 2), "t_end": round(float(pt.t_end), 2)}]
                track_entries.append(
                    {
                        "track_no": pt.track_id,
                        "face_visible_frac": 0.0,
                        "body_file": body_arc,
                        "body_frame_file": body_frame_arc,
                        "head_file": head_arc,
                        "head_frame_file": head_frame_arc,
                        "frame_pts": round(float(frame_pts), 3) if frame_pts is not None else None,
                        "outside_zone": False,
                        "inside_atm_score": zf_info.get("inside_atm_score", 1.0),
                        "segments": segs,
                        "stats": {
                            "segments": segs,
                            "frame_pts": round(float(frame_pts), 3) if frame_pts is not None else None,
                            "outside_zone": False,
                            "inside_atm_score": zf_info.get("inside_atm_score", 1.0),
                            "note": "face too small (head & body crop saved)",
                        },
                        "template_key": None,
                        "faces": [],
                    }
                )

            # 2) Run dense face pass on eligible inside tracks (full frame rate by default in config).
            dense_res = (
                dense_pass(
                    src,
                    big,
                    self.registry,
                    self.cfg,
                    step=int(self.cfg.search.gallery_frame_step),
                    progress=lambda f, m: self.progress(job_id, 0.35 + 0.40 * f, f"dense: {m}"),
                )
                if big
                else {}
            )

            for i, pt in enumerate(big):
                zf_info = _zflag(pt.track_id)
                self.progress(job_id, 0.75 + 0.18 * i / max(1, len(big)), f"scoring track {i + 1}/{len(big)}")
                obs, stats = dense_res.pop(pt.track_id)
                # Larger time-stratified pool so sharp frontal moments are never starved.
                obs = prefilter(obs, max(180, 30 * max_show))
                scored = score_faces(obs, self.registry, self.cfg) if obs else []
                # Keep partial/angled/low-res REAL faces visible (tagged PARTIAL_FACE) — only drop NON_FACE
                # or extreme degenerate artifacts. Head/body-only fallback is strictly for zero-face tracks.
                min_disp_score = float(self.cfg.dense.get("min_display_score", 12.0))
                max_disp_caps = int(self.cfg.dense.get("max_display_caps", 3))
                valid_scored = [
                    sf
                    for sf in scored
                    if "NON_FACE" not in sf.q.flags
                    and float(sf.q.total) >= min_disp_score
                    and len(sf.q.caps) <= max_disp_caps
                ]

                # Two-tier CCTV-realistic face-match eligibility:
                #   - Standard: sharper/closer real face
                #   - Low-res CCTV: valid real face (even partial/angled/low-res) usable for human-reviewed matching
                # Only hair/helmet/back/lower-body tracks (zero valid faces) stay non-matchable PERSON_NO_FACE.
                scfg = self.cfg.search
                min_match_iod = float(scfg.get("min_match_iod", 10.0))
                min_match_score = float(scfg.get("min_match_score", 22.0))
                std_match_iod = float(scfg.get("standard_match_iod", 16.0))
                std_match_score = float(scfg.get("standard_match_score", 40.0))
                max_match_yaw = float(scfg.get("max_match_yaw", 60.0))
                max_match_pitch = float(scfg.get("max_match_pitch", 60.0))
                min_match_vis = float(scfg.get("min_match_visible_frac", 0.25))

                def _is_standard_matchable(sf) -> bool:
                    raw = sf.q.raw
                    return (
                        "NON_FACE" not in sf.q.flags
                        and "FULL_COVER" not in sf.q.flags
                        and float(sf.q.total) >= std_match_score
                        and float(raw.get("iod_px", 0.0)) >= std_match_iod
                        and abs(float(raw.get("yaw", 0.0))) <= min(50.0, max_match_yaw)
                        and abs(float(raw.get("pitch", 0.0))) <= min(50.0, max_match_pitch)
                        and float(raw.get("visible_frac", 0.0)) >= max(0.30, min_match_vis)
                    )

                def _is_lowres_matchable(sf) -> bool:
                    raw = sf.q.raw
                    return (
                        "NON_FACE" not in sf.q.flags
                        and "FULL_COVER" not in sf.q.flags
                        and float(sf.q.total) >= min_match_score
                        and float(raw.get("iod_px", 0.0)) >= min_match_iod
                        and abs(float(raw.get("yaw", 0.0))) <= max_match_yaw
                        and abs(float(raw.get("pitch", 0.0))) <= max_match_pitch
                        and float(raw.get("visible_frac", 0.0)) >= min_match_vis
                    )

                std_scored = [sf for sf in valid_scored if _is_standard_matchable(sf)]
                lowres_scored = [sf for sf in valid_scored if _is_lowres_matchable(sf)]
                matchable_scored = std_scored if std_scored else lowres_scored
                low_quality_emb = (not std_scored) and bool(lowres_scored)

                picks = select_best(matchable_scored, max_show, float(self.cfg.select.min_gap_s), only_searchable=False)
                # For human viewing: show matchable best faces topped up with any remaining valid partial faces.
                all_best = select_best(valid_scored, max_show, float(self.cfg.select.min_gap_s), only_searchable=False)
                seen_pts = {round(sf.obs.pts, 3) for sf in picks}
                show = list(picks)
                for sf in all_best:
                    if len(show) >= max_show:
                        break
                    if round(sf.obs.pts, 3) not in seen_pts:
                        show.append(sf)
                        seen_pts.add(round(sf.obs.pts, 3))
                # Preview rescue for backlit/dark real faces (like T118/T123/T134): if SCRFD caught valid
                # geometry that wasn't oval-covered hair/hijab, keep top-1 as non-matchable preview.
                if not show and scored:
                    non_covered = [sf for sf in scored if not (sf.parse_frac or {}).get("oval_covered", False)]
                    if non_covered:
                        show = [max(non_covered, key=lambda sf: (float(sf.obs.det_conf), float(sf.q.total)))]

                reid_sess = self.registry.reid_osnet() if hasattr(self.registry, "reid_osnet") else None
                body_arc = None
                body_frame_arc = None
                frame_pts = None
                bc, bf, b_pts = self._extract_body_crop_with_frame(
                    src, pt, label=f"Body crop (Track {pt.track_id})", color=(0, 215, 255)
                )
                if bc is not None:
                    body_arc = f"body/t{pt.track_id}.jpg"
                    zf.writestr(body_arc, _encode_jpg(bc))
                    frame_pts = b_pts
                    bd = osnet_descriptor(bc, reid_sess) if reid_sess is not None else None
                    if bd is None:
                        bd = body_descriptor(bc)
                    if bd is not None:
                        body_descs[pt.track_id] = bd
                if bf is not None:
                    body_frame_arc = f"body/t{pt.track_id}_frame.jpg"
                    zf.writestr(body_frame_arc, _encode_jpg(bf))

                head_arc = None
                head_frame_arc = None
                if not show:
                    hc, hf, h_pts = self._extract_head_crop_with_frame(
                        src, pt, label=f"Head crop (Track {pt.track_id})", color=(0, 215, 255)
                    )
                    if hc is not None:
                        head_arc = f"head/t{pt.track_id}.jpg"
                        zf.writestr(head_arc, _encode_jpg(hc))
                        if frame_pts is None:
                            frame_pts = h_pts
                    if hf is not None:
                        head_frame_arc = f"head/t{pt.track_id}_frame.jpg"
                        zf.writestr(head_frame_arc, _encode_jpg(hf))

                # Embed standard OR low-res CCTV matchable faces. Zero-face tracks (hair/helmet/back/lower-body)
                # stay strictly non-matchable PERSON_NO_FACE with boxed full frame + head/body crop.
                embed_targets = list(picks)
                match_status = (
                    "matchable" if (embed_targets and not low_quality_emb)
                    else ("lowres_matchable" if embed_targets else "person_no_face")
                )
                vecs = None
                feat_norms: list[float] = []
                tmpl_key = None
                arc_tmpl_key = None
                weights: list[float] = []
                if embed_targets:
                    aligned_list = [sf.obs.aligned for sf in embed_targets]
                    vecs, feat_norms = emb.embed_with_norms(
                        self.registry,
                        aligned_list,
                        enhanced=[False] * len(embed_targets),
                        searchable=[True] * len(embed_targets),
                        batch=int(self.cfg.dense.batch),
                    )
                    tmpl, weights = emb.template(
                        vecs,
                        [sf.q.total for sf in embed_targets],
                        feat_norms=feat_norms,
                    )
                    tmpl_key = f"t{pt.track_id}_tmpl"
                    emb_arrays[tmpl_key] = tmpl.astype(np.float32)
                    # Optional ArcFace ResNet second opinion (only <=5 faces/track; graceful None if unavailable).
                    arc_vecs = emb.embed_arcface(self.registry, aligned_list, batch=int(self.cfg.dense.batch))
                    if arc_vecs is not None and len(arc_vecs):
                        arc_tmpl, _ = emb.template(arc_vecs, [sf.q.total for sf in embed_targets], feat_norms=feat_norms)
                        arc_tmpl_key = f"t{pt.track_id}_arc_tmpl"
                        emb_arrays[arc_tmpl_key] = arc_tmpl.astype(np.float32)

                pick_idx = {id(sf): k for k, sf in enumerate(embed_targets)}
                faces_out: list[dict[str, Any]] = []
                for j, sf in enumerate(show):
                    prefix = f"faces/t{pt.track_id}_f{j}"
                    crop_arc = f"{prefix}_crop.png"
                    aligned_arc = f"{prefix}_aligned.png"
                    zf.writestr(crop_arc, _encode_png(sf.obs.raw_crop))
                    zf.writestr(aligned_arc, _encode_png(sf.obs.aligned))

                    frame_arc = None
                    frame_img = src.get(sf.obs.pts)
                    if frame_img is not None:
                        frame_arc = f"{prefix}_frame.jpg"
                        zf.writestr(frame_arc, _encode_jpg(frame_img))

                    ek = None
                    w_val = 0.0
                    if id(sf) in pick_idx and vecs is not None:
                        pi = pick_idx[id(sf)]
                        ek = f"t{pt.track_id}_f{j}"
                        emb_arrays[ek] = vecs[pi].astype(np.float32)
                        w_val = float(weights[pi])

                    faces_out.append(
                        {
                            "frame_idx": sf.obs.frame_idx,
                            "pts": float(sf.obs.pts),
                            "bbox": [float(v) for v in sf.obs.bbox],
                            "lmk": sf.obs.lmk5.tolist(),
                            "crop_origin": list(sf.obs.face_crop_origin),
                            "total": float(sf.q.total),
                            "grade": sf.q.grade,
                            "sub": sf.q.sub,
                            "raw": sf.q.raw,
                            "flags": list(sf.q.flags),
                            "caps": list(sf.q.caps),
                            "searchable": id(sf) in pick_idx,
                            "detview_corrected": bool(sf.obs.detview_corrected),
                            "crop_file": crop_arc,
                            "aligned_file": aligned_arc,
                            "frame_file": frame_arc,
                            "emb_key": ek,
                            "weight": w_val,
                        }
                    )

                segs = [{"t_start": round(float(pt.t_start), 2), "t_end": round(float(pt.t_end), 2)}]
                n_oval_cov = sum(1 for sf in scored if (sf.parse_frac or {}).get("oval_covered", False))
                n_non_face = sum(1 for sf in scored if "NON_FACE" in sf.q.flags)
                if not scored:
                    fallback_note = "No face detected (head & body crop saved)"
                elif n_oval_cov >= len(scored) * 0.7:
                    fallback_note = f"Covered / hair only ({n_oval_cov}/{len(scored)} frames rejected)"
                elif n_non_face == len(scored):
                    fallback_note = f"Non-face texture rejected ({n_non_face} frames)"
                else:
                    fallback_note = f"Backlit / low-quality ({len(scored)} frames scored)"
                ref_bbox = (
                    [round(float(v), 4) for v in np.median(np.stack([s.bbox for s in pt.samples]), axis=0)]
                    if pt.samples
                    else None
                )
                track_entries.append(
                    {
                        "track_no": pt.track_id,
                        "source": pt.source,
                        "face_visible_frac": stats.face_visible_frac,
                        "body_file": body_arc,
                        "body_frame_file": body_frame_arc,
                        "head_file": head_arc,
                        "head_frame_file": head_frame_arc,
                        "frame_pts": round(float(frame_pts), 3) if frame_pts is not None else None,
                        "outside_zone": False,
                        "inside_atm_score": zf_info.get("inside_atm_score", 1.0),
                        "ref_bbox": ref_bbox,
                        "segments": segs,
                        "stats": {
                            "frames": stats.frames,
                            "frames_with_face": stats.frames_with_face,
                            "faces_scored": len(scored),
                            "searchable": len(matchable_scored),
                            "low_quality_query": low_quality_emb,
                            "match_status": match_status,
                            "flip_consistency_mean": round(float(np.mean(feat_norms)), 3) if feat_norms else None,
                            "feat_norm_mean": round(float(np.mean(feat_norms)), 3) if feat_norms else None,
                            "frame_pts": round(float(frame_pts), 3) if frame_pts is not None else None,
                            "outside_zone": False,
                            "inside_atm_score": zf_info.get("inside_atm_score", 1.0),
                            "segments": segs,
                            "note": (
                                None
                                if embed_targets
                                else (
                                    "Backlit / partial face preview only (not face-matchable)"
                                    if show
                                    else fallback_note
                                )
                            ),
                        },
                        "template_key": tmpl_key,
                        "arc_template_key": arc_tmpl_key,
                        "faces": faces_out,
                    }
                )

            # 3) Intra-video 2-signal (Face + OSNet/HSV) deduplication with face<->person & max-gap guards.
            dcfg = self.cfg.get("dedup") or {}
            before_n = len(track_entries)
            track_entries = dedup_tracks(
                track_entries,
                emb_arrays,
                body_descs,
                face_sim_auto=float(dcfg.get("face_sim", 0.42)),
                face_sim_low_q=float(dcfg.get("face_sim_low_q", 0.62)),
                face_sim_min=float(dcfg.get("face_sim_min", 0.28)),
                body_sim_auto=float(dcfg.get("body_sim", 0.78)),
                body_conflict_sim=float(dcfg.get("body_conflict_sim", 0.62)),
                face_override_sim=float(dcfg.get("face_override_sim", 0.65)),
                possible_dup_sim=float(dcfg.get("possible_dup_sim", 0.32)),
                max_overlap_s=float(dcfg.get("max_overlap_s", 1.0)),
                max_merge_gap_s=float(dcfg.get("max_merge_gap_s", 45.0)),
                max_merge_gap_high_q_s=float(dcfg.get("max_merge_gap_high_q_s", 180.0)),
                max_faces=max_show,
            )
            if len(track_entries) < before_n:
                log.info("Deduplicated clip %s: %d -> %d tracks (2-signal Face+Body)", clip_id, before_n, len(track_entries))

            ebuf = io.BytesIO()
            np.savez(ebuf, **emb_arrays)
            zf.writestr("embeddings.npz", ebuf.getvalue())
            zf.writestr("manifest.json", json.dumps({"tracks": track_entries}))

        shutil.rmtree(cache_dir, ignore_errors=True)
        return zip_path

    def _fallback_face_tracks(self, src: FrameSource) -> list:
        """Direct SCRFD + BYTETracker scan when full-body coarse tracking finds no tracks (no DB deps)."""
        from uniface import BYTETracker

        from atmcctv.core.detview import detview
        from atmcctv.core.persons import FACE_TRACK_OFFSET, iod_from_lmk, iou
        from atmcctv.core.types import PersonTrack, TrackSample

        fps = float(self.cfg.coarse.sample_fps)
        fdet = self.registry.face_det()
        tracker = BYTETracker(
            track_thresh=float(self.cfg.coarse.face_track_conf),
            track_buffer=max(1, round(float(self.cfg.coarse.lost_s) * fps)),
            match_thresh=0.8,
        )
        by_id: dict[int, PersonTrack] = {}
        for pts, _idx, frame in src.iter_sampled(fps):
            view, _ = detview(frame, self.cfg)
            fs = fdet.detect(view)
            fb = np.array([[*f.bbox[:4], f.confidence] for f in fs], np.float32).reshape(-1, 5)
            fl = np.array([f.landmarks for f in fs], np.float32).reshape(-1, 5, 2)
            fo = tracker.update(fb.astype(np.float64)) if len(fb) else tracker.update(np.empty((0, 5)))
            for frow in fo:
                box, ftid = frow[:4], int(frow[4])
                j = int(np.argmax([iou(box, d[:4]) for d in fb])) if len(fb) else -1
                if j < 0 or iou(box, fb[j, :4]) < 0.3:
                    continue
                d = fb[j]
                tid = FACE_TRACK_OFFSET + ftid
                ft = by_id.setdefault(tid, PersonTrack(tid, "face"))
                ft.samples.append(
                    TrackSample(
                        pts,
                        d[:4].copy(),
                        np.zeros((17, 3), np.float32),
                        float(d[4]),
                        bool(d[1] <= 2),
                        face_bbox=d[:4].copy(),
                        face_iod=iod_from_lmk(fl[j]),
                    )
                )
        return [t for t in by_id.values() if t.samples]

    def _run_video_face_search(self, job: dict[str, Any], job_dir: Path) -> Path:
        job_id = int(job["job_id"])
        meta_in = job["meta"]
        is_image = bool(meta_in.get("is_image"))
        dl_name = "search.img" if is_image else "search.mp4"
        video_path = self.download_video(meta_in["video_url"], job_dir / dl_name)

        emb_arrays: dict[str, np.ndarray] = {}
        track_entries: list[dict[str, Any]] = []
        zip_path = job_dir / f"vfs_{job_id}.zip"

        if is_image:
            from atmcctv.core.detview import detview, frame_p95_luma
            from atmcctv.core.faces import align, crop_with_margin, crop_with_origin
            from atmcctv.core.types import FaceObs

            self.progress(job_id, 0.25, "detecting faces in uploaded image on Colab GPU", force=True)
            img = cv2.imread(str(video_path))
            if img is None:
                raise RuntimeError("Could not decode uploaded image")
            H, W = img.shape[:2]
            fdet = self.registry.face_det()
            view, corrected = detview(img, self.cfg)
            dets = fdet.detect(view)
            if not dets:
                dets = fdet.detect(img)
                corrected = False
            p95 = float(frame_p95_luma(img))
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for i, d in enumerate(dets):
                    b = np.asarray(d.bbox[:4], np.float32)
                    lmk = np.asarray(d.landmarks, np.float32)
                    fcrop, forigin = crop_with_origin(img, b, 0.15, square=True)
                    aligned = align(img, lmk)
                    raw_crop = crop_with_margin(img, b, 0.25)
                    obs = [
                        FaceObs(
                            track_id=i + 1,
                            frame_idx=0,
                            pts=0.0,
                            bbox=b,
                            lmk5=lmk,
                            det_conf=float(d.confidence),
                            aligned=aligned,
                            raw_crop=raw_crop,
                            head_out_of_frame=False,
                            frame_shape=(H, W),
                            touches_edge=bool(b[0] <= 2 or b[1] <= 2 or b[2] >= W - 2 or b[3] >= H - 2),
                            detview_corrected=bool(corrected),
                            frame_p95_luma=p95,
                            face_crop=fcrop,
                            face_crop_origin=forigin,
                        )
                    ]
                    scored = score_faces(obs, self.registry, self.cfg)
                    sf = scored[0]
                    key = f"t{i + 1}_f0"
                    crop_arc = f"faces/{key}_crop.png"
                    aligned_arc = f"faces/{key}_aligned.png"
                    zf.writestr(crop_arc, _encode_png(sf.obs.raw_crop))
                    zf.writestr(aligned_arc, _encode_png(sf.obs.aligned))
                    vecs = emb.embed(
                        self.registry,
                        [sf.obs.aligned],
                        enhanced=[False],
                        searchable=[True],
                        batch=1,
                    )
                    tmpl_key = f"t{i + 1}_tmpl"
                    emb_arrays[tmpl_key] = vecs[0].astype(np.float32)
                    track_entries.append(
                        {
                            "track_no": i + 1,
                            "source": "image",
                            "t_start": 0.0,
                            "t_end": 0.0,
                            "faces_scored": 1,
                            "searchable_count": 1 if sf.q.searchable else 0,
                            "skipped_reason": None,
                            "template_key": tmpl_key,
                            "best_faces": [
                                {
                                    "key": key,
                                    "pts": 0.0,
                                    "total": float(sf.q.total),
                                    "grade": sf.q.grade,
                                    "searchable": bool(sf.q.searchable),
                                    "flags": list(sf.q.flags),
                                    "crop_file": crop_arc,
                                    "aligned_file": aligned_arc,
                                }
                            ],
                        }
                    )
                ebuf = io.BytesIO()
                np.savez(ebuf, **emb_arrays)
                zf.writestr("embeddings.npz", ebuf.getvalue())
                zf.writestr("manifest.json", json.dumps({"tracks": track_entries}))
            return zip_path

        self.progress(job_id, 0.10, "detecting people and faces on Colab GPU", force=True)

        with FrameSource(video_path, 0) as src, zipfile.ZipFile(
            zip_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as zf:
            tracks, _meta = coarse_pass(
                src,
                self.registry,
                self.cfg,
                "fascia",
                progress=lambda f, m: self.progress(job_id, 0.10 + 0.35 * f, m),
                focus=None,
                capture=None,
            )
            if not tracks:
                self.progress(job_id, 0.42, "running direct face scan on Colab GPU", force=True)
                tracks = self._fallback_face_tracks(src)

            min_h = 12.0 * float(self.cfg.quality.iod_min_px)
            big = [t for t in tracks if t.source == "face" or max(s.bbox[3] - s.bbox[1] for s in t.samples) >= min_h]
            small = [t for t in tracks if t not in big]

            for pt in small:
                best_faces: list[dict[str, Any]] = []
                hc = self._extract_head_crop(src, pt)
                bc = self._extract_body_crop(src, pt)
                if hc is not None:
                    key = f"t{pt.track_id}_head"
                    crop_arc = f"faces/{key}_crop.png"
                    zf.writestr(crop_arc, _encode_png(hc))
                    best_faces.append(
                        {
                            "key": key,
                            "pts": float(pt.t_start),
                            "total": 0.0,
                            "grade": "C",
                            "searchable": False,
                            "flags": ["LOW_RES", "FALLBACK_HEAD_CROP"],
                            "crop_file": crop_arc,
                            "aligned_file": crop_arc,
                        }
                    )
                elif bc is not None:
                    key = f"t{pt.track_id}_body"
                    crop_arc = f"faces/{key}_crop.png"
                    zf.writestr(crop_arc, _encode_png(bc))
                    best_faces.append(
                        {
                            "key": key,
                            "pts": float(pt.t_start),
                            "total": 0.0,
                            "grade": "C",
                            "searchable": False,
                            "flags": ["LOW_RES", "FALLBACK_BODY_CROP"],
                            "crop_file": crop_arc,
                            "aligned_file": crop_arc,
                        }
                    )
                track_entries.append(
                    {
                        "track_no": pt.track_id,
                        "source": pt.source,
                        "t_start": float(pt.t_start),
                        "t_end": float(pt.t_end),
                        "faces_scored": 0,
                        "searchable_count": 0,
                        "skipped_reason": f"face too small (person box < {min_h:.0f} px); fallback crop returned",
                        "template_key": None,
                        "best_faces": best_faces,
                    }
                )

            dense_res = (
                dense_pass(
                    src,
                    big,
                    self.registry,
                    self.cfg,
                    step=int(self.cfg.search.gallery_frame_step),
                    progress=lambda f, m: self.progress(job_id, 0.45 + 0.35 * f, f"extracting faces: {m}"),
                )
                if big
                else {}
            )

            for i, pt in enumerate(big):
                self.progress(job_id, 0.80 + 0.14 * i / max(1, len(big)), f"scoring person {i + 1}/{len(big)}")
                obs, _stats = dense_res.get(pt.track_id, ([], None))
                obs = prefilter(obs, max(60, 12 * int(self.cfg.search.faces_per_track)))
                scored = score_faces(obs, self.registry, self.cfg) if obs else []
                picks = select_best(
                    scored,
                    int(self.cfg.select.top_k),
                    float(self.cfg.select.min_gap_s),
                    only_searchable=True,
                )
                show = picks or select_best(scored, 3, float(self.cfg.select.min_gap_s), only_searchable=False)

                best_faces: list[dict[str, Any]] = []
                for j, sf in enumerate(show):
                    key = f"t{pt.track_id}_f{j}"
                    crop_arc = f"faces/{key}_crop.png"
                    aligned_arc = f"faces/{key}_aligned.png"
                    zf.writestr(crop_arc, _encode_png(sf.obs.raw_crop))
                    zf.writestr(aligned_arc, _encode_png(sf.obs.aligned))
                    best_faces.append(
                        {
                            "key": key,
                            "pts": float(sf.obs.pts),
                            "total": float(sf.q.total),
                            "grade": sf.q.grade,
                            "searchable": bool(sf.q.searchable),
                            "flags": list(sf.q.flags),
                            "crop_file": crop_arc,
                            "aligned_file": aligned_arc,
                        }
                    )
                if not best_faces:
                    hc = self._extract_head_crop(src, pt)
                    fc = hc if hc is not None else self._extract_body_crop(src, pt)
                    if fc is not None:
                        tag = "head" if hc is not None else "body"
                        key = f"t{pt.track_id}_{tag}"
                        crop_arc = f"faces/{key}_crop.png"
                        zf.writestr(crop_arc, _encode_png(fc))
                        best_faces.append(
                            {
                                "key": key,
                                "pts": float(pt.t_start),
                                "total": 0.0,
                                "grade": "C",
                                "searchable": False,
                                "flags": ["NO_FACE_DET", f"FALLBACK_{tag.upper()}_CROP"],
                                "crop_file": crop_arc,
                                "aligned_file": crop_arc,
                            }
                        )

                tmpl_key = None
                skipped_reason = None
                if picks:
                    vecs = emb.embed(
                        self.registry,
                        [sf.obs.aligned for sf in picks],
                        enhanced=[False] * len(picks),
                        searchable=[True] * len(picks),
                        batch=int(self.cfg.dense.batch),
                    )
                    q_tmpl, _ = emb.template(vecs, [sf.q.total for sf in picks])
                    tmpl_key = f"t{pt.track_id}_tmpl"
                    emb_arrays[tmpl_key] = q_tmpl.astype(np.float32)
                else:
                    skipped_reason = "no face detected" if not scored else "no searchable face (grade C or covered)"

                track_entries.append(
                    {
                        "track_no": pt.track_id,
                        "source": pt.source,
                        "t_start": float(pt.t_start),
                        "t_end": float(pt.t_end),
                        "faces_scored": len(scored),
                        "searchable_count": sum(1 for f in scored if f.q.searchable),
                        "skipped_reason": skipped_reason,
                        "template_key": tmpl_key,
                        "best_faces": best_faces,
                    }
                )

            ebuf = io.BytesIO()
            np.savez(ebuf, **emb_arrays)
            zf.writestr("embeddings.npz", ebuf.getvalue())
            zf.writestr("manifest.json", json.dumps({"tracks": track_entries}))

        return zip_path

    def run_forever(self, poll_s: float = 3.0) -> None:
        self.check_connection()
        log.info("Polling %s for jobs (Ctrl+C to stop)...", self.api_url)
        while True:
            try:
                job = self.claim()
            except Exception as e:
                log.warning("claim error: %s", e)
                time.sleep(poll_s)
                continue
            if job is None:
                time.sleep(poll_s)
                continue

            job_id = int(job["job_id"])
            jtype = job["type"]
            log.info("Claimed job %d (%s)", job_id, jtype)
            job_dir = self.tmp_dir / f"job_{job_id}"
            job_dir.mkdir(parents=True, exist_ok=True)
            try:
                if jtype == "coarse":
                    zpath = self._run_coarse(job, job_dir)
                elif jtype == "index":
                    zpath = self._run_index(job, job_dir)
                elif jtype == "video_face_search":
                    zpath = self._run_video_face_search(job, job_dir)
                else:
                    raise NotImplementedError(f"Remote job type '{jtype}' not yet implemented in colab_worker.py")
                self.progress(job_id, 0.96, "uploading result bundle to PC", force=True)
                res = self.upload_bundle(job_id, zpath)
                log.info("Completed job %d: %s", job_id, res)
            except Exception as e:
                tb = traceback.format_exc()
                log.error("Job %d failed: %s\n%s", job_id, e, tb)
                self.fail(job_id, f"{e}\n{tb[-2000:]}")
            finally:
                shutil.rmtree(job_dir, ignore_errors=True)


def main() -> int:
    api_url = os.environ.get("PC_API_URL", "").strip()
    secret = os.environ.get("WORKER_SECRET", "").strip()
    tmp_dir = Path(os.environ.get("WORK_TMP_DIR", "/content/tmp/atmcctv_worker"))
    if not api_url or len(secret) < 16:
        print("ERROR: Set PC_API_URL and WORKER_SECRET (16+ chars) before starting colab_worker.py")
        return 1
    RemoteWorker(api_url, secret, tmp_dir).run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
