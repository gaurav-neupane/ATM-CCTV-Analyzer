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
from atmcctv.core.faces import dense_pass  # noqa: E402
from atmcctv.core.persons import coarse_pass, load_tracks, save_tracks  # noqa: E402
from atmcctv.core.quality import prefilter, score_faces  # noqa: E402
from atmcctv.core.registry import ModelRegistry  # noqa: E402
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

    def _run_coarse(self, job: dict[str, Any], job_dir: Path) -> Path:
        job_id = int(job["job_id"])
        meta_in = job["meta"]
        video_path = self.download_video(meta_in["video_url"], job_dir / "clip.mp4")
        cam = meta_in.get("camera_type", "fascia")
        rot = int(meta_in.get("rotation_deg", 0))

        self.progress(job_id, 0.05, "running coarse tracking on Colab GPU", force=True)
        with FrameSource(video_path, rot) as src:
            tracks, meta = coarse_pass(
                src,
                self.registry,
                self.cfg,
                cam,
                progress=lambda f, m: self.progress(job_id, 0.05 + 0.85 * f, m),
                focus=None,  # journal-free: always scan full clip
                capture={},
            )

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

    def _run_index(self, job: dict[str, Any], job_dir: Path) -> Path:
        job_id = int(job["job_id"])
        meta_in = job["meta"]
        clip_id = meta_in["clip_id"]
        video_path = self.download_video(meta_in["video_url"], job_dir / "clip.mp4")
        cam = meta_in.get("camera_type", "fascia")
        rot = int(meta_in.get("rotation_deg", 0))

        cache_dir = self.tmp_dir / "cache" / clip_id
        if (cache_dir / "tracks.npz").exists() and (cache_dir / "tracks.json").exists():
            tracks, _meta = load_tracks(cache_dir)
        else:
            self.progress(job_id, 0.05, "recomputing coarse tracks on Colab GPU", force=True)
            with FrameSource(video_path, rot) as src:
                tracks, _meta = coarse_pass(
                    src,
                    self.registry,
                    self.cfg,
                    cam,
                    progress=lambda f, m: self.progress(job_id, 0.05 + 0.30 * f, m),
                    focus=None,
                )

        min_h = 12.0 * float(self.cfg.quality.iod_min_px)
        big = [t for t in tracks if t.source == "face" or max(s.bbox[3] - s.bbox[1] for s in t.samples) >= min_h]

        emb_arrays: dict[str, np.ndarray] = {}
        track_entries: list[dict[str, Any]] = []
        zip_path = job_dir / f"index_{job_id}.zip"

        with FrameSource(video_path, rot) as src, zipfile.ZipFile(
            zip_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as zf:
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
                self.progress(job_id, 0.75 + 0.20 * i / max(1, len(big)), f"scoring track {i + 1}/{len(big)}")
                obs, stats = dense_res.pop(pt.track_id)
                obs = prefilter(obs, max(60, 12 * int(self.cfg.search.faces_per_track)))
                scored = score_faces(obs, self.registry, self.cfg) if obs else []
                picks = select_best(
                    scored,
                    int(self.cfg.search.faces_per_track),
                    float(self.cfg.select.min_gap_s),
                    only_searchable=True,
                )
                show = picks or select_best(scored, 1, 0.0)

                vecs = None
                tmpl_key = None
                weights: list[float] = []
                if picks:
                    vecs = emb.embed(
                        self.registry,
                        [sf.obs.aligned for sf in picks],
                        enhanced=[False] * len(picks),
                        searchable=[True] * len(picks),
                        batch=int(self.cfg.dense.batch),
                    )
                    tmpl, weights = emb.template(vecs, [sf.q.total for sf in picks])
                    tmpl_key = f"t{pt.track_id}_tmpl"
                    emb_arrays[tmpl_key] = tmpl.astype(np.float32)

                pick_idx = {id(sf): k for k, sf in enumerate(picks)}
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
                            "searchable": bool(sf.q.searchable),
                            "detview_corrected": bool(sf.obs.detview_corrected),
                            "crop_file": crop_arc,
                            "aligned_file": aligned_arc,
                            "frame_file": frame_arc,
                            "emb_key": ek,
                            "weight": w_val,
                        }
                    )

                track_entries.append(
                    {
                        "track_no": pt.track_id,
                        "face_visible_frac": stats.face_visible_frac,
                        "stats": {
                            "frames": stats.frames,
                            "frames_with_face": stats.frames_with_face,
                            "faces_scored": len(scored),
                            "searchable": sum(1 for f in scored if f.q.searchable),
                        },
                        "template_key": tmpl_key,
                        "faces": faces_out,
                    }
                )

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
        video_path = self.download_video(meta_in["video_url"], job_dir / "search.mp4")

        self.progress(job_id, 0.10, "detecting people and faces on Colab GPU", force=True)
        emb_arrays: dict[str, np.ndarray] = {}
        track_entries: list[dict[str, Any]] = []
        zip_path = job_dir / f"vfs_{job_id}.zip"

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
                track_entries.append(
                    {
                        "track_no": pt.track_id,
                        "source": pt.source,
                        "t_start": float(pt.t_start),
                        "t_end": float(pt.t_end),
                        "faces_scored": 0,
                        "searchable_count": 0,
                        "skipped_reason": f"person box shorter than {min_h:.0f} px (face too small)",
                        "template_key": None,
                        "best_faces": [],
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
