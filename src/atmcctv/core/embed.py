"""AdaFace embeddings and quality-weighted track templates.

Enhanced or non-searchable faces are never embedded.
"""

from __future__ import annotations

import numpy as np


class NotEmbeddable(ValueError):
    pass


def embed_with_norms(
    registry,
    aligned: list[np.ndarray],
    *,
    enhanced: list[bool],
    searchable: list[bool],
    batch: int = 32,
    tta_flip: bool = True,
) -> tuple[np.ndarray, list[float]]:
    """Return (L2-normalised embeddings (N, 512), pre-norm feature magnitudes [N]).

    AdaFace's pre-normalization magnitude acts as a zero-cost recognizability/sharpness proxy
    (MagFace/QMagFace principle): blurry or heavily degraded faces have lower norms.
    """
    if len(aligned) != len(enhanced) or len(aligned) != len(searchable):
        raise ValueError("aligned/enhanced/searchable length mismatch")
    if any(enhanced):
        raise NotEmbeddable("enhanced images must never be embedded or used for matching")
    if not all(searchable):
        raise NotEmbeddable("non-searchable faces (grade C, covered or low visibility) cannot be embedded")
    if not aligned:
        return np.zeros((0, 512), np.float32), []
    m = registry.recognizer()
    if tta_flip:
        blobs = [m.preprocess(a) for a in aligned] + [m.preprocess(a[:, ::-1, :].copy()) for a in aligned]
        outs = registry.run_batched(m.session, m.input_name, m.output_names, blobs, batch)
        e_all = np.stack([np.asarray(o, np.float32).ravel() for o in outs])
        n = len(aligned)
        e_orig = l2n(e_all[:n])
        e_flip = l2n(e_all[n:])
        # Note: uniface.AdaFace outputs already L2-normalised vectors (||e|| == 1.0), so
        # flip_consistency = dot(e_orig, e_flip) is the true symmetry/clarity reliability signal.
        flip_sim = np.sum(e_orig * e_flip, axis=1).astype(np.float32)
        return l2n(e_orig + e_flip), flip_sim.tolist()
    blobs = [m.preprocess(a) for a in aligned]
    outs = registry.run_batched(m.session, m.input_name, m.output_names, blobs, batch)
    e = np.stack([np.asarray(o, np.float32).ravel() for o in outs])
    norms = np.linalg.norm(e, axis=1).astype(np.float32)
    return l2n(e), norms.tolist()


def embed_arcface(
    registry,
    aligned: list[np.ndarray],
    *,
    batch: int = 32,
    tta_flip: bool = True,
) -> np.ndarray | None:
    """Optional ArcFace ResNet second-opinion embeddings (different backbone/recipe from AdaFace).

    Returns unit-normalised (N, 512) float32 array, or None if ArcFace cannot be loaded offline.
    """
    if not aligned:
        return None
    try:
        m = registry.arcface()
    except Exception:
        return None
    try:
        if tta_flip:
            blobs = [m.preprocess(a) for a in aligned] + [m.preprocess(a[:, ::-1, :].copy()) for a in aligned]
            outs = registry.run_batched(m.session, m.input_name, m.output_names, blobs, batch)
            e_all = np.stack([np.asarray(o, np.float32).ravel() for o in outs])
            n = len(aligned)
            return l2n(l2n(e_all[:n]) + l2n(e_all[n:]))
        blobs = [m.preprocess(a) for a in aligned]
        outs = registry.run_batched(m.session, m.input_name, m.output_names, blobs, batch)
        e = np.stack([np.asarray(o, np.float32).ravel() for o in outs])
        return l2n(e)
    except Exception:
        return None


def embed(
    registry,
    aligned: list[np.ndarray],
    *,
    enhanced: list[bool],
    searchable: list[bool],
    batch: int = 32,
    tta_flip: bool = True,
) -> np.ndarray:
    vecs, _norms = embed_with_norms(
        registry,
        aligned,
        enhanced=enhanced,
        searchable=searchable,
        batch=batch,
        tta_flip=tta_flip,
    )
    return vecs


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    if x.ndim == 1:
        n = np.linalg.norm(x)
        return x / n if n > 0 else x
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


def template(
    embs: np.ndarray,
    totals: list[float],
    outlier_sim: float | None = 0.20,
    feat_norms: list[float] | None = None,
) -> tuple[np.ndarray, list[float]]:
    """t = normalise(sum w_i e_i), w_i = (total_i/100)^2 * norm_weight_i.

    When `feat_norms` (pre-L2 AdaFace magnitudes) are provided, low-norm blurry frames are
    automatically down-weighted so sharp frames dominate the track template.
    When at least 3 embeddings are given and `outlier_sim` is set, embeddings whose
    median cosine similarity to the other embeddings falls below `outlier_sim` are
    zero-weighted to guard against ID-switch contamination in crowded scenes.
    """
    w = np.array([(t / 100.0) ** 2 for t in totals], np.float32)
    if len(embs) == 0:
        raise ValueError("no embeddings for template")
    if feat_norms is not None and len(feat_norms) == len(embs):
        fn = np.asarray(feat_norms, np.float32)
        med_n = float(np.median(fn))
        if med_n > 1e-6:
            norm_w = np.clip(fn / med_n, 0.25, 1.50)
            w = w * norm_w
    if outlier_sim is not None and len(embs) >= 3:
        e_norm = l2n(embs)
        sim = e_norm @ e_norm.T
        np.fill_diagonal(sim, np.nan)
        med = np.nanmedian(sim, axis=1)
        keep = med >= float(outlier_sim)
        if keep.any() and not keep.all():
            w = np.where(keep, w, 0.0)
    t = (w[:, None] * embs).sum(0)
    return l2n(t), w.tolist()
