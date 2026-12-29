"""Unit tests for face-validity, presence-recall, and anti-false-merge guards."""

from __future__ import annotations

import numpy as np

from atmcctv.core.body_reid import dedup_tracks
from atmcctv.core.faces import _below_shoulder_line, is_valid_face_geometry
from atmcctv.core.persons import _link_faces
from atmcctv.core.presence import Hit, MotionGate
from atmcctv.core.quality import L_EYE, R_EYE, SKIN, finalize, parse_measures
from atmcctv.core.types import PersonTrack, TrackSample
from atmcctv.settings import load_config


def _valid_lmk(offset_x: float = 0.0, offset_y: float = 0.0, scale: float = 1.0) -> np.ndarray:
    pts = np.array(
        [
            [35.0, 40.0],  # left eye
            [65.0, 40.0],  # right eye
            [50.0, 56.0],  # nose
            [40.0, 72.0],  # left mouth
            [60.0, 72.0],  # right mouth
        ],
        dtype=np.float32,
    )
    return pts * scale + np.array([offset_x, offset_y], dtype=np.float32)


def test_is_valid_face_geometry_accepts_frontal_and_tilted():
    bbox = np.array([15.0, 15.0, 85.0, 95.0], np.float32)
    lmk = _valid_lmk()
    assert is_valid_face_geometry(bbox, lmk)

    # Rotate 20 degrees around center (50, 55)
    th = np.deg2rad(20.0)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    lmk_tilt = (lmk - np.array([50.0, 55.0], np.float32)) @ rot.T + np.array([50.0, 55.0], np.float32)
    assert is_valid_face_geometry(bbox, lmk_tilt)


def test_is_valid_face_geometry_rejects_inverted_and_bad_aspect():
    bbox = np.array([15.0, 15.0, 85.0, 95.0], np.float32)
    # Inverted: mouth above eyes
    inv = np.array([[35, 70], [65, 70], [50, 55], [40, 40], [60, 40]], np.float32)
    assert not is_valid_face_geometry(bbox, inv)

    # Wide lighting patch aspect ratio > 1.7
    wide = np.array([0.0, 40.0, 200.0, 90.0], np.float32)
    assert not is_valid_face_geometry(wide, _valid_lmk())


def test_below_shoulder_line_guard():
    box = np.array([100.0, 50.0, 220.0, 350.0], np.float32)
    kpts = np.zeros((17, 3), np.float32)
    kpts[5] = [125.0, 115.0, 0.9]  # left shoulder
    kpts[6] = [195.0, 118.0, 0.9]  # right shoulder
    assert not _below_shoulder_line(90.0, box, kpts)   # head
    assert _below_shoulder_line(240.0, box, kpts)      # waist / hand
    assert _below_shoulder_line(300.0, box, kpts)      # knee / leg


def test_parse_measures_flags_non_face_skin_only_crop():
    # Simulate a leg/hand patch: 100% skin, zero eyes/nose/mouth classes
    mask = np.full((112, 112), SKIN, dtype=np.uint8)
    crop = np.full((112, 112, 3), 120, dtype=np.uint8)
    lmk = _valid_lmk(offset_x=6.0, offset_y=6.0)
    pm = parse_measures(mask, crop, lmk)
    assert pm["non_face"] is True

    cfg = load_config()
    raw = {
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "iod_px": 30.0,
        "lap_var": 200.0,
        "mean_luma": 0.5,
        "clip_frac": 0.0,
        "lr_ratio": 1.0,
        "visible_frac": 1.0,
        "fiqa_raw": 0.75,
        "parse_unreliable": 0.0,
    }
    qr = finalize(raw, ["NON_FACE"], cfg, touches_edge=False, head_out_of_frame=False)
    assert qr.total <= 15.0
    assert qr.searchable is False

    # Adding eye pixels clears non_face when enough features exist
    mask[40:55, 35:80] = L_EYE
    mask[40:55, 65:80] = R_EYE
    pm2 = parse_measures(mask, crop, lmk)
    assert pm2["non_face"] is False


def test_motion_gate_keeps_single_moving_hit_drops_single_static():
    mc = {"min_hits": 2, "merge_gap_s": 5.0, "min_shift_px": 12.0}
    gate = MotionGate(mc, lambda frames: [np.empty((0, 4))], src_w=1280)
    gate.hits = [Hit(t=2.0, moving=True, centres=[(100.0, 100.0)])]
    assert len(gate.groups(clip_duration=60.0)) == 1

    gate.hits = [Hit(t=2.0, moving=False, centres=[(100.0, 100.0)])]
    assert len(gate.groups(clip_duration=60.0)) == 0


def test_dedup_never_merges_clothing_only_and_vetoes_conflict():
    v_body = np.array([1.0, 0.0, 0.0], np.float32)
    entries = [
        {"track_no": 1, "outside_zone": False, "segments": [{"t_start": 0.0, "t_end": 2.0}], "faces": [], "template_key": None},
        {"track_no": 2, "outside_zone": False, "segments": [{"t_start": 5.0, "t_end": 7.0}], "faces": [], "template_key": None},
    ]
    out = dedup_tracks(entries, {}, {1: v_body, 2: v_body})
    assert len(out) == 2
    assert any(d.get("reason") == "clothing_only" for d in out[0]["stats"]["possible_duplicates"])


def test_link_faces_drops_lower_body_false_positive_face():
    p = PersonTrack(
        track_id=1,
        source="person",
        samples=[TrackSample(1.0, np.array([100, 100, 220, 400], np.float32), np.zeros((17, 3), np.float32), 0.9, False)],
    )
    # Standalone face box sitting at the person's knees (cy = 340 > 100 + 0.55*300 = 265)
    f_knee = PersonTrack(
        track_id=10001,
        source="face",
        samples=[TrackSample(1.0, np.array([140, 320, 180, 360], np.float32), np.zeros((17, 3), np.float32), 0.6, False)],
    )
    res = _link_faces([p], [f_knee])
    assert len(res) == 1 and res[0].track_id == 1


def test_split_tracks_on_empty_doorway_gap():
    from atmcctv.core.persons import split_tracks_on_gaps

    s_man = [
        TrackSample(t, np.array([180, 30, 380, 350], np.float32), np.zeros((17, 3), np.float32), 0.9, False)
        for t in (39.0, 40.0, 40.625)
    ]
    s_woman = [
        TrackSample(t, np.array([290, 70, 460, 330], np.float32), np.zeros((17, 3), np.float32), 0.9, False)
        for t in (42.625, 42.825, 43.025)
    ]
    tr = PersonTrack(track_id=2, source="person", samples=s_man + s_woman)
    out = split_tracks_on_gaps([tr], min_gap_s=0.6, hard_gap_s=1.2)
    assert len(out) == 2
    assert out[0].track_id == 2 and out[0].t_end == 40.625
    assert out[1].track_id != 2 and out[1].t_start == 42.625


def test_scene_fallback_rejects_background_doorway_legs():
    from atmcctv.core.scene import score_track_inside_atm

    cfg = load_config()
    # Mirror Track 9: legs behind glass door [185, 1, 232, 87] on 640x360 frame
    t_legs = PersonTrack(
        track_id=9,
        source="person",
        samples=[
            TrackSample(t, np.array([185, 1, 232, 87], np.float32), np.zeros((17, 3), np.float32), 0.6, True)
            for t in (58.0, 62.0, 66.0)
        ],
    )
    ok_legs, _sc, reason, _m = score_track_inside_atm(t_legs, {}, {}, 640, 360, "fascia", cfg)
    assert ok_legs is False
    assert "background" in reason

    # Foreground woman inside ATM [275, 137, 455, 326]
    t_woman = PersonTrack(
        track_id=10,
        source="person",
        samples=[
            TrackSample(t, np.array([275, 137, 455, 326], np.float32), np.zeros((17, 3), np.float32), 0.9, False)
            for t in (50.0, 55.0, 60.0)
        ],
    )
    ok_woman, _sc2, _r2, _m2 = score_track_inside_atm(t_woman, {}, {}, 640, 360, "fascia", cfg)
    assert ok_woman is True


def test_template_feat_norm_weighting_prefers_sharp_embedding():
    from atmcctv.core.embed import template

    e_sharp = np.array([1.0, 0.0, 0.0], np.float32)
    e_blur = np.array([0.0, 1.0, 0.0], np.float32)
    # Equal quality totals, but sharp frame has 4x higher pre-norm magnitude.
    t_vec, weights = template(
        np.stack([e_sharp, e_blur]),
        [50.0, 50.0],
        outlier_sim=None,
        feat_norms=[24.0, 6.0],
    )
    assert weights[0] > weights[1]
    assert t_vec[0] > t_vec[1]


def test_as_norm_and_quality_adjust_suppress_blurry_hub():
    from atmcctv.core.index import as_norm_z, quality_adjust_match

    # Blurry hub matches unrelated cohort at ~0.48 mean -> raw 0.55 yields low z-score (<1.5)
    hub_cohort = np.full(20, 0.48, dtype=np.float32)
    z_hub = as_norm_z(0.55, hub_cohort, hub_cohort)
    assert z_hub < 1.5

    # Sharp genuine match beats low impostor cohort (~0.05 mean) -> high z-score
    sharp_cohort = np.linspace(0.0, 0.12, 20, dtype=np.float32)
    z_real = as_norm_z(0.55, sharp_cohort, sharp_cohort)
    assert z_real > 5.0

    # Single-frame blurry hub gets dampened and marked unverified_single
    adj_hub, unver = quality_adjust_match(0.71, q_lowres=True, g_lowres=True, n_face_hits=1, as_z=z_hub)
    assert unver is True
    assert adj_hub < 0.50


def test_scene_fallback_rejects_upper_lateral_passby():
    from atmcctv.core.scene import score_track_inside_atm

    cfg = load_config()
    # Walks rapidly across the upper half (max_y1=180/360=0.50 < 0.55, speed > 0.18)
    t_pass = PersonTrack(
        track_id=12,
        source="person",
        samples=[
            TrackSample(0.0, np.array([50, 90, 120, 180], np.float32), np.zeros((17, 3), np.float32), 0.8, False),
            TrackSample(1.0, np.array([250, 90, 320, 180], np.float32), np.zeros((17, 3), np.float32), 0.8, False),
            TrackSample(2.0, np.array([450, 90, 520, 180], np.float32), np.zeros((17, 3), np.float32), 0.8, False),
        ],
    )
    ok, _sc, reason, _m = score_track_inside_atm(t_pass, {}, {}, 640, 360, "fascia", cfg)
    assert ok is False
    assert "lateral" in reason


def test_parse_measures_rejects_hijab_and_hair_oval():
    from atmcctv.core.quality import HAIR, HAT

    # Simulate F270 (back of black hair) or F47 (hijab): HAIR/HAT dominate oval, minimal SKIN
    mask = np.full((112, 112), HAIR, dtype=np.uint8)
    mask[42:50, 42:52] = L_EYE  # hallucinated eye blob inside dark hair
    mask[42:50, 62:72] = R_EYE
    crop = np.full((112, 112, 3), 25, dtype=np.uint8)
    lmk = _valid_lmk(offset_x=6.0, offset_y=6.0)
    pm = parse_measures(mask, crop, lmk)
    assert pm["oval_covered"] is True
    assert pm["non_face"] is True

    # Also test hat/hijab class
    mask[:] = HAT
    mask[45:55, 45:65] = SKIN
    pm2 = parse_measures(mask, crop, lmk)
    assert pm2["parse_unreliable"] is True or pm2["oval_covered"] is True


def test_dedup_merges_overlapping_face_into_person():
    # Mirrors T10024 (face, 224.8-291.2s) vs T21 (person, 222.8-243.8s) with sim=0.939
    v = np.array([1.0, 0.0, 0.0], np.float32)
    entries = [
        {
            "track_no": 21,
            "source": "person",
            "outside_zone": False,
            "segments": [{"t_start": 222.8, "t_end": 243.8}],
            "faces": [{"emb_key": "p21", "searchable": True, "grade": "B", "total": 70.0}],
            "template_key": "t21",
        },
        {
            "track_no": 10024,
            "source": "face",
            "outside_zone": False,
            "segments": [{"t_start": 224.8, "t_end": 291.2}],
            "faces": [{"emb_key": "f10024", "searchable": True, "grade": "B", "total": 68.0}],
            "template_key": "t10024",
        },
    ]
    out = dedup_tracks(entries, {"p21": v, "f10024": v, "t21": v, "t10024": v}, {})
    assert len(out) == 1
    assert out[0]["track_no"] == 21
    assert 10024 in out[0]["merged_track_nos"]


def test_dedup_blocks_long_gap_merge_t20_vs_t1():
    # Mirrors T1 (0.0-8.6s) vs T20 (483.7-650.2s) — 475s gap must NEVER auto-merge.
    v = np.array([1.0, 0.0, 0.0], np.float32)
    entries = [
        {
            "track_no": 1,
            "source": "person",
            "outside_zone": False,
            "segments": [{"t_start": 0.0, "t_end": 8.6}],
            "faces": [{"emb_key": "f1", "searchable": True, "grade": "B", "total": 66.0}],
            "template_key": "t1",
        },
        {
            "track_no": 20,
            "source": "person",
            "outside_zone": False,
            "segments": [{"t_start": 483.7, "t_end": 650.2}],
            "faces": [{"emb_key": "f20", "searchable": True, "grade": "B", "total": 65.0}],
            "template_key": "t20",
        },
    ]
    out = dedup_tracks(entries, {"f1": v, "f20": v, "t1": v, "t20": v}, {})
    assert len(out) == 2


def test_dedup_osnet_512d_merges_no_face_fragments():
    v_osnet = np.zeros(512, np.float32)
    v_osnet[0] = 1.0
    entries = [
        {"track_no": 1, "source": "person", "outside_zone": False, "segments": [{"t_start": 0.0, "t_end": 5.0}], "faces": [], "template_key": None},
        {"track_no": 2, "source": "person", "outside_zone": False, "segments": [{"t_start": 8.0, "t_end": 14.0}], "faces": [], "template_key": None},
    ]
    out = dedup_tracks(entries, {}, {1: v_osnet, 2: v_osnet})
    assert len(out) == 1
    assert 2 in out[0]["merged_track_nos"]


def test_dwell_zone_and_static_bg_filter():
    from atmcctv.core.scene import build_dwell_zone, is_static_object_against_bg, score_track_inside_atm

    cfg = load_config()
    # Two people standing steadily near bottom-center (ATM floor zone)
    dwell_tracks = [
        PersonTrack(
            track_id=1,
            source="person",
            samples=[
                TrackSample(t * 0.5, np.array([250, 140, 390, 340], np.float32), np.zeros((17, 3), np.float32), 0.9, False)
                for t in range(12)
            ],
        )
    ]
    dz = build_dwell_zone(dwell_tracks, 640, 360)
    assert dz is not None

    # Passerby in top-left corner far from dwell zone
    passer = PersonTrack(
        track_id=2,
        source="person",
        samples=[
            TrackSample(t * 0.5, np.array([10, 80, 70, 200], np.float32), np.zeros((17, 3), np.float32), 0.7, False)
            for t in range(6)
        ],
    )
    ok_p, _s, _r, mode = score_track_inside_atm(passer, {"dwell_zone": dz}, {}, 640, 360, "fascia", cfg)
    assert ok_p is False and mode == "dwell_zone"

    # Static background check: poster identical to median bg rejected, person with diff kept
    rng = np.random.default_rng(0)
    bg = rng.integers(50, 200, (360, 640, 3), dtype=np.uint8)
    assert is_static_object_against_bg(bg[100:250, 100:180].copy(), bg, (100, 100, 180, 250)) is True
    person_crop = np.full((150, 80, 3), 240, dtype=np.uint8)
    assert is_static_object_against_bg(person_crop, bg, (100, 100, 180, 250)) is False



