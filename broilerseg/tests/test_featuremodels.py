import json
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from broilerseg import featuremodels as fm
from broilerseg.massmodel import build_feature_table, build_scale_table


def _experiment(n_events=8, frames=5, seed=0):
    rng = np.random.default_rng(seed)
    recs, birds, cal, sid = [], {}, {}, 0
    for e in range(n_events):
        length = 10 + 2.0 * e
        w = 0.0009 * np.pi / 6 * length * (0.55 * length) ** 2
        name = f"v{e:05d}_202509{10 + e:02d}_120000.mp4"
        for k in range(frames):
            img = np.zeros((300, 400), np.uint8)
            a, b = length / 0.1 / 2 * rng.normal(1, 0.02), 0.55 * length / 0.1 / 2
            cv2.ellipse(img, (200, 150), (int(a), int(b)), rng.uniform(0, 180), 0, 360, 255, -1)
            birds[sid] = SimpleNamespace(mask=img > 0)
            recs.append({"sample_id": sid, "event_id": str(e), "video_name": name,
                         "frame_label": k + 1, "actual_kg": w, "status": "ok"})
            cal[sid] = SimpleNamespace(diameters_px={"enclosing_circle": 400.0})
            sid += 1
    return SimpleNamespace(records=pd.DataFrame(recs), birds=birds, calibrations=cal)


@pytest.fixture(scope="module")
def fitted():
    ex = _experiment()
    with pytest.warns(UserWarning, match="below 4"):
        feats = build_feature_table(ex, [-1, 0, 1], [0.0], [None, 3, 4, 8], progress=False)
    scales = build_scale_table(ex, methods=("enclosing_circle",))
    return ex, feats, scales, fm.fit_feature_models(feats, scales, progress=False)


def test_min_slices_and_size_columns(fitted):
    _, feats, _, _ = fitted
    assert 3 not in set(feats.slice_count)
    assert {"length_px", "width_px", "area_px"} <= set(feats.columns)


def test_families_scored_and_nested(fitted):
    _, _, _, rep = fitted
    assert set(rep.families.family) == set(fm.DEFAULT_FAMILIES)
    assert rep.families.nested_mape.notna().all()
    assert len(rep.nested_choices) == rep.n_events
    assert rep.families.nested_mape.min() < 10


def test_model_roundtrip_and_prediction(fitted):
    ex, _, _, rep = fitted
    m = rep.model
    p = m.predict(ex.birds[0].mask, 0.1)
    assert np.isfinite(p) and p > 0
    m2 = fm.load_mass_model(json.loads(json.dumps(m.as_dict(), default=float)))
    assert np.isclose(m2.predict(ex.birds[0].mask, 0.1), p)
    rec = fm.fitted_records_features(rep, ex.records)
    assert rec.pred_kg.notna().all() and rec.pred_final_kg.notna().all()


def test_correlation_table_and_dates(fitted):
    ex, feats, scales, rep = fitted
    t = fm.feature_correlation_table(feats, scales, 0, 0.0, "enclosing_circle", "video",
                                     slices=(4, 8, None))
    assert "V, 4 slices" in t and "area" in t and len(t) == ex.records.event_id.nunique()
    assert sum(c.startswith("V, ") for c in t.columns) == 3
    with pytest.raises(ValueError, match="not in the feature table"):
        fm.feature_correlation_table(feats, scales, 0, 0.0, "enclosing_circle", "video",
                                     slices=(4, 12, None))
    assert fm.parse_video_datetime("v00043_20250927_131719.mp4") == pd.Timestamp(
        2025, 9, 27, 13, 17, 19)
    assert fm.event_dates(ex.records).notna().all()
    se = fm.slice_effect(rep, t)
    assert {"pearson_r", "cv_mape"} <= set(se.columns)


def test_fast_volumes_match_reference():
    from broilerseg.massmodel import (
        _column_extents,
        _volume_px_from_aligned,
        _volumes_from_extents,
    )
    rng = np.random.default_rng(1)
    for _ in range(5):
        m = np.zeros((120, 200), np.uint8)
        cv2.ellipse(m, (100, 60), (int(rng.integers(20, 90)), int(rng.integers(10, 50))), 0, 0,
                    360, 255, -1)
        m[:, rng.integers(0, 200, 5)] = 0  # gaps
        fast = _volumes_from_extents(*_column_extents(m), (0.0, 0.05, 0.1), (None, 4, 7, 30))
        for (tr, k), v in fast.items():
            assert np.isclose(v, _volume_px_from_aligned(m, tr, k))


def test_methods_a_and_v(fitted, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from broilerseg import viz
    from broilerseg.segmentation import Instance, SegmentationResult

    ex, feats, scales, _ = fitted
    reps = fm.fit_methods(feats, scales, progress=False)
    assert set(reps) == {"A", "V"}
    assert reps["A"].model.feature == "A" and np.isfinite(reps["A"].model.b)
    summ = fm.methods_summary(reps)
    assert summ.set_index("method").slices["A"] == "-"
    recs = fm.save_methods(reps, ex.records, tmp_path)
    s2, r2 = fm.load_methods(tmp_path)
    assert set(r2) == {"A", "V"} and len(s2) == 2
    fig, table = viz.plot_teacher_student_methods(recs, recs, summ, summ)
    assert len(table) == 4
    m = ex.birds[0].mask
    img = (np.dstack([m * 150] * 3) + 40).astype(np.uint8)
    inst = Instance("broiler", m, 0.9, (0, 0, 1, 1))
    for k in ("A", "V"):
        viz.plot_weight_storyboard(img, SegmentationResult(img.shape[:2], [inst]), inst,
                                   reps[k].model, 0.1, 1.0)
    matplotlib.pyplot.close("all")
