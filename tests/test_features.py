"""Leakage and format tests for the shared feature module (Checklist task 04).

The synthetic tests need no data, so they run on a clean machine. The last two use the real files and are
skipped when data/ is missing.
"""
import numpy as np
import pandas as pd
import pytest

from features import build, predictions

T = 10


def synthetic(n=6, horizon=40, channels=4, lengths=None, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, horizon, channels))
    lengths = np.full(n, horizon) if lengths is None else np.asarray(lengths)
    for i, L in enumerate(lengths):
        X[i, L:] = np.nan                                   # nothing recorded after the attempt ends
    names = [f"c{j}" for j in range(channels)]
    return build.Raw(ids=np.arange(n), X={"cheap": X}, length=lengths, channels={"cheap": names})


def corrupt_after(raw, t, value=1e9):
    X = raw.X["cheap"].copy()
    X[:, t:] = value
    return build.Raw(ids=raw.ids, X={"cheap": X}, length=raw.length, channels=raw.channels)


# ------------------------------------------------------------------ leakage: nothing after T is read
@pytest.mark.parametrize("t", [1, 5, T, 39])
def test_steps_after_t_are_never_read(t):
    raw = synthetic()
    a = build.build_features("armnetbench", "cheap", t, raw)
    b = build.build_features("armnetbench", "cheap", t, corrupt_after(raw, t))
    pd.testing.assert_frame_equal(a, b)


def test_step_t_minus_1_is_read():
    """Guards the test above: if the last step in the prefix were skipped, it would pass trivially."""
    raw = synthetic()
    a = build.build_features("armnetbench", "cheap", T, raw)
    b = build.build_features("armnetbench", "cheap", T, corrupt_after(raw, T - 1))
    assert not a.equals(b)


def test_attempts_that_ended_before_t_are_dropped():
    raw = synthetic(lengths=[40, 9, 10, 11, 3, 40])
    df = build.build_features("armnetbench", "cheap", T, raw)
    assert list(df.index) == [0, 2, 3, 5]                   # lengths 9 and 3 ended before T = 10
    assert np.isfinite(df.to_numpy()).all()


def test_no_feature_depends_on_attempt_length():
    raw = synthetic(lengths=[40, 40, 40, 40, 40, 40])
    short = build.Raw(ids=raw.ids, X=raw.X, length=np.array([40, 12, 15, 20, 30, 11]), channels=raw.channels)
    pd.testing.assert_frame_equal(build.build_features("armnetbench", "cheap", T, raw),
                                  build.build_features("armnetbench", "cheap", T, short))


def test_rows_do_not_depend_on_other_attempts():
    """Each row comes from its own attempt only, so returning lockbox rows leaks nothing."""
    raw = synthetic()
    full = build.build_features("armnetbench", "cheap", T, raw)
    one = build.Raw(ids=raw.ids[:1], X={"cheap": raw.X["cheap"][:1]}, length=raw.length[:1], channels=raw.channels)
    pd.testing.assert_frame_equal(full.iloc[:1], build.build_features("armnetbench", "cheap", T, one))


# ------------------------------------------------------------------ the summaries themselves
def test_summaries_by_hand():
    X = np.zeros((1, 4, 1))
    X[0, :, 0] = [1.0, 3.0, 2.0, 6.0]
    raw = build.Raw(ids=np.array(["a"]), X={"cheap": X}, length=np.array([4]), channels={"cheap": ["s"]})
    row = build.build_features("armnetbench", "cheap", 4, raw).loc["a"]
    assert row["s__last"] == 6 and row["s__mean"] == 3 and row["s__min"] == 1 and row["s__max"] == 6
    assert row["s__change"] == 5 and row["s__std"] == pytest.approx(np.std([1, 3, 2, 6]))
    assert list(row.index) == [f"s__{s}" for s in build.STATS]


def test_unknown_tier_and_bad_prefix_are_refused():
    raw = synthetic()
    with pytest.raises(ValueError):
        build.build_features("armnetbench", "full", T, raw)          # real arm has no full tier
    with pytest.raises(ValueError):
        build.build_features("armnetbench", "cheap", 0, raw)
    with pytest.raises(ValueError):
        build.build_features("armnetbench", "cheap", 41, raw)        # beyond the loaded horizon


def test_channel_lists_match_the_tiers():
    assert len(build.CAN_CHEAP) == 26 and len(build.CAN_FULL) == 33 and len(build.REAL_CHEAP) == 18
    assert build.CAN_FULL[:26] == build.CAN_CHEAP                     # full = cheap + object channels


# ------------------------------------------------------------------ shared prediction format
def good_predictions():
    return pd.DataFrame({"dataset": "robomimic", "id": ["demo_1", "demo_2"], "tier": "cheap", "t": 45,
                         "model": "M1_logreg", "fold": "7", "y": [1, 0], "score": [0.9, 0.1],
                         "thr_fa05": 0.5, "thr_fa10": 0.4, "thr_fa20": 0.3, "thr_bar": 0.6, "prob": [0.8, 0.2]})


def test_good_prediction_file_passes(tmp_path):
    path = predictions.write(good_predictions(), "robomimic", "M1_logreg", out_dir=tmp_path)
    assert path.name == "robomimic_M1_logreg.csv"
    assert list(predictions.read(path).columns) == predictions.REQUIRED + ["prob"]


@pytest.mark.parametrize("change", [
    lambda d: d.drop(columns="thr_bar"),
    lambda d: d.assign(y=[2, 0]),
    lambda d: d.assign(t=46),
    lambda d: d.assign(prob=[1.5, 0.2]),
    lambda d: d.assign(score=[np.nan, 0.1]),
    lambda d: d.assign(id=["demo_1", "demo_1"]),
    lambda d: d.assign(dataset="armnetbench", t=5, tier="full"),
    lambda d: d.assign(note="x"),
])
def test_bad_prediction_files_are_refused(change):
    with pytest.raises(ValueError):
        predictions.validate(change(good_predictions()))


# ------------------------------------------------------------------ the real data (skipped without data/)
@pytest.mark.parametrize("dataset, tier, t", [("robomimic", "full", 45), ("armnetbench", "cheap", 100)])
def test_real_data_ignores_everything_after_t(dataset, tier, t):
    needed = build.CAN_FILE if dataset == "robomimic" else build.REAL_DIR / "data"
    if not needed.exists():
        pytest.skip(f"{dataset} data not downloaded")
    raw = build.load_raw(dataset)
    X = raw.X[tier].copy()
    X[:, t:] = 1e9
    bad = build.Raw(ids=raw.ids, X={**raw.X, tier: X}, length=raw.length, channels=raw.channels)
    pd.testing.assert_frame_equal(build.build_features(dataset, tier, t, raw),
                                  build.build_features(dataset, tier, t, bad))


def test_real_arm_drops_exactly_the_attempts_that_ended():
    if not (build.REAL_DIR / "data").exists():
        pytest.skip("armnetbench data not downloaded")
    raw = build.load_raw("armnetbench")
    for t in (40, 80, 100, 120, 160):
        df = build.build_features("armnetbench", "cheap", t, raw)
        assert len(df) == int((raw.length >= t).sum())
        assert np.isfinite(df.to_numpy()).all()
