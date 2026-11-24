"""Tests for the frozen cost score and deployment bar (evaluation/costs.py)."""
import json

import numpy as np
import pytest

from evaluation.costs import (CONFIG_PATH, Bar, Cell, Weights, bar_operating_point,
                              bayes_alarm_threshold, bootstrap_bar, cell_outcomes, cost_report,
                              cost_saving, deployment_verdict, expected_cost, load_config,
                              no_monitor_cost, rates, sensitivity_table)


def test_config_matches_plan():
    cfg = load_config()
    assert cfg["weights"] == Weights(10.0, 1.0, 0.2)          # plan section 8: 10 : 1 : 0.2
    assert cfg["reference_failure_rates"] == [0.05, 0.10, 0.20]
    assert cfg["primary_operating_points"]["real_arm"] == {"time_s": 5, "false_alarm_rate": 0.10}
    assert cfg["primary_operating_points"]["simulation_can"] == {"time_s": 2.25, "false_alarm_rate": 0.05}
    assert cfg["bar"] == Bar(12, 6)
    assert cfg["bootstrap"]["resamples"] == 1000


def test_weights_match_time_derivation():
    """The 10 : 1 ratio is the time a miss costs over the time a false alarm costs (to within 10%)."""
    c = load_config()["cell"]
    ratio = (c.reset_seconds + c.missed_failure_watch_seconds) / c.false_alarm_seconds
    assert ratio == pytest.approx(10, rel=0.1)


def test_rates_counts():
    y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    a = [1, 1, 0, 0, 1, 0, 0, 0, 0, 0]
    t = [1, 0, 0, 0, 1, 1, 0, 0, 0, 0]
    r = rates(y, a, t)
    assert (r["caught"], r["missed"], r["false_alarms"], r["correct_passes"]) == (2, 2, 1, 5)
    assert r["tpr"] == 0.5 and r["fpr"] == pytest.approx(1 / 6)
    assert r["track_rate_fail"] == 0.25 and r["track_rate_success"] == pytest.approx(2 / 6)


def test_rates_rejects_bad_input():
    with pytest.raises(ValueError):
        rates([1, 0, 2], [1, 0, 0])
    with pytest.raises(ValueError):
        rates([1, 1], [1, 0])           # no successes
    with pytest.raises(ValueError):
        rates([1, 0], [1, 0, 0])


def test_cost_extremes():
    w = Weights()
    assert no_monitor_cost(0.05, w) == pytest.approx(0.5)
    assert expected_cost(1.0, 0.0, 0.05, w) == 0.0                      # perfect monitor
    assert expected_cost(1.0, 1.0, 0.05, w) == pytest.approx(0.95)       # alarm on everything
    assert cost_saving(0.0, 0.0, 0.05, w) == 0.0
    assert cost_saving(1.0, 0.0, 0.05, w) == 1.0


def test_cost_hand_computed():
    # 5% failures, 60% caught, 10% false alarms, tracking on 50% of failures and 20% of successes
    c = expected_cost(0.6, 0.1, 0.05, Weights(), 0.5, 0.2)
    assert c == pytest.approx(10 * 0.05 * 0.4 + 0.95 * 0.1 + 0.2 * (0.05 * 0.5 + 0.95 * 0.2))


def test_cost_report_uses_reweighting():
    y = np.r_[np.ones(75), np.zeros(25)].astype(int)       # 75% failures, like the real arm
    a = np.r_[np.ones(60), np.zeros(15), np.ones(5), np.zeros(20)].astype(int)
    rep = cost_report(y, a)
    assert [r["failure_rate"] for r in rep] == [0.05, 0.10, 0.20]
    assert rep[0]["cost_per_attempt"] == pytest.approx(expected_cost(0.8, 0.2, 0.05))


def test_bayes_threshold():
    assert bayes_alarm_threshold(Weights()) == pytest.approx(1 / 11)


def test_sensitivity_grid_shape():
    rows = sensitivity_table(0.6, 0.1, 0.05, [5, 10, 20], [0.1, 0.2])
    assert len(rows) == 6
    assert rows[0]["missed_failure"] == 5 and rows[-1]["tracking_request"] == 0.2


def test_cell_outcomes_reference():
    o = cell_outcomes(tpr=0.5, fpr=0.02, cell=Cell())
    assert o["failures_per_shift"] == pytest.approx(120)
    assert o["resets_prevented_per_shift"] == pytest.approx(60)
    assert o["false_alarms_per_hour"] == pytest.approx(5.7)
    assert o["net_minutes_per_shift"] == pytest.approx((60 * 109 - 5.7 * 8 * 11) / 60)


def test_bar_operating_point_reference():
    op = bar_operating_point(Cell(), Bar())
    assert op["max_false_alarm_rate"] == pytest.approx(6 / 285)
    assert op["min_detection_rate"] == pytest.approx(0.10)
    assert op["reachable"]
    # a monitor exactly on the bar passes
    o = cell_outcomes(op["min_detection_rate"], op["max_false_alarm_rate"])
    assert deployment_verdict(o["resets_prevented_per_shift"], o["false_alarms_per_hour"]) != "fail"


def test_bar_scales_with_saved_share():
    assert bar_operating_point(saved_share=0.5)["min_detection_rate"] == pytest.approx(0.2)


def test_verdicts():
    b = Bar(12, 6)
    assert deployment_verdict(11.9, 1, b) == "fail"
    assert deployment_verdict(30, 6.1, b) == "fail"
    assert deployment_verdict(30, 4, b) == "pass, not conclusive"
    assert deployment_verdict(30, 4, b, (20, 40), (2, 5.5)) == "clear pass"
    assert deployment_verdict(30, 4, b, (10, 40), (2, 5.5)) == "pass, not conclusive"
    assert deployment_verdict(30, 4, b, (20, 40), (2, 7)) == "pass, not conclusive"


def test_bootstrap_bar_reproducible_and_brackets_point():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.7).astype(int)
    a = np.where(y == 1, rng.random(400) < 0.5, rng.random(400) < 0.01).astype(int)
    r1 = bootstrap_bar(y, a, resamples=300)
    r2 = bootstrap_bar(y, a, resamples=300)
    assert r1 == r2
    assert r1["resets_ci"][0] <= r1["resets_prevented_per_shift"] <= r1["resets_ci"][1]
    assert r1["false_alarms_ci"][0] <= r1["false_alarms_per_hour"] <= r1["false_alarms_ci"][1]
    assert r1["verdict"] in {"clear pass", "pass, not conclusive", "fail"}


def test_config_file_is_valid_json_with_freeze_date():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["frozen_on"] == "2026-11-24"
