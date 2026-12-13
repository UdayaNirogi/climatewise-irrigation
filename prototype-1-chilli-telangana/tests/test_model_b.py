"""Model B tests: farmer feel-test report simulation, feature handling,
missing-report fallback to Model A, output sanity, audit logging.
Run: .venv/bin/python -m pytest tests/ -q"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import audit
from farmer_report import (NOISE_LEVELS, REPORT_LABELS, add_report_column,
                           simulate_report, true_category)
from simulate import generate_dataset
from train_model import FEATURES_A, FEATURES_B


# ---------- report simulation ----------
def test_true_category_thresholds():
    raw = 30.0
    assert true_category(5, raw) == 2     # Dr/RAW 0.17 -> wet
    assert true_category(20, raw) == 1    # 0.67 -> moist
    assert true_category(30, raw) == 0    # 1.0 = oracle trigger -> dry
    assert true_category(60, raw) == 0
    assert set(REPORT_LABELS) == {0, 1, 2}


def test_report_is_noisy_but_informative():
    rng = np.random.default_rng(0)
    daily_sd, _ = NOISE_LEVELS["main"]
    # clearly wet soil should mostly report wet; clearly dry mostly dry
    wet = [simulate_report(3, 30, 0.0, rng, daily_sd) for _ in range(500)]
    dry = [simulate_report(60, 30, 0.0, rng, daily_sd) for _ in range(500)]
    assert np.mean(np.array(wet) == 2) > 0.8
    assert np.mean(np.array(dry) == 0) > 0.8
    # at the boundary, reports must be genuinely uncertain (not a leak)
    edge = [simulate_report(30, 30, 0.0, rng, daily_sd) for _ in range(1000)]
    assert 0.3 < np.mean(np.array(edge) == 0) < 0.7


def test_farmer_bias_shifts_reports():
    rng = np.random.default_rng(1)
    daily_sd, _ = NOISE_LEVELS["main"]
    # positive bias = farmer perceives soil drier than it is
    biased = [simulate_report(15, 30, 0.6, rng, daily_sd) for _ in range(1000)]
    unbiased = [simulate_report(15, 30, 0.0, rng, daily_sd) for _ in range(1000)]
    assert np.mean(biased) < np.mean(unbiased)


def test_higher_noise_more_misclassification():
    df = generate_dataset(30, seed=11)
    truth = true_category(df.dr_hidden.values, df.raw.values)
    rates = {}
    for level in ("low", "main", "high"):
        rep = add_report_column(df, level=level)["farmer_report"].values
        rates[level] = float((rep != truth).mean())
    assert rates["low"] < rates["main"] < rates["high"]
    assert rates["main"] < 0.45  # informative, not random


def test_report_column_deterministic_and_valid():
    df = generate_dataset(10, seed=11)
    a = add_report_column(df)["farmer_report"]
    b = add_report_column(df)["farmer_report"]
    assert a.equals(b)
    assert set(a.unique()) <= {0, 1, 2}
    # report must correlate with hidden depletion (dry when Dr high)
    assert np.corrcoef(a, df.dr_hidden)[0, 1] < -0.3


def test_feature_lists():
    assert FEATURES_B == FEATURES_A + ["farmer_report"]
    assert "dr_hidden" not in FEATURES_B  # hidden state never a feature


# ---------- serving: fallback + sanity + audit ----------
class _StubClf:
    def predict_proba(self, x):
        return np.array([[0.1, 0.9]])


class _StubReg:
    def __init__(self, depth):
        self.depth = depth

    def predict(self, x):
        return np.array([self.depth])


def _features(**over):
    f = dict(das=80, stage=2, kc=1.05, et0=4.5, tmax=33, rh=55,
             rain_today=0, rain_3d=0, rain_7d=2, rain_14d=5,
             fc_rain_24h=0, fc_rain_48h=1, taw=90, raw=27,
             area_acre=1.0, pump_lpm=500, days_since_irr=6,
             cum_irr_mm=120, soil="red_sandy_loam")
    f.update(over)
    return f


@pytest.fixture
def tmp_log(tmp_path, monkeypatch):
    path = str(tmp_path / "audit_log.jsonl")
    monkeypatch.setattr(audit, "LOG_PATH", path)
    return path


def test_missing_report_falls_back_to_model_a(tmp_log):
    model_a = (_StubClf(), _StubReg(30.0))
    model_b = (_StubClf(), _StubReg(10.0))  # would give different minutes
    adv_a = audit.serve_advice(model_a, _features(), FEATURES_A,
                               model_name="A")
    adv_fb = audit.serve_advice(model_b, _features(), FEATURES_B,
                                model_name="B", fallback_model=model_a,
                                fallback_feature_order=FEATURES_A)
    assert adv_fb["minutes"] == adv_a["minutes"]  # exactly Model A behaviour
    recs = [json.loads(l) for l in open(tmp_log)]
    assert recs[-1]["model_name"] == "A_fallback_no_report"
    assert recs[-1]["farmer_report"] is None


def test_model_b_with_report_logged(tmp_log):
    model_b = (_StubClf(), _StubReg(30.0))
    adv = audit.serve_advice(model_b, _features(farmer_report=0),
                             FEATURES_B, model_name="B")
    assert 0 < adv["minutes"] <= 720
    rec = json.loads(open(tmp_log).readline())
    assert rec["model_name"] == "B"
    assert rec["farmer_report"] == 0
    assert rec["output"]["model_name"] == "B"


def test_model_b_output_sanity_all_reports(tmp_log):
    model_b = (_StubClf(), _StubReg(45.0))
    for report in (0, 1, 2):
        adv = audit.serve_advice(model_b, _features(farmer_report=report),
                                 FEATURES_B, model_name="B")
        assert 0 <= adv["minutes"] <= 720
        assert adv["action"] in ("irrigate", "skip", "skip_rain")
