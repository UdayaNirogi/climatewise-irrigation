"""Test harness: physics sanity, decision rules, extreme scenarios,
data schema, model output sanity. Run: .venv/bin/python -m pytest tests/ -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from advisory import advise
from simulate import Farm, SEASON_DAYS, et0_fao56, generate_dataset, kc_at

rng = np.random.default_rng(1)


# ---------- ET0 / Kc plausibility ----------
def test_et0_plausible_telangana():
    # hot dry May day vs humid monsoon July day
    may = et0_fao56(tmax=38, tmin=26, rh=45, wind_kmh=9, rad=22, doy=140)
    jul = et0_fao56(tmax=31, tmin=25, rh=80, wind_kmh=12, rad=15, doy=200)
    assert 4.0 < may < 9.0
    assert 2.0 < jul < 6.0
    assert may > jul


def test_kc_curve():
    assert kc_at(0)[0] == pytest.approx(0.60)
    assert kc_at(90)[0] == pytest.approx(1.05)   # mid-season
    assert kc_at(139)[0] == pytest.approx(0.90, abs=0.02)


# ---------- water balance sanity ----------
def test_depletion_bounds_and_mass_balance():
    farm = Farm(np.random.default_rng(3))
    for das in range(SEASON_DAYS):
        taw, raw = farm.taw_raw(das)
        stress, perc = farm.step(das, irr_mm=0.0)
        assert -1e-9 <= farm.dr <= taw + 1e-9
        assert perc >= 0


def test_irrigation_reduces_depletion():
    farm = Farm(np.random.default_rng(4))
    farm.weather["rain"][:] = 0
    for das in range(30):
        farm.step(das, 0.0)
    dr_before = farm.dr
    assert dr_before > 10
    farm.step(30, irr_mm=dr_before)   # refill exactly
    kc, _ = kc_at(30)
    assert farm.dr == pytest.approx(kc * farm.weather["et0"][30], abs=0.6)


def test_excess_water_percolates_not_negative():
    farm = Farm(np.random.default_rng(5))
    farm.dr = 2.0
    stress, perc = farm.step(50, irr_mm=200.0)
    assert farm.dr == 0.0 and perc > 100


# ---------- decision rule ----------
def test_oracle_skips_when_wet():
    farm = Farm(np.random.default_rng(6))
    farm.dr = 1.0
    assert farm.oracle_minutes(80, fc48=0) == 0.0


def test_oracle_irrigates_when_dry_no_rain():
    farm = Farm(np.random.default_rng(6))
    taw, raw = farm.taw_raw(80)
    farm.dr = raw + 5
    assert farm.oracle_minutes(80, fc48=0) > 0


def test_oracle_defers_when_rain_coming():
    farm = Farm(np.random.default_rng(6))
    taw, raw = farm.taw_raw(80)
    farm.dr = raw + 2
    assert farm.oracle_minutes(80, fc48=100) == 0.0


def test_minutes_conversion():
    farm = Farm(np.random.default_rng(6))
    taw, raw = farm.taw_raw(80)
    farm.dr = 30.0
    if farm.dr < raw:
        farm.dr = raw + 1
    m = farm.oracle_minutes(80, fc48=0)
    expected = min(farm.dr * farm.area_m2 / farm.pump_lpm(80), 720)
    assert m == pytest.approx(expected, rel=1e-6)


# ---------- extreme scenarios ----------
def test_flood_skip_and_drainage_warning():
    a = advise(120, fc_rain_48h=80, rain_3d=140)
    assert a["action"] == "flood_skip" and a["minutes"] == 0
    assert "drainage" in a["message_en"].lower()


def test_severe_drought_survival_irrigation():
    a = advise(20, fc_rain_48h=0, rain_3d=0, dr=60, raw=25)
    assert a["action"] == "drought_survival" and a["minutes"] >= 60


def test_power_outage_no_irrigation_and_recovery():
    farm = Farm(np.random.default_rng(8), weak_monsoon=True)
    farm.weather["rain"][:] = 0
    stress_days = 0
    for das in range(60, 72):            # 12-day outage, mid-season
        a = advise(180, power_available=False, outage_days=das - 59)
        assert a["minutes"] == 0 and a["action"] == "power_outage"
        stress, _ = farm.step(das, 0.0)
        stress_days += int(stress)
    assert stress_days > 0               # stress accumulates, tracked
    rec = advise(500, power_available=True, outage_days=12)
    assert rec["action"] == "recovery" and 0 < rec["minutes"] <= 360


def test_skip_logic_and_nonnegative():
    assert advise(5, fc_rain_48h=20)["action"] == "skip_rain"
    assert advise(-50)["minutes"] == 0
    assert advise(5000)["minutes"] <= 720


# ---------- data schema ----------
def test_dataset_schema_and_labels():
    df = generate_dataset(20, seed=11)
    for col in ["farm_id", "das", "label_minutes", "dr_hidden",
                "fc_rain_48h", "soil", "pump_lpm", "area_acre"]:
        assert col in df.columns
    assert len(df) == 20 * SEASON_DAYS
    assert (df.label_minutes >= 0).all() and (df.label_minutes <= 720).all()
    assert df.dr_hidden.notna().all()
    assert set(df.weak_monsoon.unique()) == {0, 1}
