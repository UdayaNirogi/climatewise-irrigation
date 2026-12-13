"""Core sanity tests: water balance, ET0, decision rule, model output, data schema."""
import numpy as np
import pandas as pd
import pytest

import simulate as sim


def make_ctx(**over):
    farm = dict(soil="clay", percolation=1.5, acres=1.0, pump_lps=12.0,
                canal_on=5, canal_off=5, canal_phase=0, canal_reliability=0.9,
                canal_flow_mm=30.0, duration=135)
    ctx = dict(i=50, dat=60, stage="tillering", season="rabi", scenario="normal",
               date=pd.Timestamp("2027-02-15"), true_storage=-60.0,
               target=30, trigger=-45, fc24=0.0, fc48=0.0, et0=5.0, tmean=28.0,
               canal_exp_today=False, canal_exp_tomorrow=False, canal_actual=False,
               farm=farm, days_since_pump=5, days_since_irrig=5,
               discharge_factor=1.0, pump_available=True, rain_hist=np.zeros(14))
    ctx.update(over)
    return ctx


def flat_weather(n=160, rain=0.0, start="2026-12-15"):
    dates = pd.date_range(start, periods=n, freq="D")
    return pd.DataFrame(dict(date=dates, rain=np.full(n, rain, float),
                             tmax=31.0, tmin=23.0, tmean=27.0, rh=78.0, u2=2.0,
                             rad=19.0, et0=5.0, fc24=0.0, fc48=0.0))


# ---------- ET0 plausibility ----------

def test_et0_typical_coastal_day():
    et0 = sim.et0_fao56(tmax=32, tmin=24, rh_mean=78, u2=2.0, rs=20, doy=60)
    assert 3.0 < et0 < 7.5


def test_et0_hotter_drier_is_higher():
    base = sim.et0_fao56(32, 24, 78, 2.0, 20, 60)
    hot_dry = sim.et0_fao56(38, 26, 45, 3.0, 24, 60)
    assert hot_dry > base


def test_et0_never_negative_or_absurd():
    for tmax in (26, 32, 40):
        et0 = sim.et0_fao56(tmax, tmax - 8, 90, 0.5, 8, 200)
        assert 0.5 <= et0 < 10


# ---------- water balance ----------

def test_mass_conservation_and_bounds():
    rng = np.random.default_rng(3)
    farm = sim.make_farm(rng, "kharif", "normal")
    weather = sim.generate_weather(rng, "2026-06-05", farm["duration"] + 10, "normal")
    df = sim.run_season(weather, farm, "kharif", "normal", sim.smart_policy, rng)
    delta = df.storage_end - df.storage_start
    flux = df.rain + df.canal_mm + df.pumped_mm - df.etc_mm - df.perc_mm - df.runoff_mm
    assert np.allclose(delta, flux, atol=1e-6)
    assert (df.storage_end <= sim.BUND_MM + 1e-9).all()      # bund cap
    assert df.pump_minutes.between(0, 600).all()              # daily cap
    assert (df.canal_mm >= 0).all() and (df.runoff_mm >= 0).all()


def test_no_rain_no_canal_field_dries_and_pumps():
    rng = np.random.default_rng(0)
    farm = dict(soil="clay_loam", percolation=2.5, acres=1.0, pump_lps=12.0,
                canal_on=0, canal_off=999, canal_phase=0, canal_reliability=0.0,
                canal_flow_mm=30.0, duration=135)
    df = sim.run_season(flat_weather(), farm, "rabi", "normal", sim.smart_policy, rng)
    assert df.pump_minutes.sum() > 0                          # must irrigate
    assert df.canal_mm.sum() == 0
    # smart rule keeps stress rare even with zero rain/canal
    assert df.stress.sum() <= 3


def test_habit_uses_more_water_than_smart():
    rng = np.random.default_rng(11)
    totals = {"habit": 0.0, "smart": 0.0}
    for _ in range(12):
        farm = sim.make_farm(rng, "rabi", "normal")
        weather = sim.generate_weather(rng, "2026-12-05", farm["duration"] + 10, "normal")
        for name, pol in (("habit", sim.habit_policy), ("smart", sim.smart_policy)):
            df = sim.run_season(weather, farm, "rabi", "normal", pol,
                                np.random.default_rng(99))
            totals[name] += df.pumped_mm.sum()
    assert totals["smart"] < totals["habit"]


# ---------- decision rule ----------

def test_skip_when_ponding_sufficient():
    assert sim.smart_policy(make_ctx(true_storage=40)) == 0.0


def test_pump_when_ponding_low_no_relief():
    minutes = sim.smart_policy(make_ctx(true_storage=-60))
    assert minutes > 0


def test_skip_when_rain_forecast_covers_deficit():
    # tillering, deficit to target = 90mm, forecast covers it
    ctx = make_ctx(true_storage=-60, fc24=70, fc48=40)
    assert sim.smart_policy(ctx) == 0.0


def test_skip_when_canal_expected_and_not_critical():
    ctx = make_ctx(true_storage=-50, canal_exp_tomorrow=True)
    assert sim.smart_policy(ctx) == 0.0


def test_flowering_protection_never_defers_when_critical():
    # flowering, storage below 5mm: pump even with big rain forecast + canal expected
    ctx = make_ctx(stage="flowering", true_storage=0, target=50, trigger=20,
                   fc24=80, fc48=80, canal_exp_today=True, canal_exp_tomorrow=True)
    assert sim.smart_policy(ctx) > 0


def test_maturity_never_pumps():
    ctx = make_ctx(stage="maturity", true_storage=-80, target=0, trigger=-999)
    assert sim.smart_policy(ctx) == 0.0
    assert sim.habit_policy(ctx) == 0.0


def test_pump_minutes_conversion():
    farm = dict(acres=1.0, pump_lps=10.0)
    # 10mm over 1 acre = 40.47 m3; 10 L/s = 0.6 m3/min -> 67.4 min
    assert sim.pump_minutes_for(10, farm) == pytest.approx(67.4, abs=0.5)
    assert sim.pump_minutes_for(0, farm) == 0.0
    assert sim.pump_minutes_for(-5, farm) == 0.0


# ---------- model output sanity (stub models through the real policy wrapper) ----------

class StubClf:
    def __init__(self, val): self.val = val
    def predict(self, X): return np.array([self.val])


class StubReg:
    def __init__(self, val): self.val = val
    def predict(self, X): return np.array([self.val])


def test_ml_policy_skip_logic_and_nonnegative():
    import train_model as tm
    ctx = make_ctx()
    assert tm.ml_policy_factory(StubReg(120), StubClf(0))(ctx) == 0.0     # clf says skip
    assert tm.ml_policy_factory(StubReg(120), StubClf(1))(ctx) == 120.0   # clf says pump
    assert tm.ml_policy_factory(StubReg(-50), StubClf(1))(ctx) == 0.0     # clipped at 0
    assert tm.ml_policy_factory(StubReg(5000), StubClf(1))(ctx) == 600.0  # capped
    ctx_mat = make_ctx(stage="maturity")
    assert tm.ml_policy_factory(StubReg(120), StubClf(1))(ctx_mat) == 0.0


# ---------- data schema ----------

def test_dataset_schema_and_split_disjoint():
    df = sim.generate_dataset(40, seed=5)
    required = {"farm_id", "dat", "stage", "season", "scenario", "rain", "fc24",
                "fc48", "et0", "storage_start", "pump_minutes", "advised_minutes",
                "canal_mm", "stress", "acres", "pump_lps"}
    assert required.issubset(df.columns)
    assert df.pump_minutes.notna().all()
    assert set(df.season.unique()) <= {"kharif", "rabi"}
    farms = np.array(sorted(df.farm_id.unique()))
    rng = np.random.default_rng(7); rng.shuffle(farms)
    test_farms = set(farms[:10].tolist())
    train_farms = set(farms[10:].tolist())
    assert test_farms.isdisjoint(train_farms)


def test_farmer_message_languages_and_content():
    en, te = sim.farmer_message(make_ctx(), 50)
    assert "50" in en and "50" in te
    en, te = sim.farmer_message(make_ctx(fc24=30), 0)
    assert "Skip" in en and "వేయకండి" in te
