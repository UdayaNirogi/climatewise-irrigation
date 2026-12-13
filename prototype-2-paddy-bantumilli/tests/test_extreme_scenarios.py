"""Extreme-scenario harness: flood/cyclone, severe drought, power outage.

These are both regression tests and documented future-enhancement hooks
(see docs/PROTOTYPE-2-PADDY-BANTUMILLI.md, "Future enhancements").
"""
import numpy as np
import pandas as pd

import simulate as sim
from test_prototype import make_ctx, flat_weather


def base_farm(**over):
    farm = dict(soil="clay", percolation=1.5, acres=1.0, pump_lps=12.0,
                canal_on=5, canal_off=5, canal_phase=0, canal_reliability=0.9,
                canal_flow_mm=30.0, duration=135)
    farm.update(over)
    return farm


# ---------- (a) flood / cyclone ----------

def test_flood_cyclone_skip_and_drainage_warning():
    # 3 days of cyclone rain mid-season, kharif
    weather = flat_weather(n=160, start="2026-10-20")
    weather.loc[60:62, "rain"] = [150.0, 180.0, 120.0]
    weather.loc[59, "fc24"] = 120.0
    df = sim.run_season(weather, base_farm(), "kharif", "normal",
                        sim.smart_policy, np.random.default_rng(0))
    flood_days = df.iloc[60:64]
    assert (flood_days.pump_minutes == 0).all()          # never pump into a flood
    assert flood_days.runoff_mm.sum() > 0                # excess leaves over bund
    assert (df.storage_end <= sim.BUND_MM + 1e-9).all()  # ponding capped
    # advisory layer must warn + advise drainage
    ctx = make_ctx(true_storage=140, fc24=90, stage="grain_filling")
    flags = sim.advisory_flags(ctx)
    assert flags["flood_warning"] and flags["drainage_advice"]
    en, te = sim.farmer_message(ctx, 0)
    assert "drain" in en.lower() and "వదలండి" in te


def test_submergence_recovery_no_pumping_until_below_trigger():
    weather = flat_weather(n=160, start="2026-10-20")
    weather.loc[50:54, "rain"] = 100.0
    df = sim.run_season(weather, base_farm(), "kharif", "normal",
                        sim.smart_policy, np.random.default_rng(0))
    after = df.iloc[50:70]
    # while storage stays above trigger, advice stays skip
    high = after[after.storage_start >= 20]
    assert (high.pump_minutes == 0).all()


# ---------- (b) severe drought: canal failure + no rain ----------

def test_severe_drought_survival_irrigation_within_capacity():
    # rabi, zero rain, canal never delivers
    farm = base_farm(canal_reliability=0.0)
    df = sim.run_season(flat_weather(), farm, "rabi", "weak_monsoon",
                        sim.smart_policy, np.random.default_rng(0))
    assert df.canal_mm.sum() == 0
    assert df.pump_minutes.sum() > 0                     # survival pumping happens
    assert df.pump_minutes.max() <= 600                  # within daily capacity
    # flowering mostly protected; a few stress days remain because the rule
    # defers pumping when canal water is *scheduled* but here it never arrives
    # (canal-failure risk — see README honest limits)
    sensitive = df[df.stage.isin(["panicle_init", "flowering"])]
    assert sensitive.stress.sum() <= 5
    # drought alert fires when storage critical with no relief expected
    ctx = make_ctx(true_storage=-95, fc24=0, fc48=0)
    assert sim.advisory_flags(ctx)["drought_alert"]
    en, te = sim.farmer_message(ctx, 90)
    assert "critically low" in en and "90" in te


def test_drought_pumping_beats_no_pump_counterfactual():
    farm = base_farm(canal_reliability=0.0)
    weather = flat_weather()
    smart = sim.run_season(weather, farm, "rabi", "weak_monsoon",
                           sim.smart_policy, np.random.default_rng(0))
    never = sim.run_season(weather, farm, "rabi", "weak_monsoon",
                           lambda ctx: 0.0, np.random.default_rng(0))
    assert smart.stress.sum() < never.stress.sum()


# ---------- (c) power outage 10-15 days ----------

def test_power_outage_graceful_and_recovery_advice():
    farm = base_farm(canal_reliability=0.0)   # pump is the only supply
    weather = flat_weather()
    outage = set(range(80, 95))               # 15 days, around panicle/flowering
    df = sim.run_season(weather, farm, "rabi", "normal", sim.smart_policy,
                        np.random.default_rng(0), outage_days=outage)
    during = df.iloc[80:95]
    assert (during.pump_minutes == 0).all()          # cannot pump without power
    assert (during.pump_available == 0).all()
    assert (during.advised_minutes > 0).any()        # advice still computed/deferred
    # stress accumulates vs no-outage counterfactual
    base = sim.run_season(weather, farm, "rabi", "normal", sim.smart_policy,
                          np.random.default_rng(0))
    assert df.stress.sum() >= base.stress.sum()
    # recovery: first day power returns, advice is to pump (refill priority)
    assert df.iloc[95].advised_minutes > 0
    assert df.iloc[95].pump_minutes > 0
    # message layer explains outage + recovery
    ctx = make_ctx(stage="flowering", true_storage=-10, target=50, trigger=20,
                   pump_available=False)
    en, te = sim.farmer_message(ctx, 120)
    assert "No power" in en and "120" in te
    assert sim.advisory_flags(ctx)["pump_unavailable"]


def test_outage_at_season_edges_does_not_crash():
    farm = base_farm()
    weather = flat_weather()
    df = sim.run_season(weather, farm, "rabi", "normal", sim.smart_policy,
                        np.random.default_rng(0), outage_days=set(range(0, 15)))
    assert len(df) == len(weather)
    assert (df.iloc[:15].pump_minutes == 0).all()
