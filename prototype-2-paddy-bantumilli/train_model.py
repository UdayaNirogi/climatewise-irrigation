"""
Train ML model to predict daily pump minutes for paddy at Bantumilli from
features a real product could know (NO true ponding depth), then evaluate
closed-loop outcomes: habit (continuous flooding) vs smart rule vs
AWD-with-perfect-foresight (upper bound) vs ML advice.

Run directly:  .venv/bin/python train_model.py
Or everything: .venv/bin/python run_all.py   (data + train + audit + tests + report)

Outputs: results.json, data/train.csv.gz, data/test.csv.gz, data/sample_1000.csv,
model_A.pkl / model_B.pkl (joblib, for the audit-log demo serving path).
"""

import os as _os
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")  # avoid thread thrashing on small VMs
import json
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score

import simulate as sim

MODEL_VERSION = "paddy-bantumilli-v1"
DATA_SEED = 42
STAGE_CODE = {s: i for i, s in enumerate(sim.STAGES)}
FEATURES = ["dat", "stage_code", "season_code", "month", "rain3", "rain7", "rain14",
            "fc24", "fc48", "et0", "tmean", "days_since_pump", "days_since_irrig",
            "canal_exp_today", "canal_exp_tomorrow", "acres", "pump_lps", "percolation"]
FEATURES_B = FEATURES + ["reported_storage"]  # + noisy farmer-reported water depth
TEST_FARMS = set()


def featurize_row(r):
    return [r["dat"], STAGE_CODE[r["stage"]], 0 if r["season"] == "kharif" else 1,
            r["month"], r["rain3"], r["rain7"], r["rain14"], r["fc24"], r["fc48"],
            r["et0"], r["tmean"], min(r["days_since_pump"], 30),
            min(r["days_since_irrig"], 30), r["canal_exp_today"],
            r["canal_exp_tomorrow"], r["acres"], r["pump_lps"], r["percolation"]]


def featurize_df(df, extra_col=None):
    """Vectorized equivalent of featurize_row for a dataframe."""
    cols = [
        df["dat"].values,
        df["stage"].map(STAGE_CODE).values,
        (df["season"] == "rabi").astype(int).values,
        df["month"].values,
        df["rain3"].values, df["rain7"].values, df["rain14"].values,
        df["fc24"].values, df["fc48"].values, df["et0"].values, df["tmean"].values,
        np.minimum(df["days_since_pump"].values, 30),
        np.minimum(df["days_since_irrig"].values, 30),
        df["canal_exp_today"].values, df["canal_exp_tomorrow"].values,
        df["acres"].values, df["pump_lps"].values, df["percolation"].values,
    ]
    if extra_col:
        cols.append(df[extra_col].values)
    return np.column_stack(cols).astype(float)


def add_features(df, rng):
    df = df.copy()
    df["month"] = pd.to_datetime(df["date"]).dt.month
    g = df.groupby("farm_id")["rain"]
    for k in (3, 7, 14):
        df[f"rain{k}"] = g.transform(
            lambda s: s.shift(1).rolling(k, min_periods=1).sum()).fillna(0)
    # farmer-reported storage: eyeball/AWD-tube reading, noise sd 15mm, rounded to 10mm
    df["reported_storage"] = np.round(
        (df["storage_start"] + rng.normal(0, 15, len(df))) / 10) * 10
    return df


def generate(n_seasons=2000, seed=DATA_SEED):
    """Labelled dataframe under smart policy + season specs for re-simulation."""
    rng = np.random.default_rng(seed)
    frames, specs = [], []
    for s in range(n_seasons):
        season = "kharif" if s % 2 == 0 else "rabi"
        scenario = "weak_monsoon" if rng.random() < 0.35 else "normal"
        farm = sim.make_farm(rng, season, scenario)
        base = "2026-06-15" if season == "kharif" else "2026-12-15"
        transplant = pd.Timestamp(base) + pd.Timedelta(days=int(rng.integers(0, 35)))
        weather = sim.generate_weather(rng, transplant - pd.Timedelta(days=10),
                                       farm["duration"] + 10, scenario)
        df = sim.run_season(weather, farm, season, scenario, sim.smart_policy, rng)
        df["farm_id"] = s
        frames.append(df)
        specs.append(dict(farm_id=s, weather=weather, farm=farm,
                          season=season, scenario=scenario))
    return pd.concat(frames, ignore_index=True), specs


def train_eval(df, extra_col=None):
    X = featurize_df(df, extra_col)
    y = df["pump_minutes"].values
    is_test = df["farm_id"].isin(TEST_FARMS).values
    Xtr, Xte, ytr, yte = X[~is_test], X[is_test], y[~is_test], y[is_test]
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0)
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=0)
    reg.fit(Xtr, ytr)
    clf.fit(Xtr, (ytr > 0).astype(int))
    pred = np.clip(reg.predict(Xte), 0, 600)
    metrics = dict(
        mae_minutes_all=float(mean_absolute_error(yte, pred)),
        mae_minutes_pump_days=float(mean_absolute_error(yte[yte > 0], pred[yte > 0])),
        skip_accuracy=float(accuracy_score((yte > 0).astype(int), clf.predict(Xte))),
        pump_day_rate_test=float((yte > 0).mean()),
        mean_minutes_pump_day=float(yte[yte > 0].mean()),
    )
    return reg, clf, metrics


def ml_policy_factory(reg, clf, use_reported=False):
    def policy(ctx):
        if ctx["stage"] == "maturity":
            return 0.0
        hist = ctx["rain_hist"]
        r = dict(dat=ctx["dat"], stage=ctx["stage"], season=ctx["season"],
                 month=pd.Timestamp(ctx["date"]).month,
                 rain3=hist[-3:].sum(), rain7=hist[-7:].sum(), rain14=hist[-14:].sum(),
                 fc24=ctx["fc24"], fc48=ctx["fc48"], et0=ctx["et0"], tmean=ctx["tmean"],
                 days_since_pump=ctx["days_since_pump"],
                 days_since_irrig=ctx["days_since_irrig"],
                 canal_exp_today=int(ctx["canal_exp_today"]),
                 canal_exp_tomorrow=int(ctx["canal_exp_tomorrow"]),
                 acres=ctx["farm"]["acres"],
                 pump_lps=ctx["farm"]["pump_lps"] * ctx["discharge_factor"],
                 percolation=ctx["farm"]["percolation"])
        x = featurize_row(r)
        if use_reported:
            rng = np.random.default_rng(ctx["i"] * 7919 + int(ctx["farm"]["acres"] * 1000))
            x = x + [round((ctx["true_storage"] + rng.normal(0, 15)) / 10) * 10]
        x = np.array([x], dtype=float)
        if clf.predict(x)[0] == 0:
            return 0.0
        return float(np.clip(reg.predict(x)[0], 0, 600))
    return policy


def perfect_policy_factory(weather):
    rain = weather.rain.values
    def policy(ctx):
        c = dict(ctx)
        i = ctx["i"]
        c["fc24"] = rain[i + 1] if i + 1 < len(rain) else 0.0
        c["fc48"] = rain[i + 2] if i + 2 < len(rain) else 0.0
        return sim.smart_policy(c)
    return policy


def outcomes(specs, policy_factory, rng):
    rows = []
    for sp in specs:
        df = sim.run_season(sp["weather"], sp["farm"], sp["season"], sp["scenario"],
                            policy_factory(sp), rng)
        rows.append(dict(season=sp["season"], scenario=sp["scenario"],
                         pump_hours=df.pump_minutes.sum() / 60,
                         pumped_mm=df.pumped_mm.sum(), canal_mm=df.canal_mm.sum(),
                         rain_mm=df.rain.sum(), stress_days=int(df.stress.sum()),
                         runoff_mm=df.runoff_mm.sum()))
    return pd.DataFrame(rows)


def save_data(df):
    """Save ALL synthetic data: train, test (incl. hidden true ponding state
    columns storage_start/storage_end), and a 1000-row sample. Gzipped CSV."""
    os.makedirs("data", exist_ok=True)
    train = df[~df.farm_id.isin(TEST_FARMS)]
    test = df[df.farm_id.isin(TEST_FARMS)]
    train.to_csv("data/train.csv.gz", index=False, compression="gzip")
    test.to_csv("data/test.csv.gz", index=False, compression="gzip")
    df.sample(1000, random_state=0).to_csv("data/sample_1000.csv", index=False)
    info = {}
    for name, part, path in (("train", train, "data/train.csv.gz"),
                             ("test", test, "data/test.csv.gz"),
                             ("sample_1000", df.head(1000), "data/sample_1000.csv")):
        info[name] = dict(rows=int(len(part)), farms=int(part.farm_id.nunique()),
                          file=path, size_bytes=int(os.path.getsize(path)))
    return info


def sample_messages(specs):
    """Truthful EN/Telugu messages from simulated days across situations."""
    rng = np.random.default_rng(5)
    msgs = []
    wanted = []
    for season, scenario in (("rabi", "weak_monsoon"), ("kharif", "normal")):
        sp = next(s for s in specs if s["season"] == season and s["scenario"] == scenario)
        sdf = sim.run_season(sp["weather"], sp["farm"], season, scenario,
                             sim.smart_policy, np.random.default_rng(5))
        wanted.append(sdf)
    sdf = pd.concat(wanted, ignore_index=True)
    picks = pd.concat([
        sdf[(sdf.pump_minutes > 0) & (sdf.dat >= 0)].head(3),
        sdf[(sdf.pump_minutes == 0) & (sdf.fc24 > 8) & (sdf.dat > 10)].head(2),
        sdf[(sdf.pump_minutes == 0) & (sdf.canal_mm > 5)].head(2),
        sdf[(sdf.pump_minutes == 0) & (sdf.storage_start > 60)].head(1),
    ]).drop_duplicates(subset=["date", "dat", "stage"])
    for _, r in picks.iterrows():
        sp_ = sim.STAGES[r.stage]
        ctx = dict(true_storage=r.storage_start, fc24=r.fc24, fc48=r.fc48,
                   stage=r.stage, trigger=sp_["trigger"], target=sp_["target"],
                   canal_exp_today=bool(r.canal_exp_today),
                   canal_exp_tomorrow=bool(r.canal_exp_tomorrow),
                   pump_available=True)
        en, te = sim.farmer_message(ctx, r.pump_minutes)
        msgs.append(dict(season=r.season, scenario=r.scenario, dat=int(r.dat),
                         stage=r.stage, storage_mm=round(float(r.storage_start)),
                         fc24_mm=round(float(r.fc24)), pump_minutes=round(float(r.pump_minutes)),
                         message_en=en, message_te=te))
    return msgs


def main(n_seasons=2000, n_test_farms=500, n_closed_loop_farms=120):
    global TEST_FARMS
    rng = np.random.default_rng(7)
    print(f"Generating {n_seasons} synthetic farm-seasons (seed {DATA_SEED})...")
    df, specs = generate(n_seasons)
    df = add_features(df, rng)
    farm_ids = np.array(sorted(df.farm_id.unique()))
    rng.shuffle(farm_ids)
    TEST_FARMS = set(farm_ids[:n_test_farms].tolist())
    print(f"Rows: {len(df):,}  train farms: {n_seasons - n_test_farms}  test farms: {n_test_farms}")

    data_info = save_data(df)
    print("Saved data:", json.dumps(data_info))

    print("\n--- Model A: realistic features, no water-depth report ---")
    regA, clfA, mA = train_eval(df)
    print(json.dumps(mA, indent=2))
    print("\n--- Model B: + noisy farmer-reported water depth ---")
    regB, clfB, mB = train_eval(df, extra_col="reported_storage")
    print(json.dumps(mB, indent=2))
    joblib.dump(dict(reg=regA, clf=clfA, features=FEATURES, version=MODEL_VERSION,
                     seed=DATA_SEED), "model_A.pkl")
    joblib.dump(dict(reg=regB, clf=clfB, features=FEATURES_B, version=MODEL_VERSION,
                     seed=DATA_SEED), "model_B.pkl")

    test_df = df[df.farm_id.isin(TEST_FARMS)].copy()
    test_df["pred"] = np.clip(regA.predict(featurize_df(test_df)), 0, 600)
    mae_by = test_df.groupby(["season", "scenario"]).apply(
        lambda d: pd.Series(dict(mae=np.abs(d.pump_minutes - d.pred).mean(),
                                 pump_day_rate=(d.pump_minutes > 0).mean())),
        include_groups=False).round(2)
    print("\nModel A MAE (minutes, all days) by season/scenario:")
    print(mae_by.to_string())

    # closed-loop outcomes on a subset of test farms (single-row ML inference cost)
    test_specs = [s for s in specs if s["farm_id"] in TEST_FARMS][:n_closed_loop_farms]
    policies = {
        "habit_continuous_flood": lambda sp: sim.habit_policy,
        "smart_rule": lambda sp: sim.smart_policy,
        "awd_perfect_foresight": lambda sp: perfect_policy_factory(sp["weather"]),
        "ml_advice_A": lambda sp: ml_policy_factory(regA, clfA, use_reported=False),
        "ml_advice_B_reported_depth": lambda sp: ml_policy_factory(regB, clfB, use_reported=True),
    }
    print(f"\n--- Closed-loop outcomes per season ({len(test_specs)} test farms, means) ---")
    summary, raw = {}, {}
    for name, factory in policies.items():
        out = outcomes(test_specs, factory, np.random.default_rng(123))
        raw[name] = out
        summary[name] = out.groupby(["season", "scenario"]).mean(numeric_only=True).round(1)
        print(f"\n{name}:\n{summary[name].to_string()}")

    print("\n--- Savings vs habit (per season) ---")
    savings = {}
    for season in ("kharif", "rabi"):
        h = raw["habit_continuous_flood"].query("season==@season")
        s_ = raw["smart_rule"].query("season==@season")
        m_ = raw["ml_advice_A"].query("season==@season")
        savings[season] = dict(
            habit_pump_hours=float(h.pump_hours.mean()),
            smart_pump_hours=float(s_.pump_hours.mean()),
            ml_pump_hours=float(m_.pump_hours.mean()),
            smart_saving_pct=float(100 * (1 - s_.pump_hours.mean() / h.pump_hours.mean())),
            ml_saving_pct=float(100 * (1 - m_.pump_hours.mean() / h.pump_hours.mean())),
            habit_stress_days=float(h.stress_days.mean()),
            ml_stress_days=float(m_.stress_days.mean()))
        print(f"{season}: habit {savings[season]['habit_pump_hours']:.1f} pump-h, "
              f"smart {savings[season]['smart_pump_hours']:.1f} "
              f"({savings[season]['smart_saving_pct']:.0f}% less), "
              f"ML {savings[season]['ml_pump_hours']:.1f} "
              f"({savings[season]['ml_saving_pct']:.0f}% less); stress days "
              f"habit {savings[season]['habit_stress_days']:.1f} vs ML "
              f"{savings[season]['ml_stress_days']:.1f}")

    msgs = sample_messages([s for s in specs if s["farm_id"] in TEST_FARMS])
    print("\n--- Sample farmer messages ---")
    for m in msgs:
        print(f"[{m['season']}/{m['scenario']} DAT{m['dat']} {m['stage']}] {m['message_en']}")
        print(f"    {m['message_te']}")

    results = dict(model_version=MODEL_VERSION, data_seed=DATA_SEED,
                   n_seasons=n_seasons, n_test_farms=n_test_farms,
                   n_closed_loop_farms=len(test_specs),
                   data=data_info, model_A=mA, model_B=mB,
                   mae_by_season_scenario=mae_by.reset_index().to_dict("records"),
                   outcomes={k: v.reset_index().to_dict("records")
                             for k, v in summary.items()},
                   savings_vs_habit=savings, sample_messages=msgs)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("\nWrote results.json, data/train.csv.gz, data/test.csv.gz, "
          "data/sample_1000.csv, model_A.pkl, model_B.pkl")
    return results


if __name__ == "__main__":
    main()
