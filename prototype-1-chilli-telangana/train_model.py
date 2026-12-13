"""Train ML models on synthetic seasons; honest farm-level split;
closed-loop rollout vs habit baseline and physics oracle.

Two models, mirroring Prototype 2 (paddy) so they are comparable:
- Model A: product-realistic features only, no farmer input.
- Model B: Model A features + ONE extra feature, farmer_report -- a coarse
  dry/moist/wet feel-test category simulated from hidden soil depletion
  with per-farmer bias + daily noise (see farmer_report.py).
Model B is also trained at low/high report-noise levels (sensitivity).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
import warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import mean_absolute_error

from farmer_report import NOISE_LEVELS, add_report_column, farm_biases, simulate_report
from simulate import Farm, SEASON_DAYS, generate_dataset

FEATURES = ["das", "stage", "kc", "et0", "tmax", "rh", "rain_today",
            "rain_3d", "rain_7d", "rain_14d", "fc_rain_24h", "fc_rain_48h",
            "taw", "raw", "area_acre", "pump_lpm", "days_since_irr",
            "cum_irr_mm", "soil_red", "soil_black"]
FEATURES_A = FEATURES
FEATURES_B = FEATURES + ["farmer_report"]


def add_soil_dummies(df):
    df = df.copy()
    df["soil_red"] = (df.soil == "red_sandy_loam").astype(int)
    df["soil_black"] = (df.soil == "black_cotton").astype(int)
    return df


def train_two_stage(train, features):
    """Classifier (irrigate?) + depth regressor (mm) on irrigate-days.
    Depth is converted to minutes deterministically via plot area / pump
    discharge -- asking ML to learn that division from 95%-zero minute
    labels fails badly (verified in v1 run)."""
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                         random_state=0)
    clf.fit(train[features].values, (train.label_minutes > 0).astype(int))
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
                                        random_state=0)
    irr_train = train[train.label_minutes > 0]
    reg.fit(irr_train[features].values, irr_train.label_depth_mm)
    return (clf, reg)


def predict_minutes(model, X, area_m2, pump_lpm):
    clf, reg = model
    p = clf.predict_proba(X)[:, 1]
    depth = np.clip(reg.predict(X), 0, None)
    minutes = depth * area_m2 / pump_lpm
    minutes = np.where(p < 0.5, 0.0, np.clip(minutes, 0, 720))
    return np.where(minutes < 15, 0, minutes)


def evaluate(model, test, features):
    pred = predict_minutes(model, test[features].values,
                           test.area_acre.values * 4046.86,
                           test.pump_lpm.values)
    irr = test.label_minutes.values > 0
    return dict(
        mae=float(mean_absolute_error(test.label_minutes, pred)),
        mae_irr=float(mean_absolute_error(test.label_minutes[irr], pred[irr])),
        skip_acc=float(((pred == 0) == ~irr).mean()),
    )


def rollout(policy, farms, seed=999):
    """Closed-loop season simulation under a policy, reusing farm
    configs/weather across policies. policy(farm, das, features)->minutes,
    or policy=('ml', model, features, report_level|None) for batched ML
    prediction; report_level in farmer_report.NOISE_LEVELS adds a simulated
    farmer feel-test report from the farm's hidden depletion each day."""
    rng = np.random.default_rng(seed)
    tot = dict(water_mm=0.0, pump_min=0.0, stress_days=0, perc_mm=0.0,
               irr_events=0)
    for farm in farms:
        farm.reset()
    if isinstance(policy, tuple) and policy[0] == "ml":
        _, model, features, report_level = policy
        biases = report_rng = daily_sd = None
        if report_level is not None:
            daily_sd, bias_sd = NOISE_LEVELS[report_level]
            biases = farm_biases(range(len(farms)), bias_sd, seed=777)
            report_rng = np.random.default_rng(778)  # separate from weather rng
        for das in range(SEASON_DAYS):
            feats = [farm.features(rng, das) for farm in farms]
            rows = []
            for i, (farm, f) in enumerate(zip(farms, feats)):
                row = dict(f, soil_red=int(f["soil"] == "red_sandy_loam"),
                           soil_black=int(f["soil"] == "black_cotton"))
                if report_level is not None:
                    row["farmer_report"] = simulate_report(
                        farm.dr, f["raw"], biases[i], report_rng, daily_sd)
                rows.append(row)
            X = np.array([[r[k] for k in features] for r in rows], dtype=float)
            preds = predict_minutes(
                model, X,
                np.array([f_.area_m2 for f_ in farms]),
                np.array([f_.pump_lpm(das) for f_ in farms]))
            for farm, minutes in zip(farms, preds):
                irr_mm = minutes * farm.pump_lpm(das) / farm.area_m2
                stress, perc = farm.step(das, irr_mm)
                tot["water_mm"] += irr_mm; tot["pump_min"] += minutes
                tot["stress_days"] += int(stress); tot["perc_mm"] += perc
                tot["irr_events"] += int(minutes > 0)
    else:
        for farm in farms:
            for das in range(SEASON_DAYS):
                f = farm.features(rng, das)
                minutes = policy(farm, das, f)
                irr_mm = minutes * farm.pump_lpm(das) / farm.area_m2
                stress, perc = farm.step(das, irr_mm)
                tot["water_mm"] += irr_mm; tot["pump_min"] += minutes
                tot["stress_days"] += int(stress); tot["perc_mm"] += perc
                tot["irr_events"] += int(minutes > 0)
    return {k: v / len(farms) for k, v in tot.items()}


def main():
    df = add_soil_dummies(generate_dataset(2000))
    df = add_report_column(df, level="main")  # farmer_report, main noise
    farms = df.farm_id.unique()
    rng = np.random.default_rng(7)
    test_farms = set(rng.choice(farms, size=400, replace=False))
    train = df[~df.farm_id.isin(test_farms)]
    test = df[df.farm_id.isin(test_farms)]

    # persist ALL data used (incl. hidden dr_hidden + farmer_report)
    import os, pickle
    os.makedirs("data", exist_ok=True)
    train.to_csv("data/train.csv.gz", index=False)
    test.to_csv("data/test.csv.gz", index=False)
    df.head(1000).to_csv("data/sample_1000_rows.csv", index=False)
    print("saved data/train.csv.gz, data/test.csv.gz, sample")

    # ---- Model A: no farmer input (original model) ----
    model_a = train_two_stage(train, FEATURES_A)
    mA = evaluate(model_a, test, FEATURES_A)
    print(f"Model A (no farmer input): MAE {mA['mae']:.1f} min  "
          f"MAE irrigate-days {mA['mae_irr']:.1f} min  "
          f"skip accuracy {mA['skip_acc']:.3f}")

    # ---- Model B: + farmer feel-test report, three noise levels ----
    # Main level trains on the persisted farmer_report column; low/high
    # regenerate the report column at that noise level (same split).
    models_b, metrics_b = {}, {}
    for level in ("low", "main", "high"):
        if level == "main":
            tr, te = train, test
        else:
            df_l = add_report_column(df, level=level)
            tr = df_l[~df_l.farm_id.isin(test_farms)]
            te = df_l[df_l.farm_id.isin(test_farms)]
        models_b[level] = train_two_stage(tr, FEATURES_B)
        metrics_b[level] = evaluate(models_b[level], te, FEATURES_B)
        m = metrics_b[level]
        print(f"Model B ({level:4s} report noise): MAE {m['mae']:.1f} min  "
              f"MAE irrigate-days {m['mae_irr']:.1f} min  "
              f"skip accuracy {m['skip_acc']:.3f}")
    model_b = models_b["main"]
    mB = metrics_b["main"]
    print(f"Test rows {len(test)}  oracle irrigates on "
          f"{(test.label_minutes>0).mean():.1%} of days; "
          f"mean label {test.label_minutes.mean():.0f} min/day")

    # ---- closed-loop policy comparison on fresh farms ----
    def habit(farm, das, f):
        # farmer habit: fixed 30mm every 7 days, rain or shine
        if das % 7 != 0:
            return 0.0
        return 30 * farm.area_m2 / farm.pump_lpm(das)

    def oracle(farm, das, f):
        return farm.oracle_minutes(das, f["fc_rain_48h"])

    def ml_policy_a(farm, das, f):
        f = dict(f, soil_red=int(f["soil"] == "red_sandy_loam"),
                 soil_black=int(f["soil"] == "black_cotton"))
        x = np.array([[f[k] for k in FEATURES_A]], dtype=float)
        return float(predict_minutes(model_a, x, farm.area_m2,
                                     farm.pump_lpm(das))[0])

    results = {}
    for weak, label in [(False, "normal"), (True, "weak_monsoon")]:
        frng = np.random.default_rng(999)
        farms = [Farm(frng, weak_monsoon=weak) for _ in range(300)]
        for name, pol in [("habit", habit), ("oracle", oracle),
                          ("ml_A", ("ml", model_a, FEATURES_A, None)),
                          ("ml_B", ("ml", model_b, FEATURES_B, "main")),
                          ("ml_B_low_noise",
                           ("ml", models_b["low"], FEATURES_B, "low")),
                          ("ml_B_high_noise",
                           ("ml", models_b["high"], FEATURES_B, "high"))]:
            r = rollout(pol, farms)
            results[(label, name)] = r
            print(f"{label:13s} {name:16s} water {r['water_mm']:6.0f} mm  "
                  f"pump {r['pump_min']/60:5.1f} h  "
                  f"stress-days {r['stress_days']:4.1f}  "
                  f"events {r['irr_events']:.0f}  "
                  f"percolation {r['perc_mm']:.0f} mm")

    # ---- sample farmer messages from a fresh weak-monsoon farm (Model A) ----
    rng2 = np.random.default_rng(2026)
    farm = Farm(rng2, weak_monsoon=True)
    samples = []
    for das in range(SEASON_DAYS):
        f = farm.features(rng2, das)
        minutes = ml_policy_a(farm, das, f)
        irr_mm = minutes * farm.pump_lpm(das) / farm.area_m2
        if das % 14 == 0 or (minutes > 0 and len(samples) < 10 and das % 5 == 0):
            samples.append((das, f, minutes, farm.dr))
        farm.step(das, irr_mm)
    print("\n--- sample messages (Model A policy, weak-monsoon farm) ---")
    msgs = []
    for das, f, minutes, dr in samples[:10]:
        if minutes == 0 and f["fc_rain_48h"] > 8:
            en = (f"Day {das}: Skip irrigation today — rain expected "
                  f"(~{f['fc_rain_48h']:.0f} mm in 2 days). Soil has enough "
                  f"moisture for now.")
            te = "ఈరోజు నీరు పెట్టవద్దు — వర్షం వచ్చే అవకాశం ఉంది. నేలలో తేమ సరిపోతుంది."
        elif minutes == 0:
            en = (f"Day {das}: No irrigation needed today. "
                  f"Check again tomorrow.")
            te = "ఈరోజు నీరు అవసరం లేదు. రేపు మళ్లీ చూడండి."
        else:
            en = (f"Day {das}: Run the pump {minutes:.0f} minutes this "
                  f"morning. Crop is thirsty, no good rain expected.")
            te = (f"ఈరోజు ఉదయం పంపు {minutes:.0f} నిమిషాలు నడపండి. "
                  f"పంటకు నీరు అవసరం, వర్షం లేదు.")
        msgs.append((en, te))
        print(en)
        print("   ", te)

    # ---- write results summary ----
    def row(label, name):
        r = results[(label, name)]
        return (f"| {label} | {name} | {r['water_mm']:.0f} | "
                f"{r['pump_min']/60:.1f} | {r['stress_days']:.1f} | "
                f"{r['irr_events']:.0f} | {r['perc_mm']:.0f} |")

    def mrow(name, m):
        return (f"| {name} | {m['mae']:.1f} | {m['mae_irr']:.1f} | "
                f"{m['skip_acc']:.1%} |")

    with open("results_summary.md", "w") as fh:
        fh.write(f"""# Results (actual run, seed-fixed)

Dataset: 2,000 synthetic farm-seasons x {SEASON_DAYS} days
(half normal monsoon, half weak-monsoon). Test split by farm (400 farms).

## Model A vs Model B vs physics-oracle labels (held-out farms)
Model A = product-realistic features only, no farmer input.
Model B = Model A + farmer feel-test report (dry/moist/wet category,
simulated from hidden depletion with per-farmer bias + daily noise;
see `farmer_report.py`). Low/high = sensitivity to report quality.

| Model | MAE min/day | MAE on irrigate-days (min) | Skip/irrigate accuracy |
|---|---|---|---|
{mrow('A (no farmer input)', mA)}
{mrow('B (main report noise)', mB)}
{mrow('B (low report noise)', metrics_b['low'])}
{mrow('B (high report noise)', metrics_b['high'])}

Oracle irrigates on {(test.label_minutes>0).mean():.1%} of days.

## Closed-loop rollout, per farm-season (300 fresh farms each, same farms for all policies)
| Scenario | Policy | Water applied (mm) | Pump hours | Stress days | Irrigation events | Deep percolation (mm) |
|---|---|---|---|---|---|---|
{row('normal','habit')}
{row('normal','oracle')}
{row('normal','ml_A')}
{row('normal','ml_B')}
{row('normal','ml_B_low_noise')}
{row('normal','ml_B_high_noise')}
{row('weak_monsoon','habit')}
{row('weak_monsoon','oracle')}
{row('weak_monsoon','ml_A')}
{row('weak_monsoon','ml_B')}
{row('weak_monsoon','ml_B_low_noise')}
{row('weak_monsoon','ml_B_high_noise')}

Habit baseline = fixed 30 mm every 7 days regardless of rain.
Oracle = physics policy with perfect soil-moisture knowledge (upper bound).
ML A = model policy, no soil sensor, no farmer input.
ML B = model policy + daily farmer feel-test report (simulated noise).

## Sample farmer messages (Model A policy, one weak-monsoon farm)
""")
        for en, te in msgs:
            fh.write(f"- {en}\n  - {te}\n")
    # model.pkl kept as backwards-compatible alias of Model A
    for path, mdl in [("data/model_A.pkl", model_a),
                      ("data/model_B.pkl", model_b),
                      ("data/model.pkl", model_a)]:
        with open(path, "wb") as fh:
            pickle.dump(mdl, fh)
    print("\nwrote results_summary.md, data/model_A.pkl, data/model_B.pkl, "
          "data/model.pkl (alias of Model A)")


if __name__ == "__main__":
    main()
