"""Train ML model on synthetic seasons; honest farm-level split;
closed-loop rollout vs habit baseline and physics oracle."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
import warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import mean_absolute_error

from simulate import Farm, SEASON_DAYS, generate_dataset

FEATURES = ["das", "stage", "kc", "et0", "tmax", "rh", "rain_today",
            "rain_3d", "rain_7d", "rain_14d", "fc_rain_24h", "fc_rain_48h",
            "taw", "raw", "area_acre", "pump_lpm", "days_since_irr",
            "cum_irr_mm", "soil_red", "soil_black"]


def add_soil_dummies(df):
    df = df.copy()
    df["soil_red"] = (df.soil == "red_sandy_loam").astype(int)
    df["soil_black"] = (df.soil == "black_cotton").astype(int)
    return df


def rollout(policy, farms, seed=999):
    """Closed-loop season simulation under a policy, reusing farm
    configs/weather across policies. policy(farm, das, features)->minutes,
    or policy='ml' with model passed via closure list for batched predict."""
    rng = np.random.default_rng(seed)
    tot = dict(water_mm=0.0, pump_min=0.0, stress_days=0, perc_mm=0.0,
               irr_events=0)
    for farm in farms:
        farm.reset()
    if isinstance(policy, tuple) and policy[0] == "ml":
        model = policy[1]
        for das in range(SEASON_DAYS):
            feats = [farm.features(rng, das) for farm in farms]
            X = np.array([[dict(f, soil_red=int(f["soil"] == "red_sandy_loam"),
                                soil_black=int(f["soil"] == "black_cotton"))[k]
                           for k in FEATURES] for f in feats], dtype=float)
            clf_, reg_ = model
            p = clf_.predict_proba(X)[:, 1]
            depth = np.clip(reg_.predict(X), 0, None)
            preds = depth * np.array([f_.area_m2 for f_ in farms]) / \
                np.array([f_.pump_lpm(das) for f_ in farms])
            preds = np.where(p < 0.5, 0.0, np.clip(preds, 0, 720))
            preds = np.where(preds < 15, 0, preds)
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
    farms = df.farm_id.unique()
    rng = np.random.default_rng(7)
    test_farms = set(rng.choice(farms, size=400, replace=False))
    train = df[~df.farm_id.isin(test_farms)]
    test = df[df.farm_id.isin(test_farms)]

    # persist ALL data used (incl. hidden dr_hidden state) for GitHub
    import os, pickle
    os.makedirs("data", exist_ok=True)
    train.to_csv("data/train.csv.gz", index=False)
    test.to_csv("data/test.csv.gz", index=False)
    df.head(1000).to_csv("data/sample_1000_rows.csv", index=False)
    print("saved data/train.csv.gz, data/test.csv.gz, sample")

    # Two-stage model: classifier (irrigate?) + regressor for depth (mm)
    # on irrigate-days. Depth is converted to minutes deterministically
    # via plot area / pump discharge -- asking ML to learn that division
    # from 95%-zero minute labels fails badly (verified in v1 run).
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                         random_state=0)
    clf.fit(train[FEATURES].values, (train.label_minutes > 0).astype(int))
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
                                        random_state=0)
    irr_train = train[train.label_minutes > 0]
    reg.fit(irr_train[FEATURES].values, irr_train.label_depth_mm)
    model = (clf, reg)

    def predict_minutes(X, area_m2, pump_lpm):
        p = clf.predict_proba(X)[:, 1]
        depth = np.clip(reg.predict(X), 0, None)
        minutes = depth * area_m2 / pump_lpm
        return np.where(p < 0.5, 0.0, np.clip(minutes, 0, 720))

    pred_msg = predict_minutes(test[FEATURES].values,
                               test.area_acre.values * 4046.86,
                               test.pump_lpm.values)
    pred_msg = np.where(pred_msg < 15, 0, pred_msg)

    mae = mean_absolute_error(test.label_minutes, pred_msg)
    mae_irr = mean_absolute_error(test.label_minutes[test.label_minutes > 0],
                                  pred_msg[test.label_minutes.values > 0])
    skip_acc = ((pred_msg == 0) == (test.label_minutes.values == 0)).mean()
    print(f"Test rows {len(test)}  MAE {mae:.1f} min  "
          f"MAE on irrigate-days {mae_irr:.1f} min  "
          f"skip/irrigate accuracy {skip_acc:.3f}")
    print(f"Oracle irrigates on {(test.label_minutes>0).mean():.1%} of days; "
          f"mean label {test.label_minutes.mean():.0f} min/day")

    # ---- closed-loop policy comparison on fresh farms ----
    def habit(farm, das, f):
        # farmer habit: fixed 30mm every 7 days, rain or shine
        if das % 7 != 0:
            return 0.0
        return 30 * farm.area_m2 / farm.pump_lpm(das)

    def oracle(farm, das, f):
        return farm.oracle_minutes(das, f["fc_rain_48h"])

    def ml_policy(farm, das, f):
        f = dict(f, soil_red=int(f["soil"] == "red_sandy_loam"),
                 soil_black=int(f["soil"] == "black_cotton"))
        x = np.array([[f[k] for k in FEATURES]], dtype=float)
        m = float(predict_minutes(x, farm.area_m2, farm.pump_lpm(das))[0])
        return 0.0 if m < 15 else min(m, 720.0)

    results = {}
    for weak, label in [(False, "normal"), (True, "weak_monsoon")]:
        frng = np.random.default_rng(999)
        farms = [Farm(frng, weak_monsoon=weak) for _ in range(300)]
        for name, pol in [("habit", habit), ("oracle", oracle),
                          ("ml", ("ml", model))]:
            r = rollout(pol, farms)
            results[(label, name)] = r
            print(f"{label:13s} {name:7s} water {r['water_mm']:6.0f} mm  "
                  f"pump {r['pump_min']/60:5.1f} h  "
                  f"stress-days {r['stress_days']:4.1f}  "
                  f"events {r['irr_events']:.0f}  "
                  f"percolation {r['perc_mm']:.0f} mm")

    # ---- sample farmer messages from a fresh weak-monsoon farm ----
    rng2 = np.random.default_rng(2026)
    farm = Farm(rng2, weak_monsoon=True)
    samples = []
    for das in range(SEASON_DAYS):
        f = farm.features(rng2, das)
        minutes = ml_policy(farm, das, f)
        irr_mm = minutes * farm.pump_lpm(das) / farm.area_m2
        if das % 14 == 0 or (minutes > 0 and len(samples) < 10 and das % 5 == 0):
            samples.append((das, f, minutes, farm.dr))
        farm.step(das, irr_mm)
    print("\n--- sample messages (ML policy, weak-monsoon farm) ---")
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

    with open("results_summary.md", "w") as fh:
        fh.write(f"""# Results (actual run, seed-fixed)

Dataset: 2,000 synthetic farm-seasons x {SEASON_DAYS} days
(half normal monsoon, half weak-monsoon). Test split by farm (400 farms).

## ML model vs physics-oracle labels (held-out farms)
- MAE: **{mae:.1f} minutes/day** overall; **{mae_irr:.1f} minutes** on days the oracle irrigates
- Skip/irrigate decision accuracy: **{skip_acc:.1%}**
- Oracle irrigates on {(test.label_minutes>0).mean():.1%} of days

## Closed-loop rollout, per farm-season (300 fresh farms each, same farms for all policies)
| Scenario | Policy | Water applied (mm) | Pump hours | Stress days | Irrigation events | Deep percolation (mm) |
|---|---|---|---|---|---|---|
{row('normal','habit')}
{row('normal','oracle')}
{row('normal','ml')}
{row('weak_monsoon','habit')}
{row('weak_monsoon','oracle')}
{row('weak_monsoon','ml')}

Habit baseline = fixed 30 mm every 7 days regardless of rain.
Oracle = physics policy with perfect soil-moisture knowledge (upper bound).
ML = model policy using only product-realistic features (no soil sensor).

## Sample farmer messages (ML policy, one weak-monsoon farm)
""")
        for en, te in msgs:
            fh.write(f"- {en}\n  - {te}\n")
    with open("data/model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    print("\nwrote results_summary.md and data/model.pkl")


if __name__ == "__main__":
    main()
