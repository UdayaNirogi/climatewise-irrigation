"""Demo: serve sample advice requests through the trained models so the
audit log is populated, including extreme scenarios (flood, drought,
power outage) and Model A / Model B / missing-report-fallback traffic.
Run after train_model.py (needs data/model_A.pkl, data/model_B.pkl)."""
import pickle

import numpy as np

from audit import serve_advice
from farmer_report import NOISE_LEVELS, simulate_report
from simulate import Farm, SEASON_DAYS
from train_model import FEATURES_A, FEATURES_B


def main():
    with open("data/model_A.pkl", "rb") as fh:
        model_a = pickle.load(fh)
    with open("data/model_B.pkl", "rb") as fh:
        model_b = pickle.load(fh)
    rng = np.random.default_rng(2026)
    daily_sd, _ = NOISE_LEVELS["main"]

    # 3 farms x sampled days = normal traffic.
    # Farm 1: Model A. Farm 2: Model B with farmer feel-test reports.
    # Farm 3: Model B requested but farmer does not report -> A fallback.
    for farm_idx, weak in enumerate((False, True, True)):
        farm = Farm(rng, weak_monsoon=weak)
        bias = float(rng.normal(0, NOISE_LEVELS["main"][1]))
        for das in range(0, SEASON_DAYS, 7):
            f = farm.features(rng, das)
            if farm_idx == 0:
                adv = serve_advice(model_a, f, FEATURES_A, model_name="A")
            elif farm_idx == 1:
                report = simulate_report(farm.dr, f["raw"], bias, rng, daily_sd)
                adv = serve_advice(model_b, dict(f, farmer_report=report),
                                   FEATURES_B, model_name="B")
            else:
                adv = serve_advice(model_b, f, FEATURES_B, model_name="B",
                                   fallback_model=model_a,
                                   fallback_feature_order=FEATURES_A)
            farm.step(das, adv["minutes"] * farm.pump_lpm(das) / farm.area_m2)

    # extreme scenarios (Model A serving)
    farm = Farm(rng, weak_monsoon=True)
    f = farm.features(rng, 80)
    serve_advice(model_a, dict(f, rain_3d=140, fc_rain_48h=80), FEATURES_A,
                 model_name="A")                                     # flood
    serve_advice(model_a, dict(f, rain_3d=0, fc_rain_48h=0), FEATURES_A,
                 model_name="A", dr=60, raw=25)                      # drought
    for d in range(1, 13):                                           # outage
        serve_advice(model_a, f, FEATURES_A, model_name="A",
                     power_available=False, outage_days=d)
    serve_advice(model_a, f, FEATURES_A, model_name="A",
                 power_available=True, outage_days=12)               # recovery
    print("demo requests logged to logs/audit_log.jsonl")


if __name__ == "__main__":
    main()
