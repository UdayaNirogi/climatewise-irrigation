"""Demo: serve sample advice requests through the trained model so the
audit log is populated, including extreme scenarios (flood, drought,
power outage). Run after train_model.py (needs data/model.pkl)."""
import pickle

import numpy as np

from audit import serve_advice
from simulate import Farm, SEASON_DAYS
from train_model import FEATURES


def main():
    with open("data/model.pkl", "rb") as fh:
        model = pickle.load(fh)
    rng = np.random.default_rng(2026)

    # 3 farms x sampled days = normal traffic
    for weak in (False, True, True):
        farm = Farm(rng, weak_monsoon=weak)
        for das in range(0, SEASON_DAYS, 7):
            f = farm.features(rng, das)
            adv = serve_advice(model, f, FEATURES)
            farm.step(das, adv["minutes"] * farm.pump_lpm(das) / farm.area_m2)

    # extreme scenarios
    farm = Farm(rng, weak_monsoon=True)
    f = farm.features(rng, 80)
    serve_advice(model, dict(f, rain_3d=140, fc_rain_48h=80), FEATURES)      # flood
    serve_advice(model, dict(f, rain_3d=0, fc_rain_48h=0), FEATURES,
                 dr=60, raw=25)                                              # drought
    for d in range(1, 13):                                                   # outage
        serve_advice(model, f, FEATURES, power_available=False, outage_days=d)
    serve_advice(model, f, FEATURES, power_available=True, outage_days=12)   # recovery
    print("demo requests logged to logs/audit_log.jsonl")


if __name__ == "__main__":
    main()
