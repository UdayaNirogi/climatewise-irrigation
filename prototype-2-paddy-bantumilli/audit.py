"""
Observability: structured audit log for every prediction/advice request.

Every served request appends one JSON line to logs/audit_log.jsonl with:
timestamp, request inputs, model version/seed, output, latency_ms.

Demo:  .venv/bin/python audit.py
  Loads model_A.pkl, serves sample requests drawn from data/test.csv.gz
  (stratified across season/stage), writes logs/audit_log.jsonl.
  Requires train_model.py to have run first (or just use run_all.py).
"""
import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

import simulate as sim
from train_model import featurize_row, MODEL_VERSION

LOG_PATH = "logs/audit_log.jsonl"


class AuditLogger:
    def __init__(self, path=LOG_PATH):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(self, record):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def serve_prediction(request, bundle, logger=None):
    """The serving path. request: dict with the fields below. Returns output dict
    and (if logger given) appends a structured audit record."""
    t0 = time.perf_counter()
    reg, clf = bundle["reg"], bundle["clf"]
    stage = request["stage"]
    if stage == "maturity":
        minutes, decision = 0.0, "skip"
    else:
        x = np.array([featurize_row(request)], dtype=float)
        if clf.predict(x)[0] == 0:
            minutes, decision = 0.0, "skip"
        else:
            minutes = float(np.clip(reg.predict(x)[0], 0, 600))
            decision = "irrigate" if minutes > 0 else "skip"
    # farmer message needs a ctx-like dict; ponding may be unknown (None) in
    # production — fall back to a neutral storage so flags stay conservative.
    storage = request.get("ponding_mm")
    sp = sim.STAGES[stage]
    ctx = dict(true_storage=storage if storage is not None else sp["trigger"],
               fc24=request["fc24"], fc48=request["fc48"], stage=stage,
               trigger=sp["trigger"], target=sp["target"],
               canal_exp_today=bool(request["canal_exp_today"]),
               canal_exp_tomorrow=bool(request["canal_exp_tomorrow"]),
               pump_available=request.get("pump_available", True))
    en, te = sim.farmer_message(ctx, minutes)
    latency_ms = (time.perf_counter() - t0) * 1000
    output = dict(decision=decision, pump_minutes=round(minutes, 1),
                  message_en=en, message_te=te)
    if logger is not None:
        logger.log(dict(
            timestamp=datetime.now(timezone.utc).isoformat(),
            model_version=bundle.get("version", MODEL_VERSION),
            model_seed=bundle.get("seed"),
            inputs={k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                    for k, v in request.items()},
            output=output,
            latency_ms=round(latency_ms, 2),
        ))
    return output


def demo(n_requests=60, seed=0):
    bundle = joblib.load("model_A.pkl")
    test = pd.read_csv("data/test.csv.gz")
    rng = np.random.default_rng(seed)
    # stratified sample across season x stage so the log shows variety
    # deliberate mix: pump days are only ~4% of days, so sample half/half
    pump = test[test.pump_minutes > 0].sample(n_requests // 2, random_state=seed)
    parts = [d.sample(min(3, len(d)), random_state=seed)
             for _, d in test[test.pump_minutes == 0].groupby(["season", "stage"])]
    skip = pd.concat(parts).head(n_requests - len(pump))
    picks = pd.concat([pump, skip]).sample(frac=1, random_state=seed)
    if os.path.exists(LOG_PATH):
        os.remove(LOG_PATH)  # demo regenerates a clean log
    logger = AuditLogger()
    for _, r in picks.iterrows():
        request = dict(
            dat=int(r.dat), stage=r.stage, season=r.season, month=int(r.month),
            rain3=float(r.rain3), rain7=float(r.rain7), rain14=float(r.rain14),
            fc24=float(r.fc24), fc48=float(r.fc48), et0=float(r.et0),
            tmean=float(r.tmean), days_since_pump=int(r.days_since_pump),
            days_since_irrig=int(r.days_since_irrig),
            canal_exp_today=int(r.canal_exp_today),
            canal_exp_tomorrow=int(r.canal_exp_tomorrow),
            acres=float(r.acres), pump_lps=float(r.pump_lps),
            percolation=float(r.percolation),
            ponding_mm=round(float(r.storage_start), 1),  # known in demo; optional in prod
            pump_available=True,
        )
        serve_prediction(request, bundle, logger)
    print(f"Wrote {len(picks)} audit records to {LOG_PATH}")
    with open(LOG_PATH, encoding="utf-8") as f:
        print("First record:", f.readline().strip()[:400], "...")


if __name__ == "__main__":
    demo()
