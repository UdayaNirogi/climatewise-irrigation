"""Observability: structured audit log (JSONL) for every advice request,
plus a self-contained HTML audit report generator.

Every served prediction is appended to logs/audit_log.jsonl with:
timestamp, inputs, model version/seed, output, latency_ms.
"""
import json
import os
import time
from datetime import datetime, timezone

MODEL_VERSION = "hgb-v1-seed42"
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "logs", "audit_log.jsonl")


def log_request(inputs, output, latency_ms, model_version=MODEL_VERSION,
                log_path=LOG_PATH):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "inputs": inputs,
        "output": output,
        "latency_ms": round(latency_ms, 2),
    }
    with open(log_path, "a") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def serve_advice(model, features, feature_order, **advisory_kwargs):
    """Predict + advise + audit-log one request. Returns advice dict."""
    from advisory import advise
    import numpy as np
    t0 = time.perf_counter()
    f = dict(features,
             soil_red=int(features.get("soil") == "red_sandy_loam"),
             soil_black=int(features.get("soil") == "black_cotton"))
    x = np.array([[f[k] for k in feature_order]], dtype=float)
    if isinstance(model, tuple):  # (classifier, depth regressor)
        clf, reg = model
        p = float(clf.predict_proba(x)[0, 1])
        depth = float(np.clip(reg.predict(x)[0], 0, None))
        area_m2 = features.get("area_acre", 1.0) * 4046.86
        minutes = 0.0 if p < 0.5 else float(
            np.clip(depth * area_m2 / features.get("pump_lpm", 500), 0, 720))
    else:
        minutes = float(np.clip(model.predict(x)[0], 0, 720))
    advice = advise(minutes,
                    fc_rain_48h=features.get("fc_rain_48h", 0),
                    rain_3d=features.get("rain_3d", 0),
                    **advisory_kwargs)
    latency = (time.perf_counter() - t0) * 1000
    log_request(inputs={k: (float(v) if isinstance(v, (int, float)) else v)
                        for k, v in features.items()},
                output=dict(predicted_minutes=round(minutes, 1), **advice),
                latency_ms=latency)
    return advice
