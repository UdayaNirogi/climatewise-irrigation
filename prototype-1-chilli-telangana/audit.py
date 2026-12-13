"""Observability: structured audit log (JSONL) for every advice request,
plus a self-contained HTML audit report generator.

Every served prediction is appended to logs/audit_log.jsonl with:
timestamp, model name + version, farmer report (if any), inputs, output,
latency_ms. Model A = no farmer input; Model B = + farmer feel-test
report. If Model B is requested but no farmer report is supplied and a
fallback (Model A) is provided, the request is served by Model A and the
log records the fallback explicitly.
"""
import json
import os
import time
from datetime import datetime, timezone

MODEL_VERSION = "hgb-v2-seed42"  # v2: Model A/B split
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "logs", "audit_log.jsonl")


def log_request(inputs, output, latency_ms, model_version=MODEL_VERSION,
                model_name=None, farmer_report=None, log_path=None):
    log_path = log_path or LOG_PATH
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "model_version": model_version,
        "farmer_report": farmer_report,
        "inputs": inputs,
        "output": output,
        "latency_ms": round(latency_ms, 2),
    }
    with open(log_path, "a") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def _predict_minutes(model, features, feature_order):
    import numpy as np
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
    return 0.0 if minutes < 15 else minutes


def serve_advice(model, features, feature_order, model_name="A",
                 fallback_model=None, fallback_feature_order=None,
                 **advisory_kwargs):
    """Predict + advise + audit-log one request. Returns advice dict.

    If feature_order needs farmer_report but features has none (missing
    or None): serve with fallback_model (Model A) when provided and log
    model_name='A_fallback_no_report'; otherwise impute 'moist' (1) and
    log farmer_report=None so the imputation is visible in the audit.
    """
    from advisory import advise
    t0 = time.perf_counter()
    report = features.get("farmer_report")
    served_by = model_name
    if "farmer_report" in feature_order and report is None:
        if fallback_model is not None:
            minutes = _predict_minutes(fallback_model, features,
                                       fallback_feature_order)
            served_by = "A_fallback_no_report"
        else:
            minutes = _predict_minutes(
                model, dict(features, farmer_report=1), feature_order)
    else:
        minutes = _predict_minutes(model, features, feature_order)
    advice = advise(minutes,
                    fc_rain_48h=features.get("fc_rain_48h", 0),
                    rain_3d=features.get("rain_3d", 0),
                    **advisory_kwargs)
    latency = (time.perf_counter() - t0) * 1000
    log_request(inputs={k: (float(v) if isinstance(v, (int, float)) else v)
                        for k, v in features.items()},
                output=dict(predicted_minutes=round(minutes, 1),
                            model_name=served_by, **advice),
                latency_ms=latency, model_name=served_by,
                farmer_report=(int(report) if report is not None else None))
    return advice
