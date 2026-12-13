"""Farmer-reported soil moisture: the extra Model B feature.

Prototype 2 (paddy) Model B adds a noisy farmer-reported ponding depth --
standing water is visible, so a depth estimate is realistic. Chilli soil
moisture cannot be eyeballed that way; the realistic farmer input is a
coarse "feel test" category: squeeze a handful of soil and report

    0 = dry    (soil crumbles, will not form a ball)
    1 = moist  (forms a weak ball)
    2 = wet    (forms a firm ball / leaves moisture on the hand)

Simulation model (assumptions, NOT measured -- see docs):
- True category is set by depletion relative to readily available water:
  Dr/RAW < 0.5 -> wet, 0.5-1.0 -> moist, >= 1.0 -> dry. The dry boundary
  coincides with the oracle irrigation trigger, which is exactly the
  decision the report needs to inform.
- The farmer perceives log(Dr/RAW) with a persistent per-farmer bias
  (some farmers systematically call soil drier/wetter than it is; bias is
  drawn once per farm and held all season) plus day-to-day noise
  (sampling spot, depth of handful, recent surface wetting).
- Main noise level: daily sd 0.30 and bias sd 0.15 in log-ratio units.
  That implies a farmer whose true state is exactly at a category
  boundary reports the neighbouring category roughly 40-50% of the time,
  and one whose true Dr/RAW is 1.5x the boundary still misreports
  ~15-20% of days. Deliberately pessimistic for a feel test.
- Sensitivity levels: "low" (daily sd 0.15, bias sd 0.08 -- a trained /
  experienced farmer, consistent sampling) and "high" (daily sd 0.50,
  bias sd 0.25 -- untrained, surface-only handfuls). Train/eval reports
  Model B at all three levels so the value of report quality is visible.

RNG handling: report noise uses its own seeded RNG streams, never the
weather/forecast RNG, so Model A data, split and metrics are bit-for-bit
unchanged by adding Model B.
"""
import numpy as np

REPORT_LABELS = {0: "dry", 1: "moist", 2: "wet"}

# name -> (daily noise sd, per-farmer bias sd), log(Dr/RAW) units
NOISE_LEVELS = {
    "low": (0.15, 0.08),
    "main": (0.30, 0.15),
    "high": (0.50, 0.25),
}

# category boundaries on Dr/RAW
WET_MAX = 0.5    # below: wet
MOIST_MAX = 1.0  # below: moist; at/above: dry (= oracle trigger)


def true_category(dr, raw):
    """Category a perfect feel test would report. Scalar or array."""
    ratio = np.asarray(dr, dtype=float) / np.maximum(np.asarray(raw, dtype=float), 1e-9)
    cat = np.where(ratio < WET_MAX, 2, np.where(ratio < MOIST_MAX, 1, 0))
    return int(cat) if np.ndim(cat) == 0 else cat


def simulate_report(dr, raw, bias, rng, daily_sd):
    """One farmer report given true depletion, RAW, farmer bias."""
    ratio = max(float(dr), 0.05) / max(float(raw), 1e-9)
    perceived = np.exp(np.log(ratio) + bias + rng.normal(0, daily_sd))
    if perceived < WET_MAX:
        return 2
    if perceived < MOIST_MAX:
        return 1
    return 0


def farm_biases(farm_ids, bias_sd, seed=20261213):
    """Deterministic per-farm bias, independent of dataset RNG."""
    rng = np.random.default_rng(seed)
    return {fid: float(rng.normal(0, bias_sd)) for fid in farm_ids}


def add_report_column(df, level="main", seed=20261213, col="farmer_report"):
    """Add simulated farmer_report column to a dataset dataframe.

    Uses dr_hidden/raw (hidden state) to simulate the report; the model
    only ever sees the resulting category, never dr_hidden itself.
    """
    daily_sd, bias_sd = NOISE_LEVELS[level]
    biases = farm_biases(sorted(df.farm_id.unique()), bias_sd, seed=seed)
    rng = np.random.default_rng(seed + 1)
    ratio = np.maximum(df.dr_hidden.values, 0.05) / np.maximum(df.raw.values, 1e-9)
    bias_vec = df.farm_id.map(biases).values
    perceived = np.exp(np.log(ratio) + bias_vec
                       + rng.normal(0, daily_sd, len(df)))
    df = df.copy()
    df[col] = np.where(perceived < WET_MAX, 2,
                       np.where(perceived < MOIST_MAX, 1, 0)).astype(int)
    return df
