"""Synthetic farm-season simulator: chilli irrigation in Telangana.

Physics core: FAO-56 soil water balance.
  ETc = Kc(stage) * ET0        (crop water use, mm/day)
  Dr  = root-zone depletion    (mm below field capacity)
Irrigation label ("oracle" policy, perfect soil-moisture knowledge):
  irrigate when Dr >= RAW (readily available water), refill to field
  capacity, unless forecast rain in next 48h is expected to cover most
  of the deficit. Label = pump minutes = depth_mm * area_m2 / discharge.

Weather generator parameters are fitted to real Open-Meteo archive data
for Warangal, Telangana (17.97N, 79.59E), 2023-2025 daily means by month
(see README). Synthetic seasons are stochastic draws around those means,
NOT real weather. Weak-monsoon scenario scales monsoon rainfall down
(El Nino-like): occurrence x0.70, amount x0.75, Jun-Oct.
"""
import numpy as np
import pandas as pd

RNG_SEED = 42
LAT = 17.97          # Warangal
ELEV = 267.0         # m

# Monthly climate means, Warangal 2023-2025 (Open-Meteo archive).
#        Jan   Feb   Mar   Apr   May   Jun   Jul   Aug   Sep   Oct   Nov   Dec
TMAX = [29.2, 32.7, 34.7, 37.1, 36.9, 35.2, 31.0, 31.3, 30.6, 31.7, 29.8, 28.3]
TMIN = [17.7, 19.5, 22.1, 25.0, 26.0, 26.5, 24.8, 24.5, 24.0, 22.8, 19.7, 17.6]
RH   = [64.6, 51.9, 51.6, 50.1, 57.3, 62.1, 77.8, 77.3, 81.0, 72.7, 66.9, 64.9]
WIND = [7.8, 8.4, 9.7, 9.4, 9.5, 10.9, 12.4, 9.7, 9.5, 7.6, 7.3, 7.4]  # km/h @10m
RAD  = [17.9, 20.8, 21.6, 22.5, 21.6, 19.5, 15.2, 18.2, 16.9, 18.6, 18.0, 16.4]  # MJ/m2/day
PRAIN = [0.01, 0.01, 0.10, 0.14, 0.33, 0.48, 0.75, 0.62, 0.67, 0.43, 0.16, 0.12]  # P(rain>1mm)
RAINAMT = [3.0, 6.3, 11.4, 11.1, 9.2, 12.2, 17.0, 9.7, 10.4, 11.0, 4.6, 4.4]  # mean mm | wet day

# Chilli (peppers), FAO-56 Table 12: Kc ini/mid/end, stage lengths (days),
# max root depth, depletion fraction p.
KC_INI, KC_MID, KC_END = 0.60, 1.05, 0.90
STAGES = [30, 40, 40, 30]          # ini, dev, mid, late  (140 days total)
SEASON_DAYS = sum(STAGES)
ZR_MAX = 0.9                       # m
P_DEPL = 0.30                      # FAO-56 p for peppers

SOILS = {  # volumetric water content at field capacity / wilting point
    "red_sandy_loam":   dict(fc=0.22, wp=0.10),
    "black_cotton":     dict(fc=0.38, wp=0.22),
    "sandy_loam_light": dict(fc=0.18, wp=0.08),
}


def et0_fao56(tmax, tmin, rh, wind_kmh, rad, doy):
    """FAO-56 Penman-Monteith reference ET (mm/day), daily step."""
    tmean = (tmax + tmin) / 2
    u2 = wind_kmh / 3.6 * 4.87 / np.log(67.8 * 10 - 5.42)  # 10m -> 2m
    es = lambda t: 0.6108 * np.exp(17.27 * t / (t + 237.3))
    es_mean = (es(tmax) + es(tmin)) / 2
    ea = es_mean * rh / 100.0
    delta = 4098 * es(tmean) / (tmean + 237.3) ** 2
    gamma = 0.000665 * 101.3 * ((293 - 0.0065 * ELEV) / 293) ** 5.26
    # net radiation approx: Rn = 0.77*Rs - Rnl (FAO-56 eqs, simplified Rnl)
    sigma = 4.903e-9
    rnl = sigma * (((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2) \
        * (0.34 - 0.14 * np.sqrt(max(ea, 0))) * 0.8
    rn = 0.77 * rad - rnl
    num = 0.408 * delta * rn + gamma * 900 / (tmean + 273) * u2 * max(es_mean - ea, 0)
    den = delta + gamma * (1 + 0.34 * u2)
    return max(num / den, 0.5)


def kc_at(das):
    """Crop coefficient by days after transplanting (FAO-56 curve)."""
    ini, dev, mid, late = STAGES
    if das < ini:
        return KC_INI, 0
    if das < ini + dev:
        f = (das - ini) / dev
        return KC_INI + f * (KC_MID - KC_INI), 1
    if das < ini + dev + mid:
        return KC_MID, 2
    f = min((das - ini - dev - mid) / late, 1.0)
    return KC_MID + f * (KC_END - KC_MID), 3


def gen_weather(rng, start_doy, days, weak_monsoon=False):
    """Stochastic daily weather: Markov rain occurrence + gamma amounts."""
    rows, wet_yesterday = [], False
    for i in range(days + 3):  # +3 for forecast lookahead
        doy = (start_doy + i - 1) % 365 + 1
        m = min(int((doy - 1) / 30.44), 11)
        p = PRAIN[m]
        if weak_monsoon and 5 <= m <= 10:
            p *= 0.70
        # persistence: wet days cluster
        p_wet = min(p * (1.6 if wet_yesterday else 0.75), 0.95)
        wet = rng.random() < p_wet
        rain = 0.0
        if wet:
            amt = RAINAMT[m] * (0.75 if (weak_monsoon and 5 <= m <= 10) else 1.0)
            rain = rng.gamma(shape=1.2, scale=amt / 1.2)
        wet_yesterday = wet
        tmax = TMAX[m] + rng.normal(0, 1.8) - (2.5 if wet else 0)
        tmin = TMIN[m] + rng.normal(0, 1.4) + (0.8 if wet else 0)
        rh = min(max(RH[m] + rng.normal(0, 7) + (12 if wet else 0), 25), 98)
        wind = max(WIND[m] + rng.normal(0, 2.5), 2.0)
        rad = max(RAD[m] * rng.normal(1, 0.12) * (0.55 if wet else 1.0), 4.0)
        rows.append(dict(doy=doy, month=m + 1, tmax=tmax, tmin=tmin, rh=rh,
                         wind=wind, rad=rad, rain=rain,
                         et0=et0_fao56(tmax, tmin, rh, wind, rad, doy)))
    return {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}


def forecast_rain(rng, actual_next):
    """Imperfect forecast of next-24h rain (mm): multiplicative error +
    false alarms / misses, roughly IMD district-forecast quality."""
    if actual_next > 1:
        if rng.random() < 0.15:      # missed event
            return rng.uniform(0, 2)
        return actual_next * rng.lognormal(mean=-0.1, sigma=0.55)
    if rng.random() < 0.12:          # false alarm
        return rng.gamma(1.2, 6)
    return rng.uniform(0, 1.5)


class Farm:
    def __init__(self, rng, weak_monsoon=False):
        self.soil_name = rng.choice(list(SOILS), p=[0.45, 0.35, 0.20])
        s = SOILS[self.soil_name]
        self.fc, self.wp = s["fc"], s["wp"]
        self.area_acre = rng.uniform(0.5, 2.0)
        self.area_m2 = self.area_acre * 4046.86
        self.pump_lpm0 = rng.uniform(300, 700)   # L/min at season start
        self.weak = weak_monsoon
        # rabi chilli: transplant Oct/Nov, irrigated dry season (advisory matters most)
        self.start_doy = int(rng.integers(288, 321))  # rabi transplant mid-Oct-mid-Nov
        self.weather = gen_weather(rng, self.start_doy, SEASON_DAYS, weak_monsoon)
        self.reset()

    def reset(self):
        self.dr = 5.0            # depletion mm (start near field capacity)
        self.days_since_irr = 0
        self.cum_irr_mm = 0.0
        self.rain_hist = []

    def root_depth(self, das):
        return min(0.25 + 0.65 * das / 70, ZR_MAX)

    def taw_raw(self, das):
        taw = (self.fc - self.wp) * self.root_depth(das) * 1000
        return taw, P_DEPL * taw

    def pump_lpm(self, das):
        # discharge falls as water table drops through the season
        drop = 0.30 if self.weak else 0.18
        return self.pump_lpm0 * (1 - drop * das / SEASON_DAYS)

    def features(self, rng, das):
        w = self.weather
        taw, raw = self.taw_raw(das)
        kc, stage = kc_at(das)
        fc24 = forecast_rain(rng, w['rain'][das + 1])
        fc48 = fc24 + forecast_rain(rng, w['rain'][das + 2])
        hist = self.rain_hist
        return dict(
            das=das, stage=stage, kc=kc, et0=w['et0'][das],
            tmax=w['tmax'][das], rh=w['rh'][das],
            rain_today=w['rain'][das],
            rain_3d=sum(hist[-3:]), rain_7d=sum(hist[-7:]),
            rain_14d=sum(hist[-14:]),
            fc_rain_24h=fc24, fc_rain_48h=fc48,
            soil=self.soil_name, taw=taw, raw=raw,
            area_acre=self.area_acre, pump_lpm=self.pump_lpm(das),
            days_since_irr=self.days_since_irr, cum_irr_mm=self.cum_irr_mm,
        )

    def step(self, das, irr_mm):
        """Advance one day. Returns (stress_day, deep_percolation_mm)."""
        w = self.weather
        taw, raw = self.taw_raw(das)
        kc, _ = kc_at(das)
        etc = kc * w['et0'][das]
        eff_rain = 0.85 * w['rain'][das]      # 15% runoff/interception
        self.dr = self.dr + etc - eff_rain - irr_mm
        perc = 0.0
        if self.dr < 0:
            perc, self.dr = -self.dr, 0.0
        self.dr = min(self.dr, taw)
        stress = self.dr > raw                  # beyond readily available
        self.rain_hist.append(w['rain'][das])
        if irr_mm > 0:
            self.days_since_irr = 0
            self.cum_irr_mm += irr_mm
        else:
            self.days_since_irr += 1
        return stress, perc

    def oracle_minutes(self, das, fc48):
        """Physics policy with perfect soil-moisture knowledge (label)."""
        taw, raw = self.taw_raw(das)
        if self.dr < raw:
            return 0.0
        if fc48 >= 0.7 * self.dr and self.dr < 1.4 * raw:
            return 0.0                            # defer: rain coming
        depth = self.dr                           # refill to field capacity
        minutes = depth * self.area_m2 / self.pump_lpm(das)
        return min(minutes, 720.0)                # max 12h pumping/day


def generate_dataset(n_farms=2000, seed=RNG_SEED):
    """Oracle-labelled daily records; half normal, half weak-monsoon."""
    rng = np.random.default_rng(seed)
    records = []
    for fid in range(n_farms):
        weak = fid % 2 == 1
        farm = Farm(rng, weak_monsoon=weak)
        for das in range(SEASON_DAYS):
            f = farm.features(rng, das)
            minutes = farm.oracle_minutes(das, f["fc_rain_48h"])
            irr_mm = minutes * farm.pump_lpm(das) / farm.area_m2
            records.append(dict(farm_id=fid, weak_monsoon=int(weak),
                                dr_hidden=farm.dr, label_minutes=minutes,
                                label_depth_mm=irr_mm, **f))
            farm.step(das, irr_mm)
    return pd.DataFrame(records)


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("synthetic_seasons.csv", index=False)
    print(df.shape)
    print(df.groupby("weak_monsoon")["label_minutes"]
          .agg(["mean", lambda s: (s > 0).mean()]).round(3))
    print("mean ET0", round(df.et0.mean(), 2), "mean rain/day",
          round(df.rain_today.mean(), 2))
