"""Robustness and sensitivity analyses for the Zurich night-heat study.

Each section writes CSV files to ``outputs/`` and named values to
``robustness_numbers.json``. Temporal intervals use summer-stratified 14-day
moving calendar blocks drawn from the complete June-August calendar, with the
calm-clear selection repeated inside each replicate (3,000 replicates).

    python analysis/robustness_analyses.py            # all sections
    python analysis/robustness_analyses.py rc delay   # selected sections

Sections
    rc          radiation-correction timing relative to sunset; sensor-lag bounds
    warmth      warmth measures that do not use the night
    spec        preferred weather adjustment for the spread of night minima
    delay       cooling delay: decomposition, intervals and thresholds
    regime      alternative definitions of calm-clear nights
    coverage    station-night and night completeness rules
    gpse        sensitivity of the Gaussian process to the target standard errors
    covgp       covariate-informed heat map and its effect on the screen
    weights     continuous weight sensitivity of the screen
    traits      grouped importance, fixed partitions, trait uncertainty, buffers
    siting      station representativeness and reweighted spread
    population  construction of the older-resident layer

The repository includes the extracted elevation and buffer covariates.
To derive them from source products, use the raster and footprint paths
listed below without the prepared tables.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CARE_ROOT", os.path.dirname(os.path.dirname(HERE)))
BASE = ROOT if os.path.isdir(os.path.join(ROOT, "pipeline")) else os.path.join(ROOT, "github")
DEFAULT_OUT = os.path.join(ROOT, "outputs_revision", "robustness") if BASE == ROOT else os.path.join(HERE, "outputs")
OUT = os.environ.get("REV_OUT", DEFAULT_OUT)
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(BASE, "pipeline"))
sys.dont_write_bytecode = True

import v3_06_priority_screen as screen  # noqa: E402
import v3_15_station_traits as tm  # noqa: E402
import v3_17_metrology_temporal as T  # noqa: E402
import v3_18_spatial_rebuild as sp  # noqa: E402

SEED = 20260721
N_BOOT = int(os.environ.get("REV_N_BOOT", "3000"))
BLOCK = 14
DEV, EVAL, ALL = (2020, 2021, 2022, 2023), (2024, 2025), tuple(range(2020, 2026))
PERIODS = {"2020-2023": DEV, "2024-2025": EVAL, "2020-2025": ALL}
MIN_ST = 60

P = lambda *a: os.path.join(ROOT, *a)  # noqa: E731
F_SLOTS = P("outputs_revision", "_slots_17_08.parquet")
F_CITY = P("outputs_v3", "v3_night_city.csv")
F_SYN = P("outputs_v3", "v3_night_synoptic.csv")
F_WIN = P("outputs_revision", "rev_window_metrics_by_night.csv")
F_TRAITS = P("outputs_v3", "v3_station_traits.csv")
F_SPEC = P("outputs_v3", "v3_specification_curve.csv")
F_TARGETS = P("outputs_robust", "v3_spatial_rebuild_station_targets.csv")
F_GRIDGP = P("outputs_robust", "v3_spatial_rebuild_grid.csv")
F_GRID = os.path.join(BASE, "data", "inputs", "citywide_grid_priority_screen.csv")
F_CELLS = P("outputs_revision", "rev_screen_cells.csv")
F_SMN = os.path.join(BASE, "data", "inputs", "official_meteoswiss_hourly_zurich_synoptic.csv")
F_LOC = os.path.join(BASE, "heat", "meteoblue_station_locations.csv")
F_CHM = os.environ.get("REV_CHM", P("revision", "data", "meta_chmv2_1202211220.tif"))
if not os.path.exists(F_CHM):
    F_CHM = P("provenance_recovery_2026-10-01", "source_downloads", "meta_chmv2_1202211220.tif")
D_DEM = P("revision", "data", "swissalti3d_2m")
F_BLD = P("revision", "data", "buildings", "building_footprints_2056.gpkg")
F_NUM = os.path.join(OUT, "robustness_numbers.json")
F_DEM_SAMPLES = os.path.join(BASE, "data", "inputs", "revision_dem_elevation.csv")
F_BUFFER_SAMPLES = os.path.join(BASE, "data", "inputs", "revision_buffer_covariates.csv")
LV95 = ["easting_2056", "northing_2056"]

NUM: dict[str, object] = {}


def put(key: str, value) -> None:
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    NUM[key] = None if isinstance(value, float) and np.isnan(value) else value


CURRENT = {"section": "misc"}


def save_numbers() -> None:
    """Write this section's values, then rebuild the combined registry."""
    d = os.path.join(OUT, "numbers")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{CURRENT['section']}.json"), "w") as f:
        json.dump(NUM, f, indent=1, sort_keys=True, default=float, allow_nan=False)
    merged = {}
    for fn in sorted(glob.glob(os.path.join(d, "*.json"))):
        with open(fn) as f:
            merged.update(json.load(f))
    with open(F_NUM, "w") as f:
        json.dump(merged, f, indent=1, sort_keys=True, default=float, allow_nan=False)


# ---------------------------------------------------------------- loaders --
def load_nights() -> pd.DataFrame:
    c = pd.read_csv(F_CITY, parse_dates=["night_date"])
    s = pd.read_csv(F_SYN, parse_dates=["night_date"])
    d = c.merge(s, on="night_date", how="inner", suffixes=("", "_syn"))
    d = d[d.night_date.dt.year.between(2020, 2025)].copy()
    d["year"] = d.night_date.dt.year
    d["doy"] = d.night_date.dt.dayofyear
    d = d.rename(columns={"city_mean_tmin_c": "warmth"})
    d["calm_clear"] = d.regime.eq("calm_clear")
    w = pd.read_csv(F_WIN, parse_dates=["night_date"])
    return d.merge(w, on="night_date", how="left").sort_values("night_date").reset_index(drop=True)


def load_slots(nights: pd.DataFrame | None = None) -> pd.DataFrame:
    sl = pd.read_parquet(F_SLOTS)
    sl["night_date"] = pd.to_datetime(sl.night_date)
    sl["loc_ts"] = pd.to_datetime(sl.loc_ts)
    dates = sl.night_date.drop_duplicates()
    sl = sl.merge(T.sunset_local(dates), on="night_date")
    if nights is not None:
        sl = sl[sl.night_date.isin(nights.night_date)]
    sl["u"] = (sl.loc_ts - sl.sunset_local).dt.total_seconds() / 3600.0
    sl["hbin"] = (sl.u * 4).round() / 4
    return sl


def calendar(nights: pd.DataFrame, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    cal = T.jja_calendar().merge(nights, on=["night_date", "year"], how="left")
    if extra is not None:
        cal = cal.merge(extra, on="night_date", how="left")
    cal["calm_clear"] = cal.calm_clear.fillna(False).astype(bool)
    cal["doy"] = cal.night_date.dt.dayofyear
    return cal.sort_values("night_date").reset_index(drop=True)


def block_indices(cal: pd.DataFrame, years, rng) -> np.ndarray:
    idx = []
    for _, g in cal[cal.year.isin(years)].groupby("year", sort=True):
        orig = g.index.to_numpy()
        n = len(orig)
        take: list[int] = []
        while len(take) < n:
            s = int(rng.integers(0, n - BLOCK + 1))
            take.extend(orig[s:s + BLOCK])
        idx.extend(take[:n])
    return np.asarray(idx, int)


def _rank_resid(v: np.ndarray, Z: np.ndarray | None) -> np.ndarray:
    r = stats.rankdata(v)
    if Z is None:
        return r
    return r - Z @ np.linalg.lstsq(Z, r, rcond=None)[0]


def _design(d: pd.DataFrame, adjust) -> np.ndarray | None:
    if not adjust:
        return None
    cols = [np.ones(len(d))]
    for a in adjust:
        if a == "season":
            s = (d.doy.to_numpy(float) - 196.5) / 30.0
            cols += [s, s ** 2]
        elif a == "year":
            dm = pd.get_dummies(d.year.astype(int).astype(str), drop_first=True, dtype=float)
            cols += [dm[c].to_numpy() for c in dm.columns]
        else:
            cols.append(stats.rankdata(d[a].to_numpy(float)))
    return np.column_stack(cols)


def prho(d: pd.DataFrame, x: str, y: str, adjust=()) -> float:
    d = d.dropna(subset=[x, y] + [a for a in adjust if a not in ("season", "year")])
    if len(d) < 8:
        return np.nan
    Z = _design(d, adjust)
    ex, ey = _rank_resid(d[x].to_numpy(float), Z), _rank_resid(d[y].to_numpy(float), Z)
    if np.std(ex) == 0 or np.std(ey) == 0:
        return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])


def cb_ci(cal, years, stat, seed, select_cc=True, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    out = np.full(n_boot, np.nan)
    for b in range(n_boot):
        bs = cal.loc[block_indices(cal, years, rng)]
        if select_cc:
            bs = bs[bs.calm_clear]
        out[b] = stat(bs)
    good = out[np.isfinite(out)]
    if len(good) < 0.9 * n_boot:
        return np.nan, np.nan
    return float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5))


def assoc_row(cal, years, x, y, adjust=(), seed=0, select_cc=True, **labels):
    sel = cal[cal.year.isin(years)]
    if select_cc:
        sel = sel[sel.calm_clear]
    st = (lambda d: prho(d, x, y, adjust))
    lo, hi = cb_ci(cal, years, st, seed, select_cc=select_cc)
    n = int(sel.dropna(subset=[x, y]).shape[0])
    return dict(**labels, x=x, y=y, adjust="+".join(adjust) or "none",
                rho=st(sel), ci_low=lo, ci_high=hi, n=n)


def terciles(nights: pd.DataFrame) -> pd.DataFrame:
    cc = nights[nights.calm_clear]
    q1, q2 = cc.warmth.quantile([1 / 3, 2 / 3])
    t = np.select([cc.warmth >= q2, cc.warmth <= q1], ["warm", "cool"], "middle")
    return cc.assign(tercile=t)[["night_date", "tercile", "warmth"]]


def station_table() -> pd.DataFrame:
    return pd.read_csv(F_TRAITS)


# ======================================================================= rc
def sec_rc() -> None:
    """When is the radiation correction applied relative to sunset, and how much
    spread could station-to-station sensor lag create?"""
    n = load_nights()
    sl = load_slots(n)
    w = sl[sl.hbin.between(-2, 9)]
    terc = terciles(n)

    rc_all = w.groupby("hbin").rc.agg(rc_share="mean", n_values="size")
    rc_cc = w[w.night_date.isin(terc.night_date)].groupby("hbin").rc.mean().rename("rc_share_calm_clear")
    rc_tab = rc_all.join(rc_cc).reset_index()
    rc_tab.to_csv(os.path.join(OUT, "rc_share_by_sunset_bin.csv"), index=False)
    pre = rc_tab[(rc_tab.hbin < 0) & (rc_tab.rc_share > 0)]
    put("rc_last_bin_before_sunset_h", float(pre.hbin.max()))
    put("rc_share_at_last_bin", float(pre.loc[pre.hbin.idxmax(), "rc_share"]))
    put("rc_share_at_minus2h", float(rc_tab.loc[rc_tab.hbin == -2.0, "rc_share"].iloc[0]))
    put("rc_values_from_minus1h_to_9h", int(w[(w.hbin >= -1.0)].rc.sum()))
    put("rc_n_values_from_minus1h_to_9h", int((w.hbin >= -1.0).sum()))

    # tercile profiles with all accepted values and with uncorrected values only
    def per_bin_sd(d, min_st):
        g = d.groupby(["night_date", "hbin"]).t_c.agg(sd="std", n="size").reset_index()
        return g[g.n >= min_st]

    rows = []
    for label, d, min_st in [("all_values", w, MIN_ST), ("uncorrected_only", w[w.rc == 0], 25)]:
        g = per_bin_sd(d, min_st).merge(terc, on="night_date")
        prof = g.groupby(["tercile", "hbin"]).agg(sd_mean=("sd", "mean"), n_nights=("sd", "size"),
                                                   median_stations=("n", "median")).reset_index()
        prof["values"] = label
        rows.append(prof)
    prof = pd.concat(rows)
    prof.to_csv(os.path.join(OUT, "rc_tercile_profiles.csv"), index=False)
    a = prof[prof["values"] == "all_values"].pivot(index="hbin", columns="tercile", values="sd_mean")
    gap = (a.warm - a.cool)
    put("gap_warm_cool_minus1h", float(gap.loc[-1.0]))
    put("gap_warm_cool_minus0p25h", float(gap.loc[-0.25]))
    put("gap_warm_cool_sunset", float(gap.loc[0.0]))
    put("gap_warm_cool_plus1h", float(gap.loc[1.0]))
    put("gap_warm_cool_plus9h", float(gap.loc[9.0]))
    inc = a.diff()
    put("step_at_sunset_warm", float(inc.loc[0.0, "warm"]))
    put("step_at_sunset_cool", float(inc.loc[0.0, "cool"]))
    put("step_at_sunset_middle", float(inc.loc[0.0, "middle"]))
    neigh = inc.loc[[-0.75, -0.5, -0.25, 0.25, 0.5]].abs().mean()
    put("mean_abs_neighbour_step_cool", float(neigh["cool"]))
    put("mean_abs_neighbour_step_warm", float(neigh["warm"]))
    u0 = prof[(prof["values"] == "uncorrected_only")].pivot(index="hbin", columns="tercile", values="median_stations")
    put("uncorrected_only_median_stations_minus2h", float(u0.loc[-2.0].median()))

    # city-mean cooling rate in the first hour after sunset (calm-clear)
    cc = w[w.night_date.isin(terc.night_date)]
    cm = cc.groupby(["night_date", "hbin"]).t_c.mean().unstack()
    rate = -cm.diff(axis=1) * 4.0
    dusk_rate = rate[[c for c in rate.columns if 0.25 <= c <= 1.0]].mean(axis=1).rename("dusk_rate")
    tt = terc.merge(dusk_rate.reset_index(), on="night_date")
    med = tt.groupby("tercile").dusk_rate.median()
    for t in med.index:
        put(f"dusk_cooling_rate_median_{t}", float(med[t]))
    put("rho_warmth_dusk_rate", float(stats.spearmanr(tt.warmth, tt.dusk_rate).statistic))

    # partial association controlling for the city-mean dusk cooling rate
    cal = calendar(n, dusk_rate.reset_index())
    out = []
    k = 0
    for pname, yrs in PERIODS.items():
        for adj in [(), ("dusk_rate",), ("dusk_rate", "day_rad_wm2")]:
            out.append(assoc_row(cal, yrs, "warmth", "dusk_0_1", adj, SEED + 1000 + k, period=pname))
            k += 1
    pr = pd.DataFrame(out)
    pr.to_csv(os.path.join(OUT, "rc_partial_on_cooling_rate.csv"), index=False)
    for _, r in pr.iterrows():
        key = f"dusk_rho_{r.period}_{r.adjust}".replace("+", "_")
        put(key, r.rho); put(key + "_lo", r.ci_low); put(key + "_hi", r.ci_high)

    # empirical lag simulation: add station-specific lags to the calm-clear records
    lag_simulation(sl[sl.night_date.isin(terc.night_date)], terc, n)
    save_numbers()


def lag_simulation(sl: pd.DataFrame, terc: pd.DataFrame, nights: pd.DataFrame,
                   sigmas=(10.0, 20.0, 30.0), n_draw: int = int(os.environ.get("REV_N_LAG", "50"))) -> None:
    stations = np.sort(sl.locationID.unique())
    sidx = {s: i for i, s in enumerate(stations)}
    data = []
    for nd, g in sl.groupby("night_date"):
        times = np.sort(g.loc_ts.unique())
        step = np.diff(times).astype("timedelta64[s]").astype(float)
        if not np.allclose(step, 900.0):
            raise RuntimeError(f"irregular slot grid on {nd}")
        tix = {t: i for i, t in enumerate(times)}
        M = np.full((len(stations), len(times)), np.nan)
        M[g.locationID.map(sidx).to_numpy(), g.loc_ts.map(tix).to_numpy()] = g.t_c.to_numpy()
        u = (times - g.sunset_local.iloc[0].to_datetime64()).astype("timedelta64[s]").astype(float) / 3600.0
        data.append((nd, M, u))
    tmap = terc.set_index("night_date").tercile

    def metrics(lags_min: np.ndarray) -> dict:
        dusk, at0 = {}, {}
        for nd, M, u in data:
            if lags_min is None:
                Ms = M
            else:
                idx = np.arange(M.shape[1])[None, :] - lags_min[:, None] / 15.0
                i0 = np.floor(idx).astype(int)
                f = idx - i0
                ok = (i0 >= 0) & (i0 + 1 < M.shape[1])
                i0c = np.clip(i0, 0, M.shape[1] - 2)
                a = np.take_along_axis(M, i0c, axis=1)
                b = np.take_along_axis(M, i0c + 1, axis=1)
                Ms = np.where(ok, (1 - f) * a + f * b, np.nan)
            cnt = np.sum(np.isfinite(Ms), axis=0)
            sd = np.nanstd(Ms, axis=0, ddof=1)
            sd[cnt < MIN_ST] = np.nan
            m = (u >= 0) & (u <= 1)
            dusk[nd] = np.nanmean(sd[m]) if np.isfinite(sd[m]).sum() >= 3 else np.nan
            j = np.argmin(np.abs(u))
            at0[nd] = sd[j] if abs(u[j]) <= 0.125 else np.nan
        d = pd.DataFrame({"dusk": pd.Series(dusk), "at0": pd.Series(at0)})
        d["tercile"] = tmap.reindex(d.index).values
        d = d.join(nights.set_index("night_date")[["warmth", "year"]])
        gt = d.groupby("tercile").at0.mean()
        res = {"warm_at0": gt["warm"], "cool_at0": gt["cool"], "gap_at0": gt["warm"] - gt["cool"],
               "dusk_mean": d.dusk.mean()}
        for pname, yrs in [("2020-2023", DEV), ("2024-2025", EVAL)]:
            s = d[d.year.isin(yrs)].dropna(subset=["dusk", "warmth"])
            res[f"rho_{pname}"] = float(stats.spearmanr(s.warmth, s.dusk).statistic)
        return res

    base = metrics(None)
    rng = np.random.default_rng(SEED + 77)
    rows = [dict(sigma_min=0.0, draw=-1, **base)]
    for s in sigmas:
        for k in range(n_draw):
            lags = rng.normal(0.0, s, len(stations))
            rows.append(dict(sigma_min=s, draw=k, **metrics(lags)))
    r = pd.DataFrame(rows)
    for c in ["warm_at0", "cool_at0", "gap_at0", "dusk_mean"]:
        r[f"d_{c}"] = r[c] - base[c]
    r.to_csv(os.path.join(OUT, "rc_lag_simulation.csv"), index=False)
    put("lagsim_base_gap_at_sunset", base["gap_at0"])
    for s in sigmas:
        q = r[r.sigma_min == s]
        tag = f"lagsim_sigma{int(s)}"
        put(tag + "_d_warm_at0_mean", float(q.d_warm_at0.mean()))
        put(tag + "_d_cool_at0_mean", float(q.d_cool_at0.mean()))
        put(tag + "_d_gap_mean", float(q.d_gap_at0.mean()))
        put(tag + "_d_gap_p025", float(q.d_gap_at0.quantile(.025)))
        put(tag + "_d_gap_p975", float(q.d_gap_at0.quantile(.975)))
        for pname in ["2020-2023", "2024-2025"]:
            put(f"{tag}_rho_{pname}_min", float(q[f"rho_{pname}"].min()))
            put(f"{tag}_rho_{pname}_max", float(q[f"rho_{pname}"].max()))


# =================================================================== warmth
def sec_warmth() -> None:
    """warmth measures that do not use the night itself."""
    n = load_nights()
    sl = load_slots(n)
    t_ss = sl[sl.hbin.between(-0.25, 0.25)].groupby("night_date").t_c.mean().rename("t_sunset")
    cal = calendar(n, t_ss.reset_index())
    defs = {"warmth": "mean of station night minima (original)",
            "day_max_t_c": "MeteoSwiss daytime maximum, 08-20 (three stations)",
            "t_sunset": "network city mean at sunset"}
    cc = cal[cal.calm_clear]
    cor = cc[list(defs) + ["day_rad_wm2"]].corr("spearman")
    cor.to_csv(os.path.join(OUT, "warmth_definitions_correlation.csv"))
    put("rho_warmth_daymax_cc", float(cor.loc["warmth", "day_max_t_c"]))
    put("rho_warmth_tsunset_cc", float(cor.loc["warmth", "t_sunset"]))
    put("rho_daymax_dayrad_cc", float(cor.loc["day_max_t_c", "day_rad_wm2"]))
    rows, k = [], 0
    for x in defs:
        for adj in [(), ("day_rad_wm2",), ("day_rad_wm2", "season", "year")]:
            for pname, yrs in [("2020-2023", DEV), ("2024-2025", EVAL)]:
                rows.append(assoc_row(cal, yrs, x, "dusk_0_1", adj, SEED + 2000 + k,
                                      period=pname, definition=defs[x]))
                k += 1
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "warmth_alternative_associations.csv"), index=False)
    for _, q in r.iterrows():
        key = f"warmthalt_{q.x}_{q.period}_{q.adjust}".replace("+", "_")
        put(key, q.rho); put(key + "_lo", q.ci_low); put(key + "_hi", q.ci_high)

    # effect in degrees: all nights with a complete dusk window
    base = ["day_rad_wm2", "clearness_wm2", "night_wind_ms", "night_rh_pct"]

    def coefs(d: pd.DataFrame, x: str) -> np.ndarray:
        d = d.dropna(subset=["dusk_0_1", x] + base)
        X = [np.ones(len(d)), d[x].to_numpy(float)]
        for c in base:
            v = d[c].to_numpy(float)
            X.append((v - v.mean()) / v.std(ddof=0))
        s = (d.doy.to_numpy(float) - 196.5) / 30.0
        X += [s, s ** 2]
        dm = pd.get_dummies(d.year.astype(int).astype(str), drop_first=True, dtype=float)
        X += [dm[c].to_numpy() for c in dm.columns]
        b = np.linalg.lstsq(np.column_stack(X), d.dusk_0_1.to_numpy(float), rcond=None)[0]
        return np.r_[b[1], b[2:2 + len(base)]], len(d), d[x].std(ddof=0)

    eff = []
    for j, x in enumerate(defs):
        est, nn, sdx = coefs(cal, x)
        rng = np.random.default_rng(SEED + 2100 + j)
        bs = []
        for _ in range(N_BOOT):
            bs.append(coefs(cal.loc[block_indices(cal, ALL, rng)], x)[0])
        bs = np.asarray(bs)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        eff.append(dict(definition=defs[x], x=x, n=nn, per_degC=est[0], per_degC_lo=lo[0], per_degC_hi=hi[0],
                        sd_x=sdx, per_sd=est[0] * sdx, per_sd_lo=lo[0] * sdx, per_sd_hi=hi[0] * sdx,
                        **{f"per_sd_{c}": est[1 + i] for i, c in enumerate(base)}))
    e = pd.DataFrame(eff)
    e.to_csv(os.path.join(OUT, "warmth_effect_in_degrees.csv"), index=False)
    for _, q in e.iterrows():
        for c in ["per_degC", "per_degC_lo", "per_degC_hi", "sd_x", "per_sd", "per_sd_lo", "per_sd_hi"]:
            put(f"warmtheff_{q.x}_{c}", q[c])
        put(f"warmtheff_{q.x}_n", int(q.n))
        wv = [q[f"per_sd_{c}"] for c in base]
        put(f"warmtheff_{q.x}_weather_abs_min", float(np.min(np.abs(wv))))
        put(f"warmtheff_{q.x}_weather_abs_max", float(np.max(np.abs(wv))))
    save_numbers()


# ===================================================================== spec
def preferred_paired_difference(cal):
    """Compare the two warmth associations on identical nights and bootstrap blocks."""
    controls = ("day_rad_wm2", "clearness_wm2")
    columns = ["warmth", "dusk_0_1", "sd_tmin_c", *controls]

    def contrast(sample):
        paired = sample.dropna(subset=columns)
        return (prho(paired, "warmth", "dusk_0_1", controls)
                - prho(paired, "warmth", "sd_tmin_c", controls))

    selected = cal.loc[cal.calm_clear].dropna(subset=columns)
    lo, hi = cb_ci(cal, sorted(cal.year.unique()), contrast, SEED + 3100)
    put("pref_paired_n", len(selected))
    put("pref_paired_difference", contrast(selected))
    put("pref_paired_lo", lo)
    put("pref_paired_hi", hi)


def sec_spec() -> None:
    """a stated preferred adjustment (daytime radiation and clearness)."""
    n = load_nights()
    cal = calendar(n)
    preferred_paired_difference(cal)
    sc = pd.read_csv(F_SPEC)
    g = sc.groupby("adjustment_set").rho.agg(median="median", share_positive=lambda v: (v > 0).mean(),
                                              minimum="min", maximum="max", n="size").reset_index()
    g.to_csv(os.path.join(OUT, "spec_group_medians.csv"), index=False)
    put("spec_group_median_min", float(g["median"].min()))
    put("spec_group_median_max", float(g["median"].max()))
    put("spec_n_group_medians_positive", int((g["median"] > 0).sum()))
    put("spec_n_groups", int(len(g)))
    rows, k = [], 0
    adjs = [(), ("day_rad_wm2", "clearness_wm2"), ("day_rad_wm2", "clearness_wm2", "night_wind_ms")]
    for sample, cc in [("all nights", False), ("calm-clear nights", True)]:
        for pname, yrs in PERIODS.items():
            for adj in adjs:
                rows.append(assoc_row(cal, yrs, "warmth", "sd_tmin_c", adj, SEED + 3000 + k,
                                      select_cc=cc, period=pname, sample=sample, response="SD of night minima"))
                k += 1
    for pname, yrs in PERIODS.items():
        for adj in adjs:
            rows.append(assoc_row(cal, yrs, "warmth", "dusk_0_1", adj, SEED + 3000 + k,
                                  select_cc=True, period=pname, sample="calm-clear nights",
                                  response="SD in first hour after sunset"))
            k += 1
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "spec_preferred_adjustment.csv"), index=False)
    for _, q in r.iterrows():
        key = f"pref_{'min' if q.y == 'sd_tmin_c' else 'dusk'}_{'cc' if 'calm' in q['sample'] else 'all'}_{q.period}_{q.adjust}".replace("+", "_")
        put(key, q.rho); put(key + "_lo", q.ci_low); put(key + "_hi", q.ci_high); put(key + "_n", int(q.n))
    save_numbers()


# ==================================================================== delay
def km_median(g: pd.DataFrame) -> float:
    risk, surv = len(g), 1.0
    for t, at in g.groupby("delay", sort=True):
        ev = int((~at.censored).sum())
        surv *= 1.0 - ev / risk
        if surv <= 0.5 + 1e-12:
            return float(t)
        risk -= len(at)
    return float("nan")


def cooling_records(sl: pd.DataFrame, hot, thr: float, tr: pd.DataFrame):
    """Replicates the 22 degC procedure of v3_26 ``ventilation``."""
    h = sl[sl.night_date.isin(hot) & (sl.hbin >= 0)]
    below = h[h.t_c < thr].groupby(["night_date", "locationID"]).hbin.min()
    seen = h.groupby(["night_date", "locationID"]).hbin.agg(["max", "size"])
    seen = seen[seen["size"] >= 30]
    dd = seen.join(below.rename("first_below"), how="left")
    dd["censored"] = dd.first_below.isna()
    dd["delay"] = dd.first_below.fillna(dd["max"])
    st = dd.groupby("locationID").agg(median_delay=("delay", "median"),
                                      share_censored=("censored", "mean"), n=("delay", "size")).reset_index()
    st = st[st.n >= 20].merge(tr[["locationID", "bldg_frac", "canopy", "elevation"]], on="locationID")
    dd = dd[dd.index.get_level_values("locationID").isin(st.locationID)].copy()
    km = dd.groupby(level="locationID").apply(km_median)
    st["km_median_delay"] = st.locationID.map(km)
    return dd, st


def sec_delay() -> None:
    """what drives the delay, its uncertainty, and thresholds."""
    n = load_nights()
    tr = station_table()
    sl = load_slots(n)
    sl = sl[sl.hbin >= -0.25]
    at_ss = sl[sl.hbin.between(-0.25, 0.25)].groupby("night_date").t_c.mean()
    hot = at_ss[at_ss >= 25.0].index
    put("delay_hot_evenings", int(len(hot)))

    # threshold curve 20-24 degC
    rows, recs = [], {}
    for thr in [20.0, 21.0, 22.0, 23.0, 24.0]:
        dd, st = cooling_records(sl, hot, thr, tr)
        recs[thr] = (dd, st)
        qb = pd.qcut(st.bldg_frac, 4, labels=False)
        qmap = dict(zip(st.locationID, qb))
        dd["quartile"] = dd.index.get_level_values("locationID").map(qmap)
        km_lo = st.km_median_delay[qb == 0]
        km_hi = st.km_median_delay[qb == 3]
        rows.append(dict(threshold_c=thr, n_station_nights=len(dd), n_stations=len(st),
                         share_censored=dd.censored.mean(),
                         censored_least_built=dd.loc[dd.quartile == 0, "censored"].mean(),
                         censored_most_built=dd.loc[dd.quartile == 3, "censored"].mean(),
                         capped_median_least_built=st.median_delay[qb == 0].median(),
                         capped_median_most_built=st.median_delay[qb == 3].median(),
                         km_undefined_stations=int(st.km_median_delay.isna().sum()),
                         km_median_least_built=km_lo.median() if km_lo.notna().all() else np.nan,
                         km_median_most_built=km_hi.median() if km_hi.notna().all() else np.nan,
                         rho_bldg_capped=stats.spearmanr(st.bldg_frac, st.median_delay).statistic))
    th = pd.DataFrame(rows)
    th.to_csv(os.path.join(OUT, "delay_threshold_curve.csv"), index=False)
    for _, q in th.iterrows():
        t = int(q.threshold_c)
        for c in ["share_censored", "censored_most_built", "capped_median_least_built",
                  "capped_median_most_built", "km_undefined_stations", "rho_bldg_capped",
                  "km_median_least_built", "km_median_most_built"]:
            put(f"delay{t}_{c}", q[c])

    # check against the stored 22 degC records
    pub = pd.read_csv(P("outputs_revision", "rev_cooling_records_22c.csv"))
    dd22, st22 = recs[22.0]
    put("delay22_records_match_reference", bool(len(pub) == len(dd22) and
        np.allclose(np.sort(pub.delay.to_numpy()), np.sort(dd22.delay.to_numpy()))))

    # decomposition at 22 degC: starting temperature vs cooling speed
    hsl = sl[sl.night_date.isin(hot)]
    t0 = hsl[hsl.hbin.between(-0.25, 0.25)].groupby(["night_date", "locationID"]).t_c.mean().rename("t_ss")
    t3 = hsl[hsl.hbin.between(2.75, 3.25)].groupby(["night_date", "locationID"]).t_c.mean().rename("t_3h")
    post = hsl[hsl.hbin >= 0].join(t0, on=["night_date", "locationID"])
    drop3 = post[post.t_c <= post.t_ss - 3.0].groupby(["night_date", "locationID"]).hbin.min().rename("t_drop3")
    rec = dd22.join(t0).join(t3).join(drop3)
    rec["rate_0_3"] = (rec.t_ss - rec.t_3h) / 3.0
    rec = rec.reset_index()
    put("delay22_share_no_3K_drop", float(rec.t_drop3.isna().mean()))
    S = rec.groupby("locationID").agg(delay=("delay", "median"), t_ss=("t_ss", "median"),
                                      rate=("rate_0_3", "median"), drop3=("t_drop3", "median"),
                                      censored=("censored", "mean")).reset_index()
    S = S.merge(tr[["locationID", "bldg_frac", "canopy", "elevation"]], on="locationID")
    S["quartile"] = pd.qcut(S.bldg_frac, 4, labels=False)
    S.to_csv(os.path.join(OUT, "delay_station_decomposition.csv"), index=False)
    qt = S.groupby("quartile")[["delay", "t_ss", "rate", "drop3", "censored"]].median()
    qt.to_csv(os.path.join(OUT, "delay_quartile_decomposition.csv"))
    for q, lab in [(0, "least"), (3, "most")]:
        for c in ["delay", "t_ss", "rate", "drop3"]:
            put(f"delay22_{lab}_built_{c}", float(qt.loc[q, c]))
    for c in ["delay", "t_ss", "rate", "drop3"]:
        put(f"delay22_rho_bldg_{c}", float(stats.spearmanr(S.bldg_frac, S[c]).statistic))
    put("delay22_rho_delay_tss", float(stats.spearmanr(S.delay, S.t_ss).statistic))
    put("delay22_rho_delay_rate", float(stats.spearmanr(S.delay, S.rate).statistic))
    rz = stats.rankdata(S.t_ss)
    Z = np.column_stack([np.ones(len(S)), rz])
    ea = _rank_resid(S.bldg_frac.to_numpy(float), Z)
    eb = _rank_resid(S.delay.to_numpy(float), Z)
    put("delay22_partial_rho_bldg_delay_given_tss", float(np.corrcoef(ea, eb)[0, 1]))

    # calendar-block bootstrap over hot evenings, and station bootstrap for rho
    cal = T.jja_calendar()
    groups = {k: g for k, g in rec.groupby("night_date")}
    quart = dict(zip(S.locationID, S.quartile))
    bf = S.set_index("locationID").bldg_frac
    rng = np.random.default_rng(SEED + 5000)
    out = []
    for _ in range(N_BOOT):
        nd = cal.night_date.to_numpy()[block_indices(cal, ALL, rng)]
        parts = [groups[x] for x in nd if x in groups]
        bs = pd.concat(parts, ignore_index=True)
        m = bs.groupby("locationID")[["delay", "t_ss", "rate_0_3"]].median().rename(columns={"rate_0_3": "rate"})
        m = m[m.index.isin(S.locationID)]
        qq = pd.Series(quart).reindex(m.index)
        out.append(dict(rho=stats.spearmanr(bf.reindex(m.index), m.delay).statistic,
                        least=m.delay[qq == 0].median(), most=m.delay[qq == 3].median(),
                        diff=m.delay[qq == 3].median() - m.delay[qq == 0].median(),
                        tss_diff=m.t_ss[qq == 3].median() - m.t_ss[qq == 0].median(),
                        rate_diff=m.rate[qq == 3].median() - m.rate[qq == 0].median()))
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(OUT, "delay_bootstrap_nights.csv"), index=False)
    for c in o.columns:
        put(f"delay22_boot_{c}_lo", float(o[c].quantile(.025)))
        put(f"delay22_boot_{c}_hi", float(o[c].quantile(.975)))
    rng = np.random.default_rng(SEED + 5100)
    rr = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(S), len(S))
        rr.append(stats.spearmanr(S.bldg_frac.to_numpy()[i], S.delay.to_numpy()[i]).statistic)
    put("delay22_rho_bldg_station_boot_lo", float(np.nanpercentile(rr, 2.5)))
    put("delay22_rho_bldg_station_boot_hi", float(np.nanpercentile(rr, 97.5)))
    save_numbers()


# =================================================================== regime
def era5_night_cloud() -> pd.Series:
    parts = []
    for f in sorted(glob.glob(os.path.join(BASE, "data_external", "era5_pinned",
                                           "openmeteo_era5_zurich_*.json"))):
        with open(f) as fh:
            h = json.load(fh)["hourly"]
        parts.append(pd.DataFrame({"t": pd.to_datetime(h["time"], utc=True),
                                   "cc": pd.to_numeric(pd.Series(h["cloud_cover"]), errors="coerce")}))
    e = pd.concat(parts).groupby("t").cc.mean().reset_index()
    loc = e.t.dt.tz_convert("Europe/Zurich").dt.tz_localize(None)
    e["hour"] = loc.dt.hour
    day = loc.dt.normalize()
    e["night_date"] = day.where(loc.dt.hour >= 20, day - pd.Timedelta(days=1))
    e = e[(e.hour >= 20) | (e.hour < 8)]
    return e.groupby("night_date").cc.mean().rename("era5_cloud")


def sec_regime() -> None:
    """alternative calm-clear definitions."""
    n = load_nights()
    syn = pd.read_csv(F_SMN, usecols=["station_abbr", "timestamp_utc", "fkl010h0"])
    ts = pd.to_datetime(syn.timestamp_utc, utc=True).dt.tz_convert("Europe/Zurich").dt.tz_localize(None)
    syn["night_date"] = ts.dt.normalize().where(ts.dt.hour >= 20, ts.dt.normalize() - pd.Timedelta(days=1))
    syn = syn[(ts.dt.hour >= 20) | (ts.dt.hour < 8)]
    ws = syn.groupby(["night_date", "station_abbr"]).fkl010h0.mean().unstack()
    study_corr = ws.reindex(n.night_date).corr(method="spearman")
    put("wind_station_corr_min", float(study_corr.where(~np.eye(3, dtype=bool)).min().min()))
    put("wind_station_corr_max", float(study_corr.where(~np.eye(3, dtype=bool)).max().max()))
    n = n.merge(ws.add_prefix("wind_").reset_index(), on="night_date", how="left")
    n = n.merge(era5_night_cloud().reset_index(), on="night_date", how="left")
    dev = n.year <= 2023

    def z(x):
        return (x - x[dev].mean()) / x[dev].std()
    zc, zw = z(n.clearness_wm2), -z(n.night_wind_ms)
    defs = {
        "Main index (clearness and calmness, equal weights)": (zc + zw) / 2,
        "Clearness only": zc,
        "Calmness only": zw,
        "Clearness weighted 2:1": (2 * zc + zw) / 3,
        "Calmness weighted 2:1": (zc + 2 * zw) / 3,
        "Wind from Zurich-Fluntern only": (zc - z(n.wind_SMA)) / 2,
        "Wind from Kloten and Affoltern only": (zc - z((n.wind_KLO + n.wind_REH) / 2)) / 2,
        "ERA5 cloud cover instead of longwave clearness": (-z(n.era5_cloud) + zw) / 2,
    }
    base = None
    rows, k = [], 0
    for name, idx in defs.items():
        thr = np.nanquantile(idx[dev], 2 / 3)
        cc = (idx >= thr).fillna(False)
        if base is None:
            base = cc.copy()
            put("regime_main_reproduced", bool((cc == n.calm_clear).all()))
        m = n.assign(calm_clear=cc)
        cal = calendar(m)
        for pname, yrs in [("2020-2023", DEV), ("2024-2025", EVAL)]:
            r = assoc_row(cal, yrs, "warmth", "dusk_0_1", (), SEED + 6000 + k, period=pname, definition=name)
            r["n_shared_with_main"] = int((cc & base & m.year.isin(yrs)).sum())
            rows.append(r)
            k += 1
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "regime_definitions.csv"), index=False)
    alt = r[~r.definition.str.startswith("Main index")]
    put("regime_alt_rho_min", float(alt.rho.min()))
    put("regime_alt_rho_max", float(alt.rho.max()))
    put("regime_alt_ci_low_min", float(alt.ci_low.min()))
    put("regime_n_definitions_alt", int(alt.definition.nunique()))
    save_numbers()


# ================================================================= coverage
def sec_coverage() -> None:
    """station-night and night completeness rules."""
    n = load_nights()
    sl = pd.read_parquet(F_SLOTS)
    sl["night_date"] = pd.to_datetime(sl.night_date)
    end = pd.to_datetime(sl.loc_ts) + pd.Timedelta(minutes=7.5)
    h = end.dt.hour
    win = sl[(h >= 20) | (h < 8)]
    g = win.groupby(["night_date", "locationID"]).t_c.agg(cnt="size", tmin="min").reset_index()
    put("cov_station_nights_any", int(len(g)))
    base_valid = g[g.cnt >= 24]
    per_night = base_valid.groupby("night_date").size()
    put("cov_nights_total", int(per_night.size))
    excl = per_night[per_night < 70]
    put("cov_nights_excluded_baseline", int(len(excl)))
    put("cov_excluded_dates", [str(d.date()) for d in excl.index])
    put("cov_excluded_min_stations", int(excl.min()) if len(excl) else None)
    put("cov_excluded_max_stations", int(excl.max()) if len(excl) else None)
    kept = base_valid[base_valid.night_date.isin(per_night[per_night >= 70].index)]
    put("cov_station_nights_baseline", int(len(kept)))
    put("cov_share_complete_48", float((kept.cnt == 48).mean()))
    w_base = kept.groupby("night_date").tmin.mean()
    chk = n.set_index("night_date").warmth.reindex(w_base.index)
    put("cov_baseline_warmth_max_abs_diff_vs_reference", float((w_base - chk).abs().max()))

    rows, k = [], 0
    for rule in [12, 24, 36, 48]:
        valid = g[g.cnt >= rule]
        cnt_n = valid.groupby("night_date").size()
        for nrule in [60, 70, 80]:
            keep = cnt_n[cnt_n >= nrule].index
            wv = valid[valid.night_date.isin(keep)].groupby("night_date").tmin.mean().rename("warmth_alt")
            j = pd.concat([w_base.rename("w0"), wv], axis=1).dropna()
            m = n[n.night_date.isin(keep)].drop(columns=["warmth"]).merge(wv.reset_index(), on="night_date")
            m = m.rename(columns={"warmth_alt": "warmth"})
            cal = calendar(m)
            row = dict(station_night_rule=f">={rule}/48", night_rule=f">={nrule}/93 stations",
                       n_nights=int(len(keep)), n_calm_clear=int(m.calm_clear.sum()),
                       rho_warmth_vs_main=float(stats.spearmanr(j.w0, j.warmth_alt).statistic),
                       mean_abs_diff_warmth_c=float((j.w0 - j.warmth_alt).abs().mean()))
            for pname, yrs in [("2020-2023", DEV), ("2024-2025", EVAL)]:
                a = assoc_row(cal, yrs, "warmth", "dusk_0_1", (), SEED + 7000 + k)
                k += 1
                row[f"rho_{pname}"] = a["rho"]; row[f"lo_{pname}"] = a["ci_low"]; row[f"hi_{pname}"] = a["ci_high"]
            rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "coverage_rules.csv"), index=False)
    alt = r[~((r.station_night_rule == ">=24/48") & (r.night_rule == ">=70/93 stations")) & (r.n_nights >= 100)]
    put("cov_n_combinations_reported", int(len(alt)))
    put("cov_alt_rho_dev_min", float(alt["rho_2020-2023"].min()))
    put("cov_alt_rho_dev_max", float(alt["rho_2020-2023"].max()))
    put("cov_alt_rho_eval_min", float(alt["rho_2024-2025"].min()))
    put("cov_alt_rho_eval_max", float(alt["rho_2024-2025"].max()))
    put("cov_alt_warmth_rho_min", float(alt.rho_warmth_vs_main.min()))
    put("cov_alt_nights_min", int(alt.n_nights.min()))
    put("cov_alt_nights_max", int(alt.n_nights.max()))
    put("cov_alt_lo_min", float(alt[["lo_2020-2023", "lo_2024-2025"]].min().min()))
    save_numbers()


# =============================================================== GP helpers
def load_targets() -> pd.DataFrame:
    return pd.read_csv(F_TARGETS)


def load_grid() -> pd.DataFrame:
    g = pd.read_csv(F_GRID)
    gp = pd.read_csv(F_GRIDGP)[["recordid", "gp_adjusted_mean_night_min_c",
                                "gp_adjusted_mean_night_min_c_sd", "idw2_adjusted_mean_night_min_c"]]
    return g.merge(gp, on="recordid", validate="one_to_one")


def cv_partitions(coords_km: np.ndarray, ids: np.ndarray):
    from sklearn.cluster import KMeans
    out = []
    for r in range(sp.N_CV_REPEATS):
        lab = KMeans(n_clusters=sp.N_BLOCKS, n_init=1, random_state=SEED + r).fit_predict(coords_km)
        out.append((r, lab, sp.partition_signature(lab, ids)))
    return out


def gp_cv(y, se, coords_km, parts, X=None) -> pd.DataFrame:
    """Spatial-block CV of a GP with an optional linear trend in covariates X
    (regression kriging; trend fitted on training stations only)."""
    import statsmodels.api as sm
    rows = []
    for r, lab, sig in parts:
        pred = np.full(len(y), np.nan)
        psd = np.full(len(y), np.nan)
        for f in range(sp.N_BLOCKS):
            tr_, te = lab != f, lab == f
            if X is None:
                resid, trend_te, trend_var = y[tr_], 0.0, 0.0
            else:
                Xd = sm.add_constant(X[tr_], has_constant="add")
                ols = sm.OLS(y[tr_], Xd).fit()
                resid = y[tr_] - ols.fittedvalues
                pr = ols.get_prediction(sm.add_constant(X[te], has_constant="add"))
                trend_te, trend_var = pr.predicted_mean, pr.se_mean ** 2
            m = sp.fit_gp(coords_km[tr_], resid, se[tr_], seed=(SEED + r) * 100 + f, restarts=sp.CV_MODEL_RESTARTS)
            mu, sd = m.predict(coords_km[te], return_std=True)
            pred[te] = mu + trend_te
            psd[te] = np.sqrt(sd ** 2 + trend_var)
        lo, hi = pred - 1.96 * psd, pred + 1.96 * psd
        vsd = np.sqrt(psd ** 2 + se ** 2)
        rows.append(dict(repeat=r, signature=sig,
                         r2=1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2),
                         rmse=float(np.sqrt(np.mean((y - pred) ** 2))),
                         rho=float(stats.spearmanr(y, pred).statistic),
                         coverage=float(np.mean((y >= lo) & (y <= hi))),
                         coverage_target_aug=float(np.mean(np.abs(y - pred) <= 1.96 * vsd)),
                         width=float(np.mean(hi - lo))))
    return pd.DataFrame(rows)


def summarise_cv(df: pd.DataFrame, label: str) -> dict:
    out = {"model": label}
    for c in ["r2", "rmse", "rho", "coverage", "coverage_target_aug", "width"]:
        out[c] = float(df[c].median())
        out[c + "_q025"] = float(df[c].quantile(.025))
        out[c + "_q975"] = float(df[c].quantile(.975))
    out["distinct_partitions"] = int(df.signature.nunique())
    return out


# ===================================================================== gpse
def sec_gpse() -> None:
    """sensitivity of the GP to the fixed target standard error."""
    t = load_targets()
    grid = load_grid()
    xy = t[["EKoord", "NKoord"]].to_numpy(float)
    origin = xy.mean(axis=0)
    ck = (xy - origin) / 1000.0
    gk = (grid[["centroid_easting_2056", "centroid_northing_2056"]].to_numpy(float) - origin) / 1000.0
    y = t.adjusted_mean_night_min_c.to_numpy(float)
    se = t.between_summer_se_c.to_numpy(float)
    put("gpse_se_median", float(np.median(se)))
    put("gpse_se_mean", float(np.mean(se)))
    put("gpse_se_max", float(np.max(se)))
    put("gpse_n_stations_le4_summers", int((t.n_summers <= 4).sum()))
    parts = cv_partitions(ck, t.locationID.to_numpy(str))
    base_top = None
    rows = []
    for fac in [0.0, 0.5, 1.0, 2.0, 3.0]:
        s = se * fac
        cv = summarise_cv(gp_cv(y, s, ck, parts), f"SE x {fac:g}")
        m = sp.fit_gp(ck, y, s, seed=SEED, restarts=sp.FULL_MODEL_RESTARTS)
        ks = sp.summarize_kernel(m, y)
        mu, sd = m.predict(gk, return_std=True)
        top = screen.top_k_mask(mu, 0.10)
        if fac == 1.0:
            base_top = top
            put("gpse_full_fit_reproduces_reference_max_abs",
                float(np.max(np.abs(mu - grid.gp_adjusted_mean_night_min_c.to_numpy()))))
        cv.update(factor=fac, white_noise_sd_c=ks.white_noise_sd_c, length_scale_km=ks.length_scale_km,
                  grid_mean_sd_c=float(sd.mean()), grid_mean_width_c=float(3.92 * sd.mean()),
                  _top=top)
        rows.append(cv)
    for r in rows:
        r["top10_overlap_with_SEx1"] = int((r.pop("_top") & base_top).sum())
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "gp_se_sensitivity.csv"), index=False)
    for _, q in r.iterrows():
        tag = f"gpse_x{q.factor:g}".replace(".", "p")
        for c in ["r2", "coverage", "width", "white_noise_sd_c", "grid_mean_width_c", "top10_overlap_with_SEx1"]:
            put(f"{tag}_{c}", q[c])
    save_numbers()


# ==================================================================== covgp
def prepared_spatial_samples(file, e, n, columns):
    table = pd.read_csv(file, float_precision="round_trip").set_index(LV95, verify_integrity=True)
    coordinates = pd.MultiIndex.from_arrays([e, n], names=LV95)
    missing = coordinates.difference(table.index)
    if len(missing):
        raise ValueError(f"{file} is missing {len(missing)} requested LV95 points")
    return table.loc[coordinates, columns].reset_index(drop=True)


def dem_sampler():
    """Return a function giving the mean elevation within radius r (m) of LV95
    points from the swissALTI3D 2 m tiles, or None if the tiles are absent."""
    if os.path.isfile(F_DEM_SAMPLES):
        def sample_prepared(e, n, r=50.0):
            if r != 50.0:
                raise ValueError("The prepared elevation uses a 50 m radius")
            return prepared_spatial_samples(F_DEM_SAMPLES, e, n, ["elev_dem"]).elev_dem.to_numpy()
        return sample_prepared
    files = sorted(glob.glob(os.path.join(D_DEM, "*.tif")))
    if not files:
        return None
    import rasterio
    from rasterio.windows import from_bounds
    index = {}
    for f in files:
        parts = os.path.basename(f).split("_")[2].split("-")
        index[(int(parts[0]), int(parts[1]))] = f
    cache: dict[str, object] = {}

    def src(f):
        if f not in cache:
            cache[f] = rasterio.open(f)
        return cache[f]

    def sample(e: np.ndarray, nn: np.ndarray, r: float = 50.0) -> np.ndarray:
        out = np.full(len(e), np.nan)
        for i, (x, yv) in enumerate(zip(e, nn)):
            vals = []
            for ex in range(int((x - r) // 1000), int((x + r) // 1000) + 1):
                for ny in range(int((yv - r) // 1000), int((yv + r) // 1000) + 1):
                    f = index.get((ex, ny))
                    if f is None:
                        continue
                    s_ = src(f)
                    w = from_bounds(x - r, yv - r, x + r, yv + r, s_.transform).round_offsets().round_lengths()
                    a = s_.read(1, window=w, boundless=True, fill_value=np.nan).astype(float)
                    if s_.nodata is not None:
                        a[a == s_.nodata] = np.nan
                    tf = s_.window_transform(w)
                    rr, cc = np.mgrid[0:a.shape[0], 0:a.shape[1]]
                    px, py = tf * (cc + 0.5, rr + 0.5)
                    m = (np.hypot(px - x, py - yv) <= r) & np.isfinite(a)
                    vals.append(a[m])
            v = np.concatenate(vals) if vals else np.array([])
            out[i] = v.mean() if v.size else np.nan
        return out
    return sample


def sec_covgp() -> None:
    """a heat map that uses building fraction, canopy (and elevation)."""
    t = load_targets()
    tr = station_table()
    grid = load_grid()
    d = t.merge(tr[["locationID", "bldg_frac", "canopy", "elevation"]], on="locationID")
    xy = d[["EKoord", "NKoord"]].to_numpy(float)
    origin = xy.mean(axis=0)
    ck = (xy - origin) / 1000.0
    gxy = grid[["centroid_easting_2056", "centroid_northing_2056"]].to_numpy(float)
    gk = (gxy - origin) / 1000.0
    y = d.adjusted_mean_night_min_c.to_numpy(float)
    se = d.between_summer_se_c.to_numpy(float)
    parts = cv_partitions(ck, d.locationID.to_numpy(str))
    dem = dem_sampler()
    put("covgp_dem_available", dem is not None)
    if dem is not None:
        d["elev_dem"] = dem(xy[:, 0], xy[:, 1], 50.0)
        grid["elev_dem"] = dem(gxy[:, 0], gxy[:, 1], 50.0)
        put("covgp_rho_station_masl_vs_dem", float(stats.spearmanr(d.elevation, d.elev_dem).statistic))
    variants = {"Coordinates only": None,
                "Trend: building fraction + canopy": ["bldg_frac", "canopy"],
                "Trend: building fraction + canopy + elevation": ["bldg_frac", "canopy",
                                                                  "elev_dem" if dem is not None else "elevation"]}
    rows = []
    for name, cols in variants.items():
        X = None if cols is None else d[cols].to_numpy(float)
        cv = gp_cv(y, se, ck, parts, X)
        rows.append(summarise_cv(cv, name))
    # trend only (no GP)
    from sklearn.linear_model import LinearRegression
    for name, cols in [("Linear model only: building, canopy, elevation",
                        ["bldg_frac", "canopy", "elev_dem" if dem is not None else "elevation"])]:
        r2s = []
        X = d[cols].to_numpy(float)
        for r, lab, sig in parts:
            pred = np.full(len(y), np.nan)
            for f in range(sp.N_BLOCKS):
                tr_, te = lab != f, lab == f
                pred[te] = LinearRegression().fit(X[tr_], y[tr_]).predict(X[te])
            r2s.append(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
        rows.append(dict(model=name, r2=float(np.median(r2s)), r2_q025=float(np.quantile(r2s, .025)),
                         r2_q975=float(np.quantile(r2s, .975))))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "covgp_cv.csv"), index=False)
    for i, q in res.iterrows():
        put(f"covgp_v{i}_r2", q.r2)
        for c in ["rmse", "coverage", "width", "r2_q025", "r2_q975"]:
            if c in q and pd.notna(q.get(c)):
                put(f"covgp_v{i}_{c}", q[c])

    # map from the best mappable trend model and its effect on the screen
    map_cols = ["bldg_frac", "canopy"] + (["elev_dem"] if dem is not None else [])
    grid_cols = {"bldg_frac": "bldg_footprint_frac_250m_direct", "canopy": "canopy_cover_250m_direct",
                 "elev_dem": "elev_dem"}
    import statsmodels.api as sm
    Xs = sm.add_constant(d[map_cols].to_numpy(float))
    ols = sm.OLS(y, Xs).fit()
    put("covgp_map_covariates", "+".join(map_cols))
    for nm, b in zip(["const"] + map_cols, ols.params):
        put(f"covgp_map_coef_{nm}", float(b))
    resid = y - ols.fittedvalues
    m = sp.fit_gp(ck, resid, se, seed=SEED, restarts=sp.FULL_MODEL_RESTARTS)
    ks = sp.summarize_kernel(m, resid)
    put("covgp_map_resid_length_scale_km", ks.length_scale_km)
    put("covgp_map_resid_range005_km", ks.corr_005_range_km)
    Xg = sm.add_constant(grid[[grid_cols[c] for c in map_cols]].to_numpy(float), has_constant="add")
    mu_r, sd_r = m.predict(gk, return_std=True)
    heat_cov = ols.predict(Xg) + mu_r
    grid["gp_covariate_c"] = heat_cov
    grid[["recordid", "gp_covariate_c"]].to_csv(os.path.join(OUT, "covgp_grid.csv"), index=False)
    put("covgp_rho_with_coordinate_map", float(stats.spearmanr(heat_cov, grid.gp_adjusted_mean_night_min_c).statistic))
    put("covgp_rho_with_building", float(stats.spearmanr(heat_cov, grid.bldg_footprint_frac_250m_direct).statistic))
    put("covgp_range_c", float(np.percentile(heat_cov, 95) - np.percentile(heat_cov, 5)))
    put("coordinate_map_range_c", float(np.percentile(grid.gp_adjusted_mean_night_min_c, 95)
                                   - np.percentile(grid.gp_adjusted_mean_night_min_c, 5)))
    cells = pd.read_csv(F_CELLS)
    g2 = grid.merge(cells[["recordid", "baseline_top10", "stable90"]], on="recordid")
    lens = screen.POPULATION_LENSES["qmargin"]
    base_c = screen.components(g2, "rebuilt_gp", lens)
    alt_c = screen.components(g2, "rebuilt_gp", lens, heat_override=screen.pct_rank(g2.gp_covariate_c))
    top_alt = screen.top_k_mask(screen.score(alt_c, screen.W_MAIN), .1)
    base = g2.baseline_top10.to_numpy(bool)
    stable = g2.stable90.to_numpy(bool)
    put("covgp_screen_overlap_baseline", int((top_alt & base).sum()))
    put("covgp_screen_stable_retained", int((top_alt & stable).sum()))
    put("covgp_screen_n_stable", int(stable.sum()))
    # without the building indicator (avoids counting building fraction twice)
    w_nob = screen.normalise_weights({"heat": .4, "elderly": .3, "cooling": .2, "intensity": 0.0})
    top_nob = screen.top_k_mask(screen.score(alt_c, w_nob), .1)
    put("covgp_screen_noU_overlap_baseline", int((top_nob & base).sum()))
    put("covgp_screen_noU_stable_retained", int((top_nob & stable).sum()))
    save_numbers()


# ================================================================== weights
def sec_weights() -> None:
    """continuous weight sensitivity of the screen."""
    grid = load_grid()
    cells = pd.read_csv(F_CELLS)
    g = grid.merge(cells[["recordid", "baseline_top10", "freq54", "stable90"]], on="recordid")
    c = screen.components(g, "rebuilt_gp", screen.POPULATION_LENSES["qmargin"])
    C = c[list(screen.COMPONENT_NAMES)].to_numpy(float)
    base = g.baseline_top10.to_numpy(bool)
    k = int(np.ceil(0.1 * len(g)))
    assert (screen.top_k_mask(C @ np.array([.4, .3, .2, .1]), .1) == base).all()

    def top(w):
        s = C @ w
        o = np.argsort(-s, kind="mergesort")
        m = np.zeros(len(s), bool)
        m[o[:k]] = True
        return m
    rng = np.random.default_rng(SEED + 8000)
    W = rng.dirichlet(np.ones(4), 10000)
    sel = np.zeros(len(g))
    overlap = np.zeros(len(W))
    for i, w in enumerate(W):
        m = top(w)
        sel += m
        overlap[i] = (m & base).sum()
    F = sel / len(W)
    g["weight_frequency"] = F
    g[["recordid", "baseline_top10", "freq54", "stable90", "weight_frequency"]].to_csv(
        os.path.join(OUT, "weights_cell_frequency.csv"), index=False)
    put("weights_n_draws", int(len(W)))
    put("weights_base_ge90", int((base & (F >= .9)).sum()))
    put("weights_base_ge50", int((base & (F >= .5)).sum()))
    put("weights_base_median_freq", float(np.median(F[base])))
    put("weights_overlap_median", float(np.median(overlap)))
    put("weights_overlap_p05", float(np.quantile(overlap, .05)))
    put("weights_overlap_p95", float(np.quantile(overlap, .95)))
    put("weights_stable81_ge90", int((g.stable90.to_numpy(bool) & (F >= .9)).sum()))
    put("weights_stable81_ge50", int((g.stable90.to_numpy(bool) & (F >= .5)).sum()))
    for j, nm in enumerate(screen.COMPONENT_NAMES):
        put(f"weights_rho_{nm}_with_overlap", float(stats.spearmanr(W[:, j], overlap).statistic))
    put("freq54_base_median", float(g.freq54[base].median()))
    put("freq54_base_q25", float(g.freq54[base].quantile(.25)))
    put("freq54_base_q75", float(g.freq54[base].quantile(.75)))
    put("rho_freq54_weightfreq_base", float(stats.spearmanr(g.freq54[base], F[base]).statistic))
    cor = c.corr("spearman")
    put("screen_rho_heat_building", float(cor.loc["heat", "intensity"]))
    put("screen_rho_heat_older", float(cor.loc["heat", "elderly"]))
    save_numbers()


# =================================================================== traits
def canopy_buffers(e: np.ndarray, nn: np.ndarray, radii=(100, 250, 500), thr=3.0) -> pd.DataFrame:
    if os.path.isfile(F_BUFFER_SAMPLES) and thr == 3.0:
        return prepared_spatial_samples(F_BUFFER_SAMPLES, e, nn, [f"canopy_{r}m" for r in radii])
    import rasterio
    from pyproj import Transformer
    to3857 = Transformer.from_crs(2056, 3857, always_xy=True)
    to2056 = Transformer.from_crs(3857, 2056, always_xy=True)
    out = []
    with rasterio.open(F_CHM) as src:
        tf = src.transform
        rmax = max(radii)
        for x, yv in zip(e, nn):
            mx, my = to3857.transform(x, yv)
            k = int(np.ceil(rmax * 1.6 / tf.a))
            col, row = ~tf * (mx, my)
            col, row = int(col), int(row)
            win = rasterio.windows.Window(col - k, row - k, 2 * k + 1, 2 * k + 1)
            a = src.read(1, window=win, boundless=True, fill_value=255).astype(float)
            rr, cc = np.mgrid[row - k: row + k + 1, col - k: col + k + 1]
            px, py = tf * (cc + 0.5, rr + 0.5)
            lx, ly = to2056.transform(px.ravel(), py.ravel())
            dist = np.hypot(np.asarray(lx) - x, np.asarray(ly) - yv).reshape(a.shape)
            valid = a < 255
            rec = {}
            for r in radii:
                m = (dist <= r) & valid
                rec[f"canopy_{r}m"] = float(np.mean(a[m] >= thr)) if m.any() else np.nan
            out.append(rec)
    return pd.DataFrame(out)


def building_buffers(e: np.ndarray, nn: np.ndarray, radii=(100, 250, 500)) -> pd.DataFrame | None:
    if os.path.isfile(F_BUFFER_SAMPLES):
        return prepared_spatial_samples(F_BUFFER_SAMPLES, e, nn, [f"bldg_{r}m" for r in radii])
    if not os.path.exists(F_BLD):
        return None
    import geopandas as gpd
    from shapely.geometry import Point
    b = gpd.read_file(F_BLD, layer="footprints").to_crs(2056)
    b = b[b.geometry.notna()].copy()
    b["geometry"] = b.geometry.buffer(0)
    sidx = b.sindex
    out = []
    for x, yv in zip(e, nn):
        rec = {}
        for r in radii:
            circ = Point(x, yv).buffer(r, resolution=64)
            cand = b.iloc[list(sidx.query(circ, predicate="intersects"))]
            area = cand.geometry.intersection(circ).union_all().area if len(cand) else 0.0
            rec[f"bldg_{r}m"] = area / circ.area
        out.append(rec)
    return pd.DataFrame(out)


def trait_cv(df: pd.DataFrame, preds, target: str, seeds=range(50), drop_groups=None) -> dict:
    sub = df.dropna(subset=[target] + list(preds))
    X, y = sub[list(preds)].to_numpy(float), sub[target].to_numpy(float)
    coords = sub[["EKoord", "NKoord"]].to_numpy(float)
    full, losses = [], {k: [] for k in (drop_groups or {})}
    for s in seeds:
        b = tm.spatial_blocks(coords, SEED + s)
        r2 = tm.prediction_metrics(y, tm.blocked_predictions(X, y, b))["r2"]
        full.append(r2)
        for gname, cols in (drop_groups or {}).items():
            keep = [i for i, p in enumerate(preds) if p not in cols]
            pred = tm.blocked_predictions(X[:, keep], y, b) if keep else _mean_pred(y, b)
            red = tm.prediction_metrics(y, pred)["r2"]
            losses[gname].append(r2 - red)
    out = {"r2_median": float(np.median(full)), "r2_q05": float(np.quantile(full, .05)),
           "r2_q95": float(np.quantile(full, .95)), "n": int(len(sub))}
    for gname, v in losses.items():
        out[f"loss_{gname}"] = float(np.median(v))
    return out


def _mean_pred(y, b):
    pred = np.full(len(y), np.nan)
    for k in np.unique(b):
        pred[b == k] = y[b != k].mean()
    return pred


def shapley_r2(df, preds, target, seeds=range(50)) -> dict:
    """Shapley decomposition of held-out R2 over the three predictors."""
    from itertools import combinations
    sub = df.dropna(subset=[target] + list(preds))
    X, y = sub[list(preds)].to_numpy(float), sub[target].to_numpy(float)
    coords = sub[["EKoord", "NKoord"]].to_numpy(float)
    blocks = [tm.spatial_blocks(coords, SEED + s) for s in seeds]
    val = {}
    p = len(preds)
    for size in range(p + 1):
        for S in combinations(range(p), size):
            r2 = []
            for b in blocks:
                pred = _mean_pred(y, b) if not S else tm.blocked_predictions(X[:, list(S)], y, b)
                r2.append(tm.prediction_metrics(y, pred)["r2"])
            val[S] = float(np.median(r2))
    from math import factorial
    phi = {}
    for j in range(p):
        tot = 0.0
        for S, v in val.items():
            if j in S:
                continue
            Sj = tuple(sorted(S + (j,)))
            w = factorial(len(S)) * factorial(p - len(S) - 1) / factorial(p)
            tot += w * (val[Sj] - v)
        phi[preds[j]] = tot
    return phi


def station_night_anomalies(n: pd.DataFrame):
    sl = load_slots(n)
    cc = n[n.calm_clear][["night_date", "year"]]
    sl = sl.merge(cc, on="night_date")
    sl = sl[(sl.u >= 0) & (sl.u <= 9)].copy()
    sl["anom"] = sl.t_c - sl.groupby(["night_date", "hbin"]).t_c.transform("mean")
    nights = np.sort(sl.night_date.unique())
    stations = np.sort(sl.locationID.unique())
    bins = np.round(np.arange(0, 9.0001, 0.25), 2)
    a = sl.groupby(["night_date", "locationID", "hbin"]).anom.mean()
    A = np.full((len(nights), len(stations), len(bins)), np.nan)
    ni = {d: i for i, d in enumerate(nights)}
    si = {s: i for i, s in enumerate(stations)}
    bi = {b: i for i, b in enumerate(bins)}
    idx = a.index.to_frame(index=False)
    A[idx.night_date.map(ni).to_numpy(), idx.locationID.map(si).to_numpy(),
      idx.hbin.round(2).map(bi).to_numpy()] = a.to_numpy()
    return A, nights, stations, bins


def traits_from(A, w, bins) -> pd.DataFrame:
    """Weighted (by night multiplicity) mean anomaly profiles -> three traits."""
    W = w[:, None, None] * np.isfinite(A)
    prof = np.nansum(np.nan_to_num(A) * w[:, None, None], axis=0) / np.where(W.sum(0) > 0, W.sum(0), np.nan)
    dusk = np.nanmean(prof[:, (bins >= 0) & (bins <= 1)], axis=1)
    integ = np.array([np.trapezoid(np.nan_to_num(p), bins) if np.isfinite(p).sum() > 30 else np.nan for p in prof])
    tail = bins >= 1.0
    decay = np.array([np.polyfit(bins[tail][np.isfinite(p[tail])], p[tail][np.isfinite(p[tail])], 1)[0]
                      if np.isfinite(p[tail]).sum() >= 4 else np.nan for p in prof])
    return pd.DataFrame({"dusk_anom": dusk, "integ_anom": integ, "decay_tend": decay})


def sec_traits() -> None:
    """grouped importance, fixed partitions, trait uncertainty, buffers."""
    tr = station_table()
    preds = ["elevation", "bldg_frac", "canopy"]
    targets = ["dusk_anom", "integ_anom", "decay_tend"]
    rows = []
    for tg in targets:
        r = trait_cv(tr, preds, tg, drop_groups={"building+canopy": ["bldg_frac", "canopy"],
                                                 "elevation": ["elevation"],
                                                 "building": ["bldg_frac"], "canopy": ["canopy"]})
        phi = shapley_r2(tr, preds, tg)
        r.update({f"shapley_{k}": v for k, v in phi.items()}, target=tg)
        rows.append(r)
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(OUT, "traits_grouped_importance.csv"), index=False)
    for _, q in g.iterrows():
        for c in g.columns:
            if c != "target":
                put(f"traits_{q.target}_{c}", q[c])

    # fixed (deterministic) partition designs
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    coords = tr[["EKoord", "NKoord"]].to_numpy(float)
    z = StandardScaler().fit_transform(coords)
    det = []
    for tg in targets:
        X, y = tr[preds].to_numpy(float), tr[tg].to_numpy(float)
        for kk in [4, 5, 6, 8, 10]:
            b = KMeans(n_clusters=kk, n_init=100, random_state=0).fit_predict(z)
            det.append(dict(target=tg, design=f"k-means, {kk} blocks (fixed)",
                            r2=tm.prediction_metrics(y, tm.blocked_predictions(X, y, b))["r2"]))
        dmat = np.hypot(coords[:, None, 0] - coords[None, :, 0], coords[:, None, 1] - coords[None, :, 1])
        for rad in [0, 1000, 2000, 3000]:
            pred = np.full(len(y), np.nan)
            for i in range(len(y)):
                trn = dmat[i] > rad
                trn[i] = False
                from sklearn.linear_model import RidgeCV
                from sklearn.preprocessing import StandardScaler as SS
                s = SS().fit(X[trn])
                pred[i] = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(s.transform(X[trn]), y[trn]).predict(
                    s.transform(X[[i]]))[0]
            det.append(dict(target=tg, design=f"leave-one-out, exclusion radius {rad/1000:g} km",
                            r2=tm.prediction_metrics(y, pred)["r2"]))
    det = pd.DataFrame(det)
    det.to_csv(os.path.join(OUT, "traits_fixed_partitions.csv"), index=False)
    for tg in targets:
        q = det[det.target == tg]
        put(f"traits_fixed_{tg}_r2_min", float(q.r2.min()))
        put(f"traits_fixed_{tg}_r2_max", float(q.r2.max()))

    # trait uncertainty: calendar-block bootstrap of calm-clear nights
    n = load_nights()
    A, nights_arr, stations, bins = station_night_anomalies(n)
    w1 = np.ones(len(nights_arr))
    t0 = traits_from(A, w1, bins).assign(locationID=stations)
    chk = t0.merge(tr[["locationID"] + targets], on="locationID", suffixes=("", "_pub"))
    for tg in targets:
        put(f"traits_recomputed_rho_{tg}", float(stats.spearmanr(chk[tg], chk[tg + "_pub"]).statistic))
    base = tr.drop(columns=targets).merge(t0, on="locationID")
    cal = T.jja_calendar()
    nindex = {d: i for i, d in enumerate(pd.to_datetime(nights_arr))}
    rng = np.random.default_rng(SEED + 9000)
    nb = int(os.environ.get("REV_N_BOOT_TRAITS", "300"))
    brow = []
    for b in range(nb):
        nd = cal.night_date.to_numpy()[block_indices(cal, ALL, rng)]
        w = np.zeros(len(nights_arr))
        for x in nd:
            i = nindex.get(pd.Timestamp(x))
            if i is not None:
                w[i] += 1
        tb = traits_from(A, w, bins).assign(locationID=stations)
        dfb = tr.drop(columns=targets).merge(tb, on="locationID")
        rec = {"replicate": b}
        for tg in targets:
            rec[tg] = trait_cv(dfb, preds, tg, seeds=range(10))["r2_median"]
        brow.append(rec)
    bdf = pd.DataFrame(brow)
    bdf.to_csv(os.path.join(OUT, "traits_bootstrap_r2.csv"), index=False)
    for tg in targets:
        put(f"traits_boot_{tg}_r2_lo", float(bdf[tg].quantile(.025)))
        put(f"traits_boot_{tg}_r2_hi", float(bdf[tg].quantile(.975)))
        put(f"traits_boot_{tg}_r2_median", float(bdf[tg].median()))
        put(f"traits_base_recomputed_{tg}_r2", trait_cv(base, preds, tg, seeds=range(10))["r2_median"])
    put("traits_boot_n", nb)

    # buffer radius: canopy from CHMv2 (and buildings when available) at station coordinates
    e, nn = tr.EKoord.to_numpy(float), tr.NKoord.to_numpy(float)
    cb = canopy_buffers(e, nn)
    # validate the extraction against the 250 m layer at the matched cell centroids
    grid = pd.read_csv(F_GRID)
    ce, cn = grid.centroid_easting_2056.to_numpy(), grid.centroid_northing_2056.to_numpy()
    j = [int(np.argmin((ce - x) ** 2 + (cn - yv) ** 2)) for x, yv in zip(e, nn)]
    cell_cb = canopy_buffers(ce[j], cn[j], radii=(250,))
    put("canopy_rebuild_rho_vs_layer", float(stats.spearmanr(cell_cb.canopy_250m, tr.canopy).statistic))
    put("canopy_rebuild_mean_abs_diff", float(np.mean(np.abs(cell_cb.canopy_250m - tr.canopy))))
    bb = building_buffers(e, nn)
    if bb is not None:
        cell_bb = building_buffers(ce[j], cn[j], radii=(250,))
        put("bldg_rebuild_rho_vs_layer", float(stats.spearmanr(cell_bb.bldg_250m, tr.bldg_frac).statistic))
        put("bldg_rebuild_mean_abs_diff", float(np.mean(np.abs(cell_bb.bldg_250m - tr.bldg_frac))))
    put("bldg_buffers_available", bb is not None)
    buf = pd.concat([tr[["locationID"]], cb] + ([bb] if bb is not None else []), axis=1)
    buf.to_csv(os.path.join(OUT, "traits_buffer_covariates.csv"), index=False)
    brows = []
    for r in [100, 250, 500]:
        df = tr.copy()
        df["canopy"] = buf[f"canopy_{r}m"]
        if bb is not None:
            df["bldg_frac"] = buf[f"bldg_{r}m"]
        for tg in targets:
            q = trait_cv(df, preds, tg, drop_groups={"building": ["bldg_frac"], "canopy": ["canopy"],
                                                     "elevation": ["elevation"]})
            brows.append(dict(radius_m=r, target=tg, **q))
    bdf2 = pd.DataFrame(brows)
    bdf2.to_csv(os.path.join(OUT, "traits_buffer_sensitivity.csv"), index=False)
    for _, q in bdf2.iterrows():
        for c in ["r2_median", "loss_building", "loss_canopy", "loss_elevation"]:
            put(f"traitsbuf_{q.radius_m}_{q.target}_{c}", q[c])
    save_numbers()


# =================================================================== siting
def sec_siting() -> None:
    """how representative are the stations, and does reweighting
    them to the city's inhabited cells change the evening result?"""
    tr = station_table()
    grid = pd.read_csv(F_GRID)
    qs = [.1, .25, .5, .75, .9]
    rows = []
    for var, gcol in [("bldg_frac", "bldg_footprint_frac_250m_direct"), ("canopy", "canopy_cover_250m_direct")]:
        rows.append(dict(variable=var, set="stations", **{f"q{int(q*100)}": tr[var].quantile(q) for q in qs}))
        rows.append(dict(variable=var, set="inhabited cells", **{f"q{int(q*100)}": grid[gcol].quantile(q) for q in qs}))
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(OUT, "siting_representativeness.csv"), index=False)
    for _, q in rep.iterrows():
        for c in ["q10", "q50", "q90"]:
            put(f"siting_{q.variable}_{'st' if q.set == 'stations' else 'cells'}_{c}", float(q[c]))
    # weights: match station building-fraction quintile shares to cell shares
    edges = np.quantile(grid.bldg_footprint_frac_250m_direct, [0, .2, .4, .6, .8, 1.0])
    edges[0], edges[-1] = -np.inf, np.inf
    sb = pd.cut(tr.bldg_frac, edges, labels=False)
    share = sb.value_counts(normalize=True).sort_index()
    wts = (0.2 / share).reindex(sb).to_numpy()
    wmap = dict(zip(tr.locationID, wts / np.mean(wts)))
    put("siting_station_share_by_cell_quintile", [float(share.get(i, 0)) for i in range(5)])
    put("siting_weight_min", float(min(wmap.values())))
    put("siting_weight_max", float(max(wmap.values())))
    n = load_nights()
    sl = load_slots(n)
    sl = sl[sl.night_date.isin(n[n.calm_clear].night_date) & (sl.u >= 0) & (sl.u <= 1)].copy()
    sl["w"] = sl.locationID.map(wmap)

    def wsd(g):
        w, x = g.w.to_numpy(), g.t_c.to_numpy()
        if len(x) < MIN_ST:
            return np.nan
        m = np.sum(w * x) / w.sum()
        return np.sqrt(np.sum(w * (x - m) ** 2) / (w.sum() - np.sum(w ** 2) / w.sum()))
    per = sl.groupby(["night_date", "hbin"]).apply(wsd).rename("wsd").reset_index()
    dusk_w = per.groupby("night_date").wsd.mean().rename("dusk_weighted")
    cal = calendar(n, dusk_w.reset_index())
    rows = []
    for k, (pname, yrs) in enumerate([("2020-2023", DEV), ("2024-2025", EVAL)]):
        rows.append(assoc_row(cal, yrs, "warmth", "dusk_weighted", (), SEED + 9500 + k, period=pname))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "siting_reweighted_association.csv"), index=False)
    for _, q in r.iterrows():
        put(f"siting_rho_{q.period}", q.rho); put(f"siting_rho_{q.period}_lo", q.ci_low)
        put(f"siting_rho_{q.period}_hi", q.ci_high)
    terc = terciles(n)
    j = terc.merge(cal[["night_date", "dusk_0_1", "dusk_weighted"]], on="night_date")
    gm = j.groupby("tercile")[["dusk_0_1", "dusk_weighted"]].mean()
    put("siting_dusk_warm_unweighted", float(gm.loc["warm", "dusk_0_1"]))
    put("siting_dusk_cool_unweighted", float(gm.loc["cool", "dusk_0_1"]))
    put("siting_dusk_warm_weighted", float(gm.loc["warm", "dusk_weighted"]))
    put("siting_dusk_cool_weighted", float(gm.loc["cool", "dusk_weighted"]))
    put("siting_mean_dusk_ratio_weighted_to_unweighted", float(j.dusk_weighted.mean() / j.dusk_0_1.mean()))
    save_numbers()


# =============================================================== population
def sec_population() -> None:
    """how the older-resident layer was built."""
    g = pd.read_csv(F_GRID)
    s = g[g.age_suppressed]
    put("pop_cells", int(len(g)))
    put("pop_residents", float(g.pers_n.sum()))
    put("pop_cells_suppressed", int(len(s)))
    put("pop_share_cells_suppressed", float(len(s) / len(g)))
    put("pop_share_residents_in_suppressed", float(s.pers_n.sum() / g.pers_n.sum()))
    ratio = (s.est65_central / s.pers_n).round(6).unique()
    put("pop_imputation_ratio_65", [float(x) for x in ratio])
    put("pop_imputation_ratio_80", [float(x) for x in (s.est80_central / s.pers_n).round(6).unique()])
    put("pop_reference_date", str(g.stichtag.iloc[0])[:10])
    put("pop_n_quartiers", int(g.qnr.nunique()))
    put("pop_est65_qmargin_total", float(g.est65_qmargin.sum()))
    put("pop_est65_lower_total", float(g.est65_lower.sum()))
    put("pop_rho_est65_residents", float(stats.spearmanr(g.est65_qmargin, g.pers_n).statistic))
    put("pop_rho_est65_residents_unsuppressed", float(stats.spearmanr(g.loc[~g.age_suppressed, "est65_qmargin"],
                                                                       g.loc[~g.age_suppressed, "pers_n"]).statistic))
    cells = pd.read_csv(F_CELLS)
    m = g.merge(cells[["recordid", "baseline_top10"]], on="recordid")
    put("pop_share_baseline_cells_suppressed", float(m.loc[m.baseline_top10, "age_suppressed"].mean()))
    save_numbers()


def sec_n15() -> None:
    """station N15's two partial 2021 nights.

    The station's 2021 records are removed, the coverage adjustment, GP map,
    spatial CV and screen are refitted, and the dusk and night-minimum spreads
    are recomputed without them.
    """
    STN, YR = "N15", 2021
    sp.STATION_NIGHT, sp.CITY_NIGHT = P("outputs_v3", "v3_station_night.parquet"), F_CITY
    panel = sp.load_analysis_panel()
    grid0 = pd.read_csv(sp.TERMINAL_GRID)
    locs = sp.repair_locations(pd.read_csv(sp.LOCATIONS), grid0)
    gxy = grid0[["centroid_easting_2056", "centroid_northing_2056"]].to_numpy(float)
    bad = (panel.locationID == STN) & (panel.night_date.dt.year == YR)
    put("n15_dropped_station_nights", int(bad.sum()))
    nn = panel.loc[bad, "n_samples"].astype(int).tolist()
    put("n15_dropped_samples_min", min(nn)); put("n15_dropped_samples_max", max(nn))

    def fit(pn):
        tg, _ = sp.fit_two_way_fixed_effects(pn)
        tg = tg.merge(locs[["locationID", "EKoord", "NKoord"]], on="locationID", how="left", validate="one_to_one")
        sxy = tg[["EKoord", "NKoord"]].to_numpy(float)
        o = sxy.mean(axis=0)
        y = tg.adjusted_mean_night_min_c.to_numpy(float)
        se = tg.between_summer_se_c.to_numpy(float)
        m = sp.fit_gp((sxy - o) / 1000, y, se, seed=sp.SEED, restarts=sp.FULL_MODEL_RESTARTS)
        mu = m.predict((gxy - o) / 1000)
        ks = sp.summarize_kernel(m, y)
        _, cvm = sp.repeated_spatial_block_cv(tg, o)
        med = cvm[cvm.row_type == "median"].iloc[0]
        g = grid0.copy()
        g["gp_adjusted_mean_night_min_c"] = mu
        g["idw2_adjusted_mean_night_min_c"] = sp.idw_predict(sxy, y, gxy, power=2.0)
        base = screen.top_k_mask(screen.score(screen.components(g, "rebuilt_gp", screen.POPULATION_LENSES["qmargin"]),
                                              screen.W_MAIN), 0.1)
        masks = [screen.top_k_mask(screen.score(screen.components(g, f, lens), w), 0.1)
                 for f in ["rebuilt_gp", "rebuilt_idw"] for w in screen.WEIGHT_SCENARIOS.values()
                 for lens in screen.POPULATION_LENSES.values()]
        stable = base & (np.mean(masks, axis=0) >= 0.9)
        return dict(tg=tg.set_index("locationID"), mu=mu, base=base, stable=stable, ks=ks, med=med)

    A, B = fit(panel), fit(panel[~bad].reset_index(drop=True))
    ref = pd.read_csv(F_GRIDGP)
    put("n15_baseline_reproduces_reference_max_abs",
        float(np.max(np.abs(A["mu"] - ref.gp_adjusted_mean_night_min_c.to_numpy()))))
    for tag, R in [("with", A), ("without", B)]:
        put(f"n15_{tag}_se", float(R["tg"].loc[STN, "between_summer_se_c"]))
        put(f"n15_{tag}_mean", float(R["tg"].loc[STN, "adjusted_mean_night_min_c"]))
        put(f"n15_{tag}_se_max", float(R["tg"].between_summer_se_c.max()))
        put(f"n15_{tag}_cv_r2", float(R["med"].r2)); put(f"n15_{tag}_cv_rmse", float(R["med"].rmse_c))
        put(f"n15_{tag}_cv_coverage", float(R["med"].gp_coverage95))
        put(f"n15_{tag}_cv_width", float(R["med"].gp_mean_interval_width_c))
        put(f"n15_{tag}_length_scale_km", float(R["ks"].length_scale_km))
        put(f"n15_{tag}_n_stable", int(R["stable"].sum()))
    put("n15_without_se_max_station", str(B["tg"].between_summer_se_c.idxmax()))
    put("n15_mean_change", float(B["tg"].loc[STN, "adjusted_mean_night_min_c"] - A["tg"].loc[STN, "adjusted_mean_night_min_c"]))
    other = (B["tg"].adjusted_mean_night_min_c - A["tg"].adjusted_mean_night_min_c).drop(STN)
    put("n15_other_station_mean_change_max_abs", float(other.abs().max()))
    d = B["mu"] - A["mu"]
    sxy = locs.set_index("locationID").loc[STN, ["EKoord", "NKoord"]].to_numpy(float)
    dist = np.hypot(*(gxy - sxy).T)
    put("n15_map_rho", float(stats.spearmanr(A["mu"], B["mu"]).statistic))
    put("n15_map_mean_abs_change", float(np.abs(d).mean()))
    put("n15_map_max_abs_change", float(np.abs(d).max()))
    put("n15_map_cells_change_gt_0p1", int((np.abs(d) > 0.1).sum()))
    put("n15_map_change_gt_0p1_max_dist_m", float(dist[np.abs(d) > 0.1].max()))
    put("n15_base_shared", int((A["base"] & B["base"]).sum()))
    put("n15_stable81_in_new_base", int((A["stable"] & B["base"]).sum()))
    put("n15_stable81_still_stable", int((A["stable"] & B["stable"]).sum()))

    # temporal: dusk spread without all N15 2021 readings; night-minimum spread without the two nights
    n = load_nights()
    sl = load_slots(n)
    badsl = (sl.locationID == STN) & (sl.night_date.dt.year == YR)
    hr = (sl.loc_ts + pd.Timedelta(minutes=7.5)).dt.hour  # interval-end clock hour
    put("n15_2021_accepted_values_04_08", int((badsl & hr.between(4, 7)).sum()))
    put("n15_2021_accepted_values_evening", int((badsl & (hr >= 17)).sum()))

    def dusk(s):
        q = s[s.u.between(0.0, 1.0)]
        g = q.groupby(["night_date", "hbin"]).t_c.agg(sd="std", n="size").reset_index()
        g = g[g.n >= MIN_ST]
        m = g.groupby("night_date").sd.agg(["mean", "size"])
        m.loc[m["size"] < 3, "mean"] = np.nan
        return m["mean"]

    d0, d1 = dusk(sl), dusk(sl[~badsl])
    put("n15_dusk_reproduces_reference_max_abs",
        float((d0 - n.set_index("night_date").dusk_0_1).abs().max()))
    put("n15_nights_with_2021_dusk_readings", int(sl[badsl & sl.u.between(0.0, 1.0)].night_date.nunique()))
    stn = pd.read_parquet(sp.STATION_NIGHT)
    stn["night_date"] = pd.to_datetime(stn.night_date)
    stn = stn[stn.night_date.isin(n.night_date)]
    keep = ~((stn.locationID == STN) & (stn.night_date.dt.year == YR))
    sd1 = stn[keep].groupby("night_date").night_min_c.std()
    w1 = stn[keep].groupby("night_date").night_min_c.mean()
    controls = ("day_rad_wm2", "clearness_wm2")
    n1 = n.set_index("night_date").copy()
    n1["dusk_0_1"], n1["sd_tmin_c"], n1["warmth"] = d1, sd1, w1
    n1 = n1.reset_index()
    for tag, dd in [("with", n), ("without", n1)]:
        for lab, sel in [("cc", dd.calm_clear), ("all", pd.Series(True, index=dd.index))]:
            x = dd[sel]
            put(f"n15_{tag}_pref_min_{lab}", prho(x, "warmth", "sd_tmin_c", controls))
        x = dd[dd.calm_clear]
        put(f"n15_{tag}_pref_dusk_cc", prho(x, "warmth", "dusk_0_1", controls))
        x = dd[dd.calm_clear & dd.year.isin(DEV)]
        put(f"n15_{tag}_dusk_dev", prho(x, "warmth", "dusk_0_1"))
    changes = [abs(NUM[f"n15_without_{k}"] - NUM[f"n15_with_{k}"])
               for k in ["pref_min_cc", "pref_min_all", "pref_dusk_cc", "dusk_dev"]]
    put("n15_assoc_change_max_abs", float(max(changes)))
    save_numbers()


SECTIONS = {"rc": sec_rc, "warmth": sec_warmth, "spec": sec_spec, "delay": sec_delay,
            "regime": sec_regime, "coverage": sec_coverage, "gpse": sec_gpse, "covgp": sec_covgp,
            "weights": sec_weights, "traits": sec_traits, "siting": sec_siting,
            "population": sec_population, "n15": sec_n15}

if __name__ == "__main__":
    todo = sys.argv[1:] or list(SECTIONS)
    for name in todo:
        print(f"== {name}", flush=True)
        NUM.clear()
        CURRENT["section"] = name
        SECTIONS[name]()
        save_numbers()
    print("numbers ->", F_NUM)
