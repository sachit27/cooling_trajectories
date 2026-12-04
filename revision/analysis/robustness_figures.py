"""Supplementary figures for the robustness analyses (same style as v3_28_revision_figures.py)."""
from __future__ import annotations

import os
import sys

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CARE_ROOT", os.path.dirname(os.path.dirname(HERE)))
BASE = ROOT if os.path.isdir(os.path.join(ROOT, "pipeline")) else os.path.join(ROOT, "github")
DEFAULT_OUT = os.path.join(ROOT, "outputs_revision", "robustness") if BASE == ROOT else os.path.join(HERE, "outputs")
OUT = os.environ.get("REV_OUT", DEFAULT_OUT)
FIG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures", "robustness")
os.makedirs(FIG, exist_ok=True)
GIS = os.path.join(ROOT, "gis")

INK, INK2, MUTED, GRIDC = "#1f1f1f", "#4a4a48", "#8a8a86", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
WARM, COOL = "#d4502c", "#2a78d6"
LAKE = "#d6e7f3"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.dpi": 300, "figure.dpi": 150, "lines.linewidth": 1.4,
})
W = 7.3


def save(fig, stem):
    fig.savefig(os.path.join(FIG, stem + ".pdf"), bbox_inches="tight", facecolor="white",
                metadata={"Creator": "robustness_figures.py", "Producer": None, "CreationDate": None})
    fig.savefig(os.path.join(FIG, stem + ".png"), bbox_inches="tight", facecolor="white", dpi=200)
    plt.close(fig)


def grid_axes(ax, axis="y"):
    ax.grid(axis=axis, color=GRIDC, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def fig_s7():
    rc = pd.read_csv(os.path.join(OUT, "rc_share_by_sunset_bin.csv"))
    pr = pd.read_csv(os.path.join(OUT, "rc_tercile_profiles.csv"))
    lag = pd.read_csv(os.path.join(OUT, "rc_lag_simulation.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.3), gridspec_kw=dict(width_ratios=[1, 1.25, 0.9], wspace=0.55))
    a = ax[0]
    r = rc[rc.hbin.between(-2, 2)]
    a.bar(r.hbin, 100 * r.rc_share, width=0.22, color=ORANGE, zorder=3)
    a.axvline(0, color=INK2, lw=0.7, ls=":")
    a.text(0.08, 60, "sunset", rotation=90, va="top", fontsize=6.5, color=INK2)
    a.text(0.25, 30, "none from\n$-1$ h onwards", fontsize=6.5, color=INK2)
    a.set_xlim(-2.2, 2.2); a.set_ylim(0, 70)
    a.set_xlabel("Hours relative to sunset"); a.set_ylabel("Radiation-corrected values (%)")
    a.set_title("(a) Correction flag"); grid_axes(a)
    b = ax[1]
    for t, c in [("warm", WARM), ("cool", COOL)]:
        for vals, ls in [("all_values", "-"), ("uncorrected_only", "--")]:
            q = pr[(pr.tercile == t) & (pr["values"] == vals)].sort_values("hbin")
            b.plot(q.hbin, q.sd_mean, color=c, ls=ls, lw=1.2 if ls == "-" else 1.0)
    b.axvline(0, color=INK2, lw=0.7, ls=":")
    b.set_ylim(top=2.2); b.set_xlim(-2, 9); b.set_xlabel("Hours relative to sunset"); b.set_ylabel("Cross-station SD (°C)")
    b.set_title("(b) Profiles"); grid_axes(b)
    b.legend(handles=[Line2D([], [], color=WARM, label="Warmest third"), Line2D([], [], color=COOL, label="Coolest third"),
                      Line2D([], [], color=INK2, label="All values"), Line2D([], [], color=INK2, ls="--", label="Uncorrected only")],
             loc="upper right", fontsize=5.8, ncol=1, handlelength=1.4, borderaxespad=0.15)
    c = ax[2]
    rng = np.random.default_rng(1)
    for i, s in enumerate([10, 20, 30]):
        q = lag[lag.sigma_min == s].d_gap_at0
        c.scatter(i + rng.uniform(-0.15, 0.15, len(q)), q, s=5, color=BLUE, alpha=0.6, lw=0, zorder=3)
        c.plot([i - 0.25, i + 0.25], [q.mean()] * 2, color=INK, lw=1.2, zorder=4)
    base = lag[lag.sigma_min == 0].gap_at0.iloc[0]
    c.axhline(0, color=INK2, lw=0.7)
    c.set_xticks([0, 1, 2], ["10", "20", "30"]); c.set_xlabel("SD of added station lag (min)")
    c.set_ylabel("Change in warm–cool difference (°C)")
    c.set_ylim(-0.12, 0.12)
    c.text(0.02, 0.98, f"observed difference {base:.2f} °C", transform=c.transAxes, va="top", fontsize=6.3, color=INK2)
    c.set_title("(c) Lag simulation"); grid_axes(c)
    save(fig, "figS_rc_lag")


def fig_s8():
    s = pd.read_csv(os.path.join(OUT, "delay_station_decomposition.csv"))
    th = pd.read_csv(os.path.join(OUT, "delay_threshold_curve.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.5), gridspec_kw=dict(width_ratios=[1.2, 1, 1], wspace=0.85))
    a = ax[0]
    sc = a.scatter(s.t_ss, s.delay, c=100 * s.bldg_frac, cmap="YlOrRd", s=12, edgecolor=INK2, lw=0.3, zorder=3)
    cb = fig.colorbar(sc, ax=a, fraction=0.05, pad=0.02)
    cb.set_label("Building fraction (%)", fontsize=6.5); cb.ax.tick_params(labelsize=6)
    a.set_xlabel("Station temperature at sunset (°C)"); a.set_ylabel("Median hours until < 22 °C")
    a.set_title("(a) Delay and start"); grid_axes(a)
    b = ax[1]
    q = s.groupby("quartile")[["t_ss", "rate"]].median()
    x = np.arange(4)
    # Separate axes keep temperature and cooling rate in their own units.
    b.set_axis_off()
    b.set_title("(b) Start and rate")
    for pos, values, label, color in [
        ([0.12, 0.60, 0.87, 0.34], q.t_ss, "Sunset (°C)", WARM),
        ([0.12, 0.07, 0.87, 0.34], q.rate, "Rate (°C/h)", BLUE),
    ]:
        inset = b.inset_axes(pos)
        inset.plot(x, values, "o-", color=color, ms=3)
        inset.set_ylabel(label, fontsize=6.3)
        inset.set_xticks(x)
        if values.name == "rate":
            inset.set_xticklabels(["1", "2", "3", "4"])
            inset.set_xlabel("Building-fraction quartile", fontsize=6.3)
            inset.set_ylim(0, 1.6)
        else:
            inset.tick_params(labelbottom=False)
        grid_axes(inset)
    c = ax[2]
    for col, cens, colr, lab in [("capped_median_least_built", "share_censored", COOL, "Least built-up"),
                                 ("capped_median_most_built", "censored_most_built", WARM, "Most built-up")]:
        c.plot(th.threshold_c, th[col], "-", color=colr, lw=1.1)
        for _, r in th.iterrows():
            heavy = r["censored_most_built" if col.endswith("most_built") else "censored_least_built"] > 0.2
            c.plot(r.threshold_c, r[col], "o", ms=4, color=colr, mfc="white" if heavy else colr)
        c.text(th.threshold_c.iloc[-1] + 0.28, th[col].iloc[-1], lab, color=colr, fontsize=6.3, va="center")
    c.set_xlim(19.7, 25.6); c.set_xlabel("Threshold (°C)"); c.set_ylabel("Median hours after sunset")
    c.set_title("(c) Thresholds"); grid_axes(c)
    save(fig, "figS_delay_decomposition")


def raster(grid, col):
    e = np.floor(grid.centroid_easting_2056 / 100).astype(int)
    n = np.floor(grid.centroid_northing_2056 / 100).astype(int)
    A = np.full((n.max() - n.min() + 1, e.max() - e.min() + 1), np.nan)
    A[n.max() - n, e - e.min()] = grid[col].to_numpy()
    ext = (e.min() * 100, (e.max() + 1) * 100, n.min() * 100, (n.max() + 1) * 100)
    return A, ext


def fig_s9():
    g = pd.read_csv(os.path.join(ROOT, "github", "data", "inputs", "citywide_grid_priority_screen.csv"))
    gp = pd.read_csv(os.path.join(ROOT, "outputs_robust", "v3_spatial_rebuild_grid.csv"))[
        ["recordid", "gp_adjusted_mean_night_min_c"]]
    cv = pd.read_csv(os.path.join(OUT, "covgp_grid.csv"))
    g = g.merge(gp, on="recordid").merge(cv, on="recordid")
    g["diff"] = g.gp_covariate_c - g.gp_adjusted_mean_night_min_c
    city = gpd.read_file(os.path.join(GIS, "city_boundary.gpkg"))
    lake = gpd.read_file(os.path.join(GIS, "lakezurich.gpkg"))
    kreise = gpd.read_file(os.path.join(GIS, "stadtkreise.gpkg"))
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.5))
    lv = np.arange(14.5, 18.51, 0.5)
    cm = ListedColormap(plt.get_cmap("YlOrRd")(np.linspace(0.08, 0.95, len(lv) + 1)))
    dl = np.array([-1.2, -0.8, -0.4, -0.1, 0.1, 0.4, 0.8, 1.2])
    dm = ListedColormap(plt.get_cmap("RdBu_r")(np.linspace(0.08, 0.92, len(dl) + 1)))
    for a, col, cmap, levels, title, lab in [
        (ax[0], "gp_covariate_c", cm, lv, "(a) Covariate-informed field", "Mean summer night minimum (°C)"),
        (ax[1], "diff", dm, dl, "(b) Difference from Fig. 7a", "Covariate-informed minus coordinate-only (°C)")]:
        A, ext = raster(g, col)
        norm = BoundaryNorm(np.r_[-99, levels, 99], cmap.N)
        im = a.imshow(A, extent=ext, cmap=cmap, norm=norm, interpolation="nearest", zorder=2)
        lake.plot(ax=a, color=LAKE, lw=0, zorder=3)
        kreise.boundary.plot(ax=a, color="white", lw=0.4, zorder=4)
        city.boundary.plot(ax=a, color=INK2, lw=0.6, zorder=5)
        a.set_xlim(2675600, 2690300); a.set_ylim(1240700, 1255000)
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_xlabel(""); a.set_ylabel("")
        for sp_ in a.spines.values():
            sp_.set_visible(False)
        a.set_title(title)
        cb = fig.colorbar(im, ax=a, orientation="horizontal", fraction=0.05, pad=0.03, extend="both",
                          ticks=levels, boundaries=np.r_[levels[0] - 0.5, levels, levels[-1] + 0.5])
        cb.set_label(lab, fontsize=6.5); cb.ax.tick_params(labelsize=6)
    ax[0].plot([2676200, 2678200], [1241300, 1241300], color=INK, lw=2)
    ax[0].text(2677200, 1241500, "2 km", ha="center", fontsize=6.5)
    save(fig, "figS_covariate_field")


def fig_s10():
    d = pd.read_csv(os.path.join(OUT, "weights_cell_frequency.csv"))
    b = d[d.baseline_top10]
    fig, ax = plt.subplots(1, 2, figsize=(W * 0.85, 2.4), gridspec_kw=dict(wspace=0.35))
    a = ax[0]
    bins = np.arange(0, 1.0001, 0.05)
    a.hist([b[~b.stable90].weight_frequency, b[b.stable90].weight_frequency], bins=bins, stacked=True,
           color=["#b8c7d9", BLUE], edgecolor="white", lw=0.4, zorder=3,
           label=["Other baseline cells", "81 stable cells"])
    a.set_xlabel("Selection frequency, random weights"); a.set_ylabel("Baseline top-10% cells")
    a.legend(loc="upper left"); a.set_title("(a) Random weights"); grid_axes(a)
    c = ax[1]
    c.scatter(b[~b.stable90].freq54, b[~b.stable90].weight_frequency, s=6, color="#b8c7d9", lw=0, zorder=3)
    c.scatter(b[b.stable90].freq54, b[b.stable90].weight_frequency, s=8, marker="s", color=BLUE, lw=0, zorder=4)
    c.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls="--")
    c.set_xlim(0, 1.02); c.set_ylim(0, 1.02)
    c.set_xlabel("Frequency across 54 combinations"); c.set_ylabel("Frequency, random weights")
    c.set_title("(b) Two stability measures"); grid_axes(c, "both")
    save(fig, "figS_weight_sensitivity")


if __name__ == "__main__":
    for f in (fig_s7, fig_s8, fig_s9, fig_s10):
        f()
    print("figures ->", FIG)
