"""Turn the posterior draws into country estimates, population totals, sensitivity runs and figures.

Run after src/model.py:   python src/analysis.py
Outputs (in outputs/): country_estimates.csv, totals.csv, by_region.csv, threshold_curve.csv,
                       fig1_country_estimates.png, fig2_threshold_curve.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROC, OUTD = ROOT / "data" / "processed", ROOT / "outputs"
THRESHOLD_H = 12.0          # Ayaburi et al. (2020) duration threshold, utility-reported hours/yr
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3 (validated set)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False})

REGION_LABEL = {"sub_saharan_africa": "Sub-Saharan Africa", "south_asia": "South Asia",
                "east_asia_pacific": "East Asia & Pacific", "middle_east_north_africa": "Middle East & North Africa",
                "america": "Latin America & Caribbean", "europe_central_asia": "Europe & Central Asia"}


def load():
    c = pd.read_csv(PROC / "countries.csv")
    o = pd.read_csv(PROC / "observations.csv")
    idx = pd.read_csv(OUTD / "theta_draws_index.csv").iso3.tolist()
    th = np.load(OUTD / "theta_draws.npy")
    c = c.set_index("iso3").loc[idx].reset_index()
    return c, o, th


def country_table(c, o, th):
    saidi = np.exp(th)
    t = c[["iso3", "name", "region", "income_group", "pop", "access_pct", "lmic"]].copy()
    t["saidi_median_h"] = np.median(saidi, 1)
    t["saidi_p05_h"] = np.percentile(saidi, 5, 1)
    t["saidi_p95_h"] = np.percentile(saidi, 95, 1)
    t["p_unreliable"] = (saidi > THRESHOLD_H).mean(1)
    t["log_interval_width"] = np.log(t.saidi_p95_h / t.saidi_p05_h)
    srcs = o.groupby("iso3").source.agg(lambda s: ";".join(sorted(set(s))))
    t["sources"] = t.iso3.map(srcs).fillna("none (covariates only)")
    t["n_sources"] = t.iso3.map(o.groupby("iso3").source.nunique()).fillna(0).astype(int)
    t["has_utility"] = t.sources.str.contains("utility_saidi")
    t["pop_connected"] = t["pop"] * t.access_pct / 100
    t["pop_no_access"] = t["pop"] - t.pop_connected
    return t


def totals(t, th, mask, label):
    """Population totals for the economies in mask, carried through every posterior draw."""
    saidi = np.exp(th[mask.to_numpy()])
    conn = t.loc[mask, "pop_connected"].to_numpy()[:, None]
    unrel = (conn * (saidi > THRESHOLD_H)).sum(0) / 1e9
    noacc = t.loc[mask, "pop_no_access"].sum() / 1e9
    q = lambda x: np.percentile(x, [5, 50, 95])
    return dict(group=label, economies=int(mask.sum()), pop_bn=t.loc[mask, "pop"].sum() / 1e9,
                no_access_bn=noacc,
                connected_unreliable_bn_p05=q(unrel)[0], connected_unreliable_bn_median=q(unrel)[1],
                connected_unreliable_bn_p95=q(unrel)[2],
                connected_unreliable_bn_expected=float((t.loc[mask, "pop_connected"] * t.loc[mask, "p_unreliable"]).sum() / 1e9),
                total_deficit_bn_median=q(unrel)[1] + noacc,
                total_deficit_bn_p05=q(unrel)[0] + noacc, total_deficit_bn_p95=q(unrel)[2] + noacc)


def experienced_scale(t, th, mask):
    """Same 12 h standard applied to outages as firms report them, mapped onto the utility scale draw by draw."""
    a, b = np.load(OUTD / "es_proxy_ab.npy")
    th_star = (np.log(THRESHOLD_H) - a) / b              # utility-scale log SAIDI equivalent to 12 h firm-reported
    conn = t.loc[mask, "pop_connected"].to_numpy()[:, None]
    unrel = (conn * (th[mask.to_numpy()] > th_star[None, :])).sum(0) / 1e9
    return dict(equivalent_utility_hours_median=float(np.exp(np.median(th_star))),
                equivalent_utility_hours_p05=float(np.exp(np.percentile(th_star, 5))),
                equivalent_utility_hours_p95=float(np.exp(np.percentile(th_star, 95))),
                connected_unreliable_bn_median=float(np.median(unrel)),
                connected_unreliable_bn_p05=float(np.percentile(unrel, 5)),
                connected_unreliable_bn_p95=float(np.percentile(unrel, 95)),
                firm_to_utility_ratio_at_reference=float(np.exp(np.median(a + (b - 1) * np.log(THRESHOLD_H)))))


def threshold_curve(t, th, mask):
    saidi = np.exp(th[mask.to_numpy()])
    conn = t.loc[mask, "pop_connected"].to_numpy()[:, None]
    rows = []
    for T in np.geomspace(1, 2000, 60):
        v = (conn * (saidi > T)).sum(0) / 1e9
        rows.append(dict(threshold_h=T, p05=np.percentile(v, 5), median=np.median(v), p95=np.percentile(v, 95)))
    return pd.DataFrame(rows)


def fig_country(t):
    d = t[t.lmic].sort_values("saidi_median_h").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    x = np.arange(len(d))
    col = np.where(d.has_utility, BLUE, ORANGE)
    ax.vlines(x, d.saidi_p05_h, d.saidi_p95_h, color=col, lw=1.2, alpha=0.55)
    ax.scatter(x, d.saidi_median_h, s=9, color=col, zorder=3, edgecolor="white", linewidth=0.4)
    ax.axhline(THRESHOLD_H, color=TEXT, lw=1, ls=(0, (4, 3)))
    ax.text(2, THRESHOLD_H * 1.25, "12 h per year (Ayaburi et al. 2020)", color=TEXT, fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks([])
    ax.set_xlabel(f"{len(d)} low- and middle-income economies, ordered by estimated outage duration")
    ax.set_ylabel("Estimated SAIDI, hours per customer per year\n(utility-reported scale, 2024)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    offsets = {"China": (14, -14), "Indonesia": (16, -14), "Brazil": (0, -40), "India": (-6, 30),
               "South Africa": (24, -30), "Bangladesh": (26, 22), "Pakistan": (-20, 34), "Nigeria": (-24, 30)}
    for name, off in offsets.items():
        r = d[d.name == name]
        if len(r):
            i = r.index[0]
            ax.annotate(name, (i, r.saidi_median_h.iloc[0]), xytext=off, textcoords="offset points",
                        ha="center", fontsize=7, color=TEXT2,
                        arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.5, shrinkA=0, shrinkB=3))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=1.2, label="Utility or regulator SAIDI available"),
                       Line2D([], [], color=ORANGE, marker="o", lw=1.2, label="Survey and covariate evidence only")],
              frameon=False, loc="upper left", fontsize=7.5)
    ax.set_title("Estimated outage duration with 90% credible intervals", loc="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUTD / "fig1_country_estimates.png")
    plt.close(fig)


def fig_threshold(curve, noacc_bn, exp_h=None):
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=200)
    ax.fill_between(curve.threshold_h, curve.p05, curve.p95, color=BLUE, alpha=0.18, lw=0)
    ax.plot(curve.threshold_h, curve["median"], color=BLUE, lw=2)
    ax.axvline(THRESHOLD_H, color=TEXT, lw=1, ls=(0, (4, 3)))
    ax.text(THRESHOLD_H * 1.08, curve.p95.max() * 0.97, "12 h as utilities report it", color=TEXT, fontsize=7.5)
    if exp_h:
        ax.axvline(exp_h, color=ORANGE, lw=1.2, ls=(0, (2, 2)))
        ax.text(exp_h * 1.08, curve.p95.max() * 0.80, f"12 h as firms report it\n(= {exp_h:.1f} h utility-reported)",
                color=TEXT, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("Reliability standard: maximum outage hours per customer per year")
    ax.set_ylabel("Connected people below the standard (billions)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_title("Connected people in low- and middle-income economies below a given standard",
                 loc="left", fontsize=9.5, color=TEXT)
    ax.text(0.99, 0.12, f"Not shown: {noacc_bn:.2f} bn people with no access", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(OUTD / "fig2_threshold_curve.png")
    plt.close(fig)


def main():
    c, o, th = load()
    t = country_table(c, o, th)
    t.to_csv(OUTD / "country_estimates.csv", index=False)
    lm = t.lmic
    rows = [totals(t, th, lm, "All low- and middle-income")]
    for g, lab in [("low_income", "Low income"), ("lower_middle_income", "Lower-middle income"),
                   ("upper_middle_income", "Upper-middle income")]:
        rows.append(totals(t, th, lm & (t.income_group == g), lab))
    rows.append(totals(t, th, lm & (t.iso3 != "IND"), "Low- and middle-income excluding India"))
    pd.DataFrame(rows).to_csv(OUTD / "totals.csv", index=False)
    reg = [totals(t, th, lm & (t.region == r), REGION_LABEL[r]) for r in REGION_LABEL if (lm & (t.region == r)).any()]
    pd.DataFrame(reg).to_csv(OUTD / "by_region.csv", index=False)
    exp_ = experienced_scale(t, th, lm)
    pd.Series(exp_).to_csv(OUTD / "experienced_scale.csv")
    print("12 h standard applied to firm-reported outages:", {k: round(v, 3) for k, v in exp_.items()})
    curve = threshold_curve(t, th, lm)
    curve.to_csv(OUTD / "threshold_curve.csv", index=False)
    fig_country(t)
    fig_threshold(curve, t.loc[lm, "pop_no_access"].sum() / 1e9, exp_["equivalent_utility_hours_median"])
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string())
    print(pd.DataFrame(reg).round(3)[["group", "economies", "pop_bn", "no_access_bn", "connected_unreliable_bn_median",
                                     "connected_unreliable_bn_p05", "connected_unreliable_bn_p95"]].to_string())
    big = t[lm].nlargest(15, "pop")[["name", "pop", "access_pct", "saidi_median_h", "saidi_p05_h", "saidi_p95_h",
                                     "p_unreliable", "n_sources", "has_utility"]]
    print(big.round(2).to_string())
    print("Borderline (0.2 < P(unreliable) < 0.8):")
    print(t[lm & t.p_unreliable.between(0.2, 0.8)][["name", "pop", "saidi_median_h", "p_unreliable"]].round(2).to_string())


if __name__ == "__main__":
    main()
