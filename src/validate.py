"""Out-of-sample validation and sensitivity analysis.

1. Cross-validation. The economies with utility-reported SAIDI are split into five folds. For each
   fold, their utility SAIDI is hidden, the model is refitted, and the hidden values are predicted
   from whatever else is known (survey data and covariates). Two comparisons:
     - covariates only: all reliability data for the fold is hidden;
     - raw firm-survey proxy: outages per month x duration x 12, used directly as SAIDI, which is
       how Ayaburi et al. (2020) filled gaps.
2. Sensitivity. The full model is refitted with one data source removed at a time, with a Normal
   instead of Student-t likelihood, and without covariates; the headline totals are compared.

Run:  python src/validate.py      (about 5-10 minutes)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import model as M
from analysis import THRESHOLD_H, TEXT, TEXT2, GRID, BLUE, ORANGE

ROOT = Path(__file__).resolve().parents[1]
PROC, OUTD = ROOT / "data" / "processed", ROOT / "outputs"
LOG_T = np.log(THRESHOLD_H)
FIT = dict(draws=600, tune=800, chains=4, progressbar=False)


def draws(idata):
    return idata.posterior["theta"].stack(s=("chain", "draw")).to_numpy()


def sigma_u(idata):
    return idata.posterior["sigma"].sel(source="utility_saidi").stack(s=("chain", "draw")).to_numpy()


def cross_validate(countries, obs, k=5, seed=1):
    lm = set(countries[countries.lmic].iso3)
    held = obs[(obs.source == "utility_saidi") & obs.iso3.isin(lm)].copy()
    rng = np.random.default_rng(seed)
    iso = held.iso3.unique()
    rng.shuffle(iso)
    folds = np.array_split(iso, k)
    rows = []
    for f, test in enumerate(folds):
        for variant in ["full model", "covariates only"]:
            if variant == "full model":
                train = obs[~((obs.source == "utility_saidi") & obs.iso3.isin(test))]
            else:
                train = obs[~obs.iso3.isin(test)]
            c, o, idata = M.fit(countries, train, **FIT)
            th, su = draws(idata), sigma_u(idata)
            pos = {k_: i for i, k_ in enumerate(c.iso3)}
            rng2 = np.random.default_rng(f)
            for r in held[held.iso3.isin(test)].itertuples():
                t = th[pos[r.iso3]]
                pred = t + su * rng2.standard_t(4, size=t.size)   # predictive draw for a utility report
                rows.append(dict(fold=f, variant=variant, iso3=r.iso3, observed=r.y,
                                 pred_median=np.median(t), lo=np.percentile(pred, 5), hi=np.percentile(pred, 95),
                                 p_unrel=(t > LOG_T).mean()))
        print(f"fold {f + 1}/{k} done")
    cv = pd.DataFrame(rows)
    # Raw proxy comparison
    es = obs[obs.source == "es_saidi_proxy"].set_index("iso3").y
    raw = held[held.iso3.isin(es.index)].copy()
    raw["pred_median"] = raw.iso3.map(es)
    raw = raw.assign(variant="raw firm-survey proxy", observed=raw.y, lo=np.nan, hi=np.nan,
                     p_unrel=(raw.pred_median > LOG_T).astype(float))
    cv = pd.concat([cv, raw[["variant", "iso3", "observed", "pred_median", "lo", "hi", "p_unrel"]]])
    return cv


def score(cv):
    out = []
    for v, g in cv.groupby("variant"):
        err = g.pred_median - g.observed
        obs_unrel = g.observed > LOG_T
        out.append(dict(variant=v, n=len(g), rmse_log=np.sqrt((err ** 2).mean()), bias_log=err.mean(),
                        median_abs_factor=float(np.exp(np.median(np.abs(err)))),
                        coverage90=((g.observed >= g.lo) & (g.observed <= g.hi)).mean() if g.lo.notna().any() else np.nan,
                        classification_accuracy=((g.p_unrel > 0.5) == obs_unrel).mean(),
                        spearman=g[["pred_median", "observed"]].corr("spearman").iloc[0, 1]))
    return pd.DataFrame(out)


def headline(countries, idata, c):
    th = draws(idata)
    t = countries.set_index("iso3").loc[c.iso3]
    lm = t.lmic.to_numpy()
    conn = (t["pop"] * t.access_pct / 100).to_numpy()[lm][:, None]
    v = (conn * (np.exp(th[lm]) > THRESHOLD_H)).sum(0) / 1e9
    p_ind = float((th[list(c.iso3).index("IND")] > LOG_T).mean())
    return dict(median=np.median(v), p05=np.percentile(v, 5), p95=np.percentile(v, 95), expected=v.mean(),
                p_india_unreliable=p_ind)


CRISIS_2024 = ["LBN", "CUB", "ECU", "UKR"]   # grids with documented multi-hour daily rationing in 2024


def headline_from_draws(countries, th, iso, force_unreliable=()):
    t = countries.set_index("iso3").loc[iso]
    lm = t.lmic.to_numpy()
    conn = (t["pop"] * t.access_pct / 100).to_numpy()[lm][:, None]
    exceed = np.exp(th[lm]) > THRESHOLD_H
    forced = np.isin(np.array(iso)[lm], list(force_unreliable))
    exceed[forced, :] = True
    v = (conn * exceed).sum(0) / 1e9
    return dict(median=np.median(v), p05=np.percentile(v, 5), p95=np.percentile(v, 95), expected=v.mean(),
                p_india_unreliable=float((th[list(iso).index("IND")] > LOG_T).mean()))


def sensitivity(countries, obs):
    import assemble
    th = np.load(OUTD / "theta_draws.npy")
    iso = pd.read_csv(OUTD / "theta_draws_index.csv").iso3.tolist()
    rows = [dict(run="baseline (main run)", **headline_from_draws(countries, th, iso)),
            dict(run="documented 2024 crisis grids counted unreliable (Lebanon, Cuba, Ecuador, Ukraine)",
                 **headline_from_draws(countries, th, iso, CRISIS_2024))]
    assemble.USE_NEWER_FREQUENCY = False
    obs_old = assemble.build_observations(countries)
    c, o, idata = M.fit(countries, obs_old, **FIT)
    rows.append(dict(run="without 2020-2023 firm-survey frequency updates", **headline(countries, idata, c)))
    print("sensitivity: without updates done")
    runs = {"without Afrobarometer": dict(sources=[s for s in M.ALL_SOURCES if s != "afrobarometer_reliable_share"]),
            "without firm share with outages": dict(sources=[s for s in M.ALL_SOURCES if s != "es_pct_firms_outage"]),
            "without firm outage-hours proxy": dict(sources=[s for s in M.ALL_SOURCES if s != "es_saidi_proxy"]),
            "without national regulator figures": dict(sources=[s for s in M.ALL_SOURCES if s != "national_regulator_saidi"]),
            "Normal errors": dict(likelihood="normal"),
            "no covariates": dict(covariates=[])}
    for name, kw in runs.items():
        c, o, idata = M.fit(countries, obs, **FIT, **kw)
        rows.append(dict(run=name, **headline(countries, idata, c)))
        print("sensitivity:", name, "done")
    return pd.DataFrame(rows)


def fig_cv(cv):
    g = cv[cv.variant == "full model"]
    fig, ax = plt.subplots(figsize=(4.4, 4.2), dpi=200)
    lim = [np.log(0.05), np.log(3000)]
    ax.plot(lim, lim, color=TEXT2, lw=0.8)
    ax.axhline(LOG_T, color=GRID, lw=0.8); ax.axvline(LOG_T, color=GRID, lw=0.8)
    ax.vlines(g.observed, g.lo, g.hi, color=BLUE, alpha=0.35, lw=1)
    ax.scatter(g.observed, g.pred_median, s=12, color=BLUE, edgecolor="white", linewidth=0.4, zorder=3)
    ticks = [0.1, 1, 10, 100, 1000]
    ax.set_xticks(np.log(ticks), [str(x) for x in ticks]); ax.set_yticks(np.log(ticks), [str(x) for x in ticks])
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Reported utility SAIDI, hours/yr (held out)")
    ax.set_ylabel("Predicted without it, hours/yr")
    ax.set_title("Five-fold cross-validation", loc="left", fontsize=10, color=TEXT)
    fig.tight_layout(); fig.savefig(OUTD / "fig3_cross_validation.png"); plt.close(fig)


def main():
    countries = pd.read_csv(PROC / "countries.csv")
    obs = pd.read_csv(PROC / "observations.csv")
    cv = cross_validate(countries, obs)
    cv.to_csv(OUTD / "cv_predictions.csv", index=False)
    sc = score(cv); sc.to_csv(OUTD / "cv_scores.csv", index=False)
    print(sc.round(3).to_string())
    fig_cv(cv)
    se = sensitivity(countries, obs); se.to_csv(OUTD / "sensitivity.csv", index=False)
    print(se.round(3).to_string())


if __name__ == "__main__":
    main()
