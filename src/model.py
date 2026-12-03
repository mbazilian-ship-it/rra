"""Bayesian measurement model for national electricity reliability.

Idea: each economy has an unobserved reliability level theta_c, expressed on the scale of
log utility-reported SAIDI (hours per customer per year) in the target year. Every data
source is treated as a noisy, possibly biased reading of theta_c:

    y_obs = a_s + b_s * theta_c + error

where utility-reported SAIDI defines the scale (a = 0, b = 1) and the other sources get
their own intercept a_s, loading b_s and noise sigma_s, estimated from economies that
have more than one source. Older observations get extra noise (omega^2 per year of age),
because reliability changes over time; no common trend is imposed. Errors are Student-t, so a single bad data point cannot
dominate. Economies with few or no observations borrow strength from a regression on
covariates (income, access, network losses, region), and their estimates carry wider
uncertainty as a result.

Run:  python src/model.py            (fits the model and writes outputs/posterior_theta.csv)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUTD = ROOT / "outputs"
TARGET_YEAR = 2024

ALL_SOURCES = ["utility_saidi", "national_regulator_saidi", "es_saidi_proxy", "es_pct_firms_outage",
               "afrobarometer_reliable_share"]
# Direction of each source's relationship with outage duration. Fixing the sign removes
# mirror-image solutions; the size of each loading is estimated from the data. National
# regulator SAIDI is in the same units as the reference, so its loading is fixed at 1 and
# only its offset (national average versus largest business city) is estimated.
LOADING_SIGN = {"es_saidi_proxy": 1.0, "es_pct_firms_outage": 1.0, "afrobarometer_reliable_share": -1.0}
COVARIATES = ["lgdp", "logit_access", "log_loss", "loss_missing"]


def prepare(countries, obs, sources=None, covariates=None):
    sources = sources or ALL_SOURCES
    covariates = COVARIATES if covariates is None else covariates
    c = countries.reset_index(drop=True).copy()
    # Covariates, standardised. Missing GDP filled with the regional median of income-group peers.
    c["lgdp"] = np.log(c.gdppc_ppp)
    c["lgdp_imputed"] = c.lgdp.isna()
    c["lgdp"] = c.groupby(["region", "income_group"]).lgdp.transform(lambda s: s.fillna(s.median()))
    c["lgdp"] = c.lgdp.fillna(c.groupby("income_group").lgdp.transform("median"))
    q = (c.access_pct / 100).clip(0.005, 0.995)
    c["logit_access"] = np.log(q / (1 - q))
    c["loss_imputed"] = c.td_loss_pct.isna()
    c["log_loss"] = np.log(c.td_loss_pct.fillna(c.td_loss_pct.median()).clip(lower=1))
    c["loss_missing"] = c.loss_imputed.astype(float)
    X = c[covariates].to_numpy(dtype=float) if covariates else np.zeros((len(c), 0))
    cont = [i for i, k in enumerate(covariates) if k != "loss_missing"]
    X[:, cont] = (X[:, cont] - X[:, cont].mean(0)) / X[:, cont].std(0)
    regions = sorted(c.region.unique())
    ridx = c.region.map({r: i for i, r in enumerate(regions)}).to_numpy()

    idx = {k: i for i, k in enumerate(c.iso3)}
    o = obs[obs.iso3.isin(idx) & obs.source.isin(sources)].copy()
    o["ci"] = o.iso3.map(idx)
    o["si"] = o.source.map({s: i for i, s in enumerate(sources)})
    return c, X, regions, ridx, o, list(sources), list(covariates)


def build_model(c, X, regions, ridx, o, sources, covariates, likelihood="studentt"):
    S = len(sources)
    assert sources[0] == "utility_saidi", "utility SAIDI must come first: it defines the scale"
    coords = {"country": c.iso3.tolist(), "region": regions, "covariate": covariates, "source": sources}
    with pm.Model(coords=coords) as m:
        # Structural prior for theta (log SAIDI, hours/yr).
        alpha = pm.Normal("alpha", 2.5, 2.0)
        beta = pm.Normal("beta", 0, 1.0, dims="covariate") if covariates else 0.0
        sd_region = pm.HalfNormal("sd_region", 1.0)
        z_region = pm.Normal("z_region", 0, 1, dims="region")
        tau = pm.HalfNormal("tau", 1.5)
        mu = alpha + (pm.math.dot(X, beta) if covariates else 0.0) + sd_region * z_region[ridx]
        # Centred parameterisation: most economies have several observations.
        theta = pm.Normal("theta", mu, tau, dims="country")

        # Measurement model. Utility SAIDI fixes the scale.
        a_sd = np.array([1.0 if s == "national_regulator_saidi" else 3.0 for s in sources[1:]])
        a_free = pm.Normal("a_free", 0, a_sd, shape=S - 1)
        free = [s for s in sources[1:] if s in LOADING_SIGN]
        b_mag = pm.HalfNormal("b_mag", 1.5, shape=len(free)) if free else None
        parts = [pm.math.constant([1.0])]
        for s in sources[1:]:
            parts.append(pm.math.constant([1.0]) if s not in LOADING_SIGN
                         else LOADING_SIGN[s] * b_mag[free.index(s)][None])
        a = pm.Deterministic("a", pm.math.concatenate([[0.0], a_free]), dims="source")
        b = pm.Deterministic("b", pm.math.concatenate(parts), dims="source")
        sigma = pm.HalfNormal("sigma", 1.0, dims="source")
        omega = pm.HalfNormal("omega", 0.1)        # drift sd per sqrt(year): older data count for less

        ci, si = o.ci.to_numpy(), o.si.to_numpy()
        age = o.age.to_numpy().astype(float)
        loc = a[si] + b[si] * theta[ci]
        scale = pm.math.sqrt(sigma[si] ** 2 + (b[si] ** 2) * omega ** 2 * age)
        if likelihood == "studentt":
            pm.StudentT("y", nu=4, mu=loc, sigma=scale, observed=o.y.to_numpy())
        else:
            pm.Normal("y", mu=loc, sigma=scale, observed=o.y.to_numpy())
    return m


def fit(countries, obs, draws=3000, tune=3000, chains=4, seed=20261202, progressbar=True,
        sources=None, covariates=None, likelihood="studentt"):
    c, X, regions, ridx, o, sources, covariates = prepare(countries, obs, sources, covariates)
    m = build_model(c, X, regions, ridx, o, sources, covariates, likelihood)
    with m:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=chains, target_accept=0.98,
                          random_seed=seed, progressbar=progressbar)
    return c, o, idata


def summarize(idata):
    """Parameter summary that works with both older (hdi_prob) and newer (ci_prob) ArviZ versions."""
    names = ["alpha", "beta", "sd_region", "tau", "a", "b", "sigma", "omega"]
    try:
        return az.summary(idata, var_names=names, ci_prob=0.9)
    except TypeError:
        return az.summary(idata, var_names=names, hdi_prob=0.9)


def main():
    OUTD.mkdir(exist_ok=True)
    countries = pd.read_csv(PROC / "countries.csv")
    obs = pd.read_csv(PROC / "observations.csv")
    c, o, idata = fit(countries, obs)
    # Save what the later steps need first, so a problem in the summary step cannot lose the results.
    th = idata.posterior["theta"].stack(s=("chain", "draw")).to_numpy()  # country x draws
    np.save(OUTD / "theta_draws.npy", th)
    c[["iso3"]].to_csv(OUTD / "theta_draws_index.csv", index=False)
    # Loading and offset of the firm outage-hours proxy, used to translate a threshold on what firms
    # experience into the utility-reported scale.
    post = idata.posterior
    np.save(OUTD / "es_proxy_ab.npy", np.vstack([
        post["a"].sel(source="es_saidi_proxy").stack(s=("chain", "draw")).to_numpy(),
        post["b"].sel(source="es_saidi_proxy").stack(s=("chain", "draw")).to_numpy()]))
    try:
        idata.to_netcdf(OUTD / "idata.nc")
    except Exception as e:  # netCDF backend missing; the files above are what later steps use
        print("Could not save idata.nc:", e)
    summ = summarize(idata)
    summ.to_csv(OUTD / "parameter_summary.csv")
    print(summ.round(3).to_string())
    rh = az.rhat(idata)
    worst = max(((float(rh[v].max()), v) for v in rh.data_vars), key=lambda x: x[0])
    print(f"max r_hat(theta): {float(rh['theta'].max()):.4f}   largest r_hat of any parameter: {worst[0]:.4f} ({worst[1]})")
    print("Values of 1.01 or below mean the chains agree. Slightly above 1.01 on a background parameter is a"
          " warning, not a failure; country estimates are what matter (theta).")


if __name__ == "__main__":
    main()
