"""Assemble the country-level analysis table from the raw source files.

Every value carries its source and survey year. Nothing is imputed here except
covariates (GDP per capita and T&D losses), and those imputations are flagged.

Run:  python src/assemble.py
Output: data/processed/countries.csv  (one row per economy)
        data/processed/observations.csv  (one row per reliability measurement)
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
TARGET_YEAR = 2024  # year the estimates refer to
import os
USE_NEWER_FREQUENCY = os.environ.get("RRA_NEWER_FREQ", "1") == "1"   # set RRA_NEWER_FREQ=0 for the sensitivity run


def wdi(code, name):
    """Read one World Development Indicators series from the Gapminder/open-numbers mirror."""
    d = pd.read_csv(RAW / f"wdi_{code}.csv")
    d.columns = ["geo", "year", "value"]
    d["iso3"] = d.geo.str.upper()
    return d.rename(columns={"value": name})[["iso3", "year", name]]


def latest(d, col, max_year=TARGET_YEAR):
    d = d[d.year <= max_year].dropna(subset=[col]).sort_values("year")
    g = d.groupby("iso3").tail(1)
    return g.rename(columns={"year": f"{col}_year"})


def build_countries():
    meta = pd.read_csv(RAW / "wdi_countries.csv")
    meta["iso3"] = meta.country.str.upper()
    inc = pd.read_csv(RAW / "wdi_dp_income_groups.csv")
    inc = inc[inc.time == inc.time.max()].rename(columns={"geo": "country"})
    meta = meta.drop(columns=["income_groups"]).merge(inc[["country", "income_groups"]], on="country", how="left")
    meta = meta[meta.income_groups.notna()][["iso3", "name", "world_6region", "income_groups"]]
    meta = meta.rename(columns={"world_6region": "region", "income_groups": "income_group"})
    meta["region"] = meta.region.fillna("america")  # two Caribbean territories lack a region code

    pop = wdi("sp_pop_totl", "pop")
    acc = wdi("eg_elc_accs_zs", "access_pct")
    acc_u = wdi("eg_elc_accs_ur_zs", "access_urban_pct")
    acc_r = wdi("eg_elc_accs_ru_zs", "access_rural_pct")
    urb = wdi("sp_urb_totl_in_zs", "urban_pct")
    gdp = wdi("ny_gdp_pcap_pp_kd", "gdppc_ppp")
    loss = wdi("eg_elc_loss_zs", "td_loss_pct")

    df = meta.copy()
    df = df.merge(pop[pop.year == TARGET_YEAR][["iso3", "pop"]], on="iso3", how="left")
    for d, c in [(acc, "access_pct"), (acc_u, "access_urban_pct"), (acc_r, "access_rural_pct"),
                 (urb, "urban_pct"), (gdp, "gdppc_ppp"), (loss, "td_loss_pct")]:
        df = df.merge(latest(d, c), on="iso3", how="left")
    # Two high-income territories (American Samoa, Taiwan) lack WDI access data; treat as universal access.
    df["access_imputed"] = df.access_pct.isna()
    df.loc[df.access_imputed & (df.income_group == "high_income"), "access_pct"] = 100.0
    df["lmic"] = df.income_group.isin(["low_income", "lower_middle_income", "upper_middle_income"])
    return df


def build_observations(countries):
    """Long table of reliability measurements: iso3, source, year, value, transformed y."""
    obs = []

    # 1. Utility-reported SAIDI, Doing Business 2020 (2019 data), as consolidated in Ayaburi et al. (2020).
    #    Rows that Ayaburi et al. filled from Enterprise Surveys are excluded here; the Enterprise
    #    Survey data enter separately below with their own measurement equation.
    ay = pd.read_csv(RAW / "ayaburi2020_as_transcribed.csv")
    ay = ay[ay.es_proxy.astype(str) == "False"]
    for r in ay.itertuples():
        # The Doing Business 2020 questionnaire asked for SAIDI/SAIFI for calendar year 2018.
        obs.append(dict(iso3=r.iso3, source="utility_saidi", year=2018, value=r.saidi_h,
                        note="Doing Business 2020 (2018 data) via Ayaburi et al. (2020)"))

    # 2. Recent regulator / utility SAIDI.
    reg = pd.read_csv(RAW / "regulator_recent.csv")
    for r in reg.itertuples():
        # National averages (rural networks included) are not the same quantity as Doing Business's
        # largest-business-city utility, so they enter as their own source with an estimated offset.
        obs.append(dict(iso3=r.iso3, source="national_regulator_saidi", year=int(r.year), value=r.saidi_h,
                        note=r.source_title))

    # 3. Enterprise Survey SAIDI proxy: outages per typical month x typical duration x 12.
    n = pd.read_csv(RAW / "es_in2_outages_per_month.csv").rename(columns={"value": "n"})
    h = pd.read_csv(RAW / "es_in3c_outage_duration_h.csv").rename(columns={"value": "h"})
    es = n.merge(h, on=["iso3", "year"], how="inner")
    es["duration_carried"] = False
    # Newer survey waves (to 2023) report outage frequency via WDI/OWID but their typical duration is
    # not in any machine-readable source we can reach. Where the frequency is newer, the frequency from
    # the newer survey is combined with the typical duration from the economy's previous survey.
    if USE_NEWER_FREQUENCY:
        new = pd.read_csv(RAW / "es_outages_per_month_latest_owid.csv").rename(columns={"value": "n_new", "year": "year_new"})
        es = es.merge(new, on="iso3", how="left")
        upd = es.year_new > es.year
        es.loc[upd, "n"] = es.loc[upd, "n_new"]
        es.loc[upd, "year"] = es.loc[upd, "year_new"].astype(int)
        es.loc[upd, "duration_carried"] = True
    for r in es.itertuples():
        # Firms report a 'typical' month and a 'typical' outage; the product can exceed the hours in
        # a year (Iraq 2011: 40.9 x 57 h x 12 = 27,976 h), so it is capped at 8,760 h and flagged.
        raw = r.n * r.h * 12
        obs.append(dict(iso3=r.iso3, source="es_saidi_proxy", year=int(r.year), value=min(raw, 8760.0),
                        note=f"WBES IC.FRM.INFRA.IN2 x IN3_C x 12 (n={r.n}, h={r.h})" + (" [capped at 8760]" if raw > 8760 else "")
                        + (" [duration from previous survey]" if r.duration_carried else "")))

    # 4. Enterprise Survey share of firms experiencing outages (newer vintages via WDI).
    p = wdi("ic_elc_outg_zs", "v")
    p = p[p.year <= TARGET_YEAR + 1].sort_values("year").groupby("iso3").tail(1)
    for r in p.itertuples():
        obs.append(dict(iso3=r.iso3, source="es_pct_firms_outage", year=int(r.year), value=r.v,
                        note="WDI IC.ELC.OUTG.ZS"))

    # 5. (Not used) WDI IC.FRM.OUTG.ZS, losses from outages as % of sales: in the mirror used here
    #    88% of the latest values are exactly zero, which is not credible, so the series is excluded.

    # 6. Afrobarometer Round 10: share of grid-connected respondents whose supply works most/all of the time.
    ab = pd.read_csv(RAW / "afrobarometer_r10_reliability.csv")
    for r in ab.itertuples():
        obs.append(dict(iso3=r.iso3, source="afrobarometer_reliable_share", year=int(r.year),
                        value=r.reliable_pct_all / r.connected_pct_all,
                        note=f"Afrobarometer R10 PAP18: {r.reliable_pct_all}% reliable of {r.connected_pct_all}% connected"))

    o = pd.DataFrame(obs)
    o = o[o.iso3.isin(countries.iso3)]

    # Transform each measurement to an approximately normal scale.
    def transform(row):
        v = row.value
        if row.source in ("utility_saidi", "national_regulator_saidi", "es_saidi_proxy"):
            return np.log(max(v, 0.05))
        if row.source == "es_pct_firms_outage":
            q = min(max(v / 100, 0.01), 0.99)
            return np.log(q / (1 - q))
        if row.source == "es_sales_lost":
            return np.log(v + 0.5)
        if row.source == "afrobarometer_reliable_share":
            q = min(max(v, 0.02), 0.98)
            return np.log(q / (1 - q))
        raise ValueError(row.source)

    o["y"] = o.apply(transform, axis=1)
    o["age"] = (TARGET_YEAR - o.year).clip(lower=0)
    return o.reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = build_countries()
    o = build_observations(c)
    c.to_csv(OUT / "countries.csv", index=False)
    o.to_csv(OUT / "observations.csv", index=False)
    lm = c[c.lmic]
    print(f"Economies: {len(c)} (low- and middle-income: {len(lm)}, population {lm['pop'].sum()/1e9:.2f} bn)")
    print(o.groupby("source").agg(n=("iso3", "size"), lmic=("iso3", lambda s: s.isin(lm.iso3).sum()),
                                   median_year=("year", "median")))
    has = o[o.iso3.isin(lm.iso3)].groupby("iso3").source.nunique()
    print("LMICs by number of distinct sources:", has.value_counts().sort_index().to_dict(),
          "| with none:", len(set(lm.iso3) - set(has.index)))


if __name__ == "__main__":
    main()
