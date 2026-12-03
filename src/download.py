"""Refresh the raw data from the original public sources.

The repository ships with a cached copy of every raw file (data/raw/), so the model runs
without this step. Run this when you want the newest World Bank data; it overwrites the
cached World Bank files and leaves the hand-curated tables (Ayaburi et al. 2020, Afrobarometer,
national regulators) untouched, because those come from reports, not an API.

Run:  python src/download.py
"""
from pathlib import Path
import time
import requests
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
API = "https://api.worldbank.org/v2"

# World Development Indicators: file name -> indicator code
WDI = {"eg_elc_accs_zs": "EG.ELC.ACCS.ZS", "eg_elc_accs_ur_zs": "EG.ELC.ACCS.UR.ZS",
       "eg_elc_accs_ru_zs": "EG.ELC.ACCS.RU.ZS", "sp_pop_totl": "SP.POP.TOTL",
       "sp_urb_totl_in_zs": "SP.URB.TOTL.IN.ZS", "ny_gdp_pcap_pp_kd": "NY.GDP.PCAP.PP.KD",
       "eg_elc_loss_zs": "EG.ELC.LOSS.ZS", "ic_elc_outg_zs": "IC.ELC.OUTG.ZS"}
# Enterprise Surveys database (World Bank source 13): latest survey per economy
ES = {"es_in2_outages_per_month": "IC.FRM.INFRA.IN2", "es_in3c_outage_duration_h": "IC.FRM.INFRA.IN3_C"}


def get(url, params):
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # network hiccup: wait and retry
            print("  retrying after error:", e)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}")


def fetch(code, extra=None):
    rows, page = [], 1
    while True:
        params = {"format": "json", "per_page": 20000, "page": page, **(extra or {})}
        meta, data = get(f"{API}/country/all/indicator/{code}", params)
        rows += [d for d in (data or []) if d["value"] is not None and len(d["countryiso3code"]) == 3]
        if page >= meta["pages"]:
            return rows
        page += 1


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, code in WDI.items():
        rows = fetch(code, {"date": "2000:2026"})
        df = pd.DataFrame([(r["countryiso3code"].lower(), int(r["date"]), r["value"]) for r in rows],
                          columns=["geo", "time", name]).sort_values(["geo", "time"])
        df.to_csv(RAW / f"wdi_{name}.csv", index=False)
        print(f"{code}: {len(df)} values, latest year {df.time.max()}")
    for name, code in ES.items():
        rows = fetch(code, {"source": 13, "mrnev": 1})
        df = pd.DataFrame([(r["countryiso3code"], int(r["date"]), r["value"]) for r in rows],
                          columns=["iso3", "year", "value"])
        df.to_csv(RAW / f"{name}.csv", index=False)
        print(f"{code}: {len(df)} economies")
    # Income classification and regions are not refreshed here: the cached country file is kept so that
    # results stay comparable. Update data/raw/wdi_dp_income_groups.csv by hand when the World Bank
    # publishes a new classification (each July).
    print("Done. Now run: python run_all.py")


if __name__ == "__main__":
    main()
