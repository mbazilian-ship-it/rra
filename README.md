# Reasonably Reliable Access (RRA) model

Estimates how many people in low- and middle-income economies lack reasonably reliable grid electricity, with uncertainty ranges, by combining every usable reliability data source in one statistical model.

It builds on Ayaburi, Bazilian, Kincer and Moss (2020), "Measuring 'Reasonably Reliable' access to electricity services", *The Electricity Journal* 33:106828 (https://doi.org/10.1016/j.tej.2020.106828).

## What the model does, in one paragraph

Every economy has a true but unobserved level of outage duration. Four kinds of data give noisy readings of it: utility-reported outage duration (SAIDI) from Doing Business 2020 and from national regulators; firm-reported outage frequency and duration from the World Bank Enterprise Surveys; the share of firms reporting any outage; and the share of grid-connected Afrobarometer respondents whose power works "most or all of the time". The model learns how each source relates to the others from economies that have several, and uses that to estimate economies that have few. Economies with no reliability data at all get an estimate from income, access, network losses and region, with a correspondingly wide range. Every number comes out as a range, not a single point.

## Running it in Google Colab (no installation needed)

1. Go to https://colab.research.google.com and sign in with a Google account.
2. Choose **File > Open notebook > GitHub**, paste the address of this repository, and open `notebooks/RRA_walkthrough.ipynb`.
3. Choose **Runtime > Run all**. The first cell copies the repository into Colab and installs the packages (about two minutes). Later cells run each step and show the results.
4. Figures and tables appear in the notebook and are saved in the `outputs/` folder. Download them from the folder icon on the left of the Colab screen.

Colab sessions are temporary. Anything you want to keep, download before you close the tab.

## Running it on your own computer

```
pip install -r requirements.txt
python run_all.py              # about 2 minutes
python run_all.py --validate   # adds cross-validation and sensitivity checks (5-10 more minutes)
python src/download.py         # optional: refresh World Bank data from the live API first
```

## Folder layout

| Path | What it holds |
|---|---|
| `data/raw/` | Source data exactly as obtained, one file per source (see table below) |
| `data/processed/` | `countries.csv` (one row per economy) and `observations.csv` (one row per reliability measurement), built by `src/assemble.py` |
| `src/assemble.py` | Builds the processed tables from raw files |
| `src/model.py` | The Bayesian measurement model (PyMC) |
| `src/analysis.py` | Country estimates, population totals, Figures 1 and 2 |
| `src/validate.py` | Cross-validation, sensitivity runs, Figure 3 |
| `src/download.py` | Refreshes World Bank data from the live API |
| `outputs/` | Results: `country_estimates.csv`, `totals.csv`, `by_region.csv`, `cv_scores.csv`, `sensitivity.csv`, figures |

## Data sources and status

| File | Source | Status |
|---|---|---|
| `ayaburi2020_as_transcribed.csv` | Ayaburi et al. (2020) Appendix A (Doing Business 2020 SAIDI/SAIFI for calendar year 2018; 35 rows filled from Enterprise Surveys, including Lebanon) | 26 rows checked against the appendix, all match. Taiwan (high income) is missing and does not affect results |
| `regulator_recent.csv` | National SAIDI: China 2024, Indonesia 2024 (energy ministry report), Brazil 2025, Vietnam 2025 (EVN) | China and Brazil rest on press reports of official releases (URLs in the file) |
| `owid_1008085_outages_per_month.json`, `es_outages_per_month_latest_owid.csv` | Enterprise Survey outages per typical month to 2023, via Our World in Data (the World Bank API series has been archived) | Matches the World Bank API exactly where both cover the same survey. Updates 11 economies whose newest wave has frequency but no duration; duration is carried forward from the previous wave. Set `RRA_NEWER_FREQ=0` to switch this off |
| `es_in2_*`, `es_in3c_*` | World Bank Enterprise Surveys via the World Bank API (source 13), latest survey per economy with both outage frequency and duration | API copy last updated March 2022; newer waves are added through the Our World in Data file above |
| `wdi_*.csv` | World Development Indicators via the open-numbers GitHub mirror (October 2026 build) | `download.py` replaces these with the live API version |
| `afrobarometer_r10_reliability.csv` | Afrobarometer Round 10 (2024/2025), Dispatch AD1233 (September 2026) | 18 countries checked against the English edition, all match. The merged Round 10 microdata are now public and could replace these values |

## Known limitations

- Doing Business measured the utility serving each economy's largest business city, so the reference scale describes the main commercial grid, not rural networks.
- Utility-reported and firm-reported outage durations differ by a factor of about six. The headline count depends heavily on which yardstick the 12-hour standard is applied to; both are reported.
- The result for India decides about 1.4 billion people either way (probability of exceeding 12 h about 0.31 in the current run). Treat the central estimate as conditional on India's classification.
- Data vintages run from 2006 to 2025. Older observations count for less, but countries whose reliability collapsed after their last survey (Lebanon, Cuba, Ecuador, Ukraine) are underestimated; `validate.py` reports a run that counts them as unreliable.

## Data sources and credits

The code is released under the MIT licence (see `LICENSE`). The raw data files are redistributed for reproducibility and remain under their providers' terms:

- World Development Indicators and Enterprise Surveys indicators: World Bank, CC BY 4.0. https://data.worldbank.org and https://www.enterprisesurveys.org
- Our World in Data indicator 1008085 (processed from World Development Indicators): CC BY 4.0. https://ourworldindata.org/grapher/power-outages-in-firms-per-month
- Doing Business 2020 SAIDI/SAIFI as compiled in Ayaburi et al. (2020), *The Electricity Journal* 33:106828.
- Afrobarometer Round 10 national percentages as published in Dispatch AD1233 (September 2026). https://www.afrobarometer.org
- National reliability statistics: China Electricity Council/National Energy Administration, Indonesia Ministry of Energy and Mineral Resources, ANEEL (Brazil) and EVN (Vietnam); sources and URLs are listed in `data/raw/regulator_recent.csv`.
- Country codes: datasets/country-codes (Open Data Commons PDDL).

## Model run settings

`src/model.py` runs four chains of 3,000 draws after 3,000 tuning steps (about a minute). All R-hat values should be 1.005 or below; the script prints the largest. Results can differ in the third decimal place between machines because package versions differ.

## Citing

See `CITATION.cff`. A frozen, citable version of this repository will be archived at Zenodo with a DOI on release.
