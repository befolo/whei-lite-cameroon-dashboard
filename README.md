# WHEI-lite Cameroon

Portfolio project to build a composite **WHEI-lite** proxy index by Cameroon ADM1 regions from open data, then publish a static dashboard in `docs/index.html` for GitHub Pages.

## Project objective
Compute a regional composite score (ADM1) using open proxies and publish a static dashboard with:
- Choropleth map (WHEI-lite score)
- Top/bottom ADM1 bar chart
- Regional table (indicators + score)
- Method & limitations section
- Data sources section

## Open datasets
1. **Cameroon ADM boundaries (HDX / geoBoundaries package)**
- Dataset page: https://data.humdata.org/dataset/geoboundaries-admin-boundaries-for-cameroon
- Download method: CKAN API `package_show` (resource auto-detection)

2. **Cameroon Healthsites (HDX)**
- Dataset page: https://data.humdata.org/dataset/cameroon-healthsites
- Download method: CKAN API `package_show` (resource auto-detection)

3. **Population ADM1 CSV (HDX resource)**
- Direct CSV: https://data.humdata.org/dataset/e8db7923-6cd2-4974-ad57-14a157978cfd/resource/75d2954c-8f50-47d1-b48f-8d6dc589b663/download/cmr_admpop_adm1_2023.csv

## WHEI-lite indicators (ADM1 proxies)
- `I1_facilities_per_100k = facilities_count / population * 100000`
- `I2_activities_coverage_rate = share of facilities with non-empty Activities`
- `I3_facility_type_diversity = unique Nature of Facility categories / facilities_count`

Optional activity signal:
- If `Activities` contains SRH/MNCH keywords (`maternity|anc|family planning|hiv|syphilis|hepatitis|malaria`), compute `sgrh_signal_rate` and use it instead of plain I2 for scoring.

## Composite index method
1. Min-max normalize each indicator to [0,1] with zero-division guard.
2. Weighted average score:
- `score_whei_lite = 0.5 * I1 + 0.3 * I2_used + 0.2 * I3`
3. Rank regions descending by score.
4. Optional PCA (`scikit-learn`) is attempted; if not feasible, pipeline continues and dashboard reports `PCA not computed`.

## Robust fallback rules
- If HDX boundaries fail: fallback to geoBoundaries API ADM1 download.
- If Healthsites fail: create synthetic demo points (`max_synth_points`, default 200) in Cameroon extent and display warning.
- If population CSV fails: set `population = 1` with explicit warning (per-100k ratio becomes non-reliable).

## Repository layout
```text
.
├── README.md
├── .gitignore
├── scripts/
│   └── build_dashboard.py
├── notebooks/
│   └── whei_lite_cameroon.py
├── docs/
│   ├── index.html            # generated
│   └── assets/
│       ├── cameroon_adm1.geojson  # generated
│       └── summary_table.csv       # generated
└── data/
    └── outputs/
        ├── summary_table.csv       # generated
        ├── adm1_indicators.csv     # generated
        └── run_metadata.json       # generated
```

## How to run in Google Colab
### Option A: run notebook style file
1. Upload repo to Colab runtime (or clone in Colab).
2. Open and run `notebooks/whei_lite_cameroon.py` cells (jupytext style).

### Option B: run script directly
```bash
!pip install -q pandas geopandas shapely pyproj requests plotly numpy scikit-learn
!python scripts/build_dashboard.py
```

Optional CLI flags:
```bash
!python scripts/build_dashboard.py --weights 0.5 0.3 0.2 --output-docs docs --output-data data/outputs --max-synth-points 200
```

## Local run
```bash
python scripts/build_dashboard.py
```

Then open `docs/index.html` by double click (no server required).

## Data dictionary
### `docs/assets/summary_table.csv`
- `ADM1_PCODE`: regional code if available
- `ADM1_NAME`: region name
- `population`: ADM1 population used in calculations
- `facilities_count`: number of facilities assigned to ADM1
- `activities_non_empty_count`: facilities with non-empty activities
- `facility_type_unique_count`: distinct facility type count
- `I1_facilities_per_100k`: facilities per 100k population
- `I2_activities_coverage_rate`: non-empty activities share
- `I3_facility_type_diversity`: diversity ratio
- `I2_or_sgrh_used`: indicator actually used as I2 contribution (`I2_activities_coverage_rate` or `sgrh_signal_rate`)
- `score_whei_lite`: final composite score
- `rank_desc`: descending score rank
- `warnings`: fallback flags used for the run

### `docs/assets/cameroon_adm1.geojson`
ADM1 geometry + score fields for map rendering:
- `ADM1_PCODE`, `ADM1_NAME`, `population`, `facilities_count`,
- `I1_facilities_per_100k`, `I2_activities_coverage_rate`, `I3_facility_type_diversity`,
- `score_whei_lite`, `rank_desc`, `warnings`, `geometry`

### `data/outputs/adm1_indicators.csv`
Extended non-geometry analytical export with intermediate columns (including normalized indicators and optional PCA columns if computed).

### `data/outputs/run_metadata.json`
- `timestamp_utc`
- `sources_used`
- `fallbacks_triggered`
- `pca_status`
- `notes`

## Acceptance checklist
- Notebook/script runs end-to-end on Colab without API key.
- Generates static `docs/index.html` and `docs/assets/*`.
- Dashboard includes map, bar chart, and table with ADM1 + I1/I2/I3 + score.
- Method, limits, and source traceability are included.

## GitHub Pages deployment
1. Push repo to GitHub.
2. Go to **Settings > Pages**.
3. Source: **Deploy from a branch**.
4. Branch: `main`, folder: `/docs`.
5. Save.

Expected URL:
- `https://<GITHUB_USER>.github.io/<REPO_NAME>/`

## Exact git commands
```bash
git init
git checkout -b main
git add .
git commit -m "Initial commit: WHEI-lite Cameroon dashboard pipeline"

git remote add origin https://github.com/<GITHUB_USER>/<REPO_NAME>.git
git push -u origin main
```

## Limits
- Indicators are proxies and do not measure service quality directly.
- Source schema can change over time on HDX; script includes robust format detection and fallbacks.
- Static HTML uses Plotly CDN for JS loading.
