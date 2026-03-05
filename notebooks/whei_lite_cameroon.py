# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.4
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # WHEI-lite Cameroon - End-to-end notebook (Colab compatible)
#
# This notebook executes the full pipeline and exports:
# - `docs/index.html`
# - `docs/assets/cameroon_adm1.geojson`
# - `docs/assets/summary_table.csv`
# - `data/outputs/*.csv|json`

# %% [markdown]
# ## 1) Install dependencies

# %%
import subprocess
import sys

subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "pandas",
        "geopandas",
        "shapely",
        "pyproj",
        "requests",
        "plotly",
        "numpy",
        "scikit-learn",
    ],
    check=False,
)

# %% [markdown]
# ## 2) Download setup (via script helpers)

# %%
import os
from pathlib import Path

os.makedirs("docs/assets", exist_ok=True)
os.makedirs("data/outputs", exist_ok=True)

import sys
sys.path.append("scripts")

import build_dashboard as bd

# %% [markdown]
# ## 3) Cleaning and harmonization
#
# Cleaning/harmonization is embedded in `build_pipeline` and includes:
# - ADM1 schema standardization,
# - healthsites column harmonization,
# - population join fallback rules.

# %% [markdown]
# ## 4) Spatial join points -> ADM1
#
# Performed in pipeline via `spatial_join_points_to_adm1(...)`.

# %% [markdown]
# ## 5) Aggregate indicators
#
# Performed in pipeline via `compute_indicators(...)`.

# %% [markdown]
# ## 6) Compute index
#
# Performed in pipeline via `compute_scores(...)` and optional PCA.

# %% [markdown]
# ## 7) Build figures
#
# Performed in pipeline via Plotly map + bar chart + table.

# %% [markdown]
# ## 8) Export docs/index.html
#
# Runs the full pipeline with default weights.

# %%
outputs = bd.build_pipeline(
    weights=(0.5, 0.3, 0.2),
    output_docs="docs",
    output_data="data/outputs",
    max_synth_points=200,
)
outputs

# %% [markdown]
# ## 9) Export data/outputs and docs/assets
#
# Already done by the pipeline; quick check below.

# %%
for k, v in outputs.items():
    print(f"{k}: {v}")

Path("docs/index.html").exists(), Path("docs/assets/cameroon_adm1.geojson").exists(), Path("docs/assets/summary_table.csv").exists()

# %% [markdown]
# Optional: display generated dashboard (works in notebook UI)

# %%
from IPython.display import IFrame

IFrame(src="docs/index.html", width="100%", height=700)
