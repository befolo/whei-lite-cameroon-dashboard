#!/usr/bin/env python3
"""Build WHEI-lite Cameroon static dashboard and outputs.

This script is designed for Google Colab and local execution without API keys.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import unicodedata
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import sample_colorscale
import requests

try:
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, Point, Polygon
except Exception as exc:  # pragma: no cover
    raise RuntimeError("geopandas and shapely are required") from exc


CKAN_PACKAGE_SHOW = "https://data.humdata.org/api/3/action/package_show?id={dataset_slug}"
BOUNDARIES_DATASET_SLUG = "geoboundaries-admin-boundaries-for-cameroon"
HEALTHSITES_DATASET_SLUG = "cameroon-healthsites"
POPULATION_CSV_URL = (
    "https://data.humdata.org/dataset/e8db7923-6cd2-4974-ad57-14a157978cfd/"
    "resource/75d2954c-8f50-47d1-b48f-8d6dc589b663/download/cmr_admpop_adm1_2023.csv"
)
GEOBOUNDARIES_FALLBACK_URL = "https://www.geoboundaries.org/api/current/gbOpen/CMR/ADM1/"
SRH_REGEX = re.compile(
    r"maternity|anc|family planning|hiv|syphilis|hepatitis|malaria",
    flags=re.IGNORECASE,
)


@dataclass
class RunContext:
    sources_used: Dict[str, str]
    fallbacks_triggered: List[str]
    notes: List[str]
    pca_status: str = "not_computed"
    map_feature_count: int = 0
    map_location_count: int = 0
    population_column_selected: str = "not_selected"
    population_match_rate: float = 0.0


def _safe_print(msg: str) -> None:
    print(msg, flush=True)


def minmax_series(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    smin = float(s.min())
    smax = float(s.max())
    if np.isclose(smax, smin):
        return pd.Series(np.zeros(len(s), dtype=float), index=s.index)
    return (s - smin) / (smax - smin)


def color_for_value(value: float, vmin: float, vmax: float, colorscale: List[Tuple[float, str]]) -> str:
    palette = [c for _, c in colorscale]
    if np.isclose(vmax, vmin):
        return str(sample_colorscale(palette, [1.0])[0])
    t = (float(value) - float(vmin)) / (float(vmax) - float(vmin))
    t = max(0.0, min(1.0, t))
    return str(sample_colorscale(palette, [t])[0])


def color_luminance(color: str) -> float:
    c = color.strip().lower()
    if c.startswith("rgb(") and c.endswith(")"):
        parts = c[4:-1].split(",")
        if len(parts) == 3:
            r, g, b = [float(p.strip()) for p in parts]
            return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    if c.startswith("#") and len(c) == 7:
        r = int(c[1:3], 16)
        g = int(c[3:5], 16)
        b = int(c[5:7], 16)
        return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    return 1.0


def normalize_name(value: object) -> str:
    txt = "" if pd.isna(value) else str(value)
    txt = unicodedata.normalize("NFKD", txt)
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    txt = txt.strip().upper()
    txt = re.sub(r"\s+", " ", txt)
    txt = re.sub(r"[^A-Z0-9]+", "", txt)
    return txt


def request_json(url: str, timeout: int = 45) -> Dict:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.json()


def download_file(url: str, output_path: Path, timeout: int = 60) -> Path:
    response = requests.get(url, timeout=timeout, stream=True)
    response.raise_for_status()
    with output_path.open("wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 128):
            if chunk:
                f.write(chunk)
    return output_path


def ckan_package_show(dataset_slug: str) -> Dict:
    url = CKAN_PACKAGE_SHOW.format(dataset_slug=dataset_slug)
    data = request_json(url)
    if not data.get("success"):
        raise RuntimeError(f"CKAN package_show failed for {dataset_slug}")
    return data["result"]


def detect_resource_type(resource: Dict) -> str:
    text = " ".join(
        [
            str(resource.get("format", "")),
            str(resource.get("name", "")),
            str(resource.get("url", "")),
        ]
    ).lower()
    if "geojson" in text or ".geojson" in text or text.endswith(".json"):
        return "geojson"
    if "shp" in text or "shapefile" in text or text.endswith(".zip"):
        return "shapefile_zip"
    if "csv" in text or text.endswith(".csv"):
        return "csv"
    return "other"


def prioritize_resources(resources: List[Dict], require_adm1_hint: bool = False) -> List[Dict]:
    def score(res: Dict) -> Tuple[int, int]:
        rtype = detect_resource_type(res)
        base = {"geojson": 0, "shapefile_zip": 1, "csv": 2}.get(rtype, 99)
        txt = f"{res.get('name', '')} {res.get('url', '')}".lower()
        adm1_bonus = 0
        if require_adm1_hint:
            adm1_bonus = 0 if ("adm1" in txt or "admin1" in txt) else 1
        return (adm1_bonus, base)

    return sorted(resources, key=score)


def _find_first_existing(cols: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _find_first_containing(cols: List[str], keywords: List[str]) -> Optional[str]:
    for c in cols:
        lc = c.lower()
        if any(k in lc for k in keywords):
            return c
    return None


def _guess_categorical_column(df: pd.DataFrame, excluded: List[str]) -> Optional[str]:
    candidates: List[Tuple[float, str]] = []
    for c in df.columns:
        if c in excluded:
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            continue
        non_null_ratio = float(s.notna().mean()) if len(s) else 0.0
        nunique = int(s.dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique())
        if non_null_ratio < 0.3 or nunique < 2 or nunique > 60:
            continue
        candidates.append((non_null_ratio, c))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _find_pop_column(df: pd.DataFrame) -> Tuple[Optional[str], str]:
    cols = df.columns.tolist()
    lower_map = {c.lower(): c for c in cols}

    aliases = [
        "population",
        "pop",
        "total_population",
        "tot_pop",
        "adm1_pop",
        "t_tl",
        "tot_p",
        "pop_total",
    ]
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias], f"alias_exact:{alias}"

    for c in cols:
        lc = c.lower()
        if any(alias in lc for alias in aliases):
            return c, f"alias_contains:{c}"

    excluded_keywords = ["lat", "lon", "long", "x", "y", "id", "code", "pct", "percent", "rate", "year"]
    candidates: List[Tuple[float, str]] = []
    for c in cols:
        lc = c.lower()
        if any(k in lc for k in excluded_keywords):
            continue
        numeric = pd.to_numeric(df[c], errors="coerce")
        non_null_ratio = float(numeric.notna().mean()) if len(numeric) else 0.0
        positive = numeric[numeric > 0]
        if non_null_ratio < 0.6 or positive.empty:
            continue
        median = float(positive.median())
        if median < 50:
            continue
        candidates.append((median, c))

    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1], f"numeric_heuristic:{candidates[0][1]}"

    return None, "not_detected"


def load_geo_from_resource(resource: Dict, tmpdir: Path) -> gpd.GeoDataFrame:
    url = resource.get("url")
    if not url:
        raise RuntimeError("Resource has no URL")

    rtype = detect_resource_type(resource)
    if rtype == "geojson":
        file_path = tmpdir / f"resource_{resource.get('id', 'x')}.geojson"
        download_file(url, file_path)
        return gpd.read_file(file_path)

    if rtype == "shapefile_zip":
        zip_path = tmpdir / f"resource_{resource.get('id', 'x')}.zip"
        download_file(url, zip_path)
        extract_dir = tmpdir / f"extract_{resource.get('id', 'x')}"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        shp_candidates = list(extract_dir.rglob("*.shp"))
        if not shp_candidates:
            raise RuntimeError("No .shp found in shapefile zip")
        return gpd.read_file(shp_candidates[0])

    if rtype == "csv":
        file_path = tmpdir / f"resource_{resource.get('id', 'x')}.csv"
        download_file(url, file_path)
        df = pd.read_csv(file_path)
        lon_col = _find_first_existing(df.columns.tolist(), ["lon", "long", "longitude", "x", "Long", "LONG"])
        lat_col = _find_first_existing(df.columns.tolist(), ["lat", "latitude", "y", "Lat", "LAT"])
        if lon_col and lat_col:
            return gpd.GeoDataFrame(
                df,
                geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
                crs="EPSG:4326",
            )
        raise RuntimeError("CSV resource has no detectable coordinates")

    raise RuntimeError("Unsupported resource type")


def standardize_adm1(adm1_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = adm1_gdf.copy()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326", allow_override=True)
    else:
        gdf = gdf.to_crs("EPSG:4326")

    name_col = _find_first_existing(
        gdf.columns.tolist(),
        [
            "ADM1_NAME",
            "ADM1_EN",
            "ADM1_FR",
            "shapeName",
            "NAME_1",
            "name_1",
            "admin1Name",
            "adm1_name",
            "prov_name",
            "name",
        ],
    )
    pcode_col = _find_first_existing(
        gdf.columns.tolist(),
        [
            "ADM1_PCODE",
            "adm1_pcode",
            "shapeID",
            "HASC_1",
            "ID_1",
            "pcode",
        ],
    )

    if name_col is None:
        raise RuntimeError("Unable to detect ADM1 name column")

    gdf["ADM1_NAME"] = gdf[name_col].astype(str).str.strip()
    if pcode_col is None:
        gdf["ADM1_PCODE"] = [f"CMR_ADM1_{i+1:02d}" for i in range(len(gdf))]
    else:
        gdf["ADM1_PCODE"] = gdf[pcode_col].astype(str).str.strip()

    gdf = gdf[~gdf.geometry.isna()].copy()
    gdf = gdf[gdf.geometry.is_valid].copy()
    gdf = gdf[["ADM1_PCODE", "ADM1_NAME", "geometry"]].copy()
    gdf = gdf.drop_duplicates(subset=["ADM1_PCODE", "ADM1_NAME"])
    return gdf.reset_index(drop=True)


def fetch_boundaries_adm1(ctx: RunContext, tmpdir: Path) -> gpd.GeoDataFrame:
    try:
        package = ckan_package_show(BOUNDARIES_DATASET_SLUG)
        resources = prioritize_resources(package.get("resources", []), require_adm1_hint=True)
        for resource in resources:
            try:
                gdf = load_geo_from_resource(resource, tmpdir)
                adm1 = standardize_adm1(gdf)
                if len(adm1) > 0:
                    ctx.sources_used["boundaries"] = resource.get("url", "")
                    return adm1
            except Exception:
                continue
        raise RuntimeError("No usable ADM1 boundaries from HDX resources")
    except Exception as err:
        _safe_print(f"[WARN] HDX boundaries failed: {err}")

    # Fallback to geoBoundaries public API
    try:
        info = request_json(GEOBOUNDARIES_FALLBACK_URL)
        gj_url = info.get("gjDownloadURL") or info.get("gjDownloadUrl")
        if not gj_url:
            raise RuntimeError("geoBoundaries API missing gjDownloadURL")
        file_path = tmpdir / "geoboundaries_adm1.geojson"
        download_file(gj_url, file_path)
        gdf = gpd.read_file(file_path)
        adm1 = standardize_adm1(gdf)
        if len(adm1) == 0:
            raise RuntimeError("geoBoundaries returned empty ADM1")
        ctx.sources_used["boundaries"] = gj_url
        ctx.fallbacks_triggered.append("boundaries_hdx_to_geoboundaries")
        ctx.notes.append("Boundaries fallback: HDX unavailable, used geoBoundaries API.")
        return adm1
    except Exception as err:
        raise RuntimeError(f"No ADM1 boundaries available from HDX or fallback: {err}") from err


def harmonize_health_columns(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    cols = out.columns.tolist()

    name_col = _find_first_existing(cols, ["Name", "name", "facility_name", "FacilityName", "#name"])
    if name_col is None:
        name_col = _find_first_containing(cols, ["name", "facility", "site"])

    nature_col = _find_first_existing(
        cols,
        [
            "Nature of Facility",
            "nature_of_facility",
            "facility_type",
            "type",
            "Type",
            "amenity",
            "#facility+type",
        ],
    )
    if nature_col is None:
        nature_col = _find_first_containing(cols, ["nature", "amenity", "facility_type", "type"])

    act_col = _find_first_existing(cols, ["Activities", "activities", "services", "Services", "#activity"])
    if act_col is None:
        act_col = _find_first_containing(cols, ["activity", "service", "services", "offered", "offer"])

    if name_col:
        out["Name"] = out[name_col].astype(str)
    else:
        out["Name"] = [f"Facility {i+1}" for i in range(len(out))]

    if nature_col:
        out["Nature of Facility"] = out[nature_col].astype(str)
    else:
        guessed_nature_col = _guess_categorical_column(out, excluded=["Name", "geometry"])
        out["Nature of Facility"] = out[guessed_nature_col].astype(str) if guessed_nature_col else ""

    activity_hint_cols = [
        c
        for c in cols
        if any(k in c.lower() for k in ["hiv", "anc", "maternity", "family", "malaria", "service", "activity"])
        and c != act_col
    ]

    def _compact_activity_row(row: pd.Series) -> str:
        labels = []
        for c in activity_hint_cols:
            v = str(row.get(c, "")).strip().lower()
            if v in {"", "nan", "none", "false", "0", "no", "n", "unknown"}:
                continue
            labels.append(c)
        return "; ".join(labels)

    if act_col:
        out["Activities"] = out[act_col].astype(str)
        if activity_hint_cols:
            hints = out.apply(_compact_activity_row, axis=1)
            empty_mask = out["Activities"].fillna("").astype(str).str.strip().eq("")
            out.loc[empty_mask, "Activities"] = hints[empty_mask]
    elif activity_hint_cols:
        out["Activities"] = out.apply(_compact_activity_row, axis=1)
    else:
        out["Activities"] = ""

    if out.crs is None:
        out = out.set_crs("EPSG:4326", allow_override=True)
    else:
        out = out.to_crs("EPSG:4326")

    out = out[~out.geometry.isna()].copy()
    out = out[out.geometry.geom_type.isin(["Point", "MultiPoint"])].copy()
    out = out[["Name", "Nature of Facility", "Activities", "geometry"]].copy()
    return out.reset_index(drop=True)


def fetch_healthsites(ctx: RunContext, tmpdir: Path) -> Optional[gpd.GeoDataFrame]:
    try:
        package = ckan_package_show(HEALTHSITES_DATASET_SLUG)
        resources = prioritize_resources(package.get("resources", []), require_adm1_hint=False)
        for resource in resources:
            try:
                gdf = load_geo_from_resource(resource, tmpdir)
                pts = harmonize_health_columns(gdf)
                if len(pts) > 0:
                    ctx.sources_used["healthsites"] = resource.get("url", "")
                    return pts
            except Exception:
                continue
        raise RuntimeError("No usable healthsites resource")
    except Exception as err:
        _safe_print(f"[WARN] HDX healthsites failed: {err}")
        return None


def generate_synthetic_points(adm1: gpd.GeoDataFrame, n_points: int = 200) -> gpd.GeoDataFrame:
    rng = np.random.default_rng(42)
    bbox = adm1.total_bounds  # minx, miny, maxx, maxy
    union_geom = adm1.unary_union

    points = []
    max_iter = n_points * 80
    i = 0
    while len(points) < n_points and i < max_iter:
        i += 1
        x = rng.uniform(bbox[0], bbox[2])
        y = rng.uniform(bbox[1], bbox[3])
        p = Point(x, y)
        if union_geom.contains(p):
            points.append(p)

    if len(points) < n_points:
        # Last-resort: accept bbox points
        while len(points) < n_points:
            x = rng.uniform(bbox[0], bbox[2])
            y = rng.uniform(bbox[1], bbox[3])
            points.append(Point(x, y))

    natures = ["Hospital", "Clinic", "Health Center", "Dispensary"]
    activities = [
        "maternity, anc",
        "family planning",
        "hiv testing",
        "general consultation",
        "",
    ]

    df = pd.DataFrame(
        {
            "Name": [f"Synthetic Facility {idx+1}" for idx in range(n_points)],
            "Nature of Facility": [natures[idx % len(natures)] for idx in range(n_points)],
            "Activities": [activities[idx % len(activities)] for idx in range(n_points)],
        }
    )
    gdf = gpd.GeoDataFrame(df, geometry=points, crs="EPSG:4326")
    return gdf


def load_population_df(ctx: RunContext) -> Optional[pd.DataFrame]:
    try:
        pop = pd.read_csv(POPULATION_CSV_URL)
        pop_cols = pop.columns.tolist()

        pcode_col = _find_first_existing(
            pop_cols,
            ["ADM1_PCODE", "adm1_pcode", "admin1Pcod", "Pcode", "pcode"],
        )
        name_col = _find_first_existing(
            pop_cols,
            ["ADM1_NAME", "adm1_name", "ADM1_EN", "ADM1_FR", "admin1Name", "NAME_1", "name", "admin1"],
        )
        pop_col, pop_detection_reason = _find_pop_column(pop)

        if pop_col is None:
            raise RuntimeError(f"Population column not detected. Available columns: {pop_cols}")

        ctx.population_column_selected = pop_col
        ctx.notes.append(f"Population column selected: {pop_col} ({pop_detection_reason}).")

        out = pd.DataFrame()
        out["population"] = pd.to_numeric(pop[pop_col], errors="coerce").fillna(0)
        out["ADM1_PCODE"] = pop[pcode_col].astype(str).str.strip() if pcode_col else ""
        out["ADM1_NAME"] = pop[name_col].astype(str).str.strip() if name_col else ""

        out = out[(out["ADM1_PCODE"] != "") | (out["ADM1_NAME"] != "")].copy()
        if len(out) == 0:
            raise RuntimeError("Population dataset has no usable ADM1 keys")

        ctx.sources_used["population"] = POPULATION_CSV_URL
        return out
    except Exception as err:
        _safe_print(f"[WARN] Population CSV failed: {err}")
        return None


def attach_population(adm1: gpd.GeoDataFrame, pop_df: Optional[pd.DataFrame], ctx: RunContext) -> gpd.GeoDataFrame:
    out = adm1.copy()
    if pop_df is None:
        out["population"] = 1.0
        ctx.population_column_selected = "fallback_population_1"
        ctx.population_match_rate = 0.0
        ctx.fallbacks_triggered.append("population_default_one")
        ctx.notes.append("Population fallback: source unavailable; set population=1 for all ADM1.")
        return out

    merged = None
    if "ADM1_PCODE" in pop_df.columns and pop_df["ADM1_PCODE"].astype(str).str.len().gt(0).any():
        candidate = out.merge(pop_df[["ADM1_PCODE", "population"]], on="ADM1_PCODE", how="left")
        pcode_match_rate = float(candidate["population"].notna().mean()) if len(candidate) else 0.0
        if pcode_match_rate >= 0.5:
            ctx.notes.append(f"Population join used ADM1_PCODE (match rate: {pcode_match_rate:.1%}).")
            merged = candidate
        else:
            ctx.notes.append(f"ADM1_PCODE population join too weak ({pcode_match_rate:.1%}); falling back to name join.")

    if merged is None:
        out["ADM1_NAME_NORM"] = out["ADM1_NAME"].map(normalize_name)
        pop_tmp = pop_df.copy()
        pop_tmp["ADM1_NAME_NORM"] = pop_tmp["ADM1_NAME"].map(normalize_name)
        merged = out.merge(pop_tmp[["ADM1_NAME_NORM", "population"]], on="ADM1_NAME_NORM", how="left")
        merged = merged.drop(columns=["ADM1_NAME_NORM"], errors="ignore")
        name_match_rate = float(merged["population"].notna().mean()) if len(merged) else 0.0
        ctx.notes.append(f"Population join used ADM1_NAME normalized (match rate: {name_match_rate:.1%}).")

    ctx.population_match_rate = float(merged["population"].notna().mean()) if len(merged) else 0.0
    if np.isclose(ctx.population_match_rate, 0.0):
        if "population_join_failed_default_one" not in ctx.fallbacks_triggered:
            ctx.fallbacks_triggered.append("population_join_failed_default_one")
    merged["population"] = pd.to_numeric(merged["population"], errors="coerce").fillna(1.0)
    merged["population"] = merged["population"].replace(0, 1.0)
    if ctx.population_match_rate < 1.0:
        missing_count = int((merged["population"] == 1.0).sum())
        ctx.notes.append(f"Population default=1 applied to {missing_count} region(s).")
    return merged


def spatial_join_points_to_adm1(points: gpd.GeoDataFrame, adm1: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    pts = points.copy()
    if pts.crs is None:
        pts = pts.set_crs("EPSG:4326", allow_override=True)
    else:
        pts = pts.to_crs(adm1.crs)

    adm_key = adm1[["ADM1_PCODE", "ADM1_NAME", "geometry"]].copy()
    try:
        joined = gpd.sjoin(pts, adm_key, how="left", predicate="within")
    except Exception:
        try:
            joined = gpd.sjoin(pts, adm_key, how="left", predicate="intersects")
        except Exception:
            # Spatial-index-free fallback for environments where sjoin deps are missing.
            def locate(point):
                hits = adm_key[adm_key.geometry.contains(point)]
                if len(hits) == 0:
                    hits = adm_key[adm_key.geometry.intersects(point)]
                if len(hits) == 0:
                    return pd.Series({"ADM1_PCODE": np.nan, "ADM1_NAME": np.nan})
                row = hits.iloc[0]
                return pd.Series({"ADM1_PCODE": row["ADM1_PCODE"], "ADM1_NAME": row["ADM1_NAME"]})

            mapping = pts.geometry.apply(locate)
            joined = pts.join(mapping)

    joined = joined.drop(columns=[c for c in ["index_right"] if c in joined.columns])
    return joined


def compute_indicators(adm1_pop: gpd.GeoDataFrame, joined_points: gpd.GeoDataFrame) -> pd.DataFrame:
    points = joined_points.copy()
    points = points[points["ADM1_NAME"].notna()].copy()

    invalid_tokens = {"", "nan", "none", "null", "n/a", "na", "unknown", "no", "false", "0", "n"}
    points["activities_clean"] = points["Activities"].fillna("").astype(str).str.strip()
    points["nature_clean"] = points["Nature of Facility"].fillna("").astype(str).str.strip()
    points.loc[points["activities_clean"].str.lower().isin(invalid_tokens), "activities_clean"] = ""
    points.loc[points["nature_clean"].str.lower().isin(invalid_tokens), "nature_clean"] = ""
    points["activities_non_empty"] = points["activities_clean"].ne("")
    points["sgrh_signal"] = points["activities_clean"].str.contains(SRH_REGEX, regex=True, na=False)

    grouped = (
        points.groupby(["ADM1_PCODE", "ADM1_NAME"], as_index=False)
        .agg(
            facilities_count=("Name", "size"),
            activities_non_empty_count=("activities_non_empty", "sum"),
            facility_type_unique_count=("nature_clean", lambda s: s[s != ""].nunique()),
            sgrh_signal_count=("sgrh_signal", "sum"),
        )
    )

    summary = adm1_pop[["ADM1_PCODE", "ADM1_NAME", "population"]].copy()
    summary = summary.merge(grouped, on=["ADM1_PCODE", "ADM1_NAME"], how="left")

    for col in [
        "facilities_count",
        "activities_non_empty_count",
        "facility_type_unique_count",
        "sgrh_signal_count",
    ]:
        summary[col] = pd.to_numeric(summary[col], errors="coerce").fillna(0)

    summary["I1_facilities_per_100k"] = np.where(
        summary["population"] > 0,
        summary["facilities_count"] / summary["population"] * 100000,
        0.0,
    )
    summary["I2_activities_coverage_rate"] = np.where(
        summary["facilities_count"] > 0,
        summary["activities_non_empty_count"] / summary["facilities_count"],
        0.0,
    )
    summary["I3_facility_type_diversity"] = np.where(
        summary["facilities_count"] > 0,
        summary["facility_type_unique_count"] / summary["facilities_count"],
        0.0,
    )
    summary["sgrh_signal_rate"] = np.where(
        summary["facilities_count"] > 0,
        summary["sgrh_signal_count"] / summary["facilities_count"],
        0.0,
    )

    use_sgrh = summary["sgrh_signal_count"].sum() > 0
    score_input_col = "sgrh_signal_rate" if use_sgrh else "I2_activities_coverage_rate"
    summary["I2_or_sgrh_used"] = score_input_col

    return summary, score_input_col


def compute_scores(summary: pd.DataFrame, score_input_col: str, weights: Tuple[float, float, float]) -> pd.DataFrame:
    out = summary.copy()

    out["I1_norm"] = minmax_series(out["I1_facilities_per_100k"])
    out["I2_norm"] = minmax_series(out[score_input_col])
    out["I3_norm"] = minmax_series(out["I3_facility_type_diversity"])

    w1, w2, w3 = weights
    out["score_whei_lite"] = w1 * out["I1_norm"] + w2 * out["I2_norm"] + w3 * out["I3_norm"]
    out["rank_desc"] = out["score_whei_lite"].rank(method="dense", ascending=False).astype(int)

    return out


def try_compute_pca(summary: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    out = summary.copy()
    try:
        from sklearn.decomposition import PCA

        arr = out[["I1_norm", "I2_norm", "I3_norm"]].to_numpy(dtype=float)
        if arr.shape[0] < 2 or float(np.nanstd(arr)) == 0.0:
            return out, "not_computed"
        pca = PCA(n_components=1)
        comp = pca.fit_transform(arr).reshape(-1)
        out["pca_component1"] = comp
        out["pca_component1_norm"] = minmax_series(out["pca_component1"])
        return out, "computed"
    except Exception:
        return out, "not_computed"

def build_figures(geo_df: gpd.GeoDataFrame) -> Tuple[go.Figure, go.Figure, go.Figure, Dict[str, int]]:
    map_df = geo_df.copy().reset_index(drop=True)

    # Types propres
    map_df["ADM1_NAME"] = map_df["ADM1_NAME"].astype(str).str.strip()
    map_df["ADM1_PCODE"] = map_df["ADM1_PCODE"].astype(str).str.strip()

    numeric_cols = [
        "facilities_count",
        "activities_non_empty_count",
        "I1_facilities_per_100k",
        "I2_activities_coverage_rate",
        "I3_facility_type_diversity",
        "score_whei_lite",
        "rank_desc",
    ]
    for col in numeric_cols:
        if col in map_df.columns:
            map_df[col] = pd.to_numeric(map_df[col], errors="coerce").fillna(0.0)

    # IMPORTANT:
    # on utilise ADM1_NAME comme identifiant de carte
    # pour éviter les problèmes de matching avec des PCode très longs et numériques
    map_df["map_id"] = map_df["ADM1_NAME"]

    score_colorscale: List[Tuple[float, str]] = [
        (0.0, "#fde68a"),
        (0.25, "#93c5fd"),
        (0.5, "#60a5fa"),
        (0.75, "#3b82f6"),
        (1.0, "#1d4ed8"),
    ]

    # GeoJSON minimal et propre
    geojson_df = map_df[
        [
            "map_id",
            "ADM1_NAME",
            "ADM1_PCODE",
            "I1_facilities_per_100k",
            "I2_activities_coverage_rate",
            "I3_facility_type_diversity",
            "score_whei_lite",
            "geometry",
        ]
    ].copy()

    geojson_obj = json.loads(geojson_df.to_json())

    for feature in geojson_obj["features"]:
        fid = str(feature["properties"]["map_id"]).strip()
        feature["id"] = fid

    locations = map_df["map_id"].astype(str).str.strip()
    feature_ids = {str(f["id"]).strip() for f in geojson_obj["features"]}

    missing_in_geojson = sorted(set(locations) - feature_ids)
    missing_in_locations = sorted(feature_ids - set(locations))

    map_diag = {
        "map_feature_count": len(geojson_obj.get("features", [])),
        "map_location_count": int(locations.nunique()),
    }

    if missing_in_geojson:
        raise RuntimeError(f"Locations absentes du GeoJSON: {missing_in_geojson}")
    if missing_in_locations:
        print(f"[WARN] Features GeoJSON sans score associé: {missing_in_locations}")

    zmin = float(map_df["score_whei_lite"].min()) if len(map_df) else 0.0
    zmax = float(map_df["score_whei_lite"].max()) if len(map_df) else 1.0
    if np.isclose(zmin, zmax):
        zmax = zmin + 1e-9

    fig_map = go.Figure(
        data=go.Choropleth(
            geojson=geojson_obj,
            locations=locations,
            z=map_df["score_whei_lite"],
            featureidkey="id",
            locationmode="geojson-id",
            text=map_df["ADM1_NAME"],
            zmin=zmin,
            zmax=zmax,
            colorscale=[[p, c] for p, c in score_colorscale],
            marker_line_color="#0f172a",
            marker_line_width=1.4,
            colorbar=dict(
                title="Score",
                tickformat=".3f",
            ),
            customdata=np.stack(
                [
                    map_df["ADM1_PCODE"].astype(str).to_numpy(),
                    map_df["I1_facilities_per_100k"].astype(float).to_numpy(),
                    map_df["I2_activities_coverage_rate"].astype(float).to_numpy(),
                    map_df["I3_facility_type_diversity"].astype(float).to_numpy(),
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "ADM1_PCODE: %{customdata[0]}<br>"
                "Score: %{z:.3f}<br>"
                "I1 facilities/100k: %{customdata[1]:.2f}<br>"
                "I2 activities coverage: %{customdata[2]:.3f}<br>"
                "I3 type diversity: %{customdata[3]:.3f}<extra></extra>"
            ),
        )
    )

    def _iter_polygons(geom):
        if isinstance(geom, Polygon):
            yield geom
        elif isinstance(geom, MultiPolygon):
            for poly in geom.geoms:
                yield poly

    lon_lines = []
    lat_lines = []
    for geom in map_df.geometry:
        for poly in _iter_polygons(geom):
            x, y = poly.exterior.xy
            lon_lines.extend(list(x) + [None])
            lat_lines.extend(list(y) + [None])

    fig_map.add_trace(
        go.Scattergeo(
            lon=lon_lines,
            lat=lat_lines,
            mode="lines",
            line=dict(color="#0b1324", width=1.5),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig_map.update_geos(
        fitbounds="locations",
        visible=False,
        projection_type="mercator",
        showcountries=False,
        showcoastlines=False,
        bgcolor="rgba(0,0,0,0)",
    )

    fig_map.update_layout(
        title="WHEI-lite score by ADM1 region (Cameroon)",
        margin=dict(l=0, r=0, t=52, b=0),
        height=560,
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    top = map_df.nlargest(5, "score_whei_lite")[["ADM1_NAME", "score_whei_lite"]].copy()
    top["group"] = "Top 5"
    bottom = map_df.nsmallest(5, "score_whei_lite")[["ADM1_NAME", "score_whei_lite"]].copy()
    bottom["group"] = "Bottom 5"
    bars = pd.concat([top, bottom], ignore_index=True)

    fig_bar = px.bar(
        bars,
        x="ADM1_NAME",
        y="score_whei_lite",
        color="group",
        barmode="group",
        title="Top 5 and Bottom 5 regions by WHEI-lite score",
        color_discrete_map={"Top 5": "#0ea5a6", "Bottom 5": "#ef4444"},
    )
    fig_bar.update_layout(
        xaxis_title="ADM1 region",
        yaxis_title="Score (0-1)",
        height=430,
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend_title_text="Group",
    )

    table_df = map_df[
        [
            "ADM1_NAME",
            "facilities_count",
            "activities_non_empty_count",
            "I1_facilities_per_100k",
            "I2_activities_coverage_rate",
            "I3_facility_type_diversity",
            "score_whei_lite",
            "rank_desc",
        ]
    ].sort_values("rank_desc")

    nrows = len(table_df)
    score_cell_colors = [
        color_for_value(v, zmin, zmax, score_colorscale) for v in table_df["score_whei_lite"].tolist()
    ]
    score_text_colors = ["#ffffff" if color_luminance(c) < 0.56 else "#0f172a" for c in score_cell_colors]
    col_fill_default = ["#f8fafc"] * nrows

    table_fill = [
        score_cell_colors,   # ADM1_NAME
        col_fill_default,    # facilities
        col_fill_default,    # activities_non_empty
        col_fill_default,    # I1
        col_fill_default,    # I2
        col_fill_default,    # I3
        score_cell_colors,   # score
        col_fill_default,    # rank
    ]

    default_font_col = ["#0f172a"] * nrows
    table_font_colors = [
        score_text_colors,
        default_font_col,
        default_font_col,
        default_font_col,
        default_font_col,
        default_font_col,
        score_text_colors,
        default_font_col,
    ]

    fig_table = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=[
                        "ADM1_NAME",
                        "facilities",
                        "activities non-empty",
                        "I1 facilities/100k",
                        "I2 activities coverage",
                        "I3 type diversity",
                        "score",
                        "rank",
                    ],
                    fill_color="#0f172a",
                    font=dict(color="white", size=12),
                    align="left",
                ),
                cells=dict(
                    values=[
                        table_df["ADM1_NAME"].tolist(),
                        table_df["facilities_count"].astype(int).tolist(),
                        table_df["activities_non_empty_count"].astype(int).tolist(),
                        table_df["I1_facilities_per_100k"].round(2).tolist(),
                        table_df["I2_activities_coverage_rate"].round(3).tolist(),
                        table_df["I3_facility_type_diversity"].round(3).tolist(),
                        table_df["score_whei_lite"].round(3).tolist(),
                        table_df["rank_desc"].tolist(),
                    ],
                    align="left",
                    fill_color=table_fill,
                    font=dict(color=table_font_colors),
                    height=24,
                ),
            )
        ]
    )
    fig_table.update_layout(
        title="Regional indicators table (score color aligned with map scale)",
        height=470,
        paper_bgcolor="white",
        margin=dict(l=0, r=0, t=46, b=0),
    )

    return fig_map, fig_bar, fig_table, map_diag

def render_dashboard_html(
    fig_map: go.Figure,
    fig_bar: go.Figure,
    fig_table: go.Figure,
    ctx: RunContext,
    summary_df: pd.DataFrame,
    weights: Tuple[float, float, float],
) -> str:
    map_html = pio.to_html(fig_map, include_plotlyjs="cdn", full_html=False)
    bar_html = pio.to_html(fig_bar, include_plotlyjs=False, full_html=False)
    table_html = pio.to_html(fig_table, include_plotlyjs=False, full_html=False)

    fallback_label = {
        "population_default_one": "Population source unavailable: population=1 used for all regions (I1 becomes artificially inflated).",
        "population_join_failed_default_one": "Population file loaded but could not be matched to ADM1 boundaries; population=1 used for unmatched regions.",
        "healthsites_to_synthetic_points": "Healthsites unavailable: synthetic demo points were used.",
        "boundaries_hdx_to_geoboundaries": "HDX ADM1 boundaries unavailable: geoBoundaries fallback was used.",
    }

    warnings_html = ""
    if ctx.fallbacks_triggered:
        items = "".join(f"<li>{fallback_label.get(w, w)}</li>" for w in ctx.fallbacks_triggered)
        warnings_html = (
            "<section class='warn'><h3>Warning: fallback(s) detected</h3>"
            f"<ul>{items}</ul></section>"
        )

    score_min = float(summary_df["score_whei_lite"].min()) if len(summary_df) else 0.0
    score_max = float(summary_df["score_whei_lite"].max()) if len(summary_df) else 0.0
    i1_mean = float(summary_df["I1_facilities_per_100k"].mean()) if len(summary_df) else 0.0
    i2_mean = float(summary_df["I2_activities_coverage_rate"].mean()) if len(summary_df) else 0.0
    i3_mean = float(summary_df["I3_facility_type_diversity"].mean()) if len(summary_df) else 0.0
    score_driver = summary_df["I2_or_sgrh_used"].iloc[0] if len(summary_df) else "I2_activities_coverage_rate"
    top_row = (
        summary_df.sort_values("score_whei_lite", ascending=False).head(1).iloc[0]
        if len(summary_df)
        else None
    )
    top_region = str(top_row["ADM1_NAME"]) if top_row is not None else "-"
    top_score = float(top_row["score_whei_lite"]) if top_row is not None else 0.0
    w1, w2, w3 = weights

    sources_rows = "".join(
        f"<li><strong>{k}</strong>: <a href='{v}' target='_blank' rel='noopener'>{v}</a></li>"
        for k, v in ctx.sources_used.items()
    )

    notes_rows = "".join(f"<li>{n}</li>" for n in ctx.notes) if ctx.notes else "<li>No additional note.</li>"

    return f"""<!doctype html>
<html lang='en'>
<head>
  <meta charset='utf-8' />
  <meta name='viewport' content='width=device-width, initial-scale=1' />
  <title>WHEI-lite Cameroon Dashboard</title>
  <style>
    :root {{
      --bg: #f0f4f8;
      --ink: #0f172a;
      --muted: #475569;
      --card: #ffffff;
      --accent: #0f766e;
      --accent-2: #0ea5a6;
      --warn-bg: #fff7ed;
      --warn-bd: #fdba74;
      --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    }}
    body {{ font-family: 'IBM Plex Sans', 'Segoe UI', Tahoma, sans-serif; margin: 0; background: radial-gradient(circle at 20% -10%, #dbeafe 0%, var(--bg) 40%, #e2e8f0 100%); color: var(--ink); }}
    .container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
    .hero {{ background: linear-gradient(135deg, #0f172a 0%, #134e4a 100%); color: white; border-radius: 14px; padding: 20px; box-shadow: var(--shadow); }}
    h1 {{ margin: 0 0 6px; font-size: 2rem; }}
    .subtitle {{ margin: 0; color: #d1fae5; }}
    .kpi {{ display: grid; grid-template-columns: repeat(4, minmax(140px, 1fr)); gap: 12px; margin: 14px 0 18px; }}
    .card {{ background: var(--card); border-radius: 12px; padding: 14px; box-shadow: var(--shadow); }}
    .kpi .card strong {{ font-size: .8rem; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }}
    .kpi .card .big {{ font-size: 1.2rem; font-weight: 700; margin-top: 6px; }}
    .warn {{ background: var(--warn-bg); border: 1px solid var(--warn-bd); border-radius: 12px; padding: 12px; margin: 14px 0; }}
    .section-title {{ margin: 0 0 8px; font-size: 1.05rem; }}
    section {{ margin-top: 18px; }}
    .small {{ color: var(--muted); font-size: 14px; }}
    .formula {{ font-family: Consolas, Monaco, monospace; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px; }}
    .grid-2 {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 14px; }}
    a {{ color: #0b5cab; }}
    @media (max-width: 900px) {{
      .kpi {{ grid-template-columns: repeat(2, minmax(140px, 1fr)); }}
      .grid-2 {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class='container'>
    <section class='hero'>
      <h1>WHEI-lite Cameroon</h1>
      <p class='subtitle'>Composite proxy index by ADM1 region (static dashboard, no server required)</p>
    </section>

    <div class='kpi'>
      <div class='card'><strong>ADM1 Regions</strong><div class='big'>{len(summary_df)}</div></div>
      <div class='card'><strong>Score Range</strong><div class='big'>{score_min:.3f} - {score_max:.3f}</div></div>
      <div class='card'><strong>Top Region</strong><div class='big'>{top_region} ({top_score:.3f})</div></div>
      <div class='card'><strong>PCA</strong><div class='big'>{ctx.pca_status}</div></div>
    </div>

    {warnings_html}

    <section class='card'>{map_html}</section>
    <section class='card'>{bar_html}</section>
    <section class='card'>{table_html}</section>

    <section class='grid-2'>
      <div class='card'>
        <h3 class='section-title'>What This Index Measures</h3>
        <p class='small'>WHEI-lite is a proxy index of regional health service availability and service reporting completeness. It is not an official performance index.</p>
        <h3 class='section-title'>How The Score Is Computed</h3>
        <p class='small'>The score combines 3 indicators, each normalized to [0,1] across regions.</p>
        <p class='formula'>I1 = facilities_count / population * 100000</p>
        <p class='formula'>I2 = activities_non_empty_count / facilities_count</p>
        <p class='formula'>I3 = facility_type_unique_count / facilities_count</p>
        <p class='small'>If SRH/MNCH keywords are detected in <code>Activities</code>, scoring uses <code>sgrh_signal_rate</code> instead of plain I2.</p>
        <p class='formula'>Score = {w1:.1f} * I1_norm + {w2:.1f} * I2_norm + {w3:.1f} * I3_norm</p>
        <p class='small'>Indicator used for I2 contribution: <strong>{score_driver}</strong></p>
      </div>

      <div class='card'>
        <h3 class='section-title'>Quick Interpretation For This Run</h3>
        <ul>
          <li>Mean I1 (facilities/100k): <strong>{i1_mean:,.2f}</strong></li>
          <li>Mean I2 (activities coverage): <strong>{i2_mean:.3f}</strong></li>
          <li>Mean I3 (type diversity): <strong>{i3_mean:.3f}</strong></li>
          <li>When <code>population_default_one</code> is active, I1 can dominate rankings and reduce comparability.</li>
        </ul>
        <p class='small'>Interpret results carefully when fallback flags are active.</p>
      </div>
    </section>

    <section class='card'>
      <h3 class='section-title'>Method And Limitations</h3>
      <ul>
        <li>This is a proxy index for exploration/portfolio use, not an official health system metric.</li>
        <li>Min-max normalization is relative to this dataset; scores will change if data changes.</li>
        <li>Quality/completeness of <code>Activities</code> and <code>Nature of Facility</code> strongly affects I2 and I3.</li>
      </ul>
    </section>

    <section class='card'>
      <h3 class='section-title'>Data Sources</h3>
      <ul>{sources_rows}</ul>
      <h4>Run Notes</h4>
      <ul>{notes_rows}</ul>
    </section>
  </div>
</body>
</html>
"""


def build_pipeline(
    weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
    output_docs: str = "docs",
    output_data: str = "data/outputs",
    max_synth_points: int = 200,
) -> Dict[str, str]:
    docs_dir = Path(output_docs)
    assets_dir = docs_dir / "assets"
    data_dir = Path(output_data)
    assets_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    ctx = RunContext(sources_used={}, fallbacks_triggered=[], notes=[])

    with tempfile.TemporaryDirectory(prefix="whei_lite_tmp_") as tmp:
        tmpdir = Path(tmp)

        adm1 = fetch_boundaries_adm1(ctx, tmpdir)
        if len(adm1) == 0:
            raise RuntimeError("No ADM1 geometry available")

        health = fetch_healthsites(ctx, tmpdir)
        if health is None or len(health) == 0:
            health = generate_synthetic_points(adm1, n_points=max_synth_points)
            ctx.fallbacks_triggered.append("healthsites_to_synthetic_points")
            ctx.notes.append("Healthsites unavailable; using synthetic demo points.")
            ctx.sources_used["healthsites"] = "synthetic_demo_points"

        pop_df = load_population_df(ctx)
        adm1_pop = attach_population(adm1, pop_df, ctx)

        joined = spatial_join_points_to_adm1(health, adm1_pop)
        summary, score_input_col = compute_indicators(adm1_pop, joined)
        if float(summary["activities_non_empty_count"].sum()) == 0.0:
            ctx.notes.append("I2 is zero everywhere: no non-empty Activities values were detected in health facilities data.")
        if float(summary["facility_type_unique_count"].sum()) == 0.0:
            ctx.notes.append("I3 is zero everywhere: no usable facility type categories were detected.")
        zero_i2_regions = int((summary["I2_activities_coverage_rate"] == 0).sum())
        zero_i3_regions = int((summary["I3_facility_type_diversity"] == 0).sum())
        if zero_i2_regions > 0:
            ctx.notes.append(f"I2 equals 0 in {zero_i2_regions}/{len(summary)} region(s) due empty/unavailable Activities for those regions.")
        if zero_i3_regions > 0:
            ctx.notes.append(f"I3 equals 0 in {zero_i3_regions}/{len(summary)} region(s) due missing or single-category facility type records.")
        summary = compute_scores(summary, score_input_col, weights)
        summary, pca_status = try_compute_pca(summary)
        ctx.pca_status = pca_status

        summary["warnings"] = ""
        if ctx.fallbacks_triggered:
            summary["warnings"] = "; ".join(ctx.fallbacks_triggered)

        geo_df = adm1_pop.merge(
            summary.drop(columns=["population"], errors="ignore"),
            on=["ADM1_PCODE", "ADM1_NAME"],
            how="left",
        )
        for col in [
            "facilities_count",
            "activities_non_empty_count",
            "facility_type_unique_count",
            "I1_facilities_per_100k",
            "I2_activities_coverage_rate",
            "I3_facility_type_diversity",
            "sgrh_signal_rate",
            "score_whei_lite",
            "rank_desc",
        ]:
            if col in geo_df.columns:
                geo_df[col] = pd.to_numeric(geo_df[col], errors="coerce").fillna(0)

        
        print("\n[DEBUG] Scores par région")
        print(
            geo_df[["ADM1_NAME", "ADM1_PCODE", "score_whei_lite"]]
            .sort_values("score_whei_lite", ascending=False)
            .to_string(index=False)
        )

        fig_map, fig_bar, fig_table, map_diag = build_figures(geo_df)
        ctx.map_feature_count = map_diag.get("map_feature_count", 0)
        ctx.map_location_count = map_diag.get("map_location_count", 0)
        if ctx.map_feature_count != ctx.map_location_count:
            ctx.notes.append(
                f"Map diagnostics: feature/location mismatch ({ctx.map_feature_count} features vs {ctx.map_location_count} locations)."
            )
        else:
            ctx.notes.append(f"Map diagnostics: {ctx.map_feature_count} features matched to {ctx.map_location_count} locations.")
        html = render_dashboard_html(fig_map, fig_bar, fig_table, ctx, summary, weights)

        index_html_path = docs_dir / "index.html"
        index_html_path.write_text(html, encoding="utf-8")

        summary_cols = [
            "ADM1_PCODE",
            "ADM1_NAME",
            "population",
            "facilities_count",
            "activities_non_empty_count",
            "facility_type_unique_count",
            "I1_facilities_per_100k",
            "I2_activities_coverage_rate",
            "I3_facility_type_diversity",
            "I2_or_sgrh_used",
            "score_whei_lite",
            "rank_desc",
            "warnings",
        ]
        summary_export = summary.copy()
        for col in summary_cols:
            if col not in summary_export.columns:
                summary_export[col] = ""
        summary_export = summary_export[summary_cols].sort_values("rank_desc")

        summary_docs_csv = assets_dir / "summary_table.csv"
        summary_export.to_csv(summary_docs_csv, index=False)

        summary_data_csv = data_dir / "summary_table.csv"
        summary_export.to_csv(summary_data_csv, index=False)

        adm1_indicators_csv = data_dir / "adm1_indicators.csv"
        geo_df.drop(columns=["geometry"], errors="ignore").to_csv(adm1_indicators_csv, index=False)

        geojson_path = assets_dir / "cameroon_adm1.geojson"
        geo_export_cols = [
            "ADM1_PCODE",
            "ADM1_NAME",
            "population",
            "facilities_count",
            "I1_facilities_per_100k",
            "I2_activities_coverage_rate",
            "I3_facility_type_diversity",
            "score_whei_lite",
            "rank_desc",
            "warnings",
            "geometry",
        ]
        for col in geo_export_cols:
            if col not in geo_df.columns and col != "geometry":
                geo_df[col] = ""
        geo_df[geo_export_cols].to_file(geojson_path, driver="GeoJSON")

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sources_used": ctx.sources_used,
        "fallbacks_triggered": ctx.fallbacks_triggered,
        "pca_status": ctx.pca_status,
        "map_feature_count": ctx.map_feature_count,
        "map_location_count": ctx.map_location_count,
        "population_column_selected": ctx.population_column_selected,
        "population_match_rate": ctx.population_match_rate,
        "notes": ctx.notes,
    }
    metadata_path = data_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "index_html": str((docs_dir / "index.html").resolve()),
        "geojson": str((assets_dir / "cameroon_adm1.geojson").resolve()),
        "summary_csv": str((assets_dir / "summary_table.csv").resolve()),
        "metadata_json": str(metadata_path.resolve()),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build WHEI-lite Cameroon dashboard")
    parser.add_argument("--weights", nargs=3, type=float, default=[0.5, 0.3, 0.2], metavar=("I1", "I2", "I3"))
    parser.add_argument("--output-docs", default="docs", help="Output docs directory (default: docs)")
    parser.add_argument(
        "--output-data",
        default="data/outputs",
        help="Output analytical data directory (default: data/outputs)",
    )
    parser.add_argument(
        "--max-synth-points",
        type=int,
        default=200,
        help="Synthetic points count when healthsites fail (default: 200)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    weights = tuple(args.weights)
    _safe_print("[INFO] Building WHEI-lite Cameroon dashboard...")
    try:
        outputs = build_pipeline(
            weights=weights,
            output_docs=args.output_docs,
            output_data=args.output_data,
            max_synth_points=args.max_synth_points,
        )
    except Exception as exc:
        _safe_print(f"[ERROR] {exc}")
        return 1

    _safe_print("[INFO] Build completed.")
    for key, value in outputs.items():
        _safe_print(f"  - {key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
