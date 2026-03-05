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
import requests

try:
    import geopandas as gpd
    from shapely.geometry import Point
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
    r"(maternity|anc|family planning|hiv|syphilis|hepatitis|malaria)",
    flags=re.IGNORECASE,
)


@dataclass
class RunContext:
    sources_used: Dict[str, str]
    fallbacks_triggered: List[str]
    notes: List[str]
    pca_status: str = "not_computed"


def _safe_print(msg: str) -> None:
    print(msg, flush=True)


def minmax_series(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    smin = float(s.min())
    smax = float(s.max())
    if np.isclose(smax, smin):
        return pd.Series(np.zeros(len(s), dtype=float), index=s.index)
    return (s - smin) / (smax - smin)


def normalize_name(value: object) -> str:
    txt = "" if pd.isna(value) else str(value)
    txt = unicodedata.normalize("NFKD", txt)
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    txt = txt.strip().upper()
    txt = re.sub(r"\s+", " ", txt)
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


def _find_pop_column(cols: List[str]) -> Optional[str]:
    for c in cols:
        lc = c.lower()
        if "pop" in lc:
            return c
    return None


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

    name_col = _find_first_existing(cols, ["Name", "name", "facility_name", "FacilityName"])
    nature_col = _find_first_existing(
        cols,
        [
            "Nature of Facility",
            "nature_of_facility",
            "facility_type",
            "type",
            "Type",
            "amenity",
        ],
    )
    act_col = _find_first_existing(cols, ["Activities", "activities", "services", "Services"])

    out["Name"] = out[name_col].astype(str) if name_col else ""
    out["Nature of Facility"] = out[nature_col].astype(str) if nature_col else ""
    out["Activities"] = out[act_col].astype(str) if act_col else ""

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
            ["ADM1_NAME", "adm1_name", "admin1Name", "NAME_1", "name"],
        )
        pop_col = _find_pop_column(pop_cols)

        if pop_col is None:
            raise RuntimeError("Population column not detected")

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
        ctx.fallbacks_triggered.append("population_default_one")
        ctx.notes.append("Population fallback: source unavailable; set population=1 for all ADM1.")
        return out

    merged = None
    if "ADM1_PCODE" in pop_df.columns and pop_df["ADM1_PCODE"].astype(str).str.len().gt(0).any():
        candidate = out.merge(pop_df[["ADM1_PCODE", "population"]], on="ADM1_PCODE", how="left")
        if candidate["population"].notna().sum() > 0:
            merged = candidate

    if merged is None:
        out["ADM1_NAME_NORM"] = out["ADM1_NAME"].map(normalize_name)
        pop_tmp = pop_df.copy()
        pop_tmp["ADM1_NAME_NORM"] = pop_tmp["ADM1_NAME"].map(normalize_name)
        merged = out.merge(pop_tmp[["ADM1_NAME_NORM", "population"]], on="ADM1_NAME_NORM", how="left")
        merged = merged.drop(columns=["ADM1_NAME_NORM"], errors="ignore")

    merged["population"] = pd.to_numeric(merged["population"], errors="coerce").fillna(1.0)
    merged["population"] = merged["population"].replace(0, 1.0)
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

    points["activities_clean"] = points["Activities"].fillna("").astype(str).str.strip()
    points["nature_clean"] = points["Nature of Facility"].fillna("").astype(str).str.strip()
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


def build_figures(geo_df: gpd.GeoDataFrame) -> Tuple[go.Figure, go.Figure, go.Figure]:
    map_df = geo_df.copy().reset_index(drop=True)
    map_df["feature_id"] = map_df.index.astype(str)
    geojson_obj = json.loads(map_df.to_json())

    fig_map = px.choropleth(
        map_df,
        geojson=geojson_obj,
        locations="feature_id",
        featureidkey="properties.feature_id",
        color="score_whei_lite",
        color_continuous_scale="YlGnBu",
        hover_name="ADM1_NAME",
        hover_data={
            "I1_facilities_per_100k": ":.2f",
            "I2_activities_coverage_rate": ":.2f",
            "I3_facility_type_diversity": ":.2f",
            "score_whei_lite": ":.3f",
            "feature_id": False,
        },
        title="WHEI-lite score by ADM1 (Cameroon)",
    )
    fig_map.update_geos(fitbounds="locations", visible=False)
    fig_map.update_layout(margin=dict(l=0, r=0, t=50, b=0), height=540)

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
        title="Top/Bottom ADM1 by WHEI-lite score",
    )
    fig_bar.update_layout(xaxis_title="ADM1", yaxis_title="Score", height=420)

    table_df = map_df[
        [
            "ADM1_NAME",
            "I1_facilities_per_100k",
            "I2_activities_coverage_rate",
            "I3_facility_type_diversity",
            "score_whei_lite",
            "rank_desc",
        ]
    ].sort_values("rank_desc")

    fig_table = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=[
                        "ADM1_NAME",
                        "I1 facilities/100k",
                        "I2 activities coverage",
                        "I3 type diversity",
                        "score",
                        "rank",
                    ],
                    fill_color="#0B3C5D",
                    font=dict(color="white", size=12),
                    align="left",
                ),
                cells=dict(
                    values=[
                        table_df["ADM1_NAME"].tolist(),
                        table_df["I1_facilities_per_100k"].round(2).tolist(),
                        table_df["I2_activities_coverage_rate"].round(3).tolist(),
                        table_df["I3_facility_type_diversity"].round(3).tolist(),
                        table_df["score_whei_lite"].round(3).tolist(),
                        table_df["rank_desc"].tolist(),
                    ],
                    align="left",
                ),
            )
        ]
    )
    fig_table.update_layout(title="ADM1 indicators and WHEI-lite score", height=460)

    return fig_map, fig_bar, fig_table


def render_dashboard_html(
    fig_map: go.Figure,
    fig_bar: go.Figure,
    fig_table: go.Figure,
    ctx: RunContext,
    summary_df: pd.DataFrame,
) -> str:
    map_html = pio.to_html(fig_map, include_plotlyjs="cdn", full_html=False)
    bar_html = pio.to_html(fig_bar, include_plotlyjs=False, full_html=False)
    table_html = pio.to_html(fig_table, include_plotlyjs=False, full_html=False)

    warnings_html = ""
    if ctx.fallbacks_triggered:
        items = "".join(f"<li>{w}</li>" for w in ctx.fallbacks_triggered)
        warnings_html = (
            "<section class='warn'><h3>Warnings / Fallbacks</h3>"
            f"<ul>{items}</ul></section>"
        )

    score_min = float(summary_df["score_whei_lite"].min()) if len(summary_df) else 0.0
    score_max = float(summary_df["score_whei_lite"].max()) if len(summary_df) else 0.0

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
    body {{ font-family: 'Segoe UI', Tahoma, sans-serif; margin: 0; background: #f4f7f9; color: #1f2933; }}
    .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
    h1 {{ margin: 0 0 6px; }}
    .subtitle {{ margin: 0 0 18px; color: #52606d; }}
    .kpi {{ display: grid; grid-template-columns: repeat(3, minmax(140px, 1fr)); gap: 12px; margin: 12px 0 18px; }}
    .card {{ background: white; border-radius: 10px; padding: 12px; box-shadow: 0 2px 8px rgba(16,24,40,0.08); }}
    .warn {{ background: #fff5f5; border: 1px solid #f8d7da; border-radius: 10px; padding: 12px; margin: 14px 0; }}
    section {{ margin-top: 18px; }}
    .small {{ color: #52606d; font-size: 14px; }}
    a {{ color: #0b5cab; }}
  </style>
</head>
<body>
  <div class='container'>
    <h1>WHEI-lite Cameroon</h1>
    <p class='subtitle'>Composite proxy index by ADM1 region (static dashboard for GitHub Pages)</p>

    <div class='kpi'>
      <div class='card'><strong>ADM1 regions</strong><div>{len(summary_df)}</div></div>
      <div class='card'><strong>Score range</strong><div>{score_min:.3f} - {score_max:.3f}</div></div>
      <div class='card'><strong>PCA status</strong><div>{ctx.pca_status}</div></div>
    </div>

    {warnings_html}

    <section class='card'>{map_html}</section>
    <section class='card'>{bar_html}</section>
    <section class='card'>{table_html}</section>

    <section class='card'>
      <h3>Method & limitations</h3>
      <ul>
        <li>I1 = facilities per 100k population; I2 = activities coverage rate; I3 = facility type diversity.</li>
        <li>Each indicator is min-max normalized to [0,1]; composite score uses default weights (0.5, 0.3, 0.2).</li>
        <li>When SRH/MNCH signals are detected in Activities, that signal rate is used instead of plain I2 for scoring.</li>
        <li>If one source is unavailable, fallbacks are applied and explicitly listed above.</li>
      </ul>
      <p class='small'>This dashboard is a proxy index for portfolio/demo purposes, not an official health system performance measure.</p>
    </section>

    <section class='card'>
      <h3>Data sources</h3>
      <ul>{sources_rows}</ul>
      <h4>Run notes</h4>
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
        summary = compute_scores(summary, score_input_col, weights)
        summary, pca_status = try_compute_pca(summary)
        ctx.pca_status = pca_status

        summary["warnings"] = ""
        if ctx.fallbacks_triggered:
            summary["warnings"] = "; ".join(ctx.fallbacks_triggered)

        geo_df = adm1_pop.merge(summary, on=["ADM1_PCODE", "ADM1_NAME", "population"], how="left")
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

        fig_map, fig_bar, fig_table = build_figures(geo_df)
        html = render_dashboard_html(fig_map, fig_bar, fig_table, ctx, summary)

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
