#!/usr/bin/env python3
"""Threshold sensitivity for the near-threshold recruitment analysis.

Scientific question
-------------------
Do the core results depend on defining extremes with the local JJA P95?

We repeat the complete +1 C controlled-shift experiment for local P90, P95,
and P97.5 thresholds using the same:
  * E-OBS v31.0e daily-mean temperature,
  * 1991-2020 JJA reference distribution,
  * strict-Europe land/completeness mask,
  * 0.5-degree block aggregation,
  * +/-3% reference-EHD matching,
  * >=150 km pair separation,
  * >=12 native 0.1-degree cells per block.

For each threshold we calculate:
  * fixed local threshold,
  * reference EHD,
  * 1 C near-threshold reservoir R1,
  * direct EHD increase under +1 C,
  * exact intensification/recruitment decomposition,
  * recruitment fraction,
  * systematic matched-burden diagnostics across Europe,
    within AR6 regions, and within countries.

This is a robustness analysis, not a redefinition of the primary experiment.
P95 remains the manuscript reference definition.

Inputs
------
data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc
data/derived/europe_reference_diagnostics_v31_strict_europe.nc
data/boundaries/ne_50m_admin_0_countries.zip

Outputs
-------
data/derived/threshold_sensitivity_grid_v31.nc

outputs/threshold_sensitivity/
    THRESHOLD_SENSITIVITY.txt
    threshold_continental_summary.csv
    threshold_matched_pair_summary.csv
    threshold_quartiles.csv
    threshold_ar6_summary.csv
    threshold_country_summary.csv
    figure_threshold_sensitivity.png
    figure_threshold_sensitivity.pdf

Typical use
-----------
python3 scripts/11_threshold_sensitivity.py

Later reruns can reuse the cached NetCDF:
python3 scripts/11_threshold_sensitivity.py --reuse-grid-cache
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from threshold_recruitment.eobs import open_eobs_tg, select_jja


QUANTILES = {
    "P90": 0.90,
    "P95": 0.95,
    "P97p5": 0.975,
}


def _find_column(columns, candidates):
    lut = {str(c).lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lut:
            return lut[candidate.lower()]
    return None


def parse_region_mapping(region_number: xr.DataArray) -> dict[int, str]:
    text = str(region_number.attrs.get("selected_number_to_abbrev", ""))
    out: dict[int, str] = {}
    for item in text.split(";"):
        if ":" not in item:
            continue
        number, abbrev = item.split(":", 1)
        try:
            out[int(number)] = abbrev
        except ValueError:
            pass
    return out


def block_lower(values: np.ndarray, resolution: float) -> np.ndarray:
    return np.floor(np.asarray(values, dtype=float) / resolution) * resolution


def weighted_mean(values, weights) -> float:
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    good = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(good):
        return np.nan
    return float(np.sum(x[good] * w[good]) / np.sum(w[good]))


def weighted_quantile(values, weights, q: float) -> float:
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    good = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(good):
        return np.nan
    x = x[good]
    w = w[good]
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    return float(np.interp(float(q), cdf, x))


def load_country_boundaries(path: Path):
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise RuntimeError(
            "This script needs geopandas for same-country diagnostics.\n"
            "Install with: python3 -m pip install -e '.[geospatial]'"
        ) from exc

    if not path.exists():
        raise FileNotFoundError(
            f"Natural Earth archive not found: {path}\n"
            "Use the same ne_50m_admin_0_countries.zip used by script 05."
        )

    gdf = gpd.read_file(f"zip://{path.resolve()}")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    return gdf


def assign_countries(blocks: pd.DataFrame, countries) -> pd.DataFrame:
    import geopandas as gpd
    from shapely.geometry import Point

    name_col = _find_column(
        countries.columns,
        ["ADMIN", "NAME_LONG", "NAME_EN", "NAME", "SOVEREIGNT"],
    )
    if name_col is None:
        raise ValueError("Could not identify Natural Earth country-name field.")

    pts = gpd.GeoDataFrame(
        blocks.copy(),
        geometry=[
            Point(float(lon), float(lat))
            for lat, lon in zip(blocks["latitude"], blocks["longitude"])
        ],
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(
        pts,
        countries[[name_col, "geometry"]],
        how="left",
        predicate="intersects",
    )
    joined = joined[~joined.index.duplicated(keep="first")].sort_index()

    out = blocks.copy()
    out["country"] = joined[name_col].astype("string").fillna("").to_numpy()
    return out


def haversine_vector_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1 = np.deg2rad(float(lat1))
    p2 = np.deg2rad(np.asarray(lat2, dtype=float))
    dp = p2 - p1
    dl = np.deg2rad(np.asarray(lon2, dtype=float) - float(lon1))
    a = (
        np.sin(dp / 2.0) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    )
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


# -----------------------------------------------------------------------------
# Grid-level threshold experiment
# -----------------------------------------------------------------------------

def positive_part_ehd(x: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """92-day climatological EHD from all reference JJA days."""
    finite = np.isfinite(x)
    n = np.sum(finite, axis=0)

    burden = np.where(
        finite,
        np.maximum(x - threshold[None, ...], 0.0),
        0.0,
    )
    total_sample = np.sum(burden, axis=0)

    # Convert the 30-year pooled sum to one 92-day climatological season.
    return np.divide(
        total_sample * 92.0,
        n,
        out=np.full(threshold.shape, np.nan, dtype=float),
        where=n > 0,
    )


def fraction_condition(x: np.ndarray, condition: np.ndarray) -> np.ndarray:
    finite = np.isfinite(x)
    n = np.sum(finite, axis=0)
    count = np.sum(finite & condition, axis=0)
    return np.divide(
        count,
        n,
        out=np.full(n.shape, np.nan, dtype=float),
        where=n > 0,
    )


def compute_threshold_fields(
    ref: xr.DataArray,
    strict: xr.Dataset,
    *,
    quantiles: dict[str, float],
) -> xr.Dataset:
    """Compute all threshold-sensitive diagnostics over the common strict-Europe mask."""
    mask = strict["analysis_mask"] == 1

    # Load only the strict Europe reference-period cube.
    x_da = ref.where(mask).load().astype("float32")
    x = x_da.values

    coords = {
        "threshold_def": list(quantiles.keys()),
        "latitude": x_da.latitude,
        "longitude": x_da.longitude,
    }
    shape = (len(quantiles), x.shape[1], x.shape[2])

    out_arrays = {
        "threshold": np.full(shape, np.nan, dtype=np.float32),
        "baseline_ehd": np.full(shape, np.nan, dtype=np.float32),
        "reservoir_1p0C": np.full(shape, np.nan, dtype=np.float32),
        "total_change_0_to_1C": np.full(shape, np.nan, dtype=np.float32),
        "intensification_0_to_1C": np.full(shape, np.nan, dtype=np.float32),
        "recruitment_0_to_1C": np.full(shape, np.nan, dtype=np.float32),
        "recruitment_fraction_0_to_1C": np.full(shape, np.nan, dtype=np.float32),
        "baseline_exceedance_fraction": np.full(shape, np.nan, dtype=np.float32),
        "closure_error_0_to_1C": np.full(shape, np.nan, dtype=np.float32),
    }

    for idx, (label, q) in enumerate(quantiles.items()):
        print(f"Computing {label} ({100*q:.1f}th percentile)")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            threshold = np.nanquantile(
                x,
                q,
                axis=0,
                method="linear",
            )

        baseline = positive_part_ehd(x, threshold)
        warmed = positive_part_ehd(x + 1.0, threshold)
        total_change = warmed - baseline

        finite = np.isfinite(x)
        n = np.sum(finite, axis=0)

        exceed0 = fraction_condition(
            x,
            x > threshold[None, ...],
        )

        reservoir = fraction_condition(
            x,
            (x > (threshold[None, ...] - 1.0))
            & (x <= threshold[None, ...]),
        )

        # Exact 0 -> +1 C decomposition on the pooled reference sample.
        already_extreme = finite & (x > threshold[None, ...])
        newly_recruited = (
            finite
            & (x <= threshold[None, ...])
            & ((x + 1.0) > threshold[None, ...])
        )

        intens_sample = np.sum(
            np.where(already_extreme, 1.0, 0.0),
            axis=0,
        )
        recruit_sample = np.sum(
            np.where(
                newly_recruited,
                (x + 1.0) - threshold[None, ...],
                0.0,
            ),
            axis=0,
        )

        intens = np.divide(
            intens_sample * 92.0,
            n,
            out=np.full(threshold.shape, np.nan, dtype=float),
            where=n > 0,
        )
        recruit = np.divide(
            recruit_sample * 92.0,
            n,
            out=np.full(threshold.shape, np.nan, dtype=float),
            where=n > 0,
        )
        fraction = np.divide(
            recruit,
            total_change,
            out=np.full(threshold.shape, np.nan, dtype=float),
            where=np.isfinite(total_change) & (total_change != 0),
        )
        closure = total_change - intens - recruit

        valid = mask.values.astype(bool)
        values = {
            "threshold": threshold,
            "baseline_ehd": baseline,
            "reservoir_1p0C": reservoir,
            "total_change_0_to_1C": total_change,
            "intensification_0_to_1C": intens,
            "recruitment_0_to_1C": recruit,
            "recruitment_fraction_0_to_1C": fraction,
            "baseline_exceedance_fraction": exceed0,
            "closure_error_0_to_1C": closure,
        }
        for name, arr in values.items():
            arr = np.where(valid, arr, np.nan)
            out_arrays[name][idx, :, :] = arr.astype(np.float32)

    ds = xr.Dataset(
        {
            name: (
                ("threshold_def", "latitude", "longitude"),
                arr,
            )
            for name, arr in out_arrays.items()
        },
        coords=coords,
    )

    ds["analysis_mask"] = strict["analysis_mask"]
    ds["ar6_region_number"] = strict["ar6_region_number"]
    ds.attrs.update(
        {
            "reference_period": "1991-2020",
            "season": "JJA",
            "controlled_shift_degC": 1.0,
            "quantile_method": "linear",
            "domain": "strict European land mask from script 05",
        }
    )
    return ds


# -----------------------------------------------------------------------------
# Summaries and 0.5-degree block aggregation
# -----------------------------------------------------------------------------

def continental_summary(ds: xr.Dataset) -> pd.DataFrame:
    rows = []
    lat = ds["latitude"]
    weights_2d = np.cos(np.deg2rad(lat)).broadcast_like(ds["analysis_mask"])

    for label in ds["threshold_def"].values.astype(str):
        z = ds.sel(threshold_def=label)
        valid = z["analysis_mask"] == 1
        w = weights_2d.where(valid)

        row = {"threshold_def": label}
        for name in [
            "baseline_ehd",
            "reservoir_1p0C",
            "total_change_0_to_1C",
            "recruitment_0_to_1C",
            "recruitment_fraction_0_to_1C",
            "baseline_exceedance_fraction",
        ]:
            values = z[name].values.ravel()
            weights = w.values.ravel()
            multiplier = 100.0 if (
                "fraction" in name or name == "reservoir_1p0C"
            ) else 1.0
            row[f"{name}_q05_aw"] = multiplier * weighted_quantile(
                values, weights, 0.05
            )
            row[f"{name}_median_aw"] = multiplier * weighted_quantile(
                values, weights, 0.50
            )
            row[f"{name}_q95_aw"] = multiplier * weighted_quantile(
                values, weights, 0.95
            )

        closure = np.abs(z["closure_error_0_to_1C"].values)
        row["max_abs_closure_error"] = float(np.nanmax(closure))
        rows.append(row)
    return pd.DataFrame(rows)


def block_table_for_threshold(
    ds: xr.Dataset,
    label: str,
    *,
    resolution: float,
    min_native_cells: int,
) -> pd.DataFrame:
    z = ds.sel(threshold_def=label)
    vars_needed = [
        "baseline_ehd",
        "reservoir_1p0C",
        "total_change_0_to_1C",
        "recruitment_fraction_0_to_1C",
        "ar6_region_number",
    ]
    f = z[vars_needed].to_dataframe().reset_index()
    f = f.dropna(
        subset=[
            "baseline_ehd",
            "reservoir_1p0C",
            "total_change_0_to_1C",
        ]
    ).copy()

    f["lat_block"] = block_lower(f["latitude"], resolution)
    f["lon_block"] = block_lower(f["longitude"], resolution)
    f["area_weight"] = np.cos(np.deg2rad(f["latitude"].astype(float)))

    mapping = parse_region_mapping(ds["ar6_region_number"])
    rows = []

    for (latb, lonb), g in f.groupby(
        ["lat_block", "lon_block"],
        observed=True,
        sort=True,
    ):
        if len(g) < int(min_native_cells):
            continue

        w = g["area_weight"].to_numpy(float)
        vals = g["ar6_region_number"].dropna()
        number = int(vals.mode().iloc[0]) if len(vals) else None

        rows.append(
            {
                "threshold_def": label,
                "lat_block": float(latb),
                "lon_block": float(lonb),
                "latitude": weighted_mean(g["latitude"], w),
                "longitude": weighted_mean(g["longitude"], w),
                "n_native_cells": int(len(g)),
                "baseline_ehd": weighted_mean(g["baseline_ehd"], w),
                "reservoir_1p0C": weighted_mean(g["reservoir_1p0C"], w),
                "total_change_0_to_1C": weighted_mean(
                    g["total_change_0_to_1C"], w
                ),
                "recruitment_fraction_0_to_1C": weighted_mean(
                    g["recruitment_fraction_0_to_1C"], w
                ),
                "ar6_region_number": (
                    number if number is not None else np.nan
                ),
                "ar6_region": (
                    mapping.get(number, "") if number is not None else ""
                ),
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(
        ["baseline_ehd", "lat_block", "lon_block"],
        kind="mergesort",
    ).reset_index(drop=True)
    return out


# -----------------------------------------------------------------------------
# Matched pair analysis
# -----------------------------------------------------------------------------

def build_oriented_pairs(
    blocks: pd.DataFrame,
    *,
    baseline_tolerance: float,
    minimum_distance_km: float,
) -> pd.DataFrame:
    b = blocks.reset_index(drop=True)
    baseline = b["baseline_ehd"].to_numpy(float)
    reservoir = b["reservoir_1p0C"].to_numpy(float)
    response = b["total_change_0_to_1C"].to_numpy(float)
    lat = b["latitude"].to_numpy(float)
    lon = b["longitude"].to_numpy(float)
    ar6 = b["ar6_region"].astype(str).to_numpy()
    country = b["country"].astype(str).to_numpy()

    t = float(baseline_tolerance)
    ratio_upper = (2.0 + t) / (2.0 - t)

    recs = {
        "delta_r1_pp": [],
        "response_contrast_pct": [],
        "response_contrast_degC_day": [],
        "baseline_difference_pct": [],
        "same_ar6": [],
        "same_country": [],
        "ar6_region": [],
        "country": [],
    }

    for i in range(len(b) - 1):
        right = int(
            np.searchsorted(
                baseline,
                baseline[i] * ratio_upper,
                side="right",
            )
        )
        if right <= i + 1:
            continue

        jj = np.arange(i + 1, right, dtype=int)
        mean_b = 0.5 * (baseline[i] + baseline[jj])
        rel = np.abs(baseline[jj] - baseline[i]) / np.maximum(mean_b, 1e-12)
        keep = rel <= t
        if not np.any(keep):
            continue

        jj = jj[keep]
        rel = rel[keep]

        dist = haversine_vector_km(
            lat[i], lon[i],
            lat[jj], lon[jj],
        )
        keep = dist >= float(minimum_distance_km)
        if not np.any(keep):
            continue

        jj = jj[keep]
        rel = rel[keep]

        high_is_i = reservoir[i] >= reservoir[jj]
        high_r = np.where(high_is_i, reservoir[i], reservoir[jj])
        low_r = np.where(high_is_i, reservoir[jj], reservoir[i])

        high_resp = np.where(high_is_i, response[i], response[jj])
        low_resp = np.where(high_is_i, response[jj], response[i])

        same_ar6 = (ar6[i] != "") & (ar6[jj] == ar6[i])
        same_country = (
            (country[i] != "")
            & (country[jj] == country[i])
        )

        recs["delta_r1_pp"].extend(
            (100.0 * (high_r - low_r)).tolist()
        )
        recs["response_contrast_degC_day"].extend(
            (high_resp - low_resp).tolist()
        )
        recs["response_contrast_pct"].extend(
            (
                100.0
                * (high_resp / np.maximum(low_resp, 1e-12) - 1.0)
            ).tolist()
        )
        recs["baseline_difference_pct"].extend(
            (100.0 * rel).tolist()
        )
        recs["same_ar6"].extend(same_ar6.tolist())
        recs["same_country"].extend(same_country.tolist())
        recs["ar6_region"].extend(
            np.where(same_ar6, ar6[i], "").tolist()
        )
        recs["country"].extend(
            np.where(same_country, country[i], "").tolist()
        )

    pairs = pd.DataFrame(recs)
    if pairs.empty:
        raise RuntimeError("No matched pairs found.")
    return pairs


def scope_summary(
    pairs: pd.DataFrame,
    *,
    threshold_def: str,
    scope: str,
) -> tuple[dict, pd.DataFrame]:
    p = pairs.copy()
    if scope == "same_ar6":
        p = p[p["same_ar6"]].copy()
    elif scope == "same_country":
        p = p[p["same_country"]].copy()
    elif scope != "europe":
        raise ValueError(scope)

    if p.empty:
        return (
            {
                "threshold_def": threshold_def,
                "scope": scope,
                "n_pairs": 0,
            },
            pd.DataFrame(),
        )

    p["quartile"] = pd.qcut(
        p["delta_r1_pp"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="drop",
    )

    summary = {
        "threshold_def": threshold_def,
        "scope": scope,
        "n_pairs": int(len(p)),
        "concordance_pct": 100.0 * float(
            np.mean(p["response_contrast_degC_day"] > 0)
        ),
    }

    qrows = []
    for q, g in p.groupby("quartile", observed=True):
        qrows.append(
            {
                "threshold_def": threshold_def,
                "scope": scope,
                "quartile": str(q),
                "n_pairs": int(len(g)),
                "delta_r1_pp_median": float(
                    g["delta_r1_pp"].median()
                ),
                "response_contrast_pct_median": float(
                    g["response_contrast_pct"].median()
                ),
                "response_contrast_pct_q25": float(
                    g["response_contrast_pct"].quantile(0.25)
                ),
                "response_contrast_pct_q75": float(
                    g["response_contrast_pct"].quantile(0.75)
                ),
                "concordance_pct": 100.0 * float(
                    np.mean(g["response_contrast_degC_day"] > 0)
                ),
            }
        )

    qdf = pd.DataFrame(qrows)
    for q in ("Q1", "Q4"):
        z = qdf[qdf["quartile"] == q]
        if len(z):
            row = z.iloc[0]
            summary[f"{q}_delta_r1_pp_median"] = row.delta_r1_pp_median
            summary[f"{q}_response_contrast_pct_median"] = (
                row.response_contrast_pct_median
            )
            summary[f"{q}_response_contrast_pct_q25"] = (
                row.response_contrast_pct_q25
            )
            summary[f"{q}_response_contrast_pct_q75"] = (
                row.response_contrast_pct_q75
            )

    return summary, qdf


def subgroup_summary(
    pairs: pd.DataFrame,
    *,
    threshold_def: str,
    group_col: str,
    flag_col: str,
    min_pairs: int,
) -> pd.DataFrame:
    p = pairs[pairs[flag_col]].copy()
    rows = []
    for group, g in p.groupby(group_col, observed=True):
        if not group or len(g) < int(min_pairs):
            continue
        rows.append(
            {
                "threshold_def": threshold_def,
                group_col: group,
                "n_pairs": int(len(g)),
                "concordance_pct": 100.0 * float(
                    np.mean(g["response_contrast_degC_day"] > 0)
                ),
                "median_delta_r1_pp": float(
                    g["delta_r1_pp"].median()
                ),
                "median_response_contrast_pct": float(
                    g["response_contrast_pct"].median()
                ),
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

def make_figure(
    continental: pd.DataFrame,
    matched: pd.DataFrame,
    quartiles: pd.DataFrame,
    *,
    output_base: Path,
    dpi: int,
):
    labels = ["P90", "P95", "P97p5"]
    display_labels = ["P90", "P95", "P97.5"]

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0))

    # a: continental recruitment share
    ax = axes[0]
    x = np.arange(3)
    z = continental.set_index("threshold_def").loc[labels]
    med = z["recruitment_fraction_0_to_1C_median_aw"].to_numpy(float)
    lo = med - z["recruitment_fraction_0_to_1C_q05_aw"].to_numpy(float)
    hi = z["recruitment_fraction_0_to_1C_q95_aw"].to_numpy(float) - med
    ax.errorbar(x, med, yerr=np.vstack([lo, hi]), marker="o", capsize=3)
    ax.set_xticks(x, display_labels)
    ax.set_ylabel("Exceedance-expansion share of +1°C EHD increase (%)")
    ax.set_title("Exceedance expansion remains substantial")
    ax.text(0.01, 1.02, "a", transform=ax.transAxes, fontweight="bold")

    # b: matched response quartile gradient by threshold
    ax = axes[1]
    for label, display in zip(labels, display_labels):
        g = quartiles[
            (quartiles["threshold_def"] == label)
            & (quartiles["scope"] == "europe")
        ].copy()
        order = ["Q1", "Q2", "Q3", "Q4"]
        g["quartile"] = pd.Categorical(g["quartile"], order, ordered=True)
        g = g.sort_values("quartile")
        ax.plot(
            np.arange(1, len(g) + 1),
            g["response_contrast_pct_median"],
            marker="o",
            label=display,
        )
    ax.set_xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
    ax.set_xlabel(r"Quartile of $\Delta R_1$ among matched pairs")
    ax.set_ylabel("Median +1°C response contrast (%)")
    ax.set_title("Matched-burden gradient")
    ax.legend(frameon=False)
    ax.text(0.01, 1.02, "b", transform=ax.transAxes, fontweight="bold")

    # c: concordance across matching scopes
    ax = axes[2]
    scope_labels = {
        "europe": "Europe",
        "same_ar6": "Same AR6",
        "same_country": "Same country",
    }
    for scope in ("europe", "same_ar6", "same_country"):
        g = (
            matched[matched["scope"] == scope]
            .set_index("threshold_def")
            .loc[labels]
        )
        ax.plot(
            x,
            g["concordance_pct"].to_numpy(float),
            marker="o",
            label=scope_labels[scope],
        )
    ax.set_xticks(x, display_labels)
    ax.set_ylabel("Higher-$R_1$ climate has larger +1°C response (%)")
    ax.set_title("Directional consistency persists")
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.01, 1.02, "c", transform=ax.transAxes, fontweight="bold")

    fig.tight_layout()
    fig.savefig(
        output_base.with_suffix(".png"),
        dpi=int(dpi),
        bbox_inches="tight",
    )
    fig.savefig(
        output_base.with_suffix(".pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    print("RUNNING P90/P95/P97.5 threshold sensitivity")

    p = argparse.ArgumentParser()
    p.add_argument(
        "--eobs",
        default="data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc",
    )
    p.add_argument(
        "--strict-diagnostics",
        default="data/derived/europe_reference_diagnostics_v31_strict_europe.nc",
    )
    p.add_argument(
        "--natural-earth-cache",
        default="data/boundaries/ne_50m_admin_0_countries.zip",
    )
    p.add_argument(
        "--grid-cache",
        default="data/derived/threshold_sensitivity_grid_v31.nc",
    )
    p.add_argument(
        "--output-dir",
        default="outputs/threshold_sensitivity",
    )
    p.add_argument("--block-resolution", type=float, default=0.5)
    p.add_argument("--min-native-cells", type=int, default=12)
    p.add_argument("--baseline-tolerance", type=float, default=0.03)
    p.add_argument("--minimum-distance-km", type=float, default=150.0)
    p.add_argument("--min-subgroup-pairs", type=int, default=100)
    p.add_argument("--chunks-time", type=int, default=365)
    p.add_argument(
        "--reuse-grid-cache",
        action="store_true",
        help="Reuse threshold_sensitivity_grid_v31.nc if it already exists.",
    )
    p.add_argument("--dpi", type=int, default=350)
    args = p.parse_args()

    strict_path = Path(args.strict_diagnostics)
    eobs_path = Path(args.eobs)
    ne_path = Path(args.natural_earth_cache)
    cache_path = Path(args.grid_cache)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not strict_path.exists():
        raise FileNotFoundError(strict_path)
    strict = xr.open_dataset(strict_path)

    if args.reuse_grid_cache and cache_path.exists():
        print(f"Reusing threshold grid cache: {cache_path}")
        grid = xr.open_dataset(cache_path)
    else:
        if not eobs_path.exists():
            raise FileNotFoundError(eobs_path)
        tg = open_eobs_tg(
            eobs_path,
            chunks={"time": int(args.chunks_time)},
        )
        ref = select_jja(tg, 1991, 2020)
        grid = compute_threshold_fields(
            ref,
            strict,
            quantiles=QUANTILES,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        grid.to_netcdf(cache_path)
        print(f"Wrote threshold grid cache: {cache_path}")

    continental = continental_summary(grid)
    continental.to_csv(
        outdir / "threshold_continental_summary.csv",
        index=False,
    )

    countries = load_country_boundaries(ne_path)

    matched_rows = []
    quartile_tables = []
    ar6_tables = []
    country_tables = []

    for label in QUANTILES:
        print(f"Matched-burden analysis for {label}")

        blocks = block_table_for_threshold(
            grid,
            label,
            resolution=float(args.block_resolution),
            min_native_cells=int(args.min_native_cells),
        )
        blocks = assign_countries(blocks, countries)
        blocks = blocks.sort_values(
            ["baseline_ehd", "lat_block", "lon_block"],
            kind="mergesort",
        ).reset_index(drop=True)

        pairs = build_oriented_pairs(
            blocks,
            baseline_tolerance=float(args.baseline_tolerance),
            minimum_distance_km=float(args.minimum_distance_km),
        )

        for scope in ("europe", "same_ar6", "same_country"):
            summary, qdf = scope_summary(
                pairs,
                threshold_def=label,
                scope=scope,
            )
            matched_rows.append(summary)
            if not qdf.empty:
                quartile_tables.append(qdf)

        ar6 = subgroup_summary(
            pairs,
            threshold_def=label,
            group_col="ar6_region",
            flag_col="same_ar6",
            min_pairs=int(args.min_subgroup_pairs),
        )
        country = subgroup_summary(
            pairs,
            threshold_def=label,
            group_col="country",
            flag_col="same_country",
            min_pairs=int(args.min_subgroup_pairs),
        )
        if not ar6.empty:
            ar6_tables.append(ar6)
        if not country.empty:
            country_tables.append(country)

    matched = pd.DataFrame(matched_rows)
    quartiles = pd.concat(quartile_tables, ignore_index=True)
    ar6_summary = (
        pd.concat(ar6_tables, ignore_index=True)
        if ar6_tables else pd.DataFrame()
    )
    country_summary = (
        pd.concat(country_tables, ignore_index=True)
        if country_tables else pd.DataFrame()
    )

    matched.to_csv(
        outdir / "threshold_matched_pair_summary.csv",
        index=False,
    )
    quartiles.to_csv(
        outdir / "threshold_quartiles.csv",
        index=False,
    )
    ar6_summary.to_csv(
        outdir / "threshold_ar6_summary.csv",
        index=False,
    )
    country_summary.to_csv(
        outdir / "threshold_country_summary.csv",
        index=False,
    )

    figure_base = outdir / "figure_threshold_sensitivity"
    make_figure(
        continental,
        matched,
        quartiles,
        output_base=figure_base,
        dpi=int(args.dpi),
    )

    # Text report.
    display = {"P90": "P90", "P95": "P95", "P97p5": "P97.5"}
    lines = [
        "Threshold sensitivity: P90 / P95 / P97.5",
        "========================================",
        "Reference period: 1991-2020 JJA",
        "Controlled local warming increment: +1 C",
        f"Reference-EHD match tolerance: +/-{100*args.baseline_tolerance:.1f}%",
        f"Minimum pair separation: {args.minimum_distance_km:.0f} km",
        "",
        "Continental area-weighted medians:",
    ]

    for label in QUANTILES:
        r = continental[continental["threshold_def"] == label].iloc[0]
        lines.append(
            f"- {display[label]}: "
            f"baseline EHD={r.baseline_ehd_median_aw:.3f} C d; "
            f"R1={r.reservoir_1p0C_median_aw:.2f}%; "
            f"+1C change={r.total_change_0_to_1C_median_aw:.3f} C d; "
            f"recruitment={r.recruitment_0_to_1C_median_aw:.3f} C d; "
            f"recruitment share={r.recruitment_fraction_0_to_1C_median_aw:.2f}%; "
            f"baseline exceedance={r.baseline_exceedance_fraction_median_aw:.2f}%."
        )

    lines.extend(["", "Matched-burden results:"])
    for label in QUANTILES:
        lines.append(f"{display[label]}:")
        for scope in ("europe", "same_ar6", "same_country"):
            r = matched[
                (matched["threshold_def"] == label)
                & (matched["scope"] == scope)
            ].iloc[0]
            lines.append(
                f"  {scope}: n={int(r.n_pairs):,}; "
                f"concordance={r.concordance_pct:.2f}%; "
                f"Q1 response contrast={r.Q1_response_contrast_pct_median:.2f}%; "
                f"Q4={r.Q4_response_contrast_pct_median:.2f}%."
            )

    lines.extend(
        [
            "",
            "Interpretation:",
            (
                "Robustness is supported if the core ordering persists across "
                "P90, P95, and P97.5: larger near-threshold reservoirs should "
                "systematically separate +1 C cumulative-burden responses among "
                "climates matched on their threshold-specific reference EHD. "
                "Absolute EHD and recruitment fractions are expected to change "
                "with threshold rarity and should not be compared as if the "
                "three threshold definitions represented identical exposures."
            ),
        ]
    )

    report = "\n".join(lines)
    (outdir / "THRESHOLD_SENSITIVITY.txt").write_text(report)

    print(report)
    print(f"\nWrote {cache_path}")
    print(f"Wrote {outdir / 'threshold_continental_summary.csv'}")
    print(f"Wrote {outdir / 'threshold_matched_pair_summary.csv'}")
    print(f"Wrote {outdir / 'threshold_quartiles.csv'}")
    print(f"Wrote {figure_base.with_suffix('.png')}")
    print(f"Wrote {figure_base.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
