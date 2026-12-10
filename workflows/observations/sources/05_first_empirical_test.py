#!/usr/bin/env python3
"""First empirical threshold-recruitment diagnostics on a strict Europe land domain.

This is a drop-in replacement for scripts/05_first_empirical_test.py in v0.3.
No package/module changes are required.

Domain definition
-----------------
The analysis mask is the intersection of:
  1. the existing IPCC AR6 European climate-region union (GIC, NEU, WCE, EEU, MED),
  2. Natural Earth 1:50m sovereign/admin polygons whose CONTINENT field is Europe,
  3. the E-OBS common completeness mask (default >= 99%).

This removes North Africa, the Levant and other non-European parts of the AR6 MED
climate region while retaining the AR6 climate-region labels for regional summaries.
Under Natural Earth's geographical continent assignment, Turkey and Cyprus are not
included by default. Use --include-cyprus to add Cyprus explicitly if desired.

The script reuses the existing derived NetCDF. It does not reread or recompute the
4.5-GB daily E-OBS file.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import spearmanr

from threshold_recruitment.analysis import (
    MatchSettings,
    add_one_degree_diagnostics,
    aggregate_half_degree,
    apply_analysis_mask,
    area_weighted_summary,
    gridcell_dataframe,
    select_matched_pairs,
)
from threshold_recruitment.spatial import (
    AR6_EUROPE_ABBREVS,
    ar6_europe_mask,
    polygon_mask_from_geometry,
)

NATURAL_EARTH_50M_URL = (
    "https://naturalearth.s3.amazonaws.com/50m_cultural/"
    "ne_50m_admin_0_countries.zip"
)


def parse_region_mapping(region_number: xr.DataArray) -> dict[int, str]:
    text = str(region_number.attrs.get("selected_number_to_abbrev", ""))
    out: dict[int, str] = {}
    for item in text.split(";"):
        if ":" not in item:
            continue
        n, a = item.split(":", 1)
        out[int(n)] = a
    return out


def add_region_abbrev(frame: pd.DataFrame, mapping: dict[int, str]) -> pd.DataFrame:
    frame = frame.copy()
    if "ar6_region_number" in frame:
        frame["ar6_region"] = frame["ar6_region_number"].map(
            lambda x: mapping.get(int(x), "") if np.isfinite(x) else ""
        )
    return frame


def _find_column(columns, candidates):
    lut = {str(c).lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lut:
            return lut[candidate.lower()]
    return None


def load_natural_earth_europe(
    cache_path: Path,
    *,
    include_cyprus: bool = False,
):
    """Load Natural Earth countries assigned to geographical Europe.

    Returns the selected GeoDataFrame and the exact list of selected country/admin
    names for provenance. The small Natural Earth archive is downloaded only if it
    is not already cached.
    """
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise RuntimeError(
            "Strict-Europe masking requires geopandas; install the geospatial extra: "
            "python3 -m pip install -e '.[geospatial]'"
        ) from exc

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        print(f"Downloading Natural Earth country boundaries -> {cache_path}")
        urllib.request.urlretrieve(NATURAL_EARTH_50M_URL, cache_path)

    gdf = gpd.read_file(f"zip://{cache_path.resolve()}")
    continent_col = _find_column(gdf.columns, ["CONTINENT", "continent"])
    if continent_col is None:
        raise ValueError(
            f"Natural Earth file has no CONTINENT field. Columns: {list(gdf.columns)}"
        )

    europe = gdf[gdf[continent_col].astype(str).str.casefold() == "europe"].copy()

    name_col = _find_column(
        europe.columns,
        ["ADMIN", "NAME_LONG", "NAME_EN", "NAME", "SOVEREIGNT"],
    )
    if include_cyprus:
        all_name_col = _find_column(
            gdf.columns,
            ["ADMIN", "NAME_LONG", "NAME_EN", "NAME", "SOVEREIGNT"],
        )
        if all_name_col is not None:
            cyprus = gdf[gdf[all_name_col].astype(str).str.casefold() == "cyprus"]
            if len(cyprus):
                europe = pd.concat([europe, cyprus], ignore_index=True)

    if len(europe) == 0:
        raise RuntimeError("Natural Earth Europe selection unexpectedly returned no polygons")

    if hasattr(europe.geometry, "union_all"):
        geometry = europe.geometry.union_all()
    else:  # geopandas < 1.0
        geometry = europe.geometry.unary_union

    selected_names = []
    if name_col is not None and name_col in europe.columns:
        selected_names = sorted(europe[name_col].dropna().astype(str).unique().tolist())

    return europe, geometry, selected_names


def country_for_point(lat: float, lon: float, countries) -> str:
    """Return a display country/admin name for a matched point."""
    try:
        from shapely.geometry import Point
    except ImportError:
        return ""

    point = Point(float(lon), float(lat))
    try:
        idx = list(countries.sindex.query(point, predicate="intersects"))
        subset = countries.iloc[idx] if idx else countries.iloc[0:0]
    except Exception:
        subset = countries[countries.geometry.intersects(point)]

    if len(subset) == 0:
        return ""
    name_col = _find_column(
        subset.columns,
        ["ADMIN", "NAME_LONG", "NAME_EN", "NAME", "SOVEREIGNT"],
    )
    return str(subset.iloc[0][name_col]) if name_col is not None else ""


def plot_baseline_vs_response(frame: pd.DataFrame, outbase: Path):
    fig, ax = plt.subplots(figsize=(6.3, 4.8))
    sc = ax.scatter(
        frame["baseline_ehd"],
        frame["total_change_0_to_1C"],
        c=100 * frame["reservoir_1p0C"],
        s=4,
        alpha=0.28,
        linewidths=0,
        rasterized=True,
    )
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Near-threshold reservoir within 1°C of P95 (%)")
    ax.set_xlabel("Baseline EHD (°C days per JJA)")
    ax.set_ylabel("Additional EHD under +1°C local warming (°C days)")
    ax.set_title("Similar present-day burden can imply different warming sensitivity")
    fig.tight_layout()
    fig.savefig(outbase.with_suffix(".png"), dpi=300)
    fig.savefig(outbase.with_suffix(".pdf"))
    plt.close(fig)


def plot_reservoir_vs_response(frame: pd.DataFrame, outbase: Path, rho: float):
    fig, ax = plt.subplots(figsize=(6.3, 4.8))
    ax.scatter(
        100 * frame["reservoir_1p0C"],
        frame["total_change_0_to_1C"],
        s=4,
        alpha=0.22,
        linewidths=0,
        rasterized=True,
    )
    ax.set_xlabel("Near-threshold reservoir within 1°C of P95 (%)")
    ax.set_ylabel("Additional EHD under +1°C local warming (°C days)")
    ax.set_title("Near-threshold structure and +1°C burden response")
    ax.text(
        0.03,
        0.97,
        f"Descriptive Spearman ρ = {rho:.2f}\n(no grid-cell p-value)",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )
    fig.tight_layout()
    fig.savefig(outbase.with_suffix(".png"), dpi=300)
    fig.savefig(outbase.with_suffix(".pdf"))
    plt.close(fig)


def add_pair_contrasts(pairs: pd.DataFrame) -> pd.DataFrame:
    """Add pair-level reservoir and response contrasts to both rows of each pair."""
    if pairs.empty:
        return pairs
    out = pairs.copy()
    for pair_id, g in out.groupby("pair"):
        if len(g) != 2:
            continue
        low = g[g["role"] == "lower reservoir"]
        high = g[g["role"] == "higher reservoir"]
        if len(low) != 1 or len(high) != 1:
            continue
        low = low.iloc[0]
        high = high.iloc[0]
        reservoir_ratio = float(high["reservoir_1p0C"] / low["reservoir_1p0C"])
        response_ratio = float(high["total_change_0_to_1C"] / low["total_change_0_to_1C"])
        response_pct = 100.0 * (response_ratio - 1.0)
        idx = out["pair"] == pair_id
        out.loc[idx, "reservoir_ratio_high_to_low"] = reservoir_ratio
        out.loc[idx, "response_ratio_high_to_low"] = response_ratio
        out.loc[idx, "response_increase_high_vs_low_pct"] = response_pct
    return out


def plot_matched_curves(pairs: pd.DataFrame, outbase: Path):
    if pairs.empty:
        return
    shifts = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    cols = ["ehd_0p0C", "ehd_0p5C", "ehd_1p0C", "ehd_1p5C", "ehd_2p0C"]
    pair_ids = sorted(pairs["pair"].unique())
    fig, axes = plt.subplots(
        len(pair_ids), 1, figsize=(6.7, 3.25 * len(pair_ids)), squeeze=False
    )
    for ax, pair_id in zip(axes[:, 0], pair_ids):
        g = pairs[pairs["pair"] == pair_id]
        for _, row in g.iterrows():
            country = str(row.get("country", "")).strip()
            region = str(row.get("ar6_region", "")).strip()
            place = country if country else region
            if country and region:
                place = f"{country}, {region}"
            label = (
                f"{row['role']}: {place}; "
                f"baseline={row['baseline_ehd']:.2f}, "
                f"R₁={100*row['reservoir_1p0C']:.1f}%"
            )
            ax.plot(shifts, row[cols].to_numpy(float), marker="o", label=label)

        baseline_rel = float(g["baseline_relative_difference"].iloc[0]) * 100
        response_pct = float(g["response_increase_high_vs_low_pct"].iloc[0])
        ax.set_title(
            f"Matched pair {pair_id}: baseline differs {baseline_rel:.1f}%; "
            f"+1°C response differs {response_pct:.1f}%"
        )
        ax.set_xlabel("Controlled local warming (°C)")
        ax.set_ylabel("EHD (°C days per JJA)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outbase.with_suffix(".png"), dpi=300)
    fig.savefig(outbase.with_suffix(".pdf"))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        default="data/derived/europe_reference_diagnostics_v31.nc",
        help="Existing v0.2/v0.3 derived diagnostics; daily E-OBS is not reread.",
    )
    p.add_argument(
        "--masked-output",
        default="data/derived/europe_reference_diagnostics_v31_strict_europe.nc",
    )
    p.add_argument(
        "--output-dir",
        default="outputs/first_empirical_test_strict_europe",
    )
    p.add_argument(
        "--natural-earth-cache",
        default="data/boundaries/ne_50m_admin_0_countries.zip",
    )
    p.add_argument("--include-cyprus", action="store_true")
    p.add_argument("--min-valid-fraction", type=float, default=0.99)
    p.add_argument("--match-tolerance", type=float, default=0.05)
    p.add_argument("--match-min-distance-km", type=float, default=500.0)
    p.add_argument("--n-matched-pairs", type=int, default=3)
    args = p.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    ds = xr.open_dataset(args.input)
    ds = add_one_degree_diagnostics(ds)

    # Climate-region union retained for climate-region labels and as a broad
    # envelope. The Natural Earth Europe polygon removes non-European parts.
    ar6_mask, region_number = ar6_europe_mask(ds.longitude, ds.latitude)
    countries, europe_geometry, selected_countries = load_natural_earth_europe(
        Path(args.natural_earth_cache), include_cyprus=args.include_cyprus
    )
    country_europe_mask = polygon_mask_from_geometry(
        ds.longitude, ds.latitude, europe_geometry
    )
    strict_europe_mask = ar6_mask & country_europe_mask
    strict_europe_mask.name = "strict_europe_land_mask"
    strict_europe_mask.attrs.update(
        {
            "long_name": "Strict Europe land mask",
            "definition": (
                "Natural Earth countries assigned to Europe intersected with "
                "IPCC AR6 GIC/NEU/WCE/EEU/MED land regions"
            ),
            "natural_earth_scale": "1:50m",
            "natural_earth_source": NATURAL_EARTH_50M_URL,
            "cyprus_explicitly_included": str(bool(args.include_cyprus)),
        }
    )

    masked = apply_analysis_mask(
        ds,
        strict_europe_mask,
        min_valid_fraction=args.min_valid_fraction,
        region_number=region_number,
    )
    masked["strict_europe_land_mask"] = strict_europe_mask.astype("int8")
    masked.attrs.update(
        {
            "analysis_domain": (
                "Strict European land: Natural Earth Europe countries intersected "
                "with IPCC AR6 GIC/NEU/WCE/EEU/MED and E-OBS completeness mask"
            ),
            "ar6_europe_regions": ",".join(AR6_EUROPE_ABBREVS),
            "strict_europe_note": (
                "Non-European parts of AR6 MED are excluded. Natural Earth "
                "geographical continent assignment is used; Turkey and Cyprus are "
                "excluded unless --include-cyprus is supplied."
            ),
            "inference_note": (
                "Grid-cell relationships are descriptive; no naive p-values because "
                "of spatial autocorrelation and algebraic dependence."
            ),
        }
    )

    masked_path = Path(args.masked_output)
    masked_path.parent.mkdir(parents=True, exist_ok=True)
    masked.to_netcdf(masked_path)

    frame = gridcell_dataframe(masked)
    mapping = parse_region_mapping(region_number)
    frame = add_region_abbrev(frame, mapping)

    summary_cols = [
        "baseline_ehd",
        "reservoir_1p0C",
        "total_change_0_to_1C",
        "recruitment_0_to_1C",
        "recruitment_fraction_0_to_1C",
    ]
    summary = area_weighted_summary(frame, summary_cols)
    summary.to_csv(outdir / "area_weighted_summary.csv", index=False)

    region_rows = []
    for region, g in frame.groupby("ar6_region", observed=True):
        if not region:
            continue
        row = {"ar6_region": region, "n_grid_cells": len(g)}
        for col in summary_cols:
            w = g["area_weight"].to_numpy(float)
            x = g[col].to_numpy(float)
            row[f"{col}_area_mean"] = float(np.sum(x * w) / np.sum(w))
            row[f"{col}_median"] = float(np.nanmedian(x))
        region_rows.append(row)
    region_summary = pd.DataFrame(region_rows).sort_values("ar6_region")
    region_summary.to_csv(outdir / "ar6_region_summary.csv", index=False)

    rho = float(
        spearmanr(
            frame["reservoir_1p0C"],
            frame["total_change_0_to_1C"],
            nan_policy="omit",
        ).statistic
    )
    plot_baseline_vs_response(frame, outdir / "baseline_ehd_vs_plus1C_response")
    plot_reservoir_vs_response(
        frame, outdir / "reservoir_vs_plus1C_response", rho
    )

    blocks = aggregate_half_degree(frame, resolution=0.5)
    blocks = add_region_abbrev(blocks, mapping)
    settings = MatchSettings(
        baseline_relative_tolerance=args.match_tolerance,
        minimum_distance_km=args.match_min_distance_km,
        n_pairs=args.n_matched_pairs,
        require_different_ar6_region=True,
    )
    pairs = select_matched_pairs(blocks, settings)

    n_found = int(pairs["pair"].nunique()) if not pairs.empty else 0
    if n_found < args.n_matched_pairs:
        fallback = MatchSettings(
            baseline_relative_tolerance=args.match_tolerance,
            minimum_distance_km=args.match_min_distance_km,
            n_pairs=args.n_matched_pairs,
            require_different_ar6_region=False,
        )
        pairs = select_matched_pairs(blocks, fallback)

    pairs = add_region_abbrev(pairs, mapping) if not pairs.empty else pairs
    if not pairs.empty:
        pairs = pairs.copy()
        pairs["country"] = [
            country_for_point(lat, lon, countries)
            for lat, lon in zip(pairs["latitude"], pairs["longitude"])
        ]
        pairs = add_pair_contrasts(pairs)

    pairs.to_csv(outdir / "matched_climate_pairs.csv", index=False)
    plot_matched_curves(pairs, outdir / "matched_climate_ehd_curves")

    # Compact report designed to paste back into ChatGPT.
    report_path = outdir / "FIRST_EMPIRICAL_TEST.txt"
    with open(report_path, "w") as f:
        f.write("Threshold recruitment: strict-Europe empirical diagnostic\n")
        f.write("========================================================\n")
        f.write(f"Valid strict-Europe E-OBS grid cells: {len(frame)}\n")
        f.write(f"AR6 climate labels retained: {', '.join(AR6_EUROPE_ABBREVS)}\n")
        f.write(
            "Domain: Natural Earth Europe countries ∩ AR6 European climate-region "
            "union ∩ E-OBS completeness mask.\n"
        )
        f.write(
            f"Cyprus explicitly included: {'yes' if args.include_cyprus else 'no'}\n"
        )
        f.write(f"Natural Earth countries/admin units selected: {len(selected_countries)}\n")
        f.write(
            f"Descriptive Spearman rho: R1 vs DeltaEHD(0->+1C) = {rho:.4f}\n"
        )
        f.write(
            "No grid-cell p-value is reported because of spatial autocorrelation "
            "and algebraic dependence.\n\n"
        )
        f.write("Area-weighted summaries:\n")
        f.write(summary.to_string(index=False))
        f.write("\n\nAR6-region summaries within strict Europe:\n")
        f.write(region_summary.to_string(index=False))
        f.write("\n\nMatched climate pairs:\n")
        if pairs.empty:
            f.write("No pairs found under current constraints.\n")
        else:
            cols = [
                "pair",
                "role",
                "country",
                "ar6_region",
                "latitude",
                "longitude",
                "baseline_ehd",
                "reservoir_1p0C",
                "total_change_0_to_1C",
                "baseline_relative_difference",
                "reservoir_ratio_high_to_low",
                "response_increase_high_vs_low_pct",
                "distance_km",
            ]
            f.write(pairs[cols].to_string(index=False))
        f.write("\n")

    print(f"Valid strict-Europe cells: {len(frame)}")
    print(f"Descriptive Spearman rho R1 vs DeltaEHD(+1C): {rho:.4f}")
    print(summary.to_string(index=False))
    print("Matched climate pairs:")
    if pairs.empty:
        print("  none found")
    else:
        show = [
            "pair",
            "role",
            "country",
            "ar6_region",
            "latitude",
            "longitude",
            "baseline_ehd",
            "reservoir_1p0C",
            "total_change_0_to_1C",
            "response_increase_high_vs_low_pct",
        ]
        print(pairs[show].to_string(index=False))
    print(f"Wrote masked dataset: {masked_path}")
    print(f"Wrote diagnostics: {outdir}")
    print(f"Paste-back report: {report_path}")


if __name__ == "__main__":
    main()
