#!/usr/bin/env python3
"""
Script 16 — absolute-threshold recruitment robustness.

Primary absolute threshold: 25 C
Secondary absolute threshold: 27.5 C

This is the final robustness gate before returning to the main manuscript.

For each fixed threshold u, using 1991-2020 E-OBS JJA daily mean temperature,
the script computes at native-cell scale and aggregates to 0.5-degree blocks:

  * reference exceedance frequency P(T > u)
  * reference EHD
  * R1 = P(u-1 < T <= u)
  * RP1 = exact recruitment potential during 0 -> +1 C
  * C1 = RP1 / (92 R1)
  * first-degree recruitment fraction
  * disjoint recruitment during:
        +1 -> +2 C, baseline band (u-2, u-1]
        +2 -> +3 C, baseline band (u-3, u-2]
        +3 -> +4 C, baseline band (u-4, u-3]

It then evaluates:
  * block-scale persistence rho(R1, later recruitment)
  * randomized one-to-one matching WITHOUT replacement
  * Europe / same AR6 / same country
  * 1000 replicates by default
  * reference-EHD match within +/-3%, >=150 km separation

Because u is absolute, reference exceedance frequency varies geographically.
The script also reports the within-pair reference-frequency difference.

Inputs
------
data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc
data/derived/europe_reference_diagnostics_v31_strict_europe.nc
data/boundaries/ne_50m_admin_0_countries.zip

Outputs
-------
data/derived/absolute_threshold_recruitment_blocks_v31.csv

outputs/absolute_threshold_recruitment/
    ABSOLUTE_THRESHOLD_RECRUITMENT_AUDIT.txt
    block_summary.csv
    persistence_correlations.csv
    one_to_one_replicate_summary.csv
    one_to_one_quartile_summary.csv
    one_to_one_interval_summary.csv
    figure_absolute_threshold_recruitment.png
    figure_absolute_threshold_recruitment.pdf
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from threshold_recruitment.eobs import open_eobs_tg, select_jja


BANDS = (
    ("1_to_2C", 1.0, 2.0),
    ("2_to_3C", 2.0, 3.0),
    ("3_to_4C", 3.0, 4.0),
)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def parse_thresholds(text):
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not vals:
        raise ValueError("No thresholds supplied.")
    return vals


def block_lower(values, resolution):
    return np.floor(np.asarray(values, float) / resolution) * resolution


def weighted_mean(values, weights):
    x = np.asarray(values, float)
    w = np.asarray(weights, float)
    g = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(g):
        return np.nan
    return float(np.sum(x[g] * w[g]) / np.sum(w[g]))


def weighted_quantile(values, weights, q):
    x = np.asarray(values, float)
    w = np.asarray(weights, float)
    g = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(g):
        return np.nan
    x, w = x[g], w[g]
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    c /= c[-1]
    return float(np.interp(float(q), c, x))


def spearman_rho(x, y):
    a = pd.Series(np.asarray(x, float))
    b = pd.Series(np.asarray(y, float))
    g = a.notna() & b.notna()
    if int(g.sum()) < 3:
        return np.nan
    ra = a[g].rank(method="average").to_numpy(float)
    rb = b[g].rank(method="average").to_numpy(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def haversine_vector_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1 = np.deg2rad(float(lat1))
    p2 = np.deg2rad(np.asarray(lat2, float))
    dp = p2 - p1
    dl = np.deg2rad(np.asarray(lon2, float) - float(lon1))
    a = (
        np.sin(dp / 2.0) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    )
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def parse_region_mapping(region_number):
    out = {}
    text = str(region_number.attrs.get("selected_number_to_abbrev", ""))
    for item in text.split(";"):
        if ":" not in item:
            continue
        n, a = item.split(":", 1)
        try:
            out[int(n)] = a
        except ValueError:
            pass
    return out


def _find_column(columns, candidates):
    lut = {str(c).lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lut:
            return lut[c.lower()]
    return None


# ---------------------------------------------------------------------
# Countries
# ---------------------------------------------------------------------

def load_country_boundaries(path):
    import geopandas as gpd

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    g = gpd.read_file(f"zip://{path.resolve()}")
    if g.crs is None:
        g = g.set_crs("EPSG:4326")
    else:
        g = g.to_crs("EPSG:4326")
    return g


def assign_countries(blocks, countries):
    import geopandas as gpd
    from shapely.geometry import Point

    name = _find_column(
        countries.columns,
        ["ADMIN", "NAME_LONG", "NAME_EN", "NAME", "SOVEREIGNT"],
    )
    if name is None:
        raise ValueError("Natural Earth country-name field not found.")

    pts = gpd.GeoDataFrame(
        blocks.copy(),
        geometry=[
            Point(float(lon), float(lat))
            for lat, lon in zip(blocks["latitude"], blocks["longitude"])
        ],
        crs="EPSG:4326",
    )

    j = gpd.sjoin(
        pts,
        countries[[name, "geometry"]],
        how="left",
        predicate="intersects",
    )
    j = j[~j.index.duplicated(keep="first")].sort_index()

    out = blocks.copy()
    out["country"] = j[name].astype("string").fillna("").to_numpy()
    return out


# ---------------------------------------------------------------------
# Exact controlled-shift metrics
# ---------------------------------------------------------------------

def interval_components(x, u, a, b):
    finite = np.isfinite(x)
    n = np.sum(finite, axis=0)

    already = finite & ((x + a) > u)
    newly = finite & ((x + a) <= u) & ((x + b) > u)

    intensification = np.divide(
        92.0 * (b - a) * np.sum(already, axis=0),
        n,
        out=np.full(x.shape[1], np.nan),
        where=n > 0,
    )

    recruitment = np.divide(
        92.0
        * np.sum(np.where(newly, x + b - u, 0.0), axis=0),
        n,
        out=np.full(x.shape[1], np.nan),
        where=n > 0,
    )

    occupancy = np.divide(
        np.sum(newly, axis=0),
        n,
        out=np.full(x.shape[1], np.nan),
        where=n > 0,
    )

    crossing_depth = np.divide(
        recruitment,
        92.0 * occupancy,
        out=np.full(x.shape[1], np.nan),
        where=np.isfinite(occupancy) & (occupancy > 0),
    )

    return intensification, recruitment, occupancy, crossing_depth


def cell_metrics(x, u):
    finite = np.isfinite(x)
    n = np.sum(finite, axis=0)

    exceed = finite & (x > u)

    exceedance_frequency = np.divide(
        np.sum(exceed, axis=0),
        n,
        out=np.full(x.shape[1], np.nan),
        where=n > 0,
    )

    baseline_ehd = np.divide(
        92.0
        * np.sum(np.where(finite, np.maximum(x - u, 0.0), 0.0), axis=0),
        n,
        out=np.full(x.shape[1], np.nan),
        where=n > 0,
    )

    i01, q01, r01, c01 = interval_components(x, u, 0.0, 1.0)
    response01 = i01 + q01

    recruit_fraction01 = np.divide(
        q01,
        response01,
        out=np.full(x.shape[1], np.nan),
        where=np.isfinite(response01) & (response01 > 0),
    )

    out = {
        "reference_exceedance_frequency": exceedance_frequency,
        "baseline_ehd": baseline_ehd,
        "r_1C": r01,
        "rp_1C_degCday": q01,
        "crossing_depth_1C_degC": c01,
        "response_0_to_1C_degCday": response01,
        "recruitment_fraction_0_to_1C": recruit_fraction01,
    }

    for tag, a, b in BANDS:
        intens, recruit, occ, depth = interval_components(x, u, a, b)
        out[f"recruitment_{tag}_degCday"] = recruit
        out[f"band_fraction_{tag}"] = occ
        out[f"crossing_depth_{tag}_degC"] = depth
        out[f"response_{tag}_degCday"] = intens + recruit

    return out


# ---------------------------------------------------------------------
# Native -> 0.5-degree blocks
# ---------------------------------------------------------------------

def compute_blocks(
    eobs_path,
    strict,
    thresholds,
    resolution,
    min_native_cells,
    chunks_time,
):
    tg = open_eobs_tg(
        eobs_path,
        chunks={"time": int(chunks_time)},
    )
    ref = select_jja(tg, 1991, 2020)

    mask = strict["analysis_mask"] == 1
    region = strict["ar6_region_number"]
    mapping = parse_region_mapping(region)

    valid_lat = mask.any("longitude")
    lats = mask.latitude.values[np.asarray(valid_lat.values, bool)]
    lat_blocks = np.sort(np.unique(block_lower(lats, resolution)))

    parts = []

    for k, latb in enumerate(lat_blocks, 1):
        print(
            f"Stripe {k:02d}/{len(lat_blocks):02d}: "
            f"{latb:.2f} to {latb + resolution:.2f} N"
        )

        all_lat = np.asarray(ref.latitude.values, float)
        lat_sel = all_lat[block_lower(all_lat, resolution) == float(latb)]
        if len(lat_sel) == 0:
            continue

        stripe_mask = mask.sel(latitude=lat_sel)
        any_lon = stripe_mask.any("latitude")
        lon_sel = stripe_mask.longitude.values[np.asarray(any_lon.values, bool)]
        if len(lon_sel) == 0:
            continue

        raw = (
            ref.sel(latitude=lat_sel, longitude=lon_sel)
            .load()
            .astype("float32")
        )

        m2 = mask.sel(latitude=lat_sel, longitude=lon_sel).values.astype(bool)
        r2 = region.sel(latitude=lat_sel, longitude=lon_sel).values

        lat_grid = np.broadcast_to(
            np.asarray(raw.latitude.values, float)[:, None],
            m2.shape,
        )
        lon_grid = np.broadcast_to(
            np.asarray(raw.longitude.values, float)[None, :],
            m2.shape,
        )

        fv = m2.ravel()
        x = raw.values.reshape(raw.shape[0], -1)[:, fv]

        lat_cell = lat_grid.ravel()[fv]
        lon_cell = lon_grid.ravel()[fv]
        reg_cell = r2.ravel()[fv]
        area_weight = np.cos(np.deg2rad(lat_cell))

        lat_block_cell = block_lower(lat_cell, resolution)
        lon_block_cell = block_lower(lon_cell, resolution)

        for u in thresholds:
            metrics = cell_metrics(x, float(u))

            cell = pd.DataFrame(
                {
                    "threshold_degC": float(u),
                    "latitude": lat_cell,
                    "longitude": lon_cell,
                    "lat_block": lat_block_cell,
                    "lon_block": lon_block_cell,
                    "area_weight": area_weight,
                    "ar6_region_number": reg_cell,
                }
            )

            for name, values in metrics.items():
                cell[name] = values

            rows = []

            for (lb, ob), g in cell.groupby(
                ["lat_block", "lon_block"],
                observed=True,
                sort=True,
            ):
                finite = np.isfinite(g["baseline_ehd"].to_numpy(float))
                if int(np.sum(finite)) < int(min_native_cells):
                    continue

                gg = g.loc[finite].copy()
                w = gg["area_weight"].to_numpy(float)

                reg = gg["ar6_region_number"].dropna()
                if len(reg):
                    vals, counts = np.unique(reg.astype(int), return_counts=True)
                    rn = int(vals[np.argmax(counts)])
                else:
                    rn = None

                rec = {
                    "threshold_degC": float(u),
                    "lat_block": float(lb),
                    "lon_block": float(ob),
                    "latitude": weighted_mean(gg["latitude"], w),
                    "longitude": weighted_mean(gg["longitude"], w),
                    "n_native_cells": int(len(gg)),
                    "ar6_region_number": rn if rn is not None else np.nan,
                    "ar6_region": mapping.get(rn, "") if rn is not None else "",
                }

                metric_cols = [
                    c for c in gg.columns
                    if c not in {
                        "threshold_degC",
                        "latitude",
                        "longitude",
                        "lat_block",
                        "lon_block",
                        "area_weight",
                        "ar6_region_number",
                    }
                ]

                for c in metric_cols:
                    rec[c] = weighted_mean(gg[c], w)

                # reconstruct block-level crossing depth from RP / occupancy
                r = rec["r_1C"]
                rp = rec["rp_1C_degCday"]
                rec["crossing_depth_1C_degC"] = (
                    rp / (92.0 * r)
                    if np.isfinite(r) and r > 0
                    else np.nan
                )

                for tag, _, _ in BANDS:
                    rr = rec[f"band_fraction_{tag}"]
                    qq = rec[f"recruitment_{tag}_degCday"]
                    rec[f"crossing_depth_{tag}_degC"] = (
                        qq / (92.0 * rr)
                        if np.isfinite(rr) and rr > 0
                        else np.nan
                    )

                rows.append(rec)

            if rows:
                parts.append(pd.DataFrame(rows))

    if not parts:
        raise RuntimeError("No blocks produced.")

    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------
# Block summaries and persistence
# ---------------------------------------------------------------------

def block_summary(blocks):
    rows = []

    for u, g in blocks.groupby("threshold_degC", observed=True):
        w = np.cos(np.deg2rad(g["latitude"].to_numpy(float)))
        positive = g["baseline_ehd"].to_numpy(float) > 0

        rows.append(
            {
                "threshold_degC": float(u),
                "n_blocks": int(len(g)),
                "n_positive_reference_ehd_blocks": int(np.sum(positive)),
                "reference_exceedance_frequency_q05_pct": (
                    100.0 * weighted_quantile(
                        g["reference_exceedance_frequency"], w, 0.05
                    )
                ),
                "reference_exceedance_frequency_median_pct": (
                    100.0 * weighted_quantile(
                        g["reference_exceedance_frequency"], w, 0.50
                    )
                ),
                "reference_exceedance_frequency_q95_pct": (
                    100.0 * weighted_quantile(
                        g["reference_exceedance_frequency"], w, 0.95
                    )
                ),
                "reference_ehd_median": weighted_quantile(
                    g["baseline_ehd"], w, 0.50
                ),
                "r1_median_pct": (
                    100.0 * weighted_quantile(g["r_1C"], w, 0.50)
                ),
                "rp1_median_degCday": weighted_quantile(
                    g["rp_1C_degCday"], w, 0.50
                ),
                "c1_median_degC": weighted_quantile(
                    g["crossing_depth_1C_degC"], w, 0.50
                ),
                "recruitment_fraction_0_to_1C_median_pct": (
                    100.0 * weighted_quantile(
                        g["recruitment_fraction_0_to_1C"], w, 0.50
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


def persistence_correlations(blocks):
    rows = []

    for u, g in blocks.groupby("threshold_degC", observed=True):
        for tag, a, b in BANDS:
            rows.append(
                {
                    "threshold_degC": float(u),
                    "band": tag,
                    "warming_interval": f"+{a:g}->+{b:g} C",
                    "outcome": "recruitment",
                    "spearman_rho_with_R1": spearman_rho(
                        g["r_1C"],
                        g[f"recruitment_{tag}_degCday"],
                    ),
                }
            )
            rows.append(
                {
                    "threshold_degC": float(u),
                    "band": tag,
                    "warming_interval": f"+{a:g}->+{b:g} C",
                    "outcome": "band_occupancy",
                    "spearman_rho_with_R1": spearman_rho(
                        g["r_1C"],
                        g[f"band_fraction_{tag}"],
                    ),
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------

def build_adjacency(
    blocks,
    baseline_tolerance,
    minimum_distance_km,
    scope,
):
    b = blocks.reset_index(drop=True)

    baseline = b["baseline_ehd"].to_numpy(float)
    lat = b["latitude"].to_numpy(float)
    lon = b["longitude"].to_numpy(float)
    ar6 = b["ar6_region"].astype(str).to_numpy()
    country = b["country"].astype(str).to_numpy()

    t = float(baseline_tolerance)
    ratio_upper = (2.0 + t) / (2.0 - t)

    adj = [[] for _ in range(len(b))]

    for i in range(len(b) - 1):
        if not np.isfinite(baseline[i]) or baseline[i] <= 0:
            continue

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
        jj = jj[baseline[jj] > 0]
        if len(jj) == 0:
            continue

        mean_b = 0.5 * (baseline[i] + baseline[jj])
        rel = np.abs(baseline[jj] - baseline[i]) / np.maximum(mean_b, 1e-12)
        keep = rel <= t

        if scope == "same_ar6":
            keep &= (ar6[i] != "") & (ar6[jj] == ar6[i])
        elif scope == "same_country":
            keep &= (country[i] != "") & (country[jj] == country[i])
        elif scope != "europe":
            raise ValueError(scope)

        jj = jj[keep]
        if len(jj) == 0:
            continue

        d = haversine_vector_km(lat[i], lon[i], lat[jj], lon[jj])
        jj = jj[d >= float(minimum_distance_km)]

        for j in jj:
            adj[i].append(int(j))
            adj[j].append(int(i))

    return [np.asarray(x, np.int32) for x in adj]


def random_one_to_one(adjacency, rng):
    used = np.zeros(len(adjacency), dtype=bool)
    order = rng.permutation(len(adjacency))
    pairs = []

    for i in order:
        if used[i]:
            continue
        cand = adjacency[i]
        if len(cand) == 0:
            continue
        avail = cand[~used[cand]]
        if len(avail) == 0:
            continue
        j = int(avail[rng.integers(0, len(avail))])
        used[i] = True
        used[j] = True
        pairs.append((int(i), int(j)))

    return (
        np.asarray(pairs, np.int32)
        if pairs
        else np.empty((0, 2), np.int32)
    )


def oriented_pair_table(blocks, pairs):
    if len(pairs) == 0:
        return pd.DataFrame()

    i, j = pairs[:, 0], pairs[:, 1]
    r1 = blocks["r_1C"].to_numpy(float)
    freq = blocks["reference_exceedance_frequency"].to_numpy(float)

    high_is_i = r1[i] >= r1[j]
    hi = np.where(high_is_i, i, j)
    lo = np.where(high_is_i, j, i)

    out = pd.DataFrame(
        {
            "delta_r1_pp": 100.0 * (r1[hi] - r1[lo]),
            "reference_frequency_absdiff_pp": (
                100.0 * np.abs(freq[hi] - freq[lo])
            ),
        }
    )

    for tag, _, _ in BANDS:
        q = blocks[f"recruitment_{tag}_degCday"].to_numpy(float)
        occ = blocks[f"band_fraction_{tag}"].to_numpy(float)

        hq, lq = q[hi], q[lo]
        out[f"q_{tag}_contrast_degCday"] = hq - lq
        out[f"q_{tag}_contrast_pct"] = (
            100.0 * (hq / np.maximum(lq, 1e-12) - 1.0)
        )
        out[f"occ_{tag}_contrast_pp"] = 100.0 * (occ[hi] - occ[lo])

    return out.replace([np.inf, -np.inf], np.nan)


def summarize_replicate(pair_df, threshold, scope, replicate):
    p = pair_df.copy()

    p["quartile"] = pd.qcut(
        p["delta_r1_pp"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="drop",
    )

    srows = []
    qrows = []

    for tag, a, b in BANDS:
        qcol = f"q_{tag}_contrast_degCday"
        qpct = f"q_{tag}_contrast_pct"
        occ = f"occ_{tag}_contrast_pp"
        finite = np.isfinite(p[qcol])

        srows.append(
            {
                "threshold_degC": float(threshold),
                "scope": scope,
                "replicate": int(replicate),
                "band": tag,
                "warming_interval": f"+{a:g}->+{b:g} C",
                "n_pairs": int(len(p)),
                "concordance_pct": (
                    100.0 * float(np.mean(p.loc[finite, qcol] > 0))
                    if np.any(finite)
                    else np.nan
                ),
                "median_reference_frequency_absdiff_pp": float(
                    p["reference_frequency_absdiff_pp"].median()
                ),
            }
        )

        for quartile, g in p.groupby("quartile", observed=True):
            qrows.append(
                {
                    "threshold_degC": float(threshold),
                    "scope": scope,
                    "replicate": int(replicate),
                    "band": tag,
                    "quartile": str(quartile),
                    "n_pairs": int(len(g)),
                    "delta_r1_pp_median": float(g["delta_r1_pp"].median()),
                    "recruitment_contrast_pct_median": float(g[qpct].median()),
                    "recruitment_contrast_degCday_median": float(g[qcol].median()),
                    "next_band_occupancy_contrast_pp_median": float(
                        g[occ].median()
                    ),
                    "reference_frequency_absdiff_pp_median": float(
                        g["reference_frequency_absdiff_pp"].median()
                    ),
                }
            )

    return srows, qrows


def run_replicates(
    blocks,
    adjacency,
    threshold,
    scope,
    n_replicates,
    seed,
):
    srows, qrows = [], []

    scope_offset = {
        "europe": 0,
        "same_ar6": 1_000_000,
        "same_country": 2_000_000,
    }[scope]

    rng = np.random.default_rng(
        int(seed) + scope_offset + int(round(float(threshold) * 1000))
    )

    for rep in range(int(n_replicates)):
        pairs = random_one_to_one(adjacency, rng)
        pdf = oriented_pair_table(blocks, pairs)

        s, q = summarize_replicate(
            pdf,
            threshold,
            scope,
            rep,
        )
        srows.extend(s)
        qrows.extend(q)

        if (rep + 1) % max(1, int(n_replicates) // 10) == 0:
            print(
                f"{threshold:g} C / {scope}: "
                f"{rep + 1}/{n_replicates}"
            )

    return pd.DataFrame(srows), pd.DataFrame(qrows)


def interval_summary(rep_df, q_df):
    rows = []

    for (u, scope, band), g in rep_df.groupby(
        ["threshold_degC", "scope", "band"],
        observed=True,
    ):
        row = {
            "threshold_degC": float(u),
            "scope": scope,
            "band": band,
            "n_replicates": int(g["replicate"].nunique()),
        }

        for col in [
            "n_pairs",
            "concordance_pct",
            "median_reference_frequency_absdiff_pp",
        ]:
            x = g[col].dropna().to_numpy(float)
            row[f"{col}_q05"] = float(np.quantile(x, 0.05))
            row[f"{col}_median"] = float(np.quantile(x, 0.50))
            row[f"{col}_q95"] = float(np.quantile(x, 0.95))

        for quartile in ["Q1", "Q4"]:
            z = q_df[
                (q_df["threshold_degC"] == u)
                & (q_df["scope"] == scope)
                & (q_df["band"] == band)
                & (q_df["quartile"] == quartile)
            ]
            for col in [
                "recruitment_contrast_pct_median",
                "next_band_occupancy_contrast_pp_median",
                "reference_frequency_absdiff_pp_median",
            ]:
                x = z[col].dropna().to_numpy(float)
                root = col.replace("_median", "")
                row[f"{quartile}_{root}_q05"] = float(np.quantile(x, 0.05))
                row[f"{quartile}_{root}_median"] = float(np.quantile(x, 0.50))
                row[f"{quartile}_{root}_q95"] = float(np.quantile(x, 0.95))

        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------

def make_figure(corr, intervals, output_base, dpi):
    thresholds = sorted(corr["threshold_degC"].unique())
    band_order = ["1_to_2C", "2_to_3C", "3_to_4C"]
    x = np.arange(3)

    fig, axes = plt.subplots(
        len(thresholds),
        3,
        figsize=(13.0, 4.0 * len(thresholds)),
        squeeze=False,
    )

    for ri, u in enumerate(thresholds):
        ax = axes[ri, 0]
        z = corr[
            (corr["threshold_degC"] == u)
            & (corr["outcome"] == "recruitment")
        ].copy()
        z["band"] = pd.Categorical(z["band"], band_order, ordered=True)
        z = z.sort_values("band")
        ax.plot(x, z["spearman_rho_with_R1"], marker="o")
        ax.set_xticks(
            x,
            [r"$+1\to+2$", r"$+2\to+3$", r"$+3\to+4$"],
        )
        ax.set_ylim(-1, 1)
        ax.axhline(0, linewidth=0.8)
        ax.set_ylabel(r"Spearman $\rho$ with $R_1$")
        ax.set_title(f"{u:g}°C: persistence")

        ax = axes[ri, 1]
        g = intervals[
            (intervals["threshold_degC"] == u)
            & (intervals["scope"] == "europe")
        ].copy()
        g["band"] = pd.Categorical(g["band"], band_order, ordered=True)
        g = g.sort_values("band")

        y = g["concordance_pct_median"].to_numpy(float)
        lo = y - g["concordance_pct_q05"].to_numpy(float)
        hi = g["concordance_pct_q95"].to_numpy(float) - y

        ax.errorbar(
            x,
            y,
            yerr=np.vstack([lo, hi]),
            marker="o",
            capsize=3,
        )
        ax.set_xticks(
            x,
            [r"$+1\to+2$", r"$+2\to+3$", r"$+3\to+4$"],
        )
        ax.set_ylabel("One-to-one consistency (%)")
        ax.set_title(f"{u:g}°C: balanced matching")

        ax = axes[ri, 2]
        q1 = g["Q1_recruitment_contrast_pct_median"].to_numpy(float)
        q4 = g["Q4_recruitment_contrast_pct_median"].to_numpy(float)

        ax.plot(x, q1, marker="o", label="Q1")
        ax.plot(x, q4, marker="o", label="Q4")
        ax.set_xticks(
            x,
            [r"$+1\to+2$", r"$+2\to+3$", r"$+3\to+4$"],
        )
        ax.set_ylabel("Median recruitment contrast (%)")
        ax.set_title(rf"{u:g}°C: balanced $\Delta R_1$ gradient")
        ax.legend(frameon=False)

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


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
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
        "--block-cache",
        default="data/derived/absolute_threshold_recruitment_blocks_v31.csv",
    )
    p.add_argument(
        "--output-dir",
        default="outputs/absolute_threshold_recruitment",
    )
    p.add_argument("--thresholds", default="25,27.5")
    p.add_argument("--block-resolution", type=float, default=0.5)
    p.add_argument("--min-native-cells", type=int, default=12)
    p.add_argument("--baseline-tolerance", type=float, default=0.03)
    p.add_argument("--minimum-distance-km", type=float, default=150.0)
    p.add_argument("--n-replicates", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20260909)
    p.add_argument("--chunks-time", type=int, default=365)
    p.add_argument("--reuse-block-cache", action="store_true")
    p.add_argument("--dpi", type=int, default=350)

    args = p.parse_args()

    thresholds = parse_thresholds(args.thresholds)

    eobs = Path(args.eobs)
    strict_path = Path(args.strict_diagnostics)
    ne = Path(args.natural_earth_cache)
    cache = Path(args.block_cache)
    outdir = Path(args.output_dir)

    outdir.mkdir(parents=True, exist_ok=True)
    cache.parent.mkdir(parents=True, exist_ok=True)

    if args.reuse_block_cache:
        if not cache.exists():
            raise FileNotFoundError(cache)
        blocks = pd.read_csv(cache)

        have = set(np.round(blocks["threshold_degC"].unique(), 6))
        need = set(np.round(thresholds, 6))
        if not need.issubset(have):
            raise RuntimeError(
                f"Cache thresholds {sorted(have)} do not contain {sorted(need)}."
            )

        blocks = blocks[
            blocks["threshold_degC"].round(6).isin(need)
        ].copy()

    else:
        if not eobs.exists():
            raise FileNotFoundError(eobs)
        if not strict_path.exists():
            raise FileNotFoundError(strict_path)

        strict = xr.open_dataset(strict_path)

        blocks = compute_blocks(
            eobs,
            strict,
            thresholds,
            resolution=float(args.block_resolution),
            min_native_cells=int(args.min_native_cells),
            chunks_time=int(args.chunks_time),
        )

        blocks.to_csv(cache, index=False)
        print(f"Wrote {cache}")

    countries = load_country_boundaries(ne)
    blocks = assign_countries(blocks, countries)

    bsum = block_summary(blocks)
    bsum.to_csv(outdir / "block_summary.csv", index=False)

    corr = persistence_correlations(blocks)
    corr.to_csv(outdir / "persistence_correlations.csv", index=False)

    rep_parts = []
    q_parts = []

    for u in thresholds:
        b = blocks[
            (blocks["threshold_degC"] == float(u))
            & np.isfinite(blocks["baseline_ehd"])
            & (blocks["baseline_ehd"] > 0)
        ].copy()

        b = b.sort_values(
            ["baseline_ehd", "lat_block", "lon_block"],
            kind="mergesort",
        ).reset_index(drop=True)

        print(f"\n{u:g} C: {len(b):,} positive-reference-EHD blocks")

        for scope in ["europe", "same_ar6", "same_country"]:
            print(f"Building {u:g} C / {scope} adjacency...")

            adjacency = build_adjacency(
                b,
                baseline_tolerance=float(args.baseline_tolerance),
                minimum_distance_km=float(args.minimum_distance_km),
                scope=scope,
            )

            degree = np.asarray([len(x) for x in adjacency], int)
            if np.any(degree > 0):
                print(
                    f"{scope}: {np.sum(degree > 0):,} blocks with partner; "
                    f"median degree={np.median(degree[degree > 0]):.1f}"
                )

            reps, qs = run_replicates(
                b,
                adjacency,
                threshold=float(u),
                scope=scope,
                n_replicates=int(args.n_replicates),
                seed=int(args.seed),
            )

            rep_parts.append(reps)
            q_parts.append(qs)

    rep_df = pd.concat(rep_parts, ignore_index=True)
    q_df = pd.concat(q_parts, ignore_index=True)

    rep_df.to_csv(
        outdir / "one_to_one_replicate_summary.csv",
        index=False,
    )
    q_df.to_csv(
        outdir / "one_to_one_quartile_summary.csv",
        index=False,
    )

    intervals = interval_summary(rep_df, q_df)
    intervals.to_csv(
        outdir / "one_to_one_interval_summary.csv",
        index=False,
    )

    figbase = outdir / "figure_absolute_threshold_recruitment"
    make_figure(corr, intervals, figbase, args.dpi)

    # -------------------------------------------------------------
    # Text report
    # -------------------------------------------------------------
    lines = [
        "Absolute-threshold recruitment robustness",
        "=========================================",
        f"Thresholds: {', '.join(f'{x:g} C' for x in thresholds)}",
        f"Replicates per threshold/scope: {args.n_replicates:,}",
        f"Reference-EHD tolerance: +/-{100*args.baseline_tolerance:.2f}%",
        f"Minimum pair separation: {args.minimum_distance_km:.1f} km",
        "",
        "Block summaries:",
    ]

    for _, r in bsum.sort_values("threshold_degC").iterrows():
        lines.append(
            f"- {r.threshold_degC:g} C: "
            f"positive-EHD blocks={int(r.n_positive_reference_ehd_blocks):,}/"
            f"{int(r.n_blocks):,}; "
            f"reference exceedance frequency median="
            f"{r.reference_exceedance_frequency_median_pct:.2f}% "
            f"(5-95% {r.reference_exceedance_frequency_q05_pct:.2f}-"
            f"{r.reference_exceedance_frequency_q95_pct:.2f}%); "
            f"median R1={r.r1_median_pct:.2f}%; "
            f"median RP1={r.rp1_median_degCday:.3f} C d; "
            f"median first-degree recruitment fraction="
            f"{r.recruitment_fraction_0_to_1C_median_pct:.2f}%."
        )

    lines.extend(["", "Sub-threshold persistence:"])

    for u in thresholds:
        lines.append(f"{u:g} C:")
        for tag, a, b in BANDS:
            r = corr[
                (corr["threshold_degC"] == float(u))
                & (corr["band"] == tag)
                & (corr["outcome"] == "recruitment")
            ].iloc[0]

            lines.append(
                f"  +{a:g}->+{b:g} C: "
                f"rho(R1,recruitment)={r.spearman_rho_with_R1:.4f}."
            )

    lines.extend(
        [
            "",
            "One-to-one matching without replacement:",
        ]
    )

    for u in thresholds:
        lines.append(f"{u:g} C:")
        for scope in ["europe", "same_ar6", "same_country"]:
            lines.append(f"  {scope}:")
            for tag, a, b in BANDS:
                r = intervals[
                    (intervals["threshold_degC"] == float(u))
                    & (intervals["scope"] == scope)
                    & (intervals["band"] == tag)
                ].iloc[0]

                lines.append(
                    f"    +{a:g}->+{b:g} C: "
                    f"pairs median={r.n_pairs_median:.0f}; "
                    f"concordance={r.concordance_pct_median:.2f}% "
                    f"({r.concordance_pct_q05:.2f}-"
                    f"{r.concordance_pct_q95:.2f}); "
                    f"Q1={r.Q1_recruitment_contrast_pct_median:.2f}% "
                    f"({r.Q1_recruitment_contrast_pct_q05:.2f}-"
                    f"{r.Q1_recruitment_contrast_pct_q95:.2f}); "
                    f"Q4={r.Q4_recruitment_contrast_pct_median:.2f}% "
                    f"({r.Q4_recruitment_contrast_pct_q05:.2f}-"
                    f"{r.Q4_recruitment_contrast_pct_q95:.2f}); "
                    f"median abs reference-frequency difference="
                    f"{r.median_reference_frequency_absdiff_pp_median:.2f} pp."
                )

    lines.extend(
        [
            "",
            "Interpretation:",
            (
                "Fixed absolute thresholds do not standardize reference "
                "exceedance frequency. Persistence of the R1 relationship "
                "through deeper non-overlapping recruitment bands and under "
                "one-to-one matching therefore shows that the result is not "
                "solely a consequence of fixing baseline exceedance frequency "
                "near 5% with a local percentile threshold."
            ),
            "",
            "Decision:",
            (
                "If the 25 C analysis remains clearly positive across the "
                "persistence profile and balanced matching, no additional "
                "threshold analyses are required for the main scientific story. "
                "Use 25 C as the principal absolute-threshold robustness test "
                "and 27.5 C as a more severe Supporting Information sensitivity."
            ),
        ]
    )

    report = "\n".join(lines)
    (outdir / "ABSOLUTE_THRESHOLD_RECRUITMENT_AUDIT.txt").write_text(report)

    print("\n" + report)
    print(f"\nWrote {outdir/'ABSOLUTE_THRESHOLD_RECRUITMENT_AUDIT.txt'}")
    print(f"Wrote {outdir/'block_summary.csv'}")
    print(f"Wrote {outdir/'persistence_correlations.csv'}")
    print(f"Wrote {outdir/'one_to_one_interval_summary.csv'}")
    print(f"Wrote {figbase.with_suffix('.png')}")
    print(f"Wrote {figbase.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
