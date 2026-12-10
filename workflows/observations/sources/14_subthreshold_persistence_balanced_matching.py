#!/usr/bin/env python3
"""
Script 14 — sub-threshold persistence and spatially balanced one-to-one matching.

Purpose
-------
This script addresses two remaining reviewer concerns using the block cache
created by Script 13:

1. OUT-OF-DEFINITION PERSISTENCE
   Reference R1 uses baseline temperatures in (P95-1, P95].
   We test whether it contains information about recruitment from progressively
   deeper, NON-OVERLAPPING baseline bands:

       +1 -> +2 C : (P95-2, P95-1]
       +2 -> +3 C : (P95-3, P95-2]
       +3 -> +4 C : (P95-4, P95-3]

   This yields a "sub-threshold persistence profile".

2. SPATIALLY BALANCED MATCHING
   The exhaustive matched-pair ensemble reuses blocks many times. Here we
   construct randomized one-to-one matchings without replacement. Within each
   replicate, every block appears at most once.

   We repeat the matching for:
       * Europe-wide
       * same AR6 region
       * same country

   and report the distribution of concordance and Q1->Q4 response gradients
   across randomized replicates.

Input
-----
data/derived/recruitment_potential_blocks_v31.csv

Optional:
data/boundaries/ne_50m_admin_0_countries.zip

Outputs
-------
outputs/subthreshold_persistence/
    SUBTHRESHOLD_PERSISTENCE_AUDIT.txt
    block_persistence_correlations.csv
    one_to_one_replicate_summary.csv
    one_to_one_interval_summary.csv
    one_to_one_quartile_summary.csv
    figure_subthreshold_persistence.png
    figure_subthreshold_persistence.pdf

Typical use
-----------
python3 scripts/14_subthreshold_persistence_balanced_matching.py

Useful options
--------------
--n-replicates 1000
--seed 20260909
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BANDS = [
    ("1_to_2C", 1.0, 2.0),
    ("2_to_3C", 2.0, 3.0),
    ("3_to_4C", 3.0, 4.0),
]


# ---------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------

def spearman_rho(x, y):
    a = pd.Series(np.asarray(x, dtype=float))
    b = pd.Series(np.asarray(y, dtype=float))
    good = a.notna() & b.notna()
    if int(good.sum()) < 3:
        return np.nan
    ra = a[good].rank(method="average").to_numpy(float)
    rb = b[good].rank(method="average").to_numpy(float)
    return float(np.corrcoef(ra, rb)[0, 1])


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


def _find_column(columns, candidates):
    lut = {str(c).lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lut:
            return lut[candidate.lower()]
    return None


# ---------------------------------------------------------------------
# Country assignment
# ---------------------------------------------------------------------

def load_country_boundaries(path: Path):
    import geopandas as gpd

    if not path.exists():
        raise FileNotFoundError(path)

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


# ---------------------------------------------------------------------
# Block-level persistence profile
# ---------------------------------------------------------------------

def block_persistence_correlations(blocks: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for band, lo, hi in BANDS:
        qcol = f"recruitment_{band}_degCday"
        rcol = f"band_fraction_{band}"

        if qcol not in blocks.columns:
            raise KeyError(f"Missing {qcol}; rerun Script 13 first.")
        if rcol not in blocks.columns:
            raise KeyError(f"Missing {rcol}; rerun Script 13 first.")

        rows.append(
            {
                "band": band,
                "warming_interval": f"+{lo:g}->+{hi:g} C",
                "baseline_temperature_band": f"(P95-{hi:g}, P95-{lo:g}]",
                "outcome": "recruitment",
                "spearman_rho_with_reference_R1": spearman_rho(
                    blocks["r_1C"],
                    blocks[qcol],
                ),
                "n_blocks": int(
                    np.sum(
                        np.isfinite(blocks["r_1C"].to_numpy(float))
                        & np.isfinite(blocks[qcol].to_numpy(float))
                    )
                ),
            }
        )

        rows.append(
            {
                "band": band,
                "warming_interval": f"+{lo:g}->+{hi:g} C",
                "baseline_temperature_band": f"(P95-{hi:g}, P95-{lo:g}]",
                "outcome": "band_occupancy",
                "spearman_rho_with_reference_R1": spearman_rho(
                    blocks["r_1C"],
                    blocks[rcol],
                ),
                "n_blocks": int(
                    np.sum(
                        np.isfinite(blocks["r_1C"].to_numpy(float))
                        & np.isfinite(blocks[rcol].to_numpy(float))
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Eligible adjacency construction
# ---------------------------------------------------------------------

def build_adjacency(
    blocks: pd.DataFrame,
    *,
    baseline_tolerance: float,
    minimum_distance_km: float,
    scope: str,
) -> list[np.ndarray]:
    """
    Build eligible one-to-one matching candidates for each block.

    Matching criteria:
      * reference EHD within +/- tolerance using symmetric relative difference;
      * separation >= minimum_distance_km;
      * optionally same AR6 / same country.

    Returns
    -------
    adjacency : list[np.ndarray]
        adjacency[i] contains eligible candidate block indices j.
    """
    b = blocks.reset_index(drop=True)

    baseline = b["baseline_ehd"].to_numpy(float)
    lat = b["latitude"].to_numpy(float)
    lon = b["longitude"].to_numpy(float)

    ar6 = (
        b["ar6_region"].astype(str).fillna("").to_numpy()
        if "ar6_region" in b.columns
        else np.array([""] * len(b), dtype=object)
    )
    country = (
        b["country"].astype(str).fillna("").to_numpy()
        if "country" in b.columns
        else np.array([""] * len(b), dtype=object)
    )

    t = float(baseline_tolerance)
    ratio_upper = (2.0 + t) / (2.0 - t)

    adjacency = [[] for _ in range(len(b))]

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

        if scope == "same_ar6":
            keep &= (ar6[i] != "") & (ar6[jj] == ar6[i])
        elif scope == "same_country":
            keep &= (country[i] != "") & (country[jj] == country[i])
        elif scope != "europe":
            raise ValueError(scope)

        if not np.any(keep):
            continue

        jj = jj[keep]

        dist = haversine_vector_km(
            lat[i], lon[i],
            lat[jj], lon[jj],
        )
        jj = jj[dist >= float(minimum_distance_km)]

        if len(jj) == 0:
            continue

        for j in jj:
            adjacency[i].append(int(j))
            adjacency[j].append(int(i))

    return [np.asarray(x, dtype=np.int32) for x in adjacency]


# ---------------------------------------------------------------------
# One-to-one randomized matching
# ---------------------------------------------------------------------

def one_to_one_match(
    adjacency: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Randomized greedy one-to-one matching without replacement.

    Each block can appear at most once in a replicate.

    To reduce systematic bias:
      1. randomize node order;
      2. among currently unmatched eligible partners, choose one at random.
    """
    n = len(adjacency)
    used = np.zeros(n, dtype=bool)
    order = rng.permutation(n)

    pairs = []

    for i in order:
        if used[i]:
            continue

        candidates = adjacency[i]
        if len(candidates) == 0:
            continue

        available = candidates[~used[candidates]]
        if len(available) == 0:
            continue

        j = int(available[rng.integers(0, len(available))])

        if used[j]:
            continue

        used[i] = True
        used[j] = True
        pairs.append((int(i), int(j)))

    if not pairs:
        return np.empty((0, 2), dtype=np.int32)

    return np.asarray(pairs, dtype=np.int32)


# ---------------------------------------------------------------------
# Replicate statistics
# ---------------------------------------------------------------------

def oriented_pair_dataframe(
    blocks: pd.DataFrame,
    pairs: np.ndarray,
) -> pd.DataFrame:
    if len(pairs) == 0:
        return pd.DataFrame()

    i = pairs[:, 0]
    j = pairs[:, 1]

    r1 = blocks["r_1C"].to_numpy(float)
    high_is_i = r1[i] >= r1[j]

    high_idx = np.where(high_is_i, i, j)
    low_idx = np.where(high_is_i, j, i)

    out = pd.DataFrame(
        {
            "high_idx": high_idx,
            "low_idx": low_idx,
            "delta_r1_pp": 100.0 * (r1[high_idx] - r1[low_idx]),
        }
    )

    for band, lo, hi in BANDS:
        qcol = f"recruitment_{band}_degCday"
        rcol = f"band_fraction_{band}"

        q = blocks[qcol].to_numpy(float)
        r = blocks[rcol].to_numpy(float)

        hq = q[high_idx]
        lq = q[low_idx]
        hr = r[high_idx]
        lr = r[low_idx]

        out[f"q_{band}_contrast_degCday"] = hq - lq
        out[f"q_{band}_contrast_pct"] = (
            100.0 * (hq / np.maximum(lq, 1e-12) - 1.0)
        )
        out[f"band_{band}_occupancy_contrast_pp"] = 100.0 * (hr - lr)

    return out.replace([np.inf, -np.inf], np.nan)


def summarize_replicate(
    pair_df: pd.DataFrame,
    *,
    replicate: int,
    scope: str,
) -> tuple[list[dict], list[dict]]:
    summary_rows = []
    quartile_rows = []

    if pair_df.empty:
        return summary_rows, quartile_rows

    pair_df = pair_df.copy()
    pair_df["quartile"] = pd.qcut(
        pair_df["delta_r1_pp"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="drop",
    )

    for band, lo, hi in BANDS:
        qcol = f"q_{band}_contrast_degCday"
        qpct = f"q_{band}_contrast_pct"
        rocc = f"band_{band}_occupancy_contrast_pp"

        finite = np.isfinite(pair_df[qcol])

        summary_rows.append(
            {
                "replicate": replicate,
                "scope": scope,
                "band": band,
                "warming_interval": f"+{lo:g}->+{hi:g} C",
                "n_pairs": int(len(pair_df)),
                "concordance_pct": (
                    100.0 * float(
                        np.mean(pair_df.loc[finite, qcol] > 0)
                    )
                    if np.any(finite)
                    else np.nan
                ),
                "median_delta_r1_pp": float(
                    pair_df["delta_r1_pp"].median()
                ),
                "median_recruitment_contrast_pct": float(
                    pair_df[qpct].median()
                ),
                "median_next_band_occupancy_contrast_pp": float(
                    pair_df[rocc].median()
                ),
            }
        )

        for quartile, g in pair_df.groupby("quartile", observed=True):
            quartile_rows.append(
                {
                    "replicate": replicate,
                    "scope": scope,
                    "band": band,
                    "warming_interval": f"+{lo:g}->+{hi:g} C",
                    "quartile": str(quartile),
                    "n_pairs": int(len(g)),
                    "delta_r1_pp_median": float(
                        g["delta_r1_pp"].median()
                    ),
                    "recruitment_contrast_pct_median": float(
                        g[qpct].median()
                    ),
                    "recruitment_contrast_degCday_median": float(
                        g[qcol].median()
                    ),
                    "next_band_occupancy_contrast_pp_median": float(
                        g[rocc].median()
                    ),
                }
            )

    return summary_rows, quartile_rows


def run_replicates(
    blocks: pd.DataFrame,
    adjacency: list[np.ndarray],
    *,
    scope: str,
    n_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    quartile_rows = []

    # Separate RNG stream per scope, reproducibly.
    scope_offset = {
        "europe": 0,
        "same_ar6": 1_000_000,
        "same_country": 2_000_000,
    }[scope]
    rng = np.random.default_rng(int(seed) + scope_offset)

    for rep in range(int(n_replicates)):
        pairs = one_to_one_match(adjacency, rng)
        pair_df = oriented_pair_dataframe(blocks, pairs)

        s, q = summarize_replicate(
            pair_df,
            replicate=rep,
            scope=scope,
        )
        summary_rows.extend(s)
        quartile_rows.extend(q)

        if (rep + 1) % max(1, n_replicates // 10) == 0:
            print(
                f"{scope}: completed {rep + 1}/{n_replicates} replicates; "
                f"last matching used {len(pairs):,} pairs"
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(quartile_rows)


# ---------------------------------------------------------------------
# Across-replicate intervals
# ---------------------------------------------------------------------

def interval_summary(
    replicate_summary: pd.DataFrame,
    quartile_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (scope, band), g in replicate_summary.groupby(
        ["scope", "band"],
        observed=True,
    ):
        row = {
            "scope": scope,
            "band": band,
            "n_replicates": int(g["replicate"].nunique()),
        }

        for col in [
            "n_pairs",
            "concordance_pct",
            "median_recruitment_contrast_pct",
            "median_next_band_occupancy_contrast_pp",
        ]:
            x = g[col].dropna().to_numpy(float)
            if len(x):
                row[f"{col}_q05"] = float(np.quantile(x, 0.05))
                row[f"{col}_median"] = float(np.quantile(x, 0.50))
                row[f"{col}_q95"] = float(np.quantile(x, 0.95))

        for quartile in ["Q1", "Q4"]:
            z = quartile_summary[
                (quartile_summary["scope"] == scope)
                & (quartile_summary["band"] == band)
                & (quartile_summary["quartile"] == quartile)
            ]
            x = z["recruitment_contrast_pct_median"].dropna().to_numpy(float)
            if len(x):
                row[f"{quartile}_contrast_pct_q05"] = float(np.quantile(x, 0.05))
                row[f"{quartile}_contrast_pct_median"] = float(np.quantile(x, 0.50))
                row[f"{quartile}_contrast_pct_q95"] = float(np.quantile(x, 0.95))

            x = z["next_band_occupancy_contrast_pp_median"].dropna().to_numpy(float)
            if len(x):
                row[f"{quartile}_occupancy_pp_q05"] = float(np.quantile(x, 0.05))
                row[f"{quartile}_occupancy_pp_median"] = float(np.quantile(x, 0.50))
                row[f"{quartile}_occupancy_pp_q95"] = float(np.quantile(x, 0.95))

        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------

def make_figure(
    correlations: pd.DataFrame,
    intervals: pd.DataFrame,
    *,
    output_base: Path,
    dpi: int,
):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # a: persistence profile
    ax = axes[0]
    z = correlations[
        correlations["outcome"] == "recruitment"
    ].copy()
    z["band_order"] = z["band"].map({
        "1_to_2C": 1,
        "2_to_3C": 2,
        "3_to_4C": 3,
    })
    z = z.sort_values("band_order")
    ax.plot(
        z["band_order"],
        z["spearman_rho_with_reference_R1"],
        marker="o",
    )
    ax.set_xticks(
        [1, 2, 3],
        [r"$+1\to+2$", r"$+2\to+3$", r"$+3\to+4$"],
    )
    ax.set_ylim(-1, 1)
    ax.axhline(0, linewidth=0.8)
    ax.set_xlabel(r"Recruitment warming interval ($^\circ$C)")
    ax.set_ylabel(r"Spearman $\rho$ with reference $R_1$")
    ax.set_title("Sub-threshold persistence profile")
    ax.text(0.01, 1.02, "a", transform=ax.transAxes, fontweight="bold")

    # b: one-to-one concordance
    ax = axes[1]
    xpos = np.arange(3)
    scopes = [
        ("europe", "Europe"),
        ("same_ar6", "Same AR6"),
        ("same_country", "Same country"),
    ]
    for scope, label in scopes:
        g = intervals[intervals["scope"] == scope].copy()
        g["band_order"] = g["band"].map({
            "1_to_2C": 1,
            "2_to_3C": 2,
            "3_to_4C": 3,
        })
        g = g.sort_values("band_order")
        y = g["concordance_pct_median"].to_numpy(float)
        lo = y - g["concordance_pct_q05"].to_numpy(float)
        hi = g["concordance_pct_q95"].to_numpy(float) - y
        ax.errorbar(
            xpos,
            y,
            yerr=np.vstack([lo, hi]),
            marker="o",
            capsize=3,
            label=label,
        )
    ax.set_xticks(
        xpos,
        [r"$+1\to+2$", r"$+2\to+3$", r"$+3\to+4$"],
    )
    ax.set_xlabel(r"Recruitment warming interval ($^\circ$C)")
    ax.set_ylabel("One-to-one directional consistency (%)")
    ax.set_title("Balanced matching")
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.01, 1.02, "b", transform=ax.transAxes, fontweight="bold")

    # c: Q1 -> Q4 gradient in balanced Europe-wide matching
    ax = axes[2]
    g = intervals[intervals["scope"] == "europe"].copy()
    g["band_order"] = g["band"].map({
        "1_to_2C": 1,
        "2_to_3C": 2,
        "3_to_4C": 3,
    })
    g = g.sort_values("band_order")

    q1 = g["Q1_contrast_pct_median"].to_numpy(float)
    q4 = g["Q4_contrast_pct_median"].to_numpy(float)

    ax.plot(xpos, q1, marker="o", label="Q1")
    ax.plot(xpos, q4, marker="o", label="Q4")
    ax.set_xticks(
        xpos,
        [r"$+1\to+2$", r"$+2\to+3$", r"$+3\to+4$"],
    )
    ax.set_xlabel(r"Recruitment warming interval ($^\circ$C)")
    ax.set_ylabel("Median recruitment contrast (%)")
    ax.set_title(r"Balanced $\Delta R_1$ gradient")
    ax.legend(frameon=False)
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


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--block-cache",
        default="data/derived/recruitment_potential_blocks_v31.csv",
    )
    p.add_argument(
        "--natural-earth-cache",
        default="data/boundaries/ne_50m_admin_0_countries.zip",
    )
    p.add_argument(
        "--output-dir",
        default="outputs/subthreshold_persistence",
    )
    p.add_argument("--baseline-tolerance", type=float, default=0.03)
    p.add_argument("--minimum-distance-km", type=float, default=150.0)
    p.add_argument("--n-replicates", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20260909)
    p.add_argument("--dpi", type=int, default=350)

    args = p.parse_args()

    block_path = Path(args.block_cache)
    ne_path = Path(args.natural_earth_cache)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not block_path.exists():
        raise FileNotFoundError(
            f"{block_path}\nRun Script 13 first."
        )

    blocks = pd.read_csv(block_path)

    required = [
        "baseline_ehd",
        "r_1C",
        "latitude",
        "longitude",
        "ar6_region",
        "recruitment_1_to_2C_degCday",
        "recruitment_2_to_3C_degCday",
        "recruitment_3_to_4C_degCday",
        "band_fraction_1_to_2C",
        "band_fraction_2_to_3C",
        "band_fraction_3_to_4C",
    ]
    missing = [c for c in required if c not in blocks.columns]
    if missing:
        raise KeyError(
            "Block cache is missing columns required by Script 14:\n"
            + "\n".join(missing)
            + "\nRerun the current Script 13."
        )

    # Canonical ordering required by searchsorted in adjacency builder.
    blocks = blocks.sort_values(
        ["baseline_ehd", "lat_block", "lon_block"],
        kind="mergesort",
    ).reset_index(drop=True)

    if "country" not in blocks.columns:
        countries = load_country_boundaries(ne_path)
        blocks = assign_countries(blocks, countries)

    # -------------------------------------------------------------
    # Persistence profile
    # -------------------------------------------------------------
    correlations = block_persistence_correlations(blocks)
    correlations.to_csv(
        outdir / "block_persistence_correlations.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Balanced randomized matching
    # -------------------------------------------------------------
    rep_parts = []
    q_parts = []

    for scope in ["europe", "same_ar6", "same_country"]:
        print(f"\nBuilding {scope} adjacency...")
        adjacency = build_adjacency(
            blocks,
            baseline_tolerance=float(args.baseline_tolerance),
            minimum_distance_km=float(args.minimum_distance_km),
            scope=scope,
        )

        degree = np.array([len(x) for x in adjacency], dtype=int)
        print(
            f"{scope}: {np.sum(degree > 0):,} blocks have >=1 eligible partner; "
            f"median degree={np.median(degree[degree > 0]) if np.any(degree > 0) else 0:.1f}"
        )

        reps, qs = run_replicates(
            blocks,
            adjacency,
            scope=scope,
            n_replicates=int(args.n_replicates),
            seed=int(args.seed),
        )
        rep_parts.append(reps)
        q_parts.append(qs)

    replicate_summary = pd.concat(rep_parts, ignore_index=True)
    quartile_summary = pd.concat(q_parts, ignore_index=True)

    replicate_summary.to_csv(
        outdir / "one_to_one_replicate_summary.csv",
        index=False,
    )
    quartile_summary.to_csv(
        outdir / "one_to_one_quartile_summary.csv",
        index=False,
    )

    intervals = interval_summary(
        replicate_summary,
        quartile_summary,
    )
    intervals.to_csv(
        outdir / "one_to_one_interval_summary.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Figure
    # -------------------------------------------------------------
    figbase = outdir / "figure_subthreshold_persistence"
    make_figure(
        correlations,
        intervals,
        output_base=figbase,
        dpi=int(args.dpi),
    )

    # -------------------------------------------------------------
    # Text report
    # -------------------------------------------------------------
    lines = [
        "Sub-threshold persistence and balanced matching audit",
        "====================================================",
        f"Blocks available: {len(blocks):,}",
        f"One-to-one matching replicates per scope: {args.n_replicates:,}",
        f"Baseline-EHD tolerance: +/-{100*args.baseline_tolerance:.2f}%",
        f"Minimum pair separation: {args.minimum_distance_km:.1f} km",
        f"Random seed: {args.seed}",
        "",
        "Block-scale sub-threshold persistence profile:",
    ]

    for band, lo, hi in BANDS:
        r = correlations[
            (correlations["band"] == band)
            & (correlations["outcome"] == "recruitment")
        ].iloc[0]
        ro = correlations[
            (correlations["band"] == band)
            & (correlations["outcome"] == "band_occupancy")
        ].iloc[0]

        lines.append(
            f"- +{lo:g}->+{hi:g} C recruitment "
            f"(baseline band P95-{hi:g} to P95-{lo:g}): "
            f"rho(R1,recruitment)={r.spearman_rho_with_reference_R1:.4f}; "
            f"rho(R1,band occupancy)={ro.spearman_rho_with_reference_R1:.4f}."
        )

    lines.extend([
        "",
        "Repeated one-to-one matching without replacement:",
    ])

    for scope in ["europe", "same_ar6", "same_country"]:
        lines.append(f"{scope}:")
        for band, lo, hi in BANDS:
            r = intervals[
                (intervals["scope"] == scope)
                & (intervals["band"] == band)
            ].iloc[0]

            lines.append(
                f"  +{lo:g}->+{hi:g} C: "
                f"pairs median={r.n_pairs_median:.0f} "
                f"(5-95% {r.n_pairs_q05:.0f}-{r.n_pairs_q95:.0f}); "
                f"concordance={r.concordance_pct_median:.2f}% "
                f"({r.concordance_pct_q05:.2f}-{r.concordance_pct_q95:.2f}); "
                f"Q1 contrast={r.Q1_contrast_pct_median:.2f}% "
                f"({r.Q1_contrast_pct_q05:.2f}-{r.Q1_contrast_pct_q95:.2f}); "
                f"Q4={r.Q4_contrast_pct_median:.2f}% "
                f"({r.Q4_contrast_pct_q05:.2f}-{r.Q4_contrast_pct_q95:.2f})."
            )

    lines.extend([
        "",
        "Interpretation:",
        (
            "Each block appears at most once within each randomized replicate, "
            "so these statistics are not dominated by blocks that happen to have "
            "many eligible partners. Persistence of a positive R1 relationship "
            "through deeper, non-overlapping recruitment bands would show that "
            "near-threshold occupancy reflects broader upper-tail packing rather "
            "than only the exact first-degree crossing interval."
        ),
        "",
        "Decision guide:",
        (
            "A gradual decay from +1->+2 to +3->+4 C would support a finite "
            "sub-threshold 'memory depth'. A strong relationship across all bands "
            "would support a broader warm-tail structural interpretation. A sharp "
            "collapse after +1->+2 C would imply that R1 is mainly a local "
            "near-threshold diagnostic."
        ),
    ])

    report = "\n".join(lines)
    (outdir / "SUBTHRESHOLD_PERSISTENCE_AUDIT.txt").write_text(report)

    print("\n" + report)
    print(f"\nWrote {outdir / 'SUBTHRESHOLD_PERSISTENCE_AUDIT.txt'}")
    print(f"Wrote {outdir / 'block_persistence_correlations.csv'}")
    print(f"Wrote {outdir / 'one_to_one_replicate_summary.csv'}")
    print(f"Wrote {outdir / 'one_to_one_interval_summary.csv'}")
    print(f"Wrote {outdir / 'one_to_one_quartile_summary.csv'}")
    print(f"Wrote {figbase.with_suffix('.png')}")
    print(f"Wrote {figbase.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
