from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from threshold_recruitment.eobs import open_eobs_tg, select_jja


# -----------------------------------------------------------------------------
# Constants and metric definitions
# -----------------------------------------------------------------------------

GAUSSIAN_Z95 = 1.6448536269514722
GAUSSIAN_SHIFT_SIGMA = 0.5


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


GAUSSIAN_EXPECTED_INCREASE = (
    1.0 - normal_cdf(GAUSSIAN_Z95 - GAUSSIAN_SHIFT_SIGMA)
) - 0.05


# score_direction means: larger "sensitivity score" should correspond to a
# larger +1 C burden response. For metrics where smaller values represent a
# shorter/narrower warm tail, the raw metric is multiplied by -1.
METRICS = {
    "reservoir_1p0C": {
        "label": r"$R_1$",
        "direction": +1.0,
        "units": "fraction",
    },
    "shift_ratio_bekris": {
        "label": "Bekris shift ratio",
        "direction": +1.0,
        "units": "ratio",
    },
    "shift_ratio_pooled_jja": {
        "label": "Pooled-JJA shift ratio",
        "direction": +1.0,
        "units": "ratio",
    },
    "p95_minus_p50_degC": {
        "label": "P95-P50 span",
        "direction": -1.0,
        "units": "degC",
    },
    "p95_minus_p50_sigma": {
        "label": "Standardized P95-P50 span",
        "direction": -1.0,
        "units": "sigma",
    },
    "jja_std_degC": {
        "label": "JJA standard deviation",
        "direction": -1.0,
        "units": "degC",
    },
    "anomaly_skewness": {
        "label": "Calendar-day-anomaly skewness",
        "direction": -1.0,
        "units": "dimensionless",
    },
}


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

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


def nan_skewness(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Moment skewness with NaN handling, sufficient for descriptive comparison."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(x, axis=axis)
        centered = x - np.expand_dims(mean, axis=axis)
        m2 = np.nanmean(centered ** 2, axis=axis)
        m3 = np.nanmean(centered ** 3, axis=axis)
        out = m3 / np.power(m2, 1.5)
    out = np.where(np.isfinite(out) & (m2 > 0), out, np.nan)
    return out


def exceedance_fraction(x: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    finite = np.isfinite(x)
    count = np.sum(finite, axis=0)
    exceed = np.sum(finite & (x > threshold[None, ...]), axis=0)
    return np.divide(
        exceed,
        count,
        out=np.full(threshold.shape, np.nan, dtype=float),
        where=count > 0,
    )


def calendar_day_codes(time: xr.DataArray) -> np.ndarray:
    month = time.dt.month.values.astype(int)
    day = time.dt.day.values.astype(int)
    return month * 100 + day


def calendar_day_anomalies(x: np.ndarray, day_codes: np.ndarray) -> np.ndarray:
    """Remove 1991-2020 mean for each calendar day, matching Bekris logic."""
    out = np.full_like(x, np.nan, dtype=np.float32)
    for code in np.unique(day_codes):
        idx = np.flatnonzero(day_codes == code)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            climatology = np.nanmean(x[idx, ...], axis=0)
        out[idx, ...] = x[idx, ...] - climatology
    return out


def shift_ratio(
    x: np.ndarray,
    *,
    threshold: np.ndarray | None = None,
    shift_sigma: float = GAUSSIAN_SHIFT_SIGMA,
) -> tuple[np.ndarray, np.ndarray]:
    """0.5-sigma shift ratio and sigma for each native grid cell."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        sigma = np.nanstd(x, axis=0, ddof=0)

    if threshold is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            threshold = np.nanquantile(
                x,
                0.95,
                axis=0,
                method="linear",
            )

    pre = exceedance_fraction(x, threshold)
    post = exceedance_fraction(
        x + shift_sigma * sigma[None, ...],
        threshold,
    )
    increase = post - pre
    ratio = increase / GAUSSIAN_EXPECTED_INCREASE
    ratio = np.where(np.isfinite(ratio) & (sigma > 0), ratio, np.nan)
    return ratio, sigma


def load_country_boundaries(path: Path):
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise RuntimeError(
            "This script needs geopandas for same-country diagnostics. Install with:\n"
            "python3 -m pip install -e '.[geospatial]'"
        ) from exc

    if not path.exists():
        raise FileNotFoundError(
            f"Natural Earth archive not found: {path}\n"
            "Use the ne_50m_admin_0_countries.zip already used by script 05."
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
        raise ValueError("Could not identify country-name field in Natural Earth.")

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
# Aggregate existing response diagnostics to keyed 0.5-degree blocks
# -----------------------------------------------------------------------------

def response_blocks(
    strict: xr.Dataset,
    *,
    resolution: float,
    min_native_cells: int,
) -> pd.DataFrame:
    vars_needed = [
        "baseline_ehd",
        "reservoir_1p0C",
        "total_change_0_to_1C",
        "ar6_region_number",
    ]
    missing = [v for v in vars_needed if v not in strict]
    if missing:
        raise KeyError(f"Strict-Europe diagnostics missing: {missing}")

    f = strict[vars_needed].to_dataframe().reset_index()
    f = f.dropna(
        subset=[
            "baseline_ehd",
            "reservoir_1p0C",
            "total_change_0_to_1C",
        ]
    ).copy()

    f["lat_block"] = block_lower(f["latitude"].to_numpy(), resolution)
    f["lon_block"] = block_lower(f["longitude"].to_numpy(), resolution)
    f["area_weight"] = np.cos(np.deg2rad(f["latitude"].astype(float)))

    mapping = parse_region_mapping(strict["ar6_region_number"])
    rows = []

    for (latb, lonb), g in f.groupby(
        ["lat_block", "lon_block"],
        observed=True,
        sort=True,
    ):
        if len(g) < int(min_native_cells):
            continue

        w = g["area_weight"].to_numpy(float)
        rec = {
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
        }

        vals = g["ar6_region_number"].dropna()
        if len(vals):
            number = int(vals.mode().iloc[0])
            rec["ar6_region_number"] = number
            rec["ar6_region"] = mapping.get(number, "")
        else:
            rec["ar6_region_number"] = np.nan
            rec["ar6_region"] = ""

        rows.append(rec)

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Expensive first-run calculation of native-cell tail metrics
# -----------------------------------------------------------------------------

def compute_tail_metrics_cache(
    strict: xr.Dataset,
    eobs_path: Path,
    *,
    resolution: float,
    min_native_cells: int,
    chunks_time: int,
    cache_path: Path,
) -> pd.DataFrame:
    print("Computing tail descriptors from 1991-2020 E-OBS.")
    print("This is the expensive first-run step; later runs reuse the cache.")

    if "analysis_mask" not in strict or "threshold" not in strict:
        raise KeyError("Strict diagnostics need analysis_mask and threshold.")

    tg = open_eobs_tg(
        eobs_path,
        chunks={"time": int(chunks_time)},
    )
    ref = select_jja(tg, 1991, 2020)
    day_codes = calendar_day_codes(ref.time)

    mask = strict["analysis_mask"] == 1
    valid_df = mask.to_dataframe(name="valid").reset_index()
    valid_df = valid_df[valid_df["valid"] == 1].copy()
    valid_df["lat_block"] = block_lower(
        valid_df["latitude"].to_numpy(),
        resolution,
    )
    valid_df["lon_block"] = block_lower(
        valid_df["longitude"].to_numpy(),
        resolution,
    )

    lat_blocks = np.sort(valid_df["lat_block"].unique())
    rows: list[dict] = []

    for k, latb in enumerate(lat_blocks, start=1):
        stripe_cells = valid_df[valid_df["lat_block"] == latb]
        lat_values = np.sort(stripe_cells["latitude"].unique())
        lon_values = np.sort(stripe_cells["longitude"].unique())

        # Read one 0.5-degree latitude stripe at a time. This keeps memory
        # bounded while avoiding thousands of tiny block-level reads.
        raw = (
            ref.sel(latitude=lat_values, longitude=lon_values)
            .load()
            .astype("float32")
        )
        x = raw.values

        stripe_mask = (
            mask.sel(latitude=lat_values, longitude=lon_values)
            .values.astype(bool)
        )
        threshold = (
            strict["threshold"]
            .sel(latitude=lat_values, longitude=lon_values)
            .values.astype(float)
        )

        # Ensure excluded cells cannot influence any metric.
        x[:, ~stripe_mask] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            median_raw = np.nanquantile(
                x,
                0.50,
                axis=0,
                method="linear",
            )
            std_raw = np.nanstd(x, axis=0, ddof=0)

        p95_p50 = threshold - median_raw
        p95_p50_sigma = np.divide(
            p95_p50,
            std_raw,
            out=np.full_like(p95_p50, np.nan, dtype=float),
            where=std_raw > 0,
        )

        pooled_ratio, _ = shift_ratio(
            x,
            threshold=threshold,
        )

        anomalies = calendar_day_anomalies(x, day_codes)
        bekris_ratio, _ = shift_ratio(anomalies)
        anomaly_skew = nan_skewness(anomalies, axis=0)

        lat_grid = np.broadcast_to(
            raw.latitude.values[:, None],
            stripe_mask.shape,
        )
        lon_grid = np.broadcast_to(
            raw.longitude.values[None, :],
            stripe_mask.shape,
        )
        area_grid = np.cos(np.deg2rad(lat_grid.astype(float)))

        metric_arrays = {
            "shift_ratio_bekris": bekris_ratio,
            "shift_ratio_pooled_jja": pooled_ratio,
            "p95_minus_p50_degC": p95_p50,
            "p95_minus_p50_sigma": p95_p50_sigma,
            "jja_std_degC": std_raw,
            "anomaly_skewness": anomaly_skew,
        }

        lon_blocks = np.sort(
            block_lower(lon_values, resolution)
        )
        for lonb in np.unique(lon_blocks):
            cell_select = (
                stripe_mask
                & (block_lower(lon_grid, resolution) == lonb)
            )
            n_cells = int(np.sum(cell_select))
            if n_cells < int(min_native_cells):
                continue

            w = area_grid[cell_select]
            rec = {
                "lat_block": float(latb),
                "lon_block": float(lonb),
                "n_tail_metric_cells": n_cells,
            }
            for name, arr in metric_arrays.items():
                rec[name] = weighted_mean(arr[cell_select], w)
            rows.append(rec)

        print(
            f"  latitude block {k:02d}/{len(lat_blocks):02d}: "
            f"{latb:.2f} to {latb + resolution:.2f} N"
        )

        # Encourage timely release of each stripe.
        del raw, x, anomalies

    out = pd.DataFrame(rows).sort_values(
        ["lat_block", "lon_block"]
    ).reset_index(drop=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache_path, index=False)
    print(f"Wrote tail-metric cache: {cache_path}")
    return out


# -----------------------------------------------------------------------------
# Matched-pair construction
# -----------------------------------------------------------------------------

def build_matched_pairs(
    blocks: pd.DataFrame,
    *,
    baseline_tolerance: float,
    minimum_distance_km: float,
) -> pd.DataFrame:
    """Construct the common reference-EHD matched-pair ensemble."""
    f = blocks.dropna(
        subset=[
            "baseline_ehd",
            "total_change_0_to_1C",
            "reservoir_1p0C",
        ]
    ).copy()
    # Preserve the canonical order established in main(). Pair indices are
    # positional indices into `blocks` and are reused by metric_pair_table().
    f = f.reset_index(drop=True)
    f["block_id"] = np.arange(len(f), dtype=int)

    baseline = f["baseline_ehd"].to_numpy(float)
    response = f["total_change_0_to_1C"].to_numpy(float)
    lat = f["latitude"].to_numpy(float)
    lon = f["longitude"].to_numpy(float)

    t = float(baseline_tolerance)
    ratio_upper = (2.0 + t) / (2.0 - t)

    records = {
        "block_i": [],
        "block_j": [],
        "baseline_difference_pct": [],
        "distance_km": [],
        "response_i": [],
        "response_j": [],
        "same_ar6": [],
        "same_country": [],
        "ar6_region": [],
        "country": [],
    }

    ar6 = f["ar6_region"].astype(str).to_numpy()
    country = f["country"].astype(str).to_numpy()

    for i in range(len(f) - 1):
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
        dist = dist[keep]

        same_ar6 = (ar6[i] != "") & (ar6[jj] == ar6[i])
        same_country = (
            (country[i] != "")
            & (country[jj] == country[i])
        )

        records["block_i"].extend([int(i)] * len(jj))
        records["block_j"].extend(jj.astype(int).tolist())
        records["baseline_difference_pct"].extend(
            (100.0 * rel).tolist()
        )
        records["distance_km"].extend(dist.tolist())
        records["response_i"].extend([float(response[i])] * len(jj))
        records["response_j"].extend(response[jj].tolist())
        records["same_ar6"].extend(same_ar6.tolist())
        records["same_country"].extend(same_country.tolist())
        records["ar6_region"].extend(
            np.where(same_ar6, ar6[i], "").tolist()
        )
        records["country"].extend(
            np.where(same_country, country[i], "").tolist()
        )

    pairs = pd.DataFrame(records)
    if pairs.empty:
        raise RuntimeError("No eligible matched pairs found.")
    return pairs


def metric_pair_table(
    pairs: pd.DataFrame,
    blocks: pd.DataFrame,
    *,
    metric: str,
    direction: float,
) -> pd.DataFrame:
    """Orient each pair from lower to higher expected-sensitivity score."""
    values = blocks[metric].to_numpy(float)
    i = pairs["block_i"].to_numpy(int)
    j = pairs["block_j"].to_numpy(int)

    score_i = float(direction) * values[i]
    score_j = float(direction) * values[j]
    finite = np.isfinite(score_i) & np.isfinite(score_j)

    p = pairs.loc[finite].copy().reset_index(drop=True)
    score_i = score_i[finite]
    score_j = score_j[finite]
    raw_i = values[i[finite]]
    raw_j = values[j[finite]]

    high_is_i = score_i >= score_j
    response_i = p["response_i"].to_numpy(float)
    response_j = p["response_j"].to_numpy(float)

    high_response = np.where(high_is_i, response_i, response_j)
    low_response = np.where(high_is_i, response_j, response_i)
    high_raw = np.where(high_is_i, raw_i, raw_j)
    low_raw = np.where(high_is_i, raw_j, raw_i)

    p["metric"] = metric
    p["score_contrast"] = np.abs(score_i - score_j)
    p["raw_metric_difference_abs"] = np.abs(raw_i - raw_j)
    p["raw_metric_high_score"] = high_raw
    p["raw_metric_low_score"] = low_raw
    p["response_contrast_degC_day"] = high_response - low_response
    p["response_contrast_pct"] = 100.0 * (
        high_response / np.maximum(low_response, 1e-12) - 1.0
    )
    p["concordant"] = p["response_contrast_degC_day"] > 0
    return p


# -----------------------------------------------------------------------------
# Summaries
# -----------------------------------------------------------------------------

def spearman_descriptive(x, y) -> float:
    a = pd.Series(np.asarray(x, dtype=float))
    b = pd.Series(np.asarray(y, dtype=float))
    good = a.notna() & b.notna()
    if good.sum() < 3:
        return np.nan
    return float(a[good].corr(b[good], method="spearman"))


def benchmark_one_scope(
    metric_pairs: pd.DataFrame,
    *,
    metric: str,
    scope: str,
) -> dict:
    p = metric_pairs
    if scope == "same_ar6":
        p = p[p["same_ar6"]]
    elif scope == "same_country":
        p = p[p["same_country"]]
    elif scope != "europe":
        raise ValueError(scope)

    if len(p) == 0:
        return {
            "metric": metric,
            "scope": scope,
            "n_pairs": 0,
        }

    return {
        "metric": metric,
        "scope": scope,
        "n_pairs": int(len(p)),
        "concordance_pct": 100.0 * float(p["concordant"].mean()),
        "median_response_contrast_pct": float(
            p["response_contrast_pct"].median()
        ),
        "signed_score_response_spearman": spearman_descriptive(
            # score contrast is positive after orientation; response contrast
            # preserves whether the oriented prediction was correct.
            p["score_contrast"],
            p["response_contrast_pct"],
        ),
    }


def quartile_summary(
    metric_pairs: pd.DataFrame,
    *,
    metric: str,
    scope: str,
) -> pd.DataFrame:
    p = metric_pairs.copy()
    if scope == "same_ar6":
        p = p[p["same_ar6"]].copy()
    elif scope == "same_country":
        p = p[p["same_country"]].copy()
    elif scope != "europe":
        raise ValueError(scope)

    if len(p) < 4:
        return pd.DataFrame()

    p["quartile"] = pd.qcut(
        p["score_contrast"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="drop",
    )

    rows = []
    for q, g in p.groupby("quartile", observed=True):
        rows.append(
            {
                "metric": metric,
                "scope": scope,
                "quartile": str(q),
                "n_pairs": int(len(g)),
                "score_contrast_median": float(
                    g["score_contrast"].median()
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
                "concordance_pct": 100.0 * float(g["concordant"].mean()),
            }
        )
    return pd.DataFrame(rows)


def conditional_quartiles(
    primary_pairs: pd.DataFrame,
    conditioning_difference: np.ndarray,
    *,
    primary_name: str,
    conditioning_name: str,
    conditioning_quantile: float = 0.25,
) -> pd.DataFrame:
    """Primary metric quartiles among pairs with small contrast in another metric."""
    p = primary_pairs.copy()
    cond = np.asarray(conditioning_difference, dtype=float)
    if len(cond) != len(p):
        raise ValueError("Conditional difference must align with pair table.")

    finite = np.isfinite(cond)
    p = p.loc[finite].copy()
    cond = cond[finite]

    cutoff = float(np.nanquantile(cond, conditioning_quantile))
    keep = cond <= cutoff
    p = p.loc[keep].copy()

    if len(p) < 4:
        return pd.DataFrame()

    p["quartile"] = pd.qcut(
        p["score_contrast"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="drop",
    )

    rows = []
    for q, g in p.groupby("quartile", observed=True):
        rows.append(
            {
                "primary_metric": primary_name,
                "conditioning_metric": conditioning_name,
                "conditioning_quantile": conditioning_quantile,
                "conditioning_cutoff": cutoff,
                "quartile": str(q),
                "n_pairs": int(len(g)),
                "primary_contrast_median": float(
                    g["score_contrast"].median()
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
                "concordance_pct": 100.0 * float(g["concordant"].mean()),
            }
        )
    return pd.DataFrame(rows)


def joint_quartile_matrix(
    pairs: pd.DataFrame,
    blocks: pd.DataFrame,
) -> pd.DataFrame:
    """Median R1-oriented response by joint Delta R1 / Delta shift-ratio quartiles."""
    r1 = blocks["reservoir_1p0C"].to_numpy(float)
    sr = blocks["shift_ratio_bekris"].to_numpy(float)
    i = pairs["block_i"].to_numpy(int)
    j = pairs["block_j"].to_numpy(int)

    finite = (
        np.isfinite(r1[i])
        & np.isfinite(r1[j])
        & np.isfinite(sr[i])
        & np.isfinite(sr[j])
    )
    p = pairs.loc[finite].copy().reset_index(drop=True)
    i = i[finite]
    j = j[finite]

    high_r1_is_i = r1[i] >= r1[j]
    response_i = p["response_i"].to_numpy(float)
    response_j = p["response_j"].to_numpy(float)
    high_resp = np.where(high_r1_is_i, response_i, response_j)
    low_resp = np.where(high_r1_is_i, response_j, response_i)

    p["delta_r1_pp"] = 100.0 * np.abs(r1[i] - r1[j])
    p["delta_shift_ratio"] = np.abs(sr[i] - sr[j])
    p["r1_oriented_response_pct"] = 100.0 * (
        high_resp / np.maximum(low_resp, 1e-12) - 1.0
    )

    p["r1_q"] = pd.qcut(
        p["delta_r1_pp"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="drop",
    )
    p["shift_q"] = pd.qcut(
        p["delta_shift_ratio"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="drop",
    )

    rows = []
    for (rq, sq), g in p.groupby(
        ["r1_q", "shift_q"],
        observed=True,
    ):
        rows.append(
            {
                "r1_quartile": str(rq),
                "shift_ratio_quartile": str(sq),
                "n_pairs": int(len(g)),
                "delta_r1_pp_median": float(g["delta_r1_pp"].median()),
                "delta_shift_ratio_median": float(
                    g["delta_shift_ratio"].median()
                ),
                "r1_oriented_response_pct_median": float(
                    g["r1_oriented_response_pct"].median()
                ),
                "r1_oriented_response_pct_q25": float(
                    g["r1_oriented_response_pct"].quantile(0.25)
                ),
                "r1_oriented_response_pct_q75": float(
                    g["r1_oriented_response_pct"].quantile(0.75)
                ),
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------

def make_figure(
    blocks: pd.DataFrame,
    benchmark: pd.DataFrame,
    quartiles: pd.DataFrame,
    joint: pd.DataFrame,
    *,
    output_base: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.0))

    # (a) Direct block-level relationship R1 vs Bekris shift ratio.
    ax = axes[0, 0]
    hb = ax.hexbin(
        100.0 * blocks["reservoir_1p0C"],
        blocks["shift_ratio_bekris"],
        gridsize=45,
        mincnt=1,
        bins="log",
    )
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("0.5° block count (log scale)")
    rho = spearman_descriptive(
        blocks["reservoir_1p0C"],
        blocks["shift_ratio_bekris"],
    )
    ax.set_xlabel(r"Near-threshold reservoir, $R_1$ (%)")
    ax.set_ylabel("Bekris-style 0.5σ shift ratio")
    ax.set_title(f"Related descriptors (ρ={rho:.2f})")
    ax.text(0.01, 1.02, "a", transform=ax.transAxes, fontweight="bold")

    # (b) Concordance benchmark.
    ax = axes[0, 1]
    b = benchmark[benchmark["scope"] == "europe"].copy()
    b["label"] = b["metric"].map(
        lambda x: METRICS[x]["label"]
    )
    b = b.sort_values("concordance_pct")
    ax.barh(b["label"], b["concordance_pct"])
    ax.set_xlabel("Higher-sensitivity score has larger +1°C response (%)")
    ax.set_title("Matched-burden directional consistency")
    ax.text(0.01, 1.02, "b", transform=ax.transAxes, fontweight="bold")

    # (c) Q1-Q4 response contrast for selected descriptors.
    ax = axes[1, 0]
    selected = [
        "reservoir_1p0C",
        "shift_ratio_bekris",
        "shift_ratio_pooled_jja",
        "p95_minus_p50_sigma",
    ]
    for metric in selected:
        g = quartiles[
            (quartiles["scope"] == "europe")
            & (quartiles["metric"] == metric)
        ].copy()
        if g.empty:
            continue
        order = ["Q1", "Q2", "Q3", "Q4"]
        g["quartile"] = pd.Categorical(
            g["quartile"], order, ordered=True
        )
        g = g.sort_values("quartile")
        ax.plot(
            np.arange(1, len(g) + 1),
            g["response_contrast_pct_median"],
            marker="o",
            label=METRICS[metric]["label"],
        )
    ax.set_xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
    ax.set_xlabel("Quartile of descriptor contrast")
    ax.set_ylabel("Median +1°C response contrast (%)")
    ax.set_title("Matched response across descriptors")
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.01, 1.02, "c", transform=ax.transAxes, fontweight="bold")

    # (d) Joint quartile matrix.
    ax = axes[1, 1]
    matrix = joint.pivot(
        index="shift_ratio_quartile",
        columns="r1_quartile",
        values="r1_oriented_response_pct_median",
    ).reindex(
        index=["Q1", "Q2", "Q3", "Q4"],
        columns=["Q1", "Q2", "Q3", "Q4"],
    )
    im = ax.imshow(matrix.values, aspect="auto", origin="lower")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Median R1-oriented +1°C response contrast (%)")
    ax.set_xticks(np.arange(4), ["Q1", "Q2", "Q3", "Q4"])
    ax.set_yticks(np.arange(4), ["Q1", "Q2", "Q3", "Q4"])
    ax.set_xlabel(r"Quartile of $\Delta R_1$")
    ax.set_ylabel("Quartile of Δ Bekris shift ratio")
    ax.set_title("Structure at similar shift ratio")
    ax.text(0.01, 1.02, "d", transform=ax.transAxes, fontweight="bold")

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

def main() -> None:
    print("RUNNING tail-metric novelty audit")

    p = argparse.ArgumentParser()
    p.add_argument(
        "--diagnostics",
        default="data/derived/europe_reference_diagnostics_v31_strict_europe.nc",
    )
    p.add_argument(
        "--eobs",
        default="data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc",
    )
    p.add_argument(
        "--natural-earth-cache",
        default="data/boundaries/ne_50m_admin_0_countries.zip",
    )
    p.add_argument(
        "--metrics-cache",
        default="data/derived/tail_metrics_0p5deg_v31.csv",
    )
    p.add_argument(
        "--output-dir",
        default="outputs/tail_metric_comparison",
    )
    p.add_argument("--block-resolution", type=float, default=0.5)
    p.add_argument("--min-native-cells", type=int, default=12)
    p.add_argument("--baseline-tolerance", type=float, default=0.03)
    p.add_argument("--minimum-distance-km", type=float, default=150.0)
    p.add_argument("--chunks-time", type=int, default=365)
    p.add_argument(
        "--recompute-metrics",
        action="store_true",
        help="Ignore existing tail-metric cache and recompute from raw E-OBS.",
    )
    p.add_argument("--dpi", type=int, default=350)
    args = p.parse_args()

    diagnostics_path = Path(args.diagnostics)
    eobs_path = Path(args.eobs)
    ne_path = Path(args.natural_earth_cache)
    cache_path = Path(args.metrics_cache)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not diagnostics_path.exists():
        raise FileNotFoundError(diagnostics_path)

    strict = xr.open_dataset(diagnostics_path)

    blocks = response_blocks(
        strict,
        resolution=float(args.block_resolution),
        min_native_cells=int(args.min_native_cells),
    )

    if cache_path.exists() and not args.recompute_metrics:
        print(f"Reusing cached tail metrics: {cache_path}")
        tails = pd.read_csv(cache_path)
    else:
        if not eobs_path.exists():
            raise FileNotFoundError(eobs_path)
        tails = compute_tail_metrics_cache(
            strict,
            eobs_path,
            resolution=float(args.block_resolution),
            min_native_cells=int(args.min_native_cells),
            chunks_time=int(args.chunks_time),
            cache_path=cache_path,
        )

    blocks = blocks.merge(
        tails,
        on=["lat_block", "lon_block"],
        how="inner",
        validate="one_to_one",
    )

    countries = load_country_boundaries(ne_path)
    blocks = assign_countries(blocks, countries)

    # CRITICAL: matched-pair block indices must refer to this exact ordering.
    # Sort the canonical block table once and preserve that order everywhere.
    blocks = blocks.sort_values(
        ["baseline_ehd", "lat_block", "lon_block"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Save the compact block table used for every comparison.
    blocks.to_csv(
        outdir / "block_tail_metrics.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Block-level correlation matrix.
    # ------------------------------------------------------------------
    corr_cols = [
        "reservoir_1p0C",
        "shift_ratio_bekris",
        "shift_ratio_pooled_jja",
        "p95_minus_p50_degC",
        "p95_minus_p50_sigma",
        "jja_std_degC",
        "anomaly_skewness",
        "total_change_0_to_1C",
        "baseline_ehd",
    ]
    correlations = blocks[corr_cols].corr(method="spearman")
    correlations.to_csv(
        outdir / "block_metric_correlations.csv"
    )

    # ------------------------------------------------------------------
    # Common matched-pair ensemble.
    # ------------------------------------------------------------------
    pairs = build_matched_pairs(
        blocks,
        baseline_tolerance=float(args.baseline_tolerance),
        minimum_distance_km=float(args.minimum_distance_km),
    )

    benchmark_rows = []
    quartile_tables = []
    metric_pair_tables = {}

    for metric, meta in METRICS.items():
        mp = metric_pair_table(
            pairs,
            blocks,
            metric=metric,
            direction=float(meta["direction"]),
        )
        metric_pair_tables[metric] = mp

        for scope in ("europe", "same_ar6", "same_country"):
            benchmark_rows.append(
                benchmark_one_scope(
                    mp,
                    metric=metric,
                    scope=scope,
                )
            )
            q = quartile_summary(
                mp,
                metric=metric,
                scope=scope,
            )
            if not q.empty:
                quartile_tables.append(q)

    benchmark = pd.DataFrame(benchmark_rows)
    quartiles = pd.concat(
        quartile_tables,
        ignore_index=True,
    )

    benchmark.to_csv(
        outdir / "metric_benchmark.csv",
        index=False,
    )
    quartiles.to_csv(
        outdir / "metric_quartiles.csv",
        index=False,
    )

    # Separate summaries by region and country for the two key descriptors.
    subgroup_rows_ar6 = []
    subgroup_rows_country = []

    for metric in ("reservoir_1p0C", "shift_ratio_bekris"):
        mp = metric_pair_tables[metric]

        for region, g in mp[mp["same_ar6"]].groupby(
            "ar6_region",
            observed=True,
        ):
            if not region or len(g) < 100:
                continue
            subgroup_rows_ar6.append(
                {
                    "metric": metric,
                    "ar6_region": region,
                    "n_pairs": int(len(g)),
                    "concordance_pct": 100.0 * float(g["concordant"].mean()),
                    "median_response_contrast_pct": float(
                        g["response_contrast_pct"].median()
                    ),
                }
            )

        for country, g in mp[mp["same_country"]].groupby(
            "country",
            observed=True,
        ):
            if not country or len(g) < 100:
                continue
            subgroup_rows_country.append(
                {
                    "metric": metric,
                    "country": country,
                    "n_pairs": int(len(g)),
                    "concordance_pct": 100.0 * float(g["concordant"].mean()),
                    "median_response_contrast_pct": float(
                        g["response_contrast_pct"].median()
                    ),
                }
            )

    pd.DataFrame(subgroup_rows_ar6).to_csv(
        outdir / "ar6_metric_benchmark.csv",
        index=False,
    )
    pd.DataFrame(subgroup_rows_country).to_csv(
        outdir / "country_metric_benchmark.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Conditional novelty check.
    # ------------------------------------------------------------------
    r1_pairs = metric_pair_tables["reservoir_1p0C"].copy()
    sr_pairs = metric_pair_tables["shift_ratio_bekris"].copy()

    # These tables originate from the same common pair ensemble and preserve
    # row order after finite-value filtering only when both key metrics exist.
    r1 = blocks["reservoir_1p0C"].to_numpy(float)
    sr = blocks["shift_ratio_bekris"].to_numpy(float)
    i = pairs["block_i"].to_numpy(int)
    j = pairs["block_j"].to_numpy(int)
    both = (
        np.isfinite(r1[i])
        & np.isfinite(r1[j])
        & np.isfinite(sr[i])
        & np.isfinite(sr[j])
    )

    common_pairs = pairs.loc[both].copy().reset_index(drop=True)
    delta_r1 = np.abs(r1[i[both]] - r1[j[both]])
    delta_sr = np.abs(sr[i[both]] - sr[j[both]])

    # Rebuild the two oriented common tables so conditioning arrays align.
    r1_common = metric_pair_table(
        common_pairs,
        blocks,
        metric="reservoir_1p0C",
        direction=+1.0,
    )
    sr_common = metric_pair_table(
        common_pairs,
        blocks,
        metric="shift_ratio_bekris",
        direction=+1.0,
    )

    cond_r1 = conditional_quartiles(
        r1_common,
        delta_sr,
        primary_name="reservoir_1p0C",
        conditioning_name="shift_ratio_bekris",
        conditioning_quantile=0.25,
    )
    cond_sr = conditional_quartiles(
        sr_common,
        delta_r1,
        primary_name="shift_ratio_bekris",
        conditioning_name="reservoir_1p0C",
        conditioning_quantile=0.25,
    )
    cond_r1.to_csv(
        outdir / "conditional_r1_given_shift_ratio.csv",
        index=False,
    )
    cond_sr.to_csv(
        outdir / "conditional_shift_ratio_given_r1.csv",
        index=False,
    )

    joint = joint_quartile_matrix(
        common_pairs,
        blocks,
    )
    joint.to_csv(
        outdir / "r1_shift_ratio_joint_quartiles.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Figure.
    # ------------------------------------------------------------------
    figure_base = outdir / "figure_tail_metric_comparison"
    make_figure(
        blocks,
        benchmark,
        quartiles,
        joint,
        output_base=figure_base,
        dpi=int(args.dpi),
    )

    # ------------------------------------------------------------------
    # Text report.
    # ------------------------------------------------------------------
    r1_sr_rho = spearman_descriptive(
        blocks["reservoir_1p0C"],
        blocks["shift_ratio_bekris"],
    )
    r1_pooled_rho = spearman_descriptive(
        blocks["reservoir_1p0C"],
        blocks["shift_ratio_pooled_jja"],
    )

    def bench(metric, scope="europe"):
        z = benchmark[
            (benchmark["metric"] == metric)
            & (benchmark["scope"] == scope)
        ]
        return None if z.empty else z.iloc[0]

    def qrow(metric, q, scope="europe"):
        z = quartiles[
            (quartiles["metric"] == metric)
            & (quartiles["scope"] == scope)
            & (quartiles["quartile"] == q)
        ]
        return None if z.empty else z.iloc[0]

    lines = [
        "Tail-metric novelty audit",
        "=========================",
        f"0.5-degree blocks with tail metrics: {len(blocks)}",
        f"Reference-EHD matched pairs: {len(pairs)}",
        f"Baseline-EHD tolerance: +/-{100*args.baseline_tolerance:.2f}%",
        f"Minimum pair separation: {args.minimum_distance_km:.1f} km",
        "",
        "Bekris-style implementation:",
        (
            "Calendar-day anomalies; distribution shifted by 0.5 sigma; "
            "increase in pre-shift P95 exceedance divided by analytical "
            "Gaussian expected increase."
        ),
        f"Gaussian expected exceedance increase = {GAUSSIAN_EXPECTED_INCREASE:.8f}",
        "",
        "Descriptor relationships at 0.5-degree block scale:",
        f"Spearman rho R1 vs Bekris shift ratio = {r1_sr_rho:.4f}",
        f"Spearman rho R1 vs pooled-JJA shift ratio = {r1_pooled_rho:.4f}",
        "",
        "Matched-burden benchmark (all Europe):",
    ]

    for metric in METRICS:
        b = bench(metric)
        q1 = qrow(metric, "Q1")
        q4 = qrow(metric, "Q4")
        if b is None:
            continue
        line = (
            f"- {METRICS[metric]['label']}: "
            f"concordance={b.concordance_pct:.2f}%"
        )
        if q1 is not None and q4 is not None:
            line += (
                f"; median response contrast Q1={q1.response_contrast_pct_median:.2f}%"
                f", Q4={q4.response_contrast_pct_median:.2f}%"
            )
        lines.append(line)

    if not cond_r1.empty:
        a = cond_r1[cond_r1["quartile"] == "Q1"]
        b = cond_r1[cond_r1["quartile"] == "Q4"]
        if not a.empty and not b.empty:
            a = a.iloc[0]
            b = b.iloc[0]
            lines.extend(
                [
                    "",
                    "Key conditional novelty check:",
                    (
                        "Among the 25% of reference-EHD matched pairs with the "
                        "smallest Bekris shift-ratio contrast, the median +1 C "
                        "response contrast across R1 quartiles changes from "
                        f"{a.response_contrast_pct_median:.2f}% in Q1 to "
                        f"{b.response_contrast_pct_median:.2f}% in Q4."
                    ),
                ]
            )

    if not cond_sr.empty:
        a = cond_sr[cond_sr["quartile"] == "Q1"]
        b = cond_sr[cond_sr["quartile"] == "Q4"]
        if not a.empty and not b.empty:
            a = a.iloc[0]
            b = b.iloc[0]
            lines.append(
                "Conversely, among the 25% of pairs with the smallest R1 "
                "contrast, the Bekris shift-ratio Q1-to-Q4 median response "
                f"contrast changes from {a.response_contrast_pct_median:.2f}% "
                f"to {b.response_contrast_pct_median:.2f}%."
            )

    lines.extend(
        [
            "",
            "Interpretation guardrail:",
            (
                "Do not interpret R1's performance as an independent prediction "
                "test: R1 is structurally linked to the +1 C fixed-threshold "
                "burden response. The manuscript-relevant question is whether "
                "R1 is essentially interchangeable with the established "
                "warm-tail shift ratio, and whether meaningful R1 structure "
                "remains among climates with similar shift ratios."
            ),
        ]
    )

    report = "\n".join(lines)
    (outdir / "TAIL_METRIC_COMPARISON.txt").write_text(report)

    print(report)
    print(f"\nWrote {cache_path}")
    print(f"Wrote {outdir / 'block_metric_correlations.csv'}")
    print(f"Wrote {outdir / 'metric_benchmark.csv'}")
    print(f"Wrote {outdir / 'metric_quartiles.csv'}")
    print(f"Wrote {outdir / 'conditional_r1_given_shift_ratio.csv'}")
    print(f"Wrote {outdir / 'r1_shift_ratio_joint_quartiles.csv'}")
    print(f"Wrote {figure_base.with_suffix('.png')}")
    print(f"Wrote {figure_base.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
