#!/usr/bin/env python3
"""
12_metric_robustness_compute.py

FINAL METRIC ROBUSTNESS PACKAGE
===============================

Computes three complementary heat metrics for the same 22-model CMIP6
ensemble used in the primary EHD analysis:

1. P95 exceedance frequency
       F95 = 92 P(T > u95)

2. P95 persistent-heat days
       H95_3 = 92 x fraction of warm-season days belonging to runs of
               >=3 consecutive days with T > u95

3. P99 extreme-heat degree-day burden
       B99 = 92 E[(T-u99)+]

Historical reference and thresholds
-----------------------------------
* 1985--2014
* each model's locally warmest consecutive three calendar months
* fixed historical local P95/P99 thresholds

Future period
-------------
* 2071--2100 SSP2-4.5
* the exact same historical local warm-season months

For P95 frequency and P95 persistent-heat days, the future change is separated
into a uniform-translation response and a residual beyond uniform translation:

    Delta F95 = Shift F95 + D_F95
    Delta H95_3 = Shift H95_3 + D_H95_3

For P99 EHD, the exact primary decomposition is repeated:

    Delta B99 = I99 + R99 + D99

The script also computes +1 degC controlled-warming responses for all three
metrics and, for P95 exceedance frequency, a native-grid empirical shift-
response curve that is aggregated to the same 5-degree common grid used for
cross-model analysis. The companion script 12b_metric_robustness_plot.py uses
these curves to repeat the fully crossed historical-distribution x warming
variance partition for P95 exceedance frequency.

Inputs
------
    diagnostics/ensemble/Fig4_common_grid_predictors.nc
    cmip6_tas_historical_ssp245_inventory.csv

Outputs
-------
    diagnostics/robustness/metric_package/
        metric_global_diagnostics.csv
        metric_regional_diagnostics.csv
        metric_compute_QA.csv
        per_model/<MODEL>_metric_robustness_5deg.nc

Run
---
    python 12_metric_robustness_compute.py
    python 12_metric_robustness_compute.py --resume
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from dask import compute as dask_compute


# =============================================================================
# PATHS
# =============================================================================

COMMON_FILE = Path("diagnostics/ensemble/Fig4_common_grid_predictors.nc")
DEFAULT_INVENTORY = Path("cmip6_tas_historical_ssp245_inventory.csv")
PANGEO_CATALOG_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.csv"

OUTDIR = Path("diagnostics/robustness/metric_package")
PER_MODEL_DIR = OUTDIR / "per_model"
OUTDIR.mkdir(parents=True, exist_ok=True)
PER_MODEL_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_CSV = OUTDIR / "metric_global_diagnostics.csv"
REGIONAL_CSV = OUTDIR / "metric_regional_diagnostics.csv"
QA_CSV = OUTDIR / "metric_compute_QA.csv"


# =============================================================================
# CONFIGURATION
# =============================================================================

HIST_START = "1985-01-01"
HIST_END = "2014-12-31"
FUT_START = "2071-01-01"
FUT_END = "2100-12-31"

HIST_START_YEAR = 1985
HIST_END_YEAR = 2014
FUT_START_YEAR = 2071
FUT_END_YEAR = 2100

EHD_DAYS = 92.0
LAND_FRACTION_THRESHOLD = 50.0
QUANTILE_SPATIAL_CHUNK = 16

# Empirical P95 frequency response curve used for the crossed experiment.
# This deliberately spans a wider range than expected SSP2-4.5 local warming.
SHIFT_GRID = np.round(np.arange(-3.0, 15.0001, 0.1), 3)
SHIFT_ZERO_INDEX = int(np.argmin(np.abs(SHIFT_GRID)))

COMMON_DEG = 5.0
COMMON_NLAT = 36
COMMON_NLON = 72
COMMON_LAT = -87.5 + COMMON_DEG * np.arange(COMMON_NLAT)
COMMON_LON = 2.5 + COMMON_DEG * np.arange(COMMON_NLON)

REGIONS = [
    ("90–60°S", -90.0, -60.0),
    ("60–30°S", -60.0, -30.0),
    ("30°S–0°", -30.0, 0.0),
    ("0–30°N", 0.0, 30.0),
    ("30–60°N", 30.0, 60.0),
    ("60–90°N", 60.0, 90.0001),
]


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Final heat-metric robustness package")
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


# =============================================================================
# BASIC HELPERS
# =============================================================================

def as_bool(value):
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def load_main_models():
    if not COMMON_FILE.exists():
        raise RuntimeError(f"Missing main-analysis file: {COMMON_FILE}")
    with xr.open_dataset(COMMON_FILE) as ds:
        if "model" not in ds.coords:
            raise KeyError(f"model coordinate missing from {COMMON_FILE}")
        return [str(x) for x in ds["model"].values]


def load_inventory(path):
    if not path.exists():
        raise RuntimeError(f"Missing inventory: {path}")
    inv = pd.read_csv(path)
    required = {
        "source_id", "member_id", "grid_label", "institution_id",
        "preferred_member", "has_sftlf", "sftlf_zstore",
        "has_areacella", "areacella_zstore",
    }
    missing = required - set(inv.columns)
    if missing:
        raise RuntimeError(f"Inventory missing columns: {sorted(missing)}")
    inv = inv.copy()
    for c in ["source_id", "member_id", "grid_label", "institution_id"]:
        inv[c] = inv[c].astype(str).str.strip()
    return inv


def preferred_inventory_row(inventory, model):
    rows = inventory.loc[inventory["source_id"] == model].copy()
    if rows.empty:
        return None
    pref = rows.loc[rows["preferred_member"].map(as_bool)]
    return pref.iloc[0] if not pref.empty else rows.iloc[0]


def load_catalog():
    print("\nReading public Pangeo CMIP6 catalogue...")
    cat = pd.read_csv(PANGEO_CATALOG_URL)
    required = {
        "source_id", "experiment_id", "member_id", "table_id",
        "variable_id", "grid_label", "zstore",
    }
    missing = required - set(cat.columns)
    if missing:
        raise RuntimeError(f"Pangeo catalogue missing columns: {sorted(missing)}")
    return cat


def open_zarr_dataset(zstore):
    return xr.open_zarr(
        zstore,
        consolidated=True,
        storage_options={"token": "anon"},
    )


# =============================================================================
# CATALOGUE LOOKUP WITH COVERAGE VALIDATION
# =============================================================================

def candidate_rows(catalog, model, experiment, member, grid_label):
    sub = catalog.loc[
        (catalog["source_id"] == model)
        & (catalog["experiment_id"] == experiment)
        & (catalog["member_id"].astype(str) == member)
        & (catalog["table_id"] == "day")
        & (catalog["variable_id"] == "tas")
        & (catalog["grid_label"].astype(str) == grid_label)
    ].copy()
    if not sub.empty and "version" in sub.columns:
        sub["_version"] = sub["version"].astype(str)
        sub = sub.sort_values("_version", ascending=False)
    return sub


def time_year_bounds(zstore):
    ds = open_zarr_dataset(zstore)
    try:
        if "time" not in ds.coords or ds.sizes.get("time", 0) == 0:
            return None
        first = int(ds["time"].dt.year.isel(time=0).load().item())
        last = int(ds["time"].dt.year.isel(time=-1).load().item())
        return first, last
    finally:
        ds.close()


def find_covering_store(
    catalog, model, experiment, member, grid_label, start_year, end_year
):
    rows = candidate_rows(catalog, model, experiment, member, grid_label)
    for _, row in rows.iterrows():
        store = str(row["zstore"])
        try:
            bounds = time_year_bounds(store)
        except Exception:
            continue
        if bounds is None:
            continue
        first, last = bounds
        if first <= start_year and last >= end_year:
            return store
    return None


# =============================================================================
# UNITS / GRID ALIGNMENT / STATIC FIELDS
# =============================================================================

def to_celsius(da):
    units = str(da.attrs.get("units", "")).lower()
    if units in {"k", "kelvin"} or "kelvin" in units:
        out = da - 273.15
        out.attrs["units"] = "degC"
        return out
    return da


def target_horizontal_field(target):
    return target.isel(time=0, drop=True)


def align_static_field(field, target):
    field = field.squeeze(drop=True)
    target2d = target_horizontal_field(target)

    if set(field.dims) == set(target2d.dims):
        field = field.transpose(*target2d.dims)
    elif (
        len(field.dims) == len(target2d.dims)
        and tuple(field.sizes[d] for d in field.dims)
        == tuple(target2d.sizes[d] for d in target2d.dims)
    ):
        field = field.rename({old: new for old, new in zip(field.dims, target2d.dims)})
    else:
        raise RuntimeError(
            f"Static field cannot be aligned. static={field.dims}, target={target2d.dims}"
        )

    coords = {
        d: target2d[d]
        for d in target2d.dims
        if d in target2d.coords and target2d[d].dims == (d,)
    }
    return field.assign_coords(coords) if coords else field


def approximate_relative_area(target):
    target2d = target_horizontal_field(target)
    if "lat" not in target2d.coords:
        raise RuntimeError("Latitude unavailable for area fallback")
    w = np.cos(np.deg2rad(target2d["lat"]))
    w = xr.where(w > 0, w, 0)
    return w.broadcast_like(target2d)


def load_static_fields(inv_row, target):
    if not as_bool(inv_row["has_sftlf"]):
        raise RuntimeError(f"{inv_row['source_id']} lacks sftlf")

    sft_ds = open_zarr_dataset(str(inv_row["sftlf_zstore"]))
    try:
        sftlf = sft_ds["sftlf"].squeeze(drop=True).load()
    finally:
        sft_ds.close()
    sftlf = align_static_field(sftlf, target)

    area = None
    if as_bool(inv_row["has_areacella"]):
        store = str(inv_row["areacella_zstore"])
        if store and store.lower() not in {"nan", "none"}:
            area_ds = open_zarr_dataset(store)
            try:
                area = area_ds["areacella"].squeeze(drop=True).load()
            finally:
                area_ds.close()
            area = align_static_field(area, target)

    if area is None:
        print("  WARNING: areacella unavailable; using cosine-latitude relative area")
        area = approximate_relative_area(target)

    land = sftlf >= LAND_FRACTION_THRESHOLD
    land_weight = (area * sftlf / 100.0).where(land)
    return sftlf, area, land, land_weight


def lat_lon_2d(target):
    target2d = target_horizontal_field(target)
    if "lat" not in target2d.coords or "lon" not in target2d.coords:
        raise RuntimeError("lat/lon coordinates required")
    lat = target2d["lat"].broadcast_like(target2d)
    lon = target2d["lon"].broadcast_like(target2d)
    return lat, lon


# =============================================================================
# HISTORICAL LOCAL WARM SEASON AND THRESHOLDS
# =============================================================================

def calculate_warm_season_start(historical_tas):
    monthly_sum = historical_tas.groupby("time.month").sum("time", skipna=True)
    monthly_count = historical_tas.groupby("time.month").count("time")
    candidates = []

    for start in range(1, 13):
        months = [start, (start % 12) + 1, ((start + 1) % 12) + 1]
        ssum = monthly_sum.sel(month=months).sum("month", skipna=True)
        scount = monthly_count.sel(month=months).sum("month", skipna=True)
        candidates.append((ssum / scount).expand_dims(season_start=[start]))

    all_seasons = xr.concat(candidates, dim="season_start")
    warm_index = all_seasons.fillna(-np.inf).argmax("season_start")
    return (warm_index + 1).astype(np.int16).compute()


def local_season_mask(tas, season_start):
    month = tas["time"].dt.month
    m1 = season_start
    m2 = (season_start % 12) + 1
    m3 = ((season_start + 1) % 12) + 1
    return (month == m1) | (month == m2) | (month == m3)


def historical_thresholds(seasonal_historical):
    chunks = {"time": -1}
    for dim in seasonal_historical.dims:
        if dim != "time":
            chunks[dim] = min(QUANTILE_SPATIAL_CHUNK, seasonal_historical.sizes[dim])

    q = seasonal_historical.chunk(chunks).quantile(
        [0.95, 0.99], dim="time", skipna=True
    ).compute()
    u95 = q.sel(quantile=0.95, drop=True)
    u99 = q.sel(quantile=0.99, drop=True)
    return u95, u99


# =============================================================================
# METRIC DEFINITIONS
# =============================================================================

def exceedance_days(tas, threshold, season_mask):
    indicator = (tas > threshold).where(season_mask)
    return EHD_DAYS * indicator.mean("time", skipna=True)


def heatwave_membership(exceed_bool):
    """Days belonging to runs of at least three consecutive True days."""
    triple_start = (
        exceed_bool
        & exceed_bool.shift(time=-1, fill_value=False)
        & exceed_bool.shift(time=-2, fill_value=False)
    )
    return (
        triple_start
        | triple_start.shift(time=1, fill_value=False)
        | triple_start.shift(time=2, fill_value=False)
    )


def persistent_heat_days(tas, threshold, season_mask):
    exceed = (tas > threshold) & season_mask
    member = heatwave_membership(exceed)
    return EHD_DAYS * member.where(season_mask).mean("time", skipna=True)


def ehd(tas, threshold):
    return EHD_DAYS * (tas - threshold).clip(min=0).mean("time", skipna=True)


# =============================================================================
# P95 FREQUENCY RESPONSE CURVE
# =============================================================================

def _frequency_curve_numpy(anomaly, shifts):
    """
    anomaly arrives with time as the final axis. For each outer vector, sort once
    and use searchsorted for all shifts. NaNs are replaced with -inf so they never
    count as exceedances.
    """
    arr = np.asarray(anomaly)
    ntime = arr.shape[-1]
    outer_shape = arr.shape[:-1]
    flat = arr.reshape((-1, ntime))

    finite = np.isfinite(flat)
    nvalid = finite.sum(axis=1)
    filled = np.where(finite, flat, -np.inf)
    filled.sort(axis=1)

    out = np.full((flat.shape[0], len(shifts)), np.nan, dtype=np.float32)
    thresholds = -np.asarray(shifts, dtype=np.float64)

    for r in range(flat.shape[0]):
        if nvalid[r] == 0:
            continue
        idx = np.searchsorted(filled[r], thresholds, side="right")
        count = ntime - idx
        out[r] = (EHD_DAYS * count / nvalid[r]).astype(np.float32)

    return out.reshape(outer_shape + (len(shifts),))


def frequency_shift_response_curve(T0, u95):
    anomaly = T0 - u95
    # The season mask is already encoded as NaN in T0 outside the historical season.
    chunks = {"time": -1}
    for d in anomaly.dims:
        if d != "time":
            chunks[d] = min(QUANTILE_SPATIAL_CHUNK, anomaly.sizes[d])
    anomaly = anomaly.chunk(chunks)

    curve = xr.apply_ufunc(
        _frequency_curve_numpy,
        anomaly,
        input_core_dims=[["time"]],
        output_core_dims=[["shift"]],
        kwargs={"shifts": SHIFT_GRID},
        dask="parallelized",
        vectorize=False,
        output_dtypes=[np.float32],
        dask_gufunc_kwargs={
            "output_sizes": {"shift": len(SHIFT_GRID)},
            "allow_rechunk": True,
        },
    )
    curve = curve.assign_coords(shift=SHIFT_GRID)
    baseline = curve.isel(shift=SHIFT_ZERO_INDEX)
    return curve - baseline


# =============================================================================
# SPATIAL SUMMARIES
# =============================================================================

def weighted_mean_2d(field, weight, mask=None):
    if mask is not None:
        field = field.where(mask)
        w = weight.where(mask)
    else:
        w = weight
    dims = tuple(field.dims)
    num = (field * w).sum(dims, skipna=True)
    den = w.where(np.isfinite(field)).sum(dims, skipna=True)
    return num / den


def latitude_2d(field):
    if "lat" not in field.coords:
        raise RuntimeError("Latitude coordinate not found")
    return field["lat"].broadcast_like(field)


def summarize_global_and_regions(fields, weight):
    wanted = list(fields.keys())
    global_ds = xr.Dataset({k: weighted_mean_2d(fields[k], weight) for k in wanted})

    lat = latitude_2d(fields[wanted[0]])
    regional = []
    for idx, (name, lower, upper) in enumerate(REGIONS):
        if idx == len(REGIONS) - 1:
            mask = (lat >= lower) & (lat <= upper)
        else:
            mask = (lat >= lower) & (lat < upper)
        regional.append(
            xr.Dataset({k: weighted_mean_2d(fields[k], weight, mask) for k in wanted})
            .expand_dims(region=[name])
        )

    regional_ds = xr.concat(regional, dim="region")
    cg, cr = dask_compute(global_ds, regional_ds)

    global_result = {k: float(cg[k].values) for k in wanted}
    regional_records = []
    for rv in cr["region"].values:
        rec = {"region": str(rv)}
        for k in wanted:
            rec[k] = float(cr[k].sel(region=rv).values)
        regional_records.append(rec)
    return global_result, regional_records


# =============================================================================
# 5-DEGREE CELL-CENTRE BINNING
# =============================================================================

def common_bin_ids(lat_values, lon_values):
    lat = np.asarray(lat_values, dtype=float).ravel()
    lon = np.mod(np.asarray(lon_values, dtype=float).ravel(), 360.0)

    ilat = np.floor((lat + 90.0) / COMMON_DEG).astype(int)
    ilon = np.floor(lon / COMMON_DEG).astype(int)

    # Protect exact +90 and +360 style boundaries.
    ilat = np.clip(ilat, 0, COMMON_NLAT - 1)
    ilon = np.mod(ilon, COMMON_NLON)
    return ilat * COMMON_NLON + ilon


def bin_2d_to_common(field, weight, lat2d, lon2d):
    f = np.asarray(field, dtype=float).ravel()
    w = np.asarray(weight, dtype=float).ravel()
    lat = np.asarray(lat2d, dtype=float).ravel()
    lon = np.asarray(lon2d, dtype=float).ravel()
    bid = common_bin_ids(lat, lon)

    valid = np.isfinite(f) & np.isfinite(w) & (w > 0) & np.isfinite(lat) & np.isfinite(lon)
    num = np.bincount(bid[valid], weights=f[valid] * w[valid], minlength=COMMON_NLAT * COMMON_NLON)
    den = np.bincount(bid[valid], weights=w[valid], minlength=COMMON_NLAT * COMMON_NLON)
    out = np.full(COMMON_NLAT * COMMON_NLON, np.nan, dtype=np.float32)
    good = den > 0
    out[good] = (num[good] / den[good]).astype(np.float32)
    return out.reshape(COMMON_NLAT, COMMON_NLON)


def bin_curve_to_common(curve, weight, lat2d, lon2d):
    spatial_dims = [d for d in curve.dims if d != "shift"]
    data = np.asarray(curve.transpose("shift", *spatial_dims).values, dtype=np.float32)
    data = data.reshape((data.shape[0], -1))

    w = np.asarray(weight, dtype=float).ravel()
    lat = np.asarray(lat2d, dtype=float).ravel()
    lon = np.asarray(lon2d, dtype=float).ravel()
    bid = common_bin_ids(lat, lon)

    out = np.full((data.shape[0], COMMON_NLAT * COMMON_NLON), np.nan, dtype=np.float32)
    base_valid = np.isfinite(w) & (w > 0) & np.isfinite(lat) & np.isfinite(lon)

    for s in range(data.shape[0]):
        f = data[s]
        valid = base_valid & np.isfinite(f)
        num = np.bincount(bid[valid], weights=f[valid] * w[valid], minlength=COMMON_NLAT * COMMON_NLON)
        den = np.bincount(bid[valid], weights=w[valid], minlength=COMMON_NLAT * COMMON_NLON)
        good = den > 0
        out[s, good] = (num[good] / den[good]).astype(np.float32)

    return out.reshape((data.shape[0], COMMON_NLAT, COMMON_NLON))


def bin_analysis_land_share(area, sftlf, land, lat2d, lon2d):
    area_flat = np.asarray(area, dtype=float).ravel()
    sft_flat = np.asarray(sftlf, dtype=float).ravel()
    land_flat = np.asarray(land, dtype=bool).ravel()
    lat = np.asarray(lat2d, dtype=float).ravel()
    lon = np.asarray(lon2d, dtype=float).ravel()
    bid = common_bin_ids(lat, lon)

    valid = np.isfinite(area_flat) & (area_flat > 0) & np.isfinite(lat) & np.isfinite(lon)
    total = np.bincount(bid[valid], weights=area_flat[valid], minlength=COMMON_NLAT * COMMON_NLON)

    land_weight = area_flat * np.where(np.isfinite(sft_flat), sft_flat, 0.0) / 100.0
    valid_land = valid & land_flat & np.isfinite(sft_flat)
    lsum = np.bincount(
        bid[valid_land], weights=land_weight[valid_land], minlength=COMMON_NLAT * COMMON_NLON
    )

    out = np.full(COMMON_NLAT * COMMON_NLON, np.nan, dtype=np.float32)
    good = total > 0
    out[good] = np.clip(lsum[good] / total[good], 0.0, 1.0).astype(np.float32)
    return out.reshape(COMMON_NLAT, COMMON_NLON)


# =============================================================================
# METRIC CALCULATION FOR ONE MODEL
# =============================================================================

def calculate_fields(hist_tas, fut_tas, land):
    season_start = calculate_warm_season_start(hist_tas)
    hmask = local_season_mask(hist_tas, season_start)
    fmask = local_season_mask(fut_tas, season_start)

    T0 = hist_tas.where(hmask)
    T1 = fut_tas.where(fmask)
    u95, u99 = historical_thresholds(T0)

    mu0 = T0.mean("time", skipna=True)
    mu1 = T1.mean("time", skipna=True)
    delta_mu = mu1 - mu0
    Tstar = T0 + delta_mu

    # P95 exceedance frequency.
    F0 = exceedance_days(T0, u95, hmask)
    Fstar = exceedance_days(Tstar, u95, hmask)
    F1 = exceedance_days(T1, u95, fmask)
    dF95 = F1 - F0
    shiftF95 = Fstar - F0
    DF95 = F1 - Fstar

    # P95 persistent heat days in >=3-day exceedance runs.
    H0 = persistent_heat_days(T0, u95, hmask)
    Hstar = persistent_heat_days(Tstar, u95, hmask)
    H1 = persistent_heat_days(T1, u95, fmask)
    dH95_3 = H1 - H0
    shiftH95_3 = Hstar - H0
    DH95_3 = H1 - Hstar

    # P99 EHD exact decomposition.
    B99_0 = ehd(T0, u99)
    B99_star = ehd(Tstar, u99)
    B99_1 = ehd(T1, u99)
    p99 = (T0 > u99).where(hmask).mean("time", skipna=True)
    I99 = EHD_DAYS * delta_mu * p99
    R99 = B99_star - B99_0 - I99
    D99 = B99_1 - B99_star
    dB99 = B99_1 - B99_0

    # Controlled +1 degC historical translations.
    Tplus1 = T0 + 1.0
    Fplus1 = exceedance_days(Tplus1, u95, hmask)
    Hplus1 = persistent_heat_days(Tplus1, u95, hmask)
    B99_plus1 = ehd(Tplus1, u99)
    eq1_dF95 = Fplus1 - F0
    eq1_dH95_3 = Hplus1 - H0
    eq1_I99 = EHD_DAYS * p99
    eq1_dB99 = B99_plus1 - B99_0
    eq1_R99 = eq1_dB99 - eq1_I99

    # Decomposition closures.
    closure_F95 = dF95 - shiftF95 - DF95
    closure_H95_3 = dH95_3 - shiftH95_3 - DH95_3
    closure_B99 = dB99 - I99 - R99 - D99

    fields = {
        "delta_mu": delta_mu,
        "dF95": dF95,
        "shiftF95": shiftF95,
        "DF95": DF95,
        "dH95_3": dH95_3,
        "shiftH95_3": shiftH95_3,
        "DH95_3": DH95_3,
        "dB99": dB99,
        "I99": I99,
        "R99": R99,
        "D99": D99,
        "eq1_dF95": eq1_dF95,
        "eq1_dH95_3": eq1_dH95_3,
        "eq1_dB99": eq1_dB99,
        "eq1_I99": eq1_I99,
        "eq1_R99": eq1_R99,
    }

    fields = {k: v.where(land) for k, v in fields.items()}

    closure = xr.Dataset(
        {
            "F95": np.abs(closure_F95.where(land)).max(skipna=True),
            "H95_3": np.abs(closure_H95_3.where(land)).max(skipna=True),
            "B99": np.abs(closure_B99.where(land)).max(skipna=True),
        }
    ).compute()

    closure_dict = {k: float(closure[k].values) for k in closure.data_vars}
    return T0, u95, fields, closure_dict


# =============================================================================
# PROCESS ONE MODEL
# =============================================================================

def process_model(catalog, inv_row):
    model = str(inv_row["source_id"])
    member = str(inv_row["member_id"])
    grid = str(inv_row["grid_label"])

    print("\n" + "-" * 78)
    print(f"{model} | {member} | {grid}")
    print("-" * 78)

    hstore = find_covering_store(
        catalog, model, "historical", member, grid, HIST_START_YEAR, HIST_END_YEAR
    )
    fstore = find_covering_store(
        catalog, model, "ssp245", member, grid, FUT_START_YEAR, FUT_END_YEAR
    )
    if hstore is None or fstore is None:
        raise RuntimeError(f"Missing required daily tas coverage for {model} {member}")

    hds = open_zarr_dataset(hstore)
    fds = open_zarr_dataset(fstore)

    try:
        ht = to_celsius(hds["tas"].sel(time=slice(HIST_START, HIST_END)))
        ft = to_celsius(fds["tas"].sel(time=slice(FUT_START, FUT_END)))

        print(f"Historical days: {ht.sizes['time']}")
        print(f"Future days:     {ft.sizes['time']}")

        sftlf, area, land, land_weight = load_static_fields(inv_row, ht)
        lat2d, lon2d = lat_lon_2d(ht)

        T0, u95, fields, closures = calculate_fields(ht, ft, land)

        global_result, regional_records = summarize_global_and_regions(fields, land_weight)

        print("  Computing empirical P95 frequency shift-response curve...")
        curve = frequency_shift_response_curve(T0, u95).where(land)
        curve_loaded = curve.compute()

        # The exact actual-warming fields are already contained in fields; load only
        # the small 2-D objects needed for 5-degree crossed analysis.
        small = xr.Dataset(
            {
                "delta_mu": fields["delta_mu"],
                "dF95": fields["dF95"],
                "shiftF95": fields["shiftF95"],
                "DF95": fields["DF95"],
            }
        ).compute()

        lat_np = np.asarray(lat2d.values)
        lon_np = np.asarray(lon2d.values)
        w_np = np.asarray(land_weight.values)
        area_np = np.asarray(area.values)
        sft_np = np.asarray(sftlf.values)
        land_np = np.asarray(land.values)

        curve5 = bin_curve_to_common(curve_loaded, w_np, lat_np, lon_np)
        dmu5 = bin_2d_to_common(small["delta_mu"].values, w_np, lat_np, lon_np)
        dF5 = bin_2d_to_common(small["dF95"].values, w_np, lat_np, lon_np)
        shiftF5 = bin_2d_to_common(small["shiftF95"].values, w_np, lat_np, lon_np)
        DF5 = bin_2d_to_common(small["DF95"].values, w_np, lat_np, lon_np)
        landshare5 = bin_analysis_land_share(area_np, sft_np, land_np, lat_np, lon_np)

        out_nc = PER_MODEL_DIR / f"{model}_metric_robustness_5deg.nc"
        ods = xr.Dataset(
            {
                "freq_shift_response": (
                    ("shift", "lat", "lon"), curve5,
                    {
                        "long_name": "P95 exceedance-frequency response to uniform historical translation",
                        "units": "days per 92-day-equivalent season",
                    },
                ),
                "delta_mu": (("lat", "lon"), dmu5, {"units": "degC"}),
                "dF95": (("lat", "lon"), dF5, {"units": "days per 92-day-equivalent season"}),
                "shiftF95_exact": (("lat", "lon"), shiftF5, {"units": "days per 92-day-equivalent season"}),
                "DF95": (("lat", "lon"), DF5, {"units": "days per 92-day-equivalent season"}),
                "analysis_land_share": (("lat", "lon"), landshare5, {"units": "1"}),
            },
            coords={"shift": SHIFT_GRID, "lat": COMMON_LAT, "lon": COMMON_LON},
            attrs={
                "source_id": model,
                "member_id": member,
                "grid_label": grid,
                "historical_period": "1985-2014",
                "future_period": "2071-2100",
                "scenario": "ssp245",
                "common_grid_method": "native cell-centre 5-degree binning with fractional-land-area weighting",
            },
        )
        ods.to_netcdf(out_nc)

    finally:
        hds.close()
        fds.close()

    metadata = {
        "source_id": model,
        "institution_id": str(inv_row["institution_id"]),
        "member_id": member,
        "grid_label": grid,
    }
    global_result.update(metadata)
    global_result.update(
        {
            "max_abs_closure_F95": closures["F95"],
            "max_abs_closure_H95_3": closures["H95_3"],
            "max_abs_closure_B99": closures["B99"],
        }
    )
    for rec in regional_records:
        rec.update(metadata)

    print(
        f"Delta F95={global_result['dF95']:.3f} d | "
        f"Delta H95_3={global_result['dH95_3']:.3f} d | "
        f"Delta B99={global_result['dB99']:.3f} °C d"
    )
    print(
        f"+1C responses: F95={global_result['eq1_dF95']:.3f} d, "
        f"H95_3={global_result['eq1_dH95_3']:.3f} d, "
        f"B99={global_result['eq1_dB99']:.3f} °C d"
    )
    print(
        "Closures: "
        f"F95={closures['F95']:.3e}, "
        f"H95_3={closures['H95_3']:.3e}, "
        f"B99={closures['B99']:.3e}"
    )

    return global_result, regional_records


# =============================================================================
# CHECKPOINTED DRIVER
# =============================================================================

def run(catalog, inventory, models, resume):
    global_records = []
    regional_records = []
    completed = set()

    if resume and GLOBAL_CSV.exists():
        oldg = pd.read_csv(GLOBAL_CSV)
        oldg = oldg.loc[oldg["source_id"].astype(str).isin(models)].copy()
        global_records = oldg.to_dict(orient="records")
        completed = set(oldg["source_id"].astype(str))
        if REGIONAL_CSV.exists():
            oldr = pd.read_csv(REGIONAL_CSV)
            oldr = oldr.loc[oldr["source_id"].astype(str).isin(models)].copy()
            regional_records = oldr.to_dict(orient="records")
        print(f"\nResume mode: {len(completed)} completed models retained.")

    for model in models:
        if model in completed:
            print(f"Skipping completed {model}")
            continue

        inv_row = preferred_inventory_row(inventory, model)
        if inv_row is None:
            raise RuntimeError(f"No inventory row for {model}")

        g, r = process_model(catalog, inv_row)
        global_records.append(g)
        regional_records.extend(r)

        pd.DataFrame(global_records).to_csv(GLOBAL_CSV, index=False)
        pd.DataFrame(regional_records).to_csv(REGIONAL_CSV, index=False)
        completed.add(model)
        gc.collect()

    return pd.DataFrame(global_records), pd.DataFrame(regional_records)


# =============================================================================
# QA
# =============================================================================

def make_qa(global_df, expected_models):
    missing = sorted(set(expected_models) - set(global_df["source_id"].astype(str)))
    nc_missing = sorted(
        m for m in expected_models
        if not (PER_MODEL_DIR / f"{m}_metric_robustness_5deg.nc").exists()
    )

    qa = pd.DataFrame(
        [
            {
                "expected_models": len(expected_models),
                "completed_models": int(global_df["source_id"].nunique()),
                "missing_models": ";".join(missing),
                "missing_per_model_nc": ";".join(nc_missing),
                "max_abs_closure_F95_days": float(global_df["max_abs_closure_F95"].max()),
                "max_abs_closure_H95_3_days": float(global_df["max_abs_closure_H95_3"].max()),
                "max_abs_closure_B99_Cday": float(global_df["max_abs_closure_B99"].max()),
                "shift_grid_min_C": float(SHIFT_GRID.min()),
                "shift_grid_max_C": float(SHIFT_GRID.max()),
                "shift_grid_step_C": 0.1,
                "minimum_global_land_delta_mu_C": float(global_df["delta_mu"].min()),
                "maximum_global_land_delta_mu_C": float(global_df["delta_mu"].max()),
            }
        ]
    )
    qa.to_csv(QA_CSV, index=False)
    return qa


# =============================================================================
# MAIN
# =============================================================================

def main():
    args = parse_args()

    print("\n" + "=" * 78)
    print("FINAL METRIC ROBUSTNESS PACKAGE — COMPUTE")
    print("=" * 78)
    print("Metrics:")
    print("  1. P95 exceedance frequency")
    print("  2. P95 >=3-day persistent-heat days")
    print("  3. P99 EHD")
    print("Historical reference: 1985--2014")
    print("Future: 2071--2100 SSP2-4.5")
    print("Controlled warming: +1.0 °C")
    print(f"P95 crossed-response shift grid: {SHIFT_GRID.min():.1f} to {SHIFT_GRID.max():.1f} °C")

    models = load_main_models()
    print(f"Main-analysis models: {len(models)}")

    inventory = load_inventory(args.inventory)
    catalog = load_catalog()

    global_df, regional_df = run(catalog, inventory, models, args.resume)
    qa = make_qa(global_df, models)

    print("\nQA")
    print("--")
    print(f"Completed models: {int(qa['completed_models'].iloc[0])}/{len(models)}")
    print(f"Max F95 closure:   {qa['max_abs_closure_F95_days'].iloc[0]:.3e} d")
    print(f"Max H95_3 closure: {qa['max_abs_closure_H95_3_days'].iloc[0]:.3e} d")
    print(f"Max B99 closure:   {qa['max_abs_closure_B99_Cday'].iloc[0]:.3e} °C d")

    print("\nOutputs")
    print("-------")
    print(GLOBAL_CSV)
    print(REGIONAL_CSV)
    print(QA_CSV)
    print(PER_MODEL_DIR)


if __name__ == "__main__":
    main()
