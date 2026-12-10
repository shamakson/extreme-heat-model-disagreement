#!/usr/bin/env python3
"""
06_future_decomposition.py

FUTURE SSP2-4.5 EXTREME-HEAT DECOMPOSITION
==========================================

Paper:
    "Sub-threshold temperature structure explains climate-model spread
     in future extreme-heat burden"

SCIENTIFIC QUESTION
-------------------
How is actual late-century extreme-heat burden assembled from:

    I : intensification of historical exceedances
    R : recruitment from the historical sub-threshold distribution
    D : future distribution change beyond a uniform mean shift

For each model and native-grid land cell:

Historical climate:
    T0

Future climate:
    T1

Fixed historical threshold:
    u = historical local warm-season P95

Local warm-season mean warming:
    Delta_mu = E(T1) - E(T0)

Uniform-translation counterfactual:
    T* = T0 + Delta_mu

Burden:
    B0     = 92 E[(T0 - u)+]
    Bstar  = 92 E[(T0 + Delta_mu - u)+]
    B1     = 92 E[(T1 - u)+]

Actual future change:
    DeltaB = B1 - B0

Decomposition:
    DeltaB = I + R + D

where

    I = 92 Delta_mu P(T0 > u)

    R = Bstar - B0 - I

    D = B1 - Bstar

For positive local warming, R is independently checked against:

    92 E[
        (T0 + Delta_mu - u)
        1_{u-Delta_mu < T0 <= u}
    ]

IMPORTANT
---------
The historical local warm-season calendar months are retained in
the future period. We do NOT redefine the future warm season.

The historical P95 threshold is also retained.

Thus D measures departures of the future warm-season distribution
from a uniform translation of the historical warm-season distribution.

D is a residual, not a single causal mechanism. It can reflect changes
in variance, skewness, higher moments, persistence, sampling/internal
variability, and other distributional changes.

PERIODS
-------
Historical:
    1985-01-01 to 2014-12-31

Future:
    2071-01-01 to 2100-12-31

Scenario:
    SSP2-4.5

INPUTS
------
cmip6_inventory/cmip6_tas_historical_ssp245_inventory.csv

diagnostics/historical/
    *_historical_diagnostics.nc

OUTPUTS
-------
diagnostics/future/
    <source>_<member>_<grid>_ssp245_2071-2100_decomposition.nc

diagnostics/ensemble/
    future_decomposition_QA.csv

USAGE
-----
All models:

    python 06_future_decomposition.py --all

One model:

    python 06_future_decomposition.py --model ACCESS-CM2

One manifest row:

    python 06_future_decomposition.py --index 0

Overwrite existing files:

    python 06_future_decomposition.py --all --overwrite
"""

from __future__ import annotations

import argparse
import gc
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# PATHS
# ============================================================

MANIFEST = Path(
    "cmip6_inventory/"
    "cmip6_tas_historical_ssp245_inventory.csv"
)

HISTORICAL_DIR = Path(
    "diagnostics/historical"
)

FUTURE_DIR = Path(
    "diagnostics/future"
)

ENSEMBLE_DIR = Path(
    "diagnostics/ensemble"
)

FUTURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

ENSEMBLE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

QA_OUTPUT = (
    ENSEMBLE_DIR
    / "future_decomposition_QA.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

HIST_START = "1985-01-01"
HIST_END = "2014-12-31"

FUTURE_START = "2071-01-01"
FUTURE_END = "2100-12-31"

SEASON_DAYS = 92.0

MIN_VALID_FRACTION = 0.99

MAX_B0_ERROR = 1.0e-3

MAX_RECRUITMENT_DIRECT_ERROR = 1.0e-4

MAX_CLOSURE_ERROR = 1.0e-6

NUMERICAL_TOLERANCE = 1.0e-8


# ============================================================
# CLOUD FILESYSTEM
# ============================================================

_GCS = None


def get_gcs():
    """
    Construct one anonymous synchronous Google Cloud filesystem.

    skip_instance_cache avoids reusing a filesystem/session created
    in another Python context.
    """

    global _GCS

    if _GCS is None:

        import gcsfs

        _GCS = gcsfs.GCSFileSystem(
            token="anon",
            access="read_only",
            asynchronous=False,
            skip_instance_cache=True,
        )

    return _GCS


def close_gcs():
    """
    Best-effort explicit closure of the gcsfs aiohttp session.

    This is performed only after all xarray datasets have been closed.
    """

    global _GCS

    if _GCS is None:
        return

    fs = _GCS

    try:

        session = getattr(
            fs,
            "_session",
            None,
        )

        loop = getattr(
            fs,
            "loop",
            None,
        )

        if (
            session is not None
            and
            not getattr(
                session,
                "closed",
                True,
            )
            and
            loop is not None
        ):

            try:

                from fsspec import asyn

                asyn.sync(
                    loop,
                    session.close,
                    timeout=10,
                )

            except Exception as exc:

                print(
                    "Cloud-session cleanup warning "
                    f"(analysis outputs are unaffected): {exc}"
                )

    finally:

        _GCS = None


def open_cmip_zarr(
    zstore,
):

    fs = get_gcs()

    mapper = fs.get_mapper(
        str(
            zstore
        )
    )

    return xr.open_zarr(
        mapper,
        consolidated=True,
        chunks={},
    )


# ============================================================
# GENERAL HELPERS
# ============================================================

def safe_name(
    value,
):

    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(
            value
        ),
    )


def historical_filename(
    row,
):

    return (
        HISTORICAL_DIR
        /
        (
            f"{safe_name(row['source_id'])}_"
            f"{safe_name(row['member_id'])}_"
            f"{safe_name(row['grid_label'])}_"
            "historical_diagnostics.nc"
        )
    )


def future_filename(
    row,
):

    return (
        FUTURE_DIR
        /
        (
            f"{safe_name(row['source_id'])}_"
            f"{safe_name(row['member_id'])}_"
            f"{safe_name(row['grid_label'])}_"
            "ssp245_2071-2100_decomposition.nc"
        )
    )


def get_zstore(
    row,
    candidates,
):

    for column in candidates:

        if (
            column in row.index
            and
            pd.notna(
                row[
                    column
                ]
            )
            and
            str(
                row[
                    column
                ]
            ).strip()
        ):

            return str(
                row[
                    column
                ]
            )

    raise KeyError(
        "None of the expected Zarr columns were found/populated:\n"
        f"  {candidates}\n\n"
        f"Available manifest columns:\n"
        f"  {list(row.index)}"
    )


def to_celsius(
    tas,
):

    units = str(
        tas.attrs.get(
            "units",
            "",
        )
    ).strip().lower()

    if units in {
        "k",
        "kelvin",
        "degree_k",
        "degrees_k",
    }:

        output = (
            tas
            - 273.15
        )

        output.attrs = dict(
            tas.attrs
        )

        output.attrs[
            "units"
        ] = "degC"

        return output

    if (
        units
        in {
            "c",
            "degc",
            "degree_celsius",
            "degrees_celsius",
        }
        or
        "celsius" in units
    ):

        return tas

    raise ValueError(
        "Unrecognized tas units: "
        f"{tas.attrs.get('units')!r}"
    )


def align_field(
    da,
    spatial_dims,
    label,
):

    missing = [
        dim
        for dim in spatial_dims
        if dim not in da.dims
    ]

    extra = [
        dim
        for dim in da.dims
        if dim not in spatial_dims
    ]

    if missing or extra:

        raise ValueError(
            f"{label}: expected dimensions "
            f"{spatial_dims}; got {da.dims}"
        )

    return da.transpose(
        *spatial_dims
    )


def validate_grid(
    tas,
    field,
    spatial_dims,
    label,
):

    for dim in spatial_dims:

        if (
            tas.sizes[
                dim
            ]
            !=
            field.sizes[
                dim
            ]
        ):

            raise ValueError(
                f"{label}: size mismatch on {dim}: "
                f"tas={tas.sizes[dim]}, "
                f"diagnostic={field.sizes[dim]}"
            )

        if (
            dim in tas.coords
            and
            dim in field.coords
        ):

            a = np.asarray(
                tas[
                    dim
                ].values
            )

            b = np.asarray(
                field[
                    dim
                ].values
            )

            if not np.array_equal(
                a,
                b,
            ):

                raise ValueError(
                    f"{label}: coordinate mismatch "
                    f"on dimension {dim}"
                )


def safe_max_abs(
    values,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    finite = np.isfinite(
        values
    )

    if not finite.any():

        return np.nan

    return float(
        np.max(
            np.abs(
                values[
                    finite
                ]
            )
        )
    )


def weighted_quantile(
    values,
    weights,
    q,
):

    values = np.asarray(
        values,
        dtype=float,
    ).ravel()

    weights = np.asarray(
        weights,
        dtype=float,
    ).ravel()

    valid = (
        np.isfinite(
            values
        )
        &
        np.isfinite(
            weights
        )
        &
        (
            weights > 0
        )
    )

    values = values[
        valid
    ]

    weights = weights[
        valid
    ]

    if values.size == 0:

        return np.nan

    order = np.argsort(
        values
    )

    values = values[
        order
    ]

    weights = weights[
        order
    ]

    cumulative = np.cumsum(
        weights
    )

    target = (
        float(
            q
        )
        * cumulative[-1]
    )

    index = np.searchsorted(
        cumulative,
        target,
        side="left",
    )

    index = min(
        index,
        values.size - 1,
    )

    return float(
        values[
            index
        ]
    )


# ============================================================
# LATITUDE / AREA HELPERS
# ============================================================

def get_lon_lat(
    ds,
):

    lat_name = next(
        (
            name
            for name in [
                "lat",
                "latitude",
            ]
            if name in ds
        ),
        None,
    )

    lon_name = next(
        (
            name
            for name in [
                "lon",
                "longitude",
            ]
            if name in ds
        ),
        None,
    )

    if (
        lat_name is None
        or
        lon_name is None
    ):

        raise KeyError(
            "Latitude/longitude coordinates not found."
        )

    return (
        ds[
            lat_name
        ],
        ds[
            lon_name
        ],
    )


def broadcast_latitude(
    ds,
    template,
):

    lat, _ = get_lon_lat(
        ds
    )

    if (
        lat.ndim == 1
        and
        template.ndim == 2
    ):

        if lat.dims[
            0
        ] == template.dims[
            0
        ]:

            latitude = np.repeat(
                np.asarray(
                    lat.values,
                    dtype=float,
                )[
                    :,
                    None
                ],
                template.shape[
                    1
                ],
                axis=1,
            )

            return latitude

        if lat.dims[
            0
        ] == template.dims[
            1
        ]:

            latitude = np.repeat(
                np.asarray(
                    lat.values,
                    dtype=float,
                )[
                    None,
                    :
                ],
                template.shape[
                    0
                ],
                axis=0,
            )

            return latitude

    latitude, _ = xr.broadcast(
        lat,
        template,
    )

    latitude = latitude.transpose(
        *template.dims
    )

    return np.asarray(
        latitude.values,
        dtype=float,
    )


def get_native_weights(
    ds,
    template,
):

    if "land_area" in ds:

        return np.asarray(
            ds[
                "land_area"
            ]
            .transpose(
                *template.dims
            )
            .values,
            dtype=float,
        )

    latitude = broadcast_latitude(
        ds,
        template,
    )

    weights = np.cos(
        np.deg2rad(
            latitude
        )
    )

    if "land_mask" in ds:

        land_mask = np.asarray(
            ds[
                "land_mask"
            ]
            .transpose(
                *template.dims
            )
            .values
        )

        weights = np.where(
            land_mask
            == 1,
            weights,
            np.nan,
        )

    return weights


# ============================================================
# SEASON SAMPLE
# ============================================================

def local_warm_season_sample(
    tas,
    warm_start,
    base_mask,
):
    """
    Select each cell's historical locally warmest three consecutive
    calendar months.

    The same warm_start is used for historical and future periods.
    """

    month = tas[
        "time"
    ].dt.month

    offset = (
        (
            month
            - warm_start
        )
        % 12
    )

    season_mask = (
        offset
        < 3
    )

    expected = season_mask.sum(
        dim="time"
    )

    sample = tas.where(
        season_mask
        &
        base_mask
    )

    valid = sample.count(
        dim="time"
    )

    valid_fraction = (
        valid
        /
        expected.where(
            expected
            > 0
        )
    )

    return (
        sample,
        expected,
        valid,
        valid_fraction,
    )


# ============================================================
# RAW-MOMENT STATISTICS
# ============================================================

def future_distribution_statistics(
    sample,
    n_valid,
):
    """
    Mean, population standard deviation and moment skewness.

    Raw moments allow all statistics to remain reductions of the same
    future sample without requiring temporal quantiles.
    """

    denominator = n_valid.where(
        n_valid
        > 0
    )

    m1 = (
        sample.sum(
            dim="time",
            skipna=True,
        )
        /
        denominator
    )

    m2 = (
        (
            sample
            ** 2
        )
        .sum(
            dim="time",
            skipna=True,
        )
        /
        denominator
    )

    m3 = (
        (
            sample
            ** 3
        )
        .sum(
            dim="time",
            skipna=True,
        )
        /
        denominator
    )

    variance = (
        m2
        -
        m1
        ** 2
    )

    # Protect against tiny negative floating-point values.
    variance = variance.clip(
        min=0.0
    )

    std = np.sqrt(
        variance
    )

    central_m3 = (
        m3
        -
        3.0
        * m1
        * m2
        +
        2.0
        * m1
        ** 3
    )

    skewness = (
        central_m3
        /
        (
            std
            ** 3
        )
    ).where(
        std
        > 0
    )

    return (
        m1,
        std,
        skewness,
    )


# ============================================================
# ONE MODEL
# ============================================================

def process_model(
    row,
    overwrite=False,
):

    source = str(
        row[
            "source_id"
        ]
    )

    output = future_filename(
        row
    )

    if (
        output.exists()
        and
        not overwrite
    ):

        print(
            f"{source}: existing future decomposition found."
        )

        return {
            "source_id":
                source,

            "status":
                "existing",

            "output":
                str(
                    output
                ),
        }

    historical_path = historical_filename(
        row
    )

    if not historical_path.exists():

        raise FileNotFoundError(
            f"Historical diagnostic missing:\n"
            f"  {historical_path}"
        )

    historical_zstore = get_zstore(
        row,
        [
            "historical_zstore",
            "historical_tas_zstore",
        ],
    )

    future_zstore = get_zstore(
        row,
        [
            "ssp245_zstore",
            "ssp245_tas_zstore",
            "future_zstore",
        ],
    )

    print()
    print(
        "=" * 72
    )

    print(
        f"FUTURE DECOMPOSITION: {source}"
    )

    print(
        "=" * 72
    )

    hist_diag = None
    hist_cloud = None
    future_cloud = None

    try:

        # ====================================================
        # LOAD HISTORICAL DIAGNOSTICS
        # ====================================================

        hist_diag = xr.open_dataset(
            historical_path
        )

        required_hist = [
            "p95",
            "B0",
            "p_exceed",
            "R_1",
            "p95_minus_p50",
            "warm_season_start_month",
            "land_mask",
            "n_valid",
            "tas_mean",
            "tas_std",
            "tas_skewness",
        ]

        missing = [
            variable
            for variable in required_hist
            if variable not in hist_diag
        ]

        if missing:

            raise KeyError(
                "Historical diagnostic is missing:\n"
                f"  {missing}"
            )

        # ====================================================
        # OPEN DAILY TAS
        # ====================================================

        hist_cloud = open_cmip_zarr(
            historical_zstore
        )

        future_cloud = open_cmip_zarr(
            future_zstore
        )

        if "tas" not in hist_cloud:

            raise KeyError(
                "Historical Zarr does not contain tas."
            )

        if "tas" not in future_cloud:

            raise KeyError(
                "SSP2-4.5 Zarr does not contain tas."
            )

        hist_tas = (
            hist_cloud[
                "tas"
            ]
            .sel(
                time=slice(
                    HIST_START,
                    HIST_END,
                )
            )
        )

        future_tas = (
            future_cloud[
                "tas"
            ]
            .sel(
                time=slice(
                    FUTURE_START,
                    FUTURE_END,
                )
            )
        )

        if hist_tas.sizes[
            "time"
        ] == 0:

            raise RuntimeError(
                "Historical daily tas period is empty."
            )

        if future_tas.sizes[
            "time"
        ] == 0:

            raise RuntimeError(
                "Future daily tas period is empty."
            )

        hist_tas = to_celsius(
            hist_tas
        )

        future_tas = to_celsius(
            future_tas
        )

        # ====================================================
        # SPATIAL GRID
        # ====================================================

        spatial_dims = [
            dim
            for dim in hist_tas.dims
            if dim != "time"
        ]

        if len(
            spatial_dims
        ) != 2:

            raise ValueError(
                "Expected two horizontal dimensions; "
                f"found {spatial_dims}"
            )

        if [
            dim
            for dim in future_tas.dims
            if dim != "time"
        ] != spatial_dims:

            raise ValueError(
                "Historical and future horizontal dimensions differ."
            )

        # ====================================================
        # ALIGN HISTORICAL DIAGNOSTICS
        # ====================================================

        p95 = align_field(
            hist_diag[
                "p95"
            ],
            spatial_dims,
            "p95",
        )

        B0 = align_field(
            hist_diag[
                "B0"
            ],
            spatial_dims,
            "B0",
        )

        p_exceed = align_field(
            hist_diag[
                "p_exceed"
            ],
            spatial_dims,
            "p_exceed",
        )

        R1 = align_field(
            hist_diag[
                "R_1"
            ],
            spatial_dims,
            "R_1",
        )

        tail_width = align_field(
            hist_diag[
                "p95_minus_p50"
            ],
            spatial_dims,
            "p95_minus_p50",
        )

        warm_start = align_field(
            hist_diag[
                "warm_season_start_month"
            ],
            spatial_dims,
            "warm_season_start_month",
        )

        land_mask = align_field(
            hist_diag[
                "land_mask"
            ],
            spatial_dims,
            "land_mask",
        )

        hist_n_valid_saved = align_field(
            hist_diag[
                "n_valid"
            ],
            spatial_dims,
            "n_valid",
        )

        hist_mean = align_field(
            hist_diag[
                "tas_mean"
            ],
            spatial_dims,
            "tas_mean",
        )

        hist_std = align_field(
            hist_diag[
                "tas_std"
            ],
            spatial_dims,
            "tas_std",
        )

        hist_skew = align_field(
            hist_diag[
                "tas_skewness"
            ],
            spatial_dims,
            "tas_skewness",
        )

        # ====================================================
        # EXACT GRID ALIGNMENT
        # ====================================================

        validate_grid(
            hist_tas,
            p95,
            spatial_dims,
            "historical tas",
        )

        validate_grid(
            future_tas,
            p95,
            spatial_dims,
            "future tas",
        )

        for dim in spatial_dims:

            if (
                dim in hist_tas.coords
                and
                dim in future_tas.coords
                and
                not np.array_equal(
                    np.asarray(
                        hist_tas[
                            dim
                        ].values
                    ),
                    np.asarray(
                        future_tas[
                            dim
                        ].values
                    ),
                )
            ):

                raise ValueError(
                    f"Historical/future coordinate mismatch on {dim}."
                )

        # ====================================================
        # BASE LAND MASK
        # ====================================================

        base_mask = (
            (
                land_mask
                == 1
            )
            &
            np.isfinite(
                p95
            )
            &
            np.isfinite(
                B0
            )
            &
            np.isfinite(
                hist_mean
            )
        )

        # ====================================================
        # LOCAL HISTORICAL WARM-SEASON SAMPLE
        # ====================================================

        (
            hist_sample,
            hist_expected,
            hist_n_valid,
            hist_valid_fraction,
        ) = local_warm_season_sample(
            tas=hist_tas,
            warm_start=warm_start,
            base_mask=base_mask,
        )

        # ====================================================
        # SAME CALENDAR MONTHS IN FUTURE
        # ====================================================

        (
            future_sample,
            future_expected,
            future_n_valid,
            future_valid_fraction,
        ) = local_warm_season_sample(
            tas=future_tas,
            warm_start=warm_start,
            base_mask=base_mask,
        )

        future_good = (
            base_mask
            &
            (
                future_valid_fraction
                >= MIN_VALID_FRACTION
            )
        )

        # ====================================================
        # FUTURE DISTRIBUTION MOMENTS
        # ====================================================

        (
            future_mean_raw,
            future_std_raw,
            future_skew_raw,
        ) = future_distribution_statistics(
            sample=future_sample,
            n_valid=future_n_valid,
        )

        future_mean = future_mean_raw.where(
            future_good
        )

        future_std = future_std_raw.where(
            future_good
        )

        future_skew = future_skew_raw.where(
            future_good
        )

        delta_mu = (
            future_mean
            -
            hist_mean
        ).where(
            future_good
        )

        delta_std = (
            future_std
            -
            hist_std
        ).where(
            future_good
        )

        delta_skew = (
            future_skew
            -
            hist_skew
        ).where(
            future_good
        )

        # ====================================================
        # HISTORICAL B0 — INDEPENDENT RECOMPUTATION FOR QA
        # ====================================================

        hist_denominator = hist_n_valid.where(
            hist_n_valid
            > 0
        )

        B0_calc = (
            SEASON_DAYS
            *
            (
                hist_sample
                -
                p95
            )
            .clip(
                min=0.0
            )
            .sum(
                dim="time",
                skipna=True,
            )
            /
            hist_denominator
        ).where(
            base_mask
        )

        # ====================================================
        # FUTURE ACTUAL BURDEN
        # ====================================================

        future_denominator = future_n_valid.where(
            future_n_valid
            > 0
        )

        B1 = (
            SEASON_DAYS
            *
            (
                future_sample
                -
                p95
            )
            .clip(
                min=0.0
            )
            .sum(
                dim="time",
                skipna=True,
            )
            /
            future_denominator
        ).where(
            future_good
        )

        # ====================================================
        # UNIFORM-TRANSLATION COUNTERFACTUAL
        # ====================================================

        Bstar = (
            SEASON_DAYS
            *
            (
                hist_sample
                +
                delta_mu
                -
                p95
            )
            .clip(
                min=0.0
            )
            .sum(
                dim="time",
                skipna=True,
            )
            /
            hist_denominator
        ).where(
            future_good
        )

        # ====================================================
        # DECOMPOSITION
        # ====================================================

        delta_B = (
            B1
            -
            B0
        ).where(
            future_good
        )

        intensification = (
            SEASON_DAYS
            *
            delta_mu
            *
            p_exceed
        ).where(
            future_good
        )

        recruitment = (
            Bstar
            -
            B0
            -
            intensification
        ).where(
            future_good
        )

        distribution_residual = (
            B1
            -
            Bstar
        ).where(
            future_good
        )

        closure_error = (
            delta_B
            -
            (
                intensification
                +
                recruitment
                +
                distribution_residual
            )
        ).where(
            future_good
        )

        translation_closure_error = (
            (
                Bstar
                -
                B0
            )
            -
            (
                intensification
                +
                recruitment
            )
        ).where(
            future_good
        )

        # ====================================================
        # DIRECT POSITIVE-WARMING RECRUITMENT QA
        # ====================================================

        positive_warming = (
            delta_mu
            > 0
        )

        recruited_source = (
            (
                hist_sample
                >
                (
                    p95
                    -
                    delta_mu
                )
            )
            &
            (
                hist_sample
                <= p95
            )
            &
            positive_warming
        )

        direct_contribution = (
            hist_sample
            +
            delta_mu
            -
            p95
        ).where(
            recruited_source,
            0.0,
        )

        recruitment_direct = (
            SEASON_DAYS
            *
            direct_contribution.sum(
                dim="time",
                skipna=True,
            )
            /
            hist_denominator
        ).where(
            future_good
            &
            positive_warming
        )

        recruitment_direct_error = (
            recruitment
            -
            recruitment_direct
        ).where(
            future_good
            &
            positive_warming
        )

        # ====================================================
        # OUTPUT FIELDS
        # ====================================================

        data_vars = {
            "delta_mu":
                delta_mu,

            "B0":
                B0.where(
                    future_good
                ),

            "B0_recomputed":
                B0_calc.where(
                    future_good
                ),

            "B_star":
                Bstar,

            "B1":
                B1,

            "delta_B":
                delta_B,

            "intensification":
                intensification,

            "recruitment":
                recruitment,

            "distribution_residual":
                distribution_residual,

            "closure_error":
                closure_error,

            "translation_closure_error":
                translation_closure_error,

            "recruitment_direct_positive_warming":
                recruitment_direct,

            "recruitment_direct_error":
                recruitment_direct_error,

            "historical_mean":
                hist_mean.where(
                    future_good
                ),

            "future_mean":
                future_mean,

            "historical_std":
                hist_std.where(
                    future_good
                ),

            "future_std":
                future_std,

            "delta_std":
                delta_std,

            "historical_skewness":
                hist_skew.where(
                    future_good
                ),

            "future_skewness":
                future_skew,

            "delta_skewness":
                delta_skew,

            "p_exceed":
                p_exceed.where(
                    future_good
                ),

            "R_1":
                R1.where(
                    future_good
                ),

            "p95":
                p95.where(
                    future_good
                ),

            "p95_minus_p50":
                tail_width.where(
                    future_good
                ),

            "warm_season_start_month":
                warm_start,

            "land_mask":
                land_mask,

            "historical_n_expected":
                hist_expected.astype(
                    np.int32
                ),

            "historical_n_valid_calc":
                hist_n_valid.astype(
                    np.int32
                ),

            "future_n_expected":
                future_expected.astype(
                    np.int32
                ),

            "future_n_valid":
                future_n_valid.astype(
                    np.int32
                ),

            "future_valid_fraction":
                future_valid_fraction.astype(
                    np.float32
                ),

            "future_analysis_mask":
                future_good.astype(
                    np.int8
                ),

            "negative_warming_mask":
                (
                    future_good
                    &
                    (
                        delta_mu
                        < 0
                    )
                ).astype(
                    np.int8
                ),
        }

        for variable in [
            "land_fraction",
            "cell_area",
            "land_area",
        ]:

            if variable in hist_diag:

                data_vars[
                    variable
                ] = align_field(
                    hist_diag[
                        variable
                    ],
                    spatial_dims,
                    variable,
                )

        out = xr.Dataset(
            data_vars
        )

        # ====================================================
        # ATTRIBUTES
        # ====================================================

        out.attrs.update(
            {
                "source_id":
                    source,

                "member_id":
                    str(
                        row[
                            "member_id"
                        ]
                    ),

                "grid_label":
                    str(
                        row[
                            "grid_label"
                        ]
                    ),

                "scenario":
                    "ssp245",

                "historical_period":
                    (
                        f"{HIST_START} to "
                        f"{HIST_END}"
                    ),

                "future_period":
                    (
                        f"{FUTURE_START} to "
                        f"{FUTURE_END}"
                    ),

                "season_definition":
                    (
                        "historical climatologically warmest "
                        "three consecutive calendar months at "
                        "each native-grid land cell"
                    ),

                "future_season_definition":
                    (
                        "same historical local warm-season "
                        "calendar months retained in future"
                    ),

                "threshold_definition":
                    "fixed historical local warm-season P95",

                "season_days_normalization":
                    float(
                        SEASON_DAYS
                    ),

                "decomposition":
                    (
                        "delta_B = intensification + "
                        "recruitment + distribution_residual"
                    ),

                "intensification_definition":
                    (
                        "92 * delta_mu * historical P(T > u)"
                    ),

                "recruitment_definition":
                    (
                        "B_star - B0 - intensification"
                    ),

                "distribution_residual_definition":
                    (
                        "B1 - B_star"
                    ),

                "distribution_residual_interpretation":
                    (
                        "Collective departure of the future "
                        "warm-season distribution from a uniform "
                        "translation of the historical distribution; "
                        "not interpreted as a single causal mechanism."
                    ),

                "minimum_future_valid_fraction":
                    float(
                        MIN_VALID_FRACTION
                    ),
            }
        )

        # ====================================================
        # COMPUTE
        # ====================================================

        print(
            "  Computing 2071–2100 SSP2-4.5 decomposition..."
        )

        out = out.compute()

        # ====================================================
        # QA
        # ====================================================

        analysis_mask = (
            np.asarray(
                out[
                    "future_analysis_mask"
                ].values
            )
            == 1
        )

        # Historical n_valid match.
        n_valid_error = (
            np.asarray(
                out[
                    "historical_n_valid_calc"
                ].values
            )
            -
            np.asarray(
                hist_n_valid_saved.values
            )
        )

        if analysis_mask.any():

            max_n_valid_error = int(
                np.nanmax(
                    np.abs(
                        n_valid_error[
                            analysis_mask
                        ]
                    )
                )
            )

        else:

            max_n_valid_error = -1

        b0_error = safe_max_abs(
            (
                out[
                    "B0_recomputed"
                ].values
                -
                out[
                    "B0"
                ].values
            )[
                analysis_mask
            ]
        )

        closure_max = safe_max_abs(
            out[
                "closure_error"
            ].values[
                analysis_mask
            ]
        )

        translation_closure_max = safe_max_abs(
            out[
                "translation_closure_error"
            ].values[
                analysis_mask
            ]
        )

        positive_mask = (
            analysis_mask
            &
            (
                np.asarray(
                    out[
                        "delta_mu"
                    ].values
                )
                > 0
            )
        )

        if positive_mask.any():

            direct_error_max = safe_max_abs(
                out[
                    "recruitment_direct_error"
                ].values[
                    positive_mask
                ]
            )

        else:

            direct_error_max = np.nan

        negative_mask = (
            analysis_mask
            &
            (
                np.asarray(
                    out[
                        "delta_mu"
                    ].values
                )
                < 0
            )
        )

        n_analysis = int(
            analysis_mask.sum()
        )

        n_negative = int(
            negative_mask.sum()
        )

        negative_fraction = (
            100.0
            *
            n_negative
            /
            n_analysis
            if n_analysis > 0
            else np.nan
        )

        qa_pass = bool(
            max_n_valid_error == 0
            and
            np.isfinite(
                b0_error
            )
            and
            b0_error
            <= MAX_B0_ERROR
            and
            np.isfinite(
                closure_max
            )
            and
            closure_max
            <= MAX_CLOSURE_ERROR
            and
            np.isfinite(
                translation_closure_max
            )
            and
            translation_closure_max
            <= MAX_CLOSURE_ERROR
            and
            (
                not positive_mask.any()
                or
                (
                    np.isfinite(
                        direct_error_max
                    )
                    and
                    direct_error_max
                    <= MAX_RECRUITMENT_DIRECT_ERROR
                )
            )
        )

        out.attrs[
            "QA_pass"
        ] = int(
            qa_pass
        )

        out.attrs[
            "QA_max_historical_n_valid_difference"
        ] = int(
            max_n_valid_error
        )

        out.attrs[
            "QA_max_B0_recompute_error_degC_day"
        ] = float(
            b0_error
        )

        out.attrs[
            "QA_max_decomposition_closure_error_degC_day"
        ] = float(
            closure_max
        )

        out.attrs[
            "QA_max_translation_closure_error_degC_day"
        ] = float(
            translation_closure_max
        )

        if np.isfinite(
            direct_error_max
        ):

            out.attrs[
                "QA_max_direct_recruitment_error_degC_day"
            ] = float(
                direct_error_max
            )

        out.attrs[
            "QA_negative_warming_cell_fraction_pct"
        ] = float(
            negative_fraction
        )

        print()
        print(
            "  QA"
        )

        print(
            f"    historical n_valid max difference : "
            f"{max_n_valid_error}"
        )

        print(
            f"    B0 recomputation max error         : "
            f"{b0_error:.3e} °C d"
        )

        print(
            f"    decomposition closure max error    : "
            f"{closure_max:.3e} °C d"
        )

        print(
            f"    translation closure max error      : "
            f"{translation_closure_max:.3e} °C d"
        )

        if np.isfinite(
            direct_error_max
        ):

            print(
                f"    direct recruitment max error       : "
                f"{direct_error_max:.3e} °C d"
            )

        print(
            f"    negative-warming land cells        : "
            f"{n_negative}/{n_analysis} "
            f"({negative_fraction:.3f}%)"
        )

        print(
            f"    QA PASS                            : "
            f"{qa_pass}"
        )

        if not qa_pass:

            raise RuntimeError(
                f"{source} failed future-decomposition QA."
            )

        # ====================================================
        # SCIENTIFIC SUMMARY
        # ====================================================

        weights = get_native_weights(
            out,
            out[
                "delta_mu"
            ],
        )

        print()
        print(
            "  Area-weighted native-grid medians"
        )

        for variable in [
            "delta_mu",
            "delta_B",
            "intensification",
            "recruitment",
            "distribution_residual",
        ]:

            median_value = weighted_quantile(
                out[
                    variable
                ].values,
                weights,
                0.50,
            )

            units = (
                "°C"
                if variable
                == "delta_mu"
                else "°C d"
            )

            print(
                f"    {variable:24s}: "
                f"{median_value:.3f} {units}"
            )

        # ====================================================
        # VARIABLE METADATA
        # ====================================================

        burden_variables = [
            "B0",
            "B0_recomputed",
            "B_star",
            "B1",
            "delta_B",
            "intensification",
            "recruitment",
            "distribution_residual",
            "closure_error",
            "translation_closure_error",
            "recruitment_direct_positive_warming",
            "recruitment_direct_error",
        ]

        for variable in burden_variables:

            out[
                variable
            ].attrs[
                "units"
            ] = "degC day"

        for variable in [
            "delta_mu",
            "historical_mean",
            "future_mean",
            "historical_std",
            "future_std",
            "delta_std",
            "p95",
            "p95_minus_p50",
        ]:

            out[
                variable
            ].attrs[
                "units"
            ] = "degC"

        out[
            "delta_B"
        ].attrs[
            "long_name"
        ] = (
            "future change in extreme heat burden "
            "relative to historical climate"
        )

        out[
            "intensification"
        ].attrs[
            "long_name"
        ] = (
            "intensification of historical threshold exceedances"
        )

        out[
            "recruitment"
        ].attrs[
            "long_name"
        ] = (
            "historical sub-threshold recruitment contribution"
        )

        out[
            "distribution_residual"
        ].attrs[
            "long_name"
        ] = (
            "future distribution-change residual beyond uniform warming"
        )

        # ====================================================
        # SAVE
        # ====================================================

        encoding = {}

        for variable in out.data_vars:

            dtype = out[
                variable
            ].dtype

            if np.issubdtype(
                dtype,
                np.floating,
            ):

                encoding[
                    variable
                ] = {
                    "zlib":
                        True,

                    "complevel":
                        4,

                    "dtype":
                        (
                            "float64"
                            if variable
                            in burden_variables
                            else "float32"
                        ),
                }

            else:

                encoding[
                    variable
                ] = {
                    "zlib":
                        True,

                    "complevel":
                        4,
                }

        out.to_netcdf(
            output,
            encoding=encoding,
        )

        out.close()

        print()
        print(
            f"  Saved:\n"
            f"    {output}"
        )

        return {
            "source_id":
                source,

            "status":
                "computed",

            "QA_pass":
                qa_pass,

            "max_n_valid_difference":
                max_n_valid_error,

            "B0_error":
                b0_error,

            "closure_error":
                closure_max,

            "direct_recruitment_error":
                direct_error_max,

            "negative_warming_fraction_pct":
                negative_fraction,

            "output":
                str(
                    output
                ),
        }

    finally:

        for ds in [
            hist_diag,
            hist_cloud,
            future_cloud,
        ]:

            if ds is not None:

                try:

                    ds.close()

                except Exception:

                    pass

        gc.collect()


# ============================================================
# SELECTION
# ============================================================

def select_rows(
    manifest,
    args,
):

    if args.model is not None:

        selected = manifest[
            manifest[
                "source_id"
            ]
            ==
            args.model
        ]

        if selected.empty:

            raise ValueError(
                f"Model {args.model!r} not found."
            )

        return selected

    if args.index is not None:

        if (
            args.index < 0
            or
            args.index
            >= len(
                manifest
            )
        ):

            raise IndexError(
                f"Index must be 0..{len(manifest)-1}"
            )

        return manifest.iloc[
            [
                args.index
            ]
        ]

    if args.all:

        return manifest

    return manifest.iloc[
        [
            0
        ]
    ]


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compute late-century SSP2-4.5 "
            "extreme-heat burden decomposition."
        )
    )

    parser.add_argument(
        "--manifest",
        default=str(
            MANIFEST
        ),
    )

    parser.add_argument(
        "--all",
        action="store_true",
    )

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--index",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    manifest = pd.read_csv(
        args.manifest
    )

    required_columns = [
        "source_id",
        "member_id",
        "grid_label",
    ]

    missing = [
        column
        for column in required_columns
        if column not in manifest.columns
    ]

    if missing:

        raise KeyError(
            "Manifest missing columns:\n"
            f"  {missing}"
        )

    selected = select_rows(
        manifest,
        args,
    )

    print()
    print(
        "=" * 72
    )

    print(
        "SSP2-4.5 FUTURE DECOMPOSITION"
    )

    print(
        "=" * 72
    )

    print(
        f"Models selected: {len(selected)}"
    )

    qa_records = []

    try:

        for _, row in selected.iterrows():

            try:

                record = process_model(
                    row=row,
                    overwrite=args.overwrite,
                )

                qa_records.append(
                    record
                )

            except Exception as exc:

                source = str(
                    row[
                        "source_id"
                    ]
                )

                print()
                print(
                    f"FAILED: {source}"
                )

                print(
                    f"  {type(exc).__name__}: "
                    f"{exc}"
                )

                qa_records.append(
                    {
                        "source_id":
                            source,

                        "status":
                            "failed",

                        "error":
                            (
                                f"{type(exc).__name__}: "
                                f"{exc}"
                            ),
                    }
                )

    finally:

        close_gcs()

    if qa_records:

        pd.DataFrame(
            qa_records
        ).to_csv(
            QA_OUTPUT,
            index=False,
        )

    n_failed = sum(
        record.get(
            "status"
        )
        ==
        "failed"
        for record in qa_records
    )

    print()
    print(
        "=" * 72
    )

    print(
        "FUTURE DECOMPOSITION COMPLETE"
    )

    print(
        "=" * 72
    )

    print(
        f"Selected : {len(selected)}"
    )

    print(
        f"Failed   : {n_failed}"
    )

    print(
        f"QA table : {QA_OUTPUT}"
    )


if __name__ == "__main__":

    main()