#!/usr/bin/env python3
"""
08_crossed_counterfactual_compute.py

FIGURE 5 COMPUTATION
====================

Historical distributions crossed with projected local mean warming.

SCIENTIFIC DESIGN
-----------------
For historical model i, define the response to a scalar temperature shift d:

    S_i(d) = B_i(d) - B_i(0)

where

    B_i(d) = 92 E[(T0_i + d - u_i)_+].

The final plotting script evaluates these response functions using every
model j's projected local mean warming:

    S_ij = S_i(Delta_mu_j).

This produces a fully crossed model experiment on the common 5-degree
diagnostic grid.

IMPORTANT
---------
Daily temperature is NEVER regridded.

For each historical climate model:
    1. the historical warm-season daily distribution remains on its
       native model grid;
    2. shift responses are calculated on that native grid;
    3. only the derived shift responses are area-weighted into 5-degree
       common-grid bins.

This is consistent with Figures 1-4.

INPUTS
------
diagnostics/future/
    *_ssp245_2071-2100_decomposition.nc

diagnostics/ensemble/
    Fig4_common_grid_predictors.nc

cmip6_inventory/
    cmip6_tas_historical_ssp245_inventory.csv

Pangeo CMIP6 Google Cloud catalog, used only if the local inventory does
not expose a historical zstore column.

OUTPUTS
-------
diagnostics/crossed_counterfactual/per_model/
    {MODEL}_historical_shift_response_5deg.nc

diagnostics/crossed_counterfactual/
    Fig5_historical_shift_response_5deg.nc

USAGE
-----
Test one model:

    python 08_crossed_counterfactual_compute.py --model ACCESS-CM2

Run all models:

    python 08_crossed_counterfactual_compute.py --all

Force recomputation:

    python 08_crossed_counterfactual_compute.py --all --overwrite

Optional controls:

    --shift-step 0.10
    --block-cells 1200
"""

from __future__ import annotations

import argparse
import gc
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

try:
    import gcsfs
except ImportError as exc:
    raise ImportError(
        "\ngcsfs is required.\n"
        "Install with:\n"
        "    mamba install -c conda-forge gcsfs\n"
    ) from exc


# ============================================================
# PATHS
# ============================================================

FUTURE_DIR = Path(
    "diagnostics/future"
)

ENSEMBLE_DIR = Path(
    "diagnostics/ensemble"
)

INVENTORY_FILE = Path(
    "cmip6_inventory/cmip6_tas_historical_ssp245_inventory.csv"
)

COMMON_FILE = (
    ENSEMBLE_DIR
    / "Fig4_common_grid_predictors.nc"
)

OUTPUT_DIR = Path(
    "diagnostics/crossed_counterfactual"
)

PER_MODEL_DIR = (
    OUTPUT_DIR
    / "per_model"
)

MASTER_FILE = (
    OUTPUT_DIR
    / "Fig5_historical_shift_response_5deg.nc"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

PER_MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# CMIP6
# ============================================================

PANGEO_CATALOG_URL = (
    "https://cmip6.storage.googleapis.com/pangeo-cmip6.csv"
)

HISTORICAL_START = "1985-01-01"
HISTORICAL_END = "2014-12-31"

SEASON_EQUIVALENT_DAYS = 92.0


# ============================================================
# VARIABLE CANDIDATES
# ============================================================

P95_CANDIDATES = [
    "p95",
    "P95",
    "historical_p95",
    "threshold_p95",
    "tas_p95",
    "u",
]

WARM_START_CANDIDATES = [
    "warm_season_start_month",
    "warmest_3month_start",
    "warmest_three_month_start",
    "warm_season_start",
    "season_start_month",
    "warm_start_month",
    "warmest_start_month",
]

LAND_WEIGHT_CANDIDATES = [
    "land_area",
    "land_area_weight",
    "cell_land_area",
    "area_land",
]


# ============================================================
# HELPERS
# ============================================================

def build_edges_from_centers(
    centers,
):

    centers = np.asarray(
        centers,
        dtype=float,
    )

    spacing = float(
        np.median(
            np.diff(
                centers
            )
        )
    )

    edges = np.concatenate(
        [
            [
                centers[
                    0
                ]
                -
                spacing
                /
                2.0
            ],

            (
                centers[:-1]
                +
                centers[1:]
            )
            /
            2.0,

            [
                centers[
                    -1
                ]
                +
                spacing
                /
                2.0
            ],
        ]
    )

    return edges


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
            "Could not identify latitude/longitude."
        )

    return (
        ds[
            lat_name
        ],
        ds[
            lon_name
        ],
    )


def broadcast_lat_lon(
    ds,
    template,
):

    lat, lon = get_lon_lat(
        ds
    )

    if (
        lat.ndim == 1
        and
        lon.ndim == 1
        and
        template.ndim == 2
    ):

        lon2d, lat2d = np.meshgrid(
            np.asarray(
                lon.values,
                dtype=float,
            ),
            np.asarray(
                lat.values,
                dtype=float,
            ),
        )

        if template.dims == (
            lon.dims[
                0
            ],
            lat.dims[
                0
            ],
        ):

            lon2d = lon2d.T
            lat2d = lat2d.T

        if (
            lon2d.shape
            !=
            template.shape
        ):

            raise ValueError(
                "Latitude/longitude shape does not match template."
            )

        return (
            lat2d,
            lon2d,
        )

    lat_broadcast, _ = xr.broadcast(
        lat,
        template,
    )

    lon_broadcast, _ = xr.broadcast(
        lon,
        template,
    )

    lat_broadcast = (
        lat_broadcast
        .transpose(
            *template.dims
        )
    )

    lon_broadcast = (
        lon_broadcast
        .transpose(
            *template.dims
        )
    )

    return (
        np.asarray(
            lat_broadcast.values,
            dtype=float,
        ),
        np.asarray(
            lon_broadcast.values,
            dtype=float,
        ),
    )


def find_named_variable(
    ds,
    candidates,
):

    for name in candidates:

        if name in ds:

            return name

    return None


def get_threshold(
    ds,
):

    name = find_named_variable(
        ds,
        P95_CANDIDATES,
    )

    if name is None:

        for candidate in ds.data_vars:

            lower = candidate.lower()

            if (
                "p95"
                in lower
                and
                "minus"
                not in lower
            ):

                name = candidate
                break

    if name is None:

        raise KeyError(
            "Could not identify historical P95 variable.\n"
            f"Available variables:\n{list(ds.data_vars)}"
        )

    return ds[
        name
    ]


def get_warm_start(
    ds,
    spatial_dims,
):

    for name in WARM_START_CANDIDATES:

        if name not in ds:

            continue

        da = ds[
            name
        ]

        if set(
            spatial_dims
        ).issubset(
            da.dims
        ):

            extra = [
                dim
                for dim in da.dims
                if dim not in spatial_dims
            ]

            if not extra:

                return da.transpose(
                    *spatial_dims
                )

    # --------------------------------------------------------
    # Fallback: search for a warm/month variable.
    # --------------------------------------------------------

    for name, da in ds.data_vars.items():

        lower = name.lower()

        if (
            "warm"
            not in lower
            or
            "month"
            not in lower
        ):

            continue

        if not set(
            spatial_dims
        ).issubset(
            da.dims
        ):

            continue

        extra = [
            dim
            for dim in da.dims
            if dim not in spatial_dims
        ]

        if not extra:

            return da.transpose(
                *spatial_dims
            )

        if (
            len(
                extra
            )
            ==
            1
            and
            da.sizes[
                extra[
                    0
                ]
            ]
            ==
            3
        ):

            warnings.warn(
                f"Using first entry of {name} as warm-season "
                "start month."
            )

            return (
                da
                .isel(
                    {
                        extra[
                            0
                        ]:
                            0
                    }
                )
                .transpose(
                    *spatial_dims
                )
            )

    raise KeyError(
        "Could not identify local historical warm-season start month.\n"
        f"Available variables:\n{list(ds.data_vars)}"
    )


def get_land_weights(
    ds,
    template,
):

    for name in LAND_WEIGHT_CANDIDATES:

        if name in ds:

            return (
                ds[
                    name
                ]
                .transpose(
                    *template.dims
                )
            )

    if (
        "areacella"
        in ds
        and
        "sftlf"
        in ds
    ):

        return (
            ds[
                "areacella"
            ]
            *
            ds[
                "sftlf"
            ]
            /
            100.0
        ).transpose(
            *template.dims
        )

    latitude, _ = broadcast_lat_lon(
        ds,
        template,
    )

    weight = np.cos(
        np.deg2rad(
            latitude
        )
    )

    if "future_analysis_mask" in ds:

        mask = np.asarray(
            ds[
                "future_analysis_mask"
            ]
            .transpose(
                *template.dims
            )
            .values
        )

        weight = np.where(
            mask
            ==
            1,
            weight,
            np.nan,
        )

    warnings.warn(
        "Falling back to cosine-latitude weighting."
    )

    return xr.DataArray(
        weight,
        dims=template.dims,
        coords={
            dim:
                template.coords[
                    dim
                ]
            for dim in template.dims
            if dim in template.coords
        },
    )


def infer_member_grid(
    future_file,
    ds,
):

    member = (
        ds.attrs.get(
            "member_id"
        )
        or
        ds.attrs.get(
            "variant_label"
        )
        or
        ds.attrs.get(
            "member"
        )
    )

    grid = (
        ds.attrs.get(
            "grid_label"
        )
        or
        ds.attrs.get(
            "grid"
        )
    )

    if (
        member is not None
        and
        grid is not None
    ):

        return (
            str(
                member
            ),
            str(
                grid
            ),
        )

    match = re.search(
        r"_(r\d+i\d+p\d+f\d+)_([^_]+)_ssp245",
        future_file.name,
    )

    if match is None:

        raise RuntimeError(
            f"Could not infer member/grid from {future_file.name}"
        )

    return (
        match.group(
            1
        ),
        match.group(
            2
        ),
    )


def find_future_file(
    source,
):

    matches = sorted(
        FUTURE_DIR.glob(
            f"{source}_*_ssp245_2071-2100_decomposition.nc"
        )
    )

    if len(
        matches
    ) != 1:

        raise RuntimeError(
            f"{source}: expected one future decomposition file, "
            f"found {len(matches)}."
        )

    return matches[
        0
    ]


# ============================================================
# CATALOG
# ============================================================

_CATALOG_CACHE = None
_INVENTORY_CACHE = None


def load_inventory():

    global _INVENTORY_CACHE

    if _INVENTORY_CACHE is not None:

        return _INVENTORY_CACHE

    if not INVENTORY_FILE.exists():

        _INVENTORY_CACHE = pd.DataFrame()

        return _INVENTORY_CACHE

    _INVENTORY_CACHE = pd.read_csv(
        INVENTORY_FILE
    )

    return _INVENTORY_CACHE


def load_pangeo_catalog():

    global _CATALOG_CACHE

    if _CATALOG_CACHE is None:

        print()
        print(
            "Reading Pangeo CMIP6 catalog..."
        )

        _CATALOG_CACHE = pd.read_csv(
            PANGEO_CATALOG_URL
        )

    return _CATALOG_CACHE


def find_historical_zstore(
    source,
    member,
    grid,
):

    inventory = load_inventory()

    if not inventory.empty:

        subset = inventory[
            inventory[
                "source_id"
            ].astype(
                str
            )
            ==
            source
        ].copy()

        if "member_id" in subset:

            subset = subset[
                subset[
                    "member_id"
                ].astype(
                    str
                )
                ==
                member
            ]

        if "grid_label" in subset:

            subset = subset[
                subset[
                    "grid_label"
                ].astype(
                    str
                )
                ==
                grid
            ]

        zstore_candidates = [
            "historical_zstore",
            "zstore_historical",
            "hist_zstore",
            "historical_store",
        ]

        for column in zstore_candidates:

            if (
                column in subset
                and
                len(
                    subset
                )
                >
                0
            ):

                values = (
                    subset[
                        column
                    ]
                    .dropna()
                    .astype(
                        str
                    )
                )

                if len(
                    values
                ):

                    return values.iloc[
                        0
                    ]

    catalog = load_pangeo_catalog()

    required_columns = [
        "source_id",
        "experiment_id",
        "variable_id",
        "table_id",
        "member_id",
        "grid_label",
        "zstore",
    ]

    missing = [
        column
        for column in required_columns
        if column not in catalog.columns
    ]

    if missing:

        raise KeyError(
            f"Pangeo catalog missing columns: {missing}"
        )

    subset = catalog[
        (
            catalog[
                "source_id"
            ]
            ==
            source
        )
        &
        (
            catalog[
                "experiment_id"
            ]
            ==
            "historical"
        )
        &
        (
            catalog[
                "variable_id"
            ]
            ==
            "tas"
        )
        &
        (
            catalog[
                "table_id"
            ]
            ==
            "day"
        )
        &
        (
            catalog[
                "member_id"
            ]
            ==
            member
        )
        &
        (
            catalog[
                "grid_label"
            ]
            ==
            grid
        )
    ].copy()

    if subset.empty:

        raise RuntimeError(
            f"No historical daily tas zstore found for "
            f"{source} {member} {grid}."
        )

    if "version" in subset.columns:

        subset = subset.sort_values(
            "version"
        )

    return str(
        subset.iloc[
            -1
        ][
            "zstore"
        ]
    )


# ============================================================
# COMMON GRID / SHIFT GRID
# ============================================================

def load_common_configuration(
    shift_step,
):

    if not COMMON_FILE.exists():

        raise RuntimeError(
            f"Missing:\n  {COMMON_FILE}\n"
            "Run Figure 4 first."
        )

    ds = xr.open_dataset(
        COMMON_FILE
    )

    try:

        if "delta_mu" not in ds:

            raise KeyError(
                "delta_mu missing from Figure 4 common-grid file."
            )

        models = [
            str(
                value
            )
            for value in ds[
                "model"
            ].values
        ]

        lat = np.asarray(
            ds[
                "lat"
            ].values,
            dtype=float,
        )

        lon = np.asarray(
            ds[
                "lon"
            ].values,
            dtype=float,
        )

        delta_mu = np.asarray(
            ds[
                "delta_mu"
            ].values,
            dtype=float,
        )

    finally:

        ds.close()

    finite = delta_mu[
        np.isfinite(
            delta_mu
        )
    ]

    if finite.size == 0:

        raise RuntimeError(
            "No finite delta_mu values found."
        )

    actual_min = float(
        np.nanmin(
            finite
        )
    )

    actual_max = float(
        np.nanmax(
            finite
        )
    )

    low_index = min(
        0,
        int(
            math.floor(
                actual_min
                /
                shift_step
            )
        )
        -
        1,
    )

    high_index = max(
        0,
        int(
            math.ceil(
                actual_max
                /
                shift_step
            )
        )
        +
        1,
    )

    shift = (
        np.arange(
            low_index,
            high_index + 1,
            dtype=float,
        )
        *
        shift_step
    )

    # Avoid tiny floating-point representation around zero.
    shift[
        np.isclose(
            shift,
            0.0,
            atol=1.0e-12,
        )
    ] = 0.0

    print()
    print(
        "PROJECTED LOCAL WARMING RANGE"
    )

    print(
        f"  Minimum delta_mu: {actual_min:.3f} °C"
    )

    print(
        f"  Maximum delta_mu: {actual_max:.3f} °C"
    )

    print(
        f"  Response grid   : {shift[0]:.2f} to "
        f"{shift[-1]:.2f} °C in {shift_step:.2f} °C increments"
    )

    return {
        "models":
            models,

        "lat":
            lat,

        "lon":
            lon,

        "lat_edges":
            build_edges_from_centers(
                lat
            ),

        "lon_edges":
            build_edges_from_centers(
                lon
            ),

        "shift":
            shift,

        "delta_mu_min":
            actual_min,

        "delta_mu_max":
            actual_max,
    }


# ============================================================
# TEMPERATURE CONVERSION
# ============================================================

def temperature_offset(
    da,
):

    units = str(
        da.attrs.get(
            "units",
            ""
        )
    ).lower()

    if (
        units
        in {
            "k",
            "kelvin",
            "degrees_k",
            "degree_k",
        }
        or
        "kelvin"
        in units
    ):

        return 273.15

    return 0.0


def standardize_threshold_celsius(
    values,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    finite = values[
        np.isfinite(
            values
        )
    ]

    if (
        finite.size
        and
        np.nanmedian(
            finite
        )
        >
        100.0
    ):

        return (
            values
            -
            273.15
        )

    return values


# ============================================================
# RESPONSE CALCULATION
# ============================================================

def response_from_anomalies(
    anomalies,
    shifts,
):

    """
    Exact empirical burden response for one in-memory block.

    anomalies has shape:
        time x cell

    For each shift:
        92 * [mean(max(x + shift, 0)) - mean(max(x, 0))]

    NaN temperature values are ignored consistently.
    """

    anomalies = np.asarray(
        anomalies,
        dtype=np.float64,
    )

    n_shift = len(
        shifts
    )

    n_cell = anomalies.shape[
        1
    ]

    output = np.full(
        (
            n_shift,
            n_cell,
        ),
        np.nan,
        dtype=np.float64,
    )

    finite = np.isfinite(
        anomalies
    )

    counts = np.sum(
        finite,
        axis=0,
    )

    usable = (
        counts
        >
        0
    )

    if not usable.any():

        return output

    base_sum = np.nansum(
        np.maximum(
            anomalies,
            0.0,
        ),
        axis=0,
    )

    for shift_index, shift in enumerate(
        shifts
    ):

        shifted_sum = np.nansum(
            np.maximum(
                anomalies
                +
                float(
                    shift
                ),
                0.0,
            ),
            axis=0,
        )

        response = np.full(
            n_cell,
            np.nan,
            dtype=np.float64,
        )

        response[
            usable
        ] = (
            SEASON_EQUIVALENT_DAYS
            *
            (
                shifted_sum[
                    usable
                ]
                -
                base_sum[
                    usable
                ]
            )
            /
            counts[
                usable
            ]
        )

        output[
            shift_index
        ] = response

    return output


# ============================================================
# ONE MODEL
# ============================================================

def cache_is_compatible(
    path,
    configuration,
):

    if not path.exists():

        return False

    try:

        ds = xr.open_dataset(
            path
        )

        try:

            compatible = (
                np.array_equal(
                    np.asarray(
                        ds[
                            "lat"
                        ].values,
                        dtype=float,
                    ),
                    configuration[
                        "lat"
                    ],
                )
                and
                np.array_equal(
                    np.asarray(
                        ds[
                            "lon"
                        ].values,
                        dtype=float,
                    ),
                    configuration[
                        "lon"
                    ],
                )
                and
                np.allclose(
                    np.asarray(
                        ds[
                            "shift"
                        ].values,
                        dtype=float,
                    ),
                    configuration[
                        "shift"
                    ],
                    atol=1.0e-10,
                    rtol=0.0,
                )
            )

        finally:

            ds.close()

        return compatible

    except Exception:

        return False


def process_model(
    source,
    configuration,
    block_cells,
    overwrite=False,
):

    output_file = (
        PER_MODEL_DIR
        /
        f"{source}_historical_shift_response_5deg.nc"
    )

    if (
        not overwrite
        and
        cache_is_compatible(
            output_file,
            configuration,
        )
    ):

        print(
            f"Using cached response:\n"
            f"  {output_file}"
        )

        return output_file

    future_file = find_future_file(
        source
    )

    future = xr.open_dataset(
        future_file
    )

    fs = None
    historical = None

    try:

        qa_pass = bool(
            int(
                future.attrs.get(
                    "QA_pass",
                    0,
                )
            )
        )

        if not qa_pass:

            raise RuntimeError(
                f"{source}: future decomposition did not pass QA."
            )

        member, grid = infer_member_grid(
            future_file,
            future,
        )

        threshold_da = get_threshold(
            future
        )

        spatial_dims = threshold_da.dims

        if len(
            spatial_dims
        ) != 2:

            raise ValueError(
                f"{source}: expected 2-D threshold, got "
                f"{threshold_da.dims}"
            )

        threshold_da = threshold_da.transpose(
            *spatial_dims
        )

        warm_start_da = get_warm_start(
            future,
            spatial_dims,
        )

        weights_da = get_land_weights(
            future,
            threshold_da,
        )

        latitude, longitude = broadcast_lat_lon(
            future,
            threshold_da,
        )

        threshold = standardize_threshold_celsius(
            threshold_da.values
        )

        warm_start = np.asarray(
            warm_start_da.values,
            dtype=float,
        )

        land_weight = np.asarray(
            weights_da.values,
            dtype=float,
        )

        if "future_analysis_mask" in future:

            analysis_mask = np.asarray(
                future[
                    "future_analysis_mask"
                ]
                .transpose(
                    *spatial_dims
                )
                .values
            )

            land_weight = np.where(
                analysis_mask
                ==
                1,
                land_weight,
                np.nan,
            )

        zstore = find_historical_zstore(
            source=source,
            member=member,
            grid=grid,
        )

        print()
        print(
            f"{source}"
        )

        print(
            f"  member : {member}"
        )

        print(
            f"  grid   : {grid}"
        )

        print(
            f"  zstore : {zstore}"
        )

        fs = gcsfs.GCSFileSystem(
            token="anon",
            skip_instance_cache=True,
            asynchronous=False,
        )

        store_path = (
            zstore[
                5:
            ]
            if zstore.startswith(
                "gs://"
            )
            else zstore
        )

        mapper = fs.get_mapper(
            store_path
        )

        historical = xr.open_zarr(
            mapper,
            consolidated=True,
        )

        if "tas" not in historical:

            raise KeyError(
                f"{source}: tas missing from historical zarr."
            )

        tas = (
            historical[
                "tas"
            ]
            .sel(
                time=slice(
                    HISTORICAL_START,
                    HISTORICAL_END,
                )
            )
        )

        missing_dims = [
            dim
            for dim in spatial_dims
            if dim not in tas.dims
        ]

        if missing_dims:

            raise ValueError(
                f"{source}: native dimensions do not align.\n"
                f"Threshold dims: {spatial_dims}\n"
                f"tas dims: {tas.dims}"
            )

        tas = tas.transpose(
            "time",
            *spatial_dims
        )

        tas_offset = temperature_offset(
            tas
        )

        tas_stack = tas.stack(
            cell=spatial_dims
        ).transpose(
            "time",
            "cell",
        )

        threshold_flat = (
            xr.DataArray(
                threshold,
                dims=spatial_dims,
            )
            .stack(
                cell=spatial_dims
            )
            .values
        )

        warm_flat = (
            xr.DataArray(
                warm_start,
                dims=spatial_dims,
            )
            .stack(
                cell=spatial_dims
            )
            .values
        )

        weight_flat = (
            xr.DataArray(
                land_weight,
                dims=spatial_dims,
            )
            .stack(
                cell=spatial_dims
            )
            .values
        )

        lat_flat = (
            xr.DataArray(
                latitude,
                dims=spatial_dims,
            )
            .stack(
                cell=spatial_dims
            )
            .values
        )

        lon_flat = (
            xr.DataArray(
                longitude,
                dims=spatial_dims,
            )
            .stack(
                cell=spatial_dims
            )
            .values
        )

        lon_flat = (
            (
                lon_flat
                +
                180.0
            )
            %
            360.0
        ) - 180.0

        warm_int = np.rint(
            warm_flat
        ).astype(
            np.int16
        )

        valid_cell = (
            np.isfinite(
                threshold_flat
            )
            &
            np.isfinite(
                warm_flat
            )
            &
            np.isfinite(
                weight_flat
            )
            &
            (
                weight_flat
                >
                0
            )
            &
            np.isfinite(
                lat_flat
            )
            &
            np.isfinite(
                lon_flat
            )
            &
            (
                warm_int
                >=
                1
            )
            &
            (
                warm_int
                <=
                12
            )
        )

        nlat = len(
            configuration[
                "lat"
            ]
        )

        nlon = len(
            configuration[
                "lon"
            ]
        )

        lat_index = (
            np.searchsorted(
                configuration[
                    "lat_edges"
                ],
                lat_flat,
                side="right",
            )
            -
            1
        )

        lon_index = (
            np.searchsorted(
                configuration[
                    "lon_edges"
                ],
                lon_flat,
                side="right",
            )
            -
            1
        )

        inside = (
            valid_cell
            &
            (
                lat_index
                >=
                0
            )
            &
            (
                lat_index
                <
                nlat
            )
            &
            (
                lon_index
                >=
                0
            )
            &
            (
                lon_index
                <
                nlon
            )
        )

        flat_bin = (
            lat_index
            *
            nlon
            +
            lon_index
        )

        nbin = (
            nlat
            *
            nlon
        )

        nshift = len(
            configuration[
                "shift"
            ]
        )

        weighted_response_sum = np.zeros(
            (
                nshift,
                nbin,
            ),
            dtype=np.float64,
        )

        response_weight_sum = np.zeros(
            (
                nshift,
                nbin,
            ),
            dtype=np.float64,
        )

        native_weight_sum = np.zeros(
            nbin,
            dtype=np.float64,
        )

        months_all = np.asarray(
            tas[
                "time"
            ].dt.month.values,
            dtype=np.int16,
        )

        processed_cells = 0

        for start_month in range(
            1,
            13,
        ):

            month2 = (
                start_month
                %
                12
            ) + 1

            month3 = (
                month2
                %
                12
            ) + 1

            time_index = np.flatnonzero(
                np.isin(
                    months_all,
                    [
                        start_month,
                        month2,
                        month3,
                    ],
                )
            )

            cells = np.flatnonzero(
                inside
                &
                (
                    warm_int
                    ==
                    start_month
                )
            )

            if cells.size == 0:

                continue

            print(
                f"  warm-season start {start_month:02d}: "
                f"{cells.size:,} cells"
            )

            for block_start in range(
                0,
                cells.size,
                block_cells,
            ):

                ids = cells[
                    block_start:
                    block_start
                    +
                    block_cells
                ]

                block = (
                    tas_stack
                    .isel(
                        time=time_index,
                        cell=ids,
                    )
                    .load()
                    .values
                )

                block = np.asarray(
                    block,
                    dtype=np.float64,
                )

                if tas_offset != 0.0:

                    block -= tas_offset

                anomaly = (
                    block
                    -
                    threshold_flat[
                        ids
                    ][
                        None,
                        :
                    ]
                )

                response = response_from_anomalies(
                    anomalies=anomaly,
                    shifts=configuration[
                        "shift"
                    ],
                )

                bins = flat_bin[
                    ids
                ]

                weights = weight_flat[
                    ids
                ]

                native_weight_sum += np.bincount(
                    bins,
                    weights=weights,
                    minlength=nbin,
                )

                for shift_index in range(
                    nshift
                ):

                    values = response[
                        shift_index
                    ]

                    valid_response = (
                        np.isfinite(
                            values
                        )
                        &
                        np.isfinite(
                            weights
                        )
                        &
                        (
                            weights
                            >
                            0
                        )
                    )

                    if not valid_response.any():

                        continue

                    response_bins = bins[
                        valid_response
                    ]

                    response_weights = weights[
                        valid_response
                    ]

                    response_values = values[
                        valid_response
                    ]

                    weighted_response_sum[
                        shift_index
                    ] += np.bincount(
                        response_bins,
                        weights=(
                            response_values
                            *
                            response_weights
                        ),
                        minlength=nbin,
                    )

                    response_weight_sum[
                        shift_index
                    ] += np.bincount(
                        response_bins,
                        weights=response_weights,
                        minlength=nbin,
                    )

                processed_cells += len(
                    ids
                )

                del block
                del anomaly
                del response

                gc.collect()

        response_grid = np.full(
            (
                nshift,
                nbin,
            ),
            np.nan,
            dtype=np.float64,
        )

        np.divide(
            weighted_response_sum,
            response_weight_sum,
            out=response_grid,
            where=(
                response_weight_sum
                >
                0
            ),
        )

        response_grid = response_grid.reshape(
            nshift,
            nlat,
            nlon,
        )

        land_grid = native_weight_sum.reshape(
            nlat,
            nlon,
        )

        zero_index = int(
            np.argmin(
                np.abs(
                    configuration[
                        "shift"
                    ]
                )
            )
        )

        zero_max = float(
            np.nanmax(
                np.abs(
                    response_grid[
                        zero_index
                    ]
                )
            )
        )

        print(
            f"  processed native cells : {processed_cells:,}"
        )

        print(
            f"  max |response at 0°C|  : {zero_max:.3e} °C d"
        )

        output = xr.Dataset(
            {
                "shift_response": (
                    (
                        "shift",
                        "lat",
                        "lon",
                    ),
                    response_grid.astype(
                        np.float32
                    ),
                ),

                "native_land_weight_in_bin": (
                    (
                        "lat",
                        "lon",
                    ),
                    land_grid.astype(
                        np.float64
                    ),
                ),
            },
            coords={
                "shift":
                    configuration[
                        "shift"
                    ],

                "lat":
                    configuration[
                        "lat"
                    ],

                "lon":
                    configuration[
                        "lon"
                    ],
            },
        )

        output[
            "shift_response"
        ].attrs.update(
            {
                "long_name":
                    (
                        "Historical EHD response to uniform "
                        "temperature translation"
                    ),

                "definition":
                    (
                        "92 * [E((T0 + shift - u)_+) "
                        "- E((T0 - u)_+)]"
                    ),

                "units":
                    "degC day",
            }
        )

        output.attrs.update(
            {
                "source_id":
                    source,

                "member_id":
                    member,

                "grid_label":
                    grid,

                "historical_period":
                    "1985-2014",

                "season_definition":
                    (
                        "Model-local climatologically warmest "
                        "three consecutive calendar months"
                    ),

                "threshold":
                    "local historical warm-season P95",

                "common_grid":
                    "5-degree equal-angle",

                "common_grid_method":
                    (
                        "native cell-centre bin assignment followed "
                        "by native fractional-land-area-weighted mean"
                    ),

                "daily_temperature_regridded":
                    "no",

                "shift_min_degC":
                    float(
                        configuration[
                            "shift"
                        ][
                            0
                        ]
                    ),

                "shift_max_degC":
                    float(
                        configuration[
                            "shift"
                        ][
                            -1
                        ]
                    ),

                "n_shift":
                    int(
                        nshift
                    ),
            }
        )

        encoding = {
            "shift_response": {
                "zlib":
                    True,

                "complevel":
                    4,

                "dtype":
                    "float32",
            },

            "native_land_weight_in_bin": {
                "zlib":
                    True,

                "complevel":
                    4,

                "dtype":
                    "float64",
            },
        }

        output.to_netcdf(
            output_file,
            encoding=encoding,
        )

        output.close()

        print(
            f"  saved:\n"
            f"    {output_file}"
        )

        return output_file

    finally:

        try:

            future.close()

        except Exception:

            pass

        try:

            if historical is not None:

                historical.close()

        except Exception:

            pass

        try:

            if fs is not None:

                fs.invalidate_cache()

        except Exception:

            pass

        try:

            if fs is not None:

                fs.close()

        except Exception:

            pass

        gc.collect()


# ============================================================
# MASTER FILE
# ============================================================

def assemble_master(
    configuration,
):

    missing = []

    paths = []

    for source in configuration[
        "models"
    ]:

        path = (
            PER_MODEL_DIR
            /
            f"{source}_historical_shift_response_5deg.nc"
        )

        if not cache_is_compatible(
            path,
            configuration,
        ):

            missing.append(
                source
            )

        else:

            paths.append(
                path
            )

    if missing:

        print()
        print(
            "Master file not assembled yet."
        )

        print(
            "Missing/incompatible model responses:"
        )

        for source in missing:

            print(
                f"  {source}"
            )

        return

    datasets = []

    try:

        for source, path in zip(
            configuration[
                "models"
            ],
            paths,
        ):

            ds = xr.open_dataset(
                path
            )

            ds = ds.expand_dims(
                model=[
                    source
                ]
            )

            datasets.append(
                ds
            )

        master = xr.concat(
            datasets,
            dim="model",
            join="exact",
            combine_attrs="drop_conflicts",
        )

        master.attrs.update(
            {
                "experiment":
                    (
                        "Historical distribution response functions "
                        "for crossed distribution-warming experiment"
                    ),

                "historical_period":
                    "1985-2014",

                "future_warming_source":
                    "SSP2-4.5 2071-2100 minus 1985-2014",

                "n_models":
                    len(
                        configuration[
                            "models"
                        ]
                    ),

                "daily_temperature_regridded":
                    "no",
            }
        )

        encoding = {
            "shift_response": {
                "zlib":
                    True,

                "complevel":
                    4,

                "dtype":
                    "float32",
            },

            "native_land_weight_in_bin": {
                "zlib":
                    True,

                "complevel":
                    4,

                "dtype":
                    "float64",
            },
        }

        master.to_netcdf(
            MASTER_FILE,
            encoding=encoding,
        )

        master.close()

        print()
        print(
            f"Master response file:\n"
            f"  {MASTER_FILE}"
        )

    finally:

        for ds in datasets:

            try:

                ds.close()

            except Exception:

                pass


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--model",
        type=str,
        help="Run one source_id.",
    )

    group.add_argument(
        "--all",
        action="store_true",
        help="Run all Figure 4 models.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--shift-step",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--block-cells",
        type=int,
        default=1200,
    )

    args = parser.parse_args()

    if args.shift_step <= 0:

        raise ValueError(
            "--shift-step must be positive."
        )

    configuration = load_common_configuration(
        shift_step=args.shift_step
    )

    if args.model is not None:

        if args.model not in configuration[
            "models"
        ]:

            raise ValueError(
                f"{args.model} is not in the Figure 4 ensemble."
            )

        selected = [
            args.model
        ]

    else:

        selected = configuration[
            "models"
        ]

    print()
    print(
        "=" * 72
    )

    print(
        "FIGURE 5 — HISTORICAL RESPONSE FUNCTIONS"
    )

    print(
        "=" * 72
    )

    for index, source in enumerate(
        selected,
        start=1,
    ):

        print()
        print(
            f"[{index}/{len(selected)}] {source}"
        )

        process_model(
            source=source,
            configuration=configuration,
            block_cells=args.block_cells,
            overwrite=args.overwrite,
        )

    assemble_master(
        configuration
    )

    print()
    print(
        "=" * 72
    )

    print(
        "COMPUTATION COMPLETE"
    )

    print(
        "=" * 72
    )


if __name__ == "__main__":

    main()