#!/usr/bin/env python3
"""
07_figure4_model_spread.py

MAIN FIGURE 4 — WHY DO CLIMATE MODELS DIVERGE?
===============================================

Paper:
    "Historical temperature-distribution structure shapes
     climate-model spread in future extreme-heat burden"

THIS SCRIPT IS LOCAL ONLY.
It does not access the CMIP6 cloud.

SCIENTIFIC QUESTION
-------------------
Does historical near-threshold temperature structure provide
out-of-sample information about future intermodel spread in
extreme-heat burden beyond:

    1. local mean warming,
    2. historical baseline burden,
    3. conventional historical distribution width?

TARGET
------
At each common-grid land cell:

    y = future EHD change

      = DeltaB
      = B1 - B0

PREDICTOR MODELS
----------------

M1:
    Delta_mu

M2:
    Delta_mu + B0

M3:
    Delta_mu + B0 + (P95 - P50)

M4:
    Delta_mu + B0 + (P95 - P50) + R1

The key diagnostic is:

    added_skill = R2_CV(M4) - R2_CV(M3)

A positive value means historical near-threshold occupancy adds
held-out predictive information beyond warming, baseline burden,
and historical tail width.

CROSS-VALIDATION
----------------
The unit of inference is the climate model.

Grid cells are NEVER pooled as independent regression observations.

At each common-grid location:
    - models are the observations;
    - all four nested models use the same valid climate models;
    - outer CV leaves out an entire model family/group;
    - ridge alpha is selected using nested grouped CV inside the
      outer training sample;
    - predictor standardization occurs inside each training fold;
    - held-out predictions are retained for every climate model.

Out-of-sample R2 is calculated relative to a training-fold mean
prediction:

    R2_CV = 1 - SSE_model / SSE_training_mean_null

MODEL FAMILY / GROUPING
-----------------------
Grouping is selected in this order:

    1. model_family
    2. family_id
    3. model_family_id
    4. institution_id
    5. individual source_id

if the relevant field exists in the CMIP6 inventory.

If institution_id is used, it is explicitly treated as a GROUPING
PROXY, not as a validated genealogy.

PANELS
------
a. Intermodel IQR of future DeltaB.

b. Covariance-consistent contribution of I, R and D to regional
   intermodel variance in DeltaB:

       Cov(I, DeltaB) / Var(DeltaB)
     + Cov(R, DeltaB) / Var(DeltaB)
     + Cov(D, DeltaB) / Var(DeltaB)
     = 1

   These terms are signed and can individually exceed 100%.

c. Area-weighted spatial distribution of cross-validated predictive
   skill for M1-M4.

d. Map of incremental out-of-sample skill:

       R2_CV(M4) - R2_CV(M3)

e. Regional spatial distribution of incremental R1 skill.

f. Truly held-out model predictions:
   simulated versus held-out predicted global-land DeltaB for
   M3 and M4.

INPUTS
------
diagnostics/future/
    *_ssp245_2071-2100_decomposition.nc

cmip6_inventory/
    cmip6_tas_historical_ssp245_inventory.csv

OUTPUTS
-------
figures/main/Fig4_model_spread.png
figures/main/Fig4_model_spread.pdf

diagnostics/ensemble/Fig4_common_grid_predictors.nc
diagnostics/ensemble/Fig4_cv_skill.nc
diagnostics/ensemble/Fig4_covariance_contributions.csv
diagnostics/ensemble/Fig4_regional_skill.csv
diagnostics/ensemble/Fig4_model_predictions.csv
diagnostics/ensemble/Fig4_skill_summary.csv
diagnostics/ensemble/Fig4_model_groups.csv

USAGE
-----
Normal rerender using cached CV:

    python 07_figure4_model_spread.py

Force CV recomputation only if predictors/grouping/CV design changes:

    python 07_figure4_model_spread.py --recompute-cv
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
except ImportError as exc:
    raise ImportError(
        "\nCartopy is required.\n"
        "Install with:\n"
        "    mamba install -c conda-forge cartopy\n"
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

FIGURE_DIR = Path(
    "figures/main"
)

MANIFEST = Path(
    "cmip6_inventory/"
    "cmip6_tas_historical_ssp245_inventory.csv"
)

ENSEMBLE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_PNG = (
    FIGURE_DIR
    / "Fig4_model_spread.png"
)

OUTPUT_PDF = (
    FIGURE_DIR
    / "Fig4_model_spread.pdf"
)

OUTPUT_COMMON = (
    ENSEMBLE_DIR
    / "Fig4_common_grid_predictors.nc"
)

OUTPUT_CV = (
    ENSEMBLE_DIR
    / "Fig4_cv_skill.nc"
)

OUTPUT_COVARIANCE = (
    ENSEMBLE_DIR
    / "Fig4_covariance_contributions.csv"
)

OUTPUT_REGIONAL_SKILL = (
    ENSEMBLE_DIR
    / "Fig4_regional_skill.csv"
)

OUTPUT_MODEL_PREDICTIONS = (
    ENSEMBLE_DIR
    / "Fig4_model_predictions.csv"
)

OUTPUT_SKILL_SUMMARY = (
    ENSEMBLE_DIR
    / "Fig4_skill_summary.csv"
)

OUTPUT_GROUPS = (
    ENSEMBLE_DIR
    / "Fig4_model_groups.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

COMMON_GRID_RESOLUTION = 5.0

MIN_MODEL_FRACTION = 0.50
MIN_MODELS_ABSOLUTE = 8

MIN_CV_GROUPS = 4

RIDGE_ALPHAS = np.asarray(
    [
        0.01,
        0.10,
        1.0,
        10.0,
        100.0,
    ],
    dtype=float,
)

PNG_DPI = 600

FIGURE_WIDTH = 7.20
FIGURE_HEIGHT = 8.15


# ============================================================
# MODEL SPECIFICATIONS
# ============================================================

SPEC_NAMES = [
    "M1",
    "M2",
    "M3",
    "M4",
]

SPEC_FEATURES = {
    "M1": [
        "delta_mu",
    ],

    "M2": [
        "delta_mu",
        "B0",
    ],

    "M3": [
        "delta_mu",
        "B0",
        "p95_minus_p50",
    ],

    "M4": [
        "delta_mu",
        "B0",
        "p95_minus_p50",
        "R_1",
    ],
}


# ============================================================
# COMPONENT COLORS
# ============================================================

INTENSIFICATION_COLOR = "#0072B2"

RECRUITMENT_COLOR = "#D55E00"

DISTRIBUTION_COLOR = "#7E57C2"

M3_COLOR = "0.45"

M4_COLOR = "#D55E00"


# ============================================================
# REGIONS
# ============================================================

REGIONS = [
    {
        "name": "90–60°S",
        "lower": -90.0,
        "upper": -60.0,
    },

    {
        "name": "60–30°S",
        "lower": -60.0,
        "upper": -30.0,
    },

    {
        "name": "30°S–0°",
        "lower": -30.0,
        "upper": 0.0,
    },

    {
        "name": "0–30°N",
        "lower": 0.0,
        "upper": 30.0,
    },

    {
        "name": "30–60°N",
        "lower": 30.0,
        "upper": 60.0,
    },

    {
        "name": "60–90°N",
        "lower": 60.0,
        "upper": 90.0001,
    },
]


# ============================================================
# STYLE
# ============================================================

def set_publication_style():

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",

            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
            ],

            "font.size": 7.1,

            "axes.labelsize": 7.4,
            "axes.labelweight": "bold",

            "axes.titlesize": 8.1,
            "axes.titleweight": "bold",

            "xtick.labelsize": 6.1,
            "ytick.labelsize": 6.1,

            "legend.fontsize": 5.9,

            "axes.linewidth": 0.62,
            "lines.linewidth": 1.0,
            "patch.linewidth": 0.5,

            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,

            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,

            "pdf.fonttype": 42,
            "ps.fonttype": 42,

            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def clean_axis(
    ax,
):

    ax.spines[
        "top"
    ].set_visible(
        False
    )

    ax.spines[
        "right"
    ].set_visible(
        False
    )

    ax.tick_params(
        direction="out"
    )

    ax.grid(
        False
    )


def panel_label(
    ax,
    letter,
    x=-0.075,
    y=1.03,
):

    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=9.8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


# ============================================================
# BASIC STATISTICS
# ============================================================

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
        *
        cumulative[
            -1
        ]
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


def weighted_mean(
    values,
    weights,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    weights = np.asarray(
        weights,
        dtype=float,
    )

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

    if not valid.any():

        return np.nan

    return float(
        np.sum(
            values[
                valid
            ]
            *
            weights[
                valid
            ]
        )
        /
        np.sum(
            weights[
                valid
            ]
        )
    )


def nice_upper(
    value,
    minimum=1.0,
):

    if (
        not np.isfinite(
            value
        )
        or
        value <= 0
    ):

        return minimum

    value = max(
        value,
        minimum,
    )

    magnitude = (
        10.0
        **
        np.floor(
            np.log10(
                value
            )
        )
    )

    normalized = (
        value
        /
        magnitude
    )

    if normalized <= 1:

        nice = 1

    elif normalized <= 2:

        nice = 2

    elif normalized <= 5:

        nice = 5

    else:

        nice = 10

    return float(
        nice
        *
        magnitude
    )


# ============================================================
# COMMON GRID
# ============================================================

def build_target_grid(
    resolution,
):

    nlat = int(
        round(
            180.0
            /
            resolution
        )
    )

    nlon = int(
        round(
            360.0
            /
            resolution
        )
    )

    lat_edges = np.linspace(
        -90.0,
        90.0,
        nlat + 1,
    )

    lon_edges = np.linspace(
        -180.0,
        180.0,
        nlon + 1,
    )

    lat_centers = (
        0.5
        *
        (
            lat_edges[:-1]
            +
            lat_edges[1:]
        )
    )

    lon_centers = (
        0.5
        *
        (
            lon_edges[:-1]
            +
            lon_edges[1:]
        )
    )

    return (
        lat_edges,
        lon_edges,
        lat_centers,
        lon_centers,
    )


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
                "Coordinate shape does not match field."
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


def get_land_weights(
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

    latitude, _ = broadcast_lat_lon(
        ds,
        template,
    )

    weights = np.cos(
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

        weights = np.where(
            mask
            == 1,
            weights,
            np.nan,
        )

    return weights


def aggregate_to_common(
    ds,
    variable,
    lat_edges,
    lon_edges,
):

    da = ds[
        variable
    ]

    template = da

    if "future_analysis_mask" in ds:

        mask = (
            ds[
                "future_analysis_mask"
            ]
            .transpose(
                *da.dims
            )
            ==
            1
        )

        da = da.where(
            mask
        )

    values = np.asarray(
        da.values,
        dtype=float,
    )

    latitude, longitude = broadcast_lat_lon(
        ds,
        template,
    )

    weights = get_land_weights(
        ds,
        template,
    )

    longitude = (
        (
            longitude
            +
            180.0
        )
        %
        360.0
    ) - 180.0

    valid = (
        np.isfinite(
            values
        )
        &
        np.isfinite(
            latitude
        )
        &
        np.isfinite(
            longitude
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

    nlat = (
        len(
            lat_edges
        )
        -
        1
    )

    nlon = (
        len(
            lon_edges
        )
        -
        1
    )

    if not valid.any():

        return (
            np.full(
                (
                    nlat,
                    nlon,
                ),
                np.nan,
            ),

            np.zeros(
                (
                    nlat,
                    nlon,
                ),
                dtype=float,
            ),
        )

    values = values[
        valid
    ]

    latitude = latitude[
        valid
    ]

    longitude = longitude[
        valid
    ]

    weights = weights[
        valid
    ]

    lat_index = (
        np.searchsorted(
            lat_edges,
            latitude,
            side="right",
        )
        -
        1
    )

    lon_index = (
        np.searchsorted(
            lon_edges,
            longitude,
            side="right",
        )
        -
        1
    )

    lat_index = np.clip(
        lat_index,
        0,
        nlat - 1,
    )

    lon_index = np.clip(
        lon_index,
        0,
        nlon - 1,
    )

    flat_index = (
        lat_index
        *
        nlon
        +
        lon_index
    )

    size = (
        nlat
        *
        nlon
    )

    sum_weights = np.bincount(
        flat_index,
        weights=weights,
        minlength=size,
    )

    weighted_sum = np.bincount(
        flat_index,
        weights=(
            values
            *
            weights
        ),
        minlength=size,
    )

    output = np.full(
        size,
        np.nan,
    )

    np.divide(
        weighted_sum,
        sum_weights,
        out=output,
        where=(
            sum_weights
            >
            0
        ),
    )

    return (
        output.reshape(
            nlat,
            nlon,
        ),

        sum_weights.reshape(
            nlat,
            nlon,
        ),
    )


# ============================================================
# LOAD FUTURE ENSEMBLE
# ============================================================

def load_ensemble():

    files = sorted(
        FUTURE_DIR.glob(
            "*_ssp245_2071-2100_decomposition.nc"
        )
    )

    if not files:

        raise RuntimeError(
            "No future decomposition files found."
        )

    (
        lat_edges,
        lon_edges,
        lat_centers,
        lon_centers,
    ) = build_target_grid(
        COMMON_GRID_RESOLUTION
    )

    variables = [
        "delta_B",
        "intensification",
        "recruitment",
        "distribution_residual",
        "delta_mu",
        "B0",
        "R_1",
        "p95_minus_p50",
    ]

    grids = {
        variable: []
        for variable in variables
    }

    land_grids = []

    model_names = []

    seen_models = set()

    print()
    print(
        "=" * 72
    )

    print(
        "BUILDING FIGURE 4 COMMON-GRID ENSEMBLE"
    )

    print(
        "=" * 72
    )

    for path in files:

        ds = xr.open_dataset(
            path
        )

        try:

            qa_pass = bool(
                int(
                    ds.attrs.get(
                        "QA_pass",
                        0,
                    )
                )
            )

            if not qa_pass:

                print(
                    f"Skipping QA-failed file: "
                    f"{path.name}"
                )

                continue

            source = str(
                ds.attrs.get(
                    "source_id",
                    path.stem,
                )
            )

            if source in seen_models:

                raise RuntimeError(
                    f"Duplicate source_id encountered: "
                    f"{source}"
                )

            missing = [
                variable
                for variable in variables
                if variable not in ds
            ]

            if missing:

                raise KeyError(
                    f"{source}: missing variables "
                    f"{missing}"
                )

            print(
                f"  {source}"
            )

            seen_models.add(
                source
            )

            model_names.append(
                source
            )

            reference_land = None

            for variable in variables:

                field, land = aggregate_to_common(
                    ds=ds,
                    variable=variable,
                    lat_edges=lat_edges,
                    lon_edges=lon_edges,
                )

                grids[
                    variable
                ].append(
                    field
                )

                if reference_land is None:

                    reference_land = land

            land_grids.append(
                reference_land
            )

        finally:

            ds.close()

    if len(
        model_names
    ) < 8:

        raise RuntimeError(
            "Too few QA-passing climate models."
        )

    ensemble = {
        "model_names":
            model_names,

        "lat_edges":
            lat_edges,

        "lon_edges":
            lon_edges,

        "lat_centers":
            lat_centers,

        "lon_centers":
            lon_centers,

        "grids":
            {
                variable:
                    np.asarray(
                        grids[
                            variable
                        ],
                        dtype=float,
                    )
                for variable in variables
            },

        "land":
            np.asarray(
                land_grids,
                dtype=float,
            ),
    }

    save_common_predictors(
        ensemble
    )

    return ensemble


def save_common_predictors(
    ensemble,
):

    ds = xr.Dataset(
        {
            variable: (
                (
                    "model",
                    "lat",
                    "lon",
                ),
                ensemble[
                    "grids"
                ][
                    variable
                ].astype(
                    np.float32
                ),
            )
            for variable in ensemble[
                "grids"
            ]
        },
        coords={
            "model":
                ensemble[
                    "model_names"
                ],

            "lat":
                ensemble[
                    "lat_centers"
                ],

            "lon":
                ensemble[
                    "lon_centers"
                ],
        },
    )

    ds[
        "contributing_land_weight"
    ] = (
        (
            "model",
            "lat",
            "lon",
        ),
        ensemble[
            "land"
        ].astype(
            np.float64
        ),
    )

    ds.attrs.update(
        {
            "common_grid_resolution_degrees":
                COMMON_GRID_RESOLUTION,

            "note":
                (
                    "Derived native-grid diagnostics were "
                    "area-weighted into common-grid bins. "
                    "Daily temperature was not regridded."
                ),
        }
    )

    encoding = {}

    for variable in ds.data_vars:

        encoding[
            variable
        ] = {
            "zlib": True,
            "complevel": 4,

            "dtype": (
                "float64"
                if variable
                ==
                "contributing_land_weight"
                else
                "float32"
            ),
        }

    ds.to_netcdf(
        OUTPUT_COMMON,
        encoding=encoding,
    )

    ds.close()


# ============================================================
# MODEL GROUPING
# ============================================================

def assign_model_groups(
    model_names,
):

    model_names = [
        str(
            model
        )
        for model in model_names
    ]

    if not MANIFEST.exists():

        groups = {
            model: model
            for model in model_names
        }

        grouping_source = (
            "source_id "
            "(leave-one-model-out fallback)"
        )

        return (
            groups,
            grouping_source,
        )

    manifest = pd.read_csv(
        MANIFEST
    )

    if "source_id" not in manifest:

        raise KeyError(
            "Inventory does not contain source_id."
        )

    manifest = (
        manifest
        .drop_duplicates(
            subset=[
                "source_id"
            ]
        )
        .set_index(
            "source_id"
        )
    )

    candidate_columns = [
        "model_family",
        "family_id",
        "model_family_id",
        "institution_id",
    ]

    selected_column = None

    for column in candidate_columns:

        if column not in manifest.columns:

            continue

        values = []

        for model in model_names:

            if model not in manifest.index:

                continue

            value = manifest.loc[
                model,
                column,
            ]

            if (
                pd.notna(
                    value
                )
                and
                str(
                    value
                ).strip()
            ):

                values.append(
                    str(
                        value
                    ).strip()
                )

        if len(
            set(
                values
            )
        ) >= MIN_CV_GROUPS:

            selected_column = column

            break

    groups = {}

    if selected_column is None:

        for model in model_names:

            groups[
                model
            ] = model

        grouping_source = (
            "source_id "
            "(leave-one-model-out fallback)"
        )

    else:

        for model in model_names:

            if model in manifest.index:

                value = manifest.loc[
                    model,
                    selected_column,
                ]

            else:

                value = np.nan

            if (
                pd.isna(
                    value
                )
                or
                not str(
                    value
                ).strip()
            ):

                groups[
                    model
                ] = model

            else:

                groups[
                    model
                ] = str(
                    value
                ).strip()

        if selected_column == "institution_id":

            grouping_source = (
                "institution_id "
                "(grouping proxy; not validated genealogy)"
            )

        else:

            grouping_source = selected_column

    group_table = pd.DataFrame(
        {
            "source_id":
                model_names,

            "cv_group":
                [
                    groups[
                        model
                    ]
                    for model in model_names
                ],

            "grouping_source":
                grouping_source,
        }
    )

    group_table.to_csv(
        OUTPUT_GROUPS,
        index=False,
    )

    return (
        groups,
        grouping_source,
    )


# ============================================================
# RIDGE REGRESSION
# ============================================================

def ridge_fit_predict(
    X_train,
    y_train,
    X_test,
    alpha,
):

    X_train = np.asarray(
        X_train,
        dtype=float,
    )

    y_train = np.asarray(
        y_train,
        dtype=float,
    )

    X_test = np.asarray(
        X_test,
        dtype=float,
    )

    n_train, n_features = X_train.shape

    if n_train <= n_features:

        return np.full(
            X_test.shape[
                0
            ],
            np.nan,
        )

    x_mean = np.mean(
        X_train,
        axis=0,
    )

    x_std = np.std(
        X_train,
        axis=0,
        ddof=0,
    )

    x_std = np.where(
        (
            np.isfinite(
                x_std
            )
            &
            (
                x_std
                >
                1.0e-12
            )
        ),
        x_std,
        1.0,
    )

    Xs_train = (
        X_train
        -
        x_mean
    ) / x_std

    Xs_test = (
        X_test
        -
        x_mean
    ) / x_std

    y_mean = float(
        np.mean(
            y_train
        )
    )

    yc = (
        y_train
        -
        y_mean
    )

    penalty = (
        float(
            alpha
        )
        *
        np.eye(
            n_features
        )
    )

    beta = (
        np.linalg.pinv(
            Xs_train.T
            @
            Xs_train
            +
            penalty
        )
        @
        Xs_train.T
        @
        yc
    )

    return (
        y_mean
        +
        Xs_test
        @
        beta
    )


def choose_alpha(
    X,
    y,
    groups,
):

    groups = np.asarray(
        groups
    )

    unique_groups = np.unique(
        groups
    )

    if unique_groups.size < 3:

        return 1.0

    scores = np.full(
        RIDGE_ALPHAS.size,
        np.nan,
    )

    for alpha_index, alpha in enumerate(
        RIDGE_ALPHAS
    ):

        sse = 0.0
        n_test_total = 0

        for held_group in unique_groups:

            test = (
                groups
                ==
                held_group
            )

            train = (
                ~test
            )

            if (
                train.sum()
                <=
                X.shape[
                    1
                ]
            ):

                continue

            prediction = ridge_fit_predict(
                X_train=X[
                    train
                ],
                y_train=y[
                    train
                ],
                X_test=X[
                    test
                ],
                alpha=alpha,
            )

            finite = np.isfinite(
                prediction
            )

            if not finite.any():

                continue

            residual = (
                y[
                    test
                ][
                    finite
                ]
                -
                prediction[
                    finite
                ]
            )

            sse += float(
                np.sum(
                    residual
                    ** 2
                )
            )

            n_test_total += int(
                finite.sum()
            )

        if n_test_total > 0:

            scores[
                alpha_index
            ] = (
                sse
                /
                n_test_total
            )

    if not np.isfinite(
        scores
    ).any():

        return 1.0

    best = int(
        np.nanargmin(
            scores
        )
    )

    return float(
        RIDGE_ALPHAS[
            best
        ]
    )


def grouped_outer_predictions(
    X,
    y,
    groups,
):

    X = np.asarray(
        X,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    groups = np.asarray(
        groups
    )

    unique_groups = np.unique(
        groups
    )

    prediction = np.full(
        y.shape,
        np.nan,
    )

    null_prediction = np.full(
        y.shape,
        np.nan,
    )

    selected_alphas = []

    for held_group in unique_groups:

        test = (
            groups
            ==
            held_group
        )

        train = (
            ~test
        )

        if (
            train.sum()
            <=
            X.shape[
                1
            ]
        ):

            continue

        inner_alpha = choose_alpha(
            X=X[
                train
            ],
            y=y[
                train
            ],
            groups=groups[
                train
            ],
        )

        selected_alphas.append(
            inner_alpha
        )

        prediction[
            test
        ] = ridge_fit_predict(
            X_train=X[
                train
            ],
            y_train=y[
                train
            ],
            X_test=X[
                test
            ],
            alpha=inner_alpha,
        )

        null_prediction[
            test
        ] = float(
            np.mean(
                y[
                    train
                ]
            )
        )

    if selected_alphas:

        alpha_median = float(
            np.median(
                selected_alphas
            )
        )

    else:

        alpha_median = np.nan

    return (
        prediction,
        null_prediction,
        alpha_median,
    )


def cv_r2(
    y,
    prediction,
    null_prediction,
):

    valid = (
        np.isfinite(
            y
        )
        &
        np.isfinite(
            prediction
        )
        &
        np.isfinite(
            null_prediction
        )
    )

    if valid.sum() < 3:

        return np.nan

    model_sse = np.sum(
        (
            y[
                valid
            ]
            -
            prediction[
                valid
            ]
        )
        ** 2
    )

    null_sse = np.sum(
        (
            y[
                valid
            ]
            -
            null_prediction[
                valid
            ]
        )
        ** 2
    )

    if null_sse <= 1.0e-12:

        return np.nan

    return float(
        1.0
        -
        model_sse
        /
        null_sse
    )


# ============================================================
# CELLWISE CV
# ============================================================

def compute_cv(
    ensemble,
    groups,
    grouping_source,
    min_models,
):

    model_names = ensemble[
        "model_names"
    ]

    grids = ensemble[
        "grids"
    ]

    n_models = len(
        model_names
    )

    nlat = len(
        ensemble[
            "lat_centers"
        ]
    )

    nlon = len(
        ensemble[
            "lon_centers"
        ]
    )

    group_array_all = np.asarray(
        [
            groups[
                model
            ]
            for model in model_names
        ]
    )

    r2 = np.full(
        (
            len(
                SPEC_NAMES
            ),
            nlat,
            nlon,
        ),
        np.nan,
        dtype=float,
    )

    alpha_median = np.full(
        (
            len(
                SPEC_NAMES
            ),
            nlat,
            nlon,
        ),
        np.nan,
        dtype=float,
    )

    prediction = np.full(
        (
            len(
                SPEC_NAMES
            ),
            n_models,
            nlat,
            nlon,
        ),
        np.nan,
        dtype=np.float32,
    )

    n_models_cv = np.zeros(
        (
            nlat,
            nlon,
        ),
        dtype=np.int16,
    )

    n_groups_cv = np.zeros(
        (
            nlat,
            nlon,
        ),
        dtype=np.int16,
    )

    all_required = [
        "delta_B",
        "delta_mu",
        "B0",
        "p95_minus_p50",
        "R_1",
    ]

    candidate_cells = 0

    for i in range(
        nlat
    ):

        for j in range(
            nlon
        ):

            valid = np.ones(
                n_models,
                dtype=bool,
            )

            for variable in all_required:

                valid &= np.isfinite(
                    grids[
                        variable
                    ][
                        :,
                        i,
                        j
                    ]
                )

            if valid.sum() < min_models:

                continue

            groups_local = group_array_all[
                valid
            ]

            unique_groups = np.unique(
                groups_local
            )

            if unique_groups.size < MIN_CV_GROUPS:

                continue

            candidate_cells += 1

    print()
    print(
        "CROSS-VALIDATION"
    )

    print(
        f"  Candidate cells: "
        f"{candidate_cells}"
    )

    print(
        f"  Minimum models : "
        f"{min_models}"
    )

    print(
        f"  Minimum groups : "
        f"{MIN_CV_GROUPS}"
    )

    print(
        f"  Grouping       : "
        f"{grouping_source}"
    )

    completed = 0

    for i in range(
        nlat
    ):

        for j in range(
            nlon
        ):

            common_valid = np.ones(
                n_models,
                dtype=bool,
            )

            for variable in all_required:

                common_valid &= np.isfinite(
                    grids[
                        variable
                    ][
                        :,
                        i,
                        j
                    ]
                )

            n_valid = int(
                common_valid.sum()
            )

            if n_valid < min_models:

                continue

            groups_local = group_array_all[
                common_valid
            ]

            unique_groups = np.unique(
                groups_local
            )

            if unique_groups.size < MIN_CV_GROUPS:

                continue

            n_models_cv[
                i,
                j
            ] = n_valid

            n_groups_cv[
                i,
                j
            ] = int(
                unique_groups.size
            )

            y = grids[
                "delta_B"
            ][
                common_valid,
                i,
                j
            ]

            model_indices = np.where(
                common_valid
            )[0]

            for spec_index, spec in enumerate(
                SPEC_NAMES
            ):

                feature_names = SPEC_FEATURES[
                    spec
                ]

                X = np.column_stack(
                    [
                        grids[
                            feature
                        ][
                            common_valid,
                            i,
                            j
                        ]
                        for feature in feature_names
                    ]
                )

                (
                    pred_local,
                    null_local,
                    alpha_local,
                ) = grouped_outer_predictions(
                    X=X,
                    y=y,
                    groups=groups_local,
                )

                r2[
                    spec_index,
                    i,
                    j
                ] = cv_r2(
                    y=y,
                    prediction=pred_local,
                    null_prediction=null_local,
                )

                alpha_median[
                    spec_index,
                    i,
                    j
                ] = alpha_local

                prediction[
                    spec_index,
                    model_indices,
                    i,
                    j
                ] = pred_local.astype(
                    np.float32
                )

            completed += 1

            if (
                completed
                %
                100
                ==
                0
            ):

                print(
                    f"  CV cells completed: "
                    f"{completed}/{candidate_cells}"
                )

    print(
        f"  CV cells completed: "
        f"{completed}/{candidate_cells}"
    )

    cv_ds = xr.Dataset(
        {
            "r2_cv": (
                (
                    "spec",
                    "lat",
                    "lon",
                ),
                r2.astype(
                    np.float32
                ),
            ),

            "prediction": (
                (
                    "spec",
                    "model",
                    "lat",
                    "lon",
                ),
                prediction,
            ),

            "alpha_median": (
                (
                    "spec",
                    "lat",
                    "lon",
                ),
                alpha_median.astype(
                    np.float32
                ),
            ),

            "n_models_cv": (
                (
                    "lat",
                    "lon",
                ),
                n_models_cv,
            ),

            "n_groups_cv": (
                (
                    "lat",
                    "lon",
                ),
                n_groups_cv,
            ),

            "model_group": (
                (
                    "model",
                ),
                np.asarray(
                    [
                        groups[
                            model
                        ]
                        for model in model_names
                    ],
                    dtype=str,
                ),
            ),
        },
        coords={
            "spec":
                SPEC_NAMES,

            "model":
                model_names,

            "lat":
                ensemble[
                    "lat_centers"
                ],

            "lon":
                ensemble[
                    "lon_centers"
                ],
        },
    )

    cv_ds.attrs.update(
        {
            "grouping_source":
                grouping_source,

            "minimum_models":
                int(
                    min_models
                ),

            "minimum_groups":
                int(
                    MIN_CV_GROUPS
                ),

            "ridge_alphas":
                ",".join(
                    str(
                        value
                    )
                    for value in RIDGE_ALPHAS
                ),

            "M1":
                "delta_mu",

            "M2":
                "delta_mu + B0",

            "M3":
                "delta_mu + B0 + p95_minus_p50",

            "M4":
                "delta_mu + B0 + p95_minus_p50 + R_1",

            "r2_definition":
                (
                    "1 - held-out model SSE / "
                    "held-out training-fold-mean null SSE"
                ),
        }
    )

    encoding = {}

    for variable in cv_ds.data_vars:

        if variable == "model_group":

            continue

        encoding[
            variable
        ] = {
            "zlib": True,
            "complevel": 4,
        }

    cv_ds.to_netcdf(
        OUTPUT_CV,
        encoding=encoding,
    )

    cv_ds.close()

    return {
        "r2":
            r2,

        "prediction":
            prediction,

        "alpha":
            alpha_median,

        "n_models_cv":
            n_models_cv,

        "n_groups_cv":
            n_groups_cv,
    }


def load_or_compute_cv(
    ensemble,
    groups,
    grouping_source,
    min_models,
    force=False,
):

    if (
        OUTPUT_CV.exists()
        and
        not force
    ):

        ds = xr.open_dataset(
            OUTPUT_CV
        )

        try:

            cached_models = [
                str(
                    value
                )
                for value in ds[
                    "model"
                ].values
            ]

            cached_specs = [
                str(
                    value
                )
                for value in ds[
                    "spec"
                ].values
            ]

            cached_groups = [
                str(
                    value
                )
                for value in ds[
                    "model_group"
                ].values
            ]

            expected_groups = [
                str(
                    groups[
                        model
                    ]
                )
                for model in ensemble[
                    "model_names"
                ]
            ]

            cache_valid = (
                cached_models
                ==
                ensemble[
                    "model_names"
                ]
                and
                cached_specs
                ==
                SPEC_NAMES
                and
                cached_groups
                ==
                expected_groups
                and
                np.array_equal(
                    np.asarray(
                        ds[
                            "lat"
                        ].values
                    ),
                    np.asarray(
                        ensemble[
                            "lat_centers"
                        ]
                    ),
                )
                and
                np.array_equal(
                    np.asarray(
                        ds[
                            "lon"
                        ].values
                    ),
                    np.asarray(
                        ensemble[
                            "lon_centers"
                        ]
                    ),
                )
            )

            if cache_valid:

                print()
                print(
                    f"Using cached CV results:\n"
                    f"  {OUTPUT_CV}"
                )

                return {
                    "r2":
                        np.asarray(
                            ds[
                                "r2_cv"
                            ].values,
                            dtype=float,
                        ),

                    "prediction":
                        np.asarray(
                            ds[
                                "prediction"
                            ].values,
                            dtype=float,
                        ),

                    "alpha":
                        np.asarray(
                            ds[
                                "alpha_median"
                            ].values,
                            dtype=float,
                        ),

                    "n_models_cv":
                        np.asarray(
                            ds[
                                "n_models_cv"
                            ].values
                        ),

                    "n_groups_cv":
                        np.asarray(
                            ds[
                                "n_groups_cv"
                            ].values
                        ),
                }

            print()
            print(
                "Existing CV cache does not match current "
                "ensemble/grouping. Recomputing."
            )

        finally:

            ds.close()

    return compute_cv(
        ensemble=ensemble,
        groups=groups,
        grouping_source=grouping_source,
        min_models=min_models,
    )


# ============================================================
# REGIONAL COVARIANCE DECOMPOSITION
# ============================================================

def regional_model_means(
    ensemble,
    robust_mask,
):

    grids = ensemble[
        "grids"
    ]

    land = ensemble[
        "land"
    ]

    lat_centers = ensemble[
        "lat_centers"
    ]

    lat2d = np.repeat(
        np.asarray(
            lat_centers
        )[
            :,
            None
        ],
        len(
            ensemble[
                "lon_centers"
            ]
        ),
        axis=1,
    )

    records = []

    for region_index, region in enumerate(
        REGIONS
    ):

        if region_index == (
            len(
                REGIONS
            )
            -
            1
        ):

            region_mask = (
                (
                    lat2d
                    >=
                    region[
                        "lower"
                    ]
                )
                &
                (
                    lat2d
                    <=
                    region[
                        "upper"
                    ]
                )
            )

        else:

            region_mask = (
                (
                    lat2d
                    >=
                    region[
                        "lower"
                    ]
                )
                &
                (
                    lat2d
                    <
                    region[
                        "upper"
                    ]
                )
            )

        for model_index, source in enumerate(
            ensemble[
                "model_names"
            ]
        ):

            common_valid = (
                robust_mask
                &
                region_mask
            )

            for variable in [
                "delta_B",
                "intensification",
                "recruitment",
                "distribution_residual",
            ]:

                common_valid &= np.isfinite(
                    grids[
                        variable
                    ][
                        model_index
                    ]
                )

            weights = np.where(
                common_valid,
                land[
                    model_index
                ],
                np.nan,
            )

            record = {
                "source_id":
                    source,

                "region":
                    region[
                        "name"
                    ],
            }

            for variable in [
                "delta_B",
                "intensification",
                "recruitment",
                "distribution_residual",
            ]:

                record[
                    variable
                ] = weighted_mean(
                    grids[
                        variable
                    ][
                        model_index
                    ],
                    weights,
                )

            records.append(
                record
            )

    return pd.DataFrame(
        records
    )


def covariance_contributions(
    regional_means,
):

    records = []

    for region in [
        item[
            "name"
        ]
        for item in REGIONS
    ]:

        data = regional_means[
            regional_means[
                "region"
            ]
            ==
            region
        ].copy()

        columns = [
            "delta_B",
            "intensification",
            "recruitment",
            "distribution_residual",
        ]

        valid = np.ones(
            len(
                data
            ),
            dtype=bool,
        )

        for column in columns:

            valid &= np.isfinite(
                data[
                    column
                ].to_numpy(
                    dtype=float
                )
            )

        data = data.loc[
            valid
        ]

        y = data[
            "delta_B"
        ].to_numpy(
            dtype=float
        )

        if len(
            y
        ) < 4:

            continue

        y_center = (
            y
            -
            np.mean(
                y
            )
        )

        variance = np.mean(
            y_center
            ** 2
        )

        if variance <= 1.0e-12:

            continue

        output = {
            "region":
                region,

            "n_models":
                len(
                    y
                ),
        }

        for variable in [
            "intensification",
            "recruitment",
            "distribution_residual",
        ]:

            x = data[
                variable
            ].to_numpy(
                dtype=float
            )

            covariance = np.mean(
                (
                    x
                    -
                    np.mean(
                        x
                    )
                )
                *
                y_center
            )

            output[
                variable
            ] = (
                100.0
                *
                covariance
                /
                variance
            )

        output[
            "sum_pct"
        ] = (
            output[
                "intensification"
            ]
            +
            output[
                "recruitment"
            ]
            +
            output[
                "distribution_residual"
            ]
        )

        records.append(
            output
        )

    table = pd.DataFrame(
        records
    )

    table.to_csv(
        OUTPUT_COVARIANCE,
        index=False,
    )

    return table


# ============================================================
# REGIONAL SKILL
# ============================================================

def summarize_regional_skill(
    delta_r2,
    lat_centers,
    lon_centers,
):

    latitude = np.repeat(
        np.asarray(
            lat_centers
        )[
            :,
            None
        ],
        len(
            lon_centers
        ),
        axis=1,
    )

    spatial_weights = np.repeat(
        np.cos(
            np.deg2rad(
                np.asarray(
                    lat_centers
                )
            )
        )[
            :,
            None
        ],
        len(
            lon_centers
        ),
        axis=1,
    )

    records = []

    for region_index, region in enumerate(
        REGIONS
    ):

        if region_index == (
            len(
                REGIONS
            )
            -
            1
        ):

            region_mask = (
                (
                    latitude
                    >=
                    region[
                        "lower"
                    ]
                )
                &
                (
                    latitude
                    <=
                    region[
                        "upper"
                    ]
                )
            )

        else:

            region_mask = (
                (
                    latitude
                    >=
                    region[
                        "lower"
                    ]
                )
                &
                (
                    latitude
                    <
                    region[
                        "upper"
                    ]
                )
            )

        valid = (
            region_mask
            &
            np.isfinite(
                delta_r2
            )
        )

        weights = np.where(
            valid,
            spatial_weights,
            np.nan,
        )

        if not valid.any():

            continue

        positive_fraction = (
            100.0
            *
            np.nansum(
                np.where(
                    valid
                    &
                    (
                        delta_r2
                        >
                        0
                    ),
                    spatial_weights,
                    0.0,
                )
            )
            /
            np.nansum(
                np.where(
                    valid,
                    spatial_weights,
                    0.0,
                )
            )
        )

        records.append(
            {
                "region":
                    region[
                        "name"
                    ],

                "n_cells":
                    int(
                        valid.sum()
                    ),

                "q25":
                    weighted_quantile(
                        delta_r2,
                        weights,
                        0.25,
                    ),

                "median":
                    weighted_quantile(
                        delta_r2,
                        weights,
                        0.50,
                    ),

                "q75":
                    weighted_quantile(
                        delta_r2,
                        weights,
                        0.75,
                    ),

                "positive_land_fraction_pct":
                    positive_fraction,
            }
        )

    table = pd.DataFrame(
        records
    )

    table.to_csv(
        OUTPUT_REGIONAL_SKILL,
        index=False,
    )

    return table


# ============================================================
# HELD-OUT MODEL PREDICTIONS
# ============================================================

def summarize_model_predictions(
    ensemble,
    cv,
    skill_common_mask,
):

    grids = ensemble[
        "grids"
    ]

    land = ensemble[
        "land"
    ]

    m3_index = SPEC_NAMES.index(
        "M3"
    )

    m4_index = SPEC_NAMES.index(
        "M4"
    )

    records = []

    for model_index, source in enumerate(
        ensemble[
            "model_names"
        ]
    ):

        observed = grids[
            "delta_B"
        ][
            model_index
        ]

        pred_m3 = cv[
            "prediction"
        ][
            m3_index,
            model_index
        ]

        pred_m4 = cv[
            "prediction"
        ][
            m4_index,
            model_index
        ]

        valid = (
            skill_common_mask
            &
            np.isfinite(
                observed
            )
            &
            np.isfinite(
                pred_m3
            )
            &
            np.isfinite(
                pred_m4
            )
        )

        weights = np.where(
            valid,
            land[
                model_index
            ],
            np.nan,
        )

        records.append(
            {
                "source_id":
                    source,

                "observed_delta_B":
                    weighted_mean(
                        observed,
                        weights,
                    ),

                "predicted_M3":
                    weighted_mean(
                        pred_m3,
                        weights,
                    ),

                "predicted_M4":
                    weighted_mean(
                        pred_m4,
                        weights,
                    ),

                "n_common_grid_cells":
                    int(
                        valid.sum()
                    ),
            }
        )

    table = pd.DataFrame(
        records
    )

    table.to_csv(
        OUTPUT_MODEL_PREDICTIONS,
        index=False,
    )

    return table


# ============================================================
# MAP HELPERS
# ============================================================

def make_map_cmap(
    name,
):

    cmap = mpl.colormaps[
        name
    ].copy()

    cmap.set_bad(
        (
            1.0,
            1.0,
            1.0,
            0.0,
        )
    )

    return cmap


def plot_map(
    ax,
    field,
    lat_edges,
    lon_edges,
    cmap,
    vmin=None,
    vmax=None,
    norm=None,
):

    ax.add_feature(
        cfeature.LAND,
        facecolor="0.88",
        edgecolor="none",
        zorder=0,
    )

    field = np.ma.masked_invalid(
        np.asarray(
            field,
            dtype=float,
        )
    )

    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        field,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        shading="flat",
        rasterized=True,
        zorder=1,
    )

    ax.coastlines(
        resolution="110m",
        linewidth=0.40,
        color="0.15",
        zorder=3,
    )

    ax.set_global()

    return mesh


# ============================================================
# STACKED SIGNED BARS
# ============================================================

def stacked_signed_bars(
    ax,
    x,
    component_values,
    labels,
    colors,
    width=0.68,
):

    x = np.asarray(
        x,
        dtype=float,
    )

    positive_bottom = np.zeros_like(
        x
    )

    negative_bottom = np.zeros_like(
        x
    )

    for values, label, color in zip(
        component_values,
        labels,
        colors,
    ):

        values = np.asarray(
            values,
            dtype=float,
        )

        positive = np.where(
            values
            >=
            0,
            values,
            0.0,
        )

        negative = np.where(
            values
            <
            0,
            values,
            0.0,
        )

        ax.bar(
            x,
            positive,
            width=width,
            bottom=positive_bottom,
            color=color,
            edgecolor="none",
            label=label,
            zorder=2,
        )

        ax.bar(
            x,
            negative,
            width=width,
            bottom=negative_bottom,
            color=color,
            edgecolor="none",
            zorder=2,
        )

        positive_bottom += positive

        negative_bottom += negative


# ============================================================
# FIGURE
# ============================================================

def make_figure(
    ensemble,
    cv,
    covariance_table,
    regional_skill,
    model_predictions,
    min_models,
    grouping_source,
):

    set_publication_style()

    grids = ensemble[
        "grids"
    ]

    # ========================================================
    # PANEL A TARGET SPREAD
    # ========================================================

    target = grids[
        "delta_B"
    ]

    target_count = np.sum(
        np.isfinite(
            target
        ),
        axis=0,
    )

    target_robust = (
        target_count
        >=
        min_models
    )

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            category=RuntimeWarning,
        )

        q25 = np.nanpercentile(
            target,
            25,
            axis=0,
        )

        q75 = np.nanpercentile(
            target,
            75,
            axis=0,
        )

    target_iqr = (
        q75
        -
        q25
    )

    target_iqr = np.where(
        target_robust,
        target_iqr,
        np.nan,
    )

    # ========================================================
    # CV SKILL
    # ========================================================

    r2 = cv[
        "r2"
    ]

    skill_common_mask = np.all(
        np.isfinite(
            r2
        ),
        axis=0,
    )

    m3_index = SPEC_NAMES.index(
        "M3"
    )

    m4_index = SPEC_NAMES.index(
        "M4"
    )

    delta_r2 = (
        r2[
            m4_index
        ]
        -
        r2[
            m3_index
        ]
    )

    delta_r2 = np.where(
        skill_common_mask,
        delta_r2,
        np.nan,
    )

    # ========================================================
    # SPATIAL AREA WEIGHTS
    # ========================================================

    spatial_weights = np.repeat(
        np.cos(
            np.deg2rad(
                ensemble[
                    "lat_centers"
                ]
            )
        )[
            :,
            None
        ],
        len(
            ensemble[
                "lon_centers"
            ]
        ),
        axis=1,
    )

    # ========================================================
    # PANEL C SKILL SUMMARY
    # ========================================================

    skill_summary_records = []

    for spec_index, spec in enumerate(
        SPEC_NAMES
    ):

        field = np.where(
            skill_common_mask,
            r2[
                spec_index
            ],
            np.nan,
        )

        weights = np.where(
            np.isfinite(
                field
            ),
            spatial_weights,
            np.nan,
        )

        skill_summary_records.append(
            {
                "spec":
                    spec,

                "q10":
                    weighted_quantile(
                        field,
                        weights,
                        0.10,
                    ),

                "q25":
                    weighted_quantile(
                        field,
                        weights,
                        0.25,
                    ),

                "median":
                    weighted_quantile(
                        field,
                        weights,
                        0.50,
                    ),

                "q75":
                    weighted_quantile(
                        field,
                        weights,
                        0.75,
                    ),

                "q90":
                    weighted_quantile(
                        field,
                        weights,
                        0.90,
                    ),

                "n_cells":
                    int(
                        np.isfinite(
                            field
                        ).sum()
                    ),
            }
        )

    skill_summary = pd.DataFrame(
        skill_summary_records
    )

    skill_summary.to_csv(
        OUTPUT_SKILL_SUMMARY,
        index=False,
    )

    # ========================================================
    # DISPLAY LIMITS
    # ========================================================

    finite_iqr = target_iqr[
        np.isfinite(
            target_iqr
        )
    ]

    iqr_vmax = nice_upper(
        np.nanpercentile(
            finite_iqr,
            98,
        ),
        minimum=10.0,
    )

    finite_delta_skill = delta_r2[
        np.isfinite(
            delta_r2
        )
    ]

    delta_skill_abs = nice_upper(
        np.nanpercentile(
            np.abs(
                finite_delta_skill
            ),
            98,
        ),
        minimum=0.10,
    )

    delta_skill_abs = min(
        delta_skill_abs,
        1.0,
    )

    # ========================================================
    # FIGURE LAYOUT
    # ========================================================

    fig = plt.figure(
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        )
    )

    gs = fig.add_gridspec(
        nrows=3,
        ncols=2,
        height_ratios=[
            1.00,
            1.00,
            1.05,
        ],

        # Extra space allows the panel-b legend to sit outside
        # the plotting area without crowding panel d.
        hspace=0.45,

        wspace=0.30,
    )

    projection = (
        ccrs.Robinson()
    )

    ax_a = fig.add_subplot(
        gs[
            0,
            0
        ],
        projection=projection,
    )

    ax_b = fig.add_subplot(
        gs[
            0,
            1
        ]
    )

    ax_c = fig.add_subplot(
        gs[
            1,
            0
        ]
    )

    ax_d = fig.add_subplot(
        gs[
            1,
            1
        ],
        projection=projection,
    )

    ax_e = fig.add_subplot(
        gs[
            2,
            0
        ]
    )

    ax_f = fig.add_subplot(
        gs[
            2,
            1
        ]
    )

    # ========================================================
    # A — FUTURE MODEL SPREAD
    # ========================================================

    mesh_a = plot_map(
        ax=ax_a,
        field=target_iqr,
        lat_edges=ensemble[
            "lat_edges"
        ],
        lon_edges=ensemble[
            "lon_edges"
        ],
        cmap=make_map_cmap(
            "magma"
        ),
        vmin=0.0,
        vmax=iqr_vmax,
    )

    ax_a.set_title(
        "Future model spread",
        pad=5,
        fontweight="bold",
    )

    panel_label(
        ax_a,
        "a",
    )

    cb_a = fig.colorbar(
        mesh_a,
        ax=ax_a,
        orientation="horizontal",
        fraction=0.040,
        pad=0.020,
        extend="max",
    )

    cb_a.set_label(
        r"Intermodel IQR of $\Delta B$ (°C d)",
        fontweight="bold",
        labelpad=2,
    )

    # ========================================================
    # B — COVARIANCE-CONSISTENT SPREAD CONTRIBUTIONS
    # ========================================================

    region_order = [
        region[
            "name"
        ]
        for region in REGIONS
    ]

    covariance_table = (
        covariance_table
        .set_index(
            "region"
        )
        .reindex(
            region_order
        )
        .reset_index()
    )

    x_region = np.arange(
        len(
            covariance_table
        ),
        dtype=float,
    )

    stacked_signed_bars(
        ax=ax_b,
        x=x_region,
        component_values=[
            covariance_table[
                "intensification"
            ],
            covariance_table[
                "recruitment"
            ],
            covariance_table[
                "distribution_residual"
            ],
        ],
        labels=[
            r"Intensification $I$",
            r"Recruitment $R$",
            r"Distribution residual $D$",
        ],
        colors=[
            INTENSIFICATION_COLOR,
            RECRUITMENT_COLOR,
            DISTRIBUTION_COLOR,
        ],
        width=0.68,
    )

    ax_b.scatter(
        x_region,
        covariance_table[
            "sum_pct"
        ],
        s=17,
        facecolor="white",
        edgecolor="black",
        linewidth=0.7,
        zorder=4,
        label="Sum",
    )

    ax_b.axhline(
        0,
        color="0.72",
        linewidth=0.55,
    )

    ax_b.axhline(
        100,
        color="0.82",
        linewidth=0.55,
        linestyle="--",
    )

    ax_b.set_xticks(
        x_region
    )

    ax_b.set_xticklabels(
        covariance_table[
            "region"
        ],
        rotation=32,
        ha="right",
    )

    ax_b.set_ylabel(
        r"Contribution to Var($\Delta B$) (%)",
        fontweight="bold",
    )

    ax_b.set_xlabel(
        "Latitude band",
        fontweight="bold",
    )

    ax_b.set_title(
        "Covariance contribution to model spread",
        loc="left",
        pad=5,
        fontweight="bold",
    )

    # --------------------------------------------------------
    # Legend outside plotting region.
    #
    # Four entries arranged as a compact 2 x 2 block beneath
    # panel b. No data are obscured.
    # --------------------------------------------------------

    handles_b, labels_b = ax_b.get_legend_handles_labels()

    desired_order = [
        "Sum",
        r"Intensification $I$",
        r"Recruitment $R$",
        r"Distribution residual $D$",
    ]

    ordered_handles = []
    ordered_labels = []

    for desired_label in desired_order:

        for handle, label in zip(
            handles_b,
            labels_b,
        ):

            if label == desired_label:

                ordered_handles.append(
                    handle
                )

                ordered_labels.append(
                    label
                )

                break

    ax_b.legend(
        ordered_handles,
        ordered_labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(
            0.50,
            -0.27,
        ),
        ncol=4,
        columnspacing=1.15,
        handlelength=1.35,
        handletextpad=0.45,
        borderaxespad=0.0,
    )

    clean_axis(
        ax_b
    )

    panel_label(
        ax_b,
        "b",
    )

    # ========================================================
    # C — NESTED OUT-OF-SAMPLE SKILL
    # ========================================================

    x_skill = np.arange(
        len(
            SPEC_NAMES
        ),
        dtype=float,
    )

    for index, row in skill_summary.iterrows():

        x = x_skill[
            index
        ]

        # 10–90%.
        ax_c.plot(
            [
                x,
                x,
            ],
            [
                row[
                    "q10"
                ],
                row[
                    "q90"
                ],
            ],
            color="0.65",
            linewidth=1.0,
            zorder=1,
        )

        # IQR.
        ax_c.plot(
            [
                x,
                x,
            ],
            [
                row[
                    "q25"
                ],
                row[
                    "q75"
                ],
            ],
            color="black",
            linewidth=4.2,
            solid_capstyle="round",
            zorder=2,
        )

        # Median.
        ax_c.scatter(
            x,
            row[
                "median"
            ],
            s=35,
            facecolor="white",
            edgecolor="black",
            linewidth=0.9,
            zorder=3,
        )

    ax_c.axhline(
        0,
        color="0.72",
        linewidth=0.55,
    )

    ax_c.set_xticks(
        x_skill
    )

    ax_c.set_xticklabels(
        [
            r"M1" "\n" r"$\Delta\mu$",
            "M2\n+" r"$B_0$",
            "M3\n+P95–P50",
            "M4\n+" r"$R_1$",
        ]
    )

    lower_skill = min(
        -0.15,
        float(
            np.nanmin(
                skill_summary[
                    "q10"
                ]
            )
        )
        -
        0.08,
    )

    lower_skill = max(
        lower_skill,
        -2.0,
    )

    ax_c.set_ylim(
        lower_skill,
        1.02,
    )

    ax_c.set_ylabel(
        r"Out-of-sample $R^2_{\mathrm{CV}}$",
        fontweight="bold",
    )

    ax_c.set_xlabel(
        "Nested predictor model",
        fontweight="bold",
    )

    ax_c.set_title(
        "Predictive skill across nested models",
        loc="left",
        pad=5,
        fontweight="bold",
    )

    clean_axis(
        ax_c
    )

    panel_label(
        ax_c,
        "c",
    )

    # ========================================================
    # D — MAP OF INCREMENTAL R1 SKILL
    # ========================================================

    skill_norm = TwoSlopeNorm(
        vmin=-delta_skill_abs,
        vcenter=0.0,
        vmax=delta_skill_abs,
    )

    mesh_d = plot_map(
        ax=ax_d,
        field=delta_r2,
        lat_edges=ensemble[
            "lat_edges"
        ],
        lon_edges=ensemble[
            "lon_edges"
        ],
        cmap=make_map_cmap(
            "RdBu_r"
        ),
        norm=skill_norm,
    )

    ax_d.set_title(
        r"Incremental skill from historical $R_1$",
        pad=5,
        fontweight="bold",
    )

    panel_label(
        ax_d,
        "d",
    )

    cb_d = fig.colorbar(
        mesh_d,
        ax=ax_d,
        orientation="horizontal",
        fraction=0.040,
        pad=0.020,
        extend="both",
    )

    cb_d.set_label(
        r"$R^2_{\rm CV}$(M4) − $R^2_{\rm CV}$(M3)",
        fontweight="bold",
        labelpad=2,
    )

    # ========================================================
    # E — REGIONAL INCREMENTAL SKILL
    # ========================================================

    regional_skill = (
        regional_skill
        .set_index(
            "region"
        )
        .reindex(
            region_order
        )
        .reset_index()
    )

    x_reg_skill = np.arange(
        len(
            regional_skill
        ),
        dtype=float,
    )

    lower_error = (
        regional_skill[
            "median"
        ]
        -
        regional_skill[
            "q25"
        ]
    ).to_numpy(
        dtype=float
    )

    upper_error = (
        regional_skill[
            "q75"
        ]
        -
        regional_skill[
            "median"
        ]
    ).to_numpy(
        dtype=float
    )

    ax_e.errorbar(
        x_reg_skill,
        regional_skill[
            "median"
        ],
        yerr=np.vstack(
            [
                lower_error,
                upper_error,
            ]
        ),
        fmt="o",
        markersize=4.0,
        color="black",
        ecolor="0.45",
        elinewidth=1.0,
        capsize=2.3,
        zorder=3,
    )

    ax_e.axhline(
        0,
        color="0.72",
        linewidth=0.55,
    )

    ax_e.set_xticks(
        x_reg_skill
    )

    ax_e.set_xticklabels(
        regional_skill[
            "region"
        ],
        rotation=32,
        ha="right",
    )

    ax_e.set_ylabel(
        r"Incremental $R^2_{\mathrm{CV}}$ from $R_1$",
        fontweight="bold",
    )

    ax_e.set_xlabel(
        "Latitude band",
        fontweight="bold",
    )

    ax_e.set_title(
        r"Regional incremental skill from $R_1$",
        loc="left",
        pad=5,
        fontweight="bold",
    )

    clean_axis(
        ax_e
    )

    panel_label(
        ax_e,
        "e",
    )

    # ========================================================
    # F — HELD-OUT MODEL PREDICTIONS
    # ========================================================

    observed = model_predictions[
        "observed_delta_B"
    ].to_numpy(
        dtype=float
    )

    predicted_m3 = model_predictions[
        "predicted_M3"
    ].to_numpy(
        dtype=float
    )

    predicted_m4 = model_predictions[
        "predicted_M4"
    ].to_numpy(
        dtype=float
    )

    valid = (
        np.isfinite(
            observed
        )
        &
        np.isfinite(
            predicted_m3
        )
        &
        np.isfinite(
            predicted_m4
        )
    )

    observed = observed[
        valid
    ]

    predicted_m3 = predicted_m3[
        valid
    ]

    predicted_m4 = predicted_m4[
        valid
    ]

    for x, y3, y4 in zip(
        observed,
        predicted_m3,
        predicted_m4,
    ):

        ax_f.plot(
            [
                x,
                x,
            ],
            [
                y3,
                y4,
            ],
            color="0.82",
            linewidth=0.55,
            zorder=1,
        )

    ax_f.scatter(
        observed,
        predicted_m3,
        s=24,
        facecolor="white",
        edgecolor=M3_COLOR,
        linewidth=0.9,
        label="M3",
        zorder=2,
    )

    ax_f.scatter(
        observed,
        predicted_m4,
        s=25,
        facecolor=M4_COLOR,
        edgecolor="black",
        linewidth=0.55,
        label="M4",
        zorder=3,
    )

    combined = np.concatenate(
        [
            observed,
            predicted_m3,
            predicted_m4,
        ]
    )

    lower = float(
        np.nanmin(
            combined
        )
    )

    upper = float(
        np.nanmax(
            combined
        )
    )

    padding = (
        0.05
        *
        (
            upper
            -
            lower
        )
        if upper > lower
        else 1.0
    )

    lower -= padding
    upper += padding

    ax_f.plot(
        [
            lower,
            upper,
        ],
        [
            lower,
            upper,
        ],
        color="0.55",
        linewidth=0.8,
        linestyle="--",
        zorder=0,
    )

    ax_f.set_xlim(
        lower,
        upper,
    )

    ax_f.set_ylim(
        lower,
        upper,
    )

    rmse_m3 = float(
        np.sqrt(
            np.mean(
                (
                    predicted_m3
                    -
                    observed
                )
                ** 2
            )
        )
    )

    rmse_m4 = float(
        np.sqrt(
            np.mean(
                (
                    predicted_m4
                    -
                    observed
                )
                ** 2
            )
        )
    )

    ax_f.text(
        0.04,
        0.96,
        (
            f"M3 RMSE = {rmse_m3:.1f} °C d\n"
            f"M4 RMSE = {rmse_m4:.1f} °C d"
        ),
        transform=ax_f.transAxes,
        ha="left",
        va="top",
        fontsize=6.0,
    )

    ax_f.set_xlabel(
        r"Simulated global-land $\Delta B$ (°C d)",
        fontweight="bold",
    )

    ax_f.set_ylabel(
        r"Held-out predicted $\Delta B$ (°C d)",
        fontweight="bold",
    )

    ax_f.set_title(
        "Held-out model prediction",
        loc="left",
        pad=5,
        fontweight="bold",
    )

    ax_f.legend(
        frameon=False,
        loc="lower right",
    )

    clean_axis(
        ax_f
    )

    panel_label(
        ax_f,
        "f",
    )

    # ========================================================
    # COLORBAR STYLE
    # ========================================================

    for colorbar in [
        cb_a,
        cb_d,
    ]:

        colorbar.outline.set_linewidth(
            0.45
        )

        colorbar.ax.tick_params(
            length=2,
            width=0.45,
            pad=1,
        )

    # ========================================================
    # GLOBAL LAYOUT
    # ========================================================

    fig.subplots_adjust(
        left=0.078,
        right=0.992,
        top=0.972,
        bottom=0.075,
    )

    # ========================================================
    # EXPLICIT TOP-ROW ALIGNMENT
    # ========================================================
    #
    # Cartopy applies an aspect constraint to panel a, while panel b
    # is a standard Cartesian axis. As a result their active axes
    # positions can differ even though they occupy the same GridSpec
    # row.
    #
    # We preserve panel b's height and shift it vertically so that its
    # top edge exactly matches the active top edge of panel a.
    #
    # This is intentionally done AFTER subplots_adjust and AFTER the
    # colorbar has been created.
    # ========================================================

    fig.canvas.draw()

    pos_a = ax_a.get_position()
    pos_b = ax_b.get_position()

    top_shift = (
        pos_a.y1
        -
        pos_b.y1
    )

    ax_b.set_position(
        [
            pos_b.x0,
            pos_b.y0
            +
            top_shift,
            pos_b.width,
            pos_b.height,
        ]
    )

    # Redraw so the external legend follows the final b position.
    fig.canvas.draw()

    # ========================================================
    # SAVE
    # ========================================================

    fig.savefig(
        OUTPUT_PNG,
        dpi=PNG_DPI,
        facecolor="white",
    )

    fig.savefig(
        OUTPUT_PDF,
        facecolor="white",
    )

    plt.close(
        fig
    )

    # ========================================================
    # CONSOLE SUMMARY
    # ========================================================

    print()
    print(
        "=" * 72
    )

    print(
        "FIGURE 4 SUMMARY"
    )

    print(
        "=" * 72
    )

    print(
        f"Grouping: "
        f"{grouping_source}"
    )

    print(
        f"Skill-map cells: "
        f"{skill_common_mask.sum()}"
    )

    print()
    print(
        "Area-weighted spatial CV skill:"
    )

    print(
        skill_summary.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.3f}",
        )
    )

    delta_weights = np.where(
        np.isfinite(
            delta_r2
        ),
        spatial_weights,
        np.nan,
    )

    print()
    print(
        "Incremental skill from R1:"
    )

    print(
        "  weighted median DeltaR2 = "
        f"{weighted_quantile(delta_r2, delta_weights, 0.50):.3f}"
    )

    positive_fraction = (
        100.0
        *
        np.nansum(
            np.where(
                np.isfinite(
                    delta_r2
                )
                &
                (
                    delta_r2
                    >
                    0
                ),
                spatial_weights,
                0.0,
            )
        )
        /
        np.nansum(
            np.where(
                np.isfinite(
                    delta_r2
                ),
                spatial_weights,
                0.0,
            )
        )
    )

    print(
        "  weighted land fraction with DeltaR2 > 0 = "
        f"{positive_fraction:.1f}%"
    )

    print()
    print(
        "Held-out model-level prediction:"
    )

    print(
        f"  M3 RMSE = "
        f"{rmse_m3:.3f} °C d"
    )

    print(
        f"  M4 RMSE = "
        f"{rmse_m4:.3f} °C d"
    )

    print()
    print(
        f"PNG:\n  {OUTPUT_PNG}"
    )

    print(
        f"PDF:\n  {OUTPUT_PDF}"
    )

    print(
        f"CV cache:\n  {OUTPUT_CV}"
    )

    print(
        f"Model predictions:\n"
        f"  {OUTPUT_MODEL_PREDICTIONS}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate Figure 4: explanation of "
            "future climate-model EHD spread."
        )
    )

    parser.add_argument(
        "--recompute-cv",
        action="store_true",
        help=(
            "Ignore existing Fig4 CV cache and "
            "recompute nested grouped CV."
        ),
    )

    args = parser.parse_args()

    print()
    print(
        "=" * 72
    )

    print(
        "FIGURE 4 — WHY DO CLIMATE MODELS DIVERGE?"
    )

    print(
        "=" * 72
    )

    print(
        "Local workflow: no cloud access."
    )

    # ========================================================
    # COMMON-GRID ENSEMBLE
    # ========================================================

    ensemble = load_ensemble()

    n_models = len(
        ensemble[
            "model_names"
        ]
    )

    min_models = max(
        MIN_MODELS_ABSOLUTE,
        int(
            np.ceil(
                MIN_MODEL_FRACTION
                *
                n_models
            )
        ),
    )

    min_models = min(
        min_models,
        n_models,
    )

    print()
    print(
        f"Models: "
        f"{n_models}"
    )

    print(
        f"Minimum models per cell: "
        f"{min_models}"
    )

    # ========================================================
    # MODEL GROUPING
    # ========================================================

    (
        groups,
        grouping_source,
    ) = assign_model_groups(
        ensemble[
            "model_names"
        ]
    )

    unique_groups = sorted(
        set(
            groups.values()
        )
    )

    print()
    print(
        f"CV grouping: "
        f"{grouping_source}"
    )

    print(
        f"Unique groups: "
        f"{len(unique_groups)}"
    )

    for group in unique_groups:

        members = [
            model
            for model in ensemble[
                "model_names"
            ]
            if groups[
                model
            ]
            ==
            group
        ]

        print(
            f"  {group}: "
            f"{', '.join(members)}"
        )

    # ========================================================
    # CROSS-VALIDATION
    # ========================================================

    cv = load_or_compute_cv(
        ensemble=ensemble,
        groups=groups,
        grouping_source=grouping_source,
        min_models=min_models,
        force=args.recompute_cv,
    )

    # ========================================================
    # COMMON MAP SUPPORT
    # ========================================================

    component_names = [
        "delta_B",
        "intensification",
        "recruitment",
        "distribution_residual",
    ]

    component_counts = [
        np.sum(
            np.isfinite(
                ensemble[
                    "grids"
                ][
                    variable
                ]
            ),
            axis=0,
        )
        for variable in component_names
    ]

    robust_components = np.logical_and.reduce(
        [
            count
            >=
            min_models
            for count in component_counts
        ]
    )

    # ========================================================
    # REGIONAL COVARIANCE CONTRIBUTIONS
    # ========================================================

    regional_means = regional_model_means(
        ensemble=ensemble,
        robust_mask=robust_components,
    )

    covariance_table = covariance_contributions(
        regional_means
    )

    # ========================================================
    # SKILL MASK / REGIONAL SKILL
    # ========================================================

    skill_common_mask = np.all(
        np.isfinite(
            cv[
                "r2"
            ]
        ),
        axis=0,
    )

    m3_index = SPEC_NAMES.index(
        "M3"
    )

    m4_index = SPEC_NAMES.index(
        "M4"
    )

    delta_r2 = (
        cv[
            "r2"
        ][
            m4_index
        ]
        -
        cv[
            "r2"
        ][
            m3_index
        ]
    )

    delta_r2 = np.where(
        skill_common_mask,
        delta_r2,
        np.nan,
    )

    regional_skill = summarize_regional_skill(
        delta_r2=delta_r2,
        lat_centers=ensemble[
            "lat_centers"
        ],
        lon_centers=ensemble[
            "lon_centers"
        ],
    )

    # ========================================================
    # HELD-OUT MODEL PREDICTIONS
    # ========================================================

    model_predictions = summarize_model_predictions(
        ensemble=ensemble,
        cv=cv,
        skill_common_mask=skill_common_mask,
    )

    # ========================================================
    # FIGURE
    # ========================================================

    make_figure(
        ensemble=ensemble,
        cv=cv,
        covariance_table=covariance_table,
        regional_skill=regional_skill,
        model_predictions=model_predictions,
        min_models=min_models,
        grouping_source=grouping_source,
    )

    print()
    print(
        "=" * 72
    )

    print(
        "FIGURE 4 COMPLETE"
    )

    print(
        "=" * 72
    )


if __name__ == "__main__":

    main()
