#!/usr/bin/env python3
"""
11_common_gwl_sensitivity.py

ROBUSTNESS ANALYSIS 3/3
=======================

Common-global-warming-level sensitivity of the future EHD decomposition.

SCIENTIFIC DESIGN
-----------------
The common global warming level (GWL) is defined conventionally relative to
1850--1900, while the EHD reference climate remains unchanged at 1985--2014.

For each main-analysis CMIP6 model:

1. Compute area-weighted global annual-mean tas from monthly Amon data.
2. Define the model-specific pre-industrial baseline as 1850--1900.
3. Join historical and SSP2-4.5 annual means and identify the 30-year window
   whose mean warming is closest to +2.0 degC relative to 1850--1900.
4. Require the selected window to lie within the requested tolerance.
5. Recompute the native-grid EHD decomposition using:

       DeltaB = I + R + D

   with the historical warm season and local P95 still defined from 1985--2014.

Thus the two reference periods serve different purposes:

    GWL reference climate: 1850--1900
    EHD historical reference / threshold climate: 1985--2014

This analysis tests whether the I/R/D hierarchy and the importance of
recruitment persist when models are compared at a common global climate state,
rather than at the common 2071--2100 calendar period used in the main analysis.
It does NOT impose identical local warm-season warming across models.

GWL DEFINITION
--------------
* variable: Amon tas
* spatial domain: global land + ocean
* weights: areacella where available; cosine-latitude fallback otherwise
* baseline: 1850--1900 inclusive
* target: +2.0 degC relative to 1850--1900
* window: 30 consecutive calendar years
* candidate years: joined historical + SSP2-4.5 time series
* selected window: minimum absolute mismatch from target
* default acceptance tolerance: +/-0.10 degC

EHD DECOMPOSITION
-----------------
* variable: day tas
* historical EHD reference: 1985--2014
* GWL-period EHD response: model-specific selected 30-year window
* local season: historical warmest consecutive three calendar months
* threshold: historical local warm-season P95
* land mask: sftlf >= 50%
* weights: areacella * sftlf / 100 where available
* burden: 92-day equivalent

OUTPUTS
-------
diagnostics/robustness/gwl2_preindustrial/
    gwl2_selected_windows.csv
    gwl2_global_diagnostics.csv
    gwl2_regional_diagnostics.csv
    gwl2_summary.csv
    gwl2_QA.csv

figures/supplementary/
    FigS_common_GWL_sensitivity.png
    FigS_common_GWL_sensitivity.pdf

USAGE
-----
Fresh run:
    python 11_common_gwl_sensitivity.py

Resume an interrupted run:
    python 11_common_gwl_sensitivity.py --resume

Alternative target/tolerance:
    python 11_common_gwl_sensitivity.py \
        --target-gwl 2.0 \
        --gwl-tolerance 0.10
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from dask import compute as dask_compute


# =============================================================================
# PATHS
# =============================================================================

COMMON_FILE = Path(
    "diagnostics/ensemble/Fig4_common_grid_predictors.nc"
)

DEFAULT_INVENTORY = Path(
    "cmip6_tas_historical_ssp245_inventory.csv"
)

PANGEO_CATALOG_URL = (
    "https://storage.googleapis.com/cmip6/pangeo-cmip6.csv"
)

# New directory prevents accidental reuse of outputs from the earlier
# 1985--2014-relative GWL implementation.
OUTPUT_DIR = Path(
    "diagnostics/robustness/gwl2_preindustrial"
)

FIGURE_DIR = Path(
    "figures/supplementary"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

WINDOWS_CSV = (
    OUTPUT_DIR
    / "gwl2_selected_windows.csv"
)

GLOBAL_CSV = (
    OUTPUT_DIR
    / "gwl2_global_diagnostics.csv"
)

REGIONAL_CSV = (
    OUTPUT_DIR
    / "gwl2_regional_diagnostics.csv"
)

SUMMARY_CSV = (
    OUTPUT_DIR
    / "gwl2_summary.csv"
)

QA_CSV = (
    OUTPUT_DIR
    / "gwl2_QA.csv"
)

OUTPUT_PNG = (
    FIGURE_DIR
    / "FigS_common_GWL_sensitivity.png"
)

OUTPUT_PDF = (
    FIGURE_DIR
    / "FigS_common_GWL_sensitivity.pdf"
)


# =============================================================================
# ANALYSIS CONFIGURATION
# =============================================================================

# Conventional GWL baseline.
GWL_BASE_START_YEAR = 1850
GWL_BASE_END_YEAR = 1900
GWL_BASE_NYEARS = (
    GWL_BASE_END_YEAR
    - GWL_BASE_START_YEAR
    + 1
)

# Historical EHD reference remains unchanged.
EHD_HIST_START_YEAR = 1985
EHD_HIST_END_YEAR = 2014
EHD_HIST_START = "1985-01-01"
EHD_HIST_END = "2014-12-31"

HISTORICAL_END_YEAR = 2014
SSP_START_YEAR = 2015
SSP_END_YEAR = 2100

WINDOW_YEARS = 30

DEFAULT_TARGET_GWL = 2.0
DEFAULT_GWL_TOLERANCE = 0.10

EHD_DAYS = 92.0
LAND_FRACTION_THRESHOLD = 50.0
QUANTILE_SPATIAL_CHUNK = 16

PNG_DPI = 600
FIGURE_WIDTH = 7.4
FIGURE_HEIGHT = 5.2


# =============================================================================
# REGIONS
# =============================================================================

REGIONS = [
    (
        "90–60°S",
        -90.0,
        -60.0,
    ),
    (
        "60–30°S",
        -60.0,
        -30.0,
    ),
    (
        "30°S–0°",
        -30.0,
        0.0,
    ),
    (
        "0–30°N",
        0.0,
        30.0,
    ),
    (
        "30–60°N",
        30.0,
        60.0,
    ),
    (
        "60–90°N",
        60.0,
        90.0001,
    ),
]


# =============================================================================
# COLORS
# =============================================================================

I_COLOR = "#0072B2"
R_COLOR = "#D55E00"
D_COLOR = "#009E73"


# =============================================================================
# COMMAND LINE
# =============================================================================


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Common-global-warming-level sensitivity of "
            "the future EHD decomposition."
        )
    )

    parser.add_argument(
        "--inventory",
        type=Path,
        default=DEFAULT_INVENTORY,
    )

    parser.add_argument(
        "--target-gwl",
        type=float,
        default=DEFAULT_TARGET_GWL,
        help=(
            "Target global warming level relative to "
            "1850--1900. Default: 2.0 degC."
        ),
    )

    parser.add_argument(
        "--gwl-tolerance",
        type=float,
        default=DEFAULT_GWL_TOLERANCE,
        help=(
            "Maximum absolute mismatch between selected "
            "30-year mean warming and target GWL."
        ),
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Retain completed models from the corrected "
            "pre-industrial-relative output directory."
        ),
    )

    return parser.parse_args()


# =============================================================================
# PUBLICATION STYLE
# =============================================================================


def set_publication_style():

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
            ],
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "axes.labelweight": "bold",
            "axes.titlesize": 7.8,
            "axes.titleweight": "bold",
            "xtick.labelsize": 5.5,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.6,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.0,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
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


def panel_label(
    ax,
    letter,
):

    ax.text(
        -0.12,
        1.04,
        letter,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


# =============================================================================
# GENERAL UTILITIES
# =============================================================================


def as_bool(
    value,
):

    if isinstance(
        value,
        bool,
    ):

        return value

    if pd.isna(
        value
    ):

        return False

    return str(
        value
    ).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def load_main_models():

    if not COMMON_FILE.exists():

        raise RuntimeError(
            "Missing main-analysis file:\n"
            f"  {COMMON_FILE}"
        )

    with xr.open_dataset(
        COMMON_FILE
    ) as ds:

        if "model" not in ds.coords:

            raise KeyError(
                "model coordinate missing from "
                f"{COMMON_FILE}"
            )

        models = [
            str(
                value
            )
            for value in ds[
                "model"
            ].values
        ]

    return models


# =============================================================================
# INVENTORY
# =============================================================================


def load_inventory(
    path,
):

    if not path.exists():

        raise RuntimeError(
            "Missing inventory:\n"
            f"  {path}"
        )

    inventory = pd.read_csv(
        path
    )

    required = {
        "source_id",
        "member_id",
        "grid_label",
        "institution_id",
        "preferred_member",
        "has_sftlf",
        "sftlf_zstore",
        "has_areacella",
        "areacella_zstore",
    }

    missing = (
        required
        -
        set(
            inventory.columns
        )
    )

    if missing:

        raise RuntimeError(
            "Inventory missing required columns: "
            f"{sorted(missing)}"
        )

    inventory = inventory.copy()

    for column in [
        "source_id",
        "member_id",
        "grid_label",
        "institution_id",
    ]:

        inventory[
            column
        ] = (
            inventory[
                column
            ]
            .astype(str)
            .str.strip()
        )

    return inventory


def preferred_inventory_row(
    inventory,
    model,
):

    rows = inventory.loc[
        inventory[
            "source_id"
        ]
        ==
        model
    ].copy()

    if rows.empty:

        return None

    preferred = rows.loc[
        rows[
            "preferred_member"
        ].map(
            as_bool
        )
    ]

    if not preferred.empty:

        return preferred.iloc[
            0
        ]

    return rows.iloc[
        0
    ]


# =============================================================================
# PANGEO CATALOGUE
# =============================================================================


def load_pangeo_catalog():

    print()
    print(
        "Reading public Pangeo CMIP6 catalogue..."
    )

    catalog = pd.read_csv(
        PANGEO_CATALOG_URL
    )

    required = {
        "source_id",
        "experiment_id",
        "member_id",
        "table_id",
        "variable_id",
        "grid_label",
        "zstore",
    }

    missing = (
        required
        -
        set(
            catalog.columns
        )
    )

    if missing:

        raise RuntimeError(
            "Pangeo catalogue missing columns: "
            f"{sorted(missing)}"
        )

    return catalog


# =============================================================================
# ZARR ACCESS
# =============================================================================


def open_zarr_dataset(
    zstore,
):

    return xr.open_zarr(
        zstore,
        consolidated=True,
        storage_options={
            "token": "anon",
        },
    )


# =============================================================================
# CATALOGUE LOOKUP / TIME COVERAGE
# =============================================================================


def candidate_rows(
    catalog,
    model,
    experiment,
    member,
    grid_label,
    table_id,
):

    subset = catalog.loc[
        (
            catalog[
                "source_id"
            ]
            ==
            model
        )
        &
        (
            catalog[
                "experiment_id"
            ]
            ==
            experiment
        )
        &
        (
            catalog[
                "member_id"
            ].astype(str)
            ==
            member
        )
        &
        (
            catalog[
                "table_id"
            ]
            ==
            table_id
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
                "grid_label"
            ].astype(str)
            ==
            grid_label
        )
    ].copy()

    if (
        not subset.empty
        and
        "version" in subset.columns
    ):

        subset[
            "_version"
        ] = subset[
            "version"
        ].astype(str)

        subset = subset.sort_values(
            "_version",
            ascending=False,
        )

    return subset


def get_time_year_bounds(
    zstore,
):

    ds = open_zarr_dataset(
        zstore
    )

    try:

        if (
            "time" not in ds.coords
            or
            ds.sizes.get(
                "time",
                0,
            )
            ==
            0
        ):

            return None

        first_year = int(
            ds[
                "time"
            ]
            .dt.year
            .isel(
                time=0
            )
            .load()
            .item()
        )

        last_year = int(
            ds[
                "time"
            ]
            .dt.year
            .isel(
                time=-1
            )
            .load()
            .item()
        )

        return (
            first_year,
            last_year,
        )

    finally:

        ds.close()


def find_covering_store(
    catalog,
    model,
    experiment,
    member,
    grid_label,
    table_id,
    start_year,
    end_year,
):

    rows = candidate_rows(
        catalog=catalog,
        model=model,
        experiment=experiment,
        member=member,
        grid_label=grid_label,
        table_id=table_id,
    )

    if rows.empty:

        return None

    for _, row in rows.iterrows():

        zstore = str(
            row[
                "zstore"
            ]
        )

        try:

            bounds = get_time_year_bounds(
                zstore
            )

        except Exception as exc:

            print(
                f"    failed {table_id} store: "
                f"{type(exc).__name__}"
            )

            continue

        if bounds is None:

            continue

        first_year, last_year = bounds

        if (
            first_year
            <=
            start_year
            and
            last_year
            >=
            end_year
        ):

            return {
                "zstore":
                    zstore,

                "first_year":
                    first_year,

                "last_year":
                    last_year,
            }

    return None


# =============================================================================
# GRID ALIGNMENT / AREA WEIGHTS
# =============================================================================


def target_horizontal_field(
    target,
):

    return target.isel(
        time=0,
        drop=True,
    )


def align_static_field(
    field,
    target,
):

    field = field.squeeze(
        drop=True
    )

    target2d = target_horizontal_field(
        target
    )

    if set(
        field.dims
    ) == set(
        target2d.dims
    ):

        field = field.transpose(
            *target2d.dims
        )

    elif (
        len(
            field.dims
        )
        ==
        len(
            target2d.dims
        )
        and
        tuple(
            field.sizes[
                dim
            ]
            for dim in field.dims
        )
        ==
        tuple(
            target2d.sizes[
                dim
            ]
            for dim in target2d.dims
        )
    ):

        rename = {
            old:
                new
            for old, new in zip(
                field.dims,
                target2d.dims,
            )
        }

        field = field.rename(
            rename
        )

    else:

        raise RuntimeError(
            "Static field cannot be aligned to tas grid.\n"
            f"Static dims: {field.dims}\n"
            f"Target dims: {target2d.dims}"
        )

    coordinate_updates = {}

    for dim in target2d.dims:

        if (
            dim in target2d.coords
            and
            target2d[
                dim
            ].dims
            ==
            (
                dim,
            )
        ):

            coordinate_updates[
                dim
            ] = target2d[
                dim
            ]

    if coordinate_updates:

        field = field.assign_coords(
            coordinate_updates
        )

    return field


def approximate_relative_area(
    target,
):

    target2d = target_horizontal_field(
        target
    )

    if "lat" not in target2d.coords:

        raise RuntimeError(
            "Latitude unavailable for area fallback."
        )

    latitude = target2d[
        "lat"
    ]

    relative_area = np.cos(
        np.deg2rad(
            latitude
        )
    )

    relative_area = xr.where(
        relative_area
        >
        0,
        relative_area,
        0,
    )

    return relative_area.broadcast_like(
        target2d
    )


def load_areacella(
    inventory_row,
    target,
):

    if as_bool(
        inventory_row[
            "has_areacella"
        ]
    ):

        area_store = str(
            inventory_row[
                "areacella_zstore"
            ]
        )

        if (
            area_store
            and
            area_store.lower()
            not in {
                "nan",
                "none",
            }
        ):

            area_ds = open_zarr_dataset(
                area_store
            )

            try:

                area = (
                    area_ds[
                        "areacella"
                    ]
                    .squeeze(
                        drop=True
                    )
                    .load()
                )

            finally:

                area_ds.close()

            return align_static_field(
                area,
                target,
            )

    print(
        "    WARNING: areacella unavailable; "
        "using cosine-latitude weights for GWL."
    )

    return approximate_relative_area(
        target
    )


def load_land_fields(
    inventory_row,
    target,
):

    if not as_bool(
        inventory_row[
            "has_sftlf"
        ]
    ):

        raise RuntimeError(
            f"{inventory_row['source_id']} lacks sftlf."
        )

    sftlf_ds = open_zarr_dataset(
        str(
            inventory_row[
                "sftlf_zstore"
            ]
        )
    )

    try:

        sftlf = (
            sftlf_ds[
                "sftlf"
            ]
            .squeeze(
                drop=True
            )
            .load()
        )

    finally:

        sftlf_ds.close()

    sftlf = align_static_field(
        sftlf,
        target,
    )

    area = load_areacella(
        inventory_row,
        target,
    )

    land = (
        sftlf
        >=
        LAND_FRACTION_THRESHOLD
    )

    weight = (
        area
        *
        sftlf
        /
        100.0
    ).where(
        land
    )

    return (
        land,
        weight,
    )


# =============================================================================
# TEMPERATURE / GLOBAL ANNUAL MEAN
# =============================================================================


def to_celsius(
    da,
):

    units = str(
        da.attrs.get(
            "units",
            "",
        )
    ).lower()

    if (
        units
        in {
            "k",
            "kelvin",
        }
        or
        "kelvin"
        in units
    ):

        output = (
            da
            -
            273.15
        )

        output.attrs[
            "units"
        ] = "degC"

        return output

    return da


def spatial_weighted_mean_timeseries(
    tas,
    area,
):

    spatial_dims = tuple(
        dim
        for dim in tas.dims
        if dim
        !=
        "time"
    )

    numerator = (
        tas
        *
        area
    ).sum(
        spatial_dims,
        skipna=True,
    )

    denominator = (
        area
        .where(
            np.isfinite(
                tas
            )
        )
        .sum(
            spatial_dims,
            skipna=True,
        )
    )

    return (
        numerator
        /
        denominator
    )


def annual_global_mean(
    tas,
    area,
):

    monthly_global = spatial_weighted_mean_timeseries(
        tas,
        area,
    )

    days = (
        tas[
            "time"
        ]
        .dt.days_in_month
        .astype(
            np.float64
        )
    )

    annual_weighted_sum = (
        monthly_global
        *
        days
    ).groupby(
        "time.year"
    ).sum(
        "time",
        skipna=True,
    )

    annual_day_sum = (
        days
        .groupby(
            "time.year"
        )
        .sum(
            "time"
        )
    )

    nmonths = (
        xr.ones_like(
            monthly_global,
            dtype=np.int16,
        )
        .groupby(
            "time.year"
        )
        .sum(
            "time"
        )
    )

    annual = (
        annual_weighted_sum
        /
        annual_day_sum
    ).where(
        nmonths
        ==
        12
    )

    return annual.compute()


def combine_annual_series(
    historical_annual,
    future_annual,
):

    hist = historical_annual.sel(
        year=slice(
            GWL_BASE_START_YEAR,
            HISTORICAL_END_YEAR,
        )
    )

    fut = future_annual.sel(
        year=slice(
            SSP_START_YEAR,
            SSP_END_YEAR,
        )
    )

    combined = xr.concat(
        [
            hist,
            fut,
        ],
        dim="year",
    )

    # Defensive duplicate removal, although historical and SSP2-4.5
    # should meet cleanly at 2014/2015.
    years = np.asarray(
        combined[
            "year"
        ].values,
        dtype=int,
    )

    _, unique_indices = np.unique(
        years,
        return_index=True,
    )

    unique_indices = np.sort(
        unique_indices
    )

    return combined.isel(
        year=unique_indices
    )


def select_gwl_window(
    historical_annual,
    future_annual,
    target_gwl,
):

    baseline_period = historical_annual.sel(
        year=slice(
            GWL_BASE_START_YEAR,
            GWL_BASE_END_YEAR,
        )
    )

    baseline_years = np.asarray(
        baseline_period[
            "year"
        ].values,
        dtype=int,
    )

    if (
        baseline_years.size
        !=
        GWL_BASE_NYEARS
        or
        not np.array_equal(
            baseline_years,
            np.arange(
                GWL_BASE_START_YEAR,
                GWL_BASE_END_YEAR
                +
                1,
            ),
        )
    ):

        raise RuntimeError(
            "Historical Amon does not contain a complete "
            f"{GWL_BASE_START_YEAR}--{GWL_BASE_END_YEAR} "
            "baseline."
        )

    baseline_values = np.asarray(
        baseline_period.values,
        dtype=float,
    )

    if not np.all(
        np.isfinite(
            baseline_values
        )
    ):

        raise RuntimeError(
            "Non-finite values occur in the "
            f"{GWL_BASE_START_YEAR}--{GWL_BASE_END_YEAR} "
            "GWL baseline."
        )

    baseline = float(
        np.mean(
            baseline_values
        )
    )

    combined = combine_annual_series(
        historical_annual,
        future_annual,
    )

    years = np.asarray(
        combined[
            "year"
        ].values,
        dtype=int,
    )

    values = np.asarray(
        combined.values,
        dtype=float,
    )

    records = []

    for index in range(
        len(
            years
        )
        -
        WINDOW_YEARS
        +
        1
    ):

        window_years = years[
            index:
            index
            +
            WINDOW_YEARS
        ]

        window_values = values[
            index:
            index
            +
            WINDOW_YEARS
        ]

        if len(
            window_years
        ) != WINDOW_YEARS:

            continue

        if not np.all(
            np.diff(
                window_years
            )
            ==
            1
        ):

            continue

        if not np.all(
            np.isfinite(
                window_values
            )
        ):

            continue

        # Exclude windows entirely inside the GWL baseline itself.
        # This is mostly defensive; +2 C cannot occur there.
        if int(
            window_years[
                -1
            ]
        ) <= GWL_BASE_END_YEAR:

            continue

        window_global_mean = float(
            np.mean(
                window_values
            )
        )

        warming = (
            window_global_mean
            -
            baseline
        )

        records.append(
            {
                "window_start_year":
                    int(
                        window_years[
                            0
                        ]
                    ),

                "window_end_year":
                    int(
                        window_years[
                            -1
                        ]
                    ),

                "window_center_year":
                    0.5
                    *
                    (
                        float(
                            window_years[
                                0
                            ]
                        )
                        +
                        float(
                            window_years[
                                -1
                            ]
                        )
                    ),

                "window_global_mean_tas_C":
                    window_global_mean,

                "global_warming_C":
                    warming,

                "absolute_target_mismatch_C":
                    abs(
                        warming
                        -
                        target_gwl
                    ),
            }
        )

    if not records:

        raise RuntimeError(
            "No complete 30-year joined historical/SSP2-4.5 "
            "windows are available."
        )

    windows = (
        pd.DataFrame(
            records
        )
        .sort_values(
            [
                "absolute_target_mismatch_C",
                "window_start_year",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    best = windows.iloc[
        0
    ].to_dict()

    best[
        "gwl_baseline_start_year"
    ] = GWL_BASE_START_YEAR

    best[
        "gwl_baseline_end_year"
    ] = GWL_BASE_END_YEAR

    best[
        "gwl_baseline_global_mean_tas_C"
    ] = baseline

    return best


# =============================================================================
# DAILY STORE VALIDATION FOR SELECTED GWL WINDOW
# =============================================================================


def validate_daily_window(
    catalog,
    model,
    member,
    grid_label,
    start_year,
    end_year,
):

    historical_daily = find_covering_store(
        catalog=catalog,
        model=model,
        experiment="historical",
        member=member,
        grid_label=grid_label,
        table_id="day",
        start_year=EHD_HIST_START_YEAR,
        end_year=EHD_HIST_END_YEAR,
    )

    if historical_daily is None:

        return None, (
            "historical day tas does not span "
            f"{EHD_HIST_START_YEAR}--{EHD_HIST_END_YEAR}"
        )

    result = {
        "historical_day_zstore":
            historical_daily[
                "zstore"
            ],

        "gwl_historical_day_zstore":
            np.nan,

        "gwl_ssp245_day_zstore":
            np.nan,
    }

    if start_year <= HISTORICAL_END_YEAR:

        hist_window_end = min(
            end_year,
            HISTORICAL_END_YEAR,
        )

        historical_window_daily = find_covering_store(
            catalog=catalog,
            model=model,
            experiment="historical",
            member=member,
            grid_label=grid_label,
            table_id="day",
            start_year=start_year,
            end_year=hist_window_end,
        )

        if historical_window_daily is None:

            return None, (
                "historical day tas does not span GWL-window "
                f"segment {start_year}--{hist_window_end}"
            )

        result[
            "gwl_historical_day_zstore"
        ] = historical_window_daily[
            "zstore"
        ]

    if end_year >= SSP_START_YEAR:

        ssp_window_start = max(
            start_year,
            SSP_START_YEAR,
        )

        future_window_daily = find_covering_store(
            catalog=catalog,
            model=model,
            experiment="ssp245",
            member=member,
            grid_label=grid_label,
            table_id="day",
            start_year=ssp_window_start,
            end_year=end_year,
        )

        if future_window_daily is None:

            return None, (
                "SSP2-4.5 day tas does not span GWL-window "
                f"segment {ssp_window_start}--{end_year}"
            )

        result[
            "gwl_ssp245_day_zstore"
        ] = future_window_daily[
            "zstore"
        ]

    return (
        result,
        None,
    )


# =============================================================================
# DETERMINE MODEL-SPECIFIC +2 C WINDOWS
# =============================================================================


def determine_gwl_windows(
    catalog,
    inventory,
    models,
    target_gwl,
    tolerance,
):

    records = []

    print()
    print(
        "Determining model-specific 30-year GWL windows"
    )

    print(
        f"Reference: {GWL_BASE_START_YEAR}--{GWL_BASE_END_YEAR}"
    )

    print(
        f"Target: +{target_gwl:.2f} °C"
    )

    print(
        "-" * 78
    )

    for model in models:

        print()
        print(
            model
        )

        inventory_row = preferred_inventory_row(
            inventory,
            model,
        )

        if inventory_row is None:

            records.append(
                {
                    "source_id":
                        model,

                    "status":
                        "missing_inventory",
                }
            )

            continue

        member = str(
            inventory_row[
                "member_id"
            ]
        )

        grid_label = str(
            inventory_row[
                "grid_label"
            ]
        )

        historical_monthly = find_covering_store(
            catalog=catalog,
            model=model,
            experiment="historical",
            member=member,
            grid_label=grid_label,
            table_id="Amon",
            start_year=GWL_BASE_START_YEAR,
            end_year=HISTORICAL_END_YEAR,
        )

        future_monthly = find_covering_store(
            catalog=catalog,
            model=model,
            experiment="ssp245",
            member=member,
            grid_label=grid_label,
            table_id="Amon",
            start_year=SSP_START_YEAR,
            end_year=SSP_END_YEAR,
        )

        if historical_monthly is None:

            print(
                "  missing historical Amon tas covering "
                f"{GWL_BASE_START_YEAR}--{HISTORICAL_END_YEAR}"
            )

            records.append(
                {
                    "source_id":
                        model,

                    "member_id":
                        member,

                    "grid_label":
                        grid_label,

                    "status":
                        "missing_historical_Amon",
                }
            )

            continue

        if future_monthly is None:

            print(
                "  missing SSP2-4.5 Amon tas covering "
                f"{SSP_START_YEAR}--{SSP_END_YEAR}"
            )

            records.append(
                {
                    "source_id":
                        model,

                    "member_id":
                        member,

                    "grid_label":
                        grid_label,

                    "status":
                        "missing_ssp245_Amon",
                }
            )

            continue

        historical_ds = open_zarr_dataset(
            historical_monthly[
                "zstore"
            ]
        )

        future_ds = open_zarr_dataset(
            future_monthly[
                "zstore"
            ]
        )

        try:

            historical_tas = to_celsius(
                historical_ds[
                    "tas"
                ].sel(
                    time=slice(
                        f"{GWL_BASE_START_YEAR}-01-01",
                        f"{HISTORICAL_END_YEAR}-12-31",
                    )
                )
            )

            future_tas = to_celsius(
                future_ds[
                    "tas"
                ].sel(
                    time=slice(
                        f"{SSP_START_YEAR}-01-01",
                        f"{SSP_END_YEAR}-12-31",
                    )
                )
            )

            area = load_areacella(
                inventory_row,
                historical_tas,
            )

            historical_annual = annual_global_mean(
                historical_tas,
                area,
            )

            future_annual = annual_global_mean(
                future_tas,
                area,
            )

            best = select_gwl_window(
                historical_annual=historical_annual,
                future_annual=future_annual,
                target_gwl=target_gwl,
            )

        except Exception as exc:

            print(
                "  GWL calculation failed: "
                f"{type(exc).__name__}: {exc}"
            )

            records.append(
                {
                    "source_id":
                        model,

                    "institution_id":
                        str(
                            inventory_row[
                                "institution_id"
                            ]
                        ),

                    "member_id":
                        member,

                    "grid_label":
                        grid_label,

                    "status":
                        "gwl_calculation_failed",

                    "error":
                        repr(
                            exc
                        ),
                }
            )

            historical_ds.close()
            future_ds.close()
            gc.collect()

            continue

        finally:

            try:
                historical_ds.close()
            except Exception:
                pass

            try:
                future_ds.close()
            except Exception:
                pass

        mismatch = float(
            best[
                "absolute_target_mismatch_C"
            ]
        )

        attained = (
            mismatch
            <=
            tolerance
        )

        start_year = int(
            best[
                "window_start_year"
            ]
        )

        end_year = int(
            best[
                "window_end_year"
            ]
        )

        print(
            f"  selected {start_year}--{end_year}: "
            f"GWL={best['global_warming_C']:.3f} °C "
            f"(mismatch={mismatch:.3f} °C)"
        )

        status = (
            "ok"
            if attained
            else
            "target_not_attained_within_tolerance"
        )

        record = {
            "source_id":
                model,

            "institution_id":
                str(
                    inventory_row[
                        "institution_id"
                    ]
                ),

            "member_id":
                member,

            "grid_label":
                grid_label,

            "target_gwl_C":
                target_gwl,

            "gwl_tolerance_C":
                tolerance,

            "gwl_reference":
                f"{GWL_BASE_START_YEAR}-{GWL_BASE_END_YEAR}",

            "ehd_reference":
                f"{EHD_HIST_START_YEAR}-{EHD_HIST_END_YEAR}",

            **best,

            "status":
                status,

            "has_sftlf":
                as_bool(
                    inventory_row[
                        "has_sftlf"
                    ]
                ),

            "sftlf_zstore":
                inventory_row[
                    "sftlf_zstore"
                ],

            "has_areacella":
                as_bool(
                    inventory_row[
                        "has_areacella"
                    ]
                ),

            "areacella_zstore":
                inventory_row[
                    "areacella_zstore"
                ],

            "historical_Amon_zstore":
                historical_monthly[
                    "zstore"
                ],

            "ssp245_Amon_zstore":
                future_monthly[
                    "zstore"
                ],
        }

        if attained:

            daily_info, reason = validate_daily_window(
                catalog=catalog,
                model=model,
                member=member,
                grid_label=grid_label,
                start_year=start_year,
                end_year=end_year,
            )

            if daily_info is None:

                record[
                    "status"
                ] = "missing_daily_coverage"

                record[
                    "daily_coverage_reason"
                ] = reason

                print(
                    f"  daily coverage rejected: {reason}"
                )

            else:

                record.update(
                    daily_info
                )

        records.append(
            record
        )

        gc.collect()

    windows = pd.DataFrame(
        records
    )

    windows.to_csv(
        WINDOWS_CSV,
        index=False,
    )

    return windows


# =============================================================================
# HISTORICAL WARM SEASON / THRESHOLD
# =============================================================================


def calculate_warm_season_start(
    historical_tas,
):

    monthly_sum = (
        historical_tas
        .groupby(
            "time.month"
        )
        .sum(
            "time",
            skipna=True,
        )
    )

    monthly_count = (
        historical_tas
        .groupby(
            "time.month"
        )
        .count(
            "time"
        )
    )

    candidates = []

    for start_month in range(
        1,
        13
    ):

        months = [
            start_month,
            (
                start_month
                %
                12
            )
            +
            1,
            (
                (
                    start_month
                    +
                    1
                )
                %
                12
            )
            +
            1,
        ]

        season_sum = (
            monthly_sum
            .sel(
                month=months
            )
            .sum(
                "month",
                skipna=True,
            )
        )

        season_count = (
            monthly_count
            .sel(
                month=months
            )
            .sum(
                "month",
                skipna=True,
            )
        )

        season_mean = (
            season_sum
            /
            season_count
        )

        candidates.append(
            season_mean.expand_dims(
                season_start=[
                    start_month
                ]
            )
        )

    all_seasons = xr.concat(
        candidates,
        dim="season_start",
    )

    warm_index = (
        all_seasons
        .fillna(
            -np.inf
        )
        .argmax(
            "season_start"
        )
    )

    season_start = (
        warm_index
        +
        1
    ).astype(
        np.int16
    )

    return season_start.compute()


def local_season_mask(
    tas,
    season_start,
):

    month = tas[
        "time"
    ].dt.month

    month1 = season_start

    month2 = (
        season_start
        %
        12
    ) + 1

    month3 = (
        (
            season_start
            +
            1
        )
        %
        12
    ) + 1

    return (
        (
            month
            ==
            month1
        )
        |
        (
            month
            ==
            month2
        )
        |
        (
            month
            ==
            month3
        )
    )


def historical_p95(
    seasonal_historical,
):

    chunks = {
        "time": -1,
    }

    for dim in seasonal_historical.dims:

        if dim == "time":

            continue

        chunks[
            dim
        ] = min(
            QUANTILE_SPATIAL_CHUNK,
            seasonal_historical.sizes[
                dim
            ],
        )

    threshold = (
        seasonal_historical
        .chunk(
            chunks
        )
        .quantile(
            0.95,
            dim="time",
            skipna=True,
        )
    )

    if "quantile" in threshold.dims:

        threshold = threshold.squeeze(
            "quantile",
            drop=True,
        )

    return threshold.compute()


# =============================================================================
# GWL DAILY WINDOW ASSEMBLY
# =============================================================================


def open_selected_gwl_daily(
    row,
):

    start_year = int(
        row[
            "window_start_year"
        ]
    )

    end_year = int(
        row[
            "window_end_year"
        ]
    )

    segments = []
    datasets = []

    try:

        if start_year <= HISTORICAL_END_YEAR:

            historical_store = str(
                row[
                    "gwl_historical_day_zstore"
                ]
            )

            if (
                not historical_store
                or
                historical_store.lower()
                in {
                    "nan",
                    "none",
                }
            ):

                raise RuntimeError(
                    "Selected GWL window requires historical "
                    "daily data but no validated store is present."
                )

            historical_ds = open_zarr_dataset(
                historical_store
            )

            datasets.append(
                historical_ds
            )

            historical_end = min(
                end_year,
                HISTORICAL_END_YEAR,
            )

            historical_segment = to_celsius(
                historical_ds[
                    "tas"
                ].sel(
                    time=slice(
                        f"{start_year}-01-01",
                        f"{historical_end}-12-31",
                    )
                )
            )

            if historical_segment.sizes.get(
                "time",
                0,
            ) == 0:

                raise RuntimeError(
                    "Historical GWL-window daily segment is empty."
                )

            segments.append(
                historical_segment
            )

        if end_year >= SSP_START_YEAR:

            future_store = str(
                row[
                    "gwl_ssp245_day_zstore"
                ]
            )

            if (
                not future_store
                or
                future_store.lower()
                in {
                    "nan",
                    "none",
                }
            ):

                raise RuntimeError(
                    "Selected GWL window requires SSP2-4.5 "
                    "daily data but no validated store is present."
                )

            future_ds = open_zarr_dataset(
                future_store
            )

            datasets.append(
                future_ds
            )

            future_start = max(
                start_year,
                SSP_START_YEAR,
            )

            future_segment = to_celsius(
                future_ds[
                    "tas"
                ].sel(
                    time=slice(
                        f"{future_start}-01-01",
                        f"{end_year}-12-31",
                    )
                )
            )

            if future_segment.sizes.get(
                "time",
                0,
            ) == 0:

                raise RuntimeError(
                    "SSP2-4.5 GWL-window daily segment is empty."
                )

            segments.append(
                future_segment
            )

        if not segments:

            raise RuntimeError(
                "No daily segments were assembled for selected GWL window."
            )

        if len(
            segments
        ) == 1:

            selected = segments[
                0
            ]

        else:

            # ``segments`` are DataArray objects. ``data_vars`` is a
            # Dataset-only concat option in the xarray version used by the
            # cloud environment, so do not pass it here. The historical and
            # SSP2-4.5 segments share the same native horizontal grid.
            selected = xr.concat(
                segments,
                dim="time",
                coords="minimal",
                compat="override",
                join="override",
            )

            # Historical ends in 2014 and SSP2-4.5 begins in 2015, but sort
            # explicitly so the selected 30-year series is chronologically
            # ordered even if catalogue metadata are unusual.
            selected = selected.sortby("time")

        # Keep backing datasets open until calculation completes.
        return (
            selected,
            datasets,
        )

    except Exception:

        for ds in datasets:

            try:
                ds.close()
            except Exception:
                pass

        raise


# =============================================================================
# EXACT DECOMPOSITION
# =============================================================================


def weighted_mean_2d(
    field,
    weight,
    mask=None,
):

    if mask is not None:

        field = field.where(
            mask
        )

        effective_weight = weight.where(
            mask
        )

    else:

        effective_weight = weight

    dims = tuple(
        field.dims
    )

    numerator = (
        field
        *
        effective_weight
    ).sum(
        dims,
        skipna=True,
    )

    denominator = (
        effective_weight
        .where(
            np.isfinite(
                field
            )
        )
        .sum(
            dims,
            skipna=True,
        )
    )

    return (
        numerator
        /
        denominator
    )


def latitude_2d(
    field,
):

    if "lat" not in field.coords:

        raise RuntimeError(
            "Latitude coordinate not found."
        )

    return field[
        "lat"
    ].broadcast_like(
        field
    )


def calculate_decomposition(
    historical_tas,
    gwl_tas,
    land,
    weight,
):

    season_start = calculate_warm_season_start(
        historical_tas
    )

    historical_mask = local_season_mask(
        historical_tas,
        season_start,
    )

    gwl_mask = local_season_mask(
        gwl_tas,
        season_start,
    )

    T0 = historical_tas.where(
        historical_mask
    )

    T1 = gwl_tas.where(
        gwl_mask
    )

    u = historical_p95(
        T0
    )

    mu0 = T0.mean(
        "time",
        skipna=True,
    )

    mu1 = T1.mean(
        "time",
        skipna=True,
    )

    delta_mu = (
        mu1
        -
        mu0
    )

    B0 = (
        EHD_DAYS
        *
        (
            T0
            -
            u
        )
        .clip(
            min=0
        )
        .mean(
            "time",
            skipna=True,
        )
    )

    Bstar = (
        EHD_DAYS
        *
        (
            T0
            +
            delta_mu
            -
            u
        )
        .clip(
            min=0
        )
        .mean(
            "time",
            skipna=True,
        )
    )

    B1 = (
        EHD_DAYS
        *
        (
            T1
            -
            u
        )
        .clip(
            min=0
        )
        .mean(
            "time",
            skipna=True,
        )
    )

    exceedance_probability = (
        (
            T0
            >
            u
        )
        .where(
            historical_mask
        )
        .mean(
            "time",
            skipna=True,
        )
    )

    I = (
        EHD_DAYS
        *
        delta_mu
        *
        exceedance_probability
    )

    R = (
        Bstar
        -
        B0
        -
        I
    )

    D = (
        B1
        -
        Bstar
    )

    deltaB = (
        B1
        -
        B0
    )

    closure = (
        deltaB
        -
        I
        -
        R
        -
        D
    )

    fields = {
        "delta_mu":
            delta_mu.where(
                land
            ),

        "B0":
            B0.where(
                land
            ),

        "Bstar":
            Bstar.where(
                land
            ),

        "B1":
            B1.where(
                land
            ),

        "deltaB":
            deltaB.where(
                land
            ),

        "I":
            I.where(
                land
            ),

        "R":
            R.where(
                land
            ),

        "D":
            D.where(
                land
            ),

        "closure":
            closure.where(
                land
            ),
    }

    global_variables = {}

    for variable in [
        "delta_mu",
        "B0",
        "Bstar",
        "B1",
        "deltaB",
        "I",
        "R",
        "D",
    ]:

        global_variables[
            variable
        ] = weighted_mean_2d(
            fields[
                variable
            ],
            weight,
        )

    global_variables[
        "max_abs_closure"
    ] = (
        np.abs(
            fields[
                "closure"
            ]
        )
        .max(
            skipna=True
        )
    )

    global_dataset = xr.Dataset(
        global_variables
    )

    latitude = latitude_2d(
        fields[
            "deltaB"
        ]
    )

    regional_datasets = []

    for region_index, (
        region_name,
        lower,
        upper,
    ) in enumerate(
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
                    lower
                )
                &
                (
                    latitude
                    <=
                    upper
                )
            )

        else:

            region_mask = (
                (
                    latitude
                    >=
                    lower
                )
                &
                (
                    latitude
                    <
                    upper
                )
            )

        region_variables = {}

        for variable in [
            "delta_mu",
            "B0",
            "deltaB",
            "I",
            "R",
            "D",
        ]:

            region_variables[
                variable
            ] = weighted_mean_2d(
                fields[
                    variable
                ],
                weight,
                mask=region_mask,
            )

        regional_datasets.append(
            xr.Dataset(
                region_variables
            ).expand_dims(
                region=[
                    region_name
                ]
            )
        )

    regional_dataset = xr.concat(
        regional_datasets,
        dim="region",
    )

    (
        computed_global,
        computed_regional,
    ) = dask_compute(
        global_dataset,
        regional_dataset,
    )

    global_result = {
        variable:
            float(
                computed_global[
                    variable
                ].values
            )
        for variable in [
            "delta_mu",
            "B0",
            "Bstar",
            "B1",
            "deltaB",
            "I",
            "R",
            "D",
            "max_abs_closure",
        ]
    }

    regional_records = []

    for region_value in computed_regional[
        "region"
    ].values:

        region_name = str(
            region_value
        )

        record = {
            "region":
                region_name
        }

        for variable in [
            "delta_mu",
            "B0",
            "deltaB",
            "I",
            "R",
            "D",
        ]:

            record[
                variable
            ] = float(
                computed_regional[
                    variable
                ]
                .sel(
                    region=region_value
                )
                .values
            )

        regional_records.append(
            record
        )

    return (
        global_result,
        regional_records,
    )


# =============================================================================
# PROCESS ONE MODEL
# =============================================================================


def process_model(
    row,
):

    model = str(
        row[
            "source_id"
        ]
    )

    member = str(
        row[
            "member_id"
        ]
    )

    start_year = int(
        row[
            "window_start_year"
        ]
    )

    end_year = int(
        row[
            "window_end_year"
        ]
    )

    print()
    print(
        "-" * 78
    )

    print(
        f"{model} | {member} | "
        f"GWL window={start_year}--{end_year} | "
        f"GWL={float(row['global_warming_C']):.3f} °C "
        f"relative to {GWL_BASE_START_YEAR}--{GWL_BASE_END_YEAR}"
    )

    print(
        "-" * 78
    )

    historical_ds = open_zarr_dataset(
        str(
            row[
                "historical_day_zstore"
            ]
        )
    )

    gwl_datasets = []

    try:

        historical_tas = to_celsius(
            historical_ds[
                "tas"
            ].sel(
                time=slice(
                    EHD_HIST_START,
                    EHD_HIST_END,
                )
            )
        )

        if historical_tas.sizes.get(
            "time",
            0,
        ) == 0:

            raise RuntimeError(
                "Historical EHD reference selection is empty."
            )

        gwl_tas, gwl_datasets = open_selected_gwl_daily(
            row
        )

        if gwl_tas.sizes.get(
            "time",
            0,
        ) == 0:

            raise RuntimeError(
                "Selected GWL daily period is empty."
            )

        print(
            f"Historical EHD days: "
            f"{historical_tas.sizes['time']}"
        )

        print(
            f"GWL-window days:     "
            f"{gwl_tas.sizes['time']}"
        )

        land, weight = load_land_fields(
            row,
            historical_tas,
        )

        (
            global_result,
            regional_records,
        ) = calculate_decomposition(
            historical_tas=historical_tas,
            gwl_tas=gwl_tas,
            land=land,
            weight=weight,
        )

    finally:

        historical_ds.close()

        for ds in gwl_datasets:

            try:
                ds.close()
            except Exception:
                pass

    metadata = {
        "source_id":
            model,

        "institution_id":
            str(
                row[
                    "institution_id"
                ]
            ),

        "member_id":
            member,

        "grid_label":
            str(
                row[
                    "grid_label"
                ]
            ),

        "window_start_year":
            start_year,

        "window_end_year":
            end_year,

        "window_center_year":
            float(
                row[
                    "window_center_year"
                ]
            ),

        "target_gwl_C":
            float(
                row[
                    "target_gwl_C"
                ]
            ),

        "global_warming_C":
            float(
                row[
                    "global_warming_C"
                ]
            ),

        "absolute_target_mismatch_C":
            float(
                row[
                    "absolute_target_mismatch_C"
                ]
            ),

        "gwl_baseline_start_year":
            GWL_BASE_START_YEAR,

        "gwl_baseline_end_year":
            GWL_BASE_END_YEAR,

        "ehd_reference_start_year":
            EHD_HIST_START_YEAR,

        "ehd_reference_end_year":
            EHD_HIST_END_YEAR,
    }

    global_result.update(
        metadata
    )

    global_result[
        "shift_response"
    ] = (
        global_result[
            "I"
        ]
        +
        global_result[
            "R"
        ]
    )

    if global_result[
        "shift_response"
    ] != 0:

        global_result[
            "recruitment_share_shift_pct"
        ] = (
            100.0
            *
            global_result[
                "R"
            ]
            /
            global_result[
                "shift_response"
            ]
        )

    else:

        global_result[
            "recruitment_share_shift_pct"
        ] = np.nan

    for record in regional_records:

        record.update(
            metadata
        )

        record[
            "shift_response"
        ] = (
            record[
                "I"
            ]
            +
            record[
                "R"
            ]
        )

        if record[
            "shift_response"
        ] != 0:

            record[
                "recruitment_share_shift_pct"
            ] = (
                100.0
                *
                record[
                    "R"
                ]
                /
                record[
                    "shift_response"
                ]
            )

        else:

            record[
                "recruitment_share_shift_pct"
            ] = np.nan

    print(
        f"Land warm-season Delta mu = "
        f"{global_result['delta_mu']:.3f} °C"
    )

    print(
        f"DeltaB                    = "
        f"{global_result['deltaB']:.3f} °C d"
    )

    print(
        f"I                         = "
        f"{global_result['I']:.3f} °C d"
    )

    print(
        f"R                         = "
        f"{global_result['R']:.3f} °C d"
    )

    print(
        f"D                         = "
        f"{global_result['D']:.3f} °C d"
    )

    print(
        f"R/(I+R)                   = "
        f"{global_result['recruitment_share_shift_pct']:.1f}%"
    )

    print(
        f"closure                   = "
        f"{global_result['max_abs_closure']:.3e} °C d"
    )

    return (
        global_result,
        regional_records,
    )


# =============================================================================
# RUN / CHECKPOINT / RESUME
# =============================================================================


def run_decomposition(
    windows,
    resume,
):

    eligible = windows.loc[
        windows[
            "status"
        ]
        ==
        "ok"
    ].copy()

    if eligible.empty:

        raise RuntimeError(
            "No models are eligible for the corrected "
            "common-GWL decomposition."
        )

    valid_models = set(
        eligible[
            "source_id"
        ].astype(str)
    )

    global_records = []
    regional_records = []
    completed = set()

    if (
        resume
        and
        GLOBAL_CSV.exists()
    ):

        old_global = pd.read_csv(
            GLOBAL_CSV
        )

        old_global = old_global.loc[
            old_global[
                "source_id"
            ]
            .astype(str)
            .isin(
                valid_models
            )
        ].copy()

        # Only retain outputs explicitly produced with the corrected
        # pre-industrial baseline.
        if "gwl_baseline_start_year" in old_global.columns:

            old_global = old_global.loc[
                (
                    old_global[
                        "gwl_baseline_start_year"
                    ]
                    ==
                    GWL_BASE_START_YEAR
                )
                &
                (
                    old_global[
                        "gwl_baseline_end_year"
                    ]
                    ==
                    GWL_BASE_END_YEAR
                )
            ].copy()

        else:

            old_global = old_global.iloc[
                0:0
            ].copy()

        global_records = old_global.to_dict(
            orient="records"
        )

        completed = set(
            old_global[
                "source_id"
            ].astype(str)
        )

        if REGIONAL_CSV.exists():

            old_regional = pd.read_csv(
                REGIONAL_CSV
            )

            old_regional = old_regional.loc[
                old_regional[
                    "source_id"
                ]
                .astype(str)
                .isin(
                    completed
                )
            ].copy()

            regional_records = old_regional.to_dict(
                orient="records"
            )

        print()
        print(
            f"Resume mode: {len(completed)} "
            "corrected GWL models retained."
        )

    for _, row in eligible.iterrows():

        model = str(
            row[
                "source_id"
            ]
        )

        if model in completed:

            print(
                f"Skipping completed {model}"
            )

            continue

        global_result, regional_result = process_model(
            row
        )

        global_records.append(
            global_result
        )

        regional_records.extend(
            regional_result
        )

        pd.DataFrame(
            global_records
        ).to_csv(
            GLOBAL_CSV,
            index=False,
        )

        pd.DataFrame(
            regional_records
        ).to_csv(
            REGIONAL_CSV,
            index=False,
        )

        completed.add(
            model
        )

        gc.collect()

    return (
        pd.DataFrame(
            global_records
        ),
        pd.DataFrame(
            regional_records
        ),
    )


# =============================================================================
# SUMMARY / QA
# =============================================================================


def distribution_summary(
    values,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(
            values
        )
    ]

    if values.size == 0:

        return {
            "q10": np.nan,
            "q25": np.nan,
            "median": np.nan,
            "q75": np.nan,
            "q90": np.nan,
            "mean": np.nan,
        }

    return {
        "q10":
            float(
                np.percentile(
                    values,
                    10,
                )
            ),

        "q25":
            float(
                np.percentile(
                    values,
                    25,
                )
            ),

        "median":
            float(
                np.median(
                    values
                )
            ),

        "q75":
            float(
                np.percentile(
                    values,
                    75,
                )
            ),

        "q90":
            float(
                np.percentile(
                    values,
                    90,
                )
            ),

        "mean":
            float(
                np.mean(
                    values
                )
            ),
    }


def make_summary(
    global_df,
    regional_df,
):

    records = []

    global_variables = [
        "global_warming_C",
        "delta_mu",
        "deltaB",
        "I",
        "R",
        "D",
        "shift_response",
        "recruitment_share_shift_pct",
    ]

    for variable in global_variables:

        records.append(
            {
                "scope":
                    "global_model_distribution",

                "region":
                    "Global land",

                "variable":
                    variable,

                **distribution_summary(
                    global_df[
                        variable
                    ]
                ),
            }
        )

    for region_name, _, _ in REGIONS:

        subset = regional_df.loc[
            regional_df[
                "region"
            ]
            ==
            region_name
        ]

        for variable in [
            "delta_mu",
            "deltaB",
            "I",
            "R",
            "D",
            "shift_response",
            "recruitment_share_shift_pct",
        ]:

            records.append(
                {
                    "scope":
                        "regional_model_distribution",

                    "region":
                        region_name,

                    "variable":
                        variable,

                    **distribution_summary(
                        subset[
                            variable
                        ]
                    ),
                }
            )

    summary = pd.DataFrame(
        records
    )

    summary.to_csv(
        SUMMARY_CSV,
        index=False,
    )

    return summary


def make_qa(
    windows,
    global_df,
    target_gwl,
    tolerance,
):

    achieved = global_df[
        "global_warming_C"
    ].to_numpy(
        dtype=float
    )

    mismatch = np.abs(
        achieved
        -
        target_gwl
    )

    closure = np.abs(
        global_df[
            "max_abs_closure"
        ].to_numpy(
            dtype=float
        )
    )

    qa = pd.DataFrame(
        [
            {
                "n_main_models":
                    int(
                        len(
                            windows
                        )
                    ),

                "n_models_eligible_for_GWL_decomposition":
                    int(
                        (
                            windows[
                                "status"
                            ]
                            ==
                            "ok"
                        ).sum()
                    ),

                "n_models_completed":
                    int(
                        len(
                            global_df
                        )
                    ),

                "gwl_baseline_start_year":
                    GWL_BASE_START_YEAR,

                "gwl_baseline_end_year":
                    GWL_BASE_END_YEAR,

                "ehd_reference_start_year":
                    EHD_HIST_START_YEAR,

                "ehd_reference_end_year":
                    EHD_HIST_END_YEAR,

                "target_gwl_C":
                    target_gwl,

                "gwl_tolerance_C":
                    tolerance,

                "minimum_achieved_gwl_C":
                    float(
                        np.nanmin(
                            achieved
                        )
                    ),

                "maximum_achieved_gwl_C":
                    float(
                        np.nanmax(
                            achieved
                        )
                    ),

                "maximum_target_mismatch_C":
                    float(
                        np.nanmax(
                            mismatch
                        )
                    ),

                "all_completed_models_within_tolerance":
                    bool(
                        np.nanmax(
                            mismatch
                        )
                        <=
                        tolerance
                    ),

                "minimum_window_start_year":
                    int(
                        global_df[
                            "window_start_year"
                        ].min()
                    ),

                "maximum_window_end_year":
                    int(
                        global_df[
                            "window_end_year"
                        ].max()
                    ),

                "maximum_absolute_decomposition_closure_error_Cday":
                    float(
                        np.nanmax(
                            closure
                        )
                    ),

                "all_closure_errors_below_1e-5_Cday":
                    bool(
                        np.nanmax(
                            closure
                        )
                        <
                        1.0e-5
                    ),
            }
        ]
    )

    qa.to_csv(
        QA_CSV,
        index=False,
    )

    return qa


# =============================================================================
# FIGURE
# =============================================================================


def signed_stacked_bars(
    ax,
    x,
    I,
    R,
    D,
    width=0.72,
):

    positive_bottom = np.zeros(
        len(
            x
        ),
        dtype=float,
    )

    negative_bottom = np.zeros(
        len(
            x
        ),
        dtype=float,
    )

    for values, color, label in [
        (
            I,
            I_COLOR,
            "Intensification",
        ),
        (
            R,
            R_COLOR,
            "Exceedance expansion",
        ),
        (
            D,
            D_COLOR,
            "Distribution-change residual",
        ),
    ]:

        values = np.asarray(
            values,
            dtype=float,
        )

        positive = np.where(
            values
            >=
            0,
            values,
            0,
        )

        negative = np.where(
            values
            <
            0,
            values,
            0,
        )

        ax.bar(
            x,
            positive,
            width=width,
            bottom=positive_bottom,
            color=color,
            edgecolor="white",
            linewidth=0.25,
            label=label,
        )

        ax.bar(
            x,
            negative,
            width=width,
            bottom=negative_bottom,
            color=color,
            edgecolor="white",
            linewidth=0.25,
        )

        positive_bottom += positive
        negative_bottom += negative


def make_figure(
    global_df,
    regional_df,
    target_gwl,
):

    set_publication_style()

    fig = plt.figure(
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        )
    )

    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[
            0.72,
            1.28,
        ],
        width_ratios=[
            1.55,
            1.0,
        ],
        hspace=0.48,
        wspace=0.30,
    )

    ax_a = fig.add_subplot(
        grid[
            0,
            :
        ]
    )

    ax_b = fig.add_subplot(
        grid[
            1,
            0
        ]
    )

    ax_c = fig.add_subplot(
        grid[
            1,
            1
        ]
    )

    # -------------------------------------------------------------------------
    # a. Selected +2 C windows
    # -------------------------------------------------------------------------

    window_df = (
        global_df
        .sort_values(
            [
                "window_center_year",
                "source_id",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    x = np.arange(
        len(
            window_df
        )
    )

    ax_a.scatter(
        x,
        window_df[
            "global_warming_C"
        ],
        s=21,
        facecolor="white",
        edgecolor="black",
        linewidth=0.7,
        zorder=3,
    )

    ax_a.axhline(
        target_gwl,
        color="0.45",
        linestyle="--",
        linewidth=0.8,
    )

    ax_a.set_xticks(
        x
    )

    ax_a.set_xticklabels(
        [
            f"{model}\n{int(start)}–{int(end)}"
            for model, start, end in zip(
                window_df[
                    "source_id"
                ],
                window_df[
                    "window_start_year"
                ],
                window_df[
                    "window_end_year"
                ],
            )
        ],
        rotation=58,
        ha="right",
    )

    achieved = window_df[
        "global_warming_C"
    ].to_numpy(
        dtype=float
    )

    ax_a.set_ylim(
        min(
            target_gwl
            -
            0.13,
            np.nanmin(
                achieved
            )
            -
            0.03,
        ),
        max(
            target_gwl
            +
            0.13,
            np.nanmax(
                achieved
            )
            +
            0.03,
        ),
    )

    ax_a.set_ylabel(
        "Global warming relative to\n"
        "1850–1900 (°C)",
        fontweight="bold",
    )

    ax_a.set_title(
        rf"Model-specific windows at ${target_gwl:.0f}^\circ$C global warming",
        loc="left",
        pad=4,
    )

    panel_label(
        ax_a,
        "a",
    )

    clean_axis(
        ax_a
    )

    # -------------------------------------------------------------------------
    # b. Global-land decomposition
    # -------------------------------------------------------------------------

    model_df = (
        global_df
        .sort_values(
            "deltaB"
        )
        .reset_index(
            drop=True
        )
    )

    x_model = np.arange(
        len(
            model_df
        )
    )

    signed_stacked_bars(
        ax=ax_b,
        x=x_model,
        I=model_df[
            "I"
        ],
        R=model_df[
            "R"
        ],
        D=model_df[
            "D"
        ],
    )

    ax_b.scatter(
        x_model,
        model_df[
            "deltaB"
        ],
        s=9,
        facecolor="black",
        edgecolor="black",
        linewidth=0.2,
        zorder=5,
        label=r"$\Delta B$",
    )

    ax_b.axhline(
        0,
        color="0.45",
        linewidth=0.7,
    )

    ax_b.set_xticks(
        x_model
    )

    ax_b.set_xticklabels(
        model_df[
            "source_id"
        ],
        rotation=70,
        ha="right",
    )

    ax_b.set_ylabel(
        r"EHD change ($^\circ$C d)",
        fontweight="bold",
    )

    ax_b.set_title(
        "Global-land decomposition",
        loc="left",
        pad=4,
    )

    panel_label(
        ax_b,
        "b",
    )

    clean_axis(
        ax_b
    )

    # -------------------------------------------------------------------------
    # c. Regional ensemble mean
    # -------------------------------------------------------------------------

    regional_mean = (
        regional_df
        .groupby(
            "region",
            as_index=False,
        )[
            [
                "deltaB",
                "I",
                "R",
                "D",
            ]
        ]
        .mean()
    )

    region_order = {
        region_name:
            index
        for index, (
            region_name,
            _,
            _,
        ) in enumerate(
            REGIONS
        )
    }

    regional_mean[
        "_order"
    ] = regional_mean[
        "region"
    ].map(
        region_order
    )

    regional_mean = regional_mean.sort_values(
        "_order"
    )

    x_region = np.arange(
        len(
            regional_mean
        )
    )

    signed_stacked_bars(
        ax=ax_c,
        x=x_region,
        I=regional_mean[
            "I"
        ],
        R=regional_mean[
            "R"
        ],
        D=regional_mean[
            "D"
        ],
        width=0.70,
    )

    ax_c.scatter(
        x_region,
        regional_mean[
            "deltaB"
        ],
        s=10,
        facecolor="black",
        edgecolor="black",
        linewidth=0.2,
        zorder=5,
    )

    ax_c.axhline(
        0,
        color="0.45",
        linewidth=0.7,
    )

    ax_c.set_xticks(
        x_region
    )

    ax_c.set_xticklabels(
        regional_mean[
            "region"
        ],
        rotation=34,
        ha="right",
    )

    ax_c.set_ylabel(
        r"EHD change ($^\circ$C d)",
        fontweight="bold",
    )

    ax_c.set_title(
        "Regional ensemble mean",
        loc="left",
        pad=4,
    )

    panel_label(
        ax_c,
        "c",
    )

    clean_axis(
        ax_c
    )

    handles, labels = ax_b.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(
            0.54,
            0.005,
        ),
    )

    fig.subplots_adjust(
        left=0.085,
        right=0.985,
        top=0.955,
        bottom=0.205,
    )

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


# =============================================================================
# CONSOLE SUMMARY
# =============================================================================


def print_final_summary(
    windows,
    global_df,
    regional_df,
    target_gwl,
):

    print()
    print(
        "=" * 78
    )

    print(
        "COMMON-GWL SUMMARY"
    )

    print(
        "=" * 78
    )

    print(
        f"GWL reference: "
        f"{GWL_BASE_START_YEAR}--{GWL_BASE_END_YEAR}"
    )

    print(
        f"Target GWL: "
        f"+{target_gwl:.2f} °C"
    )

    print(
        f"EHD reference: "
        f"{EHD_HIST_START_YEAR}--{EHD_HIST_END_YEAR}"
    )

    print(
        f"Models completed: "
        f"{len(global_df)} / {len(windows)}"
    )

    print(
        "Selected GWL-window range: "
        f"{int(global_df['window_start_year'].min())}--"
        f"{int(global_df['window_end_year'].max())}"
    )

    print(
        "Achieved GWL range: "
        f"{global_df['global_warming_C'].min():.3f}--"
        f"{global_df['global_warming_C'].max():.3f} °C"
    )

    print()
    print(
        "Global-land model distribution"
    )

    print(
        "------------------------------"
    )

    variables = [
        (
            "delta_mu",
            "Warm-season local Delta mu",
            "°C",
        ),
        (
            "deltaB",
            "DeltaB",
            "°C d",
        ),
        (
            "I",
            "Intensification",
            "°C d",
        ),
        (
            "R",
            "Exceedance expansion",
            "°C d",
        ),
        (
            "D",
            "Residual D",
            "°C d",
        ),
        (
            "recruitment_share_shift_pct",
            "R/(I+R)",
            "%",
        ),
    ]

    for variable, label, unit in variables:

        values = global_df[
            variable
        ].to_numpy(
            dtype=float
        )

        print(
            f"{label:28s} "
            f"q25={np.nanpercentile(values, 25):7.2f}  "
            f"median={np.nanmedian(values):7.2f}  "
            f"q75={np.nanpercentile(values, 75):7.2f}  "
            f"{unit}"
        )

    print()
    print(
        "Regional ensemble-mean decomposition"
    )

    print(
        "------------------------------------"
    )

    for region_name, _, _ in REGIONS:

        subset = regional_df.loc[
            regional_df[
                "region"
            ]
            ==
            region_name
        ]

        if subset.empty:

            continue

        print(
            f"{region_name:10s}  "
            f"DeltaB={subset['deltaB'].mean():6.1f}  "
            f"I={subset['I'].mean():6.1f}  "
            f"R={subset['R'].mean():6.1f}  "
            f"D={subset['D'].mean():6.1f}  "
            f"R/(I+R)="
            f"{subset['recruitment_share_shift_pct'].mean():5.1f}%"
        )


# =============================================================================
# MAIN
# =============================================================================


def main():

    args = parse_args()

    print()
    print(
        "=" * 78
    )

    print(
        "ROBUSTNESS 3/3 — COMMON GLOBAL WARMING LEVEL SENSITIVITY"
    )

    print(
        "=" * 78
    )

    print()
    print(
        f"GWL baseline: "
        f"{GWL_BASE_START_YEAR}--{GWL_BASE_END_YEAR}"
    )

    print(
        f"Target: +{args.target_gwl:.2f} °C"
    )

    print(
        f"Window length: {WINDOW_YEARS} years"
    )

    print(
        f"Tolerance: ±{args.gwl_tolerance:.2f} °C"
    )

    print(
        f"EHD threshold/reference period: "
        f"{EHD_HIST_START_YEAR}--{EHD_HIST_END_YEAR}"
    )

    models = load_main_models()

    print()
    print(
        f"Main-analysis models: "
        f"{len(models)}"
    )

    inventory = load_inventory(
        args.inventory
    )

    catalog = load_pangeo_catalog()

    windows = determine_gwl_windows(
        catalog=catalog,
        inventory=inventory,
        models=models,
        target_gwl=args.target_gwl,
        tolerance=args.gwl_tolerance,
    )

    print()
    print(
        "Window-selection status"
    )

    print(
        "-----------------------"
    )

    print(
        windows[
            "status"
        ]
        .value_counts(
            dropna=False
        )
        .to_string()
    )

    global_df, regional_df = run_decomposition(
        windows=windows,
        resume=args.resume,
    )

    for column in [
        "global_warming_C",
        "absolute_target_mismatch_C",
        "delta_mu",
        "B0",
        "Bstar",
        "B1",
        "deltaB",
        "I",
        "R",
        "D",
        "shift_response",
        "recruitment_share_shift_pct",
        "max_abs_closure",
    ]:

        if column in global_df.columns:

            global_df[
                column
            ] = pd.to_numeric(
                global_df[
                    column
                ],
                errors="coerce",
            )

    for column in [
        "delta_mu",
        "B0",
        "deltaB",
        "I",
        "R",
        "D",
        "shift_response",
        "recruitment_share_shift_pct",
    ]:

        if column in regional_df.columns:

            regional_df[
                column
            ] = pd.to_numeric(
                regional_df[
                    column
                ],
                errors="coerce",
            )

    make_summary(
        global_df=global_df,
        regional_df=regional_df,
    )

    qa = make_qa(
        windows=windows,
        global_df=global_df,
        target_gwl=args.target_gwl,
        tolerance=args.gwl_tolerance,
    )

    make_figure(
        global_df=global_df,
        regional_df=regional_df,
        target_gwl=args.target_gwl,
    )

    print_final_summary(
        windows=windows,
        global_df=global_df,
        regional_df=regional_df,
        target_gwl=args.target_gwl,
    )

    print()
    print(
        "QA"
    )

    print(
        "--"
    )

    print(
        f"Models eligible: "
        f"{int(qa['n_models_eligible_for_GWL_decomposition'].iloc[0])}"
    )

    print(
        f"Models completed: "
        f"{int(qa['n_models_completed'].iloc[0])}"
    )

    print(
        f"Maximum GWL mismatch: "
        f"{qa['maximum_target_mismatch_C'].iloc[0]:.4f} °C"
    )

    print(
        "Maximum decomposition closure error: "
        f"{qa['maximum_absolute_decomposition_closure_error_Cday'].iloc[0]:.3e} "
        "°C d"
    )

    print()
    print(
        "=" * 78
    )

    print(
        "OUTPUTS"
    )

    print(
        "=" * 78
    )

    for path in [
        WINDOWS_CSV,
        GLOBAL_CSV,
        REGIONAL_CSV,
        SUMMARY_CSV,
        QA_CSV,
        OUTPUT_PNG,
        OUTPUT_PDF,
    ]:

        print(
            path
        )


if __name__ == "__main__":

    main()
