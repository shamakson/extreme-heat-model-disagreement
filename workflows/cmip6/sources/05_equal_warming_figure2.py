#!/usr/bin/env python3
"""
05_equal_warming_figure2.py

MAIN FIGURE 2
=============

Paper:
    "Sub-threshold temperature structure explains climate-model spread
     in future extreme-heat burden"

SCIENTIFIC QUESTION
-------------------
If every climate model is subjected to exactly the same uniform
temperature increase, do their extreme-heat burdens still diverge
because their historical temperature distributions differ?

EXPERIMENT
----------
For each model and native-grid land cell:

    historical threshold:
        u = local historical warm-season P95

    standardized warming:
        delta = 0, 0.5, 1, 1.5, 2, 3, 4 degC

    burden:
        B(delta) = 92 E[(T + delta - u)+]

    burden increase:
        DeltaB(delta) = B(delta) - B(0)

    existing-extreme intensification:
        I(delta) = 92 * delta * P(T > u)

    historical sub-threshold recruitment:
        R(delta) = DeltaB(delta) - I(delta)

Thus, because the historical distribution is translated without
changing its shape:

        DeltaB = I + R

There is no future distribution-change residual D in this controlled
experiment.

FIGURE 2 PANELS
---------------
a. Multimodel median DeltaB under identical +1 degC warming
b. Intermodel IQR in DeltaB under identical +1 degC warming
c. Growth in intermodel spread from +1 to +4 degC
d. Global-land model response curves DeltaB(delta)
e. Recruitment-only response curves R(delta)
f. Local cross-model relationship between historical R1 and
   standardized burden response at +1, +2 and +4 degC

SCIENTIFIC INTERPRETATION
-------------------------
Panels a-c:
    Where equal warming produces large burden and where models
    disagree despite identical warming.

Panels d-e:
    Whether model divergence grows nonlinearly with warming and
    whether that divergence is associated with recruitment from
    historical sub-threshold temperatures.

Panel f:
    Whether historical near-threshold occupancy retains information
    about standardized burden response as progressively deeper
    portions of the historical distribution are recruited.

INPUTS
------
cmip6_inventory/cmip6_tas_historical_ssp245_inventory.csv

diagnostics/historical/
    *_historical_diagnostics.nc

OUTPUT MODEL DIAGNOSTICS
------------------------
diagnostics/equal_warming/
    <model>_<member>_<grid>_equal_warming.nc

FIGURE OUTPUTS
--------------
figures/main/Fig2_equal_warming_response.png
figures/main/Fig2_equal_warming_response.pdf

ENSEMBLE OUTPUTS
----------------
diagnostics/ensemble/Fig2_common_grid_equal_warming.nc
diagnostics/ensemble/Fig2_model_response_curves.csv
diagnostics/ensemble/Fig2_local_R1_response_correlations.csv
diagnostics/ensemble/Fig2_equal_warming_QA.csv

USAGE
-----
Compute every missing model and make Figure 2:

    python 05_equal_warming_figure2.py --compute --all

Plot only from existing equal-warming diagnostics:

    python 05_equal_warming_figure2.py --plot-only

One model:

    python 05_equal_warming_figure2.py --compute --model ACCESS-CM2

One manifest row:

    python 05_equal_warming_figure2.py --compute --index 0

Overwrite:

    python 05_equal_warming_figure2.py --compute --all --overwrite
"""

from __future__ import annotations

import argparse
import atexit
import gc
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from scipy.stats import spearmanr

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
except ImportError as exc:
    raise ImportError(
        "\nCartopy is required.\n\n"
        "Install with:\n"
        "    mamba install -c conda-forge cartopy\n"
    ) from exc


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

EQUAL_WARMING_DIR = Path(
    "diagnostics/equal_warming"
)

ENSEMBLE_DIR = Path(
    "diagnostics/ensemble"
)

FIGURE_DIR = Path(
    "figures/main"
)

EQUAL_WARMING_DIR.mkdir(
    parents=True,
    exist_ok=True,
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
    / "Fig2_equal_warming_response.png"
)

OUTPUT_PDF = (
    FIGURE_DIR
    / "Fig2_equal_warming_response.pdf"
)

OUTPUT_COMMON_GRID = (
    ENSEMBLE_DIR
    / "Fig2_common_grid_equal_warming.nc"
)

OUTPUT_CURVES = (
    ENSEMBLE_DIR
    / "Fig2_model_response_curves.csv"
)

OUTPUT_RHO = (
    ENSEMBLE_DIR
    / "Fig2_local_R1_response_correlations.csv"
)

OUTPUT_QA = (
    ENSEMBLE_DIR
    / "Fig2_equal_warming_QA.csv"
)


# ============================================================
# SCIENTIFIC CONFIGURATION
# ============================================================

START_DATE = "1985-01-01"
END_DATE = "2014-12-31"

SEASON_DAYS = 92.0

DELTAS = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
    ],
    dtype=float,
)

COMMON_GRID_RESOLUTION = 5.0

MIN_MODEL_FRACTION = 0.50
MIN_MODELS_ABSOLUTE = 8

MAX_B0_MATCH_ERROR = 1.0e-3
MAX_EXISTING_SHIFT_MATCH_ERROR = 1.0e-3
MAX_N_VALID_DIFFERENCE = 0

NUMERICAL_TOLERANCE = 1.0e-6

PNG_DPI = 600

FIGURE_WIDTH = 7.20
FIGURE_HEIGHT = 6.35


# ============================================================
# LAZY GOOGLE CLOUD FILESYSTEM
# ============================================================

_GCS = None


def get_gcs():
    """
    Construct a single anonymous synchronous Google Cloud filesystem.
    """

    global _GCS

    if _GCS is None:

        import gcsfs

        _GCS = gcsfs.GCSFileSystem(
            token="anon",
            access="read_only",
            asynchronous=False,
        )

    return _GCS


def close_gcs():
    """
    Explicit cleanup to reduce gcsfs/aiohttp event-loop shutdown noise.
    """

    global _GCS

    if _GCS is None:
        return

    session = getattr(
        _GCS,
        "_session",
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
    ):

        try:

            from fsspec import asyn

            loop = getattr(
                _GCS,
                "loop",
                None,
            )

            if loop is not None:

                asyn.sync(
                    loop,
                    session.close,
                    timeout=10,
                )

        except Exception:

            try:

                connector = getattr(
                    session,
                    "_connector",
                    None,
                )

                if connector is not None:

                    connector._close()

            except Exception:

                pass

    try:

        _GCS._session = None

    except Exception:

        pass

    _GCS = None


atexit.register(
    close_gcs
)


def open_cmip_zarr(zstore):
    """
    Open public CMIP6 cloud Zarr lazily.
    """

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
# PLOT STYLE
# ============================================================

def set_publication_style():

    mpl.rcParams.update(
        {
            "font.family":
                "sans-serif",

            "font.sans-serif":
                [
                    "Arial",
                    "Helvetica",
                    "DejaVu Sans",
                ],

            "font.size":
                7.2,

            "axes.labelsize":
                7.4,

            "axes.labelweight":
                "bold",

            "axes.titlesize":
                8.1,

            "axes.titleweight":
                "bold",

            "xtick.labelsize":
                6.3,

            "ytick.labelsize":
                6.3,

            "legend.fontsize":
                6.1,

            "axes.linewidth":
                0.62,

            "lines.linewidth":
                1.0,

            "patch.linewidth":
                0.5,

            "xtick.major.width":
                0.55,

            "ytick.major.width":
                0.55,

            "xtick.major.size":
                2.6,

            "ytick.major.size":
                2.6,

            "pdf.fonttype":
                42,

            "ps.fonttype":
                42,

            "savefig.bbox":
                "tight",

            "savefig.pad_inches":
                0.03,
        }
    )


# ============================================================
# GENERAL UTILITIES
# ============================================================

def safe_name(text):

    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(
            text
        ),
    )


def historical_filename(row):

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


def equal_warming_filename(row):

    return (
        EQUAL_WARMING_DIR
        /
        (
            f"{safe_name(row['source_id'])}_"
            f"{safe_name(row['member_id'])}_"
            f"{safe_name(row['grid_label'])}_"
            "equal_warming.nc"
        )
    )


def clean_axis(ax):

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
    x=-0.08,
    y=1.03,
):

    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=9.7,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def safe_max_abs_array(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    valid = np.isfinite(
        values
    )

    if not valid.any():

        return np.nan

    return float(
        np.max(
            np.abs(
                values[
                    valid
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
        values
    ).ravel()

    weights = np.asarray(
        weights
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
        / magnitude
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
        * magnitude
    )


# ============================================================
# TEMPERATURE UNITS
# ============================================================

def to_celsius(tas):
    """
    Convert CMIP tas to degrees Celsius.

    CMIP6 tas is normally Kelvin.
    """

    units = str(
        tas.attrs.get(
            "units",
            "",
        )
    ).strip().lower()

    if units in {
        "k",
        "kelvin",
        "degrees_k",
        "degree_k",
    }:

        out = (
            tas
            - 273.15
        )

        out.attrs = dict(
            tas.attrs
        )

        out.attrs[
            "units"
        ] = "degC"

        return out

    if (
        "celsius"
        in units
        or
        units in {
            "c",
            "degc",
            "degree_celsius",
            "degrees_celsius",
        }
    ):

        return tas

    raise ValueError(
        "Unrecognized tas units "
        f"{tas.attrs.get('units')!r}. "
        "Expected Kelvin or degrees Celsius."
    )


# ============================================================
# DIAGNOSTIC ALIGNMENT
# ============================================================

def align_static_field(
    da,
    spatial_dims,
    label,
):

    missing = [
        dim
        for dim in spatial_dims
        if dim not in da.dims
    ]

    if missing:

        raise ValueError(
            f"{label} missing spatial dimensions: "
            f"{missing}"
        )

    extra = [
        dim
        for dim in da.dims
        if dim not in spatial_dims
    ]

    if extra:

        raise ValueError(
            f"{label} contains unexpected dimensions: "
            f"{extra}"
        )

    return da.transpose(
        *spatial_dims
    )


def validate_spatial_coordinates(
    tas,
    field,
    spatial_dims,
    label,
):
    """
    Require exact dimension sizes and exact 1-D dimension coordinates
    where both arrays expose them.
    """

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
                f"{label}: size mismatch for {dim}: "
                f"tas={tas.sizes[dim]}, "
                f"field={field.sizes[dim]}"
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


# ============================================================
# COMPUTE ONE MODEL
# ============================================================

def compute_equal_warming_model(
    row,
    overwrite=False,
):
    """
    Perform the standardized warming experiment for one CMIP6 model.
    """

    source = str(
        row[
            "source_id"
        ]
    )

    output = equal_warming_filename(
        row
    )

    if (
        output.exists()
        and
        not overwrite
    ):

        print(
            f"{source}: existing equal-warming output found."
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
            f"Historical diagnostic missing for {source}:\n"
            f"  {historical_path}"
        )

    print()
    print(
        "=" * 72
    )

    print(
        f"EQUAL-WARMING EXPERIMENT: {source}"
    )

    print(
        "=" * 72
    )

    historical = None
    tas_ds = None

    try:

        # ====================================================
        # HISTORICAL COMPACT DIAGNOSTICS
        # ====================================================

        historical = xr.open_dataset(
            historical_path
        )

        # ====================================================
        # DAILY HISTORICAL TAS
        # ====================================================

        tas_ds = open_cmip_zarr(
            row[
                "historical_zstore"
            ]
        )

        if "tas" not in tas_ds:

            raise KeyError(
                "tas not present in historical Zarr."
            )

        tas = (
            tas_ds[
                "tas"
            ]
            .sel(
                time=slice(
                    START_DATE,
                    END_DATE,
                )
            )
        )

        if tas.sizes[
            "time"
        ] == 0:

            raise RuntimeError(
                "No historical tas data "
                "inside requested period."
            )

        tas = to_celsius(
            tas
        )

        spatial_dims = [
            dim
            for dim in tas.dims
            if dim != "time"
        ]

        if len(
            spatial_dims
        ) != 2:

            raise ValueError(
                f"Expected two horizontal dimensions; "
                f"found {spatial_dims}"
            )

        # ====================================================
        # STATIC HISTORICAL FIELDS
        # ====================================================

        threshold = align_static_field(
            historical[
                "p95"
            ],
            spatial_dims,
            "p95",
        )

        warm_start = align_static_field(
            historical[
                "warm_season_start_month"
            ],
            spatial_dims,
            "warm_season_start_month",
        )

        land_mask = align_static_field(
            historical[
                "land_mask"
            ],
            spatial_dims,
            "land_mask",
        )

        p_exceed = align_static_field(
            historical[
                "p_exceed"
            ],
            spatial_dims,
            "p_exceed",
        )

        b0_saved = align_static_field(
            historical[
                "B0"
            ],
            spatial_dims,
            "B0",
        )

        n_valid_saved = align_static_field(
            historical[
                "n_valid"
            ],
            spatial_dims,
            "n_valid",
        )

        r1 = align_static_field(
            historical[
                "R_1"
            ],
            spatial_dims,
            "R_1",
        )

        tail_width = align_static_field(
            historical[
                "p95_minus_p50"
            ],
            spatial_dims,
            "p95_minus_p50",
        )

        validate_spatial_coordinates(
            tas,
            threshold,
            spatial_dims,
            "historical diagnostics",
        )

        # Scientific fields were already masked by Script 01.
        good = (
            np.isfinite(
                threshold
            )
            &
            (
                land_mask
                == 1
            )
        )

        # ====================================================
        # LOCAL WARM-SEASON SAMPLE
        # ====================================================

        month = tas[
            "time"
        ].dt.month

        season_offset = (
            (
                month
                - warm_start
            )
            % 12
        )

        in_local_season = (
            season_offset
            < 3
        )

        sample = tas.where(
            in_local_season
            &
            good
        )

        # No full-time rechunk is needed because only reductions are
        # performed; unlike temporal quantiles, sums are chunk-safe.
        n_valid_calc = sample.count(
            dim="time"
        )

        denominator = n_valid_calc.where(
            n_valid_calc
            > 0
        )

        # ====================================================
        # STANDARDIZED BURDEN FOR ALL DELTAS
        # ====================================================

        burden_list = []

        for delta in DELTAS:

            shifted_excess = (
                sample
                + float(
                    delta
                )
                - threshold
            )

            positive_excess = shifted_excess.clip(
                min=0.0
            )

            burden = (
                SEASON_DAYS
                *
                positive_excess.sum(
                    dim="time",
                    skipna=True,
                )
                /
                denominator
            )

            burden = burden.where(
                good
            )

            burden = burden.expand_dims(
                delta=[
                    float(
                        delta
                    )
                ]
            )

            burden_list.append(
                burden
            )

        B = xr.concat(
            burden_list,
            dim="delta",
        )

        B = B.transpose(
            "delta",
            *spatial_dims,
        )

        # ====================================================
        # EXACT STANDARDIZED DECOMPOSITION
        # ====================================================

        B0_calc = B.sel(
            delta=0.0,
            drop=True,
        )

        delta_B = (
            B
            - B0_calc
        )

        intensity_list = []

        for delta in DELTAS:

            intensity = (
                SEASON_DAYS
                *
                float(
                    delta
                )
                *
                p_exceed
            )

            intensity = intensity.expand_dims(
                delta=[
                    float(
                        delta
                    )
                ]
            )

            intensity_list.append(
                intensity
            )

        intensification = xr.concat(
            intensity_list,
            dim="delta",
        ).transpose(
            "delta",
            *spatial_dims,
        )

        recruitment = (
            delta_B
            - intensification
        )

        recruitment_fraction = (
            100.0
            *
            recruitment
            /
            delta_B.where(
                delta_B
                > 0
            )
        )

        # delta = 0 has no response and therefore no meaningful fraction.
        recruitment_fraction = recruitment_fraction.where(
            delta_B
            > 0
        )

        # ====================================================
        # OUTPUT DATASET
        # ====================================================

        data_vars = {
            "B": B,

            "delta_B":
                delta_B,

            "intensification":
                intensification,

            "recruitment":
                recruitment,

            "recruitment_fraction_pct":
                recruitment_fraction,

            "n_valid_calc":
                n_valid_calc.astype(
                    np.int32
                ),

            "p95":
                threshold,

            "B0":
                b0_saved,

            "p_exceed":
                p_exceed,

            "R_1":
                r1,

            "p95_minus_p50":
                tail_width,

            "land_mask":
                land_mask,

            "warm_season_start_month":
                warm_start,
        }

        if "land_fraction" in historical:

            data_vars[
                "land_fraction"
            ] = align_static_field(
                historical[
                    "land_fraction"
                ],
                spatial_dims,
                "land_fraction",
            )

        if "cell_area" in historical:

            data_vars[
                "cell_area"
            ] = align_static_field(
                historical[
                    "cell_area"
                ],
                spatial_dims,
                "cell_area",
            )

        if "land_area" in historical:

            data_vars[
                "land_area"
            ] = align_static_field(
                historical[
                    "land_area"
                ],
                spatial_dims,
                "land_area",
            )

        out = xr.Dataset(
            data_vars
        )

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

                "historical_period":
                    (
                        f"{START_DATE} to "
                        f"{END_DATE}"
                    ),

                "experiment":
                    "historical uniform-temperature translation",

                "threshold_definition":
                    "local historical warm-season P95",

                "warm_season_definition":
                    "local climatologically warmest consecutive 3 months",

                "season_days_normalization":
                    float(
                        SEASON_DAYS
                    ),

                "description":
                    (
                        "Controlled equal-warming experiment. "
                        "The historical daily temperature distribution "
                        "is translated uniformly while the historical "
                        "threshold and distribution shape are fixed."
                    ),

                "decomposition":
                    (
                        "delta_B = intensification + recruitment"
                    ),

                "intensification_definition":
                    (
                        "92 * delta * historical P(T > u)"
                    ),

                "recruitment_definition":
                    (
                        "delta_B - intensification"
                    ),
            }
        )

        # ====================================================
        # COMPUTE
        # ====================================================

        print(
            "  Computing standardized shifts:",
            ", ".join(
                f"{d:g}"
                for d in DELTAS
            ),
            "°C",
        )

        out = out.compute()

        # ====================================================
        # QA: N_VALID
        # ====================================================

        good_np = np.isfinite(
            threshold.values
        )

        n_difference = (
            out[
                "n_valid_calc"
            ].values
            -
            n_valid_saved.values
        )

        if good_np.any():

            max_n_difference = int(
                np.nanmax(
                    np.abs(
                        n_difference[
                            good_np
                        ]
                    )
                )
            )

        else:

            max_n_difference = -1

        # ====================================================
        # QA: B0
        # ====================================================

        b0_error = safe_max_abs_array(
            (
                out[
                    "B"
                ]
                .sel(
                    delta=0.0
                )
                .values
                -
                b0_saved.values
            )
        )

        # ====================================================
        # QA: EXISTING SAVED SHIFTS
        # ====================================================

        existing_shift_errors = {}

        comparison_variables = {
            0.5:
                "B_shift_0p5",

            1.0:
                "B_shift_1",

            2.0:
                "B_shift_2",
        }

        for delta, variable in comparison_variables.items():

            if variable not in historical:

                continue

            reference = align_static_field(
                historical[
                    variable
                ],
                spatial_dims,
                variable,
            )

            error = safe_max_abs_array(
                (
                    out[
                        "B"
                    ]
                    .sel(
                        delta=delta
                    )
                    .values
                    -
                    reference.values
                )
            )

            existing_shift_errors[
                delta
            ] = error

        # ====================================================
        # QA: MONOTONICITY
        # ====================================================

        B_values = np.asarray(
            out[
                "B"
            ].values,
            dtype=float,
        )

        difference_along_delta = np.diff(
            B_values,
            axis=0,
        )

        valid_difference = np.isfinite(
            difference_along_delta
        )

        if valid_difference.any():

            minimum_increment = float(
                np.nanmin(
                    difference_along_delta[
                        valid_difference
                    ]
                )
            )

        else:

            minimum_increment = np.nan

        monotonic_ok = bool(
            np.isfinite(
                minimum_increment
            )
            and
            minimum_increment
            >=
            -NUMERICAL_TOLERANCE
        )

        # ====================================================
        # QA: RECRUITMENT NON-NEGATIVE
        # ====================================================

        recruitment_values = np.asarray(
            out[
                "recruitment"
            ]
            .sel(
                delta=DELTAS[
                    DELTAS
                    > 0
                ]
            )
            .values,
            dtype=float,
        )

        finite_recruitment = recruitment_values[
            np.isfinite(
                recruitment_values
            )
        ]

        if finite_recruitment.size:

            minimum_recruitment = float(
                np.min(
                    finite_recruitment
                )
            )

        else:

            minimum_recruitment = np.nan

        recruitment_ok = bool(
            np.isfinite(
                minimum_recruitment
            )
            and
            minimum_recruitment
            >=
            -NUMERICAL_TOLERANCE
        )

        # ====================================================
        # QA PASS
        # ====================================================

        shift_match_ok = all(
            (
                np.isfinite(
                    error
                )
                and
                error
                <=
                MAX_EXISTING_SHIFT_MATCH_ERROR
            )
            for error in existing_shift_errors.values()
        )

        qa_pass = bool(
            max_n_difference
            <=
            MAX_N_VALID_DIFFERENCE
            and
            np.isfinite(
                b0_error
            )
            and
            b0_error
            <=
            MAX_B0_MATCH_ERROR
            and
            shift_match_ok
            and
            monotonic_ok
            and
            recruitment_ok
        )

        out.attrs[
            "QA_pass"
        ] = int(
            qa_pass
        )

        out.attrs[
            "QA_max_n_valid_difference"
        ] = int(
            max_n_difference
        )

        out.attrs[
            "QA_max_B0_match_error_degC_day"
        ] = float(
            b0_error
        )

        out.attrs[
            "QA_minimum_B_increment_degC_day"
        ] = float(
            minimum_increment
        )

        out.attrs[
            "QA_minimum_recruitment_degC_day"
        ] = float(
            minimum_recruitment
        )

        for delta, error in existing_shift_errors.items():

            tag = str(
                delta
            ).replace(
                ".",
                "p",
            )

            out.attrs[
                f"QA_B_shift_{tag}_match_error"
            ] = float(
                error
            )

        # ====================================================
        # PRINT QA
        # ====================================================

        print(
            f"  n_valid max difference : "
            f"{max_n_difference}"
        )

        print(
            f"  B(0) match error       : "
            f"{b0_error:.3e} °C d"
        )

        for delta, error in existing_shift_errors.items():

            print(
                f"  B({delta:g}) match error     : "
                f"{error:.3e} °C d"
            )

        print(
            f"  minimum B increment    : "
            f"{minimum_increment:.3e} °C d"
        )

        print(
            f"  minimum recruitment    : "
            f"{minimum_recruitment:.3e} °C d"
        )

        print(
            f"  QA PASS                : "
            f"{qa_pass}"
        )

        if not qa_pass:

            raise RuntimeError(
                f"{source} failed equal-warming QA."
            )

        # ====================================================
        # VARIABLE ATTRIBUTES
        # ====================================================

        out[
            "B"
        ].attrs.update(
            {
                "long_name":
                    "standardized extreme heat burden",

                "units":
                    "degC day",
            }
        )

        out[
            "delta_B"
        ].attrs.update(
            {
                "long_name":
                    "increase in extreme heat burden "
                    "relative to historical climate",

                "units":
                    "degC day",
            }
        )

        out[
            "intensification"
        ].attrs.update(
            {
                "long_name":
                    "intensification of historical "
                    "above-threshold temperatures",

                "units":
                    "degC day",
            }
        )

        out[
            "recruitment"
        ].attrs.update(
            {
                "long_name":
                    "burden recruited from historical "
                    "sub-threshold temperatures",

                "units":
                    "degC day",
            }
        )

        out[
            "recruitment_fraction_pct"
        ].attrs.update(
            {
                "long_name":
                    "fraction of standardized burden increase "
                    "arising from recruitment",

                "units":
                    "%",
            }
        )

        out[
            "delta"
        ].attrs.update(
            {
                "long_name":
                    "uniform historical temperature shift",

                "units":
                    "degC",
            }
        )

        # ====================================================
        # SAVE
        # ====================================================

        encoding = {}

        for variable in out.data_vars:

            if np.issubdtype(
                out[
                    variable
                ].dtype,
                np.floating,
            ):

                dtype = (
                    "float64"
                    if variable
                    in {
                        "B",
                        "delta_B",
                        "intensification",
                        "recruitment",
                    }
                    else
                    "float32"
                )

                encoding[
                    variable
                ] = {
                    "zlib":
                        True,

                    "complevel":
                        4,

                    "dtype":
                        dtype,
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

        print(
            f"  Saved:\n"
            f"    {output}"
        )

        return {
            "source_id":
                source,

            "status":
                "computed",

            "output":
                str(
                    output
                ),

            "QA_pass":
                qa_pass,

            "B0_error":
                b0_error,

            "n_valid_difference":
                max_n_difference,
        }

    finally:

        if historical is not None:

            try:

                historical.close()

            except Exception:

                pass

        if tas_ds is not None:

            try:

                tas_ds.close()

            except Exception:

                pass

        gc.collect()


# ============================================================
# COMMON-GRID HELPERS
# ============================================================

def build_target_grid(
    resolution,
):

    nlat = int(
        round(
            180.0
            / resolution
        )
    )

    nlon = int(
        round(
            360.0
            / resolution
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
            + lat_edges[1:]
        )
    )

    lon_centers = (
        0.5
        *
        (
            lon_edges[:-1]
            + lon_edges[1:]
        )
    )

    return (
        lat_edges,
        lon_edges,
        lat_centers,
        lon_centers,
    )


def get_lon_lat(ds):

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
        or lon_name is None
    ):

        raise KeyError(
            "Latitude/longitude coordinates "
            "could not be identified."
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
    da,
):

    lat, lon = get_lon_lat(
        ds
    )

    if (
        lat.ndim == 1
        and
        lon.ndim == 1
        and
        da.ndim == 2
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

        if da.dims == (
            lon.dims[0],
            lat.dims[0],
        ):

            lon2d = lon2d.T
            lat2d = lat2d.T

        return (
            lat2d,
            lon2d,
        )

    lat_broadcast, _ = xr.broadcast(
        lat,
        da,
    )

    lon_broadcast, _ = xr.broadcast(
        lon,
        da,
    )

    lat_broadcast = (
        lat_broadcast
        .transpose(
            *da.dims
        )
    )

    lon_broadcast = (
        lon_broadcast
        .transpose(
            *da.dims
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

    if "land_mask" in ds:

        land = np.asarray(
            ds[
                "land_mask"
            ]
            .transpose(
                *template.dims
            )
            .values
        )

        weights = np.where(
            land
            == 1,
            weights,
            np.nan,
        )

    return weights


def aggregate_da_to_common(
    ds,
    da,
    lat_edges,
    lon_edges,
):
    """
    Area-weighted aggregation of one already-derived 2-D diagnostic.
    """

    if da.ndim != 2:

        raise ValueError(
            "Common-grid aggregation expects a 2-D field."
        )

    if "land_mask" in ds:

        land = ds[
            "land_mask"
        ].transpose(
            *da.dims
        )

        da = da.where(
            land
            == 1
        )

    values = np.asarray(
        da.values,
        dtype=float,
    )

    latitude, longitude = broadcast_lat_lon(
        ds,
        da,
    )

    weights = get_land_weights(
        ds,
        da,
    )

    longitude = (
        (
            longitude
            + 180.0
        )
        % 360.0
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
        - 1
    )

    nlon = (
        len(
            lon_edges
        )
        - 1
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
                )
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
        - 1
    )

    lon_index = (
        np.searchsorted(
            lon_edges,
            longitude,
            side="right",
        )
        - 1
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
        * nlon
        + lon_index
    )

    size = (
        nlat
        * nlon
    )

    summed_weights = np.bincount(
        flat_index,
        weights=weights,
        minlength=size,
    )

    weighted_sum = np.bincount(
        flat_index,
        weights=(
            values
            * weights
        ),
        minlength=size,
    )

    output = np.full(
        size,
        np.nan,
    )

    np.divide(
        weighted_sum,
        summed_weights,
        out=output,
        where=(
            summed_weights > 0
        ),
    )

    return (
        output.reshape(
            nlat,
            nlon,
        ),

        summed_weights.reshape(
            nlat,
            nlon,
        ),
    )


# ============================================================
# LOAD EQUAL-WARMING ENSEMBLE
# ============================================================

def load_equal_warming_ensemble():
    """
    Read all QA-passing per-model equal-warming outputs and construct
    model curves plus common-grid fields.
    """

    files = sorted(
        EQUAL_WARMING_DIR.glob(
            "*_equal_warming.nc"
        )
    )

    if not files:

        raise RuntimeError(
            "No equal-warming diagnostics exist.\n\n"
            "Run:\n"
            "    python 05_equal_warming_figure2.py "
            "--compute --all"
        )

    (
        lat_edges,
        lon_edges,
        lat_centers,
        lon_centers,
    ) = build_target_grid(
        COMMON_GRID_RESOLUTION
    )

    model_names = []

    delta_B_grids = []

    recruitment_grids = []

    r1_grids = []

    land_grids = []

    curve_records = []

    retained_files = []

    expected_deltas = None

    print()
    print(
        "=" * 72
    )

    print(
        "BUILDING FIGURE 2 ENSEMBLE"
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

            deltas = np.asarray(
                ds[
                    "delta"
                ].values,
                dtype=float,
            )

            if expected_deltas is None:

                expected_deltas = deltas

            elif not np.array_equal(
                deltas,
                expected_deltas,
            ):

                raise ValueError(
                    f"{source}: delta coordinate "
                    "does not match ensemble."
                )

            print(
                f"  {source}"
            )

            # ------------------------------------------------
            # Common-grid R1
            # ------------------------------------------------

            r1_grid, land_grid = aggregate_da_to_common(
                ds,
                ds[
                    "R_1"
                ],
                lat_edges,
                lon_edges,
            )

            # ------------------------------------------------
            # Common-grid standardized responses
            # ------------------------------------------------

            model_delta_B = []

            model_recruitment = []

            for delta in deltas:

                db_grid, _ = aggregate_da_to_common(
                    ds,
                    ds[
                        "delta_B"
                    ].sel(
                        delta=delta
                    ),
                    lat_edges,
                    lon_edges,
                )

                r_grid, _ = aggregate_da_to_common(
                    ds,
                    ds[
                        "recruitment"
                    ].sel(
                        delta=delta
                    ),
                    lat_edges,
                    lon_edges,
                )

                model_delta_B.append(
                    db_grid
                )

                model_recruitment.append(
                    r_grid
                )

            # ------------------------------------------------
            # Native-grid area-weighted median response curves
            # ------------------------------------------------

            template = ds[
                "R_1"
            ]

            weights = get_land_weights(
                ds,
                template,
            )

            for delta in deltas:

                db = ds[
                    "delta_B"
                ].sel(
                    delta=delta
                ).values

                recruit = ds[
                    "recruitment"
                ].sel(
                    delta=delta
                ).values

                curve_records.append(
                    {
                        "source_id":
                            source,

                        "delta":
                            float(
                                delta
                            ),

                        "delta_B_median":
                            weighted_quantile(
                                db,
                                weights,
                                0.50,
                            ),

                        "recruitment_median":
                            weighted_quantile(
                                recruit,
                                weights,
                                0.50,
                            ),
                    }
                )

            model_names.append(
                source
            )

            r1_grids.append(
                r1_grid
            )

            land_grids.append(
                land_grid
            )

            delta_B_grids.append(
                np.asarray(
                    model_delta_B
                )
            )

            recruitment_grids.append(
                np.asarray(
                    model_recruitment
                )
            )

            retained_files.append(
                path
            )

        finally:

            ds.close()

    if len(
        model_names
    ) < 3:

        raise RuntimeError(
            "Fewer than three QA-passing "
            "equal-warming models found."
        )

    curves = pd.DataFrame(
        curve_records
    )

    curves.to_csv(
        OUTPUT_CURVES,
        index=False,
    )

    return {
        "model_names":
            model_names,

        "deltas":
            expected_deltas,

        "delta_B":
            np.asarray(
                delta_B_grids,
                dtype=float,
            ),

        "recruitment":
            np.asarray(
                recruitment_grids,
                dtype=float,
            ),

        "R1":
            np.asarray(
                r1_grids,
                dtype=float,
            ),

        "land":
            np.asarray(
                land_grids,
                dtype=float,
            ),

        "curves":
            curves,

        "lat_edges":
            lat_edges,

        "lon_edges":
            lon_edges,

        "lat_centers":
            lat_centers,

        "lon_centers":
            lon_centers,

        "files":
            retained_files,
    }


# ============================================================
# LOCAL CROSS-MODEL R1-RESPONSE CORRELATIONS
# ============================================================

def local_cross_model_rho(
    r1_stack,
    response_stack,
    min_models,
):
    """
    At each common-grid location, correlate model-to-model historical
    R1 differences with model-to-model standardized response.

    This is a cross-model correlation at fixed geography, not a
    pooled spatial correlation.
    """

    n_models, nlat, nlon = r1_stack.shape

    result = np.full(
        (
            nlat,
            nlon,
        ),
        np.nan,
    )

    count = np.zeros(
        (
            nlat,
            nlon,
        ),
        dtype=np.int16,
    )

    for i in range(
        nlat
    ):

        for j in range(
            nlon
        ):

            x = r1_stack[
                :,
                i,
                j
            ]

            y = response_stack[
                :,
                i,
                j
            ]

            valid = (
                np.isfinite(
                    x
                )
                &
                np.isfinite(
                    y
                )
            )

            n = int(
                valid.sum()
            )

            count[
                i,
                j
            ] = n

            if n < min_models:

                continue

            if (
                np.nanstd(
                    x[
                        valid
                    ]
                )
                == 0
                or
                np.nanstd(
                    y[
                        valid
                    ]
                )
                == 0
            ):

                continue

            rho = spearmanr(
                x[
                    valid
                ],
                y[
                    valid
                ],
            ).statistic

            result[
                i,
                j
            ] = float(
                rho
            )

    return (
        result,
        count,
    )


def common_grid_area_weights(
    lat_centers,
    nlon,
):
    """
    Relative equal-angle cell-area weights for spatial summaries.

    Only relative weights are needed, so cos(latitude) is sufficient.
    """

    lat_weights = np.cos(
        np.deg2rad(
            lat_centers
        )
    )

    return np.repeat(
        lat_weights[
            :,
            None
        ],
        nlon,
        axis=1,
    )


# ============================================================
# MAP STYLE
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


def plot_common_grid_map(
    ax,
    field,
    lat_edges,
    lon_edges,
    cmap,
    vmin=None,
    vmax=None,
    norm=None,
):
    """
    Draw common-grid field with grey insufficient-coverage land.
    """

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
# FIGURE 2
# ============================================================

def make_figure2(
    ensemble,
):

    set_publication_style()

    model_names = ensemble[
        "model_names"
    ]

    deltas = ensemble[
        "deltas"
    ]

    delta_B = ensemble[
        "delta_B"
    ]

    recruitment = ensemble[
        "recruitment"
    ]

    r1_stack = ensemble[
        "R1"
    ]

    curves = ensemble[
        "curves"
    ]

    lat_edges = ensemble[
        "lat_edges"
    ]

    lon_edges = ensemble[
        "lon_edges"
    ]

    lat_centers = ensemble[
        "lat_centers"
    ]

    n_models = len(
        model_names
    )

    min_models = max(
        MIN_MODELS_ABSOLUTE,
        int(
            np.ceil(
                MIN_MODEL_FRACTION
                * n_models
            )
        ),
    )

    min_models = min(
        min_models,
        n_models,
    )

    # ========================================================
    # REQUIRED DELTAS
    # ========================================================

    def delta_index(
        value,
    ):

        matches = np.where(
            np.isclose(
                deltas,
                value
            )
        )[0]

        if len(
            matches
        ) != 1:

            raise ValueError(
                f"Required delta={value} not found."
            )

        return int(
            matches[
                0
            ]
        )

    i1 = delta_index(
        1.0
    )

    i2 = delta_index(
        2.0
    )

    i4 = delta_index(
        4.0
    )

    # ========================================================
    # COMMON-GRID MULTIMODEL STATISTICS
    # ========================================================

    response1 = delta_B[
        :,
        i1,
        :,
        :
    ]

    response4 = delta_B[
        :,
        i4,
        :,
        :
    ]

    model_count = np.sum(
        np.isfinite(
            response1
        ),
        axis=0,
    )

    robust = (
        model_count
        >= min_models
    )

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            category=RuntimeWarning,
        )

        median1 = np.nanmedian(
            response1,
            axis=0,
        )

        q25_1 = np.nanpercentile(
            response1,
            25,
            axis=0,
        )

        q75_1 = np.nanpercentile(
            response1,
            75,
            axis=0,
        )

        q25_4 = np.nanpercentile(
            response4,
            25,
            axis=0,
        )

        q75_4 = np.nanpercentile(
            response4,
            75,
            axis=0,
        )

    iqr1 = (
        q75_1
        - q25_1
    )

    iqr4 = (
        q75_4
        - q25_4
    )

    spread_growth = (
        iqr4
        - iqr1
    )

    median1 = np.where(
        robust,
        median1,
        np.nan,
    )

    iqr1 = np.where(
        robust,
        iqr1,
        np.nan,
    )

    spread_growth = np.where(
        robust,
        spread_growth,
        np.nan,
    )

    # ========================================================
    # LOCAL CROSS-MODEL R1 -> RESPONSE RELATIONSHIP
    # ========================================================

    rho_fields = []

    rho_records = []

    spatial_weights = common_grid_area_weights(
        lat_centers,
        len(
            ensemble[
                "lon_centers"
            ]
        ),
    )

    for target_delta, index in [
        (
            1.0,
            i1,
        ),
        (
            2.0,
            i2,
        ),
        (
            4.0,
            i4,
        ),
    ]:

        rho_field, paired_count = local_cross_model_rho(
            r1_stack=r1_stack,
            response_stack=delta_B[
                :,
                index,
                :,
                :
            ],
            min_models=min_models,
        )

        rho_fields.append(
            rho_field
        )

        finite = np.isfinite(
            rho_field
        )

        weights = np.where(
            finite,
            spatial_weights,
            np.nan,
        )

        summary = {
            "delta":
                target_delta,

            "n_common_grid_cells":
                int(
                    finite.sum()
                ),

            "rho_q10":
                weighted_quantile(
                    rho_field,
                    weights,
                    0.10,
                ),

            "rho_q25":
                weighted_quantile(
                    rho_field,
                    weights,
                    0.25,
                ),

            "rho_median":
                weighted_quantile(
                    rho_field,
                    weights,
                    0.50,
                ),

            "rho_q75":
                weighted_quantile(
                    rho_field,
                    weights,
                    0.75,
                ),

            "rho_q90":
                weighted_quantile(
                    rho_field,
                    weights,
                    0.90,
                ),
        }

        rho_records.append(
            summary
        )

    rho_summary = pd.DataFrame(
        rho_records
    )

    rho_summary.to_csv(
        OUTPUT_RHO,
        index=False,
    )

    # ========================================================
    # MODEL CURVES
    # ========================================================

    pivot_db = curves.pivot(
        index="source_id",
        columns="delta",
        values="delta_B_median",
    )

    pivot_recruit = curves.pivot(
        index="source_id",
        columns="delta",
        values="recruitment_median",
    )

    # Force plotting columns into DELTAS order.
    pivot_db = pivot_db.reindex(
        columns=deltas
    )

    pivot_recruit = pivot_recruit.reindex(
        columns=deltas
    )

    db_curves = pivot_db.to_numpy(
        dtype=float
    )

    recruitment_curves = pivot_recruit.to_numpy(
        dtype=float
    )

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            category=RuntimeWarning,
        )

        db_median = np.nanmedian(
            db_curves,
            axis=0,
        )

        db_q25 = np.nanpercentile(
            db_curves,
            25,
            axis=0,
        )

        db_q75 = np.nanpercentile(
            db_curves,
            75,
            axis=0,
        )

        recruit_median = np.nanmedian(
            recruitment_curves,
            axis=0,
        )

        recruit_q25 = np.nanpercentile(
            recruitment_curves,
            25,
            axis=0,
        )

        recruit_q75 = np.nanpercentile(
            recruitment_curves,
            75,
            axis=0,
        )

    # ========================================================
    # DISPLAY LIMITS
    # ========================================================

    finite_median1 = median1[
        np.isfinite(
            median1
        )
    ]

    median_vmax = nice_upper(
        np.nanpercentile(
            finite_median1,
            98,
        ),
        minimum=5.0,
    )

    finite_iqr1 = iqr1[
        np.isfinite(
            iqr1
        )
    ]

    iqr_vmax = nice_upper(
        np.nanpercentile(
            finite_iqr1,
            98,
        ),
        minimum=1.0,
    )

    finite_growth = spread_growth[
        np.isfinite(
            spread_growth
        )
    ]

    growth_abs = float(
        np.nanpercentile(
            np.abs(
                finite_growth
            ),
            98,
        )
    )

    growth_abs = nice_upper(
        growth_abs,
        minimum=1.0,
    )

    # ========================================================
    # FIGURE
    # ========================================================

    fig = plt.figure(
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        )
    )

    gs = fig.add_gridspec(
        nrows=2,
        ncols=3,
        height_ratios=[
            1.18,
            1.00,
        ],
        hspace=0.30,
        wspace=0.28,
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
        ],
        projection=projection,
    )

    ax_c = fig.add_subplot(
        gs[
            0,
            2
        ],
        projection=projection,
    )

    ax_d = fig.add_subplot(
        gs[
            1,
            0
        ]
    )

    ax_e = fig.add_subplot(
        gs[
            1,
            1
        ]
    )

    ax_f = fig.add_subplot(
        gs[
            1,
            2
        ]
    )

    # ========================================================
    # PANEL A
    # ========================================================

    mesh_a = plot_common_grid_map(
        ax=ax_a,
        field=median1,
        lat_edges=lat_edges,
        lon_edges=lon_edges,
        cmap=make_map_cmap(
            "inferno"
        ),
        vmin=0.0,
        vmax=median_vmax,
    )

    ax_a.set_title(
        "Standardized +1 °C response",
        pad=4,
        fontweight="bold",
    )

    panel_label(
        ax_a,
        "a",
        x=-0.02,
        y=1.03,
    )

    cb_a = fig.colorbar(
        mesh_a,
        ax=ax_a,
        orientation="horizontal",
        fraction=0.040,
        pad=0.022,
        extend="max",
    )

    cb_a.set_label(
        "EHD increase (°C d)",
        fontweight="bold",
        labelpad=2,
    )

    cb_a.outline.set_linewidth(
        0.45
    )

    cb_a.ax.tick_params(
        length=2,
        width=0.45,
        pad=1,
    )

    # ========================================================
    # PANEL B
    # ========================================================

    mesh_b = plot_common_grid_map(
        ax=ax_b,
        field=iqr1,
        lat_edges=lat_edges,
        lon_edges=lon_edges,
        cmap=make_map_cmap(
            "magma"
        ),
        vmin=0.0,
        vmax=iqr_vmax,
    )

    ax_b.set_title(
        "Model spread at +1 °C",
        pad=4,
        fontweight="bold",
    )

    panel_label(
        ax_b,
        "b",
        x=-0.02,
        y=1.03,
    )

    cb_b = fig.colorbar(
        mesh_b,
        ax=ax_b,
        orientation="horizontal",
        fraction=0.040,
        pad=0.022,
        extend="max",
    )

    cb_b.set_label(
        "Intermodel IQR (°C d)",
        fontweight="bold",
        labelpad=2,
    )

    cb_b.outline.set_linewidth(
        0.45
    )

    cb_b.ax.tick_params(
        length=2,
        width=0.45,
        pad=1,
    )

    # ========================================================
    # PANEL C
    # ========================================================

    growth_norm = TwoSlopeNorm(
        vmin=-growth_abs,
        vcenter=0.0,
        vmax=growth_abs,
    )

    mesh_c = plot_common_grid_map(
        ax=ax_c,
        field=spread_growth,
        lat_edges=lat_edges,
        lon_edges=lon_edges,
        cmap=make_map_cmap(
            "RdBu_r"
        ),
        norm=growth_norm,
    )

    ax_c.set_title(
        "Spread growth by +4 °C",
        pad=4,
        fontweight="bold",
    )

    panel_label(
        ax_c,
        "c",
        x=-0.02,
        y=1.03,
    )

    cb_c = fig.colorbar(
        mesh_c,
        ax=ax_c,
        orientation="horizontal",
        fraction=0.040,
        pad=0.022,
        extend="both",
    )

    cb_c.set_label(
        "IQR(+4 °C) − IQR(+1 °C) (°C d)",
        fontweight="bold",
        labelpad=2,
    )

    cb_c.outline.set_linewidth(
        0.45
    )

    cb_c.ax.tick_params(
        length=2,
        width=0.45,
        pad=1,
    )

    # ========================================================
    # PANEL D — TOTAL RESPONSE CURVES
    # ========================================================

    for row in db_curves:

        ax_d.plot(
            deltas,
            row,
            color="0.78",
            linewidth=0.45,
            alpha=0.35,
            zorder=1,
        )

    ax_d.fill_between(
        deltas,
        db_q25,
        db_q75,
        color="0.68",
        alpha=0.38,
        linewidth=0,
        zorder=2,
        label="Intermodel IQR",
    )

    ax_d.plot(
        deltas,
        db_median,
        color="black",
        linewidth=1.65,
        marker="o",
        markersize=3.8,
        zorder=3,
        label="Multimodel median",
    )

    ax_d.set_xlim(
        0,
        4,
    )

    ax_d.set_ylim(
        bottom=0,
    )

    ax_d.set_xticks(
        [
            0,
            1,
            2,
            3,
            4,
        ]
    )

    ax_d.set_xlabel(
        "Uniform historical temperature shift (°C)",
        fontweight="bold",
    )

    ax_d.set_ylabel(
        "Median EHD increase (°C d)",
        fontweight="bold",
    )

    ax_d.set_title(
        "Identical warming, different burden",
        loc="left",
        pad=5,
        fontweight="bold",
    )

    ax_d.legend(
        frameon=False,
        loc="upper left",
        handlelength=1.8,
    )

    clean_axis(
        ax_d
    )

    panel_label(
        ax_d,
        "d",
    )

    # ========================================================
    # PANEL E — RECRUITMENT CURVES
    # ========================================================

    for row in recruitment_curves:

        ax_e.plot(
            deltas,
            row,
            color="0.78",
            linewidth=0.45,
            alpha=0.35,
            zorder=1,
        )

    ax_e.fill_between(
        deltas,
        recruit_q25,
        recruit_q75,
        color="0.68",
        alpha=0.38,
        linewidth=0,
        zorder=2,
        label="Intermodel IQR",
    )

    ax_e.plot(
        deltas,
        recruit_median,
        color="black",
        linewidth=1.65,
        marker="o",
        markersize=3.8,
        zorder=3,
        label="Multimodel median",
    )

    ax_e.set_xlim(
        0,
        4,
    )

    ax_e.set_ylim(
        bottom=0,
    )

    ax_e.set_xticks(
        [
            0,
            1,
            2,
            3,
            4,
        ]
    )

    ax_e.set_xlabel(
        "Uniform historical temperature shift (°C)",
        fontweight="bold",
    )

    ax_e.set_ylabel(
        "Median recruited EHD (°C d)",
        fontweight="bold",
    )

    ax_e.set_title(
        "Recruitment drives nonlinearity",
        loc="left",
        pad=5,
        fontweight="bold",
    )

    ax_e.legend(
        frameon=False,
        loc="upper left",
        handlelength=1.8,
    )

    clean_axis(
        ax_e
    )

    panel_label(
        ax_e,
        "e",
    )

    # ========================================================
    # PANEL F — LOCAL CROSS-MODEL R1 INFORMATION
    # ========================================================

    x_positions = np.array(
        [
            1,
            2,
            3,
        ],
        dtype=float,
    )

    # 10-90 range.
    for x_position, (_, row) in zip(
        x_positions,
        rho_summary.iterrows(),
    ):

        ax_f.plot(
            [
                x_position,
                x_position,
            ],
            [
                row[
                    "rho_q10"
                ],
                row[
                    "rho_q90"
                ],
            ],
            color="0.62",
            linewidth=1.0,
            zorder=1,
        )

        # IQR.
        ax_f.plot(
            [
                x_position,
                x_position,
            ],
            [
                row[
                    "rho_q25"
                ],
                row[
                    "rho_q75"
                ],
            ],
            color="black",
            linewidth=4.0,
            solid_capstyle="round",
            zorder=2,
        )

        # Median.
        ax_f.scatter(
            x_position,
            row[
                "rho_median"
            ],
            s=34,
            facecolor="white",
            edgecolor="black",
            linewidth=1.0,
            zorder=3,
        )

    ax_f.axhline(
        0,
        color="0.80",
        linewidth=0.55,
        zorder=0,
    )

    ax_f.set_xticks(
        x_positions
    )

    ax_f.set_xticklabels(
        [
            "+1",
            "+2",
            "+4",
        ]
    )

    ax_f.set_xlim(
        0.6,
        3.4,
    )

    ax_f.set_ylim(
        -1.0,
        1.0,
    )

    ax_f.set_xlabel(
        "Uniform warming shift (°C)",
        fontweight="bold",
    )

    ax_f.set_ylabel(
        r"Local cross-model Spearman $\rho$",
        fontweight="bold",
    )

    ax_f.set_title(
        r"Historical $R_1$ retains response information",
        loc="left",
        pad=5,
        fontweight="bold",
    )

    clean_axis(
        ax_f
    )

    panel_label(
        ax_f,
        "f",
    )

    # ========================================================
    # SAVE
    # ========================================================

    fig.subplots_adjust(
        left=0.075,
        right=0.992,
        top=0.965,
        bottom=0.080,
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

    # ========================================================
    # SAVE COMMON-GRID ENSEMBLE
    # ========================================================

    rho_fields = np.asarray(
        rho_fields,
        dtype=float,
    )

    common = xr.Dataset(
        {
            "delta_B": (
                (
                    "model",
                    "delta",
                    "lat",
                    "lon",
                ),
                delta_B.astype(
                    np.float32
                ),
            ),

            "recruitment": (
                (
                    "model",
                    "delta",
                    "lat",
                    "lon",
                ),
                recruitment.astype(
                    np.float32
                ),
            ),

            "R1": (
                (
                    "model",
                    "lat",
                    "lon",
                ),
                r1_stack.astype(
                    np.float32
                ),
            ),

            "model_count_delta1": (
                (
                    "lat",
                    "lon",
                ),
                model_count.astype(
                    np.int16
                ),
            ),

            "delta_B_1_multimodel_median": (
                (
                    "lat",
                    "lon",
                ),
                median1.astype(
                    np.float32
                ),
            ),

            "delta_B_1_intermodel_IQR": (
                (
                    "lat",
                    "lon",
                ),
                iqr1.astype(
                    np.float32
                ),
            ),

            "spread_growth_1_to_4": (
                (
                    "lat",
                    "lon",
                ),
                spread_growth.astype(
                    np.float32
                ),
            ),

            "rho_R1_deltaB": (
                (
                    "rho_delta",
                    "lat",
                    "lon",
                ),
                rho_fields.astype(
                    np.float32
                ),
            ),
        },
        coords={
            "model":
                model_names,

            "delta":
                deltas,

            "rho_delta":
                [
                    1.0,
                    2.0,
                    4.0,
                ],

            "lat":
                lat_centers,

            "lon":
                ensemble[
                    "lon_centers"
                ],
        },
    )

    common.attrs.update(
        {
            "description":
                (
                    "Common-grid standardized equal-warming "
                    "historical response diagnostics."
                ),

            "common_grid_resolution_degrees":
                float(
                    COMMON_GRID_RESOLUTION
                ),

            "minimum_models":
                int(
                    min_models
                ),

            "note":
                (
                    "Daily temperature was not regridded. "
                    "Only derived diagnostics were aggregated "
                    "to the common grid."
                ),
        }
    )

    encoding = {}

    for variable in common.data_vars:

        if np.issubdtype(
            common[
                variable
            ].dtype,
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
                    "float32",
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

    common.to_netcdf(
        OUTPUT_COMMON_GRID,
        encoding=encoding,
    )

    common.close()

    # ========================================================
    # CONSOLE SUMMARY
    # ========================================================

    print()
    print(
        "=" * 72
    )

    print(
        "FIGURE 2 SUMMARY"
    )

    print(
        "=" * 72
    )

    print(
        f"Models plotted: "
        f"{n_models}"
    )

    print()

    print(
        "Global-land multimodel-median standardized response:"
    )

    for delta, response in zip(
        deltas,
        db_median,
    ):

        print(
            f"  +{delta:g} °C : "
            f"{response:.3f} °C d"
        )

    print()

    print(
        "Global-land multimodel-median recruited burden:"
    )

    for delta, response in zip(
        deltas,
        recruit_median,
    ):

        print(
            f"  +{delta:g} °C : "
            f"{response:.3f} °C d"
        )

    print()

    print(
        "Area-weighted spatial distribution of local "
        "cross-model rho(R1, standardized response):"
    )

    print(
        rho_summary.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.3f}",
        )
    )

    print()
    print(
        f"PNG:\n  {OUTPUT_PNG}"
    )

    print(
        f"PDF:\n  {OUTPUT_PDF}"
    )

    print(
        f"Common-grid diagnostics:\n"
        f"  {OUTPUT_COMMON_GRID}"
    )

    print(
        f"Model response curves:\n"
        f"  {OUTPUT_CURVES}"
    )

    print(
        f"Local R1-response correlations:\n"
        f"  {OUTPUT_RHO}"
    )


# ============================================================
# COMPUTATION SELECTION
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
                f"Model {args.model!r} "
                "not found in manifest."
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
                f"Index {args.index} outside "
                f"0..{len(manifest)-1}"
            )

        return manifest.iloc[
            [
                args.index
            ]
        ]

    if args.all:

        return manifest

    # Safe default: first model only.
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
            "Compute standardized equal-warming diagnostics "
            "and generate main Figure 2."
        )
    )

    parser.add_argument(
        "--manifest",
        default=str(
            MANIFEST
        ),
    )

    parser.add_argument(
        "--compute",
        action="store_true",
        help=(
            "Compute missing per-model equal-warming diagnostics."
        ),
    )

    parser.add_argument(
        "--plot-only",
        action="store_true",
        help=(
            "Skip cloud computation and plot from "
            "existing equal-warming diagnostics."
        ),
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "With --compute, process all manifest models."
        ),
    )

    parser.add_argument(
        "--model",
        default=None,
        help=(
            "With --compute, process one source_id."
        ),
    )

    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help=(
            "With --compute, process one zero-based manifest row."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if (
        args.compute
        and
        args.plot_only
    ):

        raise ValueError(
            "Choose either --compute or --plot-only, not both."
        )

    # ========================================================
    # COMPUTE
    # ========================================================

    qa_records = []

    if args.compute:

        manifest = pd.read_csv(
            args.manifest
        )

        if manifest.empty:

            raise RuntimeError(
                "CMIP6 manifest is empty."
            )

        selected = select_rows(
            manifest,
            args,
        )

        print()
        print(
            f"Models selected for computation: "
            f"{len(selected)}"
        )

        for _, row in selected.iterrows():

            try:

                record = compute_equal_warming_model(
                    row=row,
                    overwrite=args.overwrite,
                )

                qa_records.append(
                    record
                )

            except Exception as exc:

                print()
                print(
                    f"FAILED: "
                    f"{row['source_id']}"
                )

                print(
                    f"  {type(exc).__name__}: "
                    f"{exc}"
                )

                qa_records.append(
                    {
                        "source_id":
                            row[
                                "source_id"
                            ],

                        "status":
                            "failed",

                        "error":
                            (
                                f"{type(exc).__name__}: "
                                f"{exc}"
                            ),
                    }
                )

        close_gcs()

        gc.collect()

        if qa_records:

            pd.DataFrame(
                qa_records
            ).to_csv(
                OUTPUT_QA,
                index=False,
            )

    # ========================================================
    # PLOT
    # ========================================================

    close_gcs()

    ensemble = load_equal_warming_ensemble()

    make_figure2(
        ensemble
    )

    print()
    print(
        "=" * 72
    )

    print(
        "EQUAL-WARMING FIGURE 2 COMPLETE"
    )

    print(
        "=" * 72
    )


if __name__ == "__main__":

    try:

        main()

    finally:

        close_gcs()