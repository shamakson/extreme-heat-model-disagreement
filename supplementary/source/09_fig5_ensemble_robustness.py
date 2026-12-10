#!/usr/bin/env python3
"""
09_fig5_ensemble_robustness.py

SUPPLEMENTARY ROBUSTNESS ANALYSIS 1/3
=====================================

Tests whether the Figure 5 crossed variance partition is sensitive to
individual CMIP6 models or to groups of models from the same institution.

TESTS
-----
1. Leave-one-model-out (LOMO)

2. Leave-one-institution-out (LOIO)
   Institutions are obtained from:

       cmip6_tas_historical_ssp245_inventory.csv

   Only institutions represented by at least two models in the analysed
   ensemble are used for LOIO. Singleton institutions are already tested
   by LOMO and do not provide an additional grouped-dependence test.

IMPORTANT INTERPRETATION
------------------------
institution_id is used as a pragmatic model-dependence grouping.
It is NOT assumed to represent a complete CMIP6 model genealogy.

The analysis concerns the fully crossed SHIFT-ONLY experiment:

    S_ij = B_i(Delta_mu_j) - B_i(0)

It is NOT a decomposition of actual SSP2-4.5 DeltaB variance.

SUPPLEMENTARY FIGURE
--------------------
a. Global leave-one-model-out partition.
b. Regional historical-distribution contribution under
   leave-one-institution-out resampling.
c. Regional mean-warming contribution under
   leave-one-institution-out resampling.

The global LOIO results are retained in the output tables and console
summary but are not shown as a separate figure panel because they provide
the same qualitative result as the global LOMO test.

INPUTS
------
diagnostics/crossed_counterfactual/
    Fig5_historical_shift_response_5deg.nc

diagnostics/ensemble/
    Fig4_common_grid_predictors.nc

cmip6_tas_historical_ssp245_inventory.csv

OUTPUTS
-------
diagnostics/robustness/
    Fig5_partition_reference.csv
    Fig5_LOMO_global_partition.csv
    Fig5_LOMO_regional_partition.csv
    Fig5_LOIO_global_partition.csv
    Fig5_LOIO_regional_partition.csv
    Fig5_model_institution_mapping.csv
    Fig5_ensemble_robustness_QA.csv

figures/supplementary/
    FigS_Fig5_ensemble_robustness.png
    FigS_Fig5_ensemble_robustness.pdf

USAGE
-----
    python 09_fig5_ensemble_robustness.py

Optional:
    python 09_fig5_ensemble_robustness.py \
        --inventory cmip6_tas_historical_ssp245_inventory.csv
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


# ============================================================
# PATHS
# ============================================================

ENSEMBLE_DIR = Path(
    "diagnostics/ensemble"
)

CROSSED_DIR = Path(
    "diagnostics/crossed_counterfactual"
)

ROBUST_DIR = Path(
    "diagnostics/robustness"
)

SUPP_FIG_DIR = Path(
    "figures/supplementary"
)

ROBUST_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SUPP_FIG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESPONSE_FILE = (
    CROSSED_DIR
    / "Fig5_historical_shift_response_5deg.nc"
)

COMMON_FILE = (
    ENSEMBLE_DIR
    / "Fig4_common_grid_future_decomposition.nc"
)

DEFAULT_INVENTORY_FILE = Path(
    "cmip6_tas_historical_ssp245_inventory.csv"
)

REFERENCE_CSV = (
    ROBUST_DIR
    / "Fig5_partition_reference.csv"
)

LOMO_GLOBAL_CSV = (
    ROBUST_DIR
    / "Fig5_LOMO_global_partition.csv"
)

LOMO_REGIONAL_CSV = (
    ROBUST_DIR
    / "Fig5_LOMO_regional_partition.csv"
)

LOIO_GLOBAL_CSV = (
    ROBUST_DIR
    / "Fig5_LOIO_global_partition.csv"
)

LOIO_REGIONAL_CSV = (
    ROBUST_DIR
    / "Fig5_LOIO_regional_partition.csv"
)

MAPPING_CSV = (
    ROBUST_DIR
    / "Fig5_model_institution_mapping.csv"
)

QA_CSV = (
    ROBUST_DIR
    / "Fig5_ensemble_robustness_QA.csv"
)

OUTPUT_PNG = (
    SUPP_FIG_DIR
    / "FigS_Fig5_ensemble_robustness.png"
)

OUTPUT_PDF = (
    SUPP_FIG_DIR
    / "FigS_Fig5_ensemble_robustness.pdf"
)


# ============================================================
# CONFIGURATION
# ============================================================

PNG_DPI = 600

FIGURE_WIDTH = 7.40
FIGURE_HEIGHT = 2.80

MIN_MODELS_PER_INSTITUTION = 2

EXPECTED_HISTORICAL = 15.0
EXPECTED_WARMING = 81.2
EXPECTED_INTERACTION = 3.8

QA_TOLERANCE_PP = 0.15

HISTORICAL_COLOR = "#D55E00"
WARMING_COLOR = "#0072B2"
INTERACTION_COLOR = "#7E57C2"

COMPONENTS = [
    "historical",
    "warming",
    "interaction",
]

COMPONENT_LABELS = {
    "historical":
        "Historical distribution",

    "warming":
        "Mean warming",

    "interaction":
        "Interaction",
}

COMPONENT_COLORS = {
    "historical":
        HISTORICAL_COLOR,

    "warming":
        WARMING_COLOR,

    "interaction":
        INTERACTION_COLOR,
}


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
            "font.family":
                "sans-serif",

            "font.sans-serif":
                [
                    "Arial",
                    "Helvetica",
                    "DejaVu Sans",
                ],

            "font.size":
                7.0,

            "axes.labelsize":
                7.2,

            "axes.labelweight":
                "bold",

            "axes.titlesize":
                7.7,

            "axes.titleweight":
                "bold",

            "xtick.labelsize":
                5.7,

            "ytick.labelsize":
                5.8,

            "legend.fontsize":
                5.5,

            "axes.linewidth":
                0.6,

            "lines.linewidth":
                1.0,

            "patch.linewidth":
                0.5,

            "xtick.major.width":
                0.5,

            "ytick.major.width":
                0.5,

            "xtick.major.size":
                2.4,

            "ytick.major.size":
                2.4,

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
):

    ax.text(
        -0.14,
        1.04,
        letter,
        transform=ax.transAxes,
        fontsize=9.4,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Figure 5 ensemble-composition robustness."
        )
    )

    parser.add_argument(
        "--inventory",
        type=Path,
        default=DEFAULT_INVENTORY_FILE,
        help=(
            "CMIP6 inventory CSV containing source_id and "
            "institution_id."
        ),
    )

    return parser.parse_args()


# ============================================================
# BASIC HELPERS
# ============================================================

def weighted_sum(
    values,
    weights,
    mask,
):

    valid = (
        mask
        &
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
    )


def percentile_summary(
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
            "min":
                np.nan,

            "q05":
                np.nan,

            "q25":
                np.nan,

            "median":
                np.nan,

            "q75":
                np.nan,

            "q95":
                np.nan,

            "max":
                np.nan,
        }

    return {
        "min":
            float(
                np.min(
                    values
                )
            ),

        "q05":
            float(
                np.percentile(
                    values,
                    5
                )
            ),

        "q25":
            float(
                np.percentile(
                    values,
                    25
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
                    75
                )
            ),

        "q95":
            float(
                np.percentile(
                    values,
                    95
                )
            ),

        "max":
            float(
                np.max(
                    values
                )
            ),
    }


# ============================================================
# LOAD CLIMATE INPUTS
# ============================================================

def load_inputs():

    if not RESPONSE_FILE.exists():

        raise RuntimeError(
            "Missing crossed-response file:\n"
            f"  {RESPONSE_FILE}"
        )

    if not COMMON_FILE.exists():

        raise RuntimeError(
            "Missing Figure 4 common-grid file:\n"
            f"  {COMMON_FILE}"
        )

    response_ds = xr.open_dataset(
        RESPONSE_FILE
    )

    common_ds = xr.open_dataset(
        COMMON_FILE
    )

    if "shift_response" not in response_ds:

        raise KeyError(
            "shift_response is missing from "
            f"{RESPONSE_FILE}"
        )

    if "delta_mu" not in common_ds:

        raise KeyError(
            "delta_mu is missing from "
            f"{COMMON_FILE}"
        )

    models_response = [
        str(
            value
        )
        for value in response_ds[
            "model"
        ].values
    ]

    models_common = [
        str(
            value
        )
        for value in common_ds[
            "model"
        ].values
    ]

    if set(
        models_response
    ) != set(
        models_common
    ):

        raise RuntimeError(
            "Model ensembles differ between crossed-response "
            "and Figure 4 common-grid files."
        )

    models = models_common

    response_ds = response_ds.sel(
        model=models
    )

    if not np.array_equal(
        np.asarray(
            response_ds[
                "lat"
            ].values,
            dtype=float,
        ),
        np.asarray(
            common_ds[
                "lat"
            ].values,
            dtype=float,
        ),
    ):

        raise RuntimeError(
            "Latitude grids differ."
        )

    if not np.array_equal(
        np.asarray(
            response_ds[
                "lon"
            ].values,
            dtype=float,
        ),
        np.asarray(
            common_ds[
                "lon"
            ].values,
            dtype=float,
        ),
    ):

        raise RuntimeError(
            "Longitude grids differ."
        )

    return (
        response_ds,
        common_ds,
        models,
    )


# ============================================================
# INVENTORY / INSTITUTION MAPPING
# ============================================================

def load_institution_mapping(
    inventory_file,
    models,
):

    if not inventory_file.exists():

        raise RuntimeError(
            "Missing CMIP6 inventory:\n"
            f"  {inventory_file}"
        )

    inventory = pd.read_csv(
        inventory_file
    )

    required = {
        "source_id",
        "institution_id",
    }

    missing = (
        required
        -
        set(
            inventory.columns
        )
    )

    if missing:

        raise KeyError(
            "Inventory is missing required columns: "
            f"{sorted(missing)}"
        )

    inventory = inventory.copy()

    inventory[
        "source_id"
    ] = (
        inventory[
            "source_id"
        ]
        .astype(str)
        .str.strip()
    )

    inventory[
        "institution_id"
    ] = (
        inventory[
            "institution_id"
        ]
        .astype(str)
        .str.strip()
    )

    mapping_records = []

    missing_models = []

    ambiguous_models = []

    for model in models:

        rows = inventory.loc[
            inventory[
                "source_id"
            ]
            ==
            model
        ].copy()

        if rows.empty:

            missing_models.append(
                model
            )

            continue

        institutions = sorted(
            set(
                value
                for value in rows[
                    "institution_id"
                ].tolist()
                if (
                    isinstance(
                        value,
                        str
                    )
                    and
                    value
                    and
                    value.lower()
                    not in {
                        "nan",
                        "none",
                    }
                )
            )
        )

        if len(
            institutions
        ) != 1:

            ambiguous_models.append(
                (
                    model,
                    institutions,
                )
            )

            continue

        institution = institutions[
            0
        ]

        mapping_records.append(
            {
                "source_id":
                    model,

                "institution_id":
                    institution,
            }
        )

    if missing_models:

        raise RuntimeError(
            "Analysed models missing from inventory:\n  "
            +
            "\n  ".join(
                missing_models
            )
        )

    if ambiguous_models:

        lines = [
            f"{model}: {institutions}"
            for model, institutions in ambiguous_models
        ]

        raise RuntimeError(
            "Ambiguous institution mapping:\n  "
            +
            "\n  ".join(
                lines
            )
        )

    mapping = pd.DataFrame(
        mapping_records
    )

    model_order = {
        model:
            index
        for index, model in enumerate(
            models
        )
    }

    mapping[
        "_order"
    ] = mapping[
        "source_id"
    ].map(
        model_order
    )

    mapping = (
        mapping
        .sort_values(
            "_order"
        )
        .drop(
            columns=[
                "_order"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    mapping[
        "n_analysis_models_in_institution"
    ] = (
        mapping
        .groupby(
            "institution_id"
        )[
            "source_id"
        ]
        .transform(
            "count"
        )
    )

    mapping[
        "used_in_grouped_sensitivity"
    ] = (
        mapping[
            "n_analysis_models_in_institution"
        ]
        >=
        MIN_MODELS_PER_INSTITUTION
    )

    mapping.to_csv(
        MAPPING_CSV,
        index=False,
    )

    model_to_institution = dict(
        zip(
            mapping[
                "source_id"
            ],
            mapping[
                "institution_id"
            ],
        )
    )

    grouped_institutions = sorted(
        mapping.loc[
            mapping[
                "used_in_grouped_sensitivity"
            ],
            "institution_id",
        ].unique()
    )

    return (
        mapping,
        model_to_institution,
        grouped_institutions,
    )


# ============================================================
# LAND WEIGHTS
# ============================================================

def get_common_land_weight(common_ds):
    """Cosine-latitude weights on complete 5-degree land-cell support.

    The manuscript's crossed-factorial experiment explicitly uses cos(lat),
    not model-median fractional land area (Methods, Eq. 5-6).
    """
    latitude = np.asarray(common_ds["lat"].values, dtype=float)
    nlon = common_ds.sizes["lon"]
    return np.repeat(np.cos(np.deg2rad(latitude))[:, None], nlon, axis=1)


# ============================================================
# FULL CROSSED CUBE
# ============================================================

def build_crossed_cube(
    response_ds,
    common_ds,
    models,
):

    shift_response = np.asarray(
        response_ds[
            "shift_response"
        ].values,
        dtype=float,
    )

    shifts = np.asarray(
        response_ds[
            "shift"
        ].values,
        dtype=float,
    )

    delta_mu = np.asarray(
        common_ds[
            "delta_mu"
        ].values,
        dtype=float,
    )

    n_models = len(
        models
    )

    nlat = delta_mu.shape[
        1
    ]

    nlon = delta_mu.shape[
        2
    ]

    cube = np.full(
        (
            nlat,
            nlon,
            n_models,
            n_models,
        ),
        np.nan,
        dtype=np.float64,
    )

    complete_support = np.zeros(
        (
            nlat,
            nlon,
        ),
        dtype=bool,
    )

    for ilat in range(
        nlat
    ):

        for ilon in range(
            nlon
        ):

            warming_here = delta_mu[
                :,
                ilat,
                ilon
            ]

            curves_here = shift_response[
                :,
                :,
                ilat,
                ilon
            ]

            complete = (
                np.all(
                    np.isfinite(
                        warming_here
                    )
                )
                and
                np.all(
                    np.isfinite(
                        curves_here
                    )
                )
            )

            if not complete:

                continue

            S = np.full(
                (
                    n_models,
                    n_models,
                ),
                np.nan,
                dtype=np.float64,
            )

            for historical_index in range(
                n_models
            ):

                S[
                    historical_index,
                    :
                ] = np.interp(
                    warming_here,
                    shifts,
                    curves_here[
                        historical_index,
                        :
                    ],
                )

            if not np.all(
                np.isfinite(
                    S
                )
            ):

                continue

            cube[
                ilat,
                ilon,
                :,
                :
            ] = S

            complete_support[
                ilat,
                ilon
            ] = True

    return (
        cube,
        complete_support,
    )


# ============================================================
# EXACT BALANCED PARTITION
# ============================================================

def partition_subset(
    crossed_cube,
    model_indices,
    support,
):

    model_indices = np.asarray(
        model_indices,
        dtype=int,
    )

    m = len(
        model_indices
    )

    if m < 2:

        raise ValueError(
            "At least two models are required."
        )

    S = crossed_cube[
        :,
        :,
        model_indices,
        :
    ][
        :,
        :,
        :,
        model_indices
    ]

    grand = np.mean(
        S,
        axis=(
            2,
            3,
        ),
    )

    row_mean = np.mean(
        S,
        axis=3,
    )

    column_mean = np.mean(
        S,
        axis=2,
    )

    H = (
        row_mean
        -
        grand[
            :,
            :,
            None
        ]
    )

    W = (
        column_mean
        -
        grand[
            :,
            :,
            None
        ]
    )

    interaction = (
        S
        -
        row_mean[
            :,
            :,
            :,
            None
        ]
        -
        column_mean[
            :,
            :,
            None,
            :
        ]
        +
        grand[
            :,
            :,
            None,
            None
        ]
    )

    ss_historical = (
        m
        *
        np.sum(
            H
            ** 2,
            axis=2,
        )
    )

    ss_warming = (
        m
        *
        np.sum(
            W
            ** 2,
            axis=2,
        )
    )

    ss_interaction = np.sum(
        interaction
        ** 2,
        axis=(
            2,
            3,
        ),
    )

    ss_total = np.sum(
        (
            S
            -
            grand[
                :,
                :,
                None,
                None
            ]
        )
        ** 2,
        axis=(
            2,
            3,
        ),
    )

    valid = (
        support
        &
        np.isfinite(
            ss_total
        )
        &
        (
            ss_total
            >
            1.0e-12
        )
    )

    ss_historical = np.where(
        valid,
        ss_historical,
        np.nan,
    )

    ss_warming = np.where(
        valid,
        ss_warming,
        np.nan,
    )

    ss_interaction = np.where(
        valid,
        ss_interaction,
        np.nan,
    )

    ss_total = np.where(
        valid,
        ss_total,
        np.nan,
    )

    return {
        "historical":
            ss_historical,

        "warming":
            ss_warming,

        "interaction":
            ss_interaction,

        "total":
            ss_total,

        "support":
            valid,
    }


# ============================================================
# GLOBAL FRACTIONS
# ============================================================

def global_fractions(
    partition,
    weight,
):

    valid = (
        partition[
            "support"
        ]
        &
        np.isfinite(
            weight
        )
        &
        (
            weight
            >
            0
        )
    )

    ss_h = weighted_sum(
        partition[
            "historical"
        ],
        weight,
        valid,
    )

    ss_w = weighted_sum(
        partition[
            "warming"
        ],
        weight,
        valid,
    )

    ss_hw = weighted_sum(
        partition[
            "interaction"
        ],
        weight,
        valid,
    )

    total = (
        ss_h
        +
        ss_w
        +
        ss_hw
    )

    return {
        "historical_fraction_pct":
            100.0
            *
            ss_h
            /
            total,

        "warming_fraction_pct":
            100.0
            *
            ss_w
            /
            total,

        "interaction_fraction_pct":
            100.0
            *
            ss_hw
            /
            total,

        "n_cells":
            int(
                valid.sum()
            ),
    }


# ============================================================
# REGIONAL FRACTIONS
# ============================================================

def regional_fractions(
    partition,
    weight,
    lat,
    lon,
):

    lat2d = np.repeat(
        np.asarray(
            lat,
            dtype=float,
        )[
            :,
            None
        ],
        len(
            lon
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

        valid = (
            partition[
                "support"
            ]
            &
            region_mask
            &
            np.isfinite(
                weight
            )
            &
            (
                weight
                >
                0
            )
        )

        if not valid.any():

            continue

        ss_h = weighted_sum(
            partition[
                "historical"
            ],
            weight,
            valid,
        )

        ss_w = weighted_sum(
            partition[
                "warming"
            ],
            weight,
            valid,
        )

        ss_hw = weighted_sum(
            partition[
                "interaction"
            ],
            weight,
            valid,
        )

        total = (
            ss_h
            +
            ss_w
            +
            ss_hw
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

                "historical_fraction_pct":
                    100.0
                    *
                    ss_h
                    /
                    total,

                "warming_fraction_pct":
                    100.0
                    *
                    ss_w
                    /
                    total,

                "interaction_fraction_pct":
                    100.0
                    *
                    ss_hw
                    /
                    total,
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# FULL REFERENCE
# ============================================================

def calculate_reference(
    crossed_cube,
    support,
    weight,
    lat,
    lon,
    n_models,
):

    indices = np.arange(
        n_models,
        dtype=int,
    )

    partition = partition_subset(
        crossed_cube=crossed_cube,
        model_indices=indices,
        support=support,
    )

    global_result = global_fractions(
        partition=partition,
        weight=weight,
    )

    regional_result = regional_fractions(
        partition=partition,
        weight=weight,
        lat=lat,
        lon=lon,
    )

    reference = pd.DataFrame(
        [
            {
                "historical_fraction_pct":
                    global_result[
                        "historical_fraction_pct"
                    ],

                "warming_fraction_pct":
                    global_result[
                        "warming_fraction_pct"
                    ],

                "interaction_fraction_pct":
                    global_result[
                        "interaction_fraction_pct"
                    ],

                "n_models":
                    n_models,

                "n_cells":
                    global_result[
                        "n_cells"
                    ],
            }
        ]
    )

    reference.to_csv(
        REFERENCE_CSV,
        index=False,
    )

    return (
        reference,
        regional_result,
    )


# ============================================================
# LOMO
# ============================================================

def run_lomo(
    crossed_cube,
    support,
    weight,
    lat,
    lon,
    models,
):

    global_records = []
    regional_records = []

    n_models = len(
        models
    )

    all_indices = np.arange(
        n_models,
        dtype=int,
    )

    for omitted_index, omitted_model in enumerate(
        models
    ):

        keep = all_indices[
            all_indices
            !=
            omitted_index
        ]

        partition = partition_subset(
            crossed_cube=crossed_cube,
            model_indices=keep,
            support=support,
        )

        global_result = global_fractions(
            partition=partition,
            weight=weight,
        )

        global_records.append(
            {
                "omitted_model":
                    omitted_model,

                "n_models_retained":
                    len(
                        keep
                    ),

                **global_result,
            }
        )

        regional = regional_fractions(
            partition=partition,
            weight=weight,
            lat=lat,
            lon=lon,
        )

        regional[
            "omitted_model"
        ] = omitted_model

        regional[
            "n_models_retained"
        ] = len(
            keep
        )

        regional_records.append(
            regional
        )

    global_df = pd.DataFrame(
        global_records
    )

    regional_df = pd.concat(
        regional_records,
        ignore_index=True,
    )

    global_df.to_csv(
        LOMO_GLOBAL_CSV,
        index=False,
    )

    regional_df.to_csv(
        LOMO_REGIONAL_CSV,
        index=False,
    )

    return (
        global_df,
        regional_df,
    )


# ============================================================
# LOIO
# ============================================================

def run_loio(
    crossed_cube,
    support,
    weight,
    lat,
    lon,
    models,
    model_to_institution,
    grouped_institutions,
):

    all_indices = np.arange(
        len(
            models
        ),
        dtype=int,
    )

    global_records = []
    regional_records = []

    for institution in grouped_institutions:

        omitted_models = [
            model
            for model in models
            if (
                model_to_institution[
                    model
                ]
                ==
                institution
            )
        ]

        omitted_indices = np.asarray(
            [
                models.index(
                    model
                )
                for model in omitted_models
            ],
            dtype=int,
        )

        keep = all_indices[
            ~np.isin(
                all_indices,
                omitted_indices,
            )
        ]

        if len(
            keep
        ) < 2:

            continue

        partition = partition_subset(
            crossed_cube=crossed_cube,
            model_indices=keep,
            support=support,
        )

        global_result = global_fractions(
            partition=partition,
            weight=weight,
        )

        global_records.append(
            {
                "omitted_institution":
                    institution,

                "n_models_omitted":
                    len(
                        omitted_models
                    ),

                "omitted_models":
                    ";".join(
                        omitted_models
                    ),

                "n_models_retained":
                    len(
                        keep
                    ),

                **global_result,
            }
        )

        regional = regional_fractions(
            partition=partition,
            weight=weight,
            lat=lat,
            lon=lon,
        )

        regional[
            "omitted_institution"
        ] = institution

        regional[
            "n_models_omitted"
        ] = len(
            omitted_models
        )

        regional[
            "omitted_models"
        ] = ";".join(
            omitted_models
        )

        regional[
            "n_models_retained"
        ] = len(
            keep
        )

        regional_records.append(
            regional
        )

    if not global_records:

        raise RuntimeError(
            "No multi-model institution groups available."
        )

    global_df = pd.DataFrame(
        global_records
    )

    regional_df = pd.concat(
        regional_records,
        ignore_index=True,
    )

    global_df.to_csv(
        LOIO_GLOBAL_CSV,
        index=False,
    )

    regional_df.to_csv(
        LOIO_REGIONAL_CSV,
        index=False,
    )

    return (
        global_df,
        regional_df,
    )


# ============================================================
# QA
# ============================================================

def make_qa(
    reference,
    lomo_global,
    loio_global,
    mapping,
):

    ref_h = float(
        reference[
            "historical_fraction_pct"
        ].iloc[
            0
        ]
    )

    ref_w = float(
        reference[
            "warming_fraction_pct"
        ].iloc[
            0
        ]
    )

    ref_i = float(
        reference[
            "interaction_fraction_pct"
        ].iloc[
            0
        ]
    )

    reference_max_difference = max(
        abs(
            ref_h
            -
            EXPECTED_HISTORICAL
        ),
        abs(
            ref_w
            -
            EXPECTED_WARMING
        ),
        abs(
            ref_i
            -
            EXPECTED_INTERACTION
        ),
    )

    lomo_closure = np.nanmax(
        np.abs(
            lomo_global[
                "historical_fraction_pct"
            ].to_numpy(
                dtype=float
            )
            +
            lomo_global[
                "warming_fraction_pct"
            ].to_numpy(
                dtype=float
            )
            +
            lomo_global[
                "interaction_fraction_pct"
            ].to_numpy(
                dtype=float
            )
            -
            100.0
        )
    )

    loio_closure = np.nanmax(
        np.abs(
            loio_global[
                "historical_fraction_pct"
            ].to_numpy(
                dtype=float
            )
            +
            loio_global[
                "warming_fraction_pct"
            ].to_numpy(
                dtype=float
            )
            +
            loio_global[
                "interaction_fraction_pct"
            ].to_numpy(
                dtype=float
            )
            -
            100.0
        )
    )

    qa = pd.DataFrame(
        [
            {
                "reference_historical_pct":
                    ref_h,

                "reference_warming_pct":
                    ref_w,

                "reference_interaction_pct":
                    ref_i,

                "max_reference_difference_from_frozen_Fig5_pp":
                    reference_max_difference,

                "reference_matches_Fig5_within_tolerance":
                    bool(
                        reference_max_difference
                        <=
                        QA_TOLERANCE_PP
                    ),

                "max_LOMO_fraction_closure_error_pp":
                    lomo_closure,

                "max_LOIO_fraction_closure_error_pp":
                    loio_closure,

                "n_LOMO_resamples":
                    len(
                        lomo_global
                    ),

                "n_LOIO_resamples":
                    len(
                        loio_global
                    ),

                "n_analysis_models":
                    len(
                        mapping
                    ),

                "n_institutions_total":
                    int(
                        mapping[
                            "institution_id"
                        ].nunique()
                    ),

                "n_multi_model_institutions":
                    int(
                        mapping.loc[
                            mapping[
                                "used_in_grouped_sensitivity"
                            ],
                            "institution_id",
                        ].nunique()
                    ),

                "grouping_variable":
                    "institution_id",

                "grouping_interpretation":
                    (
                        "pragmatic model-dependence proxy; "
                        "not complete genealogy"
                    ),
            }
        ]
    )

    qa.to_csv(
        QA_CSV,
        index=False,
    )

    return qa


# ============================================================
# FIGURE HELPERS
# ============================================================

def plot_global_resamples(
    ax,
    dataframe,
    reference,
):

    x_positions = np.arange(
        3,
        dtype=float,
    )

    reference_values = [
        float(
            reference[
                "historical_fraction_pct"
            ].iloc[
                0
            ]
        ),

        float(
            reference[
                "warming_fraction_pct"
            ].iloc[
                0
            ]
        ),

        float(
            reference[
                "interaction_fraction_pct"
            ].iloc[
                0
            ]
        ),
    ]

    columns = [
        "historical_fraction_pct",
        "warming_fraction_pct",
        "interaction_fraction_pct",
    ]

    rng = np.random.default_rng(
        42
    )

    for component_index, (
        component,
        column,
    ) in enumerate(
        zip(
            COMPONENTS,
            columns,
        )
    ):

        values = dataframe[
            column
        ].to_numpy(
            dtype=float
        )

        jitter = rng.uniform(
            -0.07,
            0.07,
            size=len(
                values
            ),
        )

        ax.scatter(
            np.full(
                len(
                    values
                ),
                x_positions[
                    component_index
                ],
            )
            +
            jitter,
            values,
            s=17,
            facecolor=COMPONENT_COLORS[
                component
            ],
            edgecolor="white",
            linewidth=0.35,
            alpha=0.85,
            zorder=3,
        )

        q25 = np.nanpercentile(
            values,
            25,
        )

        median = np.nanmedian(
            values
        )

        q75 = np.nanpercentile(
            values,
            75,
        )

        ax.vlines(
            x_positions[
                component_index
            ],
            q25,
            q75,
            color="black",
            linewidth=1.4,
            zorder=4,
        )

        ax.scatter(
            x_positions[
                component_index
            ],
            median,
            s=22,
            marker="_",
            color="black",
            linewidth=1.35,
            zorder=5,
        )

        ax.scatter(
            x_positions[
                component_index
            ],
            reference_values[
                component_index
            ],
            s=32,
            marker="D",
            facecolor="white",
            edgecolor="black",
            linewidth=0.75,
            zorder=6,
        )

    ax.set_xticks(
        x_positions
    )

    ax.set_xticklabels(
        [
            "Historical\nstructure",
            "Mean\nwarming",
            "Interaction",
        ]
    )

    ax.set_ylabel(
        "Variance contribution (%)",
        fontweight="bold",
    )

    ax.set_ylim(
        0,
        100,
    )

    ax.set_title(
        "Leave-one-model-out (Global)",
        loc="left",
        pad=4,
    )

    clean_axis(
        ax
    )


def plot_regional_resamples(
    ax,
    dataframe,
    reference_regional,
    component,
    title,
):

    if component == "historical":

        column = (
            "historical_fraction_pct"
        )

    elif component == "warming":

        column = (
            "warming_fraction_pct"
        )

    else:

        raise ValueError(
            component
        )

    region_names = [
        region[
            "name"
        ]
        for region in REGIONS
    ]

    reference_lookup = (
        reference_regional
        .set_index(
            "region"
        )[
            column
        ]
        .to_dict()
    )

    rng = np.random.default_rng(
        123
    )

    for region_index, region in enumerate(
        region_names
    ):

        values = dataframe.loc[
            dataframe[
                "region"
            ]
            ==
            region,
            column,
        ].to_numpy(
            dtype=float
        )

        if values.size == 0:

            continue

        jitter = rng.uniform(
            -0.08,
            0.08,
            size=values.size,
        )

        ax.scatter(
            np.full(
                values.size,
                region_index,
            )
            +
            jitter,
            values,
            s=16,
            facecolor=COMPONENT_COLORS[
                component
            ],
            edgecolor="white",
            linewidth=0.3,
            alpha=0.84,
            zorder=3,
        )

        q25 = np.nanpercentile(
            values,
            25,
        )

        q75 = np.nanpercentile(
            values,
            75,
        )

        median = np.nanmedian(
            values
        )

        ax.vlines(
            region_index,
            q25,
            q75,
            color="black",
            linewidth=1.2,
            zorder=4,
        )

        ax.scatter(
            region_index,
            median,
            marker="_",
            s=20,
            color="black",
            linewidth=1.3,
            zorder=5,
        )

        ax.scatter(
            region_index,
            reference_lookup[
                region
            ],
            marker="D",
            s=27,
            facecolor="white",
            edgecolor="black",
            linewidth=0.75,
            zorder=6,
        )

    ax.set_xticks(
        np.arange(
            len(
                region_names
            )
        )
    )

    ax.set_xticklabels(
        region_names,
        rotation=30,
        ha="right",
    )

    ax.set_ylabel(
        "Variance contribution (%)",
        fontweight="bold",
    )

    ax.set_title(
        title,
        loc="left",
        pad=4,
    )

    clean_axis(
        ax
    )


# ============================================================
# THREE-PANEL SUPPLEMENTARY FIGURE
# ============================================================

def make_figure(
    reference,
    reference_regional,
    lomo_global,
    loio_regional,
):

    set_publication_style()

    fig, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        )
    )

    ax_a = axes[
        0
    ]

    ax_b = axes[
        1
    ]

    ax_c = axes[
        2
    ]

    # ========================================================
    # A — GLOBAL LOMO
    # ========================================================

    plot_global_resamples(
        ax=ax_a,
        dataframe=lomo_global,
        reference=reference,
    )

    panel_label(
        ax_a,
        "a",
    )

    # ========================================================
    # B — REGIONAL HISTORICAL, INSTITUTION OUT
    # ========================================================

    plot_regional_resamples(
        ax=ax_b,
        dataframe=loio_regional,
        reference_regional=reference_regional,
        component="historical",
        title="Historical structure",
    )

    panel_label(
        ax_b,
        "b",
    )

    # ========================================================
    # C — REGIONAL WARMING, INSTITUTION OUT
    # ========================================================

    plot_regional_resamples(
        ax=ax_c,
        dataframe=loio_regional,
        reference_regional=reference_regional,
        component="warming",
        title="Mean warming",
    )

    panel_label(
        ax_c,
        "c",
    )

    # ========================================================
    # NOTE
    # ========================================================

    #fig.text(
    #    0.50,
    #    0.015,
    #    (
    #        "Open diamonds show the full-ensemble reference; "
    #        "black vertical lines show the interquartile range. "
    #        "Panels b,c use leave-one-institution-out resampling."
    #    ),
    #    ha="center",
    #    va="bottom",
    #    fontsize=5.6,
    #)

    fig.subplots_adjust(
        left=0.070,
        right=0.992,
        top=0.925,
        bottom=0.245,
        wspace=0.38,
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


# ============================================================
# PRINT SUMMARIES
# ============================================================

def print_component_summary(
    label,
    dataframe,
):

    print()
    print(
        label
    )

    print(
        "-" * len(
            label
        )
    )

    for component in COMPONENTS:

        column = (
            f"{component}_fraction_pct"
        )

        summary = percentile_summary(
            dataframe[
                column
            ].to_numpy(
                dtype=float
            )
        )

        print(
            f"{COMPONENT_LABELS[component]:24s} "
            f"min={summary['min']:.2f}  "
            f"q05={summary['q05']:.2f}  "
            f"median={summary['median']:.2f}  "
            f"q95={summary['q95']:.2f}  "
            f"max={summary['max']:.2f}"
        )


def print_institution_groups(
    mapping,
):

    grouped = (
        mapping.loc[
            mapping[
                "used_in_grouped_sensitivity"
            ]
        ]
        .groupby(
            "institution_id"
        )[
            "source_id"
        ]
        .apply(
            list
        )
    )

    print()
    print(
        "Institutions used in grouped sensitivity"
    )

    print(
        "----------------------------------------"
    )

    for institution, models in grouped.items():

        print(
            f"{institution:24s} "
            f"n={len(models):2d}  "
            +
            ", ".join(
                models
            )
        )


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    print()
    print(
        "=" * 78
    )

    print(
        "ROBUSTNESS 1/3 — FIGURE 5 ENSEMBLE-COMPOSITION SENSITIVITY"
    )

    print(
        "=" * 78
    )

    (
        response_ds,
        common_ds,
        models,
    ) = load_inputs()

    try:

        lat = np.asarray(
            common_ds[
                "lat"
            ].values,
            dtype=float,
        )

        lon = np.asarray(
            common_ds[
                "lon"
            ].values,
            dtype=float,
        )

        weight = get_common_land_weight(
            common_ds
        )

        # ====================================================
        # INSTITUTION GROUPS
        # ====================================================

        (
            mapping,
            model_to_institution,
            grouped_institutions,
        ) = load_institution_mapping(
            inventory_file=args.inventory,
            models=models,
        )

        print()
        print(
            f"Analysed models: {len(models)}"
        )

        print(
            f"Institutions represented: "
            f"{mapping['institution_id'].nunique()}"
        )

        print(
            f"Multi-model institutions used for LOIO: "
            f"{len(grouped_institutions)}"
        )

        print_institution_groups(
            mapping
        )

        # ====================================================
        # CROSSED CUBE
        # ====================================================

        print()
        print(
            "Building fully crossed shift-response cube..."
        )

        (
            crossed_cube,
            support,
        ) = build_crossed_cube(
            response_ds=response_ds,
            common_ds=common_ds,
            models=models,
        )

        print(
            f"Complete full-ensemble cells: "
            f"{int(support.sum())}"
        )

        if not support.any():

            raise RuntimeError(
                "No complete full-ensemble crossed cells."
            )

        # ====================================================
        # FULL REFERENCE
        # ====================================================

        (
            reference,
            reference_regional,
        ) = calculate_reference(
            crossed_cube=crossed_cube,
            support=support,
            weight=weight,
            lat=lat,
            lon=lon,
            n_models=len(
                models
            ),
        )

        ref_h = float(
            reference[
                "historical_fraction_pct"
            ].iloc[
                0
            ]
        )

        ref_w = float(
            reference[
                "warming_fraction_pct"
            ].iloc[
                0
            ]
        )

        ref_i = float(
            reference[
                "interaction_fraction_pct"
            ].iloc[
                0
            ]
        )

        print()
        print(
            "Full-ensemble reference"
        )

        print(
            f"  Historical distribution : "
            f"{ref_h:.3f}%"
        )

        print(
            f"  Mean warming            : "
            f"{ref_w:.3f}%"
        )

        print(
            f"  Interaction             : "
            f"{ref_i:.3f}%"
        )

        # ====================================================
        # LOMO
        # ====================================================

        print()
        print(
            "Running leave-one-model-out..."
        )

        (
            lomo_global,
            lomo_regional,
        ) = run_lomo(
            crossed_cube=crossed_cube,
            support=support,
            weight=weight,
            lat=lat,
            lon=lon,
            models=models,
        )

        # ====================================================
        # LOIO
        # ====================================================

        print()
        print(
            "Running leave-one-institution-out..."
        )

        (
            loio_global,
            loio_regional,
        ) = run_loio(
            crossed_cube=crossed_cube,
            support=support,
            weight=weight,
            lat=lat,
            lon=lon,
            models=models,
            model_to_institution=model_to_institution,
            grouped_institutions=grouped_institutions,
        )

        # ====================================================
        # QA
        # ====================================================

        qa = make_qa(
            reference=reference,
            lomo_global=lomo_global,
            loio_global=loio_global,
            mapping=mapping,
        )

        matches = bool(
            qa[
                "reference_matches_Fig5_within_tolerance"
            ].iloc[
                0
            ]
        )

        if not matches:

            print()
            print(
                "WARNING"
            )

            print(
                "The reconstructed full-ensemble partition "
                "does not reproduce frozen Figure 5 within "
                f"{QA_TOLERANCE_PP:.2f} percentage points."
            )

        # ====================================================
        # THREE-PANEL FIGURE
        # ====================================================

        make_figure(
            reference=reference,
            reference_regional=reference_regional,
            lomo_global=lomo_global,
            loio_regional=loio_regional,
        )

        # ====================================================
        # SUMMARIES
        # ====================================================

        print_component_summary(
            "Leave-one-model-out global ranges",
            lomo_global,
        )

        print_component_summary(
            "Leave-one-institution-out global ranges",
            loio_global,
        )

        print()
        print(
            "Regional leave-one-institution-out ranges"
        )

        print(
            "-----------------------------------------"
        )

        for region in [
            item[
                "name"
            ]
            for item in REGIONS
        ]:

            subset = loio_regional.loc[
                loio_regional[
                    "region"
                ]
                ==
                region
            ]

            if subset.empty:

                continue

            h_summary = percentile_summary(
                subset[
                    "historical_fraction_pct"
                ].to_numpy(
                    dtype=float
                )
            )

            w_summary = percentile_summary(
                subset[
                    "warming_fraction_pct"
                ].to_numpy(
                    dtype=float
                )
            )

            i_summary = percentile_summary(
                subset[
                    "interaction_fraction_pct"
                ].to_numpy(
                    dtype=float
                )
            )

            print(
                f"{region:10s}  "
                f"H={h_summary['min']:.1f}–{h_summary['max']:.1f}%  "
                f"W={w_summary['min']:.1f}–{w_summary['max']:.1f}%  "
                f"Int={i_summary['min']:.1f}–{i_summary['max']:.1f}%"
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

        print(
            MAPPING_CSV
        )

        print(
            REFERENCE_CSV
        )

        print(
            LOMO_GLOBAL_CSV
        )

        print(
            LOMO_REGIONAL_CSV
        )

        print(
            LOIO_GLOBAL_CSV
        )

        print(
            LOIO_REGIONAL_CSV
        )

        print(
            QA_CSV
        )

        print(
            OUTPUT_PNG
        )

        print(
            OUTPUT_PDF
        )

    finally:

        response_ds.close()
        common_ds.close()


if __name__ == "__main__":

    main()