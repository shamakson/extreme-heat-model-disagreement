#!/usr/bin/env python3
"""
10_multimember_internal_variability.py

ROBUSTNESS ANALYSIS 2/3
=======================

Multi-member sensitivity of the exact future EHD decomposition.

For selected CMIP6 models with multiple historical + SSP2-4.5
initial-condition realizations, repeat the complete native-grid analysis:

    DeltaB = I + R + D

where

    B0     = 92 E[(T0 - u)+]
    Bstar  = 92 E[(T0 + Delta_mu - u)+]
    B1     = 92 E[(T1 - u)+]

    I      = 92 Delta_mu P(T0 > u)
    R      = Bstar - B0 - I
    D      = B1 - Bstar
    DeltaB = B1 - B0

Each realization receives its own:
    * 1985--2014 historical distribution
    * historical warmest consecutive three-calendar-month season
    * historical local P95
    * 2071--2100 SSP2-4.5 future climate
    * the same historical local season in the future period

Only realization index r varies within each model. i/p/f is fixed.

The script validates actual Zarr time coverage before selecting a member.
If a catalogue-listed member does not span the required period, it is
rejected and the next same-configuration realization is tested.

OUTPUTS
-------
diagnostics/robustness/multimember/
    selected_models_members.csv
    member_global_diagnostics.csv
    member_regional_diagnostics.csv
    within_between_summary.csv
    multimember_QA.csv

figures/supplementary/
    FigS_multimember_internal_variability.png
    FigS_multimember_internal_variability.pdf

RUN
---
Fresh:
    python 10_multimember_internal_variability.py

Resume:
    python 10_multimember_internal_variability.py --resume
"""

from __future__ import annotations

import argparse
import gc
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from dask import compute as dask_compute

import matplotlib as mpl
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

COMMON_FILE = Path(
    "diagnostics/ensemble/Fig4_common_grid_predictors.nc"
)

DEFAULT_INVENTORY = Path(
    "cmip6_tas_historical_ssp245_inventory.csv"
)

PANGEO_CATALOG_URL = (
    "https://storage.googleapis.com/cmip6/pangeo-cmip6.csv"
)

OUTPUT_DIR = Path(
    "diagnostics/robustness/multimember"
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

SELECTION_CSV = (
    OUTPUT_DIR
    / "selected_models_members.csv"
)

GLOBAL_CSV = (
    OUTPUT_DIR
    / "member_global_diagnostics.csv"
)

REGIONAL_CSV = (
    OUTPUT_DIR
    / "member_regional_diagnostics.csv"
)

SUMMARY_CSV = (
    OUTPUT_DIR
    / "within_between_summary.csv"
)

QA_CSV = (
    OUTPUT_DIR
    / "multimember_QA.csv"
)

OUTPUT_PNG = (
    FIGURE_DIR
    / "FigS_multimember_internal_variability.png"
)

OUTPUT_PDF = (
    FIGURE_DIR
    / "FigS_multimember_internal_variability.pdf"
)


# ============================================================
# ANALYSIS CONFIGURATION
# ============================================================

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

DEFAULT_N_MODELS = 5
DEFAULT_MEMBERS_PER_MODEL = 4
DEFAULT_MIN_MEMBERS = 3

QUANTILE_SPATIAL_CHUNK = 16

PNG_DPI = 600

FIGURE_WIDTH = 7.4
FIGURE_HEIGHT = 5.3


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
# COLORS
# ============================================================

COLORS = {
    "deltaB": "#333333",
    "I": "#0072B2",
    "R": "#D55E00",
    "D": "#009E73",
}


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Multi-member internal-variability robustness."
        )
    )

    parser.add_argument(
        "--inventory",
        type=Path,
        default=DEFAULT_INVENTORY,
    )

    parser.add_argument(
        "--n-models",
        type=int,
        default=DEFAULT_N_MODELS,
    )

    parser.add_argument(
        "--members-per-model",
        type=int,
        default=DEFAULT_MEMBERS_PER_MODEL,
    )

    parser.add_argument(
        "--min-members",
        type=int,
        default=DEFAULT_MIN_MEMBERS,
    )

    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    return parser.parse_args()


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
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "axes.labelweight": "bold",
            "axes.titlesize": 7.8,
            "axes.titleweight": "bold",
            "xtick.labelsize": 5.7,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.5,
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

    ax.spines["top"].set_visible(
        False
    )

    ax.spines["right"].set_visible(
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
        1.03,
        letter,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


# ============================================================
# BASIC HELPERS
# ============================================================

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


# ============================================================
# MEMBER PARSING
# ============================================================

MEMBER_PATTERN = re.compile(
    r"^r(\d+)i(\d+)p(\d+)f(\d+)$"
)


def parse_member_id(
    member,
):

    match = MEMBER_PATTERN.match(
        str(
            member
        )
    )

    if match is None:
        return None

    r, i, p, f = [
        int(
            value
        )
        for value in match.groups()
    ]

    return {
        "r": r,
        "i": i,
        "p": p,
        "f": f,
        "config": (
            i,
            p,
            f,
        ),
    }


def member_sort_key(
    member,
):

    parsed = parse_member_id(
        member
    )

    if parsed is None:

        return (
            999999,
            999999,
            999999,
            999999,
            str(
                member
            ),
        )

    return (
        parsed["r"],
        parsed["i"],
        parsed["p"],
        parsed["f"],
        str(
            member
        ),
    )


def config_string(
    config,
):

    i, p, f = config

    return (
        f"i{i}p{p}f{f}"
    )


# ============================================================
# MAIN MODEL LIST
# ============================================================

def load_main_models():

    if not COMMON_FILE.exists():

        raise RuntimeError(
            "Missing main-analysis file:\n"
            f"  {COMMON_FILE}"
        )

    with xr.open_dataset(
        COMMON_FILE
    ) as ds:

        models = [
            str(
                value
            )
            for value in ds[
                "model"
            ].values
        ]

    return models


# ============================================================
# INVENTORY
# ============================================================

def load_inventory(
    inventory_file,
):

    if not inventory_file.exists():

        raise RuntimeError(
            "Missing inventory:\n"
            f"  {inventory_file}"
        )

    inventory = pd.read_csv(
        inventory_file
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
            "Inventory missing columns: "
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


# ============================================================
# CATALOGUE
# ============================================================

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


# ============================================================
# OPEN ZARR
# ============================================================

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


# ============================================================
# CATALOGUE ROWS
# ============================================================

def get_candidate_tas_rows(
    catalog,
    model,
    experiment,
    member,
    grid_label,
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
            "day"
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
        "version"
        in subset.columns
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


# ============================================================
# ZARR TIME COVERAGE
# ============================================================

def get_time_year_bounds(
    zstore,
):

    ds = open_zarr_dataset(
        zstore
    )

    try:

        if "time" not in ds.coords:

            return None

        if ds.sizes.get(
            "time",
            0
        ) == 0:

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

        ntime = int(
            ds.sizes[
                "time"
            ]
        )

        return (
            first_year,
            last_year,
            ntime,
        )

    finally:

        ds.close()


def find_covering_tas_store(
    catalog,
    model,
    experiment,
    member,
    grid_label,
    required_start_year,
    required_end_year,
):

    rows = get_candidate_tas_rows(
        catalog=catalog,
        model=model,
        experiment=experiment,
        member=member,
        grid_label=grid_label,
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
                f"    catalogue store failed: "
                f"{type(exc).__name__}"
            )

            continue

        if bounds is None:
            continue

        first_year, last_year, ntime = bounds

        if (
            first_year
            <=
            required_start_year
            and
            last_year
            >=
            required_end_year
        ):

            return {
                "zstore":
                    zstore,

                "first_year":
                    first_year,

                "last_year":
                    last_year,

                "ntime":
                    ntime,
            }

    return None


# ============================================================
# DISCOVER SAME-I/P/F REALIZATIONS
# ============================================================

def discover_multimember_candidates(
    catalog,
    inventory,
    analysis_models,
):

    daily = catalog.loc[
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
                "variable_id"
            ]
            ==
            "tas"
        )
        &
        (
            catalog[
                "source_id"
            ].isin(
                analysis_models
            )
        )
        &
        (
            catalog[
                "experiment_id"
            ].isin(
                [
                    "historical",
                    "ssp245",
                ]
            )
        )
    ].copy()

    records = []

    for model in analysis_models:

        inventory_row = preferred_inventory_row(
            inventory,
            model,
        )

        if inventory_row is None:
            continue

        grid_label = str(
            inventory_row[
                "grid_label"
            ]
        )

        preferred_member = str(
            inventory_row[
                "member_id"
            ]
        )

        preferred_parsed = parse_member_id(
            preferred_member
        )

        model_catalog = daily.loc[
            (
                daily[
                    "source_id"
                ]
                ==
                model
            )
            &
            (
                daily[
                    "grid_label"
                ].astype(str)
                ==
                grid_label
            )
        ].copy()

        historical_members = set(
            model_catalog.loc[
                model_catalog[
                    "experiment_id"
                ]
                ==
                "historical",
                "member_id",
            ].astype(str)
        )

        future_members = set(
            model_catalog.loc[
                model_catalog[
                    "experiment_id"
                ]
                ==
                "ssp245",
                "member_id",
            ].astype(str)
        )

        common_members = sorted(
            historical_members
            &
            future_members,
            key=member_sort_key,
        )

        parsed_common = [
            member
            for member in common_members
            if parse_member_id(
                member
            )
            is not None
        ]

        if not parsed_common:
            continue

        config_groups = {}

        for member in parsed_common:

            parsed = parse_member_id(
                member
            )

            config = parsed[
                "config"
            ]

            config_groups.setdefault(
                config,
                []
            ).append(
                member
            )

        selected_config = None

        if preferred_parsed is not None:

            preferred_config = preferred_parsed[
                "config"
            ]

            if preferred_config in config_groups:

                selected_config = (
                    preferred_config
                )

        if selected_config is None:

            selected_config = sorted(
                config_groups,
                key=lambda config: (
                    -len(
                        config_groups[
                            config
                        ]
                    ),
                    config,
                ),
            )[
                0
            ]

        realization_members = sorted(
            config_groups[
                selected_config
            ],
            key=member_sort_key,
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

                "grid_label":
                    grid_label,

                "preferred_member":
                    preferred_member,

                "selected_config":
                    config_string(
                        selected_config
                    ),

                "n_catalogue_realizations":
                    len(
                        realization_members
                    ),

                "realization_members":
                    ";".join(
                        realization_members
                    ),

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
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# PRE-FLIGHT MEMBER VALIDATION
# ============================================================

def validate_member(
    catalog,
    model,
    member,
    grid_label,
):

    historical = find_covering_tas_store(
        catalog=catalog,
        model=model,
        experiment="historical",
        member=member,
        grid_label=grid_label,
        required_start_year=HIST_START_YEAR,
        required_end_year=HIST_END_YEAR,
    )

    if historical is None:

        return None, (
            "historical does not span "
            f"{HIST_START_YEAR}-{HIST_END_YEAR}"
        )

    future = find_covering_tas_store(
        catalog=catalog,
        model=model,
        experiment="ssp245",
        member=member,
        grid_label=grid_label,
        required_start_year=FUT_START_YEAR,
        required_end_year=FUT_END_YEAR,
    )

    if future is None:

        return None, (
            "ssp245 does not span "
            f"{FUT_START_YEAR}-{FUT_END_YEAR}"
        )

    return {
        "historical_zstore":
            historical[
                "zstore"
            ],

        "historical_first_year":
            historical[
                "first_year"
            ],

        "historical_last_year":
            historical[
                "last_year"
            ],

        "ssp245_zstore":
            future[
                "zstore"
            ],

        "ssp245_first_year":
            future[
                "first_year"
            ],

        "ssp245_last_year":
            future[
                "last_year"
            ],
    }, None


# ============================================================
# SELECT VALID MODELS / MEMBERS
# ============================================================

def select_models_and_members(
    candidates,
    catalog,
    args,
):

    if candidates.empty:

        raise RuntimeError(
            "No eligible multi-member models found."
        )

    candidates = candidates.copy()

    if args.models:

        unavailable = [
            model
            for model in args.models
            if model
            not in set(
                candidates[
                    "source_id"
                ]
            )
        ]

        if unavailable:

            raise RuntimeError(
                "Requested models unavailable:\n  "
                +
                "\n  ".join(
                    unavailable
                )
            )

        model_order = list(
            args.models
        )

    else:

        eligible = candidates.loc[
            candidates[
                "n_catalogue_realizations"
            ]
            >=
            args.min_members
        ].copy()

        if eligible.empty:

            eligible = candidates.loc[
                candidates[
                    "n_catalogue_realizations"
                ]
                >=
                2
            ].copy()

        eligible = eligible.sort_values(
            [
                "n_catalogue_realizations",
                "source_id",
            ],
            ascending=[
                False,
                True,
            ],
        )

        model_order = eligible[
            "source_id"
        ].tolist()

    selection_records = []

    accepted_models = 0

    print()
    print(
        "Validating actual Zarr time coverage..."
    )

    print(
        "---------------------------------------"
    )

    for model in model_order:

        row = candidates.loc[
            candidates[
                "source_id"
            ]
            ==
            model
        ].iloc[
            0
        ]

        grid_label = str(
            row[
                "grid_label"
            ]
        )

        preferred_member = str(
            row[
                "preferred_member"
            ]
        )

        members = [
            member
            for member in str(
                row[
                    "realization_members"
                ]
            ).split(
                ";"
            )
            if member
        ]

        members = sorted(
            members,
            key=member_sort_key,
        )

        ordered_members = []

        if preferred_member in members:

            ordered_members.append(
                preferred_member
            )

        for member in members:

            if member not in ordered_members:

                ordered_members.append(
                    member
                )

        valid_records = []

        print()
        print(
            model
        )

        for member in ordered_members:

            print(
                f"  checking {member} ... ",
                end="",
                flush=True,
            )

            coverage, reason = validate_member(
                catalog=catalog,
                model=model,
                member=member,
                grid_label=grid_label,
            )

            if coverage is None:

                print(
                    f"REJECTED ({reason})"
                )

                continue

            print(
                "OK"
            )

            valid_records.append(
                {
                    "source_id":
                        model,

                    "institution_id":
                        row[
                            "institution_id"
                        ],

                    "grid_label":
                        grid_label,

                    "member_id":
                        member,

                    "member_configuration":
                        row[
                            "selected_config"
                        ],

                    "preferred_member":
                        preferred_member,

                    "primary_member":
                        bool(
                            member
                            ==
                            preferred_member
                        ),

                    "member_order":
                        len(
                            valid_records
                        ),

                    "n_catalogue_realizations_available":
                        int(
                            row[
                                "n_catalogue_realizations"
                            ]
                        ),

                    "has_sftlf":
                        bool(
                            row[
                                "has_sftlf"
                            ]
                        ),

                    "sftlf_zstore":
                        row[
                            "sftlf_zstore"
                        ],

                    "has_areacella":
                        bool(
                            row[
                                "has_areacella"
                            ]
                        ),

                    "areacella_zstore":
                        row[
                            "areacella_zstore"
                        ],

                    **coverage,
                }
            )

            if (
                len(
                    valid_records
                )
                >=
                args.members_per_model
            ):

                break

        if (
            len(
                valid_records
            )
            <
            args.min_members
        ):

            print(
                f"  model rejected: only "
                f"{len(valid_records)} fully covered members"
            )

            continue

        selection_records.extend(
            valid_records
        )

        accepted_models += 1

        if (
            not args.models
            and
            accepted_models
            >=
            args.n_models
        ):

            break

    selection = pd.DataFrame(
        selection_records
    )

    if selection.empty:

        raise RuntimeError(
            "No models passed the time-coverage validation."
        )

    if (
        not args.models
        and
        selection[
            "source_id"
        ].nunique()
        <
        args.n_models
    ):

        print()
        print(
            "WARNING"
        )

        print(
            f"Requested {args.n_models} models but only "
            f"{selection['source_id'].nunique()} passed "
            "coverage validation."
        )

    selection.to_csv(
        SELECTION_CSV,
        index=False,
    )

    return selection


# ============================================================
# PERIOD AND UNITS
# ============================================================

def subset_period(
    da,
    start,
    end,
):

    return da.sel(
        time=slice(
            start,
            end,
        )
    )


def to_celsius(
    da,
):

    units = str(
        da.attrs.get(
            "units",
            ""
        )
    ).lower()

    if (
        units in {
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


# ============================================================
# STATIC FIELD ALIGNMENT
# ============================================================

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


# ============================================================
# AREA FALLBACK
# ============================================================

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


# ============================================================
# LAND MASK AND AREA
# ============================================================

def load_fixed_fields(
    selection_row,
    target,
):

    if not as_bool(
        selection_row[
            "has_sftlf"
        ]
    ):

        raise RuntimeError(
            f"{selection_row['source_id']} lacks sftlf."
        )

    sftlf_store = str(
        selection_row[
            "sftlf_zstore"
        ]
    )

    sftlf_ds = open_zarr_dataset(
        sftlf_store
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

    if as_bool(
        selection_row[
            "has_areacella"
        ]
    ):

        area_store = str(
            selection_row[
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

            area = align_static_field(
                area,
                target,
            )

        else:

            area = approximate_relative_area(
                target
            )

    else:

        area = approximate_relative_area(
            target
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


# ============================================================
# HISTORICAL WARM SEASON
# ============================================================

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

    candidate_means = []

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

        candidate_means.append(
            season_mean.expand_dims(
                season_start=[
                    start_month
                ]
            )
        )

    all_seasons = xr.concat(
        candidate_means,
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


# ============================================================
# LOCAL SEASON MASK
# ============================================================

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


# ============================================================
# HISTORICAL P95
# ============================================================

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

    quantile_input = seasonal_historical.chunk(
        chunks
    )

    threshold = quantile_input.quantile(
        0.95,
        dim="time",
        skipna=True,
    )

    if "quantile" in threshold.dims:

        threshold = threshold.squeeze(
            "quantile",
            drop=True,
        )

    return threshold.compute()


# ============================================================
# WEIGHTED SPATIAL MEAN
# ============================================================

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


# ============================================================
# LATITUDE FIELD
# ============================================================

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


# ============================================================
# EXACT MEMBER DECOMPOSITION
# ============================================================

def calculate_member_diagnostics(
    historical_tas,
    future_tas,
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

    future_mask = local_season_mask(
        future_tas,
        season_start,
    )

    T0 = historical_tas.where(
        historical_mask
    )

    T1 = future_tas.where(
        future_mask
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
                    region[
                        "name"
                    ]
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


# ============================================================
# PROCESS MEMBER
# ============================================================

def process_member(
    selection_row,
):

    model = str(
        selection_row[
            "source_id"
        ]
    )

    member = str(
        selection_row[
            "member_id"
        ]
    )

    grid_label = str(
        selection_row[
            "grid_label"
        ]
    )

    print()
    print(
        "-" * 76
    )

    print(
        f"{model} | {member} | {grid_label}"
    )

    print(
        "-" * 76
    )

    historical_ds = open_zarr_dataset(
        str(
            selection_row[
                "historical_zstore"
            ]
        )
    )

    future_ds = open_zarr_dataset(
        str(
            selection_row[
                "ssp245_zstore"
            ]
        )
    )

    try:

        historical_tas = to_celsius(
            subset_period(
                historical_ds[
                    "tas"
                ],
                HIST_START,
                HIST_END,
            )
        )

        future_tas = to_celsius(
            subset_period(
                future_ds[
                    "tas"
                ],
                FUT_START,
                FUT_END,
            )
        )

        if historical_tas.sizes.get(
            "time",
            0
        ) == 0:

            raise RuntimeError(
                "Historical time selection is empty despite preflight."
            )

        if future_tas.sizes.get(
            "time",
            0
        ) == 0:

            raise RuntimeError(
                "Future time selection is empty despite preflight."
            )

        print(
            f"Historical days: "
            f"{historical_tas.sizes['time']}"
        )

        print(
            f"Future days: "
            f"{future_tas.sizes['time']}"
        )

        land, weight = load_fixed_fields(
            selection_row=selection_row,
            target=historical_tas,
        )

        (
            global_result,
            regional_records,
        ) = calculate_member_diagnostics(
            historical_tas=historical_tas,
            future_tas=future_tas,
            land=land,
            weight=weight,
        )

    finally:

        historical_ds.close()
        future_ds.close()

    metadata = {
        "source_id":
            model,

        "member_id":
            member,

        "member_configuration":
            str(
                selection_row[
                    "member_configuration"
                ]
            ),

        "institution_id":
            str(
                selection_row[
                    "institution_id"
                ]
            ),

        "grid_label":
            grid_label,

        "primary_member":
            bool(
                selection_row[
                    "primary_member"
                ]
            ),
    }

    global_result.update(
        metadata
    )

    for record in regional_records:

        record.update(
            metadata
        )

    print(
        f"Delta mu = "
        f"{global_result['delta_mu']:.3f} °C"
    )

    print(
        f"DeltaB   = "
        f"{global_result['deltaB']:.3f} °C d"
    )

    print(
        f"I        = "
        f"{global_result['I']:.3f} °C d"
    )

    print(
        f"R        = "
        f"{global_result['R']:.3f} °C d"
    )

    print(
        f"D        = "
        f"{global_result['D']:.3f} °C d"
    )

    print(
        f"closure  = "
        f"{global_result['max_abs_closure']:.3e} °C d"
    )

    return (
        global_result,
        regional_records,
    )


# ============================================================
# RESUME / CHECKPOINT
# ============================================================

def current_selection_keys(
    selection,
):

    return set(
        zip(
            selection[
                "source_id"
            ].astype(str),
            selection[
                "member_id"
            ].astype(str),
        )
    )


def filter_old_global_to_selection(
    dataframe,
    selection_keys,
):

    keep = [
        (
            str(
                row[
                    "source_id"
                ]
            ),
            str(
                row[
                    "member_id"
                ]
            ),
        )
        in
        selection_keys
        for _, row in dataframe.iterrows()
    ]

    return dataframe.loc[
        keep
    ].copy()


def filter_old_regional_to_selection(
    dataframe,
    selection_keys,
):

    keep = [
        (
            str(
                row[
                    "source_id"
                ]
            ),
            str(
                row[
                    "member_id"
                ]
            ),
        )
        in
        selection_keys
        for _, row in dataframe.iterrows()
    ]

    return dataframe.loc[
        keep
    ].copy()


def run_multimember_analysis(
    selection,
    resume,
):

    global_records = []
    regional_records = []

    completed = set()

    selection_keys = current_selection_keys(
        selection
    )

    if (
        resume
        and
        GLOBAL_CSV.exists()
    ):

        old_global = pd.read_csv(
            GLOBAL_CSV
        )

        old_global = filter_old_global_to_selection(
            old_global,
            selection_keys,
        )

        global_records = old_global.to_dict(
            orient="records"
        )

        completed = set(
            zip(
                old_global[
                    "source_id"
                ].astype(str),
                old_global[
                    "member_id"
                ].astype(str),
            )
        )

        if REGIONAL_CSV.exists():

            old_regional = pd.read_csv(
                REGIONAL_CSV
            )

            old_regional = (
                filter_old_regional_to_selection(
                    old_regional,
                    selection_keys,
                )
            )

            regional_records = (
                old_regional
                .to_dict(
                    orient="records"
                )
            )

        print()
        print(
            f"Resume mode: "
            f"{len(completed)} valid completed members retained."
        )

    for _, row in selection.iterrows():

        key = (
            str(
                row[
                    "source_id"
                ]
            ),
            str(
                row[
                    "member_id"
                ]
            ),
        )

        if key in completed:

            print(
                f"Skipping completed "
                f"{key[0]} {key[1]}"
            )

            continue

        (
            global_result,
            regional_results,
        ) = process_member(
            selection_row=row,
        )

        global_records.append(
            global_result
        )

        regional_records.extend(
            regional_results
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
            key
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


# ============================================================
# WITHIN / BETWEEN MODEL SPREAD
# ============================================================

def variance_summary(
    global_df,
):

    metrics = [
        "delta_mu",
        "deltaB",
        "I",
        "R",
        "D",
    ]

    records = []

    for metric in metrics:

        model_stats = (
            global_df
            .groupby(
                "source_id"
            )[
                metric
            ]
            .agg(
                [
                    "mean",
                    "std",
                    "min",
                    "max",
                    "count",
                ]
            )
        )

        model_stats[
            "range"
        ] = (
            model_stats[
                "max"
            ]
            -
            model_stats[
                "min"
            ]
        )

        valid = (
            model_stats[
                "count"
            ]
            >
            1
        ) & np.isfinite(
            model_stats[
                "std"
            ]
        )

        numerator = np.sum(
            (
                model_stats.loc[
                    valid,
                    "count",
                ]
                -
                1
            )
            *
            model_stats.loc[
                valid,
                "std",
            ]
            ** 2
        )

        denominator = np.sum(
            model_stats.loc[
                valid,
                "count",
            ]
            -
            1
        )

        if denominator > 0:

            pooled_within_variance = (
                numerator
                /
                denominator
            )

            pooled_within_sd = np.sqrt(
                pooled_within_variance
            )

        else:

            pooled_within_variance = np.nan
            pooled_within_sd = np.nan

        model_means = model_stats[
            "mean"
        ].to_numpy(
            dtype=float
        )

        between_model_sd = np.nanstd(
            model_means,
            ddof=1,
        )

        if (
            np.isfinite(
                pooled_within_sd
            )
            and
            np.isfinite(
                between_model_sd
            )
            and
            between_model_sd
            >
            0
        ):

            ratio = (
                pooled_within_sd
                /
                between_model_sd
            )

        else:

            ratio = np.nan

        variance_sum = (
            pooled_within_variance
            +
            between_model_sd
            ** 2
        )

        if (
            np.isfinite(
                variance_sum
            )
            and
            variance_sum
            >
            0
        ):

            between_fraction = (
                between_model_sd
                ** 2
                /
                variance_sum
            )

        else:

            between_fraction = np.nan

        records.append(
            {
                "metric":
                    metric,

                "n_models":
                    len(
                        model_stats
                    ),

                "n_members_total":
                    len(
                        global_df
                    ),

                "median_within_model_sd":
                    float(
                        np.nanmedian(
                            model_stats[
                                "std"
                            ]
                        )
                    ),

                "maximum_within_model_sd":
                    float(
                        np.nanmax(
                            model_stats[
                                "std"
                            ]
                        )
                    ),

                "pooled_within_model_sd":
                    float(
                        pooled_within_sd
                    ),

                "between_model_sd_of_member_means":
                    float(
                        between_model_sd
                    ),

                "pooled_within_to_between_sd_ratio":
                    float(
                        ratio
                    ),

                "between_fraction_of_variance_proxy":
                    float(
                        between_fraction
                    ),

                "median_within_model_range":
                    float(
                        np.nanmedian(
                            model_stats[
                                "range"
                            ]
                        )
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


# ============================================================
# QA
# ============================================================

def make_qa(
    selection,
    global_df,
):

    closure = np.abs(
        global_df[
            "max_abs_closure"
        ].to_numpy(
            dtype=float
        )
    )

    member_counts = (
        global_df
        .groupby(
            "source_id"
        )[
            "member_id"
        ]
        .nunique()
    )

    configurations = (
        selection
        .groupby(
            "source_id"
        )[
            "member_configuration"
        ]
        .nunique()
    )

    max_closure = float(
        np.nanmax(
            closure
        )
    )

    qa = pd.DataFrame(
        [
            {
                "n_selected_models":
                    int(
                        selection[
                            "source_id"
                        ].nunique()
                    ),

                "n_selected_members":
                    int(
                        len(
                            selection
                        )
                    ),

                "n_completed_models":
                    int(
                        global_df[
                            "source_id"
                        ].nunique()
                    ),

                "n_completed_members":
                    int(
                        len(
                            global_df
                        )
                    ),

                "minimum_members_per_completed_model":
                    int(
                        member_counts.min()
                    ),

                "maximum_members_per_completed_model":
                    int(
                        member_counts.max()
                    ),

                "all_models_use_single_i_p_f_configuration":
                    bool(
                        (
                            configurations
                            ==
                            1
                        ).all()
                    ),

                "maximum_absolute_decomposition_closure_error_Cday":
                    max_closure,

                "closure_threshold_Cday":
                    1.0e-5,

                "all_closure_errors_below_threshold":
                    bool(
                        max_closure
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


# ============================================================
# FIGURE PANEL
# ============================================================

def plot_member_panel(
    ax,
    dataframe,
    metric,
    title,
    ylabel,
    letter,
):

    models = (
        dataframe[
            "source_id"
        ]
        .drop_duplicates()
        .tolist()
    )

    x = np.arange(
        len(
            models
        )
    )

    rng = np.random.default_rng(
        4821
    )

    for model_index, model in enumerate(
        models
    ):

        subset = dataframe.loc[
            dataframe[
                "source_id"
            ]
            ==
            model
        ].copy()

        values = subset[
            metric
        ].to_numpy(
            dtype=float
        )

        jitter = rng.uniform(
            -0.10,
            0.10,
            size=len(
                subset
            ),
        )

        if len(
            values
        ) > 1:

            ax.vlines(
                model_index,
                np.nanmin(
                    values
                ),
                np.nanmax(
                    values
                ),
                color="0.72",
                linewidth=1.4,
                zorder=1,
            )

        primary = (
            subset[
                "primary_member"
            ]
            .astype(bool)
            .to_numpy()
        )

        non_primary = (
            ~primary
        )

        if non_primary.any():

            ax.scatter(
                np.full(
                    non_primary.sum(),
                    model_index,
                )
                +
                jitter[
                    non_primary
                ],
                values[
                    non_primary
                ],
                s=22,
                facecolor=COLORS[
                    metric
                ],
                edgecolor="white",
                linewidth=0.4,
                alpha=0.78,
                zorder=3,
            )

        if primary.any():

            ax.scatter(
                np.full(
                    primary.sum(),
                    model_index,
                )
                +
                jitter[
                    primary
                ],
                values[
                    primary
                ],
                s=36,
                marker="D",
                facecolor="white",
                edgecolor=COLORS[
                    metric
                ],
                linewidth=1.0,
                zorder=5,
            )

        ax.scatter(
            model_index,
            np.nanmean(
                values
            ),
            marker="_",
            s=62,
            color="black",
            linewidth=1.4,
            zorder=6,
        )

    if metric == "D":

        ax.axhline(
            0,
            color="0.5",
            linewidth=0.7,
            linestyle="--",
            zorder=0,
        )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        models,
        rotation=32,
        ha="right",
    )

    ax.set_ylabel(
        ylabel,
        fontweight="bold",
    )

    ax.set_title(
        title,
        loc="left",
        pad=4,
    )

    panel_label(
        ax,
        letter,
    )

    clean_axis(
        ax
    )


# ============================================================
# FIGURE
# ============================================================

def make_figure(
    global_df,
):

    set_publication_style()

    model_order = (
        global_df
        .groupby(
            "source_id"
        )[
            "deltaB"
        ]
        .mean()
        .sort_values()
        .index
        .tolist()
    )

    dataframe = global_df.copy()

    dataframe[
        "_order"
    ] = dataframe[
        "source_id"
    ].map(
        {
            model:
                index
            for index, model in enumerate(
                model_order
            )
        }
    )

    dataframe = dataframe.sort_values(
        [
            "_order",
            "member_id",
        ]
    ).drop(
        columns=[
            "_order"
        ]
    )

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        )
    )

    plot_member_panel(
        axes[
            0,
            0
        ],
        dataframe,
        "deltaB",
        "Future EHD increase",
        r"$\Delta B$ ($^\circ$C d)",
        "a",
    )

    plot_member_panel(
        axes[
            0,
            1
        ],
        dataframe,
        "I",
        "Intensification",
        r"$I$ ($^\circ$C d)",
        "b",
    )

    plot_member_panel(
        axes[
            1,
            0
        ],
        dataframe,
        "R",
        "Exceedance expansion",
        r"$X$ ($^\circ$C d)",
        "c",
    )

    plot_member_panel(
        axes[
            1,
            1
        ],
        dataframe,
        "D",
        "Distribution-change residual",
        r"$D$ ($^\circ$C d)",
        "d",
    )

    #fig.text(
    #    0.50,
    #    0.012,
    #    (
    #        "Points show initial-condition realizations; "
    #        "open diamonds show the preferred main-analysis realization "
    #        "where available; black ticks show model means."
    #    ),
    #    ha="center",
    #    va="bottom",
    #    fontsize=5.8,
    #)

    fig.subplots_adjust(
        left=0.085,
        right=0.985,
        top=0.955,
        bottom=0.205,
        wspace=0.30,
        hspace=0.48,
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
# PRINTING
# ============================================================

def print_catalogue_candidates(
    candidates,
):

    print()
    print(
        "Same-configuration catalogue availability"
    )

    print(
        "-----------------------------------------"
    )

    columns = [
        "source_id",
        "institution_id",
        "grid_label",
        "preferred_member",
        "selected_config",
        "n_catalogue_realizations",
    ]

    print(
        candidates[
            columns
        ]
        .sort_values(
            [
                "n_catalogue_realizations",
                "source_id",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .to_string(
            index=False
        )
    )


def print_selection(
    selection,
):

    print()
    print(
        "Selected multi-member ensemble after coverage validation"
    )

    print(
        "--------------------------------------------------------"
    )

    for model, subset in selection.groupby(
        "source_id",
        sort=False,
    ):

        members = subset[
            "member_id"
        ].tolist()

        configuration = str(
            subset[
                "member_configuration"
            ].iloc[
                0
            ]
        )

        print(
            f"{model:24s} "
            f"config={configuration:8s} "
            f"selected={len(members)}  "
            +
            ", ".join(
                members
            )
        )


def print_variance_summary(
    summary,
):

    print()
    print(
        "Within-model versus between-model spread"
    )

    print(
        "-----------------------------------------"
    )

    for _, row in summary.iterrows():

        print(
            f"{row['metric']:8s}  "
            f"pooled within SD="
            f"{row['pooled_within_model_sd']:.3f}  "
            f"between-model SD="
            f"{row['between_model_sd_of_member_means']:.3f}  "
            f"ratio="
            f"{row['pooled_within_to_between_sd_ratio']:.3f}"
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
        "ROBUSTNESS 2/3 — MULTI-MEMBER INTERNAL-VARIABILITY SENSITIVITY"
    )

    print(
        "=" * 78
    )

    analysis_models = load_main_models()

    print()
    print(
        f"Main-analysis models: "
        f"{len(analysis_models)}"
    )

    inventory = load_inventory(
        args.inventory
    )

    catalog = load_pangeo_catalog()

    candidates = discover_multimember_candidates(
        catalog=catalog,
        inventory=inventory,
        analysis_models=analysis_models,
    )

    print_catalogue_candidates(
        candidates
    )

    selection = select_models_and_members(
        candidates=candidates,
        catalog=catalog,
        args=args,
    )

    print_selection(
        selection
    )

    (
        global_df,
        regional_df,
    ) = run_multimember_analysis(
        selection=selection,
        resume=args.resume,
    )

    numeric_columns = [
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

    for column in numeric_columns:

        global_df[
            column
        ] = pd.to_numeric(
            global_df[
                column
            ],
            errors="coerce",
        )

    summary = variance_summary(
        global_df
    )

    qa = make_qa(
        selection,
        global_df,
    )

    make_figure(
        global_df
    )

    print_variance_summary(
        summary
    )

    print()
    print(
        "QA"
    )

    print(
        "--"
    )

    print(
        f"Completed models: "
        f"{int(qa['n_completed_models'].iloc[0])}"
    )

    print(
        f"Completed members: "
        f"{int(qa['n_completed_members'].iloc[0])}"
    )

    print(
        "Single i/p/f configuration per model: "
        f"{bool(qa['all_models_use_single_i_p_f_configuration'].iloc[0])}"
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
        SELECTION_CSV,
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