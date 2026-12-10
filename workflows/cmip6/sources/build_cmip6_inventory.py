#!/usr/bin/env python3
"""
00_build_cmip6_inventory.py

Build a reproducible CMIP6 inventory for the project:

"Sub-threshold temperature structure explains climate-model spread
 in future extreme-heat burden"

Primary analysis:
    historical daily tas : 1985-2014
    SSP2-4.5 daily tas   : 2071-2100

Selection rules
---------------
1. Require daily tas for BOTH historical and ssp245.
2. Require the SAME member_id in historical and ssp245.
3. Require the SAME grid_label in historical and ssp245.
4. Prefer r1i1p1f1.
5. Otherwise choose the lowest common member deterministically.
6. Prefer native grid "gn".
7. Find model-native fixed fields:
       sftlf
       areacella
   on the selected grid.
8. Do not download climate fields.

Output
------
cmip6_inventory/cmip6_tas_historical_ssp245_inventory.csv
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

CATALOG_CSV = (
    "https://cmip6.storage.googleapis.com/pangeo-cmip6.csv"
)

HIST_EXPERIMENT = "historical"
FUTURE_EXPERIMENT = "ssp245"

PRIMARY_VARIABLE = "tas"
PRIMARY_TABLE = "day"

PREFERRED_MEMBER = "r1i1p1f1"

GRID_PRIORITY = (
    "gn",
    "gr",
    "gr1",
    "gm",
)

OUTDIR = Path("cmip6_inventory")
OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTFILE = (
    OUTDIR
    / "cmip6_tas_historical_ssp245_inventory.csv"
)


# ============================================================
# HELPERS
# ============================================================

def member_sort_key(member):
    """
    Sort CMIP6 member IDs numerically.

    r1i1p1f1 < r2i1p1f1 < r10i1p1f1
    """
    m = re.fullmatch(
        r"r(\d+)i(\d+)p(\d+)f(\d+)",
        str(member),
    )

    if m:
        return tuple(
            map(int, m.groups())
        )

    return (
        999999,
        str(member),
    )


def choose_member(common_members):
    common_members = set(
        common_members
    )

    if PREFERRED_MEMBER in common_members:
        return PREFERRED_MEMBER

    if not common_members:
        return None

    return sorted(
        common_members,
        key=member_sort_key,
    )[0]


def choose_grid(common_grids):
    common_grids = set(
        common_grids
    )

    if not common_grids:
        return None

    for grid in GRID_PRIORITY:
        if grid in common_grids:
            return grid

    return sorted(
        common_grids
    )[0]


def dataset_rows(
    df,
    source,
    experiment,
    member,
    grid,
    variable,
    table,
):
    """
    Return catalog rows matching a model dataset.
    """
    q = df[
        (df["source_id"] == source)
        & (df["experiment_id"] == experiment)
        & (df["member_id"] == member)
        & (df["grid_label"] == grid)
        & (df["variable_id"] == variable)
        & (df["table_id"] == table)
    ].copy()

    if "zstore" in q.columns:
        q = q.drop_duplicates(
            subset=["zstore"]
        )

    return q


def one_dataset_row(
    df,
    source,
    experiment,
    member,
    grid,
    variable,
    table,
):
    """
    Select one deterministic dataset row.
    """

    q = dataset_rows(
        df=df,
        source=source,
        experiment=experiment,
        member=member,
        grid=grid,
        variable=variable,
        table=table,
    )

    if q.empty:
        return None

    # The Pangeo catalog generally already points to
    # the consolidated cloud dataset. If duplicates
    # remain, sort deterministically.
    sort_cols = [
        c for c in [
            "activity_id",
            "institution_id",
            "zstore",
        ]
        if c in q.columns
    ]

    if sort_cols:
        q = q.sort_values(
            sort_cols
        )

    return q.iloc[0]


def has_dataset(
    df,
    source,
    experiment,
    member,
    variable,
    table,
):
    q = df[
        (df["source_id"] == source)
        & (df["experiment_id"] == experiment)
        & (df["member_id"] == member)
        & (df["variable_id"] == variable)
        & (df["table_id"] == table)
    ]

    return not q.empty


def find_static_row(
    df,
    source,
    grid,
    variable,
    member=None,
    institution=None,
):
    """
    Find an fx field such as sftlf or areacella.

    Preference order:
      1. selected grid
      2. same institution, when available
      3. same member, when available
      4. CMIP activity
      5. historical experiment
      6. deterministic zstore ordering

    Fixed fields can have different catalog metadata conventions
    across modelling centres, so experiment/member are not required.
    """

    q = df[
        (df["source_id"] == source)
        & (df["grid_label"] == grid)
        & (df["variable_id"] == variable)
        & (df["table_id"] == "fx")
    ].copy()

    if q.empty:
        return None

    q = q.drop_duplicates(
        subset=["zstore"]
    )

    # --------------------------------------------------------
    # Ranking fields
    # --------------------------------------------------------

    if institution is not None:
        q["_institution_rank"] = np.where(
            q["institution_id"]
            .astype(str)
            == str(institution),
            0,
            1,
        )
    else:
        q["_institution_rank"] = 0

    if member is not None:
        q["_member_rank"] = np.where(
            q["member_id"]
            .astype(str)
            == str(member),
            0,
            1,
        )
    else:
        q["_member_rank"] = 0

    if "activity_id" in q.columns:
        q["_activity_rank"] = np.where(
            q["activity_id"]
            .astype(str)
            == "CMIP",
            0,
            1,
        )
    else:
        q["_activity_rank"] = 0

    if "experiment_id" in q.columns:
        q["_experiment_rank"] = np.select(
            [
                q["experiment_id"]
                .astype(str)
                == "historical",

                q["experiment_id"]
                .astype(str)
                == "piControl",
            ],
            [
                0,
                1,
            ],
            default=2,
        )
    else:
        q["_experiment_rank"] = 0

    q = q.sort_values(
        [
            "_institution_rank",
            "_member_rank",
            "_activity_rank",
            "_experiment_rank",
            "zstore",
        ]
    )

    return q.iloc[0]


# ============================================================
# LOAD CATALOG
# ============================================================

print(
    "Reading CMIP6 cloud catalog ..."
)

cat = pd.read_csv(
    CATALOG_CSV
)

print(
    f"Catalog rows: {len(cat):,}"
)

print(
    "Models in catalog:",
    cat["source_id"].nunique(),
)

required_cols = {
    "activity_id",
    "institution_id",
    "source_id",
    "experiment_id",
    "member_id",
    "table_id",
    "variable_id",
    "grid_label",
    "zstore",
}

missing = (
    required_cols
    - set(cat.columns)
)

if missing:
    raise RuntimeError(
        "Catalog is missing required columns: "
        f"{sorted(missing)}"
    )


# ============================================================
# PRIMARY DAILY tas SUBSET
# ============================================================

daily_tas = cat[
    (cat["table_id"] == PRIMARY_TABLE)
    & (
        cat["variable_id"]
        == PRIMARY_VARIABLE
    )
    & (
        cat["experiment_id"].isin(
            [
                HIST_EXPERIMENT,
                FUTURE_EXPERIMENT,
            ]
        )
    )
].copy()

print(
    "Models with relevant daily tas:",
    daily_tas["source_id"].nunique(),
)


# ============================================================
# BUILD INVENTORY
# ============================================================

records = []

for source in sorted(
    daily_tas["source_id"].unique()
):

    model = daily_tas[
        daily_tas["source_id"]
        == source
    ]

    hist = model[
        model["experiment_id"]
        == HIST_EXPERIMENT
    ]

    fut = model[
        model["experiment_id"]
        == FUTURE_EXPERIMENT
    ]

    if hist.empty or fut.empty:
        continue

    # --------------------------------------------------------
    # Same member in both experiments
    # --------------------------------------------------------

    common_members = (
        set(
            hist["member_id"]
            .dropna()
        )
        &
        set(
            fut["member_id"]
            .dropna()
        )
    )

    member = choose_member(
        common_members
    )

    if member is None:
        continue

    hist_member = hist[
        hist["member_id"]
        == member
    ]

    fut_member = fut[
        fut["member_id"]
        == member
    ]

    # --------------------------------------------------------
    # Same grid in both experiments
    # --------------------------------------------------------

    common_grids = (
        set(
            hist_member[
                "grid_label"
            ].dropna()
        )
        &
        set(
            fut_member[
                "grid_label"
            ].dropna()
        )
    )

    grid = choose_grid(
        common_grids
    )

    if grid is None:
        continue

    hist_row = one_dataset_row(
        df=cat,
        source=source,
        experiment=HIST_EXPERIMENT,
        member=member,
        grid=grid,
        variable="tas",
        table="day",
    )

    future_row = one_dataset_row(
        df=cat,
        source=source,
        experiment=FUTURE_EXPERIMENT,
        member=member,
        grid=grid,
        variable="tas",
        table="day",
    )

    if (
        hist_row is None
        or future_row is None
    ):
        continue

    institution = hist_row[
        "institution_id"
    ]

    # --------------------------------------------------------
    # Static land fields
    # --------------------------------------------------------

    sftlf_row = find_static_row(
        df=cat,
        source=source,
        grid=grid,
        variable="sftlf",
        member=member,
        institution=institution,
    )

    areacella_row = find_static_row(
        df=cat,
        source=source,
        grid=grid,
        variable="areacella",
        member=member,
        institution=institution,
    )

    # --------------------------------------------------------
    # Optional variables
    # --------------------------------------------------------

    tasmax_hist = has_dataset(
        cat,
        source,
        HIST_EXPERIMENT,
        member,
        variable="tasmax",
        table="day",
    )

    tasmax_future = has_dataset(
        cat,
        source,
        FUTURE_EXPERIMENT,
        member,
        variable="tasmax",
        table="day",
    )

    monthly_tas_hist = has_dataset(
        cat,
        source,
        HIST_EXPERIMENT,
        member,
        variable="tas",
        table="Amon",
    )

    monthly_tas_future = has_dataset(
        cat,
        source,
        FUTURE_EXPERIMENT,
        member,
        variable="tas",
        table="Amon",
    )

    records.append(
        {
            "institution_id":
                institution,

            "source_id":
                source,

            "member_id":
                member,

            "grid_label":
                grid,

            "preferred_member":
                member
                == PREFERRED_MEMBER,

            "historical_daily_tas":
                True,

            "ssp245_daily_tas":
                True,

            "historical_zstore":
                hist_row["zstore"],

            "ssp245_zstore":
                future_row["zstore"],

            # ------------------------------
            # Static fields
            # ------------------------------

            "has_sftlf":
                sftlf_row
                is not None,

            "sftlf_zstore":
                (
                    sftlf_row["zstore"]
                    if sftlf_row
                    is not None
                    else np.nan
                ),

            "has_areacella":
                areacella_row
                is not None,

            "areacella_zstore":
                (
                    areacella_row["zstore"]
                    if areacella_row
                    is not None
                    else np.nan
                ),

            # ------------------------------
            # Optional fields
            # ------------------------------

            "historical_daily_tasmax":
                tasmax_hist,

            "ssp245_daily_tasmax":
                tasmax_future,

            "historical_monthly_tas":
                monthly_tas_hist,

            "ssp245_monthly_tas":
                monthly_tas_future,
        }
    )


inventory = pd.DataFrame(
    records
)

if inventory.empty:
    raise RuntimeError(
        "No eligible models found."
    )

inventory = (
    inventory
    .sort_values(
        [
            "institution_id",
            "source_id",
        ]
    )
    .reset_index(drop=True)
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("CMIP6 INVENTORY")
print("=" * 70)

print(
    f"Eligible models: "
    f"{len(inventory)}"
)

print(
    "Using r1i1p1f1:",
    int(
        inventory[
            "preferred_member"
        ].sum()
    ),
)

print(
    "Models with sftlf:",
    int(
        inventory[
            "has_sftlf"
        ].sum()
    ),
)

print(
    "Models with areacella:",
    int(
        inventory[
            "has_areacella"
        ].sum()
    ),
)

print(
    "Models with BOTH static fields:",
    int(
        (
            inventory["has_sftlf"]
            & inventory["has_areacella"]
        ).sum()
    ),
)

print(
    "Models with tasmax in "
    "historical + SSP245:",
    int(
        (
            inventory[
                "historical_daily_tasmax"
            ]
            &
            inventory[
                "ssp245_daily_tasmax"
            ]
        ).sum()
    ),
)

print()
print("Grid labels:")

print(
    inventory[
        "grid_label"
    ]
    .value_counts(
        dropna=False
    )
    .to_string()
)

print()
print(
    inventory[
        [
            "institution_id",
            "source_id",
            "member_id",
            "grid_label",
            "has_sftlf",
            "has_areacella",
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

inventory.to_csv(
    OUTFILE,
    index=False,
)

print()
print(
    "Saved:"
)

print(
    OUTFILE.resolve()
)