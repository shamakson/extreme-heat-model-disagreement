#!/usr/bin/env python3
"""
01_historical_diagnostics.py

Historical CMIP6 diagnostics for:

    "Sub-threshold temperature structure explains climate-model spread
     in future extreme-heat burden"

PURPOSE
-------
For each selected CMIP6 model:

1. Open historical daily tas lazily from the frozen inventory manifest.
2. Restrict to 1985-2014.
3. Load model-native:
       - sftlf
       - areacella, when available
4. Retain primary land cells:
       sftlf >= 50%
5. Determine the climatologically warmest consecutive 3-month season
   independently at every native-grid land cell.
6. Calculate historical:
       - mean temperature
       - standard deviation
       - skewness
       - P50
       - P95
       - P95-P50
       - exceedance probability
       - reference EHD, B0
7. Calculate sub-threshold diagnostics for:
       h = 0.5, 1, 2 degC
       - R_h
       - C_h
       - RP_h
       - controlled-shift burden
       - intensification
       - recruitment fraction
8. Calculate non-overlapping 1-degC source-band diagnostics:
       (u-1, u]
       (u-2, u-1]
       (u-3, u-2]
       (u-4, u-3]
9. Verify numerically:
       B(h) - B(0) = I_h + RP_h
       RP_h = 92 R_h C_h
10. Write one compact native-grid NetCDF per model.

SCIENTIFIC CONVENTIONS
----------------------
Historical period:
    1985-2014

Threshold:
    empirical local warm-season P95

Warm season:
    climatologically warmest consecutive 3 calendar months
    independently at each grid cell

Burden normalization:
    92-day-equivalent season

Primary land mask:
    sftlf >= 50%

Area weighting:
    areacella * sftlf / 100

IMPORTANT
---------
All distributional diagnostics are calculated on the model-native
grid before any regridding.

This version deliberately retains model-defined local warm seasons.
A common observationally defined season will later be implemented
as a sensitivity analysis.
"""

from __future__ import annotations

import argparse
import gc
import re
from pathlib import Path

import gcsfs
import numpy as np
import pandas as pd
import xarray as xr

from dask.diagnostics import ProgressBar


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_MANIFEST = (
    "cmip6_inventory/"
    "cmip6_tas_historical_ssp245_inventory.csv"
)

OUTDIR = Path(
    "diagnostics/historical"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

START_DATE = "1985-01-01"
END_DATE = "2014-12-31"

VARIABLE = "tas"

# Common equivalent seasonal length.
SEASON_DAYS = 92.0

# Reservoir widths.
H_VALUES = (
    0.5,
    1.0,
    2.0,
)

# Primary binary land definition.
LAND_THRESHOLD_PERCENT = 50.0

# Require nearly complete daily coverage.
MIN_VALID_FRACTION = 0.99

# Spatial chunk size used after putting all historical time
# values into one chunk for exact temporal quantiles.
HORIZONTAL_CHUNK = 32

# Numerical QA thresholds.
#
# These are much looser than the ~1e-7 closure error observed
# for ACCESS-CM2, but still negligible relative to EHD.
MAX_CLOSURE_ERROR = 1.0e-4
MAX_RP_PRODUCT_ERROR = 1.0e-8


# ============================================================
# SHARED GOOGLE CLOUD FILESYSTEM
# ============================================================
#
# Use ONE filesystem instance for all Zarr stores.
#
# This avoids repeatedly creating separate aiohttp sessions and
# substantially reduces the chance of gcsfs event-loop cleanup
# warnings at interpreter shutdown.
# ============================================================

GCS = gcsfs.GCSFileSystem(
    token="anon",
    access="read_only",
    asynchronous=False,
)


# ============================================================
# BASIC UTILITIES
# ============================================================

def safe_name(text):
    """
    Make a string safe for filenames.
    """

    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(text),
    )


def label_for_h(h):
    """
    Convert reservoir width to filename/variable-safe label.

    Examples
    --------
    0.5 -> 0p5
    1.0 -> 1
    2.0 -> 2
    """

    if float(h).is_integer():

        return str(
            int(h)
        )

    return str(h).replace(
        ".",
        "p",
    )


def is_missing_string(value):
    """
    Identify empty / NaN manifest entries.
    """

    return (
        pd.isna(value)
        or str(value).strip() == ""
        or str(value).lower() == "nan"
    )


def open_cmip_zarr(zstore):
    """
    Open a public CMIP6 Google Cloud Zarr store lazily.

    A single shared GCSFileSystem is used for all stores.
    """

    mapper = GCS.get_mapper(
        str(zstore)
    )

    return xr.open_zarr(
        mapper,
        consolidated=True,
        chunks={},
    )


def infer_spatial_dims(da):
    """
    Return all dimensions except time.

    Handles both:
        time, lat, lon

    and curvilinear-style:
        time, y, x
    """

    return [
        dim
        for dim in da.dims
        if dim != "time"
    ]


def to_celsius(da):
    """
    Convert temperature from Kelvin to degC when required.
    """

    units = str(
        da.attrs.get(
            "units",
            "",
        )
    ).lower().strip()

    kelvin_names = {
        "k",
        "kelvin",
        "degk",
        "degree_k",
        "degrees_k",
    }

    if units in kelvin_names:

        out = (
            da - 273.15
        )

        out.attrs = (
            da.attrs.copy()
        )

        out.attrs[
            "units"
        ] = "degC"

        return out

    return da


def safe_denominator(denominator):
    """
    Replace zero/non-positive denominators with NaN.

    This prevents invalid-value warnings over masked ocean cells
    and empty source bands without suppressing legitimate warnings.
    """

    return denominator.where(
        denominator > 0
    )


# ============================================================
# STATIC FIELD HANDLING
# ============================================================

def prepare_static_field(
    field,
    tas,
    name,
):
    """
    Verify that a static field lies on exactly the same native
    horizontal grid as tas.

    No interpolation or nearest-neighbour matching is allowed.
    """

    field = field.squeeze(
        drop=True
    )

    spatial_dims = infer_spatial_dims(
        tas
    )

    if set(field.dims) != set(
        spatial_dims
    ):

        raise ValueError(
            f"{name}: static-field dimensions "
            f"{field.dims} do not match tas "
            f"spatial dimensions "
            f"{tuple(spatial_dims)}."
        )

    # Put dimensions in the same order as tas.
    field = field.transpose(
        *spatial_dims
    )

    template = tas.isel(
        time=0,
        drop=True,
    )

    try:

        field_aligned, _ = xr.align(
            field,
            template,
            join="exact",
        )

    except ValueError as exc:

        raise ValueError(
            f"{name}: coordinates do not exactly "
            f"match the selected tas native grid. "
            f"No automatic regridding is allowed."
        ) from exc

    return field_aligned


def normalize_sftlf(sftlf):
    """
    Return sftlf in percent.

    CMIP6 standard sftlf is normally already percent.
    """

    units = str(
        sftlf.attrs.get(
            "units",
            "%",
        )
    ).lower().strip()

    out = sftlf.copy()

    fraction_units = {
        "1",
        "fraction",
        "fractional",
    }

    if units in fraction_units:

        out = (
            100.0
            * out
        )

    out.attrs = (
        sftlf.attrs.copy()
    )

    out.attrs[
        "units"
    ] = "%"

    out.attrs[
        "long_name"
    ] = "land area fraction"

    return out


def load_land_fields(
    row,
    tas,
):
    """
    Load native-grid sftlf and areacella.

    sftlf is required.
    areacella is strongly preferred but optional.

    Returns
    -------
    sftlf
    areacella
    land_ds
    area_ds
    """

    # --------------------------------------------------------
    # sftlf
    # --------------------------------------------------------

    sftlf_store = row.get(
        "sftlf_zstore",
        np.nan,
    )

    if is_missing_string(
        sftlf_store
    ):

        raise RuntimeError(
            f"{row['source_id']}: no native-grid "
            "sftlf store available in inventory."
        )

    print(
        "  Opening model-native sftlf ..."
    )

    land_ds = open_cmip_zarr(
        sftlf_store
    )

    if "sftlf" not in land_ds:

        land_ds.close()

        raise KeyError(
            f"{row['source_id']}: "
            "sftlf variable missing from "
            "catalogued static store."
        )

    sftlf = prepare_static_field(
        field=land_ds["sftlf"],
        tas=tas,
        name="sftlf",
    )

    sftlf = normalize_sftlf(
        sftlf
    )

    # --------------------------------------------------------
    # areacella
    # --------------------------------------------------------

    area_ds = None
    areacella = None

    area_store = row.get(
        "areacella_zstore",
        np.nan,
    )

    if not is_missing_string(
        area_store
    ):

        print(
            "  Opening model-native areacella ..."
        )

        area_ds = open_cmip_zarr(
            area_store
        )

        if "areacella" in area_ds:

            areacella = prepare_static_field(
                field=area_ds[
                    "areacella"
                ],
                tas=tas,
                name="areacella",
            )

        else:

            print(
                "  WARNING: areacella store "
                "contains no areacella variable."
            )

            area_ds.close()
            area_ds = None

    else:

        print(
            "  WARNING: no areacella "
            "available for this model."
        )

    return (
        sftlf,
        areacella,
        land_ds,
        area_ds,
    )


# ============================================================
# LOCAL WARM SEASON
# ============================================================

def calculate_local_warm_season(
    tas,
):
    """
    Determine the climatologically warmest consecutive
    three-month season independently at each grid cell.

    Monthly climatological means are given equal weight.

    Examples
    --------
    start = 6  -> JJA
    start = 12 -> DJF

    Ocean cells should already be masked before this function.
    """

    print(
        "  Computing monthly climatology ..."
    )

    monthly_clim = (
        tas
        .groupby(
            "time.month"
        )
        .mean(
            "time",
            skipna=True,
        )
    )

    windows = []

    for start in range(
        1,
        13,
    ):

        months = [
            start,
            (start % 12) + 1,
            ((start + 1) % 12) + 1,
        ]

        score = (
            monthly_clim
            .sel(
                month=months
            )
            .mean(
                "month",
                skipna=True,
            )
        )

        score = score.expand_dims(
            season_start=[
                start
            ]
        )

        windows.append(
            score
        )

    season_scores = xr.concat(
        windows,
        dim="season_start",
    )

    valid = (
        monthly_clim
        .notnull()
        .any(
            "month"
        )
    )

    # argmax returns zero-based index.
    warm_start = (
        season_scores
        .fillna(
            -np.inf
        )
        .argmax(
            "season_start"
        )
        + 1
    )

    warm_start = warm_start.where(
        valid
    )

    print(
        "  Loading warm-season map ..."
    )

    with ProgressBar():

        warm_start = (
            warm_start.compute()
        )

    warm_start.name = (
        "warm_season_start_month"
    )

    warm_start.attrs.update(
        {
            "long_name":
                "start month of climatologically "
                "warmest consecutive three-month season",

            "units":
                "1",

            "valid_min":
                1,

            "valid_max":
                12,

            "comment":
                "0 in output denotes non-land or "
                "otherwise invalid grid cells.",
        }
    )

    return warm_start


def build_local_season_mask(
    tas,
    warm_start,
):
    """
    Boolean local-season mask.

    Modular arithmetic handles seasons crossing December/January.
    """

    month = (
        tas["time"]
        .dt.month
    )

    offset = (
        month
        - warm_start
    ) % 12

    return (
        offset < 3
    )


# ============================================================
# CORE HISTORICAL DIAGNOSTICS
# ============================================================

def historical_diagnostics(
    tas,
    warm_start,
    sftlf,
    areacella=None,
):
    """
    Calculate historical land diagnostics on the native grid.
    """

    spatial_dims = infer_spatial_dims(
        tas
    )

    # ========================================================
    # LAND MASK
    # ========================================================

    land_mask = (
        sftlf
        >= LAND_THRESHOLD_PERCENT
    )

    tas_land = tas.where(
        land_mask
    )

    # ========================================================
    # LOCAL SEASON
    # ========================================================

    print(
        "  Building local warm-season mask ..."
    )

    local_season = build_local_season_mask(
        tas=tas_land,
        warm_start=warm_start,
    )

    season_tas = tas_land.where(
        local_season
    )

    # Exact temporal quantiles require a complete time chunk.
    chunks = {
        "time":
            -1
    }

    for dim in spatial_dims:

        chunks[dim] = (
            HORIZONTAL_CHUNK
        )

    season_tas = season_tas.chunk(
        chunks
    )

    # ========================================================
    # DATA AVAILABILITY
    # ========================================================

    n_valid = (
        season_tas
        .count(
            "time"
        )
    )

    n_expected = (
        local_season
        .sum(
            "time"
        )
    )

    safe_n_expected = safe_denominator(
        n_expected
    )

    safe_n_valid = safe_denominator(
        n_valid
    )

    valid_fraction = (
        n_valid
        / safe_n_expected
    )

    good = (
        land_mask
        &
        (
            valid_fraction
            >= MIN_VALID_FRACTION
        )
    )

    # ========================================================
    # QUANTILES
    # ========================================================

    print(
        "  Constructing P50/P95 calculation ..."
    )

    quantiles = (
        season_tas
        .quantile(
            [
                0.50,
                0.95,
            ],
            dim="time",
            skipna=True,
            method="linear",
        )
    )

    p50 = quantiles.sel(
        quantile=0.50,
        drop=True,
    )

    p95 = quantiles.sel(
        quantile=0.95,
        drop=True,
    )

    p50.name = "p50"
    p95.name = "p95"

    # Fixed historical threshold.
    u = p95

    # ========================================================
    # DISTRIBUTION PROPERTIES
    # ========================================================

    mean_t = (
        season_tas
        .mean(
            "time",
            skipna=True,
        )
    )

    std_t = (
        season_tas
        .std(
            "time",
            skipna=True,
        )
    )

    third_moment = (
        (
            season_tas
            - mean_t
        ) ** 3
    ).mean(
        "time",
        skipna=True,
    )

    safe_std_cubed = (
        std_t ** 3
    ).where(
        std_t > 0
    )

    skewness = (
        third_moment
        / safe_std_cubed
    )

    p95_minus_p50 = (
        p95
        - p50
    )

    # ========================================================
    # REFERENCE EHD
    #
    # B0 = 92 E[(T-u)+]
    # ========================================================

    positive_excess = xr.where(
        season_tas > u,
        season_tas - u,
        0.0,
    )

    positive_excess = positive_excess.where(
        season_tas.notnull()
    )

    b0 = (
        SEASON_DAYS
        *
        positive_excess
        .sum(
            "time",
            skipna=True,
        )
        /
        safe_n_valid
    )

    exceed_count = (
        (
            (season_tas > u)
            &
            season_tas.notnull()
        )
        .sum(
            "time"
        )
    )

    p_exceed = (
        exceed_count
        /
        safe_n_valid
    )

    # ========================================================
    # OUTPUT CONTAINER
    # ========================================================

    output = {

        "warm_season_start_month":
            xr.where(
                warm_start.notnull(),
                warm_start,
                0,
            ).astype(
                "int8"
            ),

        "land_fraction":
            sftlf,

        "land_mask":
            land_mask.astype(
                "int8"
            ),

        "n_expected":
            n_expected.astype(
                "int32"
            ),

        "n_valid":
            n_valid.astype(
                "int32"
            ),

        "valid_fraction":
            valid_fraction,

        "tas_mean":
            mean_t,

        "tas_std":
            std_t,

        "tas_skewness":
            skewness,

        "p50":
            p50,

        "p95":
            p95,

        "p95_minus_p50":
            p95_minus_p50,

        "p_exceed":
            p_exceed,

        "B0":
            b0,
    }

    # ========================================================
    # AREA FIELDS
    # ========================================================

    if areacella is not None:

        output[
            "cell_area"
        ] = areacella

        output[
            "land_area"
        ] = (
            areacella
            * sftlf
            / 100.0
        )

    # ========================================================
    # R_h, C_h, RP_h AND CONTROLLED-WARMING CLOSURE
    # ========================================================

    for h in H_VALUES:

        tag = label_for_h(
            h
        )

        print(
            f"  Constructing h={h:g}°C diagnostics ..."
        )

        # ----------------------------------------------------
        # Source interval:
        #
        #     u-h < T <= u
        # ----------------------------------------------------

        source = (
            (
                season_tas
                > (
                    u - h
                )
            )
            &
            (
                season_tas
                <= u
            )
            &
            season_tas.notnull()
        )

        source_count = (
            source.sum(
                "time"
            )
        )

        safe_source_count = safe_denominator(
            source_count
        )

        # ----------------------------------------------------
        # Occupancy
        #
        # R_h = P(u-h < T <= u)
        # ----------------------------------------------------

        r_h = (
            source_count
            /
            safe_n_valid
        )

        # ----------------------------------------------------
        # Crossing depth
        #
        # C_h = E[T+h-u | u-h<T<=u]
        # ----------------------------------------------------

        crossing_depth = (
            season_tas
            + h
            - u
        ).where(
            source
        )

        c_h = (
            crossing_depth
            .sum(
                "time",
                skipna=True,
            )
            /
            safe_source_count
        )

        # ----------------------------------------------------
        # Exact recruitment
        #
        # RP_h = 92 E[
        #     (T+h-u) 1_(u-h<T<=u)
        # ]
        # ----------------------------------------------------

        rp_h = (
            SEASON_DAYS
            *
            crossing_depth
            .sum(
                "time",
                skipna=True,
            )
            /
            safe_n_valid
        )

        # Independent identity check.
        rp_product = (
            SEASON_DAYS
            * r_h
            * c_h
        )

        # ----------------------------------------------------
        # Existing-exceedance intensification
        #
        # I_h = 92 h P(T>u)
        # ----------------------------------------------------

        intensification = (
            SEASON_DAYS
            * h
            * p_exceed
        )

        # ----------------------------------------------------
        # Controlled translated burden
        #
        # B(h) = 92 E[(T+h-u)+]
        # ----------------------------------------------------

        shifted_excess = xr.where(
            (
                season_tas
                + h
            ) > u,

            season_tas
            + h
            - u,

            0.0,
        )

        shifted_excess = shifted_excess.where(
            season_tas.notnull()
        )

        b_shift = (
            SEASON_DAYS
            *
            shifted_excess
            .sum(
                "time",
                skipna=True,
            )
            /
            safe_n_valid
        )

        delta_b = (
            b_shift
            - b0
        )

        # ----------------------------------------------------
        # Numerical identities
        # ----------------------------------------------------

        closure_error = (
            delta_b
            - intensification
            - rp_h
        )

        product_error = (
            rp_h
            - rp_product
        )

        safe_delta_b = delta_b.where(
            delta_b > 0
        )

        recruitment_fraction = (
            100.0
            * rp_h
            / safe_delta_b
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        output[
            f"R_{tag}"
        ] = r_h

        output[
            f"C_{tag}"
        ] = c_h

        output[
            f"RP_{tag}"
        ] = rp_h

        output[
            f"B_shift_{tag}"
        ] = b_shift

        output[
            f"delta_B_{tag}"
        ] = delta_b

        output[
            f"intensification_{tag}"
        ] = intensification

        output[
            f"recruitment_fraction_{tag}_pct"
        ] = recruitment_fraction

        output[
            f"closure_error_{tag}"
        ] = closure_error

        output[
            f"RP_product_error_{tag}"
        ] = product_error

    # ========================================================
    # DISJOINT 1°C SOURCE BANDS
    #
    # 0 -> 1 : (u-1, u]
    # 1 -> 2 : (u-2, u-1]
    # 2 -> 3 : (u-3, u-2]
    # 3 -> 4 : (u-4, u-3]
    # ========================================================

    print(
        "  Constructing disjoint-band diagnostics ..."
    )

    for upper_shift in range(
        1,
        5,
    ):

        lower_shift = (
            upper_shift
            - 1
        )

        lower_bound = (
            u
            - upper_shift
        )

        upper_bound = (
            u
            - lower_shift
        )

        band = (
            (
                season_tas
                > lower_bound
            )
            &
            (
                season_tas
                <= upper_bound
            )
            &
            season_tas.notnull()
        )

        band_count = (
            band.sum(
                "time"
            )
        )

        band_occupancy = (
            band_count
            /
            safe_n_valid
        )

        # During warming increment:
        #
        # lower_shift -> upper_shift
        #
        # newly recruited temperatures contribute
        #
        # T + upper_shift - u
        #
        new_depth = (
            season_tas
            + float(
                upper_shift
            )
            - u
        ).where(
            band
        )

        q = (
            SEASON_DAYS
            *
            new_depth
            .sum(
                "time",
                skipna=True,
            )
            /
            safe_n_valid
        )

        output[
            f"band_occupancy_"
            f"{lower_shift}_"
            f"{upper_shift}"
        ] = band_occupancy

        output[
            f"Q_{lower_shift}_"
            f"to_{upper_shift}"
        ] = q

    # ========================================================
    # BUILD DATASET
    # ========================================================

    dsout = xr.Dataset(
        output
    )

    # Variables retained everywhere rather than masked
    # to "good" scientific cells.
    preserve = {
        "warm_season_start_month",
        "land_fraction",
        "land_mask",
        "cell_area",
        "land_area",
        "n_expected",
        "n_valid",
        "valid_fraction",
    }

    for name in dsout.data_vars:

        if name not in preserve:

            dsout[name] = (
                dsout[name]
                .where(
                    good
                )
            )

    return dsout


# ============================================================
# VARIABLE METADATA
# ============================================================

def add_variable_attributes(
    ds,
):
    """
    Attach human-readable metadata to output fields.
    """

    attrs = {

        "land_fraction": {
            "long_name":
                "model-native land area fraction",

            "units":
                "%",
        },

        "land_mask": {
            "long_name":
                "primary binary land mask",

            "units":
                "1",

            "comment":
                f"1 where sftlf >= "
                f"{LAND_THRESHOLD_PERCENT:g}%; "
                "0 otherwise.",
        },

        "cell_area": {
            "long_name":
                "model-native grid-cell area",

            "units":
                "m2",
        },

        "land_area": {
            "long_name":
                "fractional land area of grid cell",

            "units":
                "m2",

            "comment":
                "areacella * sftlf / 100",
        },

        "n_expected": {
            "long_name":
                "number of days belonging to the "
                "local warm-season mask",

            "units":
                "day",
        },

        "n_valid": {
            "long_name":
                "number of valid historical "
                "local warm-season daily values",

            "units":
                "day",
        },

        "valid_fraction": {
            "long_name":
                "fraction of expected local-season "
                "daily values that are valid",

            "units":
                "1",
        },

        "tas_mean": {
            "long_name":
                "historical local warm-season "
                "mean temperature",

            "units":
                "degC",
        },

        "tas_std": {
            "long_name":
                "historical local warm-season "
                "daily temperature standard deviation",

            "units":
                "degC",
        },

        "tas_skewness": {
            "long_name":
                "historical local warm-season "
                "daily temperature skewness",

            "units":
                "1",
        },

        "p50": {
            "long_name":
                "historical local warm-season "
                "50th percentile temperature",

            "units":
                "degC",
        },

        "p95": {
            "long_name":
                "historical local warm-season "
                "95th percentile temperature",

            "units":
                "degC",
        },

        "p95_minus_p50": {
            "long_name":
                "historical P95 minus P50 "
                "temperature span",

            "units":
                "degC",
        },

        "p_exceed": {
            "long_name":
                "historical probability of "
                "temperature exceeding local P95",

            "units":
                "1",
        },

        "B0": {
            "long_name":
                "reference extreme heat burden",

            "units":
                "degC day",
        },
    }

    for name, var_attrs in attrs.items():

        if name in ds:

            ds[
                name
            ].attrs.update(
                var_attrs
            )

    # --------------------------------------------------------
    # h-dependent diagnostics
    # --------------------------------------------------------

    for h in H_VALUES:

        tag = label_for_h(
            h
        )

        ds[
            f"R_{tag}"
        ].attrs.update(
            {
                "long_name":
                    f"occupancy of the "
                    f"{h:g} degC sub-threshold reservoir",

                "units":
                    "1",

                "definition":
                    f"P(u-{h:g} < T <= u)",
            }
        )

        ds[
            f"C_{tag}"
        ].attrs.update(
            {
                "long_name":
                    f"mean crossing depth after "
                    f"+{h:g} degC controlled warming",

                "units":
                    "degC",
            }
        )

        ds[
            f"RP_{tag}"
        ].attrs.update(
            {
                "long_name":
                    f"recruitment potential under "
                    f"+{h:g} degC controlled warming",

                "units":
                    "degC day",
            }
        )

        ds[
            f"B_shift_{tag}"
        ].attrs.update(
            {
                "long_name":
                    f"EHD after +{h:g} degC "
                    "controlled translation",

                "units":
                    "degC day",
            }
        )

        ds[
            f"delta_B_{tag}"
        ].attrs.update(
            {
                "long_name":
                    f"EHD increase under +{h:g} degC "
                    "controlled translation",

                "units":
                    "degC day",
            }
        )

        ds[
            f"intensification_{tag}"
        ].attrs.update(
            {
                "long_name":
                    f"existing-exceedance intensification "
                    f"under +{h:g} degC warming",

                "units":
                    "degC day",
            }
        )

        ds[
            f"recruitment_fraction_{tag}_pct"
        ].attrs.update(
            {
                "long_name":
                    f"percentage of +{h:g} degC EHD "
                    "increase supplied by recruitment",

                "units":
                    "%",
            }
        )

        ds[
            f"closure_error_{tag}"
        ].attrs.update(
            {
                "long_name":
                    "numerical residual in "
                    "delta_B = intensification + RP",

                "units":
                    "degC day",
            }
        )

        ds[
            f"RP_product_error_{tag}"
        ].attrs.update(
            {
                "long_name":
                    "numerical residual in "
                    "RP = 92 * R * C",

                "units":
                    "degC day",
            }
        )

    # --------------------------------------------------------
    # Disjoint bands
    # --------------------------------------------------------

    for upper in range(
        1,
        5,
    ):

        lower = (
            upper
            - 1
        )

        ds[
            f"band_occupancy_"
            f"{lower}_{upper}"
        ].attrs.update(
            {
                "long_name":
                    f"occupancy of reference-temperature "
                    f"source band "
                    f"(u-{upper}, u-{lower}]",

                "units":
                    "1",
            }
        )

        ds[
            f"Q_{lower}_to_{upper}"
        ].attrs.update(
            {
                "long_name":
                    f"newly recruited EHD during "
                    f"controlled +{lower} to "
                    f"+{upper} degC warming increment",

                "units":
                    "degC day",
            }
        )

    return ds


# ============================================================
# NUMERICAL QA
# ============================================================

def safe_max_abs(
    da,
):
    """
    Maximum absolute finite value.
    """

    values = np.asarray(
        da.values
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


def run_numerical_qa(
    ds,
):
    """
    Print and enforce numerical closure.
    """

    print()
    print(
        "  Numerical closure checks:"
    )

    failures = []

    for h in H_VALUES:

        tag = label_for_h(
            h
        )

        max_closure = safe_max_abs(
            ds[
                f"closure_error_{tag}"
            ]
        )

        max_product = safe_max_abs(
            ds[
                f"RP_product_error_{tag}"
            ]
        )

        print(
            f"    h={h:g}: "
            f"max |ΔB-I-RP| = "
            f"{max_closure:.3e} "
            f"degC day"
        )

        print(
            "           "
            f"max |RP-92RC| = "
            f"{max_product:.3e} "
            f"degC day"
        )

        if (
            np.isfinite(
                max_closure
            )
            and max_closure
            > MAX_CLOSURE_ERROR
        ):

            failures.append(
                (
                    f"h={h:g}: closure "
                    f"{max_closure:.3e}"
                )
            )

        if (
            np.isfinite(
                max_product
            )
            and max_product
            > MAX_RP_PRODUCT_ERROR
        ):

            failures.append(
                (
                    f"h={h:g}: RP product "
                    f"{max_product:.3e}"
                )
            )

    if failures:

        raise RuntimeError(
            "Numerical QA failed:\n  "
            + "\n  ".join(
                failures
            )
        )


# ============================================================
# SCIENTIFIC QA
# ============================================================

def run_scientific_qa(
    ds,
):
    """
    Check basic inequalities implied by the definitions.
    """

    print()
    print(
        "  Scientific consistency checks:"
    )

    failures = []

    tolerance = 1.0e-6

    # --------------------------------------------------------
    # Reservoir nesting
    #
    # R_0.5 <= R_1 <= R_2
    # --------------------------------------------------------

    r05 = ds[
        "R_0p5"
    ]

    r1 = ds[
        "R_1"
    ]

    r2 = ds[
        "R_2"
    ]

    bad_r05_r1 = (
        (
            r05
            > (
                r1
                + tolerance
            )
        )
        .fillna(False)
        .any()
        .item()
    )

    bad_r1_r2 = (
        (
            r1
            > (
                r2
                + tolerance
            )
        )
        .fillna(False)
        .any()
        .item()
    )

    print(
        "    R_0.5 <= R_1:",
        not bad_r05_r1,
    )

    print(
        "    R_1 <= R_2:",
        not bad_r1_r2,
    )

    if bad_r05_r1:
        failures.append(
            "R_0.5 > R_1 somewhere"
        )

    if bad_r1_r2:
        failures.append(
            "R_1 > R_2 somewhere"
        )

    # --------------------------------------------------------
    # Crossing-depth bounds
    #
    # 0 <= C_h <= h
    # --------------------------------------------------------

    for h in H_VALUES:

        tag = label_for_h(
            h
        )

        c = ds[
            f"C_{tag}"
        ]

        finite = np.isfinite(
            c.values
        )

        if finite.any():

            cmin = float(
                np.nanmin(
                    c.values
                )
            )

            cmax = float(
                np.nanmax(
                    c.values
                )
            )

            print(
                f"    C_{tag}: "
                f"min={cmin:.6f}, "
                f"max={cmax:.6f}, "
                f"required range=[0,{h:g}]"
            )

            if (
                cmin
                < -tolerance
            ):

                failures.append(
                    f"C_{tag} < 0"
                )

            if (
                cmax
                > (
                    h
                    + tolerance
                )
            ):

                failures.append(
                    f"C_{tag} > {h:g}"
                )

    # --------------------------------------------------------
    # Recruitment fraction
    # --------------------------------------------------------

    for h in H_VALUES:

        tag = label_for_h(
            h
        )

        rf = ds[
            f"recruitment_fraction_{tag}_pct"
        ]

        finite = np.isfinite(
            rf.values
        )

        if finite.any():

            rfmin = float(
                np.nanmin(
                    rf.values
                )
            )

            rfmax = float(
                np.nanmax(
                    rf.values
                )
            )

            if (
                rfmin
                < -tolerance
                or rfmax
                > (
                    100.0
                    + tolerance
                )
            ):

                failures.append(
                    f"recruitment fraction "
                    f"outside [0,100] for h={h:g}"
                )

    if failures:

        raise RuntimeError(
            "Scientific QA failed:\n  "
            + "\n  ".join(
                failures
            )
        )


# ============================================================
# AREA-WEIGHTED SUMMARIES
# ============================================================

def weighted_quantile(
    values,
    weights,
    quantile=0.5,
):
    """
    Weighted quantile from computed NumPy arrays.
    """

    values = np.asarray(
        values
    ).ravel()

    weights = np.asarray(
        weights
    ).ravel()

    good = (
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
        good
    ]

    weights = weights[
        good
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

    cutoff = (
        float(
            quantile
        )
        * cumulative[-1]
    )

    idx = np.searchsorted(
        cumulative,
        cutoff,
        side="left",
    )

    idx = min(
        idx,
        values.size - 1,
    )

    return float(
        values[
            idx
        ]
    )


def print_scientific_summary(
    ds,
):
    """
    Print land-only scientific summaries.

    If areacella is available:
        weighted median uses fractional land area

            areacella * sftlf / 100

    Otherwise:
        unweighted median is reported.
    """

    print()
    print(
        "  Land-only scientific summary:"
    )

    variables = [
        "B0",
        "p_exceed",
        "R_0p5",
        "R_1",
        "R_2",
        "C_0p5",
        "C_1",
        "C_2",
        "RP_1",
        "recruitment_fraction_1_pct",
        "tas_std",
        "tas_skewness",
        "p95_minus_p50",
    ]

    if "land_area" in ds:

        weights = (
            ds[
                "land_area"
            ]
            .where(
                ds[
                    "land_mask"
                ]
                == 1
            )
            .values
        )

        weighted = True

    else:

        weights = None
        weighted = False

    for var in variables:

        if var not in ds:
            continue

        values = (
            ds[
                var
            ].values
        )

        finite = np.isfinite(
            values
        )

        if not finite.any():
            continue

        vmin = float(
            np.nanmin(
                values
            )
        )

        vmax = float(
            np.nanmax(
                values
            )
        )

        if weighted:

            median = weighted_quantile(
                values=values,
                weights=weights,
                quantile=0.5,
            )

            median_label = (
                "area-wtd median"
            )

        else:

            median = float(
                np.nanmedian(
                    values
                )
            )

            median_label = (
                "median"
            )

        print(
            f"    {var:30s} "
            f"min={vmin:10.3f} "
            f"{median_label}={median:10.3f} "
            f"max={vmax:10.3f}"
        )


# ============================================================
# OUTPUT ENCODING
# ============================================================

def build_netcdf_encoding(
    ds,
):
    """
    Build compressed NetCDF encoding.

    Keep closure diagnostics in float64.
    Store most scientific fields as float32.
    """

    encoding = {}

    error_variables = {
        f"closure_error_"
        f"{label_for_h(h)}"
        for h in H_VALUES
    }

    error_variables |= {
        f"RP_product_error_"
        f"{label_for_h(h)}"
        for h in H_VALUES
    }

    for name in ds.data_vars:

        dtype = (
            ds[
                name
            ].dtype
        )

        if np.issubdtype(
            dtype,
            np.floating,
        ):

            output_dtype = (
                "float64"
                if name
                in error_variables
                else "float32"
            )

            encoding[
                name
            ] = {
                "zlib":
                    True,

                "complevel":
                    4,

                "dtype":
                    output_dtype,
            }

        elif np.issubdtype(
            dtype,
            np.integer,
        ):

            encoding[
                name
            ] = {
                "zlib":
                    True,

                "complevel":
                    4,
            }

    return encoding


# ============================================================
# PROCESS ONE MODEL
# ============================================================

def process_model(
    row,
    overwrite=False,
):
    """
    Process one CMIP6 model.
    """

    source = row[
        "source_id"
    ]

    member = row[
        "member_id"
    ]

    grid = row[
        "grid_label"
    ]

    filename = (
        f"{safe_name(source)}_"
        f"{safe_name(member)}_"
        f"{safe_name(grid)}_"
        "historical_diagnostics.nc"
    )

    outfile = (
        OUTDIR
        / filename
    )

    if (
        outfile.exists()
        and not overwrite
    ):

        print()
        print(
            f"{source}: output exists; skipping."
        )

        print(
            f"  {outfile}"
        )

        return

    print()
    print(
        "=" * 72
    )

    print(
        f"MODEL  : {source}"
    )

    print(
        f"MEMBER : {member}"
    )

    print(
        f"GRID   : {grid}"
    )

    print(
        "=" * 72
    )

    ds = None
    land_ds = None
    area_ds = None

    try:

        # ====================================================
        # DAILY HISTORICAL TAS
        # ====================================================

        print(
            "  Opening historical tas ..."
        )

        ds = open_cmip_zarr(
            row[
                "historical_zstore"
            ]
        )

        if VARIABLE not in ds:

            raise KeyError(
                f"{VARIABLE!r} not available "
                f"for {source}."
            )

        tas = ds[
            VARIABLE
        ]

        tas = tas.sel(
            time=slice(
                START_DATE,
                END_DATE,
            )
        )

        if (
            tas.sizes.get(
                "time",
                0,
            )
            == 0
        ):

            raise RuntimeError(
                f"{source}: no tas values in "
                f"{START_DATE}--{END_DATE}."
            )

        original_units = (
            tas.attrs.get(
                "units",
                "unknown",
            )
        )

        tas = to_celsius(
            tas
        )

        print(
            "  Time:",
            tas[
                "time"
            ].values[0],
            "->",
            tas[
                "time"
            ].values[-1],
        )

        print(
            "  Dimensions:",
            dict(
                tas.sizes
            ),
        )

        print(
            "  Units:",
            original_units,
            "->",
            tas.attrs.get(
                "units",
                original_units,
            ),
        )

        # ====================================================
        # STATIC FIELDS
        # ====================================================

        (
            sftlf,
            areacella,
            land_ds,
            area_ds,
        ) = load_land_fields(
            row=row,
            tas=tas,
        )

        print(
            "  Loading static land fields ..."
        )

        with ProgressBar():

            sftlf = (
                sftlf.compute()
            )

            if areacella is not None:

                areacella = (
                    areacella.compute()
                )

        land_mask = (
            sftlf
            >= LAND_THRESHOLD_PERCENT
        )

        land_cells = int(
            land_mask
            .sum()
            .item()
        )

        total_cells = int(
            land_mask.size
        )

        print(
            f"  Land cells >= "
            f"{LAND_THRESHOLD_PERCENT:g}%: "
            f"{land_cells:,} / "
            f"{total_cells:,}"
        )

        if land_cells == 0:

            raise RuntimeError(
                f"{source}: land mask contains "
                "zero valid land cells."
            )

        # ====================================================
        # WARM-SEASON DEFINITION
        # ====================================================

        tas_land = tas.where(
            land_mask
        )

        warm_start = calculate_local_warm_season(
            tas_land
        )

        # ====================================================
        # DIAGNOSTICS
        # ====================================================

        diagnostics = historical_diagnostics(
            tas=tas,
            warm_start=warm_start,
            sftlf=sftlf,
            areacella=areacella,
        )

        diagnostics = add_variable_attributes(
            diagnostics
        )

        # ====================================================
        # PRESERVE USEFUL NATIVE COORDINATES
        # ====================================================

        for coord in ds.coords:

            if (
                coord == "time"
                or coord
                in diagnostics.coords
            ):

                continue

            coord_dims = set(
                ds[
                    coord
                ].dims
            )

            output_dims = set(
                diagnostics.dims
            )

            if coord_dims.issubset(
                output_dims
            ):

                diagnostics = (
                    diagnostics
                    .assign_coords(
                        {
                            coord:
                                ds[
                                    coord
                                ]
                        }
                    )
                )

        # ====================================================
        # GLOBAL METADATA
        # ====================================================

        calendar = (
            tas[
                "time"
            ]
            .encoding
            .get(
                "calendar",
                None,
            )
        )

        if calendar is None:

            first_time = (
                tas[
                    "time"
                ].values[0]
            )

            calendar = getattr(
                first_time,
                "calendar",
                "standard/unknown",
            )

        diagnostics.attrs.update(
            {
                "title":
                    "Historical CMIP6 sub-threshold "
                    "temperature diagnostics",

                "project_title":
                    "Sub-threshold temperature structure "
                    "explains climate-model spread in "
                    "future extreme-heat burden",

                "source_id":
                    str(
                        source
                    ),

                "institution_id":
                    str(
                        row.get(
                            "institution_id",
                            "unknown",
                        )
                    ),

                "member_id":
                    str(
                        member
                    ),

                "grid_label":
                    str(
                        grid
                    ),

                "experiment_id":
                    "historical",

                "historical_period":
                    f"{START_DATE}/{END_DATE}",

                "temperature_variable":
                    VARIABLE,

                "temperature_input_units":
                    str(
                        original_units
                    ),

                "calendar":
                    str(
                        calendar
                    ),

                "threshold_definition":
                    "empirical historical local "
                    "warm-season P95 using linear "
                    "sample-quantile interpolation",

                "season_definition":
                    "climatologically warmest consecutive "
                    "three months independently at each "
                    "model-native land grid cell",

                "burden_normalization_days":
                    SEASON_DAYS,

                "land_mask_definition":
                    f"sftlf >= "
                    f"{LAND_THRESHOLD_PERCENT:g}%",

                "area_weight_definition":
                    "areacella * sftlf / 100 "
                    "when areacella is available",

                "minimum_valid_fraction":
                    MIN_VALID_FRACTION,

                "processing_note":
                    "All temperature-distribution "
                    "diagnostics calculated on the "
                    "native model grid before any "
                    "regridding.",
            }
        )

        # ====================================================
        # COMPUTE EVERYTHING TOGETHER
        # ====================================================

        print(
            "  Computing diagnostics ..."
        )

        with ProgressBar():

            diagnostics = (
                diagnostics.compute()
            )

        # ====================================================
        # QA
        # ====================================================

        run_numerical_qa(
            diagnostics
        )

        run_scientific_qa(
            diagnostics
        )

        print_scientific_summary(
            diagnostics
        )

        # ====================================================
        # WRITE OUTPUT
        # ====================================================

        encoding = build_netcdf_encoding(
            diagnostics
        )

        print()
        print(
            "  Writing:"
        )

        print(
            f"    {outfile}"
        )

        diagnostics.to_netcdf(
            outfile,
            encoding=encoding,
        )

        print(
            "  Done."
        )

    finally:

        # ====================================================
        # CLEAN RESOURCE HANDLING
        # ====================================================

        if ds is not None:

            try:
                ds.close()
            except Exception:
                pass

        if land_ds is not None:

            try:
                land_ds.close()
            except Exception:
                pass

        if area_ds is not None:

            try:
                area_ds.close()
            except Exception:
                pass

        gc.collect()


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Calculate historical CMIP6 "
            "sub-threshold temperature diagnostics."
        )
    )

    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help=(
            "CMIP6 inventory CSV."
        ),
    )

    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Process one source_id, e.g. "
            "--model ACCESS-CM2"
        ),
    )

    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help=(
            "Process row N of manifest. "
            "Useful for SLURM arrays."
        ),
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "Process every model "
            "sequentially."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Overwrite existing diagnostic files."
        ),
    )

    args = parser.parse_args()

    # ========================================================
    # READ MANIFEST
    # ========================================================

    manifest = pd.read_csv(
        args.manifest
    )

    if manifest.empty:

        raise RuntimeError(
            "Manifest is empty."
        )

    required = {
        "source_id",
        "member_id",
        "grid_label",
        "historical_zstore",
        "sftlf_zstore",
        "areacella_zstore",
    }

    missing = (
        required
        - set(
            manifest.columns
        )
    )

    if missing:

        raise RuntimeError(
            "Manifest does not contain "
            "the required static-field columns. "
            "Rerun 00_build_cmip6_inventory.py. "
            f"Missing: {sorted(missing)}"
        )

    # ========================================================
    # SELECT MODELS
    # ========================================================

    if args.model is not None:

        selected = manifest[
            manifest[
                "source_id"
            ]
            == args.model
        ]

        if selected.empty:

            available = ", ".join(
                sorted(
                    manifest[
                        "source_id"
                    ].unique()
                )
            )

            raise ValueError(
                f"Model {args.model!r} "
                "not found.\n\n"
                f"Available models:\n"
                f"{available}"
            )

    elif args.index is not None:

        if (
            args.index < 0
            or args.index
            >= len(
                manifest
            )
        ):

            raise IndexError(
                "--index must be between "
                f"0 and {len(manifest)-1}."
            )

        selected = (
            manifest.iloc[
                [
                    args.index
                ]
            ]
        )

    elif args.all:

        selected = (
            manifest.copy()
        )

    else:

        # Safe default:
        # process only first model.
        selected = (
            manifest.iloc[
                [0]
            ]
        )

        print(
            "No model specified. "
            "Testing first manifest "
            "entry only."
        )

    print()
    print(
        f"Models selected: "
        f"{len(selected)}"
    )

    # ========================================================
    # PROCESS MODELS
    # ========================================================

    failures = []

    for _, row in selected.iterrows():

        try:

            process_model(
                row=row,
                overwrite=args.overwrite,
            )

        except Exception as exc:

            source = (
                row[
                    "source_id"
                ]
            )

            print()
            print(
                "!" * 72
            )

            print(
                f"FAILED: {source}"
            )

            print(
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            print(
                "!" * 72
            )

            failures.append(
                {
                    "source_id":
                        source,

                    "error_type":
                        type(
                            exc
                        ).__name__,

                    "error":
                        str(
                            exc
                        ),
                }
            )

    # ========================================================
    # FAILURE LOG
    # ========================================================

    failure_file = (
        OUTDIR
        / "failed_models.csv"
    )

    if failures:

        pd.DataFrame(
            failures
        ).to_csv(
            failure_file,
            index=False,
        )

        print()
        print(
            "Failures written to:"
        )

        print(
            f"  {failure_file}"
        )

    else:

        # Remove stale failure file from earlier runs.
        if failure_file.exists():

            try:
                failure_file.unlink()
            except OSError:
                pass

    print()
    print(
        "Finished."
    )


if __name__ == "__main__":
    main()
