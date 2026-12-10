#!/usr/bin/env python3
"""
08b_plot_figure6_crossed_counterfactual.py
MAIN FIGURE 6
=============
Historical structure versus warming as sources of model divergence.
LOCAL ONLY.
PANELS
------
a. Historical-distribution contribution to crossed shift-response variance.
b. Mean-warming contribution.
c. Distribution x warming interaction.
d. Global-land crossed 22 x 22 shift-response matrix.
e. Regional variance partition.
f. Exact shift-driven response I+X versus actual future DeltaB.
g. Covariance decomposition of actual simulated future DeltaB variance;
   its residual includes any crossed-diagonal reconstruction mismatch.
The four-component panel is unchanged by the additional five-term residual
diagnostic saved to Fig6g_residual_split_QA.csv.
USAGE
-----
    python 08b_plot_figure6_crossed_counterfactual.py
"""
from __future__ import annotations
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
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
ENSEMBLE_DIR = Path(
    "diagnostics/ensemble"
)
CROSSED_DIR = Path(
    "diagnostics/crossed_counterfactual"
)
FIGURE_DIR = Path(
    "figures/main"
)
FIGURE_DIR.mkdir(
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
OUTPUT_PNG = (
    FIGURE_DIR
    / "Fig6_crossed_sources.png"
)
OUTPUT_PDF = (
    FIGURE_DIR
    / "Fig6_crossed_sources.pdf"
)
OUTPUT_VARIANCE = (
    ENSEMBLE_DIR
    / "Fig6_crossed_variance_partition.nc"
)
OUTPUT_MATRIX = (
    ENSEMBLE_DIR
    / "Fig6_crossed_global_matrix.csv"
)
OUTPUT_ORDER = (
    ENSEMBLE_DIR
    / "Fig6_crossed_model_order.csv"
)
OUTPUT_REGIONAL = (
    ENSEMBLE_DIR
    / "Fig6_crossed_regional_partition.csv"
)
OUTPUT_SHIFT_ACTUAL = (
    ENSEMBLE_DIR
    / "Fig6_shift_vs_actual.csv"
)
OUTPUT_QA = (
    ENSEMBLE_DIR
    / "Fig6_crossed_QA.csv"
)
OUTPUT_ACTUAL_COVARIANCE = (
    ENSEMBLE_DIR
    / "Fig6g_actual_future_covariance.csv"
)
OUTPUT_RESIDUAL_SPLIT = (
    ENSEMBLE_DIR
    / "Fig6g_residual_split_QA.csv"
)
# ============================================================
# CONFIGURATION
# ============================================================
PNG_DPI = 600
FIGURE_WIDTH = 9.40
FIGURE_HEIGHT = 13.75
COMPLETE_ENSEMBLE_ONLY = True
HISTORICAL_COLOR = "#D55E00"
WARMING_COLOR = "#0072B2"
INTERACTION_COLOR = "#7E57C2"
RESIDUAL_COLOR = "#666666"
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
                5.8,
            "ytick.labelsize":
                5.8,
            "legend.fontsize":
                5.4,
            "axes.linewidth":
                0.60,
            "lines.linewidth":
                1.0,
            "patch.linewidth":
                0.5,
            "xtick.major.width":
                0.52,
            "ytick.major.width":
                0.52,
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
    x=-0.16,
    y=1.045,
):
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )
# ============================================================
# HELPERS
# ============================================================
def build_edges(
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
    return np.concatenate(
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
        float(
            value
        ),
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
# MAP
# ============================================================
def plot_map(
    ax,
    field,
    lat_edges,
    lon_edges,
):
    ax.add_feature(
        cfeature.LAND,
        facecolor="0.88",
        edgecolor="none",
        zorder=0,
    )
    cmap = mpl.colormaps[
        "YlGnBu"
    ].copy()
    cmap.set_bad(
        (
            1.0,
            1.0,
            1.0,
            0.0,
        )
    )
    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        np.ma.masked_invalid(
            field
        ),
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=0.0,
        vmax=100.0,
        shading="flat",
        rasterized=True,
        zorder=1,
    )
    ax.coastlines(
        resolution="110m",
        linewidth=0.38,
        color="0.15",
        zorder=3,
    )
    ax.set_global()
    ax.set_anchor(
        "S"
    )
    return mesh
def add_global_annotation(
    ax,
    value,
):
    ax.text(
        0.035,
        0.065,
        f"Global: {value:.1f}%",
        transform=ax.transAxes,
        fontsize=6.0,
        fontweight="bold",
        ha="left",
        va="bottom",
        bbox={
            "facecolor":
                "white",
            "edgecolor":
                "none",
            "alpha":
                0.82,
            "pad":
                1.5,
        },
        zorder=10,
    )
# ============================================================
# LOAD INPUTS
# ============================================================
def load_inputs():
    if not RESPONSE_FILE.exists():
        raise RuntimeError(
            "Missing crossed-response file:\n"
            f"  {RESPONSE_FILE}"
        )
    if not COMMON_FILE.exists():
        raise RuntimeError(
            f"Missing:\n"
            f"  {COMMON_FILE}"
        )
    response = xr.open_dataset(
        RESPONSE_FILE
    )
    common = xr.open_dataset(
        COMMON_FILE
    )
    required = [
        "delta_mu",
        "delta_B",
        "intensification",
        "recruitment",
        "distribution_residual",
    ]
    missing = [
        variable
        for variable in required
        if variable not in common
    ]
    if missing:
        raise KeyError(
            f"Missing variables: {missing}"
        )
    models_response = [
        str(
            value
        )
        for value in response[
            "model"
        ].values
    ]
    models_common = [
        str(
            value
        )
        for value in common[
            "model"
        ].values
    ]
    if set(
        models_response
    ) != set(
        models_common
    ):
        raise RuntimeError(
            "Crossed-response and Figure 4 common-grid model ensembles differ."
        )
    models = models_common
    response = response.sel(
        model=models
    )
    if not np.array_equal(
        np.asarray(
            response[
                "lat"
            ].values,
            dtype=float,
        ),
        np.asarray(
            common[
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
            response[
                "lon"
            ].values,
            dtype=float,
        ),
        np.asarray(
            common[
                "lon"
            ].values,
            dtype=float,
        ),
    ):
        raise RuntimeError(
            "Longitude grids differ."
        )
    return (
        response,
        common,
        models,
    )
# ============================================================
# CROSSED EXPERIMENT
# ============================================================
def run_crossed_experiment(
    response_ds,
    common_ds,
    models,
):
    response = np.asarray(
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
    if response.shape[
        0
    ] != n_models:
        raise RuntimeError(
            "Model dimension mismatch."
        )
    # ========================================================
    # LAND WEIGHTS
    # ========================================================
    # Manuscript SM6: globally and regionally aggregated sums of squares and
    # covariance numerators/denominators are weighted by COSINE LATITUDE.
    # Land fraction is applied upstream to the native model aggregation.
    latitude = np.asarray(common_ds["lat"].values, dtype=float)
    common_land_weight = np.repeat(
        np.cos(np.deg2rad(latitude))[:, None], nlon, axis=1
    )
    if "contributing_land_weight" in common_ds:
        model_land_weight = np.asarray(
            common_ds["contributing_land_weight"].values, dtype=float
        )
    else:
        model_land_weight = np.broadcast_to(
            common_land_weight[None, :, :], (n_models, nlat, nlon)
        ).copy()
    # ========================================================
    # STORAGE
    # ========================================================
    shape = (
        nlat,
        nlon,
    )
    ss_historical = np.full(
        shape,
        np.nan,
    )
    ss_warming = np.full(
        shape,
        np.nan,
    )
    ss_interaction = np.full(
        shape,
        np.nan,
    )
    ss_total = np.full(
        shape,
        np.nan,
    )
    n_models_cell = np.zeros(
        shape,
        dtype=np.int16,
    )
    matrix_numerator = np.zeros(
        (
            n_models,
            n_models,
        ),
        dtype=float,
    )
    matrix_denominator = np.zeros(
        (
            n_models,
            n_models,
        ),
        dtype=float,
    )
    # ========================================================
    # GRID LOOP
    # ========================================================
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
            curves_here = response[
                :,
                :,
                ilat,
                ilon
            ]
            valid_curve = np.all(
                np.isfinite(
                    curves_here
                ),
                axis=1,
            )
            valid = (
                np.isfinite(
                    warming_here
                )
                &
                valid_curve
            )
            if COMPLETE_ENSEMBLE_ONLY:
                if valid.sum() != n_models:
                    continue
            indices = np.where(
                valid
            )[0]
            m = len(
                indices
            )
            if m < 2:
                continue
            warming_local = warming_here[
                indices
            ]
            curves_local = curves_here[
                indices
            ]
            S = np.full(
                (
                    m,
                    m,
                ),
                np.nan,
                dtype=float,
            )
            for local_i in range(
                m
            ):
                S[
                    local_i
                ] = np.interp(
                    warming_local,
                    shifts,
                    curves_local[
                        local_i
                    ],
                )
            grand = float(
                np.mean(
                    S
                )
            )
            row_mean = np.mean(
                S,
                axis=1,
            )
            col_mean = np.mean(
                S,
                axis=0,
            )
            H = (
                row_mean
                -
                grand
            )
            W = (
                col_mean
                -
                grand
            )
            interaction = (
                S
                -
                row_mean[
                    :,
                    None
                ]
                -
                col_mean[
                    None,
                    :
                ]
                +
                grand
            )
            ss_h = (
                m
                *
                np.sum(
                    H
                    ** 2
                )
            )
            ss_w = (
                m
                *
                np.sum(
                    W
                    ** 2
                )
            )
            ss_hw = np.sum(
                interaction
                ** 2
            )
            ss_t = np.sum(
                (
                    S
                    -
                    grand
                )
                ** 2
            )
            if (
                not np.isfinite(
                    ss_t
                )
                or
                ss_t <= 1.0e-12
            ):
                continue
            ss_historical[
                ilat,
                ilon
            ] = ss_h
            ss_warming[
                ilat,
                ilon
            ] = ss_w
            ss_interaction[
                ilat,
                ilon
            ] = ss_hw
            ss_total[
                ilat,
                ilon
            ] = ss_t
            n_models_cell[
                ilat,
                ilon
            ] = m
            weight = common_land_weight[
                ilat,
                ilon
            ]
            if (
                np.isfinite(
                    weight
                )
                and
                weight > 0
            ):
                for local_i, global_i in enumerate(
                    indices
                ):
                    for local_j, global_j in enumerate(
                        indices
                    ):
                        matrix_numerator[
                            global_i,
                            global_j
                        ] += (
                            S[
                                local_i,
                                local_j
                            ]
                            *
                            weight
                        )
                        matrix_denominator[
                            global_i,
                            global_j
                        ] += weight
    # ========================================================
    # GLOBAL MATRIX
    # ========================================================
    global_matrix = np.full(
        (
            n_models,
            n_models,
        ),
        np.nan,
    )
    np.divide(
        matrix_numerator,
        matrix_denominator,
        out=global_matrix,
        where=(
            matrix_denominator > 0
        ),
    )
    historical_fraction = (
        100.0
        *
        ss_historical
        /
        ss_total
    )
    warming_fraction = (
        100.0
        *
        ss_warming
        /
        ss_total
    )
    interaction_fraction = (
        100.0
        *
        ss_interaction
        /
        ss_total
    )
    return {
        "ss_historical":
            ss_historical,
        "ss_warming":
            ss_warming,
        "ss_interaction":
            ss_interaction,
        "ss_total":
            ss_total,
        "historical_fraction":
            historical_fraction,
        "warming_fraction":
            warming_fraction,
        "interaction_fraction":
            interaction_fraction,
        "n_models_cell":
            n_models_cell,
        "global_matrix":
            global_matrix,
        "common_land_weight":
            common_land_weight,
        "model_land_weight":
            model_land_weight,
    }
# ============================================================
# GLOBAL PARTITION
# ============================================================
def global_partition(
    crossed,
):
    weight = crossed[
        "common_land_weight"
    ]
    valid = (
        np.isfinite(
            crossed[
                "ss_total"
            ]
        )
        &
        np.isfinite(
            weight
        )
        &
        (
            weight > 0
        )
    )
    ss_h = np.sum(
        crossed[
            "ss_historical"
        ][
            valid
        ]
        *
        weight[
            valid
        ]
    )
    ss_w = np.sum(
        crossed[
            "ss_warming"
        ][
            valid
        ]
        *
        weight[
            valid
        ]
    )
    ss_hw = np.sum(
        crossed[
            "ss_interaction"
        ][
            valid
        ]
        *
        weight[
            valid
        ]
    )
    total = (
        ss_h
        +
        ss_w
        +
        ss_hw
    )
    return (
        100.0
        *
        ss_h
        /
        total,
        100.0
        *
        ss_w
        /
        total,
        100.0
        *
        ss_hw
        /
        total,
    )
# ============================================================
# REGIONAL PARTITION
# ============================================================
def regional_partition(
    crossed,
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
    weight = crossed[
        "common_land_weight"
    ]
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
            region_mask
            &
            np.isfinite(
                crossed[
                    "ss_total"
                ]
            )
            &
            np.isfinite(
                weight
            )
            &
            (
                weight > 0
            )
        )
        if not valid.any():
            continue
        ss_h = np.sum(
            crossed[
                "ss_historical"
            ][
                valid
            ]
            *
            weight[
                valid
            ]
        )
        ss_w = np.sum(
            crossed[
                "ss_warming"
            ][
                valid
            ]
            *
            weight[
                valid
            ]
        )
        ss_hw = np.sum(
            crossed[
                "ss_interaction"
            ][
                valid
            ]
            *
            weight[
                valid
            ]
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
    table = pd.DataFrame(
        records
    )
    table.to_csv(
        OUTPUT_REGIONAL,
        index=False,
    )
    return table
# ============================================================
# SHIFT-DRIVEN VS ACTUAL
# ============================================================
def model_shift_actual(
    common_ds,
    models,
    common_support,
):
    delta_b = np.asarray(
        common_ds[
            "delta_B"
        ].values,
        dtype=float,
    )
    intensification = np.asarray(
        common_ds[
            "intensification"
        ].values,
        dtype=float,
    )
    recruitment = np.asarray(
        common_ds[
            "recruitment"
        ].values,
        dtype=float,
    )
    residual = np.asarray(
        common_ds[
            "distribution_residual"
        ].values,
        dtype=float,
    )
    if "contributing_land_weight" in common_ds:
        weights_all = np.asarray(
            common_ds[
                "contributing_land_weight"
            ].values,
            dtype=float,
        )
    else:
        lat = np.asarray(
            common_ds[
                "lat"
            ].values,
            dtype=float,
        )
        weight2d = np.repeat(
            np.cos(
                np.deg2rad(
                    lat
                )
            )[
                :,
                None
            ],
            delta_b.shape[
                2
            ],
            axis=1,
        )
        weights_all = np.repeat(
            weight2d[
                None,
                :,
                :
            ],
            len(
                models
            ),
            axis=0,
        )
    records = []
    for model_index, source in enumerate(
        models
    ):
        shift_driven = (
            intensification[
                model_index
            ]
            +
            recruitment[
                model_index
            ]
        )
        actual = delta_b[
            model_index
        ]
        d = residual[
            model_index
        ]
        valid = (
            common_support
            &
            np.isfinite(
                shift_driven
            )
            &
            np.isfinite(
                actual
            )
            &
            np.isfinite(
                d
            )
            &
            np.isfinite(
                weights_all[
                    model_index
                ]
            )
            &
            (
                weights_all[
                    model_index
                ]
                >
                0
            )
        )
        weight = np.where(
            valid,
            weights_all[
                model_index
            ],
            np.nan,
        )
        shift_mean = weighted_mean(
            shift_driven,
            weight,
        )
        actual_mean = weighted_mean(
            actual,
            weight,
        )
        d_mean = weighted_mean(
            d,
            weight,
        )
        records.append(
            {
                "source_id":
                    source,
                "shift_driven_I_plus_X":
                    shift_mean,
                "actual_delta_B":
                    actual_mean,
                "distribution_residual_D":
                    d_mean,
                "closure":
                    actual_mean
                    -
                    shift_mean
                    -
                    d_mean,
            }
        )
    table = pd.DataFrame(
        records
    )
    table.to_csv(
        OUTPUT_SHIFT_ACTUAL,
        index=False,
    )
    return table
# ============================================================
# MODEL ORDER
# ============================================================
def model_order(
    common_ds,
    models,
    support,
    common_weight,
):
    delta_mu = np.asarray(
        common_ds[
            "delta_mu"
        ].values,
        dtype=float,
    )
    rows = []
    for index, source in enumerate(
        models
    ):
        valid = (
            support
            &
            np.isfinite(
                delta_mu[
                    index
                ]
            )
            &
            np.isfinite(
                common_weight
            )
            &
            (
                common_weight > 0
            )
        )
        rows.append(
            {
                "source_id":
                    source,
                "global_land_delta_mu":
                    weighted_mean(
                        delta_mu[
                            index
                        ],
                        np.where(
                            valid,
                            common_weight,
                            np.nan,
                        ),
                    ),
            }
        )
    table = (
        pd.DataFrame(
            rows
        )
        .sort_values(
            "global_land_delta_mu"
        )
        .reset_index(
            drop=True
        )
    )
    table[
        "rank"
    ] = np.arange(
        1,
        len(
            table
        )
        +
        1
    )
    table.to_csv(
        OUTPUT_ORDER,
        index=False,
    )
    lookup = {
        source:
            index
        for index, source in enumerate(
            models
        )
    }
    return np.asarray(
        [
            lookup[
                source
            ]
            for source in table[
                "source_id"
            ]
        ],
        dtype=int,
    )
# ============================================================
# SAVE VARIANCE PRODUCT
# ============================================================
def save_variance_product(
    crossed,
    lat,
    lon,
):
    ds = xr.Dataset(
        {
            "historical_ss": (
                (
                    "lat",
                    "lon",
                ),
                crossed[
                    "ss_historical"
                ].astype(
                    np.float32
                ),
            ),
            "warming_ss": (
                (
                    "lat",
                    "lon",
                ),
                crossed[
                    "ss_warming"
                ].astype(
                    np.float32
                ),
            ),
            "interaction_ss": (
                (
                    "lat",
                    "lon",
                ),
                crossed[
                    "ss_interaction"
                ].astype(
                    np.float32
                ),
            ),
            "total_ss": (
                (
                    "lat",
                    "lon",
                ),
                crossed[
                    "ss_total"
                ].astype(
                    np.float32
                ),
            ),
            "historical_fraction": (
                (
                    "lat",
                    "lon",
                ),
                crossed[
                    "historical_fraction"
                ].astype(
                    np.float32
                ),
            ),
            "warming_fraction": (
                (
                    "lat",
                    "lon",
                ),
                crossed[
                    "warming_fraction"
                ].astype(
                    np.float32
                ),
            ),
            "interaction_fraction": (
                (
                    "lat",
                    "lon",
                ),
                crossed[
                    "interaction_fraction"
                ].astype(
                    np.float32
                ),
            ),
            "n_models": (
                (
                    "lat",
                    "lon",
                ),
                crossed[
                    "n_models_cell"
                ],
            ),
        },
        coords={
            "lat":
                lat,
            "lon":
                lon,
        },
    )
    ds.attrs.update(
        {
            "design":
                (
                    "Fully crossed historical-distribution x "
                    "projected-local-mean-warming experiment"
                ),
            "interpretation":
                (
                    "Variance fractions describe the shift-only "
                    "counterfactual response and exclude D."
                ),
            "balanced_complete_ensemble":
                str(
                    COMPLETE_ENSEMBLE_ONLY
                ),
        }
    )
    encoding = {
        variable: {
            "zlib":
                True,
            "complevel":
                4,
        }
        for variable in ds.data_vars
    }
    ds.to_netcdf(
        OUTPUT_VARIANCE,
        encoding=encoding,
    )
    ds.close()
# ============================================================
# ACTUAL FUTURE VARIANCE: DIAGONAL COVARIANCE PARTITION
# ============================================================
def actual_future_covariance_partition(response_ds, common_ds, models, crossed):
    """Allocate ACTUAL local intermodel DeltaB variance by covariance.

    Unlike the 22x22 ANOVA, this evaluates H_i, W_i, HW_ii along the
    22 original pairings, then closes against simulated DeltaB with
    D_star = DeltaB - S_ii. D_star is not necessarily native D.

    Regional fractions are ratios of area-weighted sums of local
    covariances and variances, NOT averages of local percentage maps.
    """
    curves = np.asarray(response_ds["shift_response"].values, dtype=float)
    shifts = np.asarray(response_ds["shift"].values, dtype=float)
    warming_fields = np.asarray(common_ds["delta_mu"].values, dtype=float)
    actual_fields = np.asarray(common_ds["delta_B"].values, dtype=float)
    native_shifts = (
        np.asarray(common_ds["intensification"].values, dtype=float)
        + np.asarray(common_ds["recruitment"].values, dtype=float)
    )
    stored_native_D = np.asarray(
        common_ds["distribution_residual"].values, dtype=float
    )
    land_weights = np.asarray(crossed["common_land_weight"], dtype=float)
    latitude = np.asarray(common_ds["lat"].values, dtype=float)
    n_models = len(models)
    nlat, nlon = land_weights.shape

    if curves.shape != (n_models, shifts.size, nlat, nlon):
        raise ValueError("Historical response curves have unexpected dimensions.")
    if actual_fields.shape != (n_models, nlat, nlon):
        raise ValueError("Actual delta_B has unexpected dimensions.")
    if warming_fields.shape != actual_fields.shape:
        raise ValueError("Projected warming and actual delta_B grids differ.")
    if not np.all(np.diff(shifts) > 0):
        raise ValueError("Shift-response interpolation grid must be ascending.")

    # Each local covariance is taken ACROSS the original n_models.
    component_cov = np.full((4, nlat, nlon), np.nan, dtype=float)
    # Covariances of D_native and E_reconstruction with actual future DeltaB.
    split_cov = np.full((2, nlat, nlon), np.nan, dtype=float)
    future_variance = np.full((nlat, nlon), np.nan, dtype=float)
    gap_mae = np.full((nlat, nlon), np.nan, dtype=float)
    gap_bias = np.full((nlat, nlon), np.nan, dtype=float)
    max_cell_closure = 0.0
    max_residual_split_closure = 0.0
    max_stored_D_difference = 0.0

    for ilat in range(nlat):
        for ilon in range(nlon):
            if not np.isfinite(crossed["ss_total"][ilat, ilon]):
                continue
            if not np.isfinite(land_weights[ilat, ilon]) or land_weights[ilat, ilon] <= 0:
                continue
            w = warming_fields[:, ilat, ilon]
            hist_curves = curves[:, :, ilat, ilon]
            y = actual_fields[:, ilat, ilon]
            if not (np.isfinite(w).all() and np.isfinite(hist_curves).all()
                    and np.isfinite(y).all()):
                continue

            # Identical interpolation as run_crossed_experiment().
            S = np.stack([
                np.interp(w, shifts, hist_curves[i])
                for i in range(n_models)
            ])
            grand = S.mean()
            H = S.mean(axis=1) - grand
            W = S.mean(axis=0) - grand
            S_diagonal = np.diag(S)
            HW = S_diagonal - grand - H - W
            D_star = y - S_diagonal

            components = np.stack((W, H, HW, D_star), axis=0)
            if not np.allclose(
                grand + components.sum(axis=0), y, atol=1e-9, rtol=1e-9
            ):
                raise AssertionError("Diagonal plus residual fails exact reconstruction.")

            y_anom = y - y.mean()
            var_y = np.mean(y_anom ** 2)
            if var_y <= 1e-12:
                continue
            cov = np.mean(
                (components - components.mean(axis=1, keepdims=True))
                * y_anom[None, :], axis=1
            )
            max_cell_closure = max(max_cell_closure, abs(cov.sum() - var_y))
            component_cov[:, ilat, ilon] = cov
            future_variance[ilat, ilon] = var_y

            # Native D = actual DeltaB - (I+X); the difference between
            # native D and D_star is (native I+X) - crossed S_diagonal.
            native = native_shifts[:, ilat, ilon]
            if np.isfinite(native).all():
                gap = native - S_diagonal
                gap_mae[ilat, ilon] = np.mean(np.abs(gap))
                gap_bias[ilat, ilon] = np.mean(gap)
                D_native = y - native
                # Exact identity: D_star = D_native + E_reconstruction.
                if not np.allclose(D_native + gap, D_star, atol=1e-9, rtol=1e-9):
                    raise AssertionError("Native residual split fails exact reconstruction.")
                split_components = np.stack((D_native, gap), axis=0)
                split = np.mean(
                    (split_components - split_components.mean(axis=1, keepdims=True))
                    * y_anom[None, :], axis=1
                )
                split_cov[:, ilat, ilon] = split
                max_residual_split_closure = max(
                    max_residual_split_closure, abs(split.sum() - cov[3])
                )
                observed_D = stored_native_D[:, ilat, ilon]
                if np.isfinite(observed_D).all():
                    max_stored_D_difference = max(
                        max_stored_D_difference,
                        float(np.max(np.abs(D_native - observed_D)))
                    )

    labels = [
        "projected_warming_pct",
        "historical_distribution_pct",
        "interaction_pct",
        "reconstruction_residual_pct",
    ]
    masks = [("Global land", np.ones(nlat, dtype=bool))]
    for region in REGIONS:
        masks.append((
            region["name"],
            (latitude >= region["lower"]) & (latitude < region["upper"]),
        ))

    rows = []
    split_rows = []
    for name, lat_mask in masks:
        valid = (
            lat_mask[:, None]
            & np.isfinite(future_variance)
            & np.isfinite(land_weights)
            & (land_weights > 0)
        )
        row = {"region": name, "n_cells": int(valid.sum())}
        if valid.any():
            denominator = np.sum(future_variance[valid] * land_weights[valid])
            shares = 100.0 * np.array([
                np.sum(component_cov[k, valid] * land_weights[valid]) / denominator
                for k in range(4)
            ])
            if not np.isclose(shares.sum(), 100.0, atol=1e-7):
                raise AssertionError(f"Covariance percentages do not close: {name}.")
            row.update(dict(zip(labels, map(float, shares))))
            row["sum_pct"] = float(shares.sum())
        else:
            row.update({label: np.nan for label in labels})
            row["sum_pct"] = np.nan
        rows.append(row)

        # The five-term diagnostic is ALWAYS computed on one common support.
        # Consequently, D_native and E can be compared directly with the
        # four-term reconstruction residual on precisely those same cells.
        split_valid = valid & np.isfinite(split_cov).all(axis=0)
        split_row = {"region": name, "n_cells": int(split_valid.sum())}
        split_labels = [
            "projected_warming_pct",
            "historical_distribution_pct",
            "interaction_pct",
            "native_distribution_change_pct",
            "crossed_reconstruction_error_pct",
        ]
        if split_valid.any():
            split_denom = np.sum(
                future_variance[split_valid] * land_weights[split_valid]
            )
            split_numerators = np.array([
                np.sum(component_cov[k, split_valid] * land_weights[split_valid])
                for k in range(3)
            ] + [
                np.sum(split_cov[k, split_valid] * land_weights[split_valid])
                for k in range(2)
            ])
            five_shares = 100.0 * split_numerators / split_denom
            D_star_share = 100.0 * np.sum(
                component_cov[3, split_valid] * land_weights[split_valid]
            ) / split_denom
            if not np.isclose(five_shares.sum(), 100.0, atol=1e-7):
                raise AssertionError(f"Five-term shares do not close: {name}.")
            if not np.isclose(five_shares[3:].sum(), D_star_share, atol=1e-7):
                raise AssertionError(f"Residual contribution fails split: {name}.")
            split_row.update(dict(zip(split_labels, map(float, five_shares))))
            split_row["reconstruction_residual_on_same_support_pct"] = float(
                D_star_share
            )
            split_row["sum_five_pct"] = float(five_shares.sum())
        else:
            split_row.update({label: np.nan for label in split_labels})
            split_row["reconstruction_residual_on_same_support_pct"] = np.nan
            split_row["sum_five_pct"] = np.nan
        split_rows.append(split_row)

    diagnostics = {
        "actual_covariance_valid_cells": int(np.isfinite(future_variance).sum()),
        "actual_covariance_max_local_closure_degC_day_squared": max_cell_closure,
        "native_I_plus_X_minus_crossed_diagonal_weighted_MAE_degC_day":
            weighted_mean(gap_mae, land_weights),
        "native_I_plus_X_minus_crossed_diagonal_weighted_bias_degC_day":
            weighted_mean(gap_bias, land_weights),
        "residual_split_valid_cells": int(np.isfinite(split_cov[0]).sum()),
        "max_residual_split_covariance_closure_degC_day_squared":
            max_residual_split_closure,
        "max_native_D_vs_stored_D_difference_degC_day":
            max_stored_D_difference,
        "global_native_distribution_change_covariance_pct":
            split_rows[0]["native_distribution_change_pct"],
        "global_crossed_reconstruction_error_covariance_pct":
            split_rows[0]["crossed_reconstruction_error_pct"],
    }
    return pd.DataFrame(rows), diagnostics, pd.DataFrame(split_rows)


def plot_actual_covariance_panel(ax, covariance):
    """Signed bars: negative covariance contributions are allowed."""
    columns = [
        ("projected_warming_pct", "Projected warming", WARMING_COLOR),
        ("historical_distribution_pct", "Historical distribution", HISTORICAL_COLOR),
        ("interaction_pct", "Interaction", INTERACTION_COLOR),
        ("reconstruction_residual_pct", "Reconstruction residual", RESIDUAL_COLOR),
    ]
    ypos = np.arange(len(covariance))
    left_positive = np.zeros(len(covariance))
    left_negative = np.zeros(len(covariance))
    for key, label, color in columns:
        values = covariance[key].to_numpy(dtype=float)
        for i, value in enumerate(values):
            if not np.isfinite(value):
                continue
            left = left_positive[i] if value >= 0 else left_negative[i]
            ax.barh(i, value, left=left, height=0.65, color=color,
                    edgecolor="white", linewidth=0.45)
            if abs(value) >= 8:
                ax.text(left + value / 2, i, f"{value:.0f}", ha="center",
                        va="center", fontsize=5.8, color="white", fontweight="bold")
            if value >= 0:
                left_positive[i] += value
            else:
                left_negative[i] += value
    ax.axvline(0, color="0.3", linewidth=0.75)
    ax.set_yticks(ypos, covariance["region"])
    ax.invert_yaxis()
    ax.set_xlim(min(-4, 1.08 * left_negative.min()),
                max(104, 1.08 * left_positive.max()))
    ax.set_xlabel("Contribution to local intermodel variance (%)", labelpad=2)
    ax.set_title("Future simulations: covariance contributions",
                 loc="left", pad=3, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.85", linewidth=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return [Patch(facecolor=color, label=label) for _, label, color in columns]


# FIGURE
# ============================================================
def make_figure(
    crossed,
    common_ds,
    models,
    regional,
    shift_actual,
    order,
    actual_covariance,
):
    set_publication_style()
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
    lat_edges = build_edges(
        lat
    )
    lon_edges = build_edges(
        lon
    )
    (
        global_historical,
        global_warming,
        global_interaction,
    ) = global_partition(
        crossed
    )
    # ========================================================
    # LAYOUT
    #
    # row 0 : maps
    # row 1 : shared map colorbar
    # row 2 : spacer between map cbar and lower titles
    # row 3 : lower scientific panels
    # row 4 : spacer for lower x labels
    # row 5 : lower colorbars / legend
    # row 6 : spacer
    # row 7 : panel g, full width
    # row 8 : dedicated gap for panel g x-label
    # row 9 : panel g legend
    # ========================================================
    fig = plt.figure(
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        )
    )
    gs = fig.add_gridspec(
        nrows=10,
        ncols=3,
        height_ratios=[
            1.12,
            0.045,
            0.12,
            1.14,
            0.19,
            0.050,
            0.19,
            0.80,
            0.19,
            0.075,
        ],
        width_ratios=[
            1.0,
            1.0,
            1.0,
        ],
        left=0.055,
        right=0.985,
        bottom=0.060,
        top=0.975,
        hspace=0.02,
        wspace=0.20,
    )
    projection = ccrs.Robinson()
    # ========================================================
    # TOP MAPS
    # ========================================================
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
    cax_maps = fig.add_subplot(
        gs[
            1,
            :
        ]
    )
    # ========================================================
    # LOWER PANELS
    # ========================================================
    ax_d = fig.add_subplot(
        gs[
            3,
            0
        ]
    )
    ax_e = fig.add_subplot(
        gs[
            3,
            1
        ]
    )
    ax_f = fig.add_subplot(
        gs[
            3,
            2
        ]
    )
    # ========================================================
    # LOWER STRIPS
    # ========================================================
    cax_d = fig.add_subplot(
        gs[
            5,
            0
        ]
    )
    cax_e = fig.add_subplot(
        gs[
            5,
            1
        ]
    )
    cax_f = fig.add_subplot(
        gs[
            5,
            2
        ]
    )
    ax_g = fig.add_subplot(gs[7, :])
    cax_g = fig.add_subplot(gs[9, :])
    # ========================================================
    # A — HISTORICAL DISTRIBUTION
    # ========================================================
    mesh_a = plot_map(
        ax=ax_a,
        field=crossed[
            "historical_fraction"
        ],
        lat_edges=lat_edges,
        lon_edges=lon_edges,
    )
    ax_a.set_title(
        "Historical-distribution contribution",
        pad=4,
        fontweight="bold",
    )
    panel_label(
        ax_a,
        "a",
    )
    add_global_annotation(
        ax_a,
        global_historical,
    )
    # ========================================================
    # B — WARMING
    # ========================================================
    plot_map(
        ax=ax_b,
        field=crossed[
            "warming_fraction"
        ],
        lat_edges=lat_edges,
        lon_edges=lon_edges,
    )
    ax_b.set_title(
        "Mean-warming contribution",
        pad=4,
        fontweight="bold",
    )
    panel_label(
        ax_b,
        "b",
    )
    add_global_annotation(
        ax_b,
        global_warming,
    )
    # ========================================================
    # C — INTERACTION
    # ========================================================
    plot_map(
        ax=ax_c,
        field=crossed[
            "interaction_fraction"
        ],
        lat_edges=lat_edges,
        lon_edges=lon_edges,
    )
    ax_c.set_title(
        "Distribution × warming interaction",
        pad=4,
        fontweight="bold",
    )
    panel_label(
        ax_c,
        "c",
    )
    add_global_annotation(
        ax_c,
        global_interaction,
    )
    # ========================================================
    # SHARED MAP COLORBAR
    # ========================================================
    cb_maps = fig.colorbar(
        mesh_a,
        cax=cax_maps,
        orientation="horizontal",
    )
    cb_maps.set_ticks(
        [
            0,
            20,
            40,
            60,
            80,
            100,
        ]
    )
    cb_maps.set_label(
        "Crossed shift-response variance (%)",
        fontweight="bold",
        labelpad=2,
    )
    # ========================================================
    # D — CROSSED MATRIX
    # ========================================================
    matrix = crossed[
        "global_matrix"
    ][
        np.ix_(
            order,
            order,
        )
    ]
    finite_matrix = matrix[
        np.isfinite(
            matrix
        )
    ]
    matrix_vmax = nice_upper(
        np.nanpercentile(
            finite_matrix,
            98,
        ),
        minimum=10.0,
    )
    mesh_d = ax_d.imshow(
        matrix,
        origin="lower",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=matrix_vmax,
        aspect="auto",
        interpolation="nearest",
        rasterized=True,
    )
    n_models = len(
        models
    )
    ax_d.plot(
        [
            -0.5,
            n_models
            -
            0.5,
        ],
        [
            -0.5,
            n_models
            -
            0.5,
        ],
        color="black",
        linewidth=0.75,
        linestyle="--",
        alpha=0.85,
        zorder=3,
    )
    sparse_positions = sorted(
        set(
            [
                0,
                min(
                    4,
                    n_models
                    -
                    1
                ),
                min(
                    9,
                    n_models
                    -
                    1
                ),
                min(
                    14,
                    n_models
                    -
                    1
                ),
                min(
                    19,
                    n_models
                    -
                    1
                ),
                n_models
                -
                1,
            ]
        )
    )
    sparse_labels = [
        str(
            position
            +
            1
        )
        for position in sparse_positions
    ]
    ax_d.set_xticks(
        sparse_positions
    )
    ax_d.set_xticklabels(
        sparse_labels
    )
    ax_d.set_yticks(
        sparse_positions
    )
    ax_d.set_yticklabels(
        sparse_labels
    )
    ax_d.set_xlabel(
        r"Projected-warming model $j$ (rank)",
        fontweight="bold",
        labelpad=3,
    )
    ax_d.set_ylabel(
        r"Historical-distribution model $i$ (same rank order)",
        fontweight="bold",
    )
    ax_d.set_title(
        "Crossed shift-response matrix",
        loc="left",
        pad=4,
        fontweight="bold",
    )
    panel_label(
        ax_d,
        "d",
    )
    # ========================================================
    # E — REGIONAL PARTITION
    # ========================================================
    region_order = [
        region[
            "name"
        ]
        for region in REGIONS
    ]
    regional = (
        regional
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
            regional
        )
    )
    historical = regional[
        "historical_fraction_pct"
    ].to_numpy(
        dtype=float
    )
    warming = regional[
        "warming_fraction_pct"
    ].to_numpy(
        dtype=float
    )
    interaction = regional[
        "interaction_fraction_pct"
    ].to_numpy(
        dtype=float
    )
    ax_e.bar(
        x_region,
        historical,
        width=0.68,
        color=HISTORICAL_COLOR,
        edgecolor="none",
        label="Historical distribution",
        zorder=2,
    )
    ax_e.bar(
        x_region,
        warming,
        width=0.68,
        bottom=historical,
        color=WARMING_COLOR,
        edgecolor="none",
        label="Mean warming",
        zorder=2,
    )
    ax_e.bar(
        x_region,
        interaction,
        width=0.68,
        bottom=(
            historical
            +
            warming
        ),
        color=INTERACTION_COLOR,
        edgecolor="none",
        label="Interaction",
        zorder=2,
    )
    ax_e.set_ylim(
        0,
        100,
    )
    ax_e.set_xticks(
        x_region
    )
    ax_e.set_xticklabels(
        regional[
            "region"
        ],
        rotation=31,
        ha="right",
    )
    ax_e.set_ylabel(
        "Variance contribution (%)",
        fontweight="bold",
    )
    ax_e.set_xlabel(
        "Latitude band",
        fontweight="bold",
        labelpad=3,
    )
    ax_e.set_title(
        "Regional variance partition",
        loc="left",
        pad=4,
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
    # F — SHIFT-DRIVEN VS ACTUAL
    # ========================================================
    x = shift_actual[
        "shift_driven_I_plus_X"
    ].to_numpy(
        dtype=float
    )
    y = shift_actual[
        "actual_delta_B"
    ].to_numpy(
        dtype=float
    )
    d = shift_actual[
        "distribution_residual_D"
    ].to_numpy(
        dtype=float
    )
    valid = (
        np.isfinite(
            x
        )
        &
        np.isfinite(
            y
        )
        &
        np.isfinite(
            d
        )
    )
    x = x[
        valid
    ]
    y = y[
        valid
    ]
    d = d[
        valid
    ]
    combined = np.concatenate(
        [
            x,
            y,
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
    padding = max(
        1.0,
        0.06
        *
        (
            upper
            -
            lower
        ),
    )
    lower -= padding
    upper += padding
    d_abs = max(
        1.0,
        nice_upper(
            np.nanpercentile(
                np.abs(
                    d
                ),
                95,
            ),
            minimum=1.0,
        ),
    )
    d_norm = TwoSlopeNorm(
        vmin=-d_abs,
        vcenter=0.0,
        vmax=d_abs,
    )
    scatter = ax_f.scatter(
        x,
        y,
        c=d,
        cmap="RdBu_r",
        norm=d_norm,
        s=29,
        edgecolor="black",
        linewidth=0.45,
        zorder=3,
    )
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
        zorder=1,
    )
    ax_f.set_xlim(
        lower,
        upper,
    )
    ax_f.set_ylim(
        lower,
        upper,
    )
    ax_f.set_xlabel(
        r"Shift-driven response $I+X$ (°C d)",
        fontweight="bold",
        labelpad=3,
    )
    ax_f.set_ylabel(
        r"Actual future $\Delta B$ (°C d)",
        fontweight="bold",
    )
    ax_f.set_title(
        "Shift-driven versus actual future",
        loc="left",
        pad=4,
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
    # LOWER COLORBARS / LEGEND
    #
    # These now sit BELOW an explicit spacer row.
    # ========================================================
    cb_d = fig.colorbar(
        mesh_d,
        cax=cax_d,
        orientation="horizontal",
        extend="max",
    )
    cb_d.set_label(
        r"Global-land mean $S_{ij}$ (°C d)",
        fontweight="bold",
        labelpad=1,
    )
    cax_e.clear()
    cax_e.axis(
        "off"
    )
    handles_e, labels_e = (
        ax_e.get_legend_handles_labels()
    )
    cax_e.legend(
        handles_e,
        labels_e,
        frameon=False,
        loc="center",
        ncol=3,
        columnspacing=0.65,
        handlelength=1.0,
        handletextpad=0.30,
        borderaxespad=0.0,
        fontsize=5.0,
    )
    cb_f = fig.colorbar(
        scatter,
        cax=cax_f,
        orientation="horizontal",
        extend="both",
    )
    cb_f.set_label(
        r"Distribution-change residual $D$ (°C d)",
        fontweight="bold",
        labelpad=1,
    )
    # ========================================================
    # COLORBAR STYLE
    # ========================================================
    for colorbar in [
        cb_maps,
        cb_d,
        cb_f,
    ]:
        colorbar.outline.set_linewidth(
            0.42
        )
        colorbar.ax.tick_params(
            length=2,
            width=0.42,
            pad=1,
        )
    # ========================================================
    # G — COVARIANCE CONTRIBUTIONS TO ACTUAL FUTURE VARIANCE
    # ========================================================
    handles_g = plot_actual_covariance_panel(ax_g, actual_covariance)
    panel_label(ax_g, "g", x=-0.055, y=1.01)
    cax_g.axis("off")
    cax_g.legend(
        handles=handles_g,
        loc="center",
        frameon=False,
        ncol=4,
        columnspacing=1.2,
        handlelength=1.3,
        handletextpad=0.4,
        fontsize=6.0,
    )
    # ========================================================
    # GLOBAL LAYOUT
    # ========================================================
    fig.subplots_adjust(
        left=0.070,
        right=0.992,
        top=0.955,
        bottom=0.075,
    )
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
# ============================================================
# MAIN
# ============================================================
def main():
    print()
    print(
        "=" * 72
    )
    print(
        "FIGURE 6 — CROSSED HISTORICAL DISTRIBUTION × WARMING EXPERIMENT"
    )
    print(
        "=" * 72
    )
    (
        response_ds,
        common_ds,
        models,
    ) = load_inputs()
    try:
        crossed = run_crossed_experiment(
            response_ds=response_ds,
            common_ds=common_ds,
            models=models,
        )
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
        support = np.isfinite(
            crossed[
                "ss_total"
            ]
        )
        n_support = int(
            support.sum()
        )
        print()
        print(
            f"Complete crossed cells: "
            f"{n_support}"
        )
        if n_support == 0:
            raise RuntimeError(
                "No complete crossed cells available."
            )
        # ====================================================
        # FRACTION CLOSURE
        # ====================================================
        fraction_sum = (
            crossed[
                "historical_fraction"
            ]
            +
            crossed[
                "warming_fraction"
            ]
            +
            crossed[
                "interaction_fraction"
            ]
        )
        max_fraction_error = float(
            np.nanmax(
                np.abs(
                    fraction_sum
                    -
                    100.0
                )
            )
        )
        # ====================================================
        # GLOBAL PARTITION
        # ====================================================
        (
            global_h_fraction,
            global_w_fraction,
            global_hw_fraction,
        ) = global_partition(
            crossed
        )
        # ====================================================
        # REGIONS
        # ====================================================
        regional = regional_partition(
            crossed=crossed,
            lat=lat,
            lon=lon,
        )
        # ====================================================
        # SHIFT-DRIVEN VS ACTUAL
        # ====================================================
        shift_actual = model_shift_actual(
            common_ds=common_ds,
            models=models,
            common_support=support,
        )
        max_future_closure = float(
            np.nanmax(
                np.abs(
                    shift_actual[
                        "closure"
                    ].to_numpy(
                        dtype=float
                    )
                )
            )
        )
        # ====================================================
        # PANEL G: ACTUAL FUTURE INTERMODEL COVARIANCE
        # ====================================================
        actual_covariance, covariance_qa, residual_split = actual_future_covariance_partition(
            response_ds=response_ds,
            common_ds=common_ds,
            models=models,
            crossed=crossed,
        )
        OUTPUT_ACTUAL_COVARIANCE.parent.mkdir(parents=True, exist_ok=True)
        actual_covariance.to_csv(OUTPUT_ACTUAL_COVARIANCE, index=False)
        residual_split.to_csv(OUTPUT_RESIDUAL_SPLIT, index=False)
        # ====================================================
        # MODEL ORDER
        # ====================================================
        order = model_order(
            common_ds=common_ds,
            models=models,
            support=support,
            common_weight=crossed[
                "common_land_weight"
            ],
        )
        # ====================================================
        # SAVE MATRIX
        # ====================================================
        matrix_df = pd.DataFrame(
            crossed[
                "global_matrix"
            ],
            index=models,
            columns=models,
        )
        matrix_df.index.name = (
            "historical_distribution_model"
        )
        matrix_df.to_csv(
            OUTPUT_MATRIX
        )
        # ====================================================
        # DIAGONAL QA
        # ====================================================
        diagonal_global = np.diag(
            crossed[
                "global_matrix"
            ]
        )
        exact_shift = (
            shift_actual
            .set_index(
                "source_id"
            )
            .reindex(
                models
            )[
                "shift_driven_I_plus_X"
            ]
            .to_numpy(
                dtype=float
            )
        )
        diagonal_valid = (
            np.isfinite(
                diagonal_global
            )
            &
            np.isfinite(
                exact_shift
            )
        )
        diagonal_rmse = float(
            np.sqrt(
                np.mean(
                    (
                        diagonal_global[
                            diagonal_valid
                        ]
                        -
                        exact_shift[
                            diagonal_valid
                        ]
                    )
                    ** 2
                )
            )
        )
        diagonal_bias = float(
            np.mean(
                diagonal_global[
                    diagonal_valid
                ]
                -
                exact_shift[
                    diagonal_valid
                ]
            )
        )
        # ====================================================
        # SAVE NETCDF
        # ====================================================
        save_variance_product(
            crossed=crossed,
            lat=lat,
            lon=lon,
        )
        # ====================================================
        # QA TABLE
        # ====================================================
        qa = pd.DataFrame(
            [
                {
                    "n_models":
                        len(
                            models
                        ),
                    "n_complete_common_grid_cells":
                        n_support,
                    "global_historical_fraction_pct":
                        global_h_fraction,
                    "global_warming_fraction_pct":
                        global_w_fraction,
                    "global_interaction_fraction_pct":
                        global_hw_fraction,
                    "max_fraction_closure_error_pp":
                        max_fraction_error,
                    "max_future_decomposition_closure_degC_day":
                        max_future_closure,
                    "crossed_diagonal_vs_exact_shift_RMSE_degC_day":
                        diagonal_rmse,
                    "crossed_diagonal_vs_exact_shift_bias_degC_day":
                        diagonal_bias,
                    **covariance_qa,
                }
            ]
        )
        qa.to_csv(
            OUTPUT_QA,
            index=False,
        )
        # ====================================================
        # FIGURE
        # ====================================================
        make_figure(
            crossed=crossed,
            common_ds=common_ds,
            models=models,
            regional=regional,
            shift_actual=shift_actual,
            order=order,
            actual_covariance=actual_covariance,
        )
        # ====================================================
        # CONSOLE
        # ====================================================
        print()
        print(
            "=" * 72
        )
        print(
            "CROSSED VARIANCE PARTITION"
        )
        print(
            "=" * 72
        )
        print(
            f"Historical distribution : "
            f"{global_h_fraction:.1f}%"
        )
        print(
            f"Mean warming            : "
            f"{global_w_fraction:.1f}%"
        )
        print(
            f"Interaction             : "
            f"{global_hw_fraction:.1f}%"
        )
        print()
        print(
            "Regional partition:"
        )
        print(
            regional.to_string(
                index=False,
                float_format=lambda value:
                    f"{value:.1f}",
            )
        )
        print()
        print("ACTUAL FUTURE COVARIANCE DECOMPOSITION (PANEL G)")
        print(actual_covariance.to_string(
            index=False, float_format=lambda value: f"{value:.2f}"
        ))
        print("Panel g QA:")
        for key, value in covariance_qa.items():
            print(f"  {key}: {value}")
        print()
        print("FIVE-TERM RESIDUAL SPLIT — MATCHED SUPPORT")
        print(residual_split.to_string(
            index=False, float_format=lambda value: f"{value:.2f}"
        ))
        print()
        print(
            "QA:"
        )
        print(
            f"  fraction closure error : "
            f"{max_fraction_error:.3e} pp"
        )
        print(
            f"  future closure error   : "
            f"{max_future_closure:.3e} °C d"
        )
        print(
            f"  crossed diagonal RMSE  : "
            f"{diagonal_rmse:.3f} °C d"
        )
        print(
            f"  crossed diagonal bias  : "
            f"{diagonal_bias:+.3f} °C d"
        )
        print()
        print(
            f"Figure:\n"
            f"  {OUTPUT_PNG}"
        )
        print(
            f"  {OUTPUT_PDF}"
        )
        print("Panel g covariance tables:")
        print(f"  {OUTPUT_ACTUAL_COVARIANCE}")
        print(f"  {OUTPUT_RESIDUAL_SPLIT}")
    finally:
        response_ds.close()
        common_ds.close()
if __name__ == "__main__":
    main()
