#!/usr/bin/env python3
"""
07b_plot_figure5_model_spread_components.py

MAIN FIGURE 5 — COMPONENTS OF MODEL SPREAD
===========================================

This script constructs the revised three-panel model-spread figure.

Scientific question
-------------------
Which components of projected cumulative extreme-heat change contribute to
intermodel disagreement?

Panels
------
a. Intermodel IQR of late-century EHD increase, DeltaB.

b. Covariance-consistent signed contributions of intensification I,
   exceedance expansion X, and the distribution-change residual D to
   regional intermodel variance in DeltaB. The legend is placed below
   the panel so that no bars are obscured:

       Cov(I, DeltaB) / Var(DeltaB)
     + Cov(X, DeltaB) / Var(DeltaB)
     + Cov(D, DeltaB) / Var(DeltaB)
     = 1

   Contributions are signed and may individually be negative or exceed 100%.

c. Model-to-model decomposition of global-land mean DeltaB.
   Models are sorted by total future EHD increase. Bars show I, X and D;
   black-edged white points show total DeltaB.

Terminology
-----------
The upstream future-decomposition NetCDF files retain the legacy variable
name "recruitment". In this plotting script that variable is displayed and
interpreted as exceedance expansion X. The underlying diagnostic is unchanged.

Inputs
------
diagnostics/future/
    *_ssp245_2071-2100_decomposition.nc

Outputs
-------
figures/main/Fig5_model_spread_components.png
figures/main/Fig5_model_spread_components.pdf

diagnostics/ensemble/Fig5_common_grid_components.nc
diagnostics/ensemble/Fig5_covariance_contributions.csv
diagnostics/ensemble/Fig5_model_decomposition.csv

Usage
-----
python 07b_plot_figure5_model_spread_components.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib as mpl
import matplotlib.pyplot as plt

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

FUTURE_DIR = Path("diagnostics/future")
ENSEMBLE_DIR = Path("diagnostics/ensemble")
FIGURE_DIR = Path("figures/main")

ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PNG = FIGURE_DIR / "Fig5_model_spread_components.png"
OUTPUT_PDF = FIGURE_DIR / "Fig5_model_spread_components.pdf"

OUTPUT_COMMON = ENSEMBLE_DIR / "Fig5_common_grid_components.nc"
OUTPUT_COVARIANCE = ENSEMBLE_DIR / "Fig5_covariance_contributions.csv"
OUTPUT_MODEL_STATS = ENSEMBLE_DIR / "Fig5_model_decomposition.csv"


# ============================================================
# CONFIGURATION
# ============================================================

COMMON_GRID_RESOLUTION = 5.0

MIN_MODEL_FRACTION = 0.50
MIN_MODELS_ABSOLUTE = 8

PNG_DPI = 600

FIGURE_WIDTH = 7.20
FIGURE_HEIGHT = 6.35

INTENSIFICATION_COLOR = "#0072B2"
EXPANSION_COLOR = "#D55E00"
DISTRIBUTION_COLOR = "#7E57C2"

REGIONS = [
    {"name": "90–60°S", "lower": -90.0, "upper": -60.0},
    {"name": "60–30°S", "lower": -60.0, "upper": -30.0},
    {"name": "30°S–0°", "lower": -30.0, "upper": 0.0},
    {"name": "0–30°N", "lower": 0.0, "upper": 30.0},
    {"name": "30–60°N", "lower": 30.0, "upper": 60.0},
    {"name": "60–90°N", "lower": 60.0, "upper": 90.0001},
]


# ============================================================
# STYLE
# ============================================================

def set_publication_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.4,
            "axes.labelsize": 7.7,
            "axes.labelweight": "bold",
            "axes.titlesize": 8.4,
            "axes.titleweight": "bold",
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 6.2,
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


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")
    ax.grid(False)


def panel_label(ax, letter, x=-0.075, y=1.03):
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=10.2,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


# ============================================================
# BASIC STATISTICS / GRID HELPERS
# ============================================================

def weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    valid = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0)
    )

    if not valid.any():
        return np.nan

    return float(
        np.sum(values[valid] * weights[valid])
        / np.sum(weights[valid])
    )


def nice_upper(value, minimum=1.0):
    if not np.isfinite(value) or value <= 0:
        return float(minimum)

    value = max(float(value), float(minimum))
    magnitude = 10.0 ** np.floor(np.log10(value))
    normalized = value / magnitude

    if normalized <= 1:
        nice = 1
    elif normalized <= 2:
        nice = 2
    elif normalized <= 5:
        nice = 5
    else:
        nice = 10

    return float(nice * magnitude)


def build_target_grid(resolution):
    nlat = int(round(180.0 / resolution))
    nlon = int(round(360.0 / resolution))

    lat_edges = np.linspace(-90.0, 90.0, nlat + 1)
    lon_edges = np.linspace(-180.0, 180.0, nlon + 1)

    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])

    return lat_edges, lon_edges, lat_centers, lon_centers


def get_lon_lat(ds):
    lat_name = next(
        (name for name in ["lat", "latitude"] if name in ds),
        None,
    )
    lon_name = next(
        (name for name in ["lon", "longitude"] if name in ds),
        None,
    )

    if lat_name is None or lon_name is None:
        raise KeyError("Latitude/longitude coordinates not found.")

    return ds[lat_name], ds[lon_name]


def broadcast_lat_lon(ds, template):
    lat, lon = get_lon_lat(ds)

    if lat.ndim == 1 and lon.ndim == 1 and template.ndim == 2:
        lon2d, lat2d = np.meshgrid(
            np.asarray(lon.values, dtype=float),
            np.asarray(lat.values, dtype=float),
        )

        if template.dims == (lon.dims[0], lat.dims[0]):
            lon2d = lon2d.T
            lat2d = lat2d.T

        if lon2d.shape != template.shape:
            raise ValueError("Coordinate shape does not match field.")

        return lat2d, lon2d

    lat_broadcast, _ = xr.broadcast(lat, template)
    lon_broadcast, _ = xr.broadcast(lon, template)

    lat_broadcast = lat_broadcast.transpose(*template.dims)
    lon_broadcast = lon_broadcast.transpose(*template.dims)

    return (
        np.asarray(lat_broadcast.values, dtype=float),
        np.asarray(lon_broadcast.values, dtype=float),
    )


def get_land_weights(ds, template):
    if "land_area" in ds:
        return np.asarray(
            ds["land_area"].transpose(*template.dims).values,
            dtype=float,
        )

    latitude, _ = broadcast_lat_lon(ds, template)
    weights = np.cos(np.deg2rad(latitude))

    if "future_analysis_mask" in ds:
        mask = np.asarray(
            ds["future_analysis_mask"]
            .transpose(*template.dims)
            .values
        )
        weights = np.where(mask == 1, weights, np.nan)

    elif "land_mask" in ds:
        mask = np.asarray(
            ds["land_mask"]
            .transpose(*template.dims)
            .values
        )
        weights = np.where(mask == 1, weights, np.nan)

    return weights


def aggregate_to_common(ds, variable, lat_edges, lon_edges):
    da = ds[variable]
    template = da

    if "future_analysis_mask" in ds:
        mask = (
            ds["future_analysis_mask"]
            .transpose(*da.dims)
            == 1
        )
        da = da.where(mask)

    values = np.asarray(da.values, dtype=float)
    latitude, longitude = broadcast_lat_lon(ds, template)
    weights = get_land_weights(ds, template)

    longitude = ((longitude + 180.0) % 360.0) - 180.0

    valid = (
        np.isfinite(values)
        & np.isfinite(latitude)
        & np.isfinite(longitude)
        & np.isfinite(weights)
        & (weights > 0)
    )

    nlat = len(lat_edges) - 1
    nlon = len(lon_edges) - 1

    if not valid.any():
        return (
            np.full((nlat, nlon), np.nan),
            np.zeros((nlat, nlon), dtype=float),
        )

    values = values[valid]
    latitude = latitude[valid]
    longitude = longitude[valid]
    weights = weights[valid]

    lat_index = (
        np.searchsorted(lat_edges, latitude, side="right") - 1
    )
    lon_index = (
        np.searchsorted(lon_edges, longitude, side="right") - 1
    )

    lat_index = np.clip(lat_index, 0, nlat - 1)
    lon_index = np.clip(lon_index, 0, nlon - 1)

    flat_index = lat_index * nlon + lon_index
    size = nlat * nlon

    sum_weights = np.bincount(
        flat_index,
        weights=weights,
        minlength=size,
    )

    weighted_sum = np.bincount(
        flat_index,
        weights=values * weights,
        minlength=size,
    )

    output = np.full(size, np.nan)
    np.divide(
        weighted_sum,
        sum_weights,
        out=output,
        where=(sum_weights > 0),
    )

    return (
        output.reshape(nlat, nlon),
        sum_weights.reshape(nlat, nlon),
    )


# ============================================================
# LOAD ENSEMBLE
# ============================================================

def summarize_native_model(ds, source):
    template = ds["delta_B"]
    weights = get_land_weights(ds, template)

    if "future_analysis_mask" in ds:
        mask = np.asarray(
            ds["future_analysis_mask"]
            .transpose(*template.dims)
            .values
        )
        weights = np.where(mask == 1, weights, np.nan)

    record = {"source_id": source}

    for variable in [
        "delta_B",
        "intensification",
        "recruitment",
        "distribution_residual",
    ]:
        record[variable] = weighted_mean(
            ds[variable].values,
            weights,
        )

    record["closure"] = (
        record["delta_B"]
        - (
            record["intensification"]
            + record["recruitment"]
            + record["distribution_residual"]
        )
    )

    return record


def load_ensemble():
    files = sorted(
        FUTURE_DIR.glob("*_ssp245_2071-2100_decomposition.nc")
    )

    if not files:
        raise RuntimeError(
            "No future decomposition files found in "
            f"{FUTURE_DIR.resolve()}"
        )

    (
        lat_edges,
        lon_edges,
        lat_centers,
        lon_centers,
    ) = build_target_grid(COMMON_GRID_RESOLUTION)

    variables = [
        "delta_B",
        "intensification",
        "recruitment",
        "distribution_residual",
    ]

    grids = {variable: [] for variable in variables}
    land_grids = []
    model_names = []
    model_records = []
    seen_models = set()

    print()
    print("=" * 72)
    print("BUILDING FIGURE 5 ENSEMBLE")
    print("=" * 72)

    for path in files:
        ds = xr.open_dataset(path)

        try:
            qa_pass = bool(
                int(ds.attrs.get("QA_pass", 0))
            )

            if not qa_pass:
                print(f"Skipping QA-failed file: {path.name}")
                continue

            source = str(
                ds.attrs.get("source_id", path.stem)
            )

            if source in seen_models:
                raise RuntimeError(
                    f"Duplicate source_id encountered: {source}"
                )

            missing = [
                variable
                for variable in variables
                if variable not in ds
            ]

            if missing:
                raise KeyError(
                    f"{source}: missing variables {missing}"
                )

            print(f"  {source}")

            seen_models.add(source)
            model_names.append(source)

            reference_land = None

            for variable in variables:
                field, land = aggregate_to_common(
                    ds=ds,
                    variable=variable,
                    lat_edges=lat_edges,
                    lon_edges=lon_edges,
                )

                grids[variable].append(field)

                if reference_land is None:
                    reference_land = land

            land_grids.append(reference_land)
            model_records.append(
                summarize_native_model(ds, source)
            )

        finally:
            ds.close()

    if len(model_names) < 8:
        raise RuntimeError(
            "Too few QA-passing climate models."
        )

    model_stats = pd.DataFrame(model_records)
    model_stats.to_csv(OUTPUT_MODEL_STATS, index=False)

    ensemble = {
        "model_names": model_names,
        "lat_edges": lat_edges,
        "lon_edges": lon_edges,
        "lat_centers": lat_centers,
        "lon_centers": lon_centers,
        "grids": {
            variable: np.asarray(grids[variable], dtype=float)
            for variable in variables
        },
        "land": np.asarray(land_grids, dtype=float),
        "model_stats": model_stats,
    }

    save_common_fields(ensemble)
    return ensemble


def save_common_fields(ensemble):
    ds = xr.Dataset(
        {
            variable: (
                ("model", "lat", "lon"),
                ensemble["grids"][variable].astype(np.float32),
            )
            for variable in ensemble["grids"]
        },
        coords={
            "model": ensemble["model_names"],
            "lat": ensemble["lat_centers"],
            "lon": ensemble["lon_centers"],
        },
    )

    ds["contributing_land_weight"] = (
        ("model", "lat", "lon"),
        ensemble["land"].astype(np.float64),
    )

    ds.attrs.update(
        {
            "common_grid_resolution_degrees":
                COMMON_GRID_RESOLUTION,
            "note":
                (
                    "Derived native-grid diagnostics were area-weighted "
                    "into common-grid bins. Daily temperature was not "
                    "regridded. The stored variable 'recruitment' is "
                    "displayed as exceedance expansion X."
                ),
        }
    )

    encoding = {}
    for variable in ds.data_vars:
        encoding[variable] = {
            "zlib": True,
            "complevel": 4,
            "dtype": (
                "float64"
                if variable == "contributing_land_weight"
                else "float32"
            ),
        }

    ds.to_netcdf(
        OUTPUT_COMMON,
        encoding=encoding,
    )
    ds.close()


# ============================================================
# REGIONAL COVARIANCE DECOMPOSITION
# ============================================================

def regional_model_means(ensemble, robust_mask):
    grids = ensemble["grids"]
    land = ensemble["land"]

    lat2d = np.repeat(
        np.asarray(ensemble["lat_centers"])[:, None],
        len(ensemble["lon_centers"]),
        axis=1,
    )

    records = []

    for region_index, region in enumerate(REGIONS):
        if region_index == len(REGIONS) - 1:
            region_mask = (
                (lat2d >= region["lower"])
                & (lat2d <= region["upper"])
            )
        else:
            region_mask = (
                (lat2d >= region["lower"])
                & (lat2d < region["upper"])
            )

        for model_index, source in enumerate(
            ensemble["model_names"]
        ):
            common_valid = robust_mask & region_mask

            for variable in [
                "delta_B",
                "intensification",
                "recruitment",
                "distribution_residual",
            ]:
                common_valid &= np.isfinite(
                    grids[variable][model_index]
                )

            weights = np.where(
                common_valid,
                land[model_index],
                np.nan,
            )

            record = {
                "source_id": source,
                "region": region["name"],
            }

            for variable in [
                "delta_B",
                "intensification",
                "recruitment",
                "distribution_residual",
            ]:
                record[variable] = weighted_mean(
                    grids[variable][model_index],
                    weights,
                )

            records.append(record)

    return pd.DataFrame(records)


def covariance_contributions(regional_means):
    records = []

    for region in [item["name"] for item in REGIONS]:
        data = regional_means[
            regional_means["region"] == region
        ].copy()

        columns = [
            "delta_B",
            "intensification",
            "recruitment",
            "distribution_residual",
        ]

        valid = np.ones(len(data), dtype=bool)

        for column in columns:
            valid &= np.isfinite(
                data[column].to_numpy(dtype=float)
            )

        data = data.loc[valid]

        y = data["delta_B"].to_numpy(dtype=float)

        if len(y) < 4:
            continue

        y_center = y - np.mean(y)
        variance = np.mean(y_center ** 2)

        if variance <= 1.0e-12:
            continue

        output = {
            "region": region,
            "n_models": len(y),
        }

        for variable in [
            "intensification",
            "recruitment",
            "distribution_residual",
        ]:
            x = data[variable].to_numpy(dtype=float)

            covariance = np.mean(
                (x - np.mean(x)) * y_center
            )

            output[variable] = (
                100.0 * covariance / variance
            )

        output["sum_pct"] = (
            output["intensification"]
            + output["recruitment"]
            + output["distribution_residual"]
        )

        records.append(output)

    table = pd.DataFrame(records)
    table.to_csv(OUTPUT_COVARIANCE, index=False)
    return table


# ============================================================
# PLOTTING HELPERS
# ============================================================

def make_map_cmap(name):
    cmap = mpl.colormaps[name].copy()
    cmap.set_bad((1.0, 1.0, 1.0, 0.0))
    return cmap


def plot_map(
    ax,
    field,
    lat_edges,
    lon_edges,
    cmap,
    vmin=None,
    vmax=None,
):
    ax.add_feature(
        cfeature.LAND,
        facecolor="0.88",
        edgecolor="none",
        zorder=0,
    )

    field = np.ma.masked_invalid(
        np.asarray(field, dtype=float)
    )

    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        field,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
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


def stacked_signed_bars(
    ax,
    x,
    component_values,
    labels,
    colors,
    width=0.68,
):
    x = np.asarray(x, dtype=float)

    positive_bottom = np.zeros_like(x)
    negative_bottom = np.zeros_like(x)

    for values, label, color in zip(
        component_values,
        labels,
        colors,
    ):
        values = np.asarray(values, dtype=float)

        positive = np.where(values >= 0, values, 0.0)
        negative = np.where(values < 0, values, 0.0)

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

def make_figure(ensemble, covariance_table, min_models):
    set_publication_style()

    grids = ensemble["grids"]
    model_stats = ensemble["model_stats"].copy()

    component_names = [
        "delta_B",
        "intensification",
        "recruitment",
        "distribution_residual",
    ]

    component_counts = [
        np.sum(
            np.isfinite(grids[variable]),
            axis=0,
        )
        for variable in component_names
    ]

    robust = np.logical_and.reduce(
        [count >= min_models for count in component_counts]
    )

    if robust.sum() < 20:
        raise RuntimeError(
            "Too few common-grid cells satisfy the support criterion."
        )

    # --------------------------------------------------------
    # Panel a: intermodel IQR of future DeltaB
    # --------------------------------------------------------
    target = grids["delta_B"]

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="All-NaN slice encountered",
            category=RuntimeWarning,
        )
        q25 = np.nanpercentile(target, 25, axis=0)
        q75 = np.nanpercentile(target, 75, axis=0)

    target_iqr = np.where(
        robust,
        q75 - q25,
        np.nan,
    )

    finite_iqr = target_iqr[np.isfinite(target_iqr)]

    if finite_iqr.size == 0:
        raise RuntimeError("No finite IQR values for panel a.")

    iqr_p98 = float(np.nanpercentile(finite_iqr, 98))
    iqr_vmax = nice_upper(iqr_p98, minimum=10.0)

    map_extend = (
        "max"
        if float(np.nanmax(finite_iqr)) > iqr_vmax
        else "neither"
    )

    # --------------------------------------------------------
    # Panel b: enforce region order
    # --------------------------------------------------------
    region_order = [region["name"] for region in REGIONS]

    covariance_table = (
        covariance_table
        .set_index("region")
        .reindex(region_order)
        .reset_index()
    )

    # --------------------------------------------------------
    # Panel c: model order
    # --------------------------------------------------------
    model_stats = (
        model_stats
        .sort_values("delta_B")
        .reset_index(drop=True)
    )

    x_model = np.arange(len(model_stats), dtype=float)

    # --------------------------------------------------------
    # Figure layout
    # --------------------------------------------------------
    fig = plt.figure(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT)
    )

    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        height_ratios=[1.00, 1.18],
        left=0.075,
        right=0.985,
        bottom=0.095,
        top=0.965,
        hspace=0.52,
        wspace=0.32,
    )

    projection = ccrs.Robinson()

    ax_a = fig.add_subplot(
        gs[0, 0],
        projection=projection,
    )
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # ========================================================
    # A — FUTURE MODEL SPREAD
    # ========================================================
    mesh_a = plot_map(
        ax=ax_a,
        field=target_iqr,
        lat_edges=ensemble["lat_edges"],
        lon_edges=ensemble["lon_edges"],
        cmap=make_map_cmap("Reds"),
        vmin=0.0,
        vmax=iqr_vmax,
    )

    ax_a.set_title(
        "Future burden spread",
        pad=5,
        fontweight="bold",
    )
    panel_label(ax_a, "a")

    cb_a = fig.colorbar(
        mesh_a,
        ax=ax_a,
        orientation="horizontal",
        fraction=0.045,
        pad=0.035,
        extend=map_extend,
    )
    cb_a.set_label(
        r"Intermodel IQR of $\Delta B$ ($^\circ$C d)",
        fontweight="bold",
        labelpad=2,
    )
    cb_a.ax.tick_params(
        labelsize=6.2,
        length=2.0,
    )

    # ========================================================
    # B — COVARIANCE-CONSISTENT CONTRIBUTIONS
    # ========================================================
    x_region = np.arange(
        len(covariance_table),
        dtype=float,
    )

    stacked_signed_bars(
        ax=ax_b,
        x=x_region,
        component_values=[
            covariance_table["intensification"],
            covariance_table["recruitment"],
            covariance_table["distribution_residual"],
        ],
        labels=[
            r"Intensification $I$",
            r"Exceedance expansion $X$",
            r"Distribution residual $D$",
        ],
        colors=[
            INTENSIFICATION_COLOR,
            EXPANSION_COLOR,
            DISTRIBUTION_COLOR,
        ],
        width=0.68,
    )

    ax_b.scatter(
        x_region,
        covariance_table["sum_pct"],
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
        zorder=0,
    )
    ax_b.axhline(
        100,
        color="0.82",
        linewidth=0.55,
        linestyle="--",
        zorder=0,
    )

    ax_b.set_xticks(x_region)
    ax_b.set_xticklabels(
        covariance_table["region"],
        rotation=28,
        ha="right",
    )

    ax_b.set_ylabel(
        r"Contribution to Var($\Delta B$) (%)",
        fontweight="bold",
    )
    ax_b.set_title(
        "Components of model spread",
        loc="left",
        pad=5,
        fontweight="bold",
    )

    handles_b, labels_b = ax_b.get_legend_handles_labels()

    desired_order = [
        r"Intensification $I$",
        r"Exceedance expansion $X$",
        r"Distribution residual $D$",
        "Sum",
    ]

    ordered_handles = []
    ordered_labels = []

    for desired_label in desired_order:
        for handle, label in zip(handles_b, labels_b):
            if label == desired_label:
                ordered_handles.append(handle)
                ordered_labels.append(label)
                break

    ax_b.legend(
        ordered_handles,
        ordered_labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.19),
        ncol=2,
        columnspacing=1.10,
        handlelength=1.35,
        handletextpad=0.45,
        borderaxespad=0.0,
    )

    clean_axis(ax_b)
    panel_label(ax_b, "b")

    # ========================================================
    # C — MODEL-TO-MODEL DECOMPOSITION
    # ========================================================
    stacked_signed_bars(
        ax=ax_c,
        x=x_model,
        component_values=[
            model_stats["intensification"],
            model_stats["recruitment"],
            model_stats["distribution_residual"],
        ],
        labels=[
            r"Intensification $I$",
            r"Exceedance expansion $X$",
            r"Distribution residual $D$",
        ],
        colors=[
            INTENSIFICATION_COLOR,
            EXPANSION_COLOR,
            DISTRIBUTION_COLOR,
        ],
        width=0.76,
    )

    ax_c.scatter(
        x_model,
        model_stats["delta_B"].to_numpy(dtype=float),
        s=13,
        facecolor="white",
        edgecolor="black",
        linewidth=0.60,
        zorder=4,
        label=r"Total $\Delta B$",
    )

    ax_c.axhline(
        0,
        color="0.70",
        linewidth=0.55,
        zorder=0,
    )

    n_models = len(model_stats)

    if n_models <= 8:
        desired_positions = np.arange(n_models)
    else:
        desired_positions = np.unique(
            np.asarray(
                [
                    0,
                    4,
                    9,
                    14,
                    19,
                    n_models - 1,
                ],
                dtype=int,
            )
        )
        desired_positions = desired_positions[
            (desired_positions >= 0)
            & (desired_positions < n_models)
        ]

    ax_c.set_xticks(desired_positions)
    ax_c.set_xticklabels(
        [str(position + 1) for position in desired_positions]
    )

    ax_c.set_xlim(-0.7, n_models - 0.3)

    ax_c.set_xlabel(
        "Models sorted by future EHD increase",
        fontweight="bold",
    )
    ax_c.set_ylabel(
        r"Global-land mean contribution ($^\circ$C d)",
        fontweight="bold",
    )
    ax_c.set_title(
        "Model-to-model decomposition",
        loc="left",
        pad=5,
        fontweight="bold",
    )

    handles_c, labels_c = ax_c.get_legend_handles_labels()
    desired_order_c = [
        r"Intensification $I$",
        r"Exceedance expansion $X$",
        r"Distribution residual $D$",
        r"Total $\Delta B$",
    ]

    ordered_handles_c = []
    ordered_labels_c = []

    for desired_label in desired_order_c:
        for handle, label in zip(handles_c, labels_c):
            if label == desired_label:
                ordered_handles_c.append(handle)
                ordered_labels_c.append(label)
                break

    ax_c.legend(
        ordered_handles_c,
        ordered_labels_c,
        frameon=False,
        loc="upper left",
        ncol=2,
        columnspacing=1.25,
        handlelength=1.4,
    )

    clean_axis(ax_c)
    panel_label(ax_c, "c", x=-0.035, y=1.03)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------
    fig.savefig(
        OUTPUT_PNG,
        dpi=PNG_DPI,
    )
    fig.savefig(OUTPUT_PDF)
    plt.close(fig)

    # --------------------------------------------------------
    # QA / manuscript numbers
    # --------------------------------------------------------
    print()
    print("=" * 72)
    print("FIGURE 5 QA")
    print("=" * 72)

    print(f"Models: {len(model_stats)}")
    print(f"Common support requirement: >= {min_models} models")
    print(f"Supported common-grid cells: {int(robust.sum())}")

    print(
        "Future DeltaB IQR across represented cells: "
        f"median={np.nanmedian(finite_iqr):.3f}, "
        f"p98={iqr_p98:.3f}, "
        f"display vmax={iqr_vmax:.3f} degC d"
    )

    print()
    print("Covariance-consistent regional contributions (%)")
    print(
        covariance_table[
            [
                "region",
                "n_models",
                "intensification",
                "recruitment",
                "distribution_residual",
                "sum_pct",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    max_closure = float(
        np.nanmax(
            np.abs(
                model_stats["closure"].to_numpy(dtype=float)
            )
        )
    )

    print()
    print(
        "Max |DeltaB - (I + X + D)| across model global-land means: "
        f"{max_closure:.3e} degC d"
    )

    print(
        "Lowest / highest global-land mean DeltaB: "
        f"{model_stats.iloc[0]['source_id']} "
        f"({model_stats.iloc[0]['delta_B']:.3f}) / "
        f"{model_stats.iloc[-1]['source_id']} "
        f"({model_stats.iloc[-1]['delta_B']:.3f}) degC d"
    )

    print()
    print("Saved:")
    print(f"  {OUTPUT_PNG}")
    print(f"  {OUTPUT_PDF}")
    print(f"  {OUTPUT_COMMON}")
    print(f"  {OUTPUT_COVARIANCE}")
    print(f"  {OUTPUT_MODEL_STATS}")


# ============================================================
# MAIN
# ============================================================

def main():
    ensemble = load_ensemble()

    n_models = len(ensemble["model_names"])

    min_models = max(
        MIN_MODELS_ABSOLUTE,
        int(np.ceil(MIN_MODEL_FRACTION * n_models)),
    )
    min_models = min(min_models, n_models)

    component_names = [
        "delta_B",
        "intensification",
        "recruitment",
        "distribution_residual",
    ]

    component_counts = [
        np.sum(
            np.isfinite(
                ensemble["grids"][variable]
            ),
            axis=0,
        )
        for variable in component_names
    ]

    robust_components = np.logical_and.reduce(
        [
            count >= min_models
            for count in component_counts
        ]
    )

    regional_means = regional_model_means(
        ensemble=ensemble,
        robust_mask=robust_components,
    )

    covariance_table = covariance_contributions(
        regional_means
    )

    make_figure(
        ensemble=ensemble,
        covariance_table=covariance_table,
        min_models=min_models,
    )

    print()
    print("=" * 72)
    print("FIGURE 5 COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()
