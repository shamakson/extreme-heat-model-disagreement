#!/usr/bin/env python3

"""

05c_plot_historical_equalwarming_from_data.py



Submission-quality combined mechanism figure, plotted FROM DIAGNOSTIC DATA.



Panels

------

a  Intermodel IQR of historical R1

b  Intermodel IQR of +1 degC EHD response

c  Intermodel IQR of +1 degC exceedance expansion X

d  Model-specific 0--4 degC EHD response curves

e  Multimodel-median decomposition: Delta B = I + X



Here X is exactly the quantity previously labelled recruitment R in the

equal-warming diagnostics. Only the terminology changes; the underlying

diagnostic is unchanged.



Expected inputs

---------------

1. Common-grid historical predictors:

       diagnostics/ensemble/Fig4_common_grid_predictors.nc



2. Per-model equal-warming diagnostics:

       diagnostics/equal_warming/<MODEL>_<MEMBER>_<GRID>_equal_warming.nc



The script is deliberately tolerant of common variable-name variants. If it

cannot identify a required variable, it stops and prints the available

variables in the offending file.



Outputs

-------

    figures/main/Fig3_identical_warming.png

    figures/main/Fig3_identical_warming.pdf



Run

---

    python 05c_plot_historical_equalwarming_from_data.py



Optional:

    python 05c_plot_historical_equalwarming_from_data.py \\

        --common diagnostics/ensemble/Fig4_common_grid_predictors.nc \\

        --equal-dir diagnostics/equal_warming \\

        --out figures/main/Fig3_identical_warming

"""



from __future__ import annotations



import argparse

from pathlib import Path

import re
import warnings



import matplotlib as mpl

import matplotlib.pyplot as plt

import numpy as np

import xarray as xr



try:

    import cartopy.crs as ccrs

    from cartopy.util import add_cyclic_point

except Exception as exc:

    raise RuntimeError(

        "This plotting script requires cartopy, as used by the main-paper maps."

    ) from exc





# =============================================================================

# CONFIGURATION

# =============================================================================



COMMON_DEFAULT = Path("diagnostics/ensemble/Fig4_common_grid_predictors.nc")

EQUAL_DIR_DEFAULT = Path("diagnostics/equal_warming")

OUT_DEFAULT = Path("figures/main/Fig3_identical_warming")



COMMON_DEG = 5.0

COMMON_LAT = -87.5 + COMMON_DEG * np.arange(36)

COMMON_LON = 2.5 + COMMON_DEG * np.arange(72)

MIN_MODELS = 11



MAP_UPPER_PERCENTILE = 98.0  # robust upper colour limit for panels a--c

TARGET_SHIFT = 1.0



BLUE = "#0072B2"

ORANGE = "#D55E00"

BLACK = "#111111"

INSUFFICIENT_GREY = "#c7c7c7"





# =============================================================================

# STYLE

# =============================================================================



def set_style():

    mpl.rcParams.update(

        {

            "font.family": "sans-serif",

            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],

            "font.size": 8.2,

            "axes.labelsize": 8.5,

            "axes.labelweight": "bold",

            "axes.titlesize": 9.1,

            "axes.titleweight": "bold",

            "xtick.labelsize": 7.2,

            "ytick.labelsize": 7.2,

            "legend.fontsize": 7.0,

            "axes.linewidth": 0.65,

            "lines.linewidth": 1.2,

            "xtick.major.width": 0.55,

            "ytick.major.width": 0.55,

            "xtick.major.size": 2.8,

            "ytick.major.size": 2.8,

            "pdf.fonttype": 42,

            "ps.fonttype": 42,

            "savefig.dpi": 600,

            "savefig.bbox": "tight",

            "savefig.pad_inches": 0.03,

        }

    )





def clean_axis(ax):

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)

    ax.tick_params(direction="out")





def panel_label(ax, letter):

    ax.text(

        -0.08, 1.04, letter,

        transform=ax.transAxes,

        fontsize=11.0,

        fontweight="bold",

        ha="left",

        va="bottom",

        clip_on=False,

    )





# =============================================================================

# VARIABLE RESOLUTION

# =============================================================================



def _norm(text):

    return re.sub(r"[^a-z0-9]+", "", str(text).lower())





def _describe(ds):

    return (

        "\n  data_vars: " + ", ".join(ds.data_vars)

        + "\n  coords:    " + ", ".join(ds.coords)

        + "\n  dims:      " + ", ".join(f"{k}={v}" for k, v in ds.sizes.items())

    )





def find_data_var(ds, candidates, *, semantic_terms=(), required=True):

    for name in candidates:

        if name in ds.data_vars:

            return name



    normalized = {_norm(name): name for name in ds.data_vars}

    for name in candidates:

        key = _norm(name)

        if key in normalized:

            return normalized[key]



    terms = [_norm(t) for t in semantic_terms if t]

    scored = []

    for name, da in ds.data_vars.items():

        text = " ".join(

            [

                name,

                str(da.attrs.get("long_name", "")),

                str(da.attrs.get("standard_name", "")),

                str(da.attrs.get("description", "")),

            ]

        )

        ntext = _norm(text)

        score = sum(term in ntext for term in terms)

        if score:

            scored.append((score, name))



    if scored:

        scored.sort(reverse=True)

        best_score = scored[0][0]

        best = [name for score, name in scored if score == best_score]

        if len(best) == 1:

            return best[0]



    if required:

        raise KeyError(

            "Could not identify required variable. Tried:\n  "

            + ", ".join(candidates)

            + "\nAvailable dataset content:"

            + _describe(ds)

        )

    return None





def find_coord(ds, kind):

    if kind == "lat":

        candidates = ["lat", "latitude", "nav_lat", "y_lat"]

        standard_name = "latitude"

    elif kind == "lon":

        candidates = ["lon", "longitude", "nav_lon", "x_lon"]

        standard_name = "longitude"

    elif kind == "shift":

        candidates = [

            "shift", "delta", "warming_shift", "uniform_shift",

            "delta_t", "deltaT", "warming",

        ]

        standard_name = None

    else:

        raise ValueError(kind)



    for name in candidates:

        if name in ds.coords:

            return name

        if name in ds.variables and name not in ds.data_vars:

            return name



    if standard_name is not None:

        for name, da in ds.coords.items():

            if str(da.attrs.get("standard_name", "")).lower() == standard_name:

                return name



    if kind == "shift":

        for name in ds.coords:

            n = _norm(name)

            if "shift" in n or n in {"delta", "warming"}:

                return name



    raise KeyError(f"Could not identify {kind} coordinate." + _describe(ds))





# =============================================================================

# HISTORICAL R1

# =============================================================================



def load_historical_r1(common_file):

    with xr.open_dataset(common_file) as ds:

        if "model" not in ds.coords:

            raise KeyError(

                f"'model' coordinate missing from {common_file}" + _describe(ds)

            )



        r1_name = find_data_var(

            ds,

            [

                "R1", "r1", "R_1", "r1_fraction", "r1_pct",

                "near_threshold_occupancy", "near_threshold_fraction",

            ],

            semantic_terms=("R1", "near threshold", "occupancy"),

        )



        r1 = ds[r1_name].squeeze(drop=True).load()

        models = [str(v) for v in ds["model"].values]



        lat_name = find_coord(ds, "lat")

        lon_name = find_coord(ds, "lon")

        lat = np.asarray(ds[lat_name].values, dtype=float)

        lon = np.asarray(ds[lon_name].values, dtype=float)



    if "model" not in r1.dims:

        raise ValueError(f"{r1_name} has no model dimension: {r1.dims}")



    arr = np.asarray(r1.values, dtype=float)



    model_axis = r1.dims.index("model")

    arr = np.moveaxis(arr, model_axis, 0)



    finite = arr[np.isfinite(arr)]

    if finite.size and np.nanpercentile(np.abs(finite), 95) <= 1.5:

        arr = 100.0 * arr



    if arr.ndim != 3:

        raise ValueError(

            f"Expected R1 to resolve to model x lat x lon; got shape {arr.shape}"

        )



    if lat.ndim == 1 and lon.ndim == 1 and arr.shape[1:] == (lat.size, lon.size):

        order = np.argsort(np.mod(lon, 360.0))

        lon = np.mod(lon[order], 360.0)

        arr = arr[:, :, order]

        return models, arr, lat, lon



    raise ValueError(

        "Historical R1 file is not on a simple rectilinear model x lat x lon grid. "

        "The main analysis normally stores this diagnostic on the 5-degree common grid."

    )





# =============================================================================

# EQUAL-WARMING FILE HELPERS

# =============================================================================



TOTAL_CANDIDATES = [

    "deltaB", "delta_B", "dB", "DeltaB", "ehd_response",

    "burden_response", "total_response", "response",

]

EXPANSION_CANDIDATES = [

    "R", "recruitment", "recruitment_response", "recruited_burden",

    "X", "expansion", "exceedance_expansion", "exceedance_expansion_response",

]

INTENSIFICATION_CANDIDATES = [

    "I", "intensification", "intensification_response",

    "above_threshold_intensification",

]

WEIGHT_CANDIDATES = [

    "land_area", "analysis_land_area", "area_land", "cell_land_area",

    "landarea", "land_weight", "area_weight", "weights",

]

AREA_CANDIDATES = ["areacella", "cell_area", "area", "gridcell_area"]

LANDFRAC_CANDIDATES = ["sftlf", "land_fraction", "landfrac", "land_share"]





def parse_equalwarming_filename(path):

    """

    Parse:

        <MODEL>_<MEMBER>_<GRID>_equal_warming.nc



    Example:

        CESM2_r4i1p1f1_gn_equal_warming.nc

        CESM2-WACCM_r1i1p1f1_gn_equal_warming.nc



    The important point is that CESM2 and CESM2-WACCM remain distinct.

    """

    name = path.name

    pattern = re.compile(

        r"^(?P<model>.+?)_"

        r"(?P<member>r\d+i\d+p\d+f\d+)_"

        r"(?P<grid>[^_]+)_equal_warming\.nc$"

    )

    m = pattern.match(name)

    if m is None:

        return None

    return m.groupdict()





def model_file(equal_dir, model):

    """

    Find the exact equal-warming file for one source_id.



    This intentionally parses the filename rather than using a prefix glob.

    A prefix glob such as 'CESM2*' incorrectly also matches CESM2-WACCM.

    """

    exact_candidates = []



    for path in sorted(equal_dir.glob("*_equal_warming.nc")):

        parsed = parse_equalwarming_filename(path)

        if parsed is None:

            continue

        if parsed["model"] == model:

            exact_candidates.append(path)



    if len(exact_candidates) == 1:

        return exact_candidates[0]



    if len(exact_candidates) == 0:

        # Secondary strict-pattern fallback. Because an underscore immediately

        # follows the model name, CESM2 will not match CESM2-WACCM.

        strict = sorted(

            equal_dir.glob(f"{model}_r*i*p*f*_*_equal_warming.nc")

        )

        if len(strict) == 1:

            return strict[0]

        if len(strict) == 0:

            raise FileNotFoundError(

                f"No equal-warming diagnostic found for exact model "

                f"'{model}' in {equal_dir}"

            )

        exact_candidates = strict



    raise RuntimeError(

        f"Multiple equal-warming files found for exact model '{model}':\n  "

        + "\n  ".join(str(p) for p in exact_candidates)

        + "\nThe plotting script needs one primary-member file per model."

    )





def get_lat_lon(ds):

    lat_name = find_coord(ds, "lat")

    lon_name = find_coord(ds, "lon")

    return (

        np.asarray(ds[lat_name].values, dtype=float),

        np.asarray(ds[lon_name].values, dtype=float),

        lat_name,

        lon_name,

    )





def broadcast_lat_lon(lat, lon, shape):

    if lat.ndim == 1 and lon.ndim == 1:

        if shape != (lat.size, lon.size):

            raise ValueError(

                f"Spatial field shape {shape} does not match lat/lon lengths "

                f"{lat.size} x {lon.size}"

            )

        lon2, lat2 = np.meshgrid(lon, lat)

        return lat2, lon2



    if lat.shape == shape and lon.shape == shape:

        return lat, lon



    raise ValueError(

        f"Could not broadcast lat/lon shapes {lat.shape}, {lon.shape} "

        f"to spatial field {shape}"

    )





def approximate_area_from_lat(lat2):

    return np.cos(np.deg2rad(lat2))





def resolve_land_weights(ds, spatial_shape):

    """

    Return land-area-like relative weights on the field grid.



    Preference:

      1. saved land-area / analysis weights

      2. areacella * fractional land fraction, retaining sftlf >= 50%

      3. cos(latitude) * land fraction

      4. cos(latitude) fallback

    """

    lat, lon, _, _ = get_lat_lon(ds)

    lat2, _ = broadcast_lat_lon(lat, lon, spatial_shape)



    wname = find_data_var(

        ds, WEIGHT_CANDIDATES,

        semantic_terms=("land area",),

        required=False,

    )

    if wname is not None:

        w = np.asarray(ds[wname].squeeze(drop=True).values, dtype=float)

        if w.shape == spatial_shape:

            return w



    aname = find_data_var(

        ds, AREA_CANDIDATES,

        semantic_terms=("cell area",),

        required=False,

    )

    lname = find_data_var(

        ds, LANDFRAC_CANDIDATES,

        semantic_terms=("land fraction",),

        required=False,

    )



    area = None

    if aname is not None:

        candidate = np.asarray(ds[aname].squeeze(drop=True).values, dtype=float)

        if candidate.shape == spatial_shape:

            area = candidate



    lf = None

    if lname is not None:

        candidate = np.asarray(ds[lname].squeeze(drop=True).values, dtype=float)

        if candidate.shape == spatial_shape:

            lf = candidate



    if lf is not None:

        if np.nanmax(lf) <= 1.5:

            lf_pct = 100.0 * lf

            lf_frac = lf

        else:

            lf_pct = lf

            lf_frac = lf / 100.0



    if area is not None and lf is not None:

        return np.where(lf_pct >= 50.0, area * lf_frac, np.nan)



    if area is not None:

        return area



    base = approximate_area_from_lat(lat2)

    if lf is not None:

        return np.where(lf_pct >= 50.0, base * lf_frac, np.nan)



    return base





def standardize_shift_field(ds, var_name):

    da = ds[var_name].squeeze(drop=True)

    shift_name = find_coord(ds, "shift")



    if shift_name in da.dims:

        shift_dim = shift_name

    elif ds[shift_name].ndim == 1 and ds[shift_name].dims[0] in da.dims:

        shift_dim = ds[shift_name].dims[0]

    else:

        raise ValueError(

            f"{var_name} does not contain the shift dimension. "

            f"dims={da.dims}, shift coord={shift_name}"

        )



    shifts = np.asarray(ds[shift_name].values, dtype=float)

    da = da.transpose(shift_dim, ...)

    arr = np.asarray(da.values, dtype=float)



    if arr.ndim != 3:

        raise ValueError(

            f"{var_name} must resolve to shift x spatial-y x spatial-x; "

            f"got dims={da.dims}, shape={arr.shape}"

        )



    return shifts, arr





def weighted_median(values, weights):

    values = np.asarray(values, dtype=float).ravel()

    weights = np.asarray(weights, dtype=float).ravel()



    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)

    if not np.any(valid):

        return np.nan



    v = values[valid]

    w = weights[valid]



    order = np.argsort(v)

    v = v[order]

    w = w[order]



    c = np.cumsum(w)

    return float(v[np.searchsorted(c, 0.5 * c[-1], side="left")])






def nice_upper_limit(values, step=1.0, percentile=98.0):
    """Return a rounded robust upper limit for a linear colour scale."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("No finite values available for colour-scale calculation.")

    raw = float(np.nanpercentile(values, percentile))
    if raw <= 0:
        return float(step)
    return float(step * np.ceil(raw / step))


def colorbar_extend(values, vmax):
    """Return 'max' only when represented values exceed the plotted maximum."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size and np.nanmax(values) > vmax:
        return "max"
    return "neither"


def aggregate_5deg(field, lat, lon, weights):

    """

    Native cell-centre binning to 5-degree equal-angle cells using land-area

    weights, matching the main-analysis aggregation convention.

    """

    field = np.asarray(field, dtype=float)

    weights = np.asarray(weights, dtype=float)

    lat2, lon2 = broadcast_lat_lon(lat, lon, field.shape)



    lon360 = np.mod(lon2, 360.0)



    iy = np.floor((lat2 + 90.0) / COMMON_DEG).astype(int)

    ix = np.floor(lon360 / COMMON_DEG).astype(int)



    good = (

        np.isfinite(field)

        & np.isfinite(weights)

        & (weights > 0)

        & np.isfinite(lat2)

        & np.isfinite(lon2)

        & (iy >= 0)

        & (iy < len(COMMON_LAT))

        & (ix >= 0)

        & (ix < len(COMMON_LON))

    )



    out = np.full((len(COMMON_LAT), len(COMMON_LON)), np.nan, dtype=float)

    if not np.any(good):

        return out



    flat_bin = iy[good] * len(COMMON_LON) + ix[good]

    w = weights[good]

    v = field[good]



    nbin = len(COMMON_LAT) * len(COMMON_LON)



    num = np.bincount(flat_bin, weights=w * v, minlength=nbin)

    den = np.bincount(flat_bin, weights=w, minlength=nbin)



    valid = den > 0

    flat = np.full(nbin, np.nan, dtype=float)

    flat[valid] = num[valid] / den[valid]



    return flat.reshape(len(COMMON_LAT), len(COMMON_LON))





def extract_model_equalwarming(path):

    with xr.open_dataset(path) as ds:

        total_name = find_data_var(

            ds,

            TOTAL_CANDIDATES,

            semantic_terms=("EHD response", "burden response", "total response"),

        )

        expansion_name = find_data_var(

            ds,

            EXPANSION_CANDIDATES,

            semantic_terms=("recruitment", "exceedance expansion"),

        )

        intens_name = find_data_var(

            ds,

            INTENSIFICATION_CANDIDATES,

            semantic_terms=("intensification",),

        )



        shifts_t, total = standardize_shift_field(ds, total_name)

        shifts_x, expansion = standardize_shift_field(ds, expansion_name)

        shifts_i, intensification = standardize_shift_field(ds, intens_name)



        if not (

            np.allclose(shifts_t, shifts_x, equal_nan=True)

            and np.allclose(shifts_t, shifts_i, equal_nan=True)

        ):

            raise ValueError(f"Shift coordinates differ among variables in {path}")



        lat, lon, _, _ = get_lat_lon(ds)

        weights = resolve_land_weights(ds, total.shape[1:])



    total_global = np.array(

        [weighted_median(field, weights) for field in total]

    )

    expansion_global = np.array(

        [weighted_median(field, weights) for field in expansion]

    )

    intens_global = np.array(

        [weighted_median(field, weights) for field in intensification]

    )



    k = int(np.argmin(np.abs(shifts_t - TARGET_SHIFT)))

    if abs(shifts_t[k] - TARGET_SHIFT) > 1e-6:

        raise ValueError(

            f"{path} has no exact +{TARGET_SHIFT:g} degC shift; "

            f"available shifts are {shifts_t}"

        )



    total_1c = aggregate_5deg(total[k], lat, lon, weights)

    expansion_1c = aggregate_5deg(expansion[k], lat, lon, weights)



    return {

        "shift": shifts_t,

        "total_global": total_global,

        "expansion_global": expansion_global,

        "intens_global": intens_global,

        "total_1c": total_1c,

        "expansion_1c": expansion_1c,

    }





# =============================================================================

# MAP PLOTTING

# =============================================================================



def _cyclic(field):

    cyc, lon_cyc = add_cyclic_point(field, coord=COMMON_LON)

    return cyc, lon_cyc





def plot_map(
    ax,
    field,
    support_count,
    *,
    title,
    cmap,
    vmin,
    vmax,
    cbar_label="",
    add_colorbar=True,
    extend="neither",
):
    ax.set_global()

    insufficient = (support_count > 0) & (support_count < MIN_MODELS)
    if np.any(insufficient):
        grey = np.where(insufficient, 1.0, np.nan)
        grey_c, lon_g = _cyclic(grey)

        ax.pcolormesh(
            lon_g,
            COMMON_LAT,
            grey_c,
            transform=ccrs.PlateCarree(),
            shading="auto",
            cmap=mpl.colors.ListedColormap([INSUFFICIENT_GREY]),
            vmin=0,
            vmax=1,
            zorder=1,
        )

    shown = np.where(support_count >= MIN_MODELS, field, np.nan)
    field_c, lon_c = _cyclic(shown)

    mesh = ax.pcolormesh(
        lon_c,
        COMMON_LAT,
        field_c,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        zorder=2,
    )

    ax.coastlines(linewidth=0.45, color="0.25", zorder=3)
    ax.set_title(title, pad=4)

    if add_colorbar:
        cbar = plt.colorbar(
            mesh,
            ax=ax,
            orientation="horizontal",
            pad=0.045,
            fraction=0.05,
            aspect=28,
            extend=extend,
        )
        cbar.set_label(cbar_label, labelpad=2)
        cbar.ax.tick_params(labelsize=6.5, length=2.0)

    return mesh


# =============================================================================

# MAIN

# =============================================================================



def parse_args():

    p = argparse.ArgumentParser(description=__doc__)



    p.add_argument(

        "--common",

        type=Path,

        default=COMMON_DEFAULT,

        help="Common-grid predictor NetCDF.",

    )

    p.add_argument(

        "--equal-dir",

        type=Path,

        default=EQUAL_DIR_DEFAULT,

        help="Directory containing per-model equal-warming NetCDF files.",

    )

    p.add_argument(

        "--out",

        type=Path,

        default=OUT_DEFAULT,

        help="Output basename without extension.",

    )



    return p.parse_args()





def main():

    args = parse_args()

    set_style()



    if not args.common.exists():

        raise FileNotFoundError(

            f"Missing common-grid predictor file: {args.common}"

        )



    if not args.equal_dir.exists():

        raise FileNotFoundError(

            f"Missing equal-warming directory: {args.equal_dir}"

        )



    models, r1, lat_hist, lon_hist = load_historical_r1(args.common)



    if (

        lat_hist.shape != COMMON_LAT.shape

        or lon_hist.shape != COMMON_LON.shape

        or not np.allclose(lat_hist, COMMON_LAT, atol=1e-6)

        or not np.allclose(np.mod(lon_hist, 360.0), COMMON_LON, atol=1e-6)

    ):

        raise ValueError(

            "Historical R1 grid differs from the expected 5-degree common grid. "

            f"lat shape={lat_hist.shape}, lon shape={lon_hist.shape}"

        )



    print(f"Loading equal-warming diagnostics for {len(models)} models...")



    records = []



    for n, model in enumerate(models, start=1):

        path = model_file(args.equal_dir, model)

        print(f"  [{n:02d}/{len(models):02d}] {model}: {path}")



        rec = extract_model_equalwarming(path)

        rec["model"] = model

        records.append(rec)



    shifts = records[0]["shift"]



    for rec in records[1:]:

        if not np.allclose(rec["shift"], shifts, equal_nan=True):

            raise ValueError(

                f"Shift grid mismatch for {rec['model']}: "

                f"{rec['shift']} vs {shifts}"

            )



    # -------------------------------------------------------------------------

    # Panel a

    # -------------------------------------------------------------------------



    r1_support = np.sum(np.isfinite(r1), axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="All-NaN slice encountered",
            category=RuntimeWarning,
        )
        r1_iqr = (
            np.nanpercentile(r1, 75, axis=0)
            - np.nanpercentile(r1, 25, axis=0)
        )



    # -------------------------------------------------------------------------

    # Panels b/c

    # -------------------------------------------------------------------------



    total_1c = np.stack(

        [r["total_1c"] for r in records],

        axis=0,

    )



    expansion_1c = np.stack(

        [r["expansion_1c"] for r in records],

        axis=0,

    )



    total_support = np.sum(

        np.isfinite(total_1c),

        axis=0,

    )



    expansion_support = np.sum(

        np.isfinite(expansion_1c),

        axis=0,

    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="All-NaN slice encountered",
            category=RuntimeWarning,
        )
        total_iqr = (
            np.nanpercentile(total_1c, 75, axis=0)
            - np.nanpercentile(total_1c, 25, axis=0)
        )

        expansion_iqr = (
            np.nanpercentile(expansion_1c, 75, axis=0)
            - np.nanpercentile(expansion_1c, 25, axis=0)
        )

    # -------------------------------------------------------------------------
    # Robust linear colour scales for panels a--c
    # -------------------------------------------------------------------------

    r1_for_scale = r1_iqr[
        (r1_support >= MIN_MODELS) & np.isfinite(r1_iqr)
    ]
    r1_iqr_vmax = nice_upper_limit(
        r1_for_scale,
        step=1.0,
        percentile=MAP_UPPER_PERCENTILE,
    )
    r1_extend = colorbar_extend(r1_for_scale, r1_iqr_vmax)

    total_for_scale = total_iqr[
        (total_support >= MIN_MODELS) & np.isfinite(total_iqr)
    ]
    expansion_for_scale = expansion_iqr[
        (expansion_support >= MIN_MODELS) & np.isfinite(expansion_iqr)
    ]

    # One pooled scale keeps panels b and c quantitatively comparable.
    spread_for_scale = np.concatenate(
        [total_for_scale.ravel(), expansion_for_scale.ravel()]
    )
    spread_vmax = nice_upper_limit(
        spread_for_scale,
        step=1.0,
        percentile=MAP_UPPER_PERCENTILE,
    )
    spread_extend = colorbar_extend(spread_for_scale, spread_vmax)




    # -------------------------------------------------------------------------

    # Panels d/e

    # -------------------------------------------------------------------------



    total_global = np.stack(

        [r["total_global"] for r in records],

        axis=0,

    )



    expansion_global = np.stack(

        [r["expansion_global"] for r in records],

        axis=0,

    )



    intens_global = np.stack(

        [r["intens_global"] for r in records],

        axis=0,

    )



    total_med = np.nanmedian(

        total_global,

        axis=0,

    )



    total_q25 = np.nanpercentile(

        total_global,

        25,

        axis=0,

    )



    total_q75 = np.nanpercentile(

        total_global,

        75,

        axis=0,

    )



    expansion_med = np.nanmedian(

        expansion_global,

        axis=0,

    )



    intens_med = np.nanmedian(

        intens_global,

        axis=0,

    )



    # -------------------------------------------------------------------------

    # Figure

    # -------------------------------------------------------------------------



    fig = plt.figure(figsize=(11.4, 7.2))



    gs = fig.add_gridspec(

        2,

        6,

        height_ratios=[1.00, 1.05],

        left=0.055,

        right=0.985,

        bottom=0.085,

        top=0.965,

        wspace=0.75,

        hspace=0.35,

    )



    projection = ccrs.Robinson()



    ax_a = fig.add_subplot(

        gs[0, 0:2],

        projection=projection,

    )



    ax_b = fig.add_subplot(

        gs[0, 2:4],

        projection=projection,

    )



    ax_c = fig.add_subplot(

        gs[0, 4:6],

        projection=projection,

    )



    ax_d = fig.add_subplot(

        gs[1, 0:3],

    )



    ax_e = fig.add_subplot(

        gs[1, 3:6],

    )
    mesh_a = plot_map(
        ax_a,
        r1_iqr,
        r1_support,
        title="Historical near-threshold spread",
        cmap="Reds",
        vmin=0,
        vmax=r1_iqr_vmax,
        cbar_label=r"Intermodel IQR of $R_1$ (percentage points)",
        add_colorbar=True,
        extend=r1_extend,
    )

    panel_label(ax_a, "a")


    mesh_b = plot_map(
        ax_b,
        total_iqr,
        total_support,
        title=r"$+1^\circ$C EHD-response spread",
        cmap="Reds",
        vmin=0,
        vmax=spread_vmax,
        add_colorbar=False,
    )

    panel_label(ax_b, "b")


    mesh_c = plot_map(
        ax_c,
        expansion_iqr,
        expansion_support,
        title=r"$+1^\circ$C exceedance-expansion spread",
        cmap="Reds",
        vmin=0,
        vmax=spread_vmax,
        add_colorbar=False,
    )

    panel_label(ax_c, "c")

    # Shared colourbar: panels b and c are directly comparable in physical units.
    cbar_bc = fig.colorbar(
        mesh_b,
        ax=[ax_b, ax_c],
        orientation="horizontal",
        pad=0.045,
        fraction=0.05,
        aspect=45,
        extend=spread_extend,
    )
    cbar_bc.set_label(
        r"Intermodel IQR ($^\circ$C d)",
        labelpad=2,
    )
    cbar_bc.ax.tick_params(labelsize=6.5, length=2.0)



    # Panel d

    for row in total_global:

        ax_d.plot(

            shifts,

            row,

            color="0.78",

            lw=0.75,

            alpha=0.70,

            zorder=1,

        )



    ax_d.fill_between(

        shifts,

        total_q25,

        total_q75,

        facecolor="0.88",

        edgecolor="none",

        alpha=0.9,

        label="Intermodel IQR",

        zorder=2,

    )



    ax_d.plot(

        shifts,

        total_med,

        color=BLACK,

        marker="o",

        ms=3.4,

        lw=1.6,

        label="Multimodel median",

        zorder=3,

    )



    ax_d.set_xlabel(

        r"Uniform warming shift ($^\circ$C)"

    )



    ax_d.set_ylabel(

        r"Global-land median $\Delta B$ ($^\circ$C d)"

    )



    ax_d.set_title(

        "Identical warming, different burden"

    )



    ax_d.set_xlim(

        float(np.nanmin(shifts)),

        float(np.nanmax(shifts)),

    )



    ax_d.set_ylim(bottom=0)



    ax_d.legend(

        frameon=False,

        loc="upper left",

    )



    clean_axis(ax_d)

    panel_label(ax_d, "d")



    # Panel e

    ax_e.plot(

        shifts,

        total_med,

        color=BLACK,

        marker="o",

        ms=3.4,

        lw=1.7,

        label=r"Total $\Delta B$",

    )



    ax_e.plot(

        shifts,

        expansion_med,

        color=ORANGE,

        marker="o",

        ms=3.2,

        lw=1.6,

        label=r"Exceedance expansion $X$",

    )



    ax_e.plot(

        shifts,

        intens_med,

        color=BLUE,

        marker="o",

        ms=3.0,

        lw=1.5,

        ls="--",

        label=r"Intensification $I$",

    )



    ax_e.set_xlabel(

        r"Uniform warming shift ($^\circ$C)"

    )



    ax_e.set_ylabel(

        r"Global-land median contribution ($^\circ$C d)"

    )



    ax_e.set_title(
        "Exceedance expansion creates nonlinearity"
    )



    ax_e.set_xlim(

        float(np.nanmin(shifts)),

        float(np.nanmax(shifts)),

    )



    ax_e.set_ylim(bottom=0)



    ax_e.legend(

        frameon=False,

        loc="upper left",

    )



    clean_axis(ax_e)

    panel_label(ax_e, "e")



    # -------------------------------------------------------------------------

    # QA

    # -------------------------------------------------------------------------



    closure = (

        total_global

        - (expansion_global + intens_global)

    )



    max_closure = float(

        np.nanmax(np.abs(closure))

    )



    k1 = int(

        np.argmin(np.abs(shifts - 1.0))

    )



    k4 = int(

        np.argmin(np.abs(shifts - 4.0))

    )



    print(
        f"Panel-a R1 IQR colour scale: 0--{r1_iqr_vmax:.1f} percentage points "
        f"({MAP_UPPER_PERCENTILE:g}th-percentile robust limit; extend={r1_extend})"
    )
    print(
        f"Panels-b/c shared colour scale: 0--{spread_vmax:.1f} degC d "
        f"({MAP_UPPER_PERCENTILE:g}th-percentile pooled robust limit; "
        f"extend={spread_extend})"
    )

    print("\n" + "=" * 78)



    print(

        "COMBINED HISTORICAL-STRUCTURE / "

        "EQUAL-WARMING FIGURE"

    )



    print("=" * 78)



    print(

        f"Models: {len(models)}"

    )



    print(

        "Historical R1 median IQR across represented cells: "

        f"{np.nanmedian(r1_iqr[r1_support >= MIN_MODELS]):.3f} "

        "percentage points"

    )



    print(

        "+1 C median total-response IQR: "

        f"{np.nanmedian(total_iqr[total_support >= MIN_MODELS]):.3f} "

        "degC d"

    )



    print(

        "+1 C median expansion IQR: "

        f"{np.nanmedian(expansion_iqr[expansion_support >= MIN_MODELS]):.3f} "

        "degC d"

    )



    print(

        f"At +1 C: total={total_med[k1]:.3f}, "

        f"X={expansion_med[k1]:.3f}, "

        f"I={intens_med[k1]:.3f} degC d"

    )



    if abs(shifts[k4] - 4.0) < 1e-6:

        print(

            f"At +4 C: total={total_med[k4]:.3f}, "

            f"X={expansion_med[k4]:.3f}, "

            f"I={intens_med[k4]:.3f} degC d"

        )



    print(

        "Max |DeltaB - (I + X)| across model curves: "

        f"{max_closure:.3e} degC d"

    )



    args.out.parent.mkdir(

        parents=True,

        exist_ok=True,

    )



    png = args.out.with_suffix(".png")

    pdf = args.out.with_suffix(".pdf")



    fig.savefig(

        png,

        dpi=600,

    )



    fig.savefig(

        pdf,

    )



    plt.close(fig)



    print(

        f"\nSaved:\n  {png}\n  {pdf}"

    )





if __name__ == "__main__":

    main()
