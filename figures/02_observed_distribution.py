#!/usr/bin/env python3

"""

Combined-paper Figure 2 — historical temperature-distribution structure and

exceedance expansion.



Run from the observational project root:

    python3 scripts/24_figure2_distribution_structure.py



Inputs

------

data/derived/europe_reference_diagnostics_v31_strict_europe.nc



The script reads the native-grid E-OBS diagnostics for panels a-c. The current

diagnostics file stores R1 and the exact first-degree expansion X1 but not C1;

C1 is recovered exactly from X1 = 92*R1*C1. Panels d-e use the exact summary

statistics already reported by the observational analysis.



Terminology

-----------

The numerical quantity previously named "recruitment potential" is unchanged.

In the combined paper it is called first-degree exceedance expansion, X1:

    X1 = 92 * R1 * C1.



Panels

------

a  First-degree exceedance expansion across Europe

b  Joint R1-C1 distribution with constant-X1 curves

c  Sources of spatial variation in log(X1)

d  Near-threshold occupancy and deeper expansion

e  Selected warm-tail descriptors and the independent R1 signal



Outputs

-------

outputs/main_figures/figure2_distribution_structure.pdf

outputs/main_figures/figure2_distribution_structure.png

"""



from __future__ import annotations



import argparse

from pathlib import Path



import matplotlib as mpl

import matplotlib.pyplot as plt

from matplotlib.colors import LogNorm

from matplotlib.gridspec import GridSpec

import numpy as np

import xarray as xr





# Numerical results are loaded from workflow outputs at execution time.
# No manuscript coefficients are embedded in this plotting script.
SPATIAL_COMPONENTS = {}
DEEPER_EXPANSION_RHO = np.array([], dtype=float)
DEEPER_LABELS = [r"$+1\rightarrow+2$", r"$+2\rightarrow+3$", r"$+3\rightarrow+4$"]
DESCRIPTOR_LABELS = [r"$R_1$ (raw)", "P95–P50 span", "JJA standard deviation", r"$R_1$ (joint partial)"]
DESCRIPTOR_RHO = np.array([], dtype=float)


def load_computed_statistics(root: Path):
    """Use exactly the upstream data products, fail if anything is missing."""
    import pandas as pd
    decomposition_path = root / 'outputs/recruitment_potential/occupancy_proximity_decomposition.csv'
    persistence_path = root / 'outputs/subthreshold_persistence/block_persistence_correlations.csv'
    descriptors_path = root / 'outputs/supplement/figureS2_descriptor_correlations.csv'
    partial_path = root / 'outputs/supplement/figureS2_partial_rank_results.csv'
    for path in (decomposition_path, persistence_path, descriptors_path, partial_path):
        if not path.is_file():
            raise FileNotFoundError(f"Figure 2 requires generated analysis file: {path}")
    d = pd.read_csv(decomposition_path).set_index('component')
    def contribution(key):
        return float(d.loc[key, 'fraction_of_var_log_RP1'])
    spatial = {
        r"Occupancy, $\log R_1$": contribution('occupancy_var_log_R1'),
        r"Crossing depth, $\log C_1$": contribution('proximity_var_log_C1'),
        'Covariance': contribution('occupancy_proximity_covariance'),
    }
    if not np.isclose(sum(spatial.values()), 1, atol=1e-5):
        raise ValueError(f"Figure 2 variance contributions do not sum to 1: {spatial}")
    persistence = pd.read_csv(persistence_path)
    deeper = []
    for band in ('1_to_2C','2_to_3C','3_to_4C'):
        f = persistence[(persistence.band == band) & (persistence.outcome == 'recruitment')]
        if len(f) != 1:
            raise ValueError(f"Expected exactly one expansion correlation for {band}; got {len(f)}")
        deeper.append(float(f.iloc[0]['spearman_rho_with_reference_R1']))
    descriptor = pd.read_csv(descriptors_path).set_index('descriptor')
    def value(key): return float(descriptor.loc[key,'spearman_rho_with_Q1_to_2'])
    partial = pd.read_csv(partial_path)
    jointly = partial[partial['controls'].fillna('').str.contains('jja_std_degC') &
                      partial['controls'].fillna('').str.contains('p95_minus_p50_degC') &
                      partial['controls'].fillna('').str.contains('shift_ratio_bekris')]
    if len(jointly) != 1:
        raise ValueError('Expected exactly one joint partial-rank estimate')
    vals = [value('r_1C'), value('p95_minus_p50_degC'),
            value('jja_std_degC'), float(jointly.iloc[0]['partial_spearman_rho'])]
    return spatial, np.asarray(deeper), np.asarray(vals)


# Restrained colour-blind-friendly palette, consistent with new Fig. 1.

BLUE = "#3B6FB6"

ORANGE = "#D9792B"

GREEN = "#4B8B5A"

GREY = "#6F6F6F"

LIGHT_GREY = "#D9D9D9"

DARK_GREY = "#404040"





# -----------------------------------------------------------------------------

# Helpers

# -----------------------------------------------------------------------------



def first_existing(ds: xr.Dataset, names: list[str], label: str) -> xr.DataArray:

    for name in names:

        if name in ds:

            return ds[name]

    raise KeyError(

        f"Could not find {label}. Tried: {', '.join(names)}\n"

        f"Available variables: {', '.join(ds.data_vars)}"

    )





def clean_axis(ax):

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)

    ax.tick_params(top=False, right=False)





def panel_label(ax, label, x=-0.14, y=1.055):

    ax.text(

        x, y, label,

        transform=ax.transAxes,

        ha="left", va="bottom",

        fontsize=9.0,

        fontweight="bold",

        clip_on=False,

    )





def bold_axis_labels(ax):

    ax.xaxis.label.set_fontweight("bold")

    ax.yaxis.label.set_fontweight("bold")

    ax.title.set_fontweight("bold")





def area_weight_field(da: xr.DataArray) -> xr.DataArray:

    """Cos(latitude) weights broadcast to a 2-D latitude-longitude field."""

    if "latitude" not in da.coords:

        raise KeyError("Expected a 'latitude' coordinate in diagnostics dataset")

    w_lat = xr.DataArray(

        np.cos(np.deg2rad(da.latitude.values.astype(float))),

        coords={"latitude": da.latitude},

        dims=("latitude",),

    )

    return w_lat.broadcast_like(da)





def weighted_joint_hist(x, y, w, x_edges, y_edges):

    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)

    x = x[finite]

    y = y[finite]

    w = w[finite]

    w = w / np.sum(w)

    hist, xe, ye = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=w)

    return hist.T, xe, ye





def percentile_limits(values, lo=1.0, hi=99.0, pad_fraction=0.05):

    values = np.asarray(values, dtype=float)

    values = values[np.isfinite(values)]

    qlo, qhi = np.nanpercentile(values, [lo, hi])

    span = max(qhi - qlo, 1e-12)

    return qlo - pad_fraction * span, qhi + pad_fraction * span





def load_boundaries(path):

    """Load the same Natural Earth country layer used by the original map workflow."""

    path = Path(path)

    if not path.exists():

        print(f"Boundary file not found; continuing without overlay: {path}")

        return None

    try:

        import geopandas as gpd

        gdf = gpd.read_file(f"zip://{path.resolve()}")

        if gdf.crs is None:

            gdf = gdf.set_crs("EPSG:4326")

        else:

            gdf = gdf.to_crs("EPSG:4326")

        return gdf

    except Exception as exc:

        print(f"Boundary overlay skipped: {exc}")

        return None





def plot_boundaries(ax, countries, extent):

    if countries is None:

        return

    west, east, south, north = extent

    try:

        subset = countries.cx[west:east, south:north]

        subset.boundary.plot(

            ax=ax,

            linewidth=0.35,

            edgecolor="0.35",

            alpha=0.65,

            zorder=4,

        )

    except Exception as exc:

        print(f"Boundary plotting skipped: {exc}")





# -----------------------------------------------------------------------------

# Main

# -----------------------------------------------------------------------------



def main():

    p = argparse.ArgumentParser()

    p.add_argument(

        "--diagnostics",

        default="data/derived/europe_reference_diagnostics_v31_strict_europe.nc",

    )

    p.add_argument(

        "--output-prefix",

        default="outputs/main_figures/figure2_distribution_structure",

    )

    # Panel-a map options: retained from the original native-grid Figure 2 logic.

    p.add_argument(

        "--natural-earth-cache",

        default="data/boundaries/ne_50m_admin_0_countries.zip",

    )

    p.add_argument("--west", type=float, default=-12.0)

    p.add_argument("--east", type=float, default=42.0)

    p.add_argument("--south", type=float, default=34.0)

    p.add_argument("--north", type=float, default=72.5)

    p.add_argument("--dpi", type=int, default=600)

    args = p.parse_args()

    global SPATIAL_COMPONENTS, DEEPER_EXPANSION_RHO, DESCRIPTOR_RHO
    SPATIAL_COMPONENTS, DEEPER_EXPANSION_RHO, DESCRIPTOR_RHO = load_computed_statistics(Path.cwd())




    diagnostic_path = Path(args.diagnostics)

    if not diagnostic_path.exists():

        raise FileNotFoundError(

            f"Diagnostics file not found: {diagnostic_path}\n"

            "Run the existing observational diagnostics workflow first."

        )



    out = Path(args.output_prefix)

    out.parent.mkdir(parents=True, exist_ok=True)



    ds = xr.open_dataset(diagnostic_path)



    # Panel-a geographic framing follows the original native-grid map logic.

    countries = load_boundaries(args.natural_earth_cache)

    extent = (

        float(args.west),

        float(args.east),

        float(args.south),

        float(args.north),

    )

    mid_lat = 0.5 * (args.south + args.north)



    # Existing workflow names R1 'reservoir_1p0C'. Alternatives are included so

    # this survives minor naming differences between observational snapshots.

    r1 = first_existing(

        ds,

        [

            "reservoir_1p0C",

            "reservoir_1C",

            "r_1C",

            "R1",

            "r1",

        ],

        "near-threshold occupancy R1",

    ).astype(float)



    # In the current strict-Europe diagnostics file C1 is not stored explicitly.

    # The exact first-degree expansion is stored as recruitment_0_to_1C, so we

    # recover C1 from the identity X1 = 92 * R1 * C1. This is algebraically

    # identical to the quantity used in the manuscript analysis and avoids any

    # approximation from binning or plotting.

    x1 = first_existing(

        ds,

        [

            "recruitment_0_to_1C",

            "recruitment_0_to_1p0C",

            "rp_1C_degCday",

            "RP1",

            "X1",

        ],

        "first-degree exceedance expansion X1",

    ).astype(float)



    # reservoir_1p0C is stored as a fraction in the current workflow

    # (European median \~0.0413). Keep a defensive conversion for older snapshots

    # that may have stored percentages instead.

    r1_check = np.asarray(r1.values, dtype=float)

    r1_med_raw = np.nanmedian(r1_check[np.isfinite(r1_check)])

    if r1_med_raw > 0.5:

        print(

            "Detected R1 values that appear to be percentages; converting to fractions."

        )

        r1 = r1 / 100.0



    c1 = xr.where(r1 > 0, x1 / (92.0 * r1), np.nan)

    c1.name = "C1"



    if "analysis_mask" in ds:

        mask = ds["analysis_mask"] == 1

        r1 = r1.where(mask)

        x1 = x1.where(mask)

        c1 = c1.where(mask)



    x1.name = "X1"



    # -------------------------------------------------------------------------

    # Nature-style settings

    # -------------------------------------------------------------------------

    mpl.rcParams.update(

        {

            "font.family": "sans-serif",

            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],

            "font.size": 7.0,

            "axes.titlesize": 7.5,

            "axes.labelsize": 7.2,

            "xtick.labelsize": 6.5,

            "ytick.labelsize": 6.5,

            "legend.fontsize": 6.3,

            "axes.linewidth": 0.75,

            "xtick.major.width": 0.65,

            "ytick.major.width": 0.65,

            "xtick.major.size": 3.0,

            "ytick.major.size": 3.0,

            "xtick.direction": "out",

            "ytick.direction": "out",

            "legend.frameon": False,

            "pdf.fonttype": 42,

            "ps.fonttype": 42,

            "savefig.dpi": int(args.dpi),

        }

    )



    # Nature two-column width ~183 mm = 7.20 in.
    #
    # Use independent GridSpecs for the two rows. This lets panel a be slightly
    # wider than b/c (the geographic aspect otherwise makes it look smaller)
    # without distorting the balanced widths of panels d/e.
    fig = plt.figure(figsize=(7.20, 5.35))

    outer = GridSpec(
        2, 1,
        figure=fig,
        height_ratios=[1.0, 0.92],
        hspace=0.32,
    )

    top = outer[0, 0].subgridspec(
        1, 3,
        width_ratios=[1.20, 1.0, 1.0],
        wspace=0.72,
    )
    bottom = outer[1, 0].subgridspec(
        1, 2,
        width_ratios=[1.0, 1.0],
        wspace=0.42,
    )

    ax_a = fig.add_subplot(top[0, 0])
    ax_b = fig.add_subplot(top[0, 1])
    ax_c = fig.add_subplot(top[0, 2])
    ax_d = fig.add_subplot(bottom[0, 0])
    ax_e = fig.add_subplot(bottom[0, 1])



    # =========================================================================

    # a — First-degree exceedance expansion across Europe

    #     Map rendering follows the original native-grid Figure 2 logic.

    # =========================================================================

    x1_values = x1.values.astype(float)

    finite_x1 = x1_values[np.isfinite(x1_values)]

    vmin, vmax = np.nanpercentile(finite_x1, [2, 98])



    mesh = ax_a.pcolormesh(

        x1.longitude,

        x1.latitude,

        x1,

        shading="auto",

        cmap="Reds",

        vmin=vmin,

        vmax=vmax,

        rasterized=True,

    )



    # Same country-boundary overlay and geographic aspect used by the

    # original native-grid map script.

    plot_boundaries(ax_a, countries, extent)

    ax_a.set_xlim(args.west, args.east)

    ax_a.set_ylim(args.south, args.north)

    ax_a.set_aspect(1.0 / np.cos(np.deg2rad(mid_lat)))



    ax_a.set_xlabel(r"Longitude ($^\circ$E)", fontweight="bold")

    ax_a.set_ylabel(r"Latitude ($^\circ$N)", fontweight="bold")

    ax_a.set_title(

        "First-degree exceedance expansion",

        loc="left",

        pad=5,

        fontweight="bold",

    )



    # Keep the map colour bar compact and close to the panel so panel a reads
    # as one visual unit rather than a small map plus a detached colour bar.
    cb_a = fig.colorbar(
        mesh,
        ax=ax_a,
        orientation="vertical",
        pad=0.015,
        fraction=0.043,
        shrink=0.92,
        extend="both",
    )

    cb_a.set_label(r"$X_1$ ($^\circ$C d)", fontweight="bold")

    cb_a.ax.tick_params(labelsize=6.0)



    panel_label(ax_a, "a")



    # =========================================================================

    # b — Occupancy and crossing depth jointly determine expansion

    # =========================================================================

    r1_pct = 100.0 * r1.values.astype(float)

    c1_vals = c1.values.astype(float)

    weights = area_weight_field(r1).values.astype(float)



    valid = (

        np.isfinite(r1_pct)

        & np.isfinite(c1_vals)

        & np.isfinite(weights)

        & (r1_pct > 0)

        & (c1_vals > 0)

    )



    xlo, xhi = percentile_limits(r1_pct[valid], 0.5, 99.5, 0.03)

    ylo, yhi = percentile_limits(c1_vals[valid], 0.5, 99.5, 0.05)

    xlo = max(0.0, xlo)

    ylo = max(0.0, ylo)



    x_edges = np.linspace(xlo, xhi, 42)

    y_edges = np.linspace(ylo, yhi, 42)

    H, xe, ye = weighted_joint_hist(

        r1_pct.ravel(), c1_vals.ravel(), weights.ravel(), x_edges, y_edges

    )



    positive = H[H > 0]

    norm = LogNorm(vmin=max(np.nanpercentile(positive, 5), 1e-8), vmax=np.nanmax(positive))

    joint = ax_b.pcolormesh(

        xe, ye, H,

        shading="auto",

        cmap="Greys",

        norm=norm,

        rasterized=True,

    )

    cb_b = fig.colorbar(joint, ax=ax_b, pad=0.025, fraction=0.050)

    cb_b.set_label("Area-weighted density", fontweight="bold")

    cb_b.ax.tick_params(labelsize=6.0)



    # Curves of constant X1 = 92 R1 C1.

    r_curve = np.linspace(max(xlo, 0.15), xhi, 400)

    # Choose constants around the observed distribution; only plot portions that

    # lie inside the shown C1 range.

    for level in [1.0, 1.5, 2.0, 2.5, 3.0]:

        c_curve = level / (92.0 * (r_curve / 100.0))

        keep = (c_curve >= ylo) & (c_curve <= yhi)

        if np.any(keep):

            ax_b.plot(

                r_curve[keep], c_curve[keep],

                color=ORANGE,

                lw=0.75,

                ls="--",

                alpha=0.9,

            )

            # label near the first visible part when enough curve remains

            idx = np.flatnonzero(keep)

            if len(idx) > 8:

                j = idx[min(8, len(idx)-1)]

                ax_b.text(

                    r_curve[j], c_curve[j],

                    rf"{level:.1f}",

                    color=ORANGE,

                    fontsize=5.3,

                    ha="left", va="bottom",

                )



    # Median guides.

    w_valid = weights[valid]

    r_valid = r1_pct[valid]

    c_valid = c1_vals[valid]

    # weighted median helper

    def weighted_median(values, w):

        order = np.argsort(values)

        vv = values[order]

        ww = w[order]

        cs = np.cumsum(ww)

        return float(vv[np.searchsorted(cs, 0.5 * cs[-1])])



    r_med = weighted_median(r_valid, w_valid)

    c_med = weighted_median(c_valid, w_valid)

    ax_b.axvline(r_med, color=BLUE, lw=0.65, ls=":")

    ax_b.axhline(c_med, color=BLUE, lw=0.65, ls=":")



    ax_b.set_xlabel(r"Near-threshold occupancy, $R_1$ (% of JJA days)", fontweight="bold")

    ax_b.set_ylabel(r"Mean crossing depth, $C_1$ ($^\circ$C)", fontweight="bold")

    ax_b.set_title("Occupancy and crossing depth", loc="left", pad=5, fontweight="bold")

    clean_axis(ax_b)

    panel_label(ax_b, "b")



    # =========================================================================

    # c — Sources of spatial variation

    # =========================================================================

    c_labels = list(SPATIAL_COMPONENTS.keys())

    c_values = np.array(list(SPATIAL_COMPONENTS.values()), dtype=float)

    c_colors = [BLUE, ORANGE, GREY]

    xpos = np.arange(len(c_labels))



    ax_c.axhline(0, color=DARK_GREY, lw=0.7)

    bars = ax_c.bar(xpos, c_values, width=0.66, color=c_colors)

    ax_c.set_xticks(xpos)

    ax_c.set_xticklabels(

        ["Occupancy", "Crossing depth", "Covariance"],

        rotation=12,

        ha="right",

        rotation_mode="anchor",

    )

    #ax_c.set_ylabel(r"Normalized contribution to var[$\log X_1$]", fontweight="bold")
    ax_c.set_ylabel(r"Fractional contribution to spatial variance", fontweight="bold")

    ax_c.set_title("Sources of spatial variation", loc="left", pad=5, fontweight="bold")



    ylim_low = min(-0.18, float(np.min(c_values)) - 0.06)

    ylim_high = max(1.15, float(np.max(c_values)) + 0.10)

    ax_c.set_ylim(ylim_low, ylim_high)

    for bar, val in zip(bars, c_values):

        va = "bottom" if val >= 0 else "top"

        yoff = 0.025 if val >= 0 else -0.025

        ax_c.text(

            bar.get_x() + bar.get_width()/2,

            val + yoff,

            f"{val:.2f}",

            ha="center", va=va,

            fontsize=6.0,

            fontweight="bold",

        )

    clean_axis(ax_c)

    panel_label(ax_c, "c")



    # =========================================================================

    # d — Near-threshold occupancy and deeper expansion

    # =========================================================================

    dx = np.arange(3)

    ax_d.plot(

        dx,

        DEEPER_EXPANSION_RHO,

        color=BLUE,

        marker="o",

        ms=4.2,

        lw=1.5,

    )

    for x, y in zip(dx, DEEPER_EXPANSION_RHO):

        ax_d.text(

            x, y + 0.018,

            f"{y:.2f}",

            ha="center", va="bottom",

            fontsize=6.2,

            fontweight="bold",

        )



    ax_d.set_xticks(dx, DEEPER_LABELS)

    plt.setp(

        ax_d.get_xticklabels(),

        rotation=12,

        ha="right",

        rotation_mode="anchor",

    )

    ax_d.set_ylim(0.0, 1.0)

    ax_d.set_xlabel(r"Warming increment ($^\circ$C)", fontweight="bold")

    ax_d.set_ylabel(r"Spearman $\rho$ with reference $R_1$", fontweight="bold")

    ax_d.set_title("Near-threshold occupancy and deeper expansion", loc="left", pad=5, fontweight="bold")

    clean_axis(ax_d)

    panel_label(ax_d, "d", x=-0.10)



    # =========================================================================

    # e — Comparison with existing warm-tail descriptors

    # =========================================================================

    # Reverse plotting order so R1 raw appears at the top.

    y = np.arange(len(DESCRIPTOR_LABELS))[::-1]

    vals = DESCRIPTOR_RHO

    colors = [BLUE] * (len(DESCRIPTOR_LABELS) - 1) + [ORANGE]



    ax_e.axvline(0, color=DARK_GREY, lw=0.7)

    ax_e.barh(y, vals, height=0.62, color=colors)

    ax_e.set_yticks(y, DESCRIPTOR_LABELS)

    ax_e.set_xlim(-1.2, 1.0)

    ax_e.set_xlabel(r"Spearman association with $X_{1\rightarrow2}$", fontweight="bold")

    ax_e.set_title("Selected warm-tail descriptors", loc="left", pad=5, fontweight="bold")



    # Thin separator between raw associations and the joint partial R1 result.

    ax_e.axhline(0.5, color=LIGHT_GREY, lw=0.8)

    ax_e.text(

        0.98, 0.035,

        " ",

        transform=ax_e.transAxes,

        ha="right", va="bottom",

        fontsize=5.8,

        color=GREY,

    )



    for yy, value in zip(y, vals):

        if value >= 0:

            ax_e.text(value + 0.025, yy, f"{value:.2f}", ha="left", va="center", fontsize=5.8)

        else:

            ax_e.text(value - 0.025, yy, f"{value:.2f}", ha="right", va="center", fontsize=5.8)



    clean_axis(ax_e)

    panel_label(ax_e, "e", x=-0.10)



    # Ensure every axis label and every panel title is bold, including any label

    # set above without an explicit fontweight argument.

    for ax in [ax_a, ax_b, ax_c, ax_d, ax_e]:

        bold_axis_labels(ax)



    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.12, top=0.955)



    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")

    fig.savefig(out.with_suffix(".png"), dpi=int(args.dpi), bbox_inches="tight")

    plt.close(fig)



    print(f"Wrote {out.with_suffix('.pdf')}")

    print(f"Wrote {out.with_suffix('.png')}")

    print(f"Area-weighted medians from plotted native-grid diagnostics: R1={r_med:.3f}%, C1={c_med:.3f} °C")





if __name__ == "__main__":

    main()
