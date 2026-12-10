#!/usr/bin/env python3
"""Native-pairing validation of a fully crossed warming–distribution experiment.

PURPOSE
-------
The main-paper fully crossed factorial matrix is S_ij(g), at grid cell g, where
historical distribution i is paired with projected warming j.  The native
shift-driven response is the diagonal S_ii(g).

The three supplementary panels use CELL-WISE population variance/covariance,
followed by spatial aggregation of their NUMERATORS and DENOMINATORS using the
SAME fractional-land-area weights.  This is directly comparable in spatial
aggregation logic to the main Figure 6 sums-of-squares attribution, and is
DIFFERENT from taking intermodel variances of globally averaged model responses.

 a. Area-weighted mean cell-wise variance: native diagonal vs all 22x22 pairs.
 b. Native diagonal S_ii = grand + H_i + W_i + E_ii, with signed contributions
    Cov(H,S_ii)/Var(S_ii), Cov(W,S_ii)/Var(S_ii), Cov(E_diag,S_ii)/Var(S_ii).
 c. Actual future delta_B = (I+X) + D, with signed variance and covariance
    contributions Var(I+X), Var(D), 2Cov(I+X,D), divided by Var(delta_B).

All three partitions/variance comparisons use identical complete-cell support.
The 22 diagonal entries are *not* treated as independent replicates of the
484 constructed combinations. All partitions are descriptive, not ANOVA tests.

INPUTS (defaults preserve the existing project layout)
------------------------------------------------------
 diagnostics/crossed_counterfactual/Fig5_historical_shift_response_5deg.nc
     shift_response(model, shift, lat, lon)
 diagnostics/ensemble/Fig4_common_grid_future_decomposition.nc
     delta_mu(model, lat, lon), delta_B(model, lat, lon),
     intensification(model, lat, lon), recruitment(model, lat, lon),
     distribution_residual(model, lat, lon),
     contributing_land_weight(model, lat, lon) (optional).

Alternatively, specify --crossed-file FILE with an already calculated S_ij
cube. It must contain variable --crossed-var (default crossed_response) with
dimensions (model_hist, model_warming, lat, lon), or equivalent recognized
names. This is preferable if you have an exact, directly evaluated S_ij cube.

The default interpolation policy is intentionally STRICT: values outside the
shift response grid cause an error rather than silent np.interp endpoint
clamping. Use --out-of-range drop if you accept restricted geographical support;
--out-of-range clip reproduces endpoint clamping and is NOT recommended for a
scientific claim. For direct S_ij inputs, the policy is not relevant.

USAGE
-----
python Supp_variance_diagnostics_revised.py
python Supp_variance_diagnostics_revised.py --out-of-range drop
python Supp_variance_diagnostics_revised.py --crossed-file path/to/Sij.nc \
    --crossed-var crossed_response
python Supp_variance_diagnostics_revised.py --percent-closure-tol 1e-4
python Supp_variance_diagnostics_revised.py --weights-file my_land_weights.nc \
    --weights-var contributing_land_weight --require-land-weights
python Supp_variance_diagnostics_revised.py --help

OUTPUTS
-------
 figures/supplementary/Supp_variance_diagnostics_revised.{png,pdf}
 diagnostics/ensemble/Supp_native_vs_crossed_variance_revised.csv
 diagnostics/ensemble/Supp_native_factorial_partition.csv
 diagnostics/ensemble/Supp_shift_actual_variance_partition_revised.csv
 diagnostics/ensemble/Supp_variance_diagnostics_QA_revised.csv
 diagnostics/ensemble/Supp_variance_diagnostics_global_QA.txt

Only script logic can be verified without the two input NetCDF datasets. No
claims about resulting numerical values should be made until they are run.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


REGIONS = [
    ("Global", -90., 90.0001),
    ("90–60°S", -90., -60.),
    ("60–30°S", -60., -30.),
    ("30°S–0°", -30., 0.),
    ("0–30°N", 0., 30.),
    ("30–60°N", 30., 60.),
    ("60–90°N", 60., 90.0001),
]

COLORS = {
    "native": "#4D4D4D", "crossed": "#56B4E9",
    "historical": "#0072B2", "warming": "#D55E00",
    "interaction": "#7A7A7A", "shift": "#009E73",
    "residual": "#7E57C2", "covariance": "#7A7A7A",
}


def cli():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--response-file", type=Path, default=Path(
        "diagnostics/crossed_counterfactual/Fig5_historical_shift_response_5deg.nc"))
    p.add_argument("--common-file", type=Path, default=Path(
        "diagnostics/ensemble/Fig4_common_grid_future_decomposition.nc"))
    p.add_argument("--crossed-file", type=Path, default=None,
                   help="Optional existing full S_ij NetCDF; overrides response-curve interpolation")
    p.add_argument("--crossed-var", default="crossed_response",
                   help="Variable name of the full crossed matrix when --crossed-file is used")
    p.add_argument("--out-of-range", choices=["error", "drop", "clip"], default="error",
                   help="Handling of warming beyond response-curve shift range")
    p.add_argument("--figure-dir", type=Path, default=Path("figures/supplementary"))
    p.add_argument("--output-dir", type=Path, default=Path("diagnostics/ensemble"))
    p.add_argument("--dpi", type=int, default=450)
    p.add_argument("--closure-tol", type=float, default=1.e-3,
                   help="Maximum allowed absolute delta_B - (I+X+D), in °C days")
    p.add_argument("--percent-closure-tol", type=float, default=1.e-4,
                   help="Maximum allowed absolute percentage closure discrepancy "
                        "in percentage points (default: 0.0001); not a statistical uncertainty")
    p.add_argument("--weights-file", type=Path, default=None,
                   help="Optional separate NetCDF file with exact 5-degree cell land-area weights")
    p.add_argument("--weights-var", default="contributing_land_weight",
                   help="Variable for --weights-file (default: contributing_land_weight)")
    p.add_argument("--require-land-weights", action="store_true",
                   help="Fail rather than fall back to cos(latitude) when land-area weights are missing")
    p.add_argument("--cos-latitude-weights", action="store_true",
                   help="Use exact cos(latitude) spatial weights from the submitted Methods (Fig. 6 and S8)")
    p.add_argument("--warn-diagonal-rmse", type=float, default=0.1,
                   help="Warn if area/model weighted crossed-diagonal vs direct I+X RMSE exceeds this")
    return p.parse_args()


def assert_unique_models(models, origin):
    if len(set(models)) != len(models):
        raise ValueError(f"Model labels are not unique in {origin}.")


def reorder_model(da, dim, models):
    return da.assign_coords({dim: [str(x) for x in da[dim].values]}).sel({dim: models})


def load_common(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")
    ds = xr.open_dataset(path)
    required = ["delta_mu", "delta_B", "intensification", "recruitment",
                "distribution_residual"]
    missing = [v for v in required if v not in ds]
    if missing:
        ds.close()
        raise ValueError(f"Future NetCDF is missing variables: {missing}")
    for coord in ["model", "lat", "lon"]:
        if coord not in ds.coords:
            ds.close()
            raise ValueError(f"Missing coordinate {coord!r} from future NetCDF")
    models = [str(x) for x in ds.model.values]
    assert_unique_models(models, path)
    return ds, models


def validate_grid(arr, reference, what):
    for coord in ("lat", "lon"):
        a = np.asarray(arr[coord].values, dtype=float)
        b = np.asarray(reference[coord].values, dtype=float)
        if not np.array_equal(a, b):
            raise ValueError(f"{what}: {coord} values/order disagree with future dataset")


def load_full_crossed(path, var, common, models):
    if not path.is_file():
        raise FileNotFoundError(f"Missing full-crossed NetCDF: {path}")
    with xr.open_dataset(path) as ds:
        validate_grid(ds, common, "Crossed NetCDF")
        if var not in ds:
            raise ValueError(f"Crossed variable {var!r} absent; available: {list(ds.data_vars)}")
        da = ds[var]
        hnames = ["model_hist", "historical_model", "hist_model", "model_i"]
        wnames = ["model_warming", "warming_model", "warm_model", "model_j"]
        hd = next((d for d in hnames if d in da.dims), None)
        wd = next((d for d in wnames if d in da.dims), None)
        if hd is None or wd is None:
            raise ValueError("Full crossed cube needs recognizable historical and warming model "
                             "dimensions (e.g., model_hist, model_warming).")
        if hd not in da.coords or wd not in da.coords:
            raise ValueError("Full crossed dimension labels must include model names, "
                             "not unlabeled integer indices")
        hlabels = [str(x) for x in da[hd].values]
        wlabels = [str(x) for x in da[wd].values]
        if set(hlabels) != set(models) or set(wlabels) != set(models):
            raise ValueError("Full crossed cube model names differ from future model names")
        da = reorder_model(reorder_model(da, hd, models), wd, models)
        cube = np.asarray(da.transpose(hd, wd, "lat", "lon").values, dtype=np.float64)
    complete = np.all(np.isfinite(cube), axis=(0, 1))
    meta = {"source": "precomputed crossed cube", "shift_min": np.nan,
            "shift_max": np.nan, "targets_below": 0, "targets_above": 0,
            "total_targets": 0, "range_rejected_cells": 0}
    return cube, complete, meta


def build_crossed_from_curves(path, common, models, policy):
    if not path.is_file():
        raise FileNotFoundError(f"Missing historical response curves: {path}")
    with xr.open_dataset(path) as ds:
        validate_grid(ds, common, "Historical shift-response NetCDF")
        if "shift_response" not in ds or "shift" not in ds or "model" not in ds:
            raise ValueError("Expected shift_response(model,shift,lat,lon) and shift coordinate")
        curve_models = [str(x) for x in ds.model.values]
        assert_unique_models(curve_models, path)
        if set(curve_models) != set(models):
            raise ValueError("Historical response curves and future files contain different models")
        da = reorder_model(ds["shift_response"], "model", models)
        curve = np.asarray(da.transpose("model", "shift", "lat", "lon").values,
                           dtype=np.float64)
        shifts = np.asarray(da["shift"].values, dtype=float)

    if shifts.ndim != 1 or len(shifts) < 2 or not np.all(np.isfinite(shifts)):
        raise ValueError("shift coordinate must be finite, 1D, and contain >=2 points")
    if not np.all(np.diff(shifts) > 0):
        raise ValueError("shift coordinate must be strictly increasing")
    warming = np.asarray(common["delta_mu"].transpose("model", "lat", "lon").values,
                         dtype=np.float64)
    m, k, ny, nx = curve.shape
    if warming.shape != (m, ny, nx):
        raise ValueError("delta_mu shape does not match historical curves")
    complete_curves = np.isfinite(curve).all(axis=(0, 1))
    complete_mu = np.isfinite(warming).all(axis=0)
    initial_support = complete_curves & complete_mu
    outside_low = (warming < shifts[0]) & initial_support[None, :, :]
    outside_high = (warming > shifts[-1]) & initial_support[None, :, :]
    below, above = int(outside_low.sum()), int(outside_high.sum())
    total = int(initial_support.sum()) * m
    bad_cells = np.any(outside_low | outside_high, axis=0)
    n_bad = int(bad_cells.sum())
    if below + above:
        msg = (f"{below + above}/{total} projected warming targets are outside the "
               f"controlled-shift range [{shifts[0]:.3f}, {shifts[-1]:.3f}]°C "
               f"in {n_bad} common-grid cells")
        if policy == "error":
            raise ValueError(msg + ". Supply a response curve covering the range, "
                             "provide an exact crossed cube with --crossed-file, or "
                             "explicitly choose --out-of-range drop/clip.")
        warnings.warn(msg + ("; DROPPING those cells" if policy == "drop"
                             else "; CLIPPING to endpoints (scientifically risky)"),
                      RuntimeWarning)
    support = initial_support & (~bad_cells if policy == "drop" else True)

    # Interpolate safely and vectorially, including many warming models at each cell.
    # No silent extrapolation: out-of-range policy already selected above.
    ncell = ny * nx
    out = np.full((m, m, ncell), np.nan, dtype=np.float64)
    use_flat = np.flatnonzero(support.ravel())
    if use_flat.size:
        mu = warming.reshape(m, -1)[:, use_flat]
        if policy == "clip":
            mu = np.clip(mu, shifts[0], shifts[-1])
        lo = np.clip(np.searchsorted(shifts, mu, side="right") - 1, 0, k - 2)
        frac = (mu - shifts[lo]) / (shifts[lo + 1] - shifts[lo])
        columns = np.arange(use_flat.size)[None, :]
        for hi in range(m):
            v = curve[hi].reshape(k, -1)[:, use_flat]
            out[hi][:, use_flat] = v[lo, columns] * (1.0 - frac) + v[lo + 1, columns] * frac
    cube = out.reshape(m, m, ny, nx)
    meta = {"source": "interpolated response curves", "shift_min": shifts[0],
            "shift_max": shifts[-1], "targets_below": below,
            "targets_above": above, "total_targets": total,
            "range_rejected_cells": n_bad if policy == "drop" else 0}
    return cube, support, meta


def load_weights(common, args):
    """Use externally supplied land-area weights, then embedded, else cosine fallback.

    Separate weights may be a (lat,lon) field or a (model,lat,lon) field.
    Model-specific weights are combined using the median as in the original
    diagnostic; the user must confirm this matches main Fig. 6 weighting.
    Input weights must ALREADY express appropriate common-grid land-area weighting.
    """
    ny, nx = common.sizes["lat"], common.sizes["lon"]
    if args.cos_latitude_weights:
        lat = np.asarray(common.lat.values, dtype=float)
        weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (ny, nx)).copy()
        label = "cos(latitude) as specified for Fig. 6 and Supplementary Fig. S8"
    elif args.weights_file is not None:
        if not args.weights_file.is_file():
            raise FileNotFoundError(f"Missing external weights file: {args.weights_file}")
        with xr.open_dataset(args.weights_file) as weight_ds:
            validate_grid(weight_ds, common, "External land-area weights")
            if args.weights_var not in weight_ds:
                raise KeyError(f"Weight variable {args.weights_var!r} is missing from "
                               f"{args.weights_file}; available: {list(weight_ds.data_vars)}")
            weights_da = weight_ds[args.weights_var]
            label = f"external {args.weights_file}:{args.weights_var}"
            weights = convert_weights_array(weights_da, common)
    elif "contributing_land_weight" in common:
        weights = convert_weights_array(common["contributing_land_weight"], common)
        label = "median of model-specific contributing_land_weight in common file"
    else:
        if args.require_land_weights:
            raise ValueError("No contributing_land_weight found. Supply --weights-file "
                             "and --weights-var, or remove --require-land-weights "
                             "to allow the cosine-latitude fallback.")
        lat = np.asarray(common.lat.values, dtype=float)
        weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None],
                                  (ny, nx)).copy()
        label = "cos(latitude) fallback; NOT exact fractional-land-area weighting"
        warnings.warn("Missing contributing_land_weight: using cosine-latitude "
                      "weights. Results may not exactly match the main Figure 6 "
                      "land-area weighting; supply --weights-file for consistency.",
                      RuntimeWarning)
    if weights.shape != (ny, nx):
        raise ValueError(f"Land-area weights have incorrect shape: {weights.shape}")
    if np.any(weights < 0):
        raise ValueError("Land-area weights must be nonnegative")
    return np.where(np.isfinite(weights) & (weights > 0), weights, 0.0), label


def convert_weights_array(weights_da, common):
    """Accept exact common-grid 2D weights, or model-median common-grid weights."""
    dims = set(weights_da.dims)
    if dims == {"lat", "lon"}:
        return np.asarray(weights_da.transpose("lat", "lon").values, dtype=np.float64)
    if dims == {"model", "lat", "lon"}:
        models = [str(x) for x in common.model.values]
        model_da = reorder_model(weights_da, "model", models)
        model_weights = np.asarray(model_da.transpose("model", "lat", "lon").values,
                                   dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(model_weights, axis=0)
    raise ValueError("Weight variable must have dimensions (lat, lon) or "
                     f"(model, lat, lon), got {weights_da.dims}")


def region_mask(lat, nx, lo, hi):
    a = np.asarray(lat, dtype=float)[:, None]
    return np.broadcast_to((a >= lo) & (a < hi), (len(lat), nx))


def pop_cov(a, b):
    """Population covariance across model axis 0; no independent-sample claim."""
    return np.mean((a - a.mean(axis=0, keepdims=True)) *
                   (b - b.mean(axis=0, keepdims=True)), axis=0)


def pop_var(a):
    return pop_cov(a, a)


def weighted_total(arr, w, mask):
    return float(np.sum(np.asarray(arr)[mask] * w[mask], dtype=np.float64))


def weighted_mean(arr, w, mask):
    den = float(w[mask].sum(dtype=np.float64))
    if den <= 0:
        return np.nan
    return weighted_total(arr, w, mask) / den


def analyse(crossed, common, support, weights, meta, args, weights_label):
    m, m2, ny, nx = crossed.shape
    if m != m2:
        raise ValueError("Crossed cube must be square")
    eye = np.arange(m)
    native = crossed[eye, eye]  # (model, lat, lon)
    row_mean = crossed.mean(axis=1)  # indexed by historical model i
    col_mean = crossed.mean(axis=0)  # indexed by warming model j
    grand = crossed.mean(axis=(0, 1))
    H = row_mean - grand
    W = col_mean - grand
    Ediag = native - row_mean[eye] - col_mean[eye] + grand
    crossed_var = np.mean((crossed - grand[None, None])**2, axis=(0, 1))
    native_var = pop_var(native)

    # Direct native simulation decomposition from input common-grid fields.
    I = np.asarray(common["intensification"].transpose("model", "lat", "lon").values,
                   dtype=np.float64)
    X = np.asarray(common["recruitment"].transpose("model", "lat", "lon").values,
                   dtype=np.float64)
    D = np.asarray(common["distribution_residual"].transpose("model", "lat", "lon").values,
                   dtype=np.float64)
    Y = np.asarray(common["delta_B"].transpose("model", "lat", "lon").values,
                   dtype=np.float64)
    shift_direct = I + X

    future_error = Y - (shift_direct + D)
    max_future_error = float(np.max(np.abs(future_error[:, support])))
    if max_future_error > args.closure_tol:
        raise ValueError(f"Future I+X+D closure error {max_future_error:.5g} exceeds "
                         f"--closure-tol={args.closure_tol}. Check input alignment/units.")

    # Native factorial: Cov(A, S_ii) / Var(S_ii), components sum to one.
    cov_HS = pop_cov(H, native)
    cov_WS = pop_cov(W, native)
    cov_ES = pop_cov(Ediag, native)
    b_error = native_var - (cov_HS + cov_WS + cov_ES)

    # Future: Var(Y) = Var(S) + Var(D) + 2Cov(S,D).
    var_shift = pop_var(shift_direct)
    var_D = pop_var(D)
    var_Y = pop_var(Y)
    twice_cov_SD = 2.0 * pop_cov(shift_direct, D)
    c_error = var_Y - (var_shift + var_D + twice_cov_SD)

    # Main Fig. 6 factorial sums of squares, for method-aligned QA.
    E = crossed - row_mean[:, None] - col_mean[None, :] + grand[None, None]
    ssh = m * np.sum(H**2, axis=0)
    ssw = m * np.sum(W**2, axis=0)
    sse = np.sum(E**2, axis=(0, 1))
    sst = m * m * crossed_var
    factorial_error = sst - (ssh + ssw + sse)
    del E

    # Crossed diagonal vs direct native I + X can differ because of interpolation,
    # spatial aggregation and different levels of warming used upstream.
    native_discrepancy = native - shift_direct

    panel_a, panel_b, panel_c, qa = [], [], [], []
    for name, lo, hi in REGIONS:
        mask = support & region_mask(common.lat.values, nx, lo, hi)
        ncells = int(mask.sum())
        if not ncells:
            raise ValueError(f"No complete-support cells in region {name}. "
                             "Check the mask, or drop this region explicitly.")
        nvar = weighted_mean(native_var, weights, mask)
        cvar = weighted_mean(crossed_var, weights, mask)
        panel_a.append({
            "region": name, "n_cells": ncells,
            "native_diagonal_variance": nvar,
            "fully_crossed_variance": cvar,
            "native_to_crossed_variance_ratio": nvar / cvar if cvar > 0 else np.nan,
        })

        denom = weighted_total(native_var, weights, mask)
        if denom <= 0:
            raise ValueError(f"No native intermodel variance in {name}")
        pH = 100 * weighted_total(cov_HS, weights, mask) / denom
        pW = 100 * weighted_total(cov_WS, weights, mask) / denom
        pE = 100 * weighted_total(cov_ES, weights, mask) / denom
        fact_den = weighted_total(sst, weights, mask)
        panel_b.append({
            "region": name, "n_models": m, "n_cells": ncells,
            "var_native": nvar,
            "cov_H_native_pct": pH, "cov_W_native_pct": pW,
            "cov_interaction_native_pct": pE, "sum_pct": pH + pW + pE,
            "crossed_H_pct": 100 * weighted_total(ssh, weights, mask)/fact_den,
            "crossed_W_pct": 100 * weighted_total(ssw, weights, mask)/fact_den,
            "crossed_interaction_pct": 100 * weighted_total(sse, weights, mask)/fact_den,
        })

        future_den = weighted_total(var_Y, weights, mask)
        if future_den <= 0:
            raise ValueError(f"No future intermodel variance in {name}")
        ps = 100 * weighted_total(var_shift, weights, mask) / future_den
        pd_ = 100 * weighted_total(var_D, weights, mask) / future_den
        pc = 100 * weighted_total(twice_cov_SD, weights, mask) / future_den
        panel_c.append({
            "region": name, "n_models": m, "n_cells": ncells,
            "var_actual_delta_B": weighted_mean(var_Y, weights, mask),
            "var_shift_driven": weighted_mean(var_shift, weights, mask),
            "var_D": weighted_mean(var_D, weights, mask),
            "two_cov_shift_D": weighted_mean(twice_cov_SD, weights, mask),
            "shift_driven_pct": ps, "var_D_pct": pd_,
            "two_cov_shift_D_pct": pc, "sum_pct": ps + pd_ + pc,
        })
        # Spatial AND model-weighted comparison, not just regional-mean comparison.
        sq = np.mean(native_discrepancy**2, axis=0)
        signed = np.mean(native_discrepancy, axis=0)
        qa.append({
            "region": name, "n_models": m, "n_cells": ncells,
            "weight_sum": float(weights[mask].sum()),
            "crossed_diagonal_minus_direct_bias": weighted_mean(signed, weights, mask),
            "crossed_diagonal_vs_direct_rmse": np.sqrt(weighted_mean(sq, weights, mask)),
            "max_abs_crossed_diagonal_minus_direct": float(np.max(
                np.abs(native_discrepancy[:, mask]))),
            "max_abs_native_factorial_identity_error": float(np.max(
                np.abs(b_error[mask]))),
            "max_abs_crossed_SS_identity_error": float(np.max(
                np.abs(factorial_error[mask]))),
            "max_abs_future_variance_identity_error": float(np.max(
                np.abs(c_error[mask]))),
            "max_abs_actual_decomposition_error": float(np.max(
                np.abs(future_error[:, mask]))),
            "crossed_source": meta["source"],
            "weight_definition": weights_label,
            "shift_grid_min_degC": meta["shift_min"],
            "shift_grid_max_degC": meta["shift_max"],
            "warming_targets_below_shift_grid": meta["targets_below"],
            "warming_targets_above_shift_grid": meta["targets_above"],
            "warming_targets_total": meta["total_targets"],
            "range_rejected_cells": meta["range_rejected_cells"],
        })

    a, b, c, q = map(pd.DataFrame, (panel_a, panel_b, panel_c, qa))
    b["percent_closure_discrepancy"] = b["sum_pct"] - 100.0
    c["percent_closure_discrepancy"] = c["sum_pct"] - 100.0
    q["native_percent_closure_discrepancy"] = b["percent_closure_discrepancy"].to_numpy()
    q["future_percent_closure_discrepancy"] = c["percent_closure_discrepancy"].to_numpy()
    # Internal closure checks of the requested EXACT descriptive identities.
    for tab, what in [(b, "native factorial"), (c, "actual future")]:
        max_err = np.max(np.abs(tab["sum_pct"] - 100))
        if max_err > args.percent_closure_tol:
            raise ArithmeticError(f"{what} percentage partition differs from 100% by "
                                  f"{max_err:.9g} percentage points; configured "
                                  f"--percent-closure-tol={args.percent_closure_tol}. "
                                  "Inspect I+X+D source-data closure and QA errors.")
        if max_err > 1.e-7:
            warnings.warn(f"{what} partition closes within configured tolerance: "
                          f"maximum percentage-point discrepancy = {max_err:.9g}. "
                          "Retaining unadjusted component values.", RuntimeWarning)
    if np.max(np.abs(b[["crossed_H_pct", "crossed_W_pct",
                            "crossed_interaction_pct"]].sum(axis=1) - 100)) > args.percent_closure_tol:
        raise ArithmeticError("Crossed factorial QA partition does not sum to 100%")
    if q.loc[q.region == "Global", "crossed_diagonal_vs_direct_rmse"].iloc[0] > args.warn_diagonal_rmse:
        warnings.warn("Crossed diagonal and directly calculated I+X disagree by "
                      "more than the chosen global RMSE warning threshold. "
                      "Do not treat them as equivalent without investigating.", RuntimeWarning)
    return a, b, c, q


def configure_plot():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.2, "axes.labelsize": 8.4,
        "axes.titlesize": 9.0, "axes.titleweight": "bold",
        "axes.linewidth": 0.7, "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3, "legend.fontsize": 7.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    })


def clean_axis(ax, label):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3)
    ax.text(-0.075, 1.04, label, transform=ax.transAxes,
            fontweight="bold", fontsize=11, va="bottom", clip_on=False)


def signed_stacked(ax, values, names, colors, regions, ylabel, title):
    x = np.arange(len(regions), dtype=float)
    pos = np.zeros(len(x))
    neg = np.zeros(len(x))
    for v, name, color in zip(values, names, colors):
        v = np.asarray(v, dtype=float)
        vp = np.maximum(v, 0.)
        vn = np.minimum(v, 0.)
        ax.bar(x, vp, bottom=pos, width=0.67, color=color, edgecolor="none",
               label=name, zorder=2)
        ax.bar(x, vn, bottom=neg, width=0.67, color=color, edgecolor="none", zorder=2)
        pos += vp
        neg += vn
    ax.axhline(0, color="0.55", lw=0.6)
    ax.axhline(100, color="0.8", ls="--", lw=0.8)
    ax.scatter(x, np.sum(values, axis=0), s=18, facecolors="white", edgecolors="black",
               linewidth=0.7, zorder=4, label="Signed sum")
    ax.set_xticks(x, regions, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=5)
    lo = min(-5., np.nanmin(neg) - 8.)
    hi = max(112., np.nanmax(pos) + 9.)
    ax.set_ylim(np.floor(lo / 10.) * 10, np.ceil(hi / 10.) * 10)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02))


def make_figure(a, b, c, png, pdf, dpi):
    configure_plot()
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.0, 9.1),
         gridspec_kw={"height_ratios": [0.9, 1.0, 1.0], "hspace": 0.56})
    x = np.arange(len(a))
    wd = 0.36
    ax1.bar(x - wd / 2, a.native_diagonal_variance, width=wd,
            color=COLORS["native"], label="Native diagonal (22)")
    ax1.bar(x + wd / 2, a.fully_crossed_variance, width=wd,
            color=COLORS["crossed"], label="Fully crossed (484)")
    ax1.set_xticks(x, a.region, rotation=25, ha="right")
    ax1.set_ylabel(r"Mean cell-wise variance [($^\circ$C d)$^2$]")
    ax1.set_title("Native versus fully crossed shift-response variance", loc="left", pad=5)
    ax1.legend(frameon=False, ncol=2, loc="upper left")
    clean_axis(ax1, "a")

    signed_stacked(ax2, [b.cov_H_native_pct, b.cov_W_native_pct,
                         b.cov_interaction_native_pct],
      [r"Cov($H_i,S_{ii}$)", r"Cov($W_i,S_{ii}$)",
       r"Cov($(HW)_{ii},S_{ii}$)"],
      [COLORS["historical"], COLORS["warming"], COLORS["interaction"]],
      b.region, r"Contribution to Var($S_{ii}$) (%)",
      "Native-pairing historical, warming and interaction contributions")
    clean_axis(ax2, "b")

    signed_stacked(ax3, [c.shift_driven_pct, c.var_D_pct, c.two_cov_shift_D_pct],
      [r"Var($I+X$)", r"Var($D$)", r"$2\,\mathrm{Cov}(I+X,D)$"],
      [COLORS["shift"], COLORS["residual"], COLORS["covariance"]],
      c.region, r"Contribution to Var($\Delta B$) (%)",
      "Shift-driven versus simulated-future variance")
    clean_axis(ax3, "c")
    fig.subplots_adjust(left=0.13, right=0.99, top=0.965, bottom=0.085)
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf)
    plt.close(fig)


def main():
    args = cli()
    if args.closure_tol < 0:
        raise ValueError("--closure-tol must be nonnegative")
    if args.percent_closure_tol <= 0:
        raise ValueError("--percent-closure-tol must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(args.common_file) as common:
        for v in ["delta_mu", "delta_B", "intensification", "recruitment",
                  "distribution_residual", "model", "lat", "lon"]:
            if v not in common:
                raise ValueError(f"Missing required future component/coordinate: {v}")
        models = [str(x) for x in common.model.values]
        assert_unique_models(models, args.common_file)
        if len(models) != 22:
            warnings.warn(f"Found {len(models)} models, expected 22; proceeding.")
        if args.crossed_file:
            cube, crossed_mask, meta = load_full_crossed(
                args.crossed_file, args.crossed_var, common, models)
        else:
            cube, crossed_mask, meta = build_crossed_from_curves(
                args.response_file, common, models, args.out_of_range)
        weights, weight_source = load_weights(common, args)
        future_mask = np.logical_and.reduce([
            np.isfinite(np.asarray(common[v].transpose("model", "lat", "lon").values)).all(axis=0)
            for v in ["delta_B", "intensification", "recruitment", "distribution_residual"]
        ])
        support = crossed_mask & future_mask & (weights > 0)
        if not support.any():
            raise ValueError("No valid cells shared by crossed response, future components and weights")
        if int(support.sum()) < int(crossed_mask.sum()):
            warnings.warn(f"Common panel support uses {support.sum()} cells versus "
                          f"{crossed_mask.sum()} complete crossed-response cells. "
                          "Your Fig. 6 area-weighted percentages may differ on this domain.",
                          RuntimeWarning)
        # NaNs at excluded cells do not contribute, but need fill for stable vectorised math.
        # All fields and all model pairings must be finite on retained cells.
        cube = np.where(support[None, None], cube, 0.0)
        a, b, c, qa = analyse(cube, common, support, weights, meta, args, weight_source)

    outputs = {
      "panel_a": args.output_dir / "Supp_native_vs_crossed_variance_revised.csv",
      "panel_b": args.output_dir / "Supp_native_factorial_partition.csv",
      "panel_c": args.output_dir / "Supp_shift_actual_variance_partition_revised.csv",
      "qa": args.output_dir / "Supp_variance_diagnostics_QA_revised.csv",
    }
    for df, key in [(a, "panel_a"), (b, "panel_b"),
                    (c, "panel_c"), (qa, "qa")]:
        df.to_csv(outputs[key], index=False, float_format="%.15g")
    png = args.figure_dir / "Supp_variance_diagnostics_revised.png"
    pdf = args.figure_dir / "Supp_variance_diagnostics_revised.pdf"
    make_figure(a, b, c, png, pdf, args.dpi)
    report = [
       f"Full crossed source: {meta['source']}",
       f"Models: {len(models)}",
       f"Complete crossed cells: {int(crossed_mask.sum())}",
       f"Common supported cells: {int(support.sum())}",
       f"Spatial weight: {weight_source}",
       f"Allowed variance-partition closure discrepancy: {args.percent_closure_tol:.4g} percentage points",
       f"Max observed native partition discrepancy: {b.percent_closure_discrepancy.abs().max():.9g} pp",
       f"Max observed actual-future partition discrepancy: {c.percent_closure_discrepancy.abs().max():.9g} pp",
       f"Outside-range target values: {meta['targets_below']} below, "
       f"{meta['targets_above']} above ({meta['total_targets']} targets total)",
       f"Excluded range cells (drop policy): {meta['range_rejected_cells']}",
       "\nPANEL A (area-weighted mean cell-wise variances)",
       a.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
       "\nPANEL B (native H/W/interaction covariance contributions; signed %)",
       b[["region", "cov_H_native_pct", "cov_W_native_pct",
          "cov_interaction_native_pct", "sum_pct"]].to_string(
           index=False, float_format=lambda x: f"{x:.3f}"),
       "\nMAIN FACTORIAL QA ON PANEL MASK (crossed %)",
       b[["region", "crossed_H_pct", "crossed_W_pct",
          "crossed_interaction_pct"]].to_string(
           index=False, float_format=lambda x: f"{x:.3f}"),
       "\nPANEL C (actual-future variance contributions; signed %)",
       c[["region", "shift_driven_pct", "var_D_pct", "two_cov_shift_D_pct",
          "sum_pct"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"),
       "\nQA: CROSSED DIAGONAL MINUS DIRECT I+X",
       qa[["region", "crossed_diagonal_minus_direct_bias",
           "crossed_diagonal_vs_direct_rmse",
           "max_abs_crossed_diagonal_minus_direct"]].to_string(
           index=False, float_format=lambda x: f"{x:.5f}"),
       "\nNOTE: cell-wise area-weighted variances differ from variances "
       "computed after area-averaging each model field.",
    ]
    text = "\n".join(report) + "\n"
    report_path = args.output_dir / "Supp_variance_diagnostics_global_QA.txt"
    report_path.write_text(text, encoding="utf-8")
    print(text)
    for path in [png, pdf, *outputs.values(), report_path]:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
