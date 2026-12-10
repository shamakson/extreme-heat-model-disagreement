#!/usr/bin/env python3
"""Compute the locked 1991--2020 E-OBS reference diagnostics.

This stage operates on the full E-OBS rectangular grid but applies one 99%
completeness mask to every scientific field.  Invalid/ocean cells are written
as NaN.  The IPCC AR6 European-domain mask is applied in script 05 so this
large daily computation does not depend on geospatial libraries.
"""
from pathlib import Path
import argparse
import numpy as np
import xarray as xr

from threshold_recruitment.eobs import (
    open_eobs_tg,
    reference_diagnostics,
    select_jja,
    local_threshold_grid,
    decomposition_grid,
    completeness_mask,
    climatological_ehd_grid,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eobs", default="data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc")
    p.add_argument("--out", default="data/derived/europe_reference_diagnostics_v31.nc")
    p.add_argument("--chunks-time", type=int, default=365)
    p.add_argument("--min-valid-fraction", type=float, default=0.99)
    args = p.parse_args()

    tg = open_eobs_tg(args.eobs, chunks={"time": args.chunks_time})
    ds = reference_diagnostics(tg, min_valid_fraction=args.min_valid_fraction)

    ref_raw = select_jja(tg, 1991, 2020)
    keep = completeness_mask(ref_raw, args.min_valid_fraction)
    ref = ref_raw.where(keep)
    tau = local_threshold_grid(ref_raw, 95.0).where(keep)

    # Headline EHD states, useful for matched-climate trajectories.
    for delta in np.arange(0.0, 4.0 + 0.001, 0.5):
        tag = f"{delta:g}".replace(".", "p")
        ds[f"ehd_{tag}C"] = climatological_ehd_grid(ref, tau, delta=float(delta)).where(keep)

    # Successive 0.5 C transition decomposition from 0 to +2 C.
    for d1, d2 in zip(np.arange(0, 2.0, 0.5), np.arange(0.5, 2.5, 0.5)):
        dec = decomposition_grid(ref, tau, float(d1), float(d2))
        tag = f"{d1:g}_to_{d2:g}C".replace(".", "p")
        for name, da in dec.data_vars.items():
            ds[f"{name}_{tag}"] = da.where(keep)

    # Direct 0 -> +1 C decomposition: this is the primary finite-warming test.
    dec01 = decomposition_grid(ref, tau, 0.0, 1.0)
    for name, da in dec01.data_vars.items():
        ds[f"{name}_0_to_1C"] = da.where(keep)

    ds["analysis_complete_mask"] = keep.astype("int8")
    ds["analysis_complete_mask"].attrs.update({
        "long_name": "E-OBS reference-period completeness mask",
        "minimum_valid_fraction": float(args.min_valid_fraction),
    })
    ds.attrs.update({
        "source": "E-OBS v31.0e ensemble mean TG 0.1 degree",
        "reference_period": "1991-2020 JJA",
        "threshold": "local empirical JJA P95; NumPy/xarray linear quantile",
        "experiment": "controlled additive local mean shift",
        "invalid_cell_policy": "all diagnostics NaN where reference-period valid fraction < 0.99",
        "geographic_domain": "full E-OBS rectangle here; AR6 European land-reference-region mask applied in script 05",
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)
    print(ds)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
