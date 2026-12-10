"""E-OBS 1991–2020 JJA native-grid fixed-threshold EHD calculations."""
from __future__ import annotations
import numpy as np
import xarray as xr

SEASON_DAYS = 92.0


def open_eobs_tg(path, chunks=None):
    ds = xr.open_dataset(path, chunks=chunks)
    if 'tg' not in ds:
        raise KeyError(f"Expected 'tg' E-OBS temperature, available: {list(ds.data_vars)}")
    da = ds['tg']
    rename = {}
    if 'lat' in da.dims: rename['lat'] = 'latitude'
    if 'lon' in da.dims: rename['lon'] = 'longitude'
    return da.rename(rename) if rename else da


def select_jja(temperature, year_start, year_end):
    time = temperature.time
    return temperature.where(
        (time.dt.year >= year_start) & (time.dt.year <= year_end) &
        time.dt.month.isin([6, 7, 8]), drop=True
    )


def completeness_mask(temperature, min_valid_fraction=0.99):
    return (temperature.notnull().sum('time') / temperature.sizes['time']) >= min_valid_fraction


def local_threshold_grid(temperature, percentile=95.0):
    return temperature.quantile(percentile/100, dim='time', skipna=True, method='linear').drop_vars('quantile', errors='ignore')


def climatological_ehd_grid(temperature, threshold, delta=0.0):
    return SEASON_DAYS * (temperature + float(delta) - threshold).clip(min=0).mean('time', skipna=True)


def decomposition_grid(temperature, threshold, delta_start, delta_end):
    """Partition an interval into existing-exceedance intensification and new crossing burden."""
    d1, d2 = float(delta_start), float(delta_end)
    if d2 <= d1: raise ValueError('delta_end must exceed delta_start')
    a = temperature + d1 - threshold
    b = temperature + d2 - threshold
    existing = a > 0
    newly = (a <= 0) & (b > 0)
    intensification = SEASON_DAYS*(existing.astype(float)*(d2-d1)).where(temperature.notnull()).mean('time')
    recruitment = SEASON_DAYS * b.where(newly,0).where(temperature.notnull()).mean('time')
    total = climatological_ehd_grid(temperature, threshold, d2)-climatological_ehd_grid(temperature, threshold, d1)
    fraction = xr.where(total != 0, recruitment/total, np.nan)
    return xr.Dataset({'intensification': intensification, 'recruitment': recruitment,
                       'total_change': total,'recruitment_fraction':fraction,
                       'closure_error':total-intensification-recruitment})


def reference_diagnostics(temperature, min_valid_fraction=0.99):
    jja = select_jja(temperature, 1991, 2020)
    valid = completeness_mask(jja,min_valid_fraction)
    threshold = local_threshold_grid(jja,95).where(valid)
    base = climatological_ehd_grid(jja,threshold,0).where(valid)
    out = xr.Dataset({'threshold':threshold,'baseline_ehd':base,'reference_ehd':base,
                      'valid_fraction':jja.notnull().mean('time').where(valid),
                      'analysis_complete_mask':valid.astype('int8')})
    for distance in (0.5, 1.0, 2.0):
        band = ((jja > threshold-distance)&(jja <= threshold)).where(jja.notnull())
        k=str(distance).replace('.','p')
        out[f'reservoir_{k}C']=band.mean('time',skipna=True).where(valid)
    dec=decomposition_grid(jja,threshold,0,1)
    out['recruitment_0_to_1C']=dec['recruitment'].where(valid)
    out['intensification_0_to_1C']=dec['intensification'].where(valid)
    out['total_change_0_to_1C']=dec['total_change'].where(valid)
    out['recruitment_fraction_0_to_1C']=dec['recruitment_fraction'].where(valid)
    return out
