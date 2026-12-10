#!/usr/bin/env python3
"""Spatially average DAILY E-OBS and model JJA temperatures into 5° cells.

This step PRECEDES local P95 estimation in the Figure 7 evaluation. Each
native source-cell centre is assigned to a 5° equal-angle bin. Models use
areacella*sftlf/100 where available, cosine-latitude weights otherwise, and
exclude cells with sftlf below 50%. E-OBS uses cosine latitude weights on its
observed valid native cells. 1985–2014 JJA is retained at daily resolution.
"""
from __future__ import annotations
import argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

LAT=np.arange(-87.5,90,5.0)
LON=np.arange(2.5,360,5.0)

def open_zarr(url):
    import gcsfs
    if not url or str(url).lower() in {'nan','none'}:
        raise ValueError('Missing source Zarr URL in 22-model inventory')
    mapper=gcsfs.GCSFileSystem(token='anon').get_mapper(str(url))
    return xr.open_zarr(mapper,consolidated=True,chunks={})

def lat_lon_and_dims(tas):
    lat=next((tas[k] for k in ('lat','latitude','nav_lat') if k in tas),None)
    lon=next((tas[k] for k in ('lon','longitude','nav_lon') if k in tas),None)
    if lat is None or lon is None: raise KeyError('No latitude/longitude coordinates')
    spatial=tuple(d for d in tas.dims if d!='time')
    if len(spatial)!=2: raise ValueError(f'Expected two spatial dimensions: {tas.dims}')
    if lat.ndim==1 and lon.ndim==1:
        la,lo=xr.broadcast(lat,lon)
        la=la.transpose(*spatial).values
        lo=lo.transpose(*spatial).values
    else:
        la=lat.broadcast_like(tas.isel(time=0)).transpose(*spatial).values
        lo=lon.broadcast_like(tas.isel(time=0)).transpose(*spatial).values
    return np.asarray(la,float),np.asarray(lo,float),spatial

def static_field(ds,field,spatial,shape):
    if ds is None:return None
    da=ds[field] if field in ds else next(iter(ds.data_vars.values()))
    da=da.squeeze(drop=True)
    if not set(spatial).issubset(da.dims):
        raise ValueError(f'Static field {field} dims {da.dims} inconsistent with {spatial}')
    arr=da.transpose(*spatial).values
    if arr.shape!=shape:raise ValueError(f'Static field {field} shape mismatch')
    return np.asarray(arr,float)

def aggregate_daily(tas,land=None,area=None,chunk_days=20):
    """Area-weighted native-to-5° binning per day, without native P95 calculation."""
    la,lo,spatial=lat_lon_and_dims(tas)
    iy=np.floor((la+90)/5).astype(int); ix=np.floor((np.mod(lo,360))/5).astype(int)
    weights=np.cos(np.deg2rad(la)) if area is None else np.asarray(area,float)
    if land is not None:
        land=np.asarray(land,float)
        frac=land if np.nanmax(land)<=1.01 else land/100
        weights=weights*frac
        weights=np.where(frac>=0.5,weights,np.nan)
    good_spatial=np.isfinite(la)&np.isfinite(lo)&np.isfinite(weights)&(weights>0)&(iy>=0)&(iy<36)&(ix>=0)&(ix<72)
    codes=(iy*72+ix).ravel(); ww=weights.ravel()
    eligible=good_spatial.ravel()
    idx=codes[eligible];base_w=ww[eligible]
    result=np.full((tas.sizes['time'],36,72),np.nan,dtype=np.float32)
    for first in range(0,tas.sizes['time'],chunk_days):
        last=min(tas.sizes['time'],first+chunk_days)
        chunk=np.asarray(tas.isel(time=slice(first,last)).transpose('time',*spatial).values,dtype=float)
        for k in range(chunk.shape[0]):
            v=chunk[k].ravel()[eligible]
            ok=np.isfinite(v)
            if not np.any(ok):continue
            numerator=np.bincount(idx[ok],weights=base_w[ok]*v[ok],minlength=2592)
            denominator=np.bincount(idx[ok],weights=base_w[ok],minlength=2592)
            result[first+k].ravel()[denominator>0]=(numerator[denominator>0]/denominator[denominator>0]).astype(np.float32)
    ds=xr.Dataset({'tas':(('time','lat','lon'),result)},
                  coords={'time':tas['time'].values,'lat':LAT,'lon':LON})
    ds.tas.attrs['units']=str(tas.attrs.get('units','degrees_Celsius'))
    ds.attrs['processing']='daily 5-degree spatial aggregation before percentile computation'
    return ds

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--eobs',type=Path,required=True)
    p.add_argument('--inventory',type=Path,default=Path('cmip6_inventory/cmip6_tas_historical_ssp245_inventory.csv'))
    p.add_argument('--output-dir',type=Path,default=Path('diagnostics/observations/figure7_daily5deg'))
    p.add_argument('--chunk-days',type=int,default=20)
    p.add_argument('--models-only',action='store_true')
    p.add_argument('--observations-only',action='store_true')
    args=p.parse_args()
    if args.models_only and args.observations_only:raise ValueError('Choose one of --models-only or --observations-only')
    output=args.output_dir;output.mkdir(parents=True,exist_ok=True)
    if not args.models_only:
        with xr.open_dataset(args.eobs,chunks={}) as obs:
            if 'tg' not in obs:raise KeyError('E-OBS temperature tg not found')
            da=obs.tg.sel(time=slice('1985-01-01','2014-12-31'))
            da=da.where(da.time.dt.month.isin((6,7,8)),drop=True)
            result=aggregate_daily(da,chunk_days=args.chunk_days)
            result.to_netcdf(output/'EOBS.nc')
            print('Wrote',output/'EOBS.nc')
    if not args.observations_only:
        inventory=pd.read_csv(args.inventory)
        if len(inventory)!=22:raise ValueError('Expected exactly 22 manuscript model records')
        for row in inventory.itertuples():
            source=str(row.source_id)
            target=output/'models'/f'{source}.nc';target.parent.mkdir(parents=True,exist_ok=True)
            with open_zarr(row.historical_zstore) as ds:
                tas=ds.tas.sel(time=slice('1985-01-01','2014-12-31'))
                tas=tas.where(tas.time.dt.month.isin((6,7,8)),drop=True)
                lat,lon,spatial=lat_lon_and_dims(tas)
                sftlf=None;area=None
                if pd.notna(row.sftlf_zstore) and str(row.sftlf_zstore).strip():
                    with open_zarr(row.sftlf_zstore) as sd:
                        sftlf=static_field(sd,'sftlf',spatial,lat.shape)
                if pd.notna(row.areacella_zstore) and str(row.areacella_zstore).strip():
                    with open_zarr(row.areacella_zstore) as ad:
                        area=static_field(ad,'areacella',spatial,lat.shape)
                if sftlf is None:
                    raise ValueError(f'{source}: sftlf required to define the land-only 5° JJA evaluation')
                result=aggregate_daily(tas,land=sftlf,area=area,chunk_days=args.chunk_days)
                result.attrs['model']=source
                result.attrs['member_id']=str(row.member_id)
                result.to_netcdf(target)
                print('Wrote',target)
if __name__=='__main__':main()
