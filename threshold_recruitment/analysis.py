"""Descriptive E-OBS block summaries and matched-example selection."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import xarray as xr

@dataclass
class MatchSettings:
    baseline_relative_tolerance:float=0.05
    minimum_distance_km:float=500.0
    n_pairs:int=3
    require_different_ar6_region:bool=True


def add_one_degree_diagnostics(ds):
    ds=ds.copy()
    if 'recruitment_0_to_1C' not in ds and 'recruitment_0_to_1p0C' in ds:
        ds['recruitment_0_to_1C']=ds['recruitment_0_to_1p0C']
    if 'total_change_0_to_1C' not in ds and 'ehd_1C' in ds and 'ehd_0C' in ds:
        ds['total_change_0_to_1C']=ds['ehd_1C']-ds['ehd_0C']
    if 'recruitment_fraction_0_to_1C' not in ds:
        ds['recruitment_fraction_0_to_1C']=xr.where(ds['total_change_0_to_1C']>0,
            ds['recruitment_0_to_1C']/ds['total_change_0_to_1C'],np.nan)
    return ds


def apply_analysis_mask(ds, geography_mask, min_valid_fraction=0.99,region_number=None):
    full=geography_mask.astype(bool)
    if 'valid_fraction' in ds:
        full=full&(ds['valid_fraction']>=min_valid_fraction)
    if 'analysis_complete_mask' in ds:
        full=full&(ds['analysis_complete_mask']==1)
    masked=ds.where(full)
    masked['analysis_mask']=full.astype('int8')
    if region_number is not None:
        masked['ar6_region_number']=region_number.where(full)
        masked['ar6_region_number'].attrs.update(region_number.attrs)
    return masked


def gridcell_dataframe(ds):
    names=[n for n,da in ds.data_vars.items()
           if set(da.dims)=={'latitude','longitude'}]
    frame=ds[names].to_dataframe().reset_index()
    if 'analysis_mask' in frame: frame=frame.loc[frame.analysis_mask==1]
    frame=frame.dropna(subset=['baseline_ehd']).copy()
    frame['area_weight']=np.cos(np.deg2rad(frame['latitude'].astype(float)))
    return frame.reset_index(drop=True)


def area_weighted_summary(frame,variables):
    w=frame['area_weight'].to_numpy(float)
    rows=[]
    for variable in variables:
        x=frame[variable].to_numpy(float)
        good=np.isfinite(x)&np.isfinite(w)&(w>0)
        rows.append({'variable':variable,'n_cells':int(good.sum()),
          'area_mean':float(np.sum(x[good]*w[good])/np.sum(w[good])),
          'median':float(np.nanmedian(x))})
    return pd.DataFrame(rows)


def aggregate_half_degree(frame,resolution=0.5):
    f=frame.copy();f['lat_block']=np.floor(f.latitude.astype(float)/resolution)*resolution
    f['lon_block']=np.floor(f.longitude.astype(float)/resolution)*resolution
    columns=[n for n in f.select_dtypes(include='number').columns
             if n not in {'lat_block','lon_block','ar6_region_number'}]
    rows=[]
    for (lat,lon),g in f.groupby(['lat_block','lon_block'],sort=True):
        w=g.area_weight.to_numpy(float)
        r={'lat_block':lat,'lon_block':lon,'n_native_cells':len(g)}
        for col in columns:
            x=g[col].to_numpy(float);valid=np.isfinite(x)&np.isfinite(w)&(w>0)
            r[col]=float(np.sum(x[valid]*w[valid])/np.sum(w[valid])) if valid.any() else np.nan
        if 'ar6_region_number' in g:
            ids=g.ar6_region_number.dropna().astype(int)
            r['ar6_region_number']=int(ids.mode().iloc[0]) if len(ids) else np.nan
        if 'ar6_region' in g:
            ids=g.ar6_region.dropna().astype(str)
            r['ar6_region']=ids.mode().iloc[0] if len(ids) else ''
        rows.append(r)
    return pd.DataFrame(rows)


def select_matched_pairs(blocks,settings):
    """Greedy descriptive example selector; inferential matching uses original script 14."""
    b=blocks.dropna(subset=['baseline_ehd','reservoir_1p0C','latitude','longitude']).copy().reset_index(drop=True)
    if len(b)<2: return pd.DataFrame()
    candidates=[]
    for i in range(len(b)):
        ai=b.iloc[i]
        for j in range(i+1,len(b)):
            bj=b.iloc[j]
            d=2*abs(ai.baseline_ehd-bj.baseline_ehd)/(ai.baseline_ehd+bj.baseline_ehd)
            if d>settings.baseline_relative_tolerance:continue
            if settings.require_different_ar6_region and ai.get('ar6_region_number')==bj.get('ar6_region_number'):continue
            lat1,lat2=np.deg2rad([ai.latitude,bj.latitude]);dlon=np.deg2rad(bj.longitude-ai.longitude)
            z=np.sin((lat2-lat1)/2)**2+np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
            distance=6371*2*np.arcsin(np.sqrt(min(z,1)))
            if distance<settings.minimum_distance_km:continue
            contrast=abs(ai.total_change_0_to_1C-bj.total_change_0_to_1C)
            candidates.append((contrast,i,j,d,distance))
    used=set();rows=[]
    for _,i,j,d,distance in sorted(candidates,reverse=True):
        if i in used or j in used:continue
        lo,hi=(i,j) if b.loc[i,'reservoir_1p0C']<b.loc[j,'reservoir_1p0C'] else (j,i)
        for role,k in [('lower reservoir',lo),('higher reservoir',hi)]:
            r=b.loc[k].to_dict();r.update({'pair':len(used)//2+1,'role':role,
                            'baseline_relative_difference':d,'distance_km':distance});rows.append(r)
        used.update((i,j))
        if len(used)//2>=settings.n_pairs:break
    return pd.DataFrame(rows)
