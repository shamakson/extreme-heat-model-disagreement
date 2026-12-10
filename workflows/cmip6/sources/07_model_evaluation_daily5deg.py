#!/usr/bin/env python3
"""Figure 7 evaluator: 1985–2014 JJA daily series aggregated to 5° before P95.

Input per model is a daily temperature NetCDF already aggregated to common 5°
from native daily source cells. E-OBS has identical time period and JJA season.
The script does NOT derive a 5° series from a precomputed native P95.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import rankdata, spearmanr

SHIFTS = np.array([0.5, 1, 1.5, 2, 3, 4],float)

def get_temperature(path):
    with xr.open_dataset(path) as ds:
        names = [name for name in ('tas','tg','temperature','tmean') if name in ds]
        if not names: raise ValueError(f'{path} needs daily tas/tg/temperature')
        da = ds[names[0]]
        rename={k:v for k,v in [('latitude','lat'),('longitude','lon')] if k in da.dims}
        da=da.rename(rename).transpose('time','lat','lon')
        da=da.sel(time=slice('1985-01-01','2014-12-31'))
        da=da.where(da.time.dt.month.isin((6,7,8)),drop=True)
        year_counts=pd.Series(np.asarray(da.time.dt.year.values)).value_counts()
        if set(year_counts.index)!=set(range(1985,2015)) or (year_counts.min()<90) or (year_counts.max()>92):
            raise ValueError(f'{path}: expected all 30 JJA seasons (90–92 days depending on model calendar): {year_counts.to_dict()}')
        val=da.values.astype(float)
        units=str(da.attrs.get('units','')).lower().strip()
        if units in ('k','kelvin'): val=val-273.15
        elif units not in ('degc','degree_celsius','degrees_celsius','celsius','c','°c'):
            raise ValueError(f'{path}: temperature units {units!r}; set units=K or degrees_Celsius')
        lat=np.asarray(da.lat.values,float)
        lon=np.mod(np.asarray(da.lon.values,float),360)
        if val.shape[1:]!=(36,72) or not np.allclose(lat,np.arange(-87.5,90,5)) or not np.allclose(lon,np.arange(2.5,360,5)):
            raise ValueError(f'{path}: use exact 5° grid centers (-87.5..87.5,2.5..357.5) and shape (36,72)')
        return val,lat

def diagnostics(array):
    """Apply P95 AFTER daily 5° aggregation. R1 is below-threshold occupancy."""
    with np.errstate(invalid='ignore'):
        u=np.nanpercentile(array,95,axis=0,method='linear')
        count=np.isfinite(array).sum(axis=0)
        support=count >= 0.99*array.shape[0]
        x=array-u[None,:,:]
        b0=92*np.nanmean(np.maximum(x,0),axis=0)
        r1=np.nanmean(np.where(np.isfinite(x),((x > -1)&(x<=0)).astype(float),np.nan),axis=0)
        curve=np.array([92*np.nanmean(np.maximum(x+d,0),axis=0)-b0 for d in SHIFTS])
    return np.where(support,b0,np.nan),np.where(support,r1,np.nan),np.where(support[None],curve,np.nan)

def rmse(a,b,weights,mask):
    ok=mask & np.isfinite(a)&np.isfinite(b)&np.isfinite(weights)&(weights>0)
    if not ok.any(): raise ValueError('No valid common 5° land cells')
    return float(np.sqrt(np.sum((a[ok]-b[ok])**2*weights[ok])/np.sum(weights[ok])))

def fit_predict_ols(train_x,train_y,test_x):
    """Training-fold-only centring/scaling of predictors, unpenalised OLS with intercept."""
    mean=train_x.mean(axis=0);std=train_x.std(axis=0)
    std=np.where(std>0,std,1)
    design=np.column_stack((np.ones(len(train_x)),(train_x-mean)/std))
    beta=np.linalg.lstsq(design,train_y,rcond=None)[0]
    return np.column_stack((np.ones(len(test_x)),(test_x-mean)/std))@beta

def predictions(X,y,groups=None):
    n=len(y);res=np.full((n,2),np.nan)
    for i in range(n):
        test=np.array([j for j in range(n) if (groups[j]==groups[i] if groups is not None else j==i)])
        train=np.setdiff1d(np.arange(n),test)
        if len(train)<3: raise ValueError('Too few training models')
        for p in (1,2):res[test,p-1]=fit_predict_ols(X[train,:p],y[train],X[test,:p])
    return res

def partial_spearman(x,y,z):
    a,b,c=[rankdata(v) for v in (x,y,z)]
    Z=np.column_stack((np.ones(len(c)),c))
    xa=a-Z@np.linalg.lstsq(Z,a,rcond=None)[0]
    ya=b-Z@np.linalg.lstsq(Z,b,rcond=None)[0]
    return float(np.corrcoef(xa,ya)[0,1])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--eobs',type=Path,required=True)
    p.add_argument('--models-dir',type=Path,required=True)
    p.add_argument('--inventory',type=Path,default=Path('cmip6_inventory/cmip6_tas_historical_ssp245_inventory.csv'))
    p.add_argument('--output',type=Path,default=Path('figures/main/Fig7_four_panel_incremental_R1_LOOCV.csv'))
    p.add_argument('--summary',type=Path,default=Path('diagnostics/ensemble/Fig7_validation_summary.json'))
    args=p.parse_args()
    inventory=pd.read_csv(args.inventory)
    if 'preferred_member' in inventory: inventory=inventory[inventory.preferred_member.astype(str).str.lower()=='true']
    inventory=inventory.drop_duplicates('source_id')
    if len(inventory)!=22: raise ValueError(f'Expected the 22 selected models, got {len(inventory)}')
    obs,lat=get_temperature(args.eobs)
    obs_b0,obs_r1,obs_curve=diagnostics(obs)
    fields=[];models=[];groups=[]
    for row in inventory.itertuples():
        path=args.models_dir/f'{row.source_id}.nc'
        if not path.is_file():raise FileNotFoundError(f'Figure 7: required daily 5° input missing: {path}')
        tas,_=get_temperature(path)
        fields.append(diagnostics(tas))
        models.append(str(row.source_id));groups.append(str(row.institution_id))
    # Identical complete-case spatial mask for every model, observation and shift.
    support=np.isfinite(obs_b0)&np.isfinite(obs_r1)&np.isfinite(obs_curve).all(axis=0)
    for b0,r1,curve in fields:
        support &= np.isfinite(b0)&np.isfinite(r1)&np.isfinite(curve).all(axis=0)
    weights=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],support.shape)
    if not support.any():raise RuntimeError('No common complete-case cells')
    rows=[]
    for model,(b0,r1,curve) in zip(models,fields):
        b_error=rmse(b0,obs_b0,weights,support)
        r_error=100*rmse(r1,obs_r1,weights,support)
        response_errors=[rmse(curve[k],obs_curve[k],weights,support) for k in range(len(SHIFTS))]
        combined=float(np.sqrt(np.mean(np.square(response_errors))))
        rows.append(dict(model=model,historical_EHD_RMSE=b_error,
                         response_curve_RMSE=combined,R1_RMSE_percentage_points=r_error))
    df=pd.DataFrame(rows)
    X=df[['historical_EHD_RMSE','R1_RMSE_percentage_points']].to_numpy(float)
    y=df.response_curve_RMSE.to_numpy(float)
    cv=predictions(X,y)
    df['LOOCV_pred_EHD_only']=cv[:,0]
    df['LOOCV_pred_EHD_plus_R1']=cv[:,1]
    df['institution']=groups
    grouped=predictions(X,y,groups)
    def score(predict):return np.sqrt(np.mean((predict-y[:,None])**2,axis=0))
    def weighted_score(predict):
        pergroup=np.array([np.mean((predict[np.array(groups)==g]-y[np.array(groups)==g,None])**2,axis=0) for g in dict.fromkeys(groups)])
        return np.sqrt(pergroup.mean(axis=0))
    result={'n_models':len(models),'n_institutions':len(set(groups)),'n_common_5deg_cells':int(support.sum()),
       'LOOCV_rmse':score(cv).tolist(), 'institution_heldout_model_weighted_rmse':score(grouped).tolist(),
       'institution_heldout_institution_weighted_rmse':weighted_score(grouped).tolist(),
       'historical_response_spearman_rho':float(spearmanr(df.historical_EHD_RMSE,y).statistic),
       'partial_rank_R1_response_given_historical_EHD':partial_spearman(df.R1_RMSE_percentage_points,y,df.historical_EHD_RMSE),
       'n_improved_LOOCV_models':int((abs(y-cv[:,1])<abs(y-cv[:,0])).sum()),
       'period':'1985–2014 JJA','processing':'daily temperatures aggregated to 5 degrees before local historical P95',
       'model_manifest':str(args.inventory)}
    args.output.parent.mkdir(parents=True,exist_ok=True);df.to_csv(args.output,index=False)
    args.summary.parent.mkdir(parents=True,exist_ok=True);args.summary.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
