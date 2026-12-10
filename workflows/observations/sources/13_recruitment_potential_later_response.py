#!/usr/bin/env python3
"""
Script 13 — recruitment potential, EHD trajectories, and a disjoint later-response test.

Primary novelty test
--------------------
R1 = P(P95-1 < T <= P95) is structurally coupled to recruitment during 0->+1 C.
The clean test here asks whether R1 contains information about recruitment during
+1->+2 C, which comes from the NON-OVERLAPPING baseline interval
(P95-2, P95-1].

The script also computes exact recruitment potential RP_delta, mean crossing
depth C_delta, EHD(delta) from 0 to +4 C at 0.05 C spacing, incremental
response/recruitment bands, curve metrics, and reference-EHD matched diagnostics.

Inputs
------
data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc
data/derived/europe_reference_diagnostics_v31_strict_europe.nc
data/boundaries/ne_50m_admin_0_countries.zip

Outputs
-------
data/derived/recruitment_potential_blocks_v31.csv
data/derived/recruitment_potential_curves_v31.csv
outputs/recruitment_potential/RECRUITMENT_POTENTIAL_AUDIT.txt
outputs/recruitment_potential/continental_summary.csv
outputs/recruitment_potential/occupancy_proximity_decomposition.csv
outputs/recruitment_potential/block_metric_correlations.csv
outputs/recruitment_potential/disjoint_matched_summary.csv
outputs/recruitment_potential/disjoint_matched_quartiles.csv
outputs/recruitment_potential/figure_recruitment_potential_audit.png
outputs/recruitment_potential/figure_recruitment_potential_audit.pdf
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from threshold_recruitment.eobs import open_eobs_tg, select_jja

RP_DELTAS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
INCREMENTS = (
    (0.0, 0.5), (0.5, 1.0), (0.0, 1.0),
    (1.0, 1.5), (1.5, 2.0), (1.0, 2.0),
    (2.0, 3.0), (3.0, 4.0),
)

def tag_delta(d):
    s = f"{float(d):.2f}".rstrip("0").rstrip(".")
    return s.replace(".", "p") + "C"

def tag_interval(a, b):
    return f"{tag_delta(a).replace('C','')}_to_{tag_delta(b)}"

def block_lower(values, resolution):
    return np.floor(np.asarray(values, float) / resolution) * resolution

def weighted_mean(values, weights):
    x, w = np.asarray(values, float), np.asarray(weights, float)
    g = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return np.nan if not np.any(g) else float(np.sum(x[g]*w[g]) / np.sum(w[g]))

def weighted_quantile(values, weights, q):
    x, w = np.asarray(values, float), np.asarray(weights, float)
    g = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(g):
        return np.nan
    x, w = x[g], w[g]
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w); c /= c[-1]
    return float(np.interp(q, c, x))

def weighted_var(values, weights):
    x, w = np.asarray(values, float), np.asarray(weights, float)
    g = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(g):
        return np.nan
    x, w = x[g], w[g]
    m = np.sum(w*x)/np.sum(w)
    return float(np.sum(w*(x-m)**2)/np.sum(w))

def weighted_cov(x, y, weights):
    x, y, w = np.asarray(x,float), np.asarray(y,float), np.asarray(weights,float)
    g = np.isfinite(x)&np.isfinite(y)&np.isfinite(w)&(w>0)
    if not np.any(g):
        return np.nan
    x,y,w=x[g],y[g],w[g]
    mx,my=np.sum(w*x)/np.sum(w),np.sum(w*y)/np.sum(w)
    return float(np.sum(w*(x-mx)*(y-my))/np.sum(w))

def spearman_rho(x, y):
    a,b=pd.Series(np.asarray(x,float)),pd.Series(np.asarray(y,float))
    g=a.notna()&b.notna()
    if int(g.sum())<3:
        return np.nan
    ra=a[g].rank().to_numpy(float); rb=b[g].rank().to_numpy(float)
    return float(np.corrcoef(ra,rb)[0,1])

def parse_region_mapping(region_number):
    out={}
    for item in str(region_number.attrs.get("selected_number_to_abbrev","")).split(";"):
        if ":" in item:
            n,a=item.split(":",1)
            try: out[int(n)]=a
            except ValueError: pass
    return out

def haversine_vector_km(lat1,lon1,lat2,lon2):
    r=6371.0
    p1=np.deg2rad(float(lat1)); p2=np.deg2rad(np.asarray(lat2,float))
    dp=p2-p1; dl=np.deg2rad(np.asarray(lon2,float)-float(lon1))
    a=np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*r*np.arcsin(np.sqrt(np.clip(a,0,1)))

def _find_column(columns,candidates):
    lut={str(c).lower():c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lut: return lut[candidate.lower()]
    return None

def load_country_boundaries(path):
    import geopandas as gpd
    if not Path(path).exists(): raise FileNotFoundError(path)
    g=gpd.read_file(f"zip://{Path(path).resolve()}")
    return g.set_crs("EPSG:4326") if g.crs is None else g.to_crs("EPSG:4326")

def assign_countries(blocks,countries):
    import geopandas as gpd
    from shapely.geometry import Point
    name=_find_column(countries.columns,["ADMIN","NAME_LONG","NAME_EN","NAME","SOVEREIGNT"])
    if name is None: raise ValueError("Natural Earth country-name field not found.")
    pts=gpd.GeoDataFrame(
        blocks.copy(),
        geometry=[Point(float(x),float(y)) for y,x in zip(blocks.latitude,blocks.longitude)],
        crs="EPSG:4326",
    )
    j=gpd.sjoin(pts,countries[[name,"geometry"]],how="left",predicate="intersects")
    j=j[~j.index.duplicated(keep="first")].sort_index()
    out=blocks.copy()
    out["country"]=j[name].astype("string").fillna("").to_numpy()
    return out

def delta_index(delta,step,n):
    j=int(round(float(delta)/float(step)))
    if j<0 or j>=n: raise IndexError(delta)
    return j

def burden_curve(x, threshold, deltas):
    finite=np.isfinite(x); n=np.sum(finite,axis=0)
    out=np.full((len(deltas),x.shape[1]),np.nan,float)
    for j,d in enumerate(deltas):
        excess=np.where(finite,np.maximum(x+float(d)-threshold[None,:],0.0),0.0)
        out[j]=np.divide(np.sum(excess,axis=0)*92.0,n,
                         out=np.full(x.shape[1],np.nan),where=n>0)
    return out

def interval_components(x, threshold, a, b):
    finite=np.isfinite(x); n=np.sum(finite,axis=0)
    already=finite & ((x+float(a))>threshold[None,:])
    newly=(finite & ((x+float(a))<=threshold[None,:])
                  & ((x+float(b))>threshold[None,:]))
    intens=np.divide(92.0*(b-a)*np.sum(already,axis=0),n,
                     out=np.full(x.shape[1],np.nan),where=n>0)
    q=np.divide(92.0*np.sum(np.where(newly,x+float(b)-threshold[None,:],0.0),axis=0),n,
                out=np.full(x.shape[1],np.nan),where=n>0)
    r=np.divide(np.sum(newly,axis=0),n,out=np.full(x.shape[1],np.nan),where=n>0)
    c=np.divide(q,92.0*r,out=np.full(x.shape[1],np.nan),where=np.isfinite(r)&(r>0))
    return {"intensification":intens,"recruitment":q,"band_fraction":r,"crossing_depth":c}

def warming_to_double(curve,deltas):
    b0=curve[0]; target=2*b0; out=np.full(curve.shape[1],np.nan)
    valid=np.isfinite(target)&(target>0)
    crossed=curve[:,valid]>=target[None,valid]
    has=np.any(crossed,axis=0); first=np.argmax(crossed,axis=0)
    idx=np.where(valid)[0]
    for k,cell in enumerate(idx):
        if not has[k]: continue
        j=int(first[k])
        if j==0: out[cell]=float(deltas[0]); continue
        d0,d1=float(deltas[j-1]),float(deltas[j])
        y0,y1=float(curve[j-1,cell]),float(curve[j,cell]); t=float(target[cell])
        out[cell]=d1 if (not np.isfinite(y0+y1) or y1==y0) else d0+(d1-d0)*(t-y0)/(y1-y0)
    return out

def stripe_to_blocks(ref, strict, lat_block, resolution, min_native_cells, deltas, curve_step, cell_store):
    mask=strict["analysis_mask"]==1
    region=strict["ar6_region_number"]
    mapping=parse_region_mapping(region)

    all_lat=np.asarray(ref.latitude.values,float)
    lat_sel=all_lat[block_lower(all_lat,resolution)==float(lat_block)]
    if len(lat_sel)==0: return pd.DataFrame(),pd.DataFrame()

    stripe_mask=mask.sel(latitude=lat_sel)
    any_lon=stripe_mask.any("latitude")
    lon_sel=stripe_mask.longitude.values[np.asarray(any_lon.values,bool)]
    if len(lon_sel)==0: return pd.DataFrame(),pd.DataFrame()

    raw=ref.sel(latitude=lat_sel,longitude=lon_sel).load().astype("float32")
    m2=mask.sel(latitude=lat_sel,longitude=lon_sel).values.astype(bool)
    r2=region.sel(latitude=lat_sel,longitude=lon_sel).values
    lat_grid=np.broadcast_to(np.asarray(raw.latitude.values,float)[:,None],m2.shape)
    lon_grid=np.broadcast_to(np.asarray(raw.longitude.values,float)[None,:],m2.shape)
    fv=m2.ravel()
    if not np.any(fv): return pd.DataFrame(),pd.DataFrame()

    x3=raw.values
    x=x3.reshape(x3.shape[0],-1)[:,fv]
    lat_cell=lat_grid.ravel()[fv]; lon_cell=lon_grid.ravel()[fv]
    region_cell=r2.ravel()[fv]
    area_weight=np.cos(np.deg2rad(lat_cell))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        threshold=np.nanquantile(x,0.95,axis=0,method="linear")

    curve=burden_curve(x,threshold,deltas)
    n_cells=x.shape[1]
    cell=pd.DataFrame({
        "latitude":lat_cell,"longitude":lon_cell,
        "lat_block":block_lower(lat_cell,resolution),
        "lon_block":block_lower(lon_cell,resolution),
        "area_weight":area_weight,
        "ar6_region_number":region_cell,
        "threshold_p95_degC":threshold,
        "baseline_ehd":curve[0],
    })

    for d in RP_DELTAS:
        comp=interval_components(x,threshold,0.0,d); tag=tag_delta(d)
        cell[f"r_{tag}"]=comp["band_fraction"]
        cell[f"rp_{tag}_degCday"]=comp["recruitment"]
        cell[f"crossing_depth_{tag}_degC"]=comp["crossing_depth"]
        j=delta_index(d,curve_step,len(deltas)); total=curve[j]-curve[0]
        cell[f"recruitment_fraction_0_to_{tag}"]=np.divide(
            comp["recruitment"],total,out=np.full(n_cells,np.nan),
            where=np.isfinite(total)&(total!=0))

    for a,b in INCREMENTS:
        comp=interval_components(x,threshold,a,b); tag=tag_interval(a,b)
        ja=delta_index(a,curve_step,len(deltas)); jb=delta_index(b,curve_step,len(deltas))
        total=curve[jb]-curve[ja]
        cell[f"response_{tag}_degCday"]=total
        cell[f"intensification_{tag}_degCday"]=comp["intensification"]
        cell[f"recruitment_{tag}_degCday"]=comp["recruitment"]
        cell[f"band_fraction_{tag}"]=comp["band_fraction"]
        cell[f"band_crossing_depth_{tag}_degC"]=comp["crossing_depth"]
        cell[f"recruitment_fraction_{tag}"]=np.divide(
            comp["recruitment"],total,out=np.full(n_cells,np.nan),
            where=np.isfinite(total)&(total!=0))
        cell[f"closure_error_{tag}"]=total-comp["intensification"]-comp["recruitment"]

    j0=delta_index(0,curve_step,len(deltas)); j1=delta_index(1,curve_step,len(deltas))
    j2=delta_index(2,curve_step,len(deltas)); j3=delta_index(3,curve_step,len(deltas))
    cell["curvature_0_2_degCday_per_C2"]=curve[j2]-2*curve[j1]+curve[j0]
    cell["curvature_1_3_degCday_per_C2"]=curve[j3]-2*curve[j2]+curve[j1]
    cell["second_to_first_degree_response_ratio"]=np.divide(
        curve[j2]-curve[j1],curve[j1]-curve[j0],
        out=np.full(n_cells,np.nan),
        where=np.isfinite(curve[j1]-curve[j0])&((curve[j1]-curve[j0])!=0))
    cell["warming_to_double_ehd_degC"]=warming_to_double(curve,deltas)

    cell_store["r1"].append(cell["r_1C"].to_numpy(float))
    cell_store["rp1"].append(cell["rp_1C_degCday"].to_numpy(float))
    cell_store["c1"].append(cell["crossing_depth_1C_degC"].to_numpy(float))
    cell_store["weight"].append(area_weight)

    curve_cols=[]
    for j,d in enumerate(deltas):
        name=f"curve_{tag_delta(float(d))}"
        cell[name]=curve[j]
        curve_cols.append(name)

    exclude={"latitude","longitude","lat_block","lon_block","area_weight","ar6_region_number"}
    metric_cols=[c for c in cell.columns if c not in exclude]
    rows=[]

    for (latb,lonb),g in cell.groupby(["lat_block","lon_block"],observed=True,sort=True):
        finite=np.isfinite(g["baseline_ehd"].to_numpy(float))
        if int(np.sum(finite))<int(min_native_cells): continue
        gg=g.loc[finite].copy(); w=gg["area_weight"].to_numpy(float)
        reg=gg["ar6_region_number"].dropna()
        if len(reg):
            vals,counts=np.unique(reg.astype(int),return_counts=True)
            rn=int(vals[np.argmax(counts)])
        else: rn=None
        rec={
            "lat_block":float(latb),"lon_block":float(lonb),
            "latitude":weighted_mean(gg["latitude"],w),
            "longitude":weighted_mean(gg["longitude"],w),
            "n_native_cells":int(len(gg)),
            "ar6_region_number":rn if rn is not None else np.nan,
            "ar6_region":mapping.get(rn,"") if rn is not None else "",
        }
        for col in metric_cols:
            rec[col]=weighted_mean(gg[col],w)

        for d in RP_DELTAS:
            tag=tag_delta(d); r=rec[f"r_{tag}"]; rp=rec[f"rp_{tag}_degCday"]
            rec[f"crossing_depth_{tag}_degC"]=rp/(92*r) if np.isfinite(r) and r>0 else np.nan
        for a,b in INCREMENTS:
            tag=tag_interval(a,b); r=rec[f"band_fraction_{tag}"]; q=rec[f"recruitment_{tag}_degCday"]
            rec[f"band_crossing_depth_{tag}_degC"]=q/(92*r) if np.isfinite(r) and r>0 else np.nan
        rows.append(rec)

    blocks=pd.DataFrame(rows)
    if blocks.empty: return blocks,pd.DataFrame()

    ids=["lat_block","lon_block","latitude","longitude","n_native_cells","ar6_region_number","ar6_region"]
    curves_wide=blocks[ids+curve_cols].copy()
    metrics=blocks.drop(columns=curve_cols).copy()
    curve_long=curves_wide.melt(id_vars=ids,value_vars=curve_cols,
                                var_name="curve_name",value_name="ehd_degCday")
    curve_long["delta_degC"]=curve_long["curve_name"].map(
        lambda s: float(s.replace("curve_","").replace("C","").replace("p",".")))
    curve_long=curve_long.drop(columns="curve_name")
    return metrics,curve_long

def continental_summary(blocks):
    w=np.cos(np.deg2rad(blocks["latitude"].to_numpy(float)))
    variables=[
        "baseline_ehd","r_1C","rp_1C_degCday","crossing_depth_1C_degC",
        "recruitment_fraction_0_to_1C","band_fraction_1_to_2C",
        "recruitment_1_to_2C_degCday","response_1_to_2C_degCday",
        "curvature_0_2_degCday_per_C2","curvature_1_3_degCday_per_C2",
        "second_to_first_degree_response_ratio","warming_to_double_ehd_degC",
    ]
    rows=[]
    for var in variables:
        if var not in blocks: continue
        x=blocks[var].to_numpy(float)
        scale=100.0 if (var.startswith("r_") or var.startswith("band_fraction")
                        or var.startswith("recruitment_fraction")) else 1.0
        rows.append({"variable":var,
                     "q05_aw":scale*weighted_quantile(x,w,.05),
                     "median_aw":scale*weighted_quantile(x,w,.50),
                     "q95_aw":scale*weighted_quantile(x,w,.95)})
    return pd.DataFrame(rows)

def occupancy_proximity_decomposition(store):
    r=np.concatenate(store["r1"]).astype(float)
    rp=np.concatenate(store["rp1"]).astype(float)
    c=np.concatenate(store["c1"]).astype(float)
    w=np.concatenate(store["weight"]).astype(float)
    g=(np.isfinite(r)&(r>0)&np.isfinite(rp)&(rp>0)&np.isfinite(c)&(c>0)&np.isfinite(w)&(w>0))
    lr,lc,lrp,ww=np.log(r[g]),np.log(c[g]),np.log(rp[g]),w[g]
    vr,vc=weighted_var(lr,ww),weighted_var(lc,ww)
    cv=weighted_cov(lr,lc,ww); vtot=weighted_var(lrp,ww)
    return pd.DataFrame([
        {"component":"occupancy_var_log_R1","raw_term":vr,"fraction_of_var_log_RP1":vr/vtot},
        {"component":"proximity_var_log_C1","raw_term":vc,"fraction_of_var_log_RP1":vc/vtot},
        {"component":"occupancy_proximity_covariance","raw_term":2*cv,"fraction_of_var_log_RP1":2*cv/vtot},
        {"component":"total_var_log_RP1","raw_term":vtot,"fraction_of_var_log_RP1":1.0},
    ])

def correlation_table(blocks):
    predictors=["r_1C","rp_1C_degCday","crossing_depth_1C_degC","band_fraction_1_to_2C"]
    outcomes=["recruitment_1_to_2C_degCday","band_fraction_1_to_2C",
              "response_1_to_2C_degCday","curvature_0_2_degCday_per_C2",
              "curvature_1_3_degCday_per_C2","warming_to_double_ehd_degC"]
    rows=[]
    for p in predictors:
        for y in outcomes:
            if p==y or p not in blocks or y not in blocks: continue
            g=np.isfinite(blocks[p].to_numpy(float))&np.isfinite(blocks[y].to_numpy(float))
            rows.append({"predictor":p,"outcome":y,
                         "spearman_rho":spearman_rho(blocks[p],blocks[y]),
                         "n_blocks":int(np.sum(g))})
    return pd.DataFrame(rows)

def build_disjoint_pairs(blocks, baseline_tolerance, minimum_distance_km):
    b=blocks.sort_values(["baseline_ehd","lat_block","lon_block"],kind="mergesort").reset_index(drop=True)
    baseline=b["baseline_ehd"].to_numpy(float); r1=b["r_1C"].to_numpy(float)
    q12=b["recruitment_1_to_2C_degCday"].to_numpy(float)
    r12=b["band_fraction_1_to_2C"].to_numpy(float)
    total12=b["response_1_to_2C_degCday"].to_numpy(float)
    curv02=b["curvature_0_2_degCday_per_C2"].to_numpy(float)
    curv13=b["curvature_1_3_degCday_per_C2"].to_numpy(float)
    double=b["warming_to_double_ehd_degC"].to_numpy(float)
    lat=b["latitude"].to_numpy(float); lon=b["longitude"].to_numpy(float)
    ar6=b["ar6_region"].astype(str).to_numpy(); country=b["country"].astype(str).to_numpy()

    t=float(baseline_tolerance); ratio_upper=(2+t)/(2-t)
    rec={k:[] for k in [
        "delta_r1_pp","next_band_fraction_contrast_pp",
        "q_1_to_2_contrast_degCday","q_1_to_2_contrast_pct",
        "total_1_to_2_contrast_degCday","total_1_to_2_contrast_pct",
        "curvature_0_2_contrast","curvature_1_3_contrast",
        "doubling_advantage_degC","same_ar6","same_country"]}

    for i in range(len(b)-1):
        right=int(np.searchsorted(baseline,baseline[i]*ratio_upper,side="right"))
        if right<=i+1: continue
        jj=np.arange(i+1,right,dtype=int)
        mb=.5*(baseline[i]+baseline[jj])
        rel=np.abs(baseline[jj]-baseline[i])/np.maximum(mb,1e-12)
        jj=jj[rel<=t]
        if len(jj)==0: continue
        dist=haversine_vector_km(lat[i],lon[i],lat[jj],lon[jj])
        jj=jj[dist>=float(minimum_distance_km)]
        if len(jj)==0: continue

        high_is_i=r1[i]>=r1[jj]
        high_r1=np.where(high_is_i,r1[i],r1[jj]); low_r1=np.where(high_is_i,r1[jj],r1[i])
        def orient(arr):
            return np.where(high_is_i,arr[i],arr[jj]),np.where(high_is_i,arr[jj],arr[i])
        hq,lq=orient(q12); hr,lr=orient(r12); ht,lt=orient(total12)
        hc02,lc02=orient(curv02); hc13,lc13=orient(curv13); hd,ld=orient(double)

        rec["delta_r1_pp"].extend((100*(high_r1-low_r1)).tolist())
        rec["next_band_fraction_contrast_pp"].extend((100*(hr-lr)).tolist())
        rec["q_1_to_2_contrast_degCday"].extend((hq-lq).tolist())
        rec["q_1_to_2_contrast_pct"].extend((100*(hq/np.maximum(lq,1e-12)-1)).tolist())
        rec["total_1_to_2_contrast_degCday"].extend((ht-lt).tolist())
        rec["total_1_to_2_contrast_pct"].extend((100*(ht/np.maximum(lt,1e-12)-1)).tolist())
        rec["curvature_0_2_contrast"].extend((hc02-lc02).tolist())
        rec["curvature_1_3_contrast"].extend((hc13-lc13).tolist())
        rec["doubling_advantage_degC"].extend((ld-hd).tolist()) # positive = higher-R1 doubles sooner
        rec["same_ar6"].extend(((ar6[i]!="")&(ar6[jj]==ar6[i])).tolist())
        rec["same_country"].extend(((country[i]!="")&(country[jj]==country[i])).tolist())

    out=pd.DataFrame(rec)
    if out.empty: raise RuntimeError("No matched pairs found.")
    return out.replace([np.inf,-np.inf],np.nan)

def summarize_scope(pairs,scope):
    p=pairs.copy()
    if scope=="same_ar6": p=p[p["same_ar6"]].copy()
    elif scope=="same_country": p=p[p["same_country"]].copy()
    elif scope!="europe": raise ValueError(scope)
    p["quartile"]=pd.qcut(p["delta_r1_pp"],4,labels=["Q1","Q2","Q3","Q4"],duplicates="drop")
    fq=np.isfinite(p["q_1_to_2_contrast_degCday"])
    ft=np.isfinite(p["total_1_to_2_contrast_degCday"])
    fd=np.isfinite(p["doubling_advantage_degC"])
    summary={
        "scope":scope,"n_pairs":int(len(p)),
        "disjoint_q12_concordance_pct":100*float(np.mean(p.loc[fq,"q_1_to_2_contrast_degCday"]>0)) if np.any(fq) else np.nan,
        "secondary_total12_concordance_pct":100*float(np.mean(p.loc[ft,"total_1_to_2_contrast_degCday"]>0)) if np.any(ft) else np.nan,
        "higher_r1_doubles_sooner_pct":100*float(np.mean(p.loc[fd,"doubling_advantage_degC"]>0)) if np.any(fd) else np.nan,
    }
    rows=[]
    for q,g in p.groupby("quartile",observed=True):
        rows.append({
            "scope":scope,"quartile":str(q),"n_pairs":int(len(g)),
            "delta_r1_pp_median":float(g["delta_r1_pp"].median()),
            "next_band_fraction_contrast_pp_median":float(g["next_band_fraction_contrast_pp"].median()),
            "disjoint_q12_contrast_pct_median":float(g["q_1_to_2_contrast_pct"].median()),
            "disjoint_q12_contrast_degCday_median":float(g["q_1_to_2_contrast_degCday"].median()),
            "secondary_total12_contrast_pct_median":float(g["total_1_to_2_contrast_pct"].median()),
            "curvature_0_2_contrast_median":float(g["curvature_0_2_contrast"].median()),
            "curvature_1_3_contrast_median":float(g["curvature_1_3_contrast"].median()),
            "doubling_advantage_degC_median":float(g["doubling_advantage_degC"].median()),
        })
    qdf=pd.DataFrame(rows)
    for q in ("Q1","Q4"):
        z=qdf[qdf["quartile"]==q]
        if len(z):
            r=z.iloc[0]
            for col in ["delta_r1_pp_median","next_band_fraction_contrast_pp_median",
                        "disjoint_q12_contrast_pct_median","secondary_total12_contrast_pct_median",
                        "curvature_0_2_contrast_median","curvature_1_3_contrast_median",
                        "doubling_advantage_degC_median"]:
                summary[f"{q}_{col}"]=r[col]
    return summary,qdf

def make_figure(blocks,quartiles,output_base,dpi):
    fig,axes=plt.subplots(2,2,figsize=(11.5,8.2))
    ax=axes[0,0]
    hb=ax.hexbin(100*blocks["r_1C"],blocks["rp_1C_degCday"],gridsize=45,mincnt=1,bins="log")
    fig.colorbar(hb,ax=ax,label="Block count (log)")
    ax.set_xlabel(r"$R_1$ (%)"); ax.set_ylabel(r"$RP_1$ ($^\circ$C d)")
    ax.set_title("Occupancy vs. exact first-degree recruitment"); ax.text(.01,1.02,"a",transform=ax.transAxes,fontweight="bold")

    ax=axes[0,1]
    hb=ax.hexbin(100*blocks["r_1C"],blocks["recruitment_1_to_2C_degCday"],gridsize=45,mincnt=1,bins="log")
    fig.colorbar(hb,ax=ax,label="Block count (log)")
    rho=spearman_rho(blocks["r_1C"],blocks["recruitment_1_to_2C_degCday"])
    ax.set_xlabel(r"Reference $R_1$ (%)")
    ax.set_ylabel(r"Recruitment, $+1\rightarrow+2^\circ$C ($^\circ$C d)")
    ax.set_title(rf"Disjoint later recruitment ($\rho={rho:.2f}$)"); ax.text(.01,1.02,"b",transform=ax.transAxes,fontweight="bold")

    order=["Q1","Q2","Q3","Q4"]
    ax=axes[1,0]
    for scope,label in [("europe","Europe"),("same_ar6","Same AR6"),("same_country","Same country")]:
        g=quartiles[quartiles.scope==scope].copy()
        g["quartile"]=pd.Categorical(g["quartile"],order,ordered=True); g=g.sort_values("quartile")
        ax.plot(range(1,len(g)+1),g["disjoint_q12_contrast_pct_median"],marker="o",label=label)
    ax.set_xticks([1,2,3,4],order); ax.set_xlabel(r"Quartile of reference $\Delta R_1$")
    ax.set_ylabel(r"Median $+1\rightarrow+2^\circ$C recruitment contrast (%)")
    ax.set_title("Reference structure versus disjoint later recruitment"); ax.legend(frameon=False,fontsize=8)
    ax.text(.01,1.02,"c",transform=ax.transAxes,fontweight="bold")

    ax=axes[1,1]
    for scope,label in [("europe","Europe"),("same_ar6","Same AR6"),("same_country","Same country")]:
        g=quartiles[quartiles.scope==scope].copy()
        g["quartile"]=pd.Categorical(g["quartile"],order,ordered=True); g=g.sort_values("quartile")
        ax.plot(range(1,len(g)+1),g["next_band_fraction_contrast_pp_median"],marker="o",label=label)
    ax.set_xticks([1,2,3,4],order); ax.set_xlabel(r"Quartile of reference $\Delta R_1$")
    ax.set_ylabel("Median contrast in next-band occupancy (percentage points)")
    ax.set_title(r"Does $R_1$ encode broader sub-threshold structure?"); ax.legend(frameon=False,fontsize=8)
    ax.text(.01,1.02,"d",transform=ax.transAxes,fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"),dpi=int(dpi),bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"),bbox_inches="tight")
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--eobs",default="data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc")
    ap.add_argument("--strict-diagnostics",default="data/derived/europe_reference_diagnostics_v31_strict_europe.nc")
    ap.add_argument("--natural-earth-cache",default="data/boundaries/ne_50m_admin_0_countries.zip")
    ap.add_argument("--block-cache",default="data/derived/recruitment_potential_blocks_v31.csv")
    ap.add_argument("--curve-cache",default="data/derived/recruitment_potential_curves_v31.csv")
    ap.add_argument("--output-dir",default="outputs/recruitment_potential")
    ap.add_argument("--block-resolution",type=float,default=0.5)
    ap.add_argument("--min-native-cells",type=int,default=12)
    ap.add_argument("--baseline-tolerance",type=float,default=0.03)
    ap.add_argument("--minimum-distance-km",type=float,default=150.0)
    ap.add_argument("--curve-step",type=float,default=0.05)
    ap.add_argument("--curve-max",type=float,default=4.0)
    ap.add_argument("--chunks-time",type=int,default=365)
    ap.add_argument("--reuse-block-cache",action="store_true")
    ap.add_argument("--dpi",type=int,default=350)
    args=ap.parse_args()

    eobs=Path(args.eobs); strict_path=Path(args.strict_diagnostics)
    ne=Path(args.natural_earth_cache); block_cache=Path(args.block_cache)
    curve_cache=Path(args.curve_cache); outdir=Path(args.output_dir)
    outdir.mkdir(parents=True,exist_ok=True); block_cache.parent.mkdir(parents=True,exist_ok=True)

    deltas=np.round(np.arange(0,float(args.curve_max)+0.5*float(args.curve_step),
                              float(args.curve_step)),10)
    for d in [0,.5,1,1.5,2,3,4]:
        j=delta_index(d,args.curve_step,len(deltas))
        if not np.isclose(deltas[j],d):
            raise ValueError(f"--curve-step={args.curve_step} does not represent {d} C exactly.")

    if args.reuse_block_cache:
        if not block_cache.exists() or not curve_cache.exists():
            raise FileNotFoundError("Need both block and curve caches with --reuse-block-cache.")
        print(f"Reusing {block_cache}")
        blocks=pd.read_csv(block_cache); curves=pd.read_csv(curve_cache)
        store={"r1":[blocks["r_1C"].to_numpy(float)],
               "rp1":[blocks["rp_1C_degCday"].to_numpy(float)],
               "c1":[blocks["crossing_depth_1C_degC"].to_numpy(float)],
               "weight":[np.cos(np.deg2rad(blocks["latitude"].to_numpy(float)))]}
        decomp_source="block-scale approximation on cache-only rerun"
    else:
        if not eobs.exists(): raise FileNotFoundError(eobs)
        if not strict_path.exists(): raise FileNotFoundError(strict_path)
        strict=xr.open_dataset(strict_path)
        tg=open_eobs_tg(eobs,chunks={"time":int(args.chunks_time)})
        ref=select_jja(tg,1991,2020)
        mask=strict["analysis_mask"]==1
        valid_lat=mask.any("longitude")
        lats=mask.latitude.values[np.asarray(valid_lat.values,bool)]
        lat_blocks=np.sort(np.unique(block_lower(lats,args.block_resolution)))
        store={"r1":[],"rp1":[],"c1":[],"weight":[]}
        bp=[]; cp=[]
        for k,latb in enumerate(lat_blocks,1):
            print(f"Stripe {k:02d}/{len(lat_blocks):02d}: {latb:.2f} to {latb+args.block_resolution:.2f} N")
            b,c=stripe_to_blocks(ref,strict,float(latb),args.block_resolution,
                                 args.min_native_cells,deltas,args.curve_step,store)
            if not b.empty: bp.append(b)
            if not c.empty: cp.append(c)
        if not bp: raise RuntimeError("No valid blocks produced.")
        blocks=pd.concat(bp,ignore_index=True).sort_values(
            ["baseline_ehd","lat_block","lon_block"],kind="mergesort").reset_index(drop=True)
        curves=pd.concat(cp,ignore_index=True)
        blocks.to_csv(block_cache,index=False); curves.to_csv(curve_cache,index=False)
        print(f"Wrote {block_cache}"); print(f"Wrote {curve_cache}")
        decomp_source="native-cell area-weighted exact log-variance decomposition"

    countries=load_country_boundaries(ne)
    blocks=assign_countries(blocks,countries)

    cont=continental_summary(blocks); cont.to_csv(outdir/"continental_summary.csv",index=False)
    decomp=occupancy_proximity_decomposition(store); decomp["source"]=decomp_source
    decomp.to_csv(outdir/"occupancy_proximity_decomposition.csv",index=False)
    corr=correlation_table(blocks); corr.to_csv(outdir/"block_metric_correlations.csv",index=False)

    pairs=build_disjoint_pairs(blocks,args.baseline_tolerance,args.minimum_distance_km)
    sums=[]; qs=[]
    for scope in ["europe","same_ar6","same_country"]:
        s,q=summarize_scope(pairs,scope); sums.append(s); qs.append(q)
    matched=pd.DataFrame(sums); quartiles=pd.concat(qs,ignore_index=True)
    matched.to_csv(outdir/"disjoint_matched_summary.csv",index=False)
    quartiles.to_csv(outdir/"disjoint_matched_quartiles.csv",index=False)

    figbase=outdir/"figure_recruitment_potential_audit"
    make_figure(blocks,quartiles,figbase,args.dpi)

    def cv(var,field="median_aw"):
        z=cont[cont.variable==var]
        return float(z.iloc[0][field]) if len(z) else np.nan
    def cr(p,y):
        z=corr[(corr.predictor==p)&(corr.outcome==y)]
        return float(z.iloc[0].spearman_rho) if len(z) else np.nan
    def sr(scope):
        return matched[matched.scope==scope].iloc[0]

    eu,ar6,ct=sr("europe"),sr("same_ar6"),sr("same_country")
    occ=decomp[decomp.component=="occupancy_var_log_R1"].iloc[0]
    prox=decomp[decomp.component=="proximity_var_log_C1"].iloc[0]
    cov=decomp[decomp.component=="occupancy_proximity_covariance"].iloc[0]

    report=f"""Recruitment-potential and later-response audit
==============================================
0.5-degree blocks: {len(blocks):,}
Reference-EHD matched pairs: {len(pairs):,}
Baseline-EHD tolerance: +/-{100*args.baseline_tolerance:.2f}%
Minimum pair separation: {args.minimum_distance_km:.1f} km

Mechanistic gate
----------------
RP1 is exact first-degree recruitment potential.
R1 is reservoir occupancy only.
C1 is mean crossing depth within the first-degree reservoir.

Median R1 = {100*cv('r_1C'):.3f}%
Median RP1 = {cv('rp_1C_degCday'):.3f} degC d
Median C1 = {cv('crossing_depth_1C_degC'):.3f} degC

Exact log-variance decomposition of RP1:
  occupancy contribution = {occ.fraction_of_var_log_RP1:.3f}
  proximity contribution = {prox.fraction_of_var_log_RP1:.3f}
  covariance contribution = {cov.fraction_of_var_log_RP1:.3f}
Source: {decomp_source}

PRIMARY novelty gate: disjoint later recruitment
------------------------------------------------
Reference R1 uses baseline temperatures in (P95-1, P95].
Recruitment during +1 -> +2 C uses baseline temperatures in (P95-2, P95-1].
These intervals do not overlap.

Block-scale Spearman rho:
  R1 vs +1->+2 C recruitment = {cr('r_1C','recruitment_1_to_2C_degCday'):.4f}
  R1 vs next-band occupancy = {cr('r_1C','band_fraction_1_to_2C'):.4f}

Matched-burden test, pairs oriented by reference R1:
  Europe: concordance={eu.disjoint_q12_concordance_pct:.2f}%;
          Q1 median disjoint recruitment contrast={eu.Q1_disjoint_q12_contrast_pct_median:.2f}%;
          Q4={eu.Q4_disjoint_q12_contrast_pct_median:.2f}%.
  Same AR6: concordance={ar6.disjoint_q12_concordance_pct:.2f}%;
            Q1={ar6.Q1_disjoint_q12_contrast_pct_median:.2f}%;
            Q4={ar6.Q4_disjoint_q12_contrast_pct_median:.2f}%.
  Same country: concordance={ct.disjoint_q12_concordance_pct:.2f}%;
                Q1={ct.Q1_disjoint_q12_contrast_pct_median:.2f}%;
                Q4={ct.Q4_disjoint_q12_contrast_pct_median:.2f}%.

Secondary trajectory diagnostics
--------------------------------
Median +1->+2 C total EHD response = {cv('response_1_to_2C_degCday'):.3f} degC d
Median +1->+2 C recruitment = {cv('recruitment_1_to_2C_degCday'):.3f} degC d
Median warming required to double reference EHD = {cv('warming_to_double_ehd_degC'):.3f} C

Interpretation guardrail
------------------------
The +1->+2 C RECRUITMENT outcome is the clean out-of-definition test because
its contributing baseline temperatures are disjoint from R1. The TOTAL
+1->+2 C response is not fully independent of R1: temperatures recruited
during the first degree are already extreme at +1 C and intensify during the
second degree. Curvature and doubling metrics are therefore secondary
trajectory diagnostics, not strict independence tests.

Decision rule
-------------
If reference R1 shows a clear monotonic Q1->Q4 gradient for disjoint +1->+2 C
recruitment, near-threshold structure contains empirical information about
broader sub-threshold distribution shape beyond its direct first-degree
definition. If the gradient is weak, R1 should be framed as a local
first-degree diagnostic and the revised paper should center exact recruitment
potential and the magnitude/geography of recruitment.
"""
    (outdir/"RECRUITMENT_POTENTIAL_AUDIT.txt").write_text(report)
    print("\n"+report)
    print(f"Wrote {outdir/'RECRUITMENT_POTENTIAL_AUDIT.txt'}")
    print(f"Wrote {outdir/'disjoint_matched_summary.csv'}")
    print(f"Wrote {outdir/'disjoint_matched_quartiles.csv'}")
    print(f"Wrote {figbase.with_suffix('.png')}")
    print(f"Wrote {figbase.with_suffix('.pdf')}")

if __name__=="__main__":
    main()
