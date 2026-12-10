#!/usr/bin/env python3
"""Two scientific workflows, seven final plotting programs. Run from repository root."""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OBS=ROOT/'workflows/observations/source'
CMIP=ROOT/'workflows/cmip6/source'
PLOTS=[
 '01_observed_matched_climates.py','02_observed_distribution.py',
 '03_identical_warming.py','04_future_decomposition.py',
 '05_intermodel_spread.py','06_crossed_attribution.py',
 '07_historical_model_evaluation.py',
]

def command(args):
    print('+',' '.join(map(str,args)),flush=True)
    env=os.environ.copy();env['PYTHONPATH']=str(ROOT)+os.pathsep+env.get('PYTHONPATH','')
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,env=env,check=True)

def config(path):
    if not path.is_file():raise FileNotFoundError(f'Copy config/data_paths.example.json to {path} and set the input paths')
    return json.loads(path.read_text())

def link_data(link,target):
    target=Path(target).expanduser().resolve()
    if not target.is_file():raise FileNotFoundError(f'Missing configured source data: {target}')
    link.parent.mkdir(parents=True,exist_ok=True)
    if link.is_symlink():
        if link.resolve()!=target:link.unlink()
        else:return
    if link.exists() and link.resolve()!=target:
        raise FileExistsError(f'{link} already exists and is not the selected input; move it before rerunning')
    if not link.exists():link.symlink_to(target)

def observation_workflow(cfg):
    link_data(ROOT/'data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc',cfg['eobs_daily_netcdf'])
    steps=[
      (OBS/'04_compute_reference_europe.py',[]),
      (OBS/'05_first_empirical_test.py',[]),
      (OBS/'13_recruitment_potential_later_response.py',[]),
      (OBS/'14_subthreshold_persistence_balanced_matching.py',['--n-replicates','1000']),
      (OBS/'10_compare_tail_metrics.py',[]),
      (OBS/'21_supplement_S2_partial_tail_metrics.py',[]),
    ]
    for path,args in steps:command([path,*args])
    print('Observation workflow complete: strict diagnostics, block curves, matching and descriptor CSVs.')

def cmip_workflow(cfg):
    inventory=ROOT/'cmip6_inventory/cmip6_tas_historical_ssp245_inventory.csv'
    import pandas as pd
    df=pd.read_csv(inventory)
    if len(df)!=22:raise ValueError(f'Expected exactly 22 manuscript models, found {len(df)}')
    # Resolve missing exact ensemble-member URLs automatically from the Pangeo
    # cloud catalog. The resolver refuses to substitute another member or grid.
    # Already pinned URLs never trigger another catalog request.
    catalog = cfg.get('cmip6_catalog_csv')
    resolver_args = [CMIP/'resolve_cmip6_sources.py', '--inventory', inventory]
    if catalog:
        resolver_args += ['--catalog', catalog]
    command(resolver_args)
    link_data(ROOT/'data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc',cfg['eobs_daily_netcdf'])
    for path,args in [
      (CMIP/'01_historical_diagnostics.py',['--all']),
      (CMIP/'05_equal_warming_figure2.py',['--compute','--all']),
      (CMIP/'06_future_decomposition.py',['--all']),
      (CMIP/'07a_prepare_common_grid.py',[]),
      (CMIP/'08_crossed_counterfactual_compute.py',['--all']),
    ]:command([path,*args])
    # Figure 7 must use the JJA-first, daily-aggregation-before-P95 method.
    if cfg.get('figure7_eobs_daily_5deg_netcdf','').startswith('/ABSOLUTE/PATH/'):
        # Default full path from the configured E-OBS and the 22 CMIP6 Zarr stores.
        command([CMIP/'07_prepare_jja_daily5deg.py','--eobs',ROOT/'data/raw/tg_ens_mean_0.1deg_reg_v31.0e.nc',
                 '--inventory',inventory])
        eobs=ROOT/'diagnostics/observations/figure7_daily5deg/EOBS.nc'
        models=ROOT/'diagnostics/observations/figure7_daily5deg/models'
    else:
        eobs=Path(cfg['figure7_eobs_daily_5deg_netcdf'])
        models=Path(cfg['figure7_cmip6_daily_5deg_directory'])
    command([CMIP/'07_model_evaluation_daily5deg.py','--eobs',eobs,'--models-dir',models,
             '--inventory',inventory])
    print('CMIP6 workflow complete: native diagnostics, uniform shifts, SSP2–4.5, crossed responses and JJA-first model validation.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['observations','cmip6','figures','check'])
    p.add_argument('figure_numbers',nargs='*',type=int,help='Plot subset of figures 1–7 (default all)')
    p.add_argument('--config',type=Path,default=ROOT/'config/data_paths.json')
    args=p.parse_args()
    if args.action=='observations':observation_workflow(config(args.config))
    elif args.action=='cmip6':cmip_workflow(config(args.config))
    elif args.action=='figures':
        numbers=args.figure_numbers or list(range(1,8))
        for number in numbers:
            if number not in range(1,8):raise ValueError('Figure numbers must be 1..7')
            plot=ROOT/'figures'/PLOTS[number-1]
            extra=[]
            if number==7:
                extra=['--csv',ROOT/'figures/main/Fig7_four_panel_incremental_R1_LOOCV.csv',
                       '--out',ROOT/'figures/main/Fig7_model_evaluation']
            command([plot,*extra])
    elif args.action=='check':
        import pandas as pd
        df=pd.read_csv(ROOT/'cmip6_inventory/cmip6_tas_historical_ssp245_inventory.csv')
        assert len(df)==22 and df.source_id.nunique()==22 and df.institution_id.nunique()==14
        for f in PLOTS: assert (ROOT/'figures'/f).is_file(),f
        print('PASS: 2 workflows, 7 final plotting scripts, 22 models, 14 institutions.')
        for row in df.itertuples():
            if pd.isna(row.historical_zstore) or pd.isna(row.ssp245_zstore):
                print(f'CLOUD LOOKUP REQUIRED: {row.source_id} {row.member_id} (automatically resolved by run.py cmip6)')
        print('Data are not included. Complete config/data_paths.json before running analyses.')
if __name__=='__main__':main()
