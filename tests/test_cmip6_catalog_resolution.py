"""Offline unit tests for manuscript-member cloud-store lookup (no data downloads)."""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1] / 'workflows/cmip6/source/resolve_cmip6_sources.py'
spec = importlib.util.spec_from_file_location('cmip6_resolver', CODE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def make_inventory(path):
    fields=['source_id','member_id','grid_label','historical_zstore','ssp245_zstore']
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i in range(22):
            w.writerow(dict(source_id=f'Model{i}',member_id='r1i1p1f1',grid_label='gn',
                historical_zstore='' if i==0 else f'gs://already/Model{i}/historical',
                ssp245_zstore='' if i==0 else f'gs://already/Model{i}/ssp245'))
    return path


def make_catalog(path,include_future=True):
    entries=[]
    for exp in ['historical']+(['ssp245'] if include_future else []):
        for member in ['r2i1p1f1','r1i1p1f1']:
            entries.append(dict(source_id='Model0',member_id=member,grid_label='gn',
                experiment_id=exp, table_id='day',variable_id='tas',
                zstore=f'gs://test/{exp}/{member}/v20220101'))
    pd.DataFrame(entries).to_csv(path,index=False)
    return path


def test_exact_manuscript_member_resolved(tmp_path):
    inv=make_inventory(tmp_path/'inventory.csv')
    cat=make_catalog(tmp_path/'catalog.csv')
    selections=module.resolve(inv,str(cat))
    assert len(selections)==2
    df=pd.read_csv(inv,dtype=str)
    assert 'r1i1p1f1' in df.loc[0,'historical_zstore']
    assert 'r1i1p1f1' in df.loc[0,'ssp245_zstore']
    assert 'r2i1p1f1' not in df.loc[0,'historical_zstore']
    # Already resolved: skip even a nonexistent cloud/catalog URL.
    assert module.resolve(inv,str(tmp_path/'absent.csv'))==[]


def test_failed_lookup_preserves_inventory(tmp_path):
    inv=make_inventory(tmp_path/'inventory.csv')
    cat=make_catalog(tmp_path/'catalog.csv',include_future=False)
    before=inv.read_bytes()
    with pytest.raises(RuntimeError, match='not present'):
        module.resolve(inv,str(cat))
    assert inv.read_bytes()==before


def test_dry_run_does_not_mutate(tmp_path):
    inv=make_inventory(tmp_path/'inventory.csv')
    cat=make_catalog(tmp_path/'catalog.csv')
    before=inv.read_bytes()
    module.resolve(inv,str(cat),dry_run=True)
    assert inv.read_bytes()==before
