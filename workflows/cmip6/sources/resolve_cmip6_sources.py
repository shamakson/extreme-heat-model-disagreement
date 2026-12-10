#!/usr/bin/env python3
"""Resolve missing, manuscript-pinned daily CMIP6 Zarr URLs from the Pangeo catalog.

This never selects a different climate model, member, grid, table or experiment.
It only fills empty historical_zstore / ssp245_zstore fields in the frozen 22-row
inventory. Resolved URLs are saved to the CSV, so subsequent runs use the same
stores without querying the catalog again.

Usage:
  python workflows/cmip6/source/resolve_cmip6_sources.py
  python workflows/cmip6/source/resolve_cmip6_sources.py --catalog my_catalog.csv
  python workflows/cmip6/source/resolve_cmip6_sources.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import tempfile
from pathlib import Path

import pandas as pd

CATALOG = 'https://cmip6.storage.googleapis.com/pangeo-cmip6.csv'
INVENTORY = Path('cmip6_inventory/cmip6_tas_historical_ssp245_inventory.csv')
CATALOG_COLUMNS = {'source_id', 'member_id', 'grid_label', 'experiment_id',
                   'table_id', 'variable_id', 'zstore'}
EXPERIMENTS = {'historical_zstore': 'historical', 'ssp245_zstore': 'ssp245'}


def load_manifest(path: Path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)
    needed = {'source_id', 'member_id', 'grid_label', *EXPERIMENTS}
    if not needed.issubset(cols):
        raise ValueError(f'Inventory lacks columns: {sorted(needed-set(cols))}')
    if len(rows) != 22 or len({r['source_id'] for r in rows}) != 22:
        raise ValueError('Inventory must have exactly 22 distinct manuscript models.')
    for r in rows:
        if not (r['source_id'] and r['member_id'] and r['grid_label']):
            raise ValueError(f'Incomplete model/member/grid selection: {r!r}')
    return cols, rows


def catalog_match(cat: pd.DataFrame, row: dict, experiment: str):
    """Find one exact daily tas Zarr store; prefer latest explicit catalog version."""
    exact = cat.loc[
        (cat.source_id == row['source_id']) &
        (cat.member_id == row['member_id']) &
        (cat.grid_label == row['grid_label']) &
        (cat.experiment_id == experiment) &
        (cat.table_id == 'day') &
        (cat.variable_id == 'tas')
    ].copy()
    exact = exact.dropna(subset=['zstore']).copy()
    exact['zstore'] = exact['zstore'].astype(str).str.strip()
    exact = exact[exact.zstore.str.startswith('gs://')].copy()
    if exact.empty:
        return None
    # CMIP6 version strings are ISO-like 'vYYYYMMDD'; keep exact source/member/grid.
    if 'version' in exact:
        version = exact['version'].fillna('').astype(str)
    else:
        version = exact['zstore'].str.extract(r'/(v\d{8})(?:/|$)', expand=False).fillna('')
    exact['_version_key'] = version
    exact = exact.sort_values(['_version_key','zstore'],kind='stable')
    return str(exact.iloc[-1]['zstore'])


def resolve(inventory: Path, catalog_source: str, *, dry_run=False):
    cols, rows = load_manifest(inventory)
    missing = [(r, col, exp) for r in rows for col, exp in EXPERIMENTS.items()
               if not r[col].strip()]
    if not missing:
        print('All 22 selected models have frozen historical and SSP2-4.5 Zarr URLs. No catalog request needed.')
        return []

    print(f'Resolving {len(missing)} missing cloud-store URLs from: {catalog_source}',flush=True)
    try:
        cat = pd.read_csv(catalog_source, dtype=str, low_memory=False)
    except Exception as exc:
        raise RuntimeError(f'Cannot read CMIP6 cloud catalog: {catalog_source}: {exc}') from exc
    if not CATALOG_COLUMNS.issubset(cat.columns):
        raise ValueError(f'Cloud catalog lacks columns: {sorted(CATALOG_COLUMNS-set(cat.columns))}')

    selections = []
    not_found = []
    for row, col, exp in missing:
        store = catalog_match(cat, row, exp)
        if store is None:
            not_found.append(f"{row['source_id']} {row['member_id']} {row['grid_label']} {exp} day/tas")
        else:
            selections.append((row, col, store))
            print(f"  {row['source_id']} {row['member_id']} {row['grid_label']} {exp} -> {store}")
    if not_found:
        raise RuntimeError(
            'These exact requested data sets are not present in the selected Pangeo catalog:\n  '
            + '\n  '.join(not_found)
            + '\nNo alternate ensemble member or grid was substituted. '
              'Check another catalog/data provider or document a justified selection change.')

    if dry_run:
        print('Dry run: inventory unchanged.')
        return selections
    for row, col, store in selections:
        row[col] = store
    inventory.parent.mkdir(parents=True,exist_ok=True)
    # Write atomically: a failed network lookup never leaves a half-updated inventory.
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='',
                                     dir=inventory.parent, prefix='.cmip6-resolved-',
                                     suffix='.csv', delete=False) as tmp:
        output_path=Path(tmp.name)
        writer=csv.DictWriter(tmp,fieldnames=cols)
        writer.writeheader(); writer.writerows(rows)
    try:
        os.replace(output_path,inventory)
    finally:
        if output_path.exists(): output_path.unlink()
    print(f'Saved {len(selections)} exact catalog URLs to {inventory}.')
    return selections


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,default=INVENTORY)
    p.add_argument('--catalog',default=CATALOG,
                   help='Pangeo catalog URL or a downloaded local CSV for offline use')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    resolve(args.inventory,args.catalog,dry_run=args.dry_run)


if __name__ == '__main__':
    main()
