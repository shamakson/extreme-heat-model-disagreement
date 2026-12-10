#!/usr/bin/env python3
"""Prepare common 5-degree inputs without running the legacy prediction model.

Calls only load_ensemble() from the originally supplied
07_figure4_model_spread.py. This routine aggregates native-grid future
diagnostics and writes diagnostics/ensemble/Fig4_common_grid_predictors.nc.
The resulting file is required by 08_crossed_counterfactual_compute.py and
10_multimember_internal_variability.py.

Run from the repository root:
    python scripts/07a_prepare_common_grid.py
"""
from __future__ import annotations
import importlib.util
from pathlib import Path


source = Path(__file__).with_name('07_figure4_model_spread.py')
spec = importlib.util.spec_from_file_location('legacy_common_grid', source)
if spec is None or spec.loader is None:
    raise RuntimeError(f'Cannot load common-grid source: {source}')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
ensemble = module.load_ensemble()
output = module.OUTPUT_COMMON
if not output.exists():
    raise RuntimeError(f'Expected common-grid file not written: {output}')
print(f'Common-grid product: {output}')
print(f'Models included: {len(ensemble["model_names"])}')
print('No historical/near-threshold predictive CV was run.')
