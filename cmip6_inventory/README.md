# Frozen 22-model CMIP6 selection

`cmip6_tas_historical_ssp245_inventory.csv` fixes the exact **22 models, members,
model grids and forcing configurations** in the manuscript. Daily climate data
are read **directly from Google Cloud Zarr stores**, not bundled with the code.

The archive's original 35-entry catalog used other ensemble members for two models.
The frozen manuscript selection must not silently change:

| Model | Manuscript member | Original archived member |
|---|---|---|
| EC-Earth3-Veg | r1i1p1f1 | r2i1p1f1 |
| MIROC-ES2L | r1i1p1f1 | r1i1p1f2 |

**No manual entry of Zarr URLs is expected.** The `cmip6` workflow automatically
runs `resolve_cmip6_sources.py`, which queries the Pangeo catalog and searches
for each missing **exact** `source_id / member_id / grid_label / experiment / day / tas`
combination. Once found, its historical and SSP2-4.5 Zarr URLs are saved into the
inventory and reused on later runs. Nothing is downloaded except the catalog
metadata and the remotely accessed chunks needed by subsequent calculations.

You can also run the resolver separately:

```bash
python workflows/cmip6/source/resolve_cmip6_sources.py
```

Or resolve against an existing local catalog (reproducible/offline):

```bash
python workflows/cmip6/source/resolve_cmip6_sources.py --catalog pangeo-cmip6.csv
```

If a manuscript-selected member is absent from the queried cloud catalog,
resolution fails with its exact identity. **Cloud access does not guarantee that
every ensemble member is hosted**. In that case consult the underlying source
catalog or another supported data source; do not substitute a different member.
