"""IPCC AR6 European-region and Natural Earth polygon intersection."""
import numpy as np
import xarray as xr

AR6_EUROPE_ABBREVS = ('GIC','NEU','WCE','EEU','MED')


def ar6_europe_mask(lon,lat):
    import regionmask
    regions = regionmask.defined_regions.ar6.land
    available = {str(ab):int(num) for ab,num in zip(regions.abbrevs,regions.numbers)}
    missing = set(AR6_EUROPE_ABBREVS) - set(available)
    if missing: raise RuntimeError(f'Missing expected AR6 region labels: {sorted(missing)}')
    mask = regions.mask(lon,lat)
    numbers = [available[ab] for ab in AR6_EUROPE_ABBREVS]
    envelope = mask.isin(numbers)
    region_number = mask.where(envelope)
    region_number.attrs['selected_number_to_abbrev']=';'.join(f'{available[ab]}:{ab}' for ab in AR6_EUROPE_ABBREVS)
    return envelope,region_number


def polygon_mask_from_geometry(lon,lat,geometry):
    import shapely
    lo,la=np.meshgrid(np.asarray(lon.values,float),np.asarray(lat.values,float))
    try:
        present=shapely.contains_xy(geometry,lo,la)
    except AttributeError:
        from shapely.vectorized import contains
        present=contains(geometry,lo,la)
    return xr.DataArray(present,dims=('latitude','longitude'),
                        coords={'latitude':lat.values,'longitude':lon.values})
