import numpy as np
import xarray as xr
from threshold_recruitment.eobs import decomposition_grid, climatological_ehd_grid

def test_exact_threshold_partition():
    values=np.array([[-2.,-0.8,-0.2,0.2,1.7],[1.2,-1.6,-0.3,-1.2,0.5]])
    t=xr.DataArray(values[:,None,:],dims=['time','latitude','longitude'],coords={'time':[0,1],'latitude':[50.],'longitude':[1,2,3,4,5]})
    u=xr.DataArray(np.zeros((1,5)),dims=['latitude','longitude'],coords={'latitude':[50.],'longitude':[1,2,3,4,5]})
    d=decomposition_grid(t,u,0,1)
    assert np.allclose((d.intensification+d.recruitment).values,d.total_change.values,atol=1e-8)
    assert np.allclose(d.total_change.values,(climatological_ehd_grid(t,u,1)-climatological_ehd_grid(t,u,0)).values)

def test_r1_vs_exceedance_frequency():
    x=np.array([-0.7,-0.4,-0.2,0.2,1.5]);u=0.
    r1=np.mean((x>-1)&(x<=u))
    exceed=np.mean(x>u)
    assert np.isclose(r1,0.6) and np.isclose(exceed,0.4)

def test_factorial_sums_of_squares():
    s=np.array([[2.,4.,5.],[3.,5.,8.],[9.,10.,11.]])
    grand=s.mean();h=s.mean(axis=1)-grand;w=s.mean(axis=0)-grand
    hw=s-s.mean(axis=1)[:,None]-s.mean(axis=0)[None,:]+grand
    ss_h=3*np.sum(h*h);ss_w=3*np.sum(w*w);ss_hw=np.sum(hw*hw)
    assert np.isclose(ss_h+ss_w+ss_hw,np.sum((s-grand)**2))

def test_fold_scaling_and_predictions():
    import importlib.util
    path=__import__('pathlib').Path(__file__).resolve().parents[1]/'workflows/cmip6/source/07_model_evaluation_daily5deg.py'
    spec=importlib.util.spec_from_file_location('figure7_evaluator',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    x=np.column_stack((np.linspace(1,10,10),np.linspace(10,1,10)))
    y=np.linspace(0,5,10)+0.1*np.sin(np.arange(10))
    z=module.predictions(x,y)
    assert z.shape==(10,2) and np.all(np.isfinite(z))


def test_observational_reference_fields():
    from threshold_recruitment.eobs import reference_diagnostics
    dates=__import__('pandas').date_range('1991-01-01','2020-12-31',freq='D')
    t=xr.DataArray(np.sin(np.arange(len(dates))/17)[:,None,None]+np.zeros((len(dates),2,3)),
        dims=['time','latitude','longitude'],coords={'time':dates,'latitude':[40.,50.],
        'longitude':[7.,8.,9.]})
    ds=reference_diagnostics(t)
    for key in ('baseline_ehd','reservoir_1p0C','recruitment_0_to_1C','intensification_0_to_1C','threshold'):
        assert key in ds
    assert np.allclose(ds.recruitment_0_to_1C+ds.intensification_0_to_1C,ds.total_change_0_to_1C)
