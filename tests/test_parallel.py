"""
Parallel dispatch smoke test: verify parallel results match sequential.
"""

import os

import numpy as np
import pytest

from vbrcpy.parallel import (
    precompute_depth_averaged_sweep,
    run_locations_parallel,
)
from vbrcpy.prior import GrainSizePrior, MeltFractionPrior
from vbrcpy.data_processing import SeismicModelData
from vbrcpy.run_bayes import InversionConfig

pytestmark = pytest.mark.parallel

Z_RANGE = (75.0, 150.0)
METHOD = 'eburgers_psp'


class TestPrecomputeDepthAveraged:
    def test_shape(self, tiny_sweep):
        """Precomputed depth-averaged sweep should have shape (nT, nphi, ngs)."""
        avg = precompute_depth_averaged_sweep(tiny_sweep, METHOD, Z_RANGE)
        expected_shape = (
            len(tiny_sweep['T']),
            len(tiny_sweep['phi']),
            len(tiny_sweep['gs']),
        )
        assert avg['meanVs'].shape == expected_shape
        assert avg['meanQ'].shape == expected_shape

    def test_matches_manual_average(self, tiny_sweep):
        """Should match manual averaging over depth indices."""
        avg = precompute_depth_averaged_sweep(tiny_sweep, METHOD, Z_RANGE)
        z_m = tiny_sweep['z']
        z_inds = np.where(
            (z_m >= Z_RANGE[0] * 1e3) & (z_m <= Z_RANGE[1] * 1e3)
        )[0]
        raw_vs = tiny_sweep['Box'][METHOD]['meanVs']
        expected_vs = np.mean(raw_vs[:, :, :, z_inds], axis=3)
        np.testing.assert_allclose(avg['meanVs'], expected_vs, rtol=1e-12)


class TestParallelMatchesSequential:
    def test_2_locations_match(self, tiny_sweep):
        """2 locations via parallel (n_workers=2) should match sequential."""
        locations = [(35.0, -120.0), (36.0, -119.0)]
        names = ['loc1', 'loc2']
        z_ranges = [Z_RANGE, Z_RANGE]

        # Build SeismicModelData with synthetic observations
        vs_obs = np.array([4.3, 4.2])
        vs_err = np.array([0.05, 0.05])
        q_obs = np.array([80.0, 75.0])
        q_err = np.array([10.0, 10.0])
        depths = np.array([112.5, 112.5])  # midpoints

        seismic_data = SeismicModelData(
            locations=locations,
            names=names,
            z_ranges=z_ranges,
            depths=depths,
            Vs=vs_obs,
            Vs_error=vs_err,
            Q=q_obs,
            Q_error=q_err,
        )

        gs_prior = GrainSizePrior(gs_pdf_type='uniform_log')
        melt_prior = MeltFractionPrior(phi_prior_type='uniform')
        config = InversionConfig(
            save_ml_csv=False,
            default_vs_error=0.05,
            default_q_error=10.0,
            q_error_mode='absolute',
        )

        # Run sequential (1 worker)
        results_seq = run_locations_parallel(
            locations=locations,
            names=names,
            z_ranges=z_ranges,
            seismic_model_data=seismic_data,
            sweep=tiny_sweep,
            anelastic_method=METHOD,
            grain_size_prior=gs_prior,
            config=config,
            n_workers=1,
            use_vs=True,
            use_q=True,
            melt_fraction_prior=melt_prior,
            temperature_prior=None,
            lightweight_results=True,
        )

        # Run parallel (2 workers)
        results_par = run_locations_parallel(
            locations=locations,
            names=names,
            z_ranges=z_ranges,
            seismic_model_data=seismic_data,
            sweep=tiny_sweep,
            anelastic_method=METHOD,
            grain_size_prior=gs_prior,
            config=config,
            n_workers=2,
            use_vs=True,
            use_q=True,
            melt_fraction_prior=melt_prior,
            temperature_prior=None,
            lightweight_results=True,
        )

        # Compare ML estimates
        assert len(results_seq) == len(results_par) == 2

        for i in range(2):
            seq_ml = results_seq[i]['ml_est']
            par_ml = results_par[i]['ml_est']
            np.testing.assert_allclose(
                seq_ml['T']['ml'], par_ml['T']['ml'], rtol=1e-12,
                err_msg=f"Location {i}: T_ml mismatch"
            )
            np.testing.assert_allclose(
                seq_ml['phi']['ml'], par_ml['phi']['ml'], rtol=1e-12,
                err_msg=f"Location {i}: phi_ml mismatch"
            )
            np.testing.assert_allclose(
                seq_ml['gs']['ml'], par_ml['gs']['ml'], rtol=1e-12,
                err_msg=f"Location {i}: gs_ml mismatch"
            )
            np.testing.assert_allclose(
                seq_ml['predicted_Vs'], par_ml['predicted_Vs'], rtol=1e-12,
                err_msg=f"Location {i}: predicted_Vs mismatch"
            )


@pytest.mark.integration
class TestStreamingMultiMethod:
    """Streaming (>1000 locations) with 2 anelastic methods keeps both methods.

    Regression: the per-method stale-file cleanup used to delete the first
    method's streamed CSVs, and NetCDF conversion collapsed methods onto one
    (z, lat, lon) grid.
    """

    def test_both_methods_written(self, tiny_sweep, tmp_path):
        import pandas as pd
        import xarray as xr
        from vbrcpy.vbr.generate_sweep import save_sweep
        from vbrcpy.run_bayes import run_bayesian_inversion
        from vbrcpy.postprocessing import load_from_netcdf, netcdf_methods

        methods = ['eburgers_psp', 'xfit_premelt']
        sweep_file = tmp_path / 'sweep.npz'
        save_sweep(tiny_sweep, str(sweep_file), verbose=False)

        # 2 depths x 26 x 26 = 1352 locations (> 1000 -> streaming path)
        lat = np.linspace(-50, -45, 26)
        lon = np.linspace(-75, -70, 26)
        depth = np.array([100.0, 125.0])
        vs = np.full((2, 26, 26), 4.3) + 0.05 * np.random.default_rng(0).standard_normal((2, 26, 26))
        model = tmp_path / 'model.nc'
        xr.Dataset({'vs': (('depth', 'latitude', 'longitude'), vs)},
                   coords={'depth': depth, 'latitude': lat, 'longitude': lon}
                   ).to_netcdf(model)

        config = InversionConfig(
            location_mode='model', vs_file=str(model), q_file='prem',
            model_z_range=(90.0, 135.0),
            sweep_file=str(sweep_file), output_dir=str(tmp_path / 'out'),
            anelastic_methods=methods, obs_types='VsQ',
            default_vs_error=0.05, default_q_error=50.0, q_error_mode='absolute',
            save_plots=False, save_ml_csv=True, save_ml_netcdf=True,
            parallel_workers=2,
        )
        run_bayesian_inversion(config)

        inv_dir = config.resolve_inversion_dir()
        est = os.path.join(inv_dir, 'ml_estimates')
        df = pd.read_csv(os.path.join(est, 'viscosity.csv'))
        counts = df.groupby('anelastic_method').size().to_dict()
        assert counts == {m: 2 * 26 * 26 for m in methods}

        nc_dir = os.path.join(inv_dir, 'ml_estimates_nc')
        assert netcdf_methods(nc_dir) == sorted(methods)
        eta = {m: load_from_netcdf(nc_dir, ['log10_eta_mean'], method=m)['log10_eta_mean']
               for m in methods}
        for m in methods:
            assert np.isfinite(eta[m].values).all()
        assert not np.allclose(eta['eburgers_psp'], eta['xfit_premelt'])
        with pytest.raises(ValueError):
            load_from_netcdf(nc_dir, ['log10_eta_mean'])


class TestTemperatureDependentMeltPrior:
    """phi_prior_type 'temperature_dependent' in the parallel and sequential paths."""

    def test_parallel_matches_sequential_and_suppresses_melt(self, tiny_sweep):
        from vbrcpy.fitting import fit_preloaded_observations, extract_ml_estimates

        locations = [(35.0, -120.0), (36.0, -119.0)]
        names = ['loc1', 'loc2']
        z_ranges = [Z_RANGE, Z_RANGE]
        seismic_data = SeismicModelData(
            locations=locations, names=names, z_ranges=z_ranges,
            depths=np.array([112.5, 112.5]),
            Vs=np.array([4.3, 4.2]), Vs_error=np.array([0.05, 0.05]),
            Q=np.array([80.0, 75.0]), Q_error=np.array([10.0, 10.0]),
        )
        gs_prior = GrainSizePrior(gs_pdf_type='uniform_log')
        config = InversionConfig(save_ml_csv=False, default_vs_error=0.05,
                                 default_q_error=10.0, q_error_mode='absolute')
        # tiny_sweep spans T/T_solidus ~0.82-1.04 over this depth range; with
        # tn_onset = 1.1 no grid node may carry melt
        td = MeltFractionPrior(phi_prior_type='temperature_dependent', tn_onset=1.1)

        common = dict(locations=locations, names=names, z_ranges=z_ranges,
                      seismic_model_data=seismic_data, sweep=tiny_sweep,
                      anelastic_method=METHOD, grain_size_prior=gs_prior, config=config,
                      use_vs=True, use_q=True, temperature_prior=None,
                      lightweight_results=True)
        seq = run_locations_parallel(n_workers=1, melt_fraction_prior=td, **common)
        par = run_locations_parallel(n_workers=2, melt_fraction_prior=td, **common)
        uni = run_locations_parallel(
            n_workers=1, melt_fraction_prior=MeltFractionPrior(phi_prior_type='uniform'), **common)

        for i in range(2):
            for k in ('T', 'phi', 'gs'):
                np.testing.assert_allclose(seq[i]['ml_est'][k]['mean'], par[i]['ml_est'][k]['mean'],
                                           rtol=1e-12)
            assert seq[i]['ml_est']['phi']['mean'] < 1e-4
            assert uni[i]['ml_est']['phi']['mean'] > seq[i]['ml_est']['phi']['mean']

        # tn_onset = 1: only the T node above the solidus may carry melt
        from vbrcpy.prior import solidus_in_depth_range
        from vbrcpy.parallel import precompute_prior
        prior, _ = precompute_prior(tiny_sweep, gs_prior)
        from vbrcpy.prior import temperature_dependent_melt_prior
        td1 = MeltFractionPrior(phi_prior_type='temperature_dependent', tn_onset=1.0)
        Tsol = solidus_in_depth_range(tiny_sweep, Z_RANGE)
        p1 = temperature_dependent_melt_prior(prior, tiny_sweep['T'], tiny_sweep['phi'], Tsol, td1)
        melt_ok = (tiny_sweep['T'] + 273.0) / Tsol >= 1.0
        assert melt_ok.any() and not melt_ok.all()
        # p(phi>0 | T) relative to p(phi=0 | T): ~0 below the onset, 1 above
        ratio = p1[:, 1:, :] / p1[:, :1, :]
        assert np.all(ratio[~melt_ok] < 1e-5)
        np.testing.assert_allclose(ratio[melt_ok], 1.0)

        # fit_preloaded_observations (non-parallel code path) agrees
        import copy
        post, sw = fit_preloaded_observations(
            4.3, 0.05, 80.0, 10.0, Z_RANGE, METHOD, gs_prior,
            sweep=copy.deepcopy(tiny_sweep), melt_fraction_prior=td)
        ml = extract_ml_estimates(post, sw, METHOD)
        for k in ('T', 'phi', 'gs'):
            np.testing.assert_allclose(ml[k]['mean'], seq[0]['ml_est'][k]['mean'], rtol=1e-10)

    def test_run_tag(self):
        cfg = InversionConfig(phi_prior_type='temperature_dependent', phi_tn_onset=0.94)
        assert 'phiTD0.94' in cfg._auto_run_tag()
        cfg = InversionConfig(phi_prior_type='temperature_dependent',
                              phi_tn_onset=1.0, phi_tn_width=0.05)
        assert 'phiTD1w0.05' in cfg._auto_run_tag()
