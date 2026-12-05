"""
Golden-file tests for parameter sweep generation.

Uses the session-scoped tiny_sweep fixture (5T x 3phi x 4gs x 5z, all 4 methods).
"""

import numpy as np
import pytest

from tests.conftest import assert_or_store_golden

pytestmark = pytest.mark.integration


class TestSweepStructure:
    def test_required_keys(self, tiny_sweep):
        """Sweep should contain all required top-level keys."""
        required = ['T', 'phi', 'gs', 'z', 'P_GPa', 'Box', 'state_names']
        for key in required:
            assert key in tiny_sweep, f"Missing key: {key}"

    def test_state_names(self, tiny_sweep):
        """state_names should be ['T', 'phi', 'gs']."""
        assert tiny_sweep['state_names'] == ['T', 'phi', 'gs']

    def test_all_methods_present(self, tiny_sweep):
        """Box should contain all 4 anelastic methods."""
        methods = ['eburgers_psp', 'andrade_psp', 'xfit_mxw', 'xfit_premelt']
        for method in methods:
            assert method in tiny_sweep['Box'], f"Missing method: {method}"

    def test_box_keys_per_method(self, tiny_sweep):
        """Each method should have meanVs and meanQ."""
        for method in tiny_sweep['Box']:
            assert 'meanVs' in tiny_sweep['Box'][method]
            assert 'meanQ' in tiny_sweep['Box'][method]


class TestSweepShapes:
    def test_axis_lengths(self, tiny_sweep):
        """Sweep axes should have correct lengths."""
        assert len(tiny_sweep['T']) == 5
        assert len(tiny_sweep['phi']) == 3
        assert len(tiny_sweep['gs']) == 4
        assert len(tiny_sweep['z']) == 5

    def test_box_array_shapes(self, tiny_sweep):
        """Box arrays should have shape (5, 3, 4, 5) = (nT, nphi, ngs, nz)."""
        expected_shape = (5, 3, 4, 5)
        for method in tiny_sweep['Box']:
            assert tiny_sweep['Box'][method]['meanVs'].shape == expected_shape, \
                f"{method} meanVs shape mismatch"
            assert tiny_sweep['Box'][method]['meanQ'].shape == expected_shape, \
                f"{method} meanQ shape mismatch"


class TestSweepValues:
    def test_meanVs_golden(self, tiny_sweep, golden_dir, regenerate):
        """meanVs values for all methods should match golden."""
        arrays = {}
        for method in tiny_sweep['Box']:
            arrays[f'{method}_meanVs'] = tiny_sweep['Box'][method]['meanVs']
        golden = assert_or_store_golden(
            golden_dir, regenerate, "sweep_meanVs.npz", **arrays
        )
        if golden is not None:
            for method in tiny_sweep['Box']:
                key = f'{method}_meanVs'
                np.testing.assert_allclose(
                    tiny_sweep['Box'][method]['meanVs'],
                    golden[key],
                    rtol=1e-8,
                    err_msg=f"{method} meanVs mismatch",
                )

    def test_meanQ_golden(self, tiny_sweep, golden_dir, regenerate):
        """meanQ values for all methods should match golden."""
        arrays = {}
        for method in tiny_sweep['Box']:
            arrays[f'{method}_meanQ'] = tiny_sweep['Box'][method]['meanQ']
        golden = assert_or_store_golden(
            golden_dir, regenerate, "sweep_meanQ.npz", **arrays
        )
        if golden is not None:
            for method in tiny_sweep['Box']:
                key = f'{method}_meanQ'
                np.testing.assert_allclose(
                    tiny_sweep['Box'][method]['meanQ'],
                    golden[key],
                    rtol=1e-6,
                    err_msg=f"{method} meanQ mismatch",
                )

    def test_meanEta_golden(self, tiny_sweep, golden_dir, regenerate):
        """meanEta values (if present) should match golden."""
        arrays = {}
        has_eta = False
        for method in tiny_sweep['Box']:
            if 'meanEta' in tiny_sweep['Box'][method]:
                arrays[f'{method}_meanEta'] = tiny_sweep['Box'][method]['meanEta']
                has_eta = True
        if not has_eta:
            pytest.skip("No meanEta in sweep")
        golden = assert_or_store_golden(
            golden_dir, regenerate, "sweep_meanEta.npz", **arrays
        )
        if golden is not None:
            for key in arrays:
                np.testing.assert_allclose(
                    arrays[key], golden[key], rtol=1e-8,
                    err_msg=f"{key} mismatch",
                )


class TestSweepMethodDifferences:
    def test_methods_produce_distinct_vs(self, tiny_sweep):
        """Each method should produce distinct meanVs (not accidentally swapped)."""
        methods = list(tiny_sweep['Box'].keys())
        for i in range(len(methods)):
            for j in range(i + 1, len(methods)):
                vs_i = tiny_sweep['Box'][methods[i]]['meanVs']
                vs_j = tiny_sweep['Box'][methods[j]]['meanVs']
                assert not np.allclose(vs_i, vs_j, rtol=1e-4), \
                    f"{methods[i]} and {methods[j]} have nearly identical meanVs"

    def test_methods_produce_distinct_q(self, tiny_sweep):
        """Each method should produce distinct meanQ."""
        methods = list(tiny_sweep['Box'].keys())
        for i in range(len(methods)):
            for j in range(i + 1, len(methods)):
                q_i = tiny_sweep['Box'][methods[i]]['meanQ']
                q_j = tiny_sweep['Box'][methods[j]]['meanQ']
                assert not np.allclose(q_i, q_j, rtol=1e-4), \
                    f"{methods[i]} and {methods[j]} have nearly identical meanQ"

    def test_vs_physical_range(self, tiny_sweep):
        """All meanVs should be in physically reasonable range."""
        for method in tiny_sweep['Box']:
            vs = tiny_sweep['Box'][method]['meanVs']
            # Vs in km/s should be between 3.0 and 5.5
            assert np.all(vs > 3.0), f"{method}: Vs below 3.0 km/s"
            assert np.all(vs < 5.5), f"{method}: Vs above 5.5 km/s"

    def test_q_positive(self, tiny_sweep):
        """All meanQ values should be positive."""
        for method in tiny_sweep['Box']:
            q = tiny_sweep['Box'][method]['meanQ']
            assert np.all(q > 0), f"{method}: Q has non-positive values"


class TestWetSolidus:
    """solidus_water lowers Tsolidus -> xfit_premelt softens; eburgers unaffected."""

    @staticmethod
    def _params(**kw):
        from vbrcpy.vbr.generate_sweep import SweepParams
        return SweepParams(
            T=np.array([1200.0, 1350.0, 1450.0]),
            phi=np.array([0.0, 0.01]),
            gs=np.array([1000.0, 5000.0]),
            z_min=100.0, z_max=200.0, n_z=3, n_freq=3,
            anelastic_methods=['xfit_premelt', 'eburgers_psp'],
            viscous_method='HK2003',
            density_model='constant', rho=3300.0,
            **kw,
        )

    def test_wet_solidus_softens_xfit_premelt_only(self):
        from vbrcpy.vbr.generate_sweep import generate_parameter_sweep
        dry = generate_parameter_sweep(self._params(), verbose=False)
        wet = generate_parameter_sweep(
            self._params(solidus_H2O_melt_wt_pct=1.0), verbose=False)

        xd, xw = dry['Box']['xfit_premelt'], wet['Box']['xfit_premelt']
        assert np.all(xw['meanQ'] <= xd['meanQ'])
        assert np.all(xw['meanVs'] <= xd['meanVs'])
        assert not np.allclose(xw['meanQ'], xd['meanQ'])

        for k in ('meanVs', 'meanQ', 'meanEta'):
            np.testing.assert_array_equal(
                wet['Box']['eburgers_psp'][k], dry['Box']['eburgers_psp'][k])
        assert wet['solidus_H2O_melt_wt_pct'] == 1.0

    def test_yaml_parsing(self):
        from vbrcpy.vbr.generate_sweep import _parse_solidus_water
        assert _parse_solidus_water(None) == 0.0
        assert _parse_solidus_water({}) == 0.0
        assert _parse_solidus_water({'bulk_H2O_ppm': 100}) == pytest.approx(1.0)
        assert _parse_solidus_water({'bulk_H2O_ppm': 100, 'D_H2O': 0.02}) == pytest.approx(0.5)
        assert _parse_solidus_water({'melt_H2O_wt_pct': 0.3}) == pytest.approx(0.3)
        with pytest.raises(ValueError):
            _parse_solidus_water({'bulk_H2O_ppm': 100, 'melt_H2O_wt_pct': 1.0})
        with pytest.raises(ValueError):
            _parse_solidus_water({'bulk_ppm': 100})
        with pytest.raises(ValueError):
            _parse_solidus_water(100)

    def test_npz_roundtrip(self, tmp_path):
        from vbrcpy.vbr.generate_sweep import (
            generate_parameter_sweep, save_sweep, load_sweep)
        sweep = generate_parameter_sweep(
            self._params(solidus_H2O_melt_wt_pct=0.5), verbose=False)
        f = tmp_path / 'wet.npz'
        save_sweep(sweep, str(f), verbose=False)
        loaded = load_sweep(str(f))
        assert loaded['solidus_H2O_melt_wt_pct'] == pytest.approx(0.5)
        assert loaded['solidus_method'] == 'hirschmann'


class TestPerMethodViscosity:
    """viscous_method may be a {anelastic_method: viscous_method} mapping."""

    @staticmethod
    def _params(viscous_method):
        from vbrcpy.vbr.generate_sweep import SweepParams
        return SweepParams(
            T=np.array([1200.0, 1400.0]),
            phi=np.array([0.0, 0.01]),
            gs=np.array([1000.0, 5000.0]),
            z_min=100.0, z_max=150.0, n_z=2, n_freq=3,
            anelastic_methods=['xfit_premelt', 'eburgers_psp'],
            viscous_method=viscous_method,
            density_model='constant', rho=3300.0,
        )

    def test_mapping_matches_single_method_sweeps(self):
        from vbrcpy.vbr.generate_sweep import generate_parameter_sweep
        hk = generate_parameter_sweep(self._params('HK2003'), verbose=False)
        yt = generate_parameter_sweep(self._params('xfit_premelt'), verbose=False)
        mixed = generate_parameter_sweep(
            self._params({'xfit_premelt': 'xfit_premelt', 'eburgers_psp': 'HK2003'}),
            verbose=False)

        np.testing.assert_array_equal(
            mixed['Box']['xfit_premelt']['meanEta'], yt['Box']['xfit_premelt']['meanEta'])
        np.testing.assert_array_equal(
            mixed['Box']['eburgers_psp']['meanEta'], hk['Box']['eburgers_psp']['meanEta'])
        assert not np.allclose(hk['Box']['eburgers_psp']['meanEta'],
                               yt['Box']['eburgers_psp']['meanEta'])
        # Q / Vs are independent of the stored-viscosity choice
        for m in ('xfit_premelt', 'eburgers_psp'):
            for k in ('meanVs', 'meanQ'):
                np.testing.assert_array_equal(mixed['Box'][m][k], hk['Box'][m][k])
        assert mixed['viscous_methods'] == {
            'xfit_premelt': 'xfit_premelt', 'eburgers_psp': 'HK2003'}

    def test_resolve_viscous_methods(self):
        from vbrcpy.vbr.generate_sweep import resolve_viscous_methods
        methods = ['xfit_premelt', 'eburgers_psp']
        assert resolve_viscous_methods('xfit_premelt', methods) == {
            'xfit_premelt': 'xfit_premelt', 'eburgers_psp': 'xfit_premelt'}
        assert resolve_viscous_methods({'xfit_premelt': 'xfit_premelt'}, methods) == {
            'xfit_premelt': 'xfit_premelt', 'eburgers_psp': 'HK2003'}
        with pytest.raises(ValueError):
            resolve_viscous_methods({'andrade_psp': 'HK2003'}, methods)
        with pytest.raises(ValueError):
            resolve_viscous_methods('HZK2011', methods)
        with pytest.raises(ValueError):
            resolve_viscous_methods(['HK2003'], methods)

    def test_npz_roundtrip(self, tmp_path):
        from vbrcpy.vbr.generate_sweep import (
            generate_parameter_sweep, save_sweep, load_sweep)
        mapping = {'xfit_premelt': 'xfit_premelt', 'eburgers_psp': 'HK2003'}
        sweep = generate_parameter_sweep(self._params(mapping), verbose=False)
        f = tmp_path / 'mixed.npz'
        save_sweep(sweep, str(f), verbose=False)
        assert load_sweep(str(f))['viscous_methods'] == mapping


class TestMethodParams:
    """method_params overrides per-method parameters from params.py."""

    @staticmethod
    def _params(**kw):
        from vbrcpy.vbr.generate_sweep import SweepParams
        kw.setdefault('anelastic_methods', ['xfit_premelt', 'eburgers_psp'])
        kw.setdefault('viscous_method', {'xfit_premelt': 'xfit_premelt',
                                         'eburgers_psp': 'HK2003'})
        return SweepParams(
            T=np.array([1200.0, 1400.0]),
            phi=np.array([0.0, 0.01]),
            gs=np.array([1000.0, 5000.0]),
            z_min=100.0, z_max=200.0, n_z=2, n_freq=3,
            density_model='constant', rho=3300.0,
            **kw,
        )

    def test_no_overrides_is_unchanged(self):
        from vbrcpy.vbr.generate_sweep import generate_parameter_sweep
        a = generate_parameter_sweep(self._params(), verbose=False)
        b = generate_parameter_sweep(self._params(method_params={}), verbose=False)
        for m in a['Box']:
            for k in ('meanVs', 'meanQ', 'meanEta'):
                np.testing.assert_array_equal(a['Box'][m][k], b['Box'][m][k])

    def test_xfit_premelt_V_changes_eta_and_Q(self):
        """xfit_premelt Q must use the overridden viscosity, not the defaults."""
        from vbrcpy.vbr.generate_sweep import generate_parameter_sweep
        dry = generate_parameter_sweep(self._params(), verbose=False)
        mod = generate_parameter_sweep(
            self._params(method_params={'viscous': {'xfit_premelt': {'V': 2.0e-6}}}),
            verbose=False)
        xd, xm = dry['Box']['xfit_premelt'], mod['Box']['xfit_premelt']
        # Smaller V* -> lower viscosity -> lower Q at depth
        assert np.all(xm['meanEta'] <= xd['meanEta'])
        assert not np.allclose(xm['meanEta'], xd['meanEta'])
        assert not np.allclose(xm['meanQ'], xd['meanQ'])
        # eburgers_psp (own Maxwell scaling, HK2003 eta) is untouched
        for k in ('meanVs', 'meanQ', 'meanEta'):
            np.testing.assert_array_equal(
                mod['Box']['eburgers_psp'][k], dry['Box']['eburgers_psp'][k])

    def test_nested_overrides(self):
        """HK2003 'diff' and eburgers 'bg_only' are merged, not replaced."""
        from vbrcpy.vbr.generate_sweep import generate_parameter_sweep
        dry = generate_parameter_sweep(self._params(), verbose=False)
        mod = generate_parameter_sweep(self._params(method_params={
            'viscous': {'HK2003': {'diff': {'V': 2.0e-6}}},
            'anelastic': {'eburgers_psp': {'bg_only': {'Vstar': 2.0e-6}}},
        }), verbose=False)
        ed, em = dry['Box']['eburgers_psp'], mod['Box']['eburgers_psp']
        assert not np.allclose(ed['meanEta'], em['meanEta'])   # HK2003 diff V
        assert not np.allclose(ed['meanQ'], em['meanQ'])       # eburgers Vstar
        for k in ('meanVs', 'meanQ', 'meanEta'):
            np.testing.assert_array_equal(
                mod['Box']['xfit_premelt'][k], dry['Box']['xfit_premelt'][k])

    def test_validation_errors(self):
        from vbrcpy.vbr.generate_sweep import validate_method_params
        bad = [
            {'visc': {}},                                                   # section
            {'viscous': {'HZK2011x': {}}},                                  # method
            {'viscous': {'xfit_premelt': {'Vstar': 1e-6}}},                 # key typo
            {'viscous': {'HK2003': {'diff': 5e-6}}},                        # group as scalar
            {'viscous': {'xfit_premelt': {'V': 'abc'}}},                    # non-number
            {'viscous': {'HK2003': {'diff': {'Vx': 1}}}},                   # nested typo
            {'anelastic': {'xfit_premelt': {'include_direct_melt_effect': 1}}},  # controlled
            {'viscous': {'xfit_premelt': {'solidus_method': 'katz'}}},      # controlled
        ]
        for mp in bad:
            with pytest.raises(ValueError):
                validate_method_params(mp)

    def test_yaml_strings_and_roundtrip(self, tmp_path):
        """YAML loads '5e-6' as a string; it is converted, saved and reloaded."""
        import yaml
        from vbrcpy.vbr.generate_sweep import (
            validate_method_params, generate_parameter_sweep, save_sweep, load_sweep)
        mp = yaml.safe_load("viscous:\n  xfit_premelt: {V: 5e-6, m: 2.5}\n")
        assert mp['viscous']['xfit_premelt']['V'] == '5e-6'
        clean = validate_method_params(mp)
        assert clean['viscous']['xfit_premelt']['V'] == pytest.approx(5e-6)

        sweep = generate_parameter_sweep(
            self._params(anelastic_methods=['xfit_premelt'], viscous_method='xfit_premelt',
                         method_params=mp), verbose=False)
        f = tmp_path / 'mp.npz'
        save_sweep(sweep, str(f), verbose=False)
        assert load_sweep(str(f))['method_params'] == clean


class TestMeltEnhancement:
    """melt_enhancement switches on the HK2003 small-melt effect (x_phi_c)."""

    @staticmethod
    def _params(**kw):
        from vbrcpy.vbr.generate_sweep import SweepParams
        return SweepParams(
            T=np.array([1300.0, 1400.0]),
            phi=np.array([0.0, 0.005, 0.01]),
            gs=np.array([1000.0]),
            z_min=100.0, z_max=150.0, n_z=2, n_freq=3,
            anelastic_methods=['eburgers_psp', 'xfit_premelt'],
            viscous_method={'eburgers_psp': 'HK2003', 'xfit_premelt': 'xfit_premelt'},
            density_model='constant', rho=3300.0,
            **kw,
        )

    def test_hk2003_drops_once_melt_is_present(self):
        from vbrcpy.vbr.generate_sweep import generate_parameter_sweep
        off = generate_parameter_sweep(self._params(), verbose=False)
        on = generate_parameter_sweep(self._params(melt_enhancement=1), verbose=False)
        eo = np.log10(off['Box']['eburgers_psp']['meanEta'])
        en = np.log10(on['Box']['eburgers_psp']['meanEta'])
        # Melt-free state becomes "truly melt-free" (stiffer); with melt the
        # two agree, so on/off differ only at phi = 0
        assert np.all(en[:, 0] > eo[:, 0] + 0.3)
        np.testing.assert_allclose(en[:, 1:], eo[:, 1:], rtol=1e-10)
        # Within the "on" sweep, any melt drops eta sharply
        assert np.all(en[:, 0] - en[:, 1] > 0.3)
        # xfit_premelt viscosity and Q are independent of this switch
        for k in ('meanEta', 'meanQ', 'meanVs'):
            np.testing.assert_array_equal(on['Box']['xfit_premelt'][k], off['Box']['xfit_premelt'][k])

    def test_validation_and_yaml(self, tmp_path):
        import yaml
        from vbrcpy.vbr.generate_sweep import load_sweep_params_from_yaml
        with pytest.raises(ValueError):
            self._params(melt_enhancement=2)
        cfg = tmp_path / 'c.yaml'
        cfg.write_text(yaml.safe_dump({'sweep_generation': {'melt_enhancement': 1}}))
        assert load_sweep_params_from_yaml(str(cfg)).melt_enhancement == 1

    def test_npz_roundtrip_with_solidus(self, tmp_path):
        from vbrcpy.vbr.generate_sweep import generate_parameter_sweep, save_sweep, load_sweep
        from vbrcpy.vbr.thermal import calculate_solidus_K
        sweep = generate_parameter_sweep(self._params(melt_enhancement=1), verbose=False)
        f = tmp_path / 'me.npz'
        save_sweep(sweep, str(f), verbose=False)
        loaded = load_sweep(str(f))
        assert loaded['melt_enhancement'] == 1
        # Stored solidus matches the one the sweep computed at each depth
        expect = [float(np.ravel(calculate_solidus_K(P, method='hirschmann', depth_km=z / 1e3))[0])
                  for P, z in zip(sweep['P_GPa'], sweep['z'])]
        np.testing.assert_allclose(loaded['Tsolidus_K'], expect)
