"""One synthetic mock through the whole chain, compared with the theory used for the validation.

A "simulation" without particle files: every shell is a Gaussian field with the CAMB spectrum
(maps.add_shells, the replacement of missing shells). make_mocks.generate_mock turns it into shear maps of 8
bins (no IA, no source clustering, no baryons), measure_2pcf.measure_mock measures xi+- over the full sky from
the noiseless maps with the n_gal weights, and dc2_theory.model predicts the vector. Above 62 arcmin (the
pixels are 27 arcmin at nside 128) the amplitude data/theory must be 1:

* xi-: within 3%. Over six realizations it was 0.995 +- 0.002 (rms 0.005).
* xi+: within 0.85 to 1.12. It is dominated by the largest scales: six realizations gave 0.957 +- 0.018
  (rms 0.043), so one realization cannot test it better.

This catches a wrong normalisation of the n(z) weights or of the lensing, a flipped shear component, weight
on empty pixels, and a data-vector order that differs between measurement and theory.
"""
import os

import camb
import healpy as hp
import numpy as np
import pyccl as ccl
import pytest

pytest.importorskip('treecorr')
import dc2_layout as layout                                                                  # noqa: E402
import dc2_theory as th                                                                      # noqa: E402
import make_mocks as mm                                                                      # noqa: E402
import measure_2pcf as m2                                                                    # noqa: E402

NSIDE = 128
N_SHELLS = 16
Z_MAX = 1.6
H, OMBH2, OMCH2, NS, AS = 0.7, 0.022, 0.12, 0.96, 2.1e-9


def camb_parameters():
    return camb.set_params(H0=100 * H, ombh2=OMBH2, omch2=OMCH2, ns=NS, As=AS, mnu=0.0,
                           NonLinear='NonLinear_both', halofit_version='takahashi')


def test_synthetic_mock_has_the_amplitude_of_the_theory(tmp_path):
    pars = camb_parameters()
    pars.set_matter_power(redshifts=[0.0], kmax=10.0)
    sigma8 = float(camb.get_results(pars).get_sigma8_0())
    omega_m, omega_b = (OMBH2 + OMCH2) / H ** 2, OMBH2 / H ** 2
    bundle = {'pars_camb': camb_parameters(),
              'cosmo_pyccl': ccl.Cosmology(Omega_c=omega_m - omega_b, Omega_b=omega_b, h=H, sigma8=sigma8, n_s=NS)}
    edges = np.linspace(Z_MAX, 0, N_SHELLS + 1)
    shells_info = {'Step': np.arange(1, N_SHELLS + 1), 'z_far': edges[:-1], 'z_near': edges[1:]}
    z = np.linspace(0, Z_MAX, 161)
    nz = np.array([np.exp(-0.5 * ((z - c) / 0.08) ** 2) for c in np.linspace(0.45, 1.15, 8)])
    np.savetxt(tmp_path / 'test.nz', np.column_stack([z, nz.T]))
    os.makedirs(tmp_path / 'sims' / 'G000')                               # no particle files: Gaussian shells

    settings = {'nside_maps': NSIDE, 'n_tomo': 8, 'max_z_lightcone': Z_MAX,
                'neff_total_arcmin2': 8 * 3 * hp.nside2npix(NSIDE) / (41253.0 * 3600),      # 3 sources per pixel and bin
                'sigma_e': 0.26, 'bias_sc': [0] * 8, 'ia': {'pivot_z0': 0.67, 'slab_shells': 5, 'drop_first': 3},
                'baryons': {'max_z_halo_catalog': 1.5, 'log10_mass_cut': 13, 'no_calib': True},
                'missing_shells': 'high_z', 'max_nz_weight_on_replacement_shells': 1.0, 'seed_base': 1,
                'do_catalog': False,
                'footprint': {'expected_area_deg2': 2330.0, 'area_tolerance': 0.05}}
    cfg = {'sim_code': 'G000', 'A_IA': 0.0, 'eta_IA': 0.0, 'm': [0.0] * 8, 'dz': [0.0] * 8,
           'ia_density_weighted': False, 'baryons': None}
    site = {'simulation_path': str(tmp_path / 'sims' / '{sim_code}'), 'nz_file': str(tmp_path / 'test.nz'),
            'baryon_base_params': 'unused', 'cache_dir': str(tmp_path / 'cache'), 'output_dir': str(tmp_path / 'out'),
            'twopoint_dir': str(tmp_path / 'xi'), 'footprint': 'unused'}
    sims_parameters = {'Omega_m': omega_m, 'Omega_b': omega_b, 'h': H, 'sigma_8': sigma8, 'n_s': NS, 'w0': -1.0,
                       'wa': 0.0, 'm_nu': 0.0}

    paths = mm.generate_mock(1, cfg, settings, site, 'e2e', sims_parameters, bundle, shells_info)
    m2.measure_mock([paths.maps(t) for t in range(8)], np.ones(hp.nside2npix(NSIDE), bool),
                    str(tmp_path / 'xi' / 'xipm_e2e'), shear_keys=('g1_map', 'g2_map'))
    data = layout.read_modelvector(tmp_path / 'xi' / 'xipm_e2e.modelvector')

    truth = {'Om': omega_m, 's8': sigma8, 'ns': NS, 'h': H, 'Ob': omega_b, 'mnu': 0.0, 'w0': -1.0, 'wa': 0.0,
             'A1': 0.0, 'eta1': 0.0, 'm': [0.0] * 8, 'dz': [0.0] * 8}
    window = th.pixel_window(NSIDE)
    theory = th.model(truth, np.column_stack([z, nz.T]), pixwin=lambda ell: np.maximum(window(ell), 1e-12))

    def amplitude(xi):
        i = layout.select(range(8), xi=xi, kmin=11)                       # theta > 62 arcmin
        return float(data[i] @ theory[i] / (theory[i] @ theory[i]))

    assert amplitude('m') == pytest.approx(1.0, abs=0.03)
    assert 0.85 < amplitude('p') < 1.12
