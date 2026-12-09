"""Configuration of the Roman DC2 mocks: the private per-mock file, the run settings and the site paths.

Three files, with different owners:

* mock configurations (PRIVATE, truth of a blind challenge): simulation, IA, m, dz, baryon parameters and the
  IA treatment of every mock. Never inside the repository; given by --mock-configs or ROMAN_DC2_MOCK_CONFIGS.
  Format: config/mock_configs_TEMPLATE.json (fake values).
* run settings (config/run_settings.json): what all mocks share: resolution, source density, shape noise,
  source-clustering bias, IA pivot and slab, baryonification limits, seed.
* site (nersc/site.json): where the simulations, inputs, cache and outputs are.

Units are in the key names: baryon parameters are log10_M_c [log10 Msun], theta_ej, log10_eta, and are
converted to the linear values BaryonForge takes by baryon_values_linear, with range checks.
"""
import json
import math
import os
import zlib

from products import REPOSITORY, inside_repository

MOCK_SCHEMA = 'roman_dc2.mock_configs/1'
SETTINGS_SCHEMA = 'roman_dc2.run_settings/1'
MOCK_KEYS = {'sim_code', 'A_IA', 'eta_IA', 'm', 'dz', 'ia_density_weighted', 'baryons'}
BARYON_KEYS = {'log10_M_c', 'theta_ej', 'log10_eta'}
ENV_MOCK_CONFIGS = 'ROMAN_DC2_MOCK_CONFIGS'


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_template(path):
    return 'TEMPLATE' in os.path.basename(os.fspath(path))


def assert_private_location(path, what):
    """Truth and everything derived from it stays outside the repository (templates excepted)."""
    if inside_repository(path) and not _is_template(path):
        raise ValueError(f"{what} {path} is inside the repository {REPOSITORY}. The mock configurations and "
                         "everything derived from them are the truth of a blind challenge: keep them outside.")


def baryon_values_linear(baryons):
    """BaryonForge values {'M_c', 'theta_ej', 'eta'} from the configured log10_M_c, theta_ej, log10_eta."""
    if set(baryons) != BARYON_KEYS:
        raise ValueError(f"baryons must have exactly the keys {sorted(BARYON_KEYS)}, found {sorted(baryons)}")
    if not all(_number(v) for v in baryons.values()):
        raise ValueError("baryon parameters must be finite numbers")
    out = {'M_c': 10.0 ** float(baryons['log10_M_c']), 'theta_ej': float(baryons['theta_ej']),
           'eta': 10.0 ** float(baryons['log10_eta'])}
    if not 1e10 < out['M_c'] < 1e17:
        raise ValueError(f"log10_M_c = {baryons['log10_M_c']} is not the log10 of a halo mass in Msun")
    if not 0.0 < out['eta'] < 1.0:
        raise ValueError(f"log10_eta = {baryons['log10_eta']}: eta must be between 0 and 1")
    if not out['theta_ej'] > 0:
        raise ValueError("theta_ej must be positive")
    return out


def validate_mock_config(index, cfg, n_tomo):
    """Raise ValueError unless CFG is a complete mock configuration. No key has a default."""
    where = f"mock {index}"
    if not isinstance(cfg, dict):
        raise ValueError(f"{where}: not an object")
    if set(cfg) != MOCK_KEYS:
        missing, extra = sorted(MOCK_KEYS - set(cfg)), sorted(set(cfg) - MOCK_KEYS)
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {extra}")
    if not isinstance(cfg['sim_code'], str) or len(cfg['sim_code']) < 2:
        raise ValueError(f"{where}: sim_code must be a string such as 'U000'")
    for k in ('A_IA', 'eta_IA'):
        if not _number(cfg[k]):
            raise ValueError(f"{where}: {k} must be a finite number")
    for k in ('m', 'dz'):
        v = cfg[k]
        if not isinstance(v, list) or len(v) != n_tomo or not all(_number(x) for x in v):
            raise ValueError(f"{where}: {k} must be a list of {n_tomo} finite numbers")
    if not isinstance(cfg['ia_density_weighted'], bool):
        raise ValueError(f"{where}: ia_density_weighted must be true or false")
    if cfg['baryons'] is not None:
        try:
            baryon_values_linear(cfg['baryons'])
        except (ValueError, TypeError) as e:
            raise ValueError(f"{where}: {e}") from None


def load_mock_configs(path, n_tomo):
    """{index: configuration} of every mock in the private file."""
    if not path:
        raise ValueError(f"no mock-configuration file: pass --mock-configs or set {ENV_MOCK_CONFIGS} to the "
                         "private JSON (format: config/mock_configs_TEMPLATE.json)")
    assert_private_location(path, 'mock-configuration file')
    with open(path) as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict) or raw.get('schema') != MOCK_SCHEMA or not isinstance(raw.get('mocks'), dict):
        raise ValueError(f"{path}: not a '{MOCK_SCHEMA}' file. A file of the November 2026 generator is "
                         "converted with tools/convert_legacy_config.py.")
    mocks = {}
    for k, cfg in raw['mocks'].items():
        try:
            index = int(k)
        except ValueError:
            raise ValueError(f"{path}: mock key {k!r} is not an integer index") from None
        if index < 0 or index > 999:
            raise ValueError(f"{path}: mock index {index} outside 0..999")
        validate_mock_config(index, cfg, n_tomo)
        mocks[index] = cfg
    return mocks


def load_settings(path):
    with open(path) as fh:
        s = json.load(fh)
    if s.get('schema') != SETTINGS_SCHEMA:
        raise ValueError(f"{path}: not a '{SETTINGS_SCHEMA}' file")
    required = {'nside_maps', 'n_tomo', 'max_z_lightcone', 'neff_total_arcmin2', 'sigma_e', 'bias_sc', 'ia',
                'baryons', 'missing_shells', 'max_nz_weight_on_replacement_shells', 'seed_base', 'do_catalog',
                'footprint'}
    if required - set(s):
        raise ValueError(f"{path}: missing settings {sorted(required - set(s))}")
    if len(s['bias_sc']) != s['n_tomo']:
        raise ValueError(f"{path}: bias_sc needs {s['n_tomo']} values")
    if set(s['ia']) != {'pivot_z0', 'slab_shells', 'drop_first'}:
        raise ValueError(f"{path}: ia needs pivot_z0, slab_shells, drop_first")
    if set(s['baryons']) != {'max_z_halo_catalog', 'log10_mass_cut', 'no_calib'}:
        raise ValueError(f"{path}: baryons needs max_z_halo_catalog, log10_mass_cut, no_calib")
    return {k: v for k, v in s.items() if not k.startswith('_')}


def load_site(path):
    """Site paths, with {repo} replaced by the repository root."""
    with open(path) as fh:
        site = {k: v for k, v in json.load(fh).items() if not k.startswith('_')}
    required = {'simulation_path', 'nz_file', 'baryon_base_params', 'cache_dir', 'output_dir', 'twopoint_dir',
                'footprint'}
    if required - set(site):
        raise ValueError(f"{path}: missing site entries {sorted(required - set(site))}")
    return {k: v.replace('{repo}', str(REPOSITORY)) if isinstance(v, str) else v for k, v in site.items()}


def simulation_path(site, sim_code):
    """Simulation directory of a code such as 'U000' (letter = suite, number = run)."""
    return site['simulation_path'].format(sim_code=sim_code, letter=sim_code[0], number=sim_code[1:])


def simulation_seed(seed_base, sim_code):
    """Seed of the Gaussian replacement shells of a simulation (the same for all mocks built on it)."""
    return [int(seed_base), zlib.crc32(sim_code.encode())]


def mock_seeds(seed_base, index, tomo):
    """(seed sequence of the position/noise generator, seed of the rotation stream) of one bin of one mock.
    These are the seeds of the November 2026 generator."""
    return [int(seed_base), int(index), int(tomo)], (int(seed_base) + 1000 * int(index) + int(tomo)) % (2 ** 32 - 1)


class RunPaths:
    """Names of everything one mock reads and writes. Products are named by the generator index of the mock;
    the released numbering is not known to this code."""

    def __init__(self, site, settings, index, sim_code, run_tag):
        if not run_tag or any(c in run_tag for c in '/ \t'):
            raise ValueError("run tag must be a non-empty string without '/' or spaces")
        self.index, self.sim_code, self.run_tag = int(index), sim_code, run_tag
        self.nside = int(settings['nside_maps'])
        self.label = f'{self.index:03d}'
        self.simulation = simulation_path(site, sim_code)
        self.cache = os.path.join(site['cache_dir'], sim_code)
        self.output_dir = site['output_dir']
        for path, what in ((self.cache, 'cache directory'), (self.output_dir, 'output directory')):
            assert_private_location(path, what)
        self.density = os.path.join(self.cache, f'delta_{self.nside}.npy')
        self.halo_catalog = os.path.join(self.cache, 'halo_catalog.parquet')
        self.baryon_density = os.path.join(self.cache, f'delta_b_{self.nside}_mock{self.label}_{run_tag}.npy')
        self.baryon_params = f'sys_baryo_mock{self.label}_{run_tag}.npy'           # inside self.cache
        self.checkpoints = os.path.join(self.cache, f'wl_ckpt_mock{self.label}_{run_tag}')
        self.truth = os.path.join(self.output_dir, f'truth_mock_{self.label}_{run_tag}.json')

    def maps(self, tomo):
        return os.path.join(self.output_dir, f'mock_{self.label}_bin{tomo}_nside{self.nside}_{self.run_tag}.npy')

    def catalog(self, tomo):
        return os.path.join(self.output_dir,
                            f'mock_{self.label}_bin{tomo}_catalog_nside{self.nside}_{self.run_tag}.npy')
