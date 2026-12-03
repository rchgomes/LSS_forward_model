"""Configuration of the mocks: nothing has a default, units are checked, truth stays outside the repository."""
import copy
import fnmatch
import json
import subprocess

import pytest

import convert_legacy_config
import mock_config as mc
import products as pr

PROJECT = pr.REPOSITORY / 'Projects' / 'roman_dc2'
GOOD = {'sim_code': 'U000', 'A_IA': 0.5, 'eta_IA': -1.0, 'm': [0.01, -0.01], 'dz': [0.0, 0.02],
        'ia_density_weighted': False, 'baryons': {'log10_M_c': 14.0, 'theta_ej': 5.0, 'log10_eta': -1.0}}


def write(tmp_path, mocks, schema=mc.MOCK_SCHEMA):
    path = tmp_path / 'mock_configs.json'
    path.write_text(json.dumps({'schema': schema, 'mocks': mocks}))
    return path


def test_template_and_settings_load():
    template = PROJECT / 'config' / 'mock_configs_TEMPLATE.json'
    settings = mc.load_settings(PROJECT / 'config' / 'run_settings.json')
    mocks = mc.load_mock_configs(template, settings['n_tomo'])
    assert set(mocks) == {1, 2} and mocks[1]['baryons'] is None
    assert settings['ia'] == {'pivot_z0': 0.67, 'slab_shells': 5, 'drop_first': 3}
    site = mc.load_site(PROJECT / 'nersc' / 'site.json')
    assert site['baryon_base_params'] == str(pr.REPOSITORY / 'Data' / 'Baryonification_default_parameters.npy')
    assert mc.simulation_path(site, 'V012').endswith('/runsV/run012/')


def test_baryon_units():
    lin = mc.baryon_values_linear(GOOD['baryons'])
    assert lin == {'M_c': 1e14, 'theta_ej': 5.0, 'eta': 0.1}
    for bad in ({'log10_M_c': 1e14, 'theta_ej': 5.0, 'log10_eta': -1.0},        # linear mass
                {'log10_M_c': 14.0, 'theta_ej': 5.0, 'log10_eta': 0.1},         # linear eta
                {'log10_M_c': 14.0, 'theta_ej': -5.0, 'log10_eta': -1.0},
                {'M_c': 14.0, 'theta_ej': 5.0, 'eta': -1.0}):                   # keys without units
        with pytest.raises((ValueError, OverflowError)):
            mc.baryon_values_linear(bad)


@pytest.mark.parametrize('change', [
    lambda c: c.pop('ia_density_weighted'),                    # the IA treatment has no default
    lambda c: c.update(ia_density_weighted='true'),
    lambda c: c.pop('baryons'),                                # dark matter only is stated as null
    lambda c: c.update(m=[0.0]),
    lambda c: c.update(dz=[0.0, float('nan')]),
    lambda c: c.update(A_IA=None),
    lambda c: c.update(bias_sc=[1, 1]),                        # unknown key
    lambda c: c['baryons'].pop('theta_ej'),
])
def test_incomplete_or_wrong_configuration_is_rejected(tmp_path, change):
    cfg = copy.deepcopy(GOOD)
    change(cfg)
    with pytest.raises(ValueError, match='mock 3'):
        mc.load_mock_configs(write(tmp_path, {'3': cfg}), 2)


def test_valid_file_and_wrong_schema(tmp_path):
    assert mc.load_mock_configs(write(tmp_path, {'3': GOOD}), 2) == {3: GOOD}
    with pytest.raises(ValueError, match='convert_legacy_config'):
        mc.load_mock_configs(write(tmp_path, {'3': GOOD}, schema=None), 2)
    with pytest.raises(ValueError, match='no mock-configuration file'):
        mc.load_mock_configs(None, 2)


def test_truth_is_refused_inside_the_repository(tmp_path):
    inside = PROJECT / 'config' / 'mock_configs.json'
    with pytest.raises(ValueError, match='inside the repository'):
        mc.load_mock_configs(inside, 2)
    site = {'simulation_path': str(tmp_path / '{sim_code}'), 'cache_dir': str(PROJECT / 'cache'),
            'output_dir': str(tmp_path / 'out')}
    with pytest.raises(ValueError, match='inside the repository'):
        mc.RunPaths(site, {'nside_maps': 16}, 1, 'U000', 'tag')
    mc.assert_private_location(tmp_path / 'truth_table.json', 'truth table')


def test_products_are_named_by_generator_index(tmp_path):
    site = {'simulation_path': str(tmp_path / '{sim_code}'), 'cache_dir': str(tmp_path / 'cache'),
            'output_dir': str(tmp_path / 'out')}
    p = mc.RunPaths(site, {'nside_maps': 16}, 7, 'U000', 'tagA')
    assert p.maps(3).endswith('/out/mock_007_bin3_nside16_tagA.npy')
    assert p.catalog(3).endswith('/out/mock_007_bin3_catalog_nside16_tagA.npy')
    assert p.truth.endswith('/out/truth_mock_007_tagA.json')
    assert p.density.endswith('/cache/U000/delta_16.npy')
    assert 'mock007_tagA' in p.baryon_density and 'mock007_tagA' in p.baryon_params
    with pytest.raises(ValueError):
        mc.RunPaths(site, {'nside_maps': 16}, 7, 'U000', 'a/b')


def test_seeds_of_the_november_2026_generator():
    assert mc.mock_seeds(20261123, 12, 5) == ([20261123, 12, 5], 20261123 + 12000 + 5)
    assert mc.simulation_seed(1, 'U000') == mc.simulation_seed(1, 'U000') != mc.simulation_seed(1, 'U001')


def test_legacy_configuration_is_converted():
    legacy = {'_comment': 'x',
              '4': {'sim_code': 'U000', 'dv_code': '004', 'A_IA': 0.3, 'eta_IA': 1.0, 'm': [0.0, 0.1], 'dz': [0.0, 0.0]},
              '5': {'sim_code': 'V001', 'dv_code': '005', 'A_IA': 0.0, 'eta_IA': 0.0, 'm': [0.0, 0.0], 'dz': [0.0, 0.0],
                    'baryonify': True, 'baryon_params': {'M_c': 13.5, 'theta_ej': 4.0, 'eta': -0.5}}}
    new = convert_legacy_config.convert(legacy, True, n_tomo=2)
    assert new['schema'] == mc.MOCK_SCHEMA
    assert new['mocks']['4']['baryons'] is None and new['mocks']['4']['ia_density_weighted'] is True
    assert new['mocks']['5']['baryons'] == {'log10_M_c': 13.5, 'theta_ej': 4.0, 'log10_eta': -0.5}
    assert mc.baryon_values_linear(new['mocks']['5']['baryons'])['M_c'] == pytest.approx(10 ** 13.5)
    bad = copy.deepcopy(legacy)
    bad['4']['dv_code'] = '017'                 # a product name other than the generator index
    with pytest.raises(ValueError, match='dv_code'):
        convert_legacy_config.convert(bad, True, n_tomo=2)
    bad = copy.deepcopy(legacy)
    bad['5']['baryonify'] = False
    with pytest.raises(ValueError, match='disagree'):
        convert_legacy_config.convert(bad, True, n_tomo=2)


# ---------------------------------------------------------------------------------------------------------
# no truth in the tree
# ---------------------------------------------------------------------------------------------------------

PRIVATE_PATTERNS = ['*PRIVATE*', 'mock_configs*.json', 'truth_table*.json', 'truth_table*.csv', 'truth_table*.tsv',
                    'truth_mock_*.json', 'theory_DV*.npy', 'results*.csv', 'results*.log', '*.modelvector',
                    'xipm_*.npy']
PRIVATE_DIRECTORIES = ['theory_vectors', 'data_vectors']
TEMPLATES = {'mock_configs_TEMPLATE.json', 'truth_table_TEMPLATE.json'}


def repository_files():
    out = subprocess.run(['git', '-C', str(pr.REPOSITORY), 'ls-files', '--cached', '--others', '--exclude-standard'],
                         capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip('not a git checkout')
    return [f for f in out.stdout.splitlines() if f]


def test_no_truth_in_the_repository():
    """Only the two templates may match the names of private files, and they hold the fake values."""
    offending = []
    for f in repository_files():
        parts = f.split('/')
        if any(d in parts[:-1] for d in PRIVATE_DIRECTORIES):
            offending.append(f)
        elif any(fnmatch.fnmatch(parts[-1], p) for p in PRIVATE_PATTERNS) and parts[-1] not in TEMPLATES:
            offending.append(f)
    assert not offending, f'files that hold or derive from the truth are in the repository: {offending}'

    mocks = json.loads((PROJECT / 'config' / 'mock_configs_TEMPLATE.json').read_text())['mocks']
    for cfg in mocks.values():
        assert cfg['sim_code'] == 'U000' and cfg['A_IA'] == 0.0 and cfg['eta_IA'] == 0.0
        assert not any(cfg['m']) and not any(cfg['dz'])
        assert cfg['baryons'] in (None, {'log10_M_c': 14.0, 'theta_ej': 5.0, 'log10_eta': -1.0})
    table = json.loads((PROJECT / 'config' / 'truth_table_TEMPLATE.json').read_text())
    for k, row in table.items():
        if k.startswith('_'):
            continue
        assert row['sim'] == 'U000' and row['old'] == int(k) and row['A1'] == 0.0 and row['eta1'] == 0.0
        assert (row['Om'], row['s8'], row['ns'], row['h'], row['Ob'], row['mnu'], row['w0'], row['wa']) == \
            (0.3, 0.8, 0.96, 0.7, 0.045, 0.06, -1.0, 0.0)
        assert not any(row['m']) and not any(row['dz']) and row['bary'] in (None, [14.0, 5.0, -1.0])


def test_the_project_gitignore_lists_the_private_patterns():
    lines = (PROJECT / '.gitignore').read_text().splitlines()
    for p in PRIVATE_PATTERNS + [d + '/' for d in PRIVATE_DIRECTORIES]:
        assert p in lines
