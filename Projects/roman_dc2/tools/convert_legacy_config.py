#!/usr/bin/env python3
"""Convert the private mock-configuration file of the November 2026 generator to the format of make_mocks.py.

    python tools/convert_legacy_config.py OLD.json NEW.json --ia-density-weighted true|false

Old format: {index: {sim_code, dv_code, A_IA, eta_IA, m, dz[, baryonify, baryon_params{M_c, theta_ej, eta}]}}
with M_c and eta given as log10 values. New format (config/mock_configs_TEMPLATE.json): units in the key
names (log10_M_c, theta_ej, log10_eta), baryons null for dark-matter-only mocks, and ia_density_weighted for
every mock. The November 2026 generator computed the IA term inside the source-clustering weighted sum:
--ia-density-weighted true reproduces it; false gives pure NLA. There is no default.

Both files are the truth of a blind challenge: neither may be inside the repository.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mock_config as mc                                                                    # noqa: E402
import products as pr                                                                       # noqa: E402

LEGACY_KEYS = {'sim_code', 'dv_code', 'A_IA', 'eta_IA', 'm', 'dz', 'baryonify', 'baryon_params'}


def convert(legacy, ia_density_weighted, n_tomo=8):
    """New-format dict from the legacy one. Raises ValueError on anything it does not understand."""
    mocks = {}
    for k, old in legacy.items():
        if k.startswith('_'):
            continue
        index = int(k)
        if set(old) - LEGACY_KEYS:
            raise ValueError(f"mock {index}: unknown keys {sorted(set(old) - LEGACY_KEYS)}")
        if 'dv_code' in old and old['dv_code'] != f'{index:03d}':
            raise ValueError(f"mock {index}: dv_code {old['dv_code']!r} differs from the index. Products are "
                             "named by generator index only; rename the key or the code.")
        baryonify = bool(old.get('baryonify', False))
        if baryonify != ('baryon_params' in old and old['baryon_params'] is not None):
            raise ValueError(f"mock {index}: baryonify and baryon_params disagree")
        baryons = None
        if baryonify:
            bp = old['baryon_params']
            if set(bp) != {'M_c', 'theta_ej', 'eta'}:
                raise ValueError(f"mock {index}: baryon_params must have M_c, theta_ej, eta")
            baryons = {'log10_M_c': bp['M_c'], 'theta_ej': bp['theta_ej'], 'log10_eta': bp['eta']}
        new = {'sim_code': old['sim_code'], 'A_IA': old['A_IA'], 'eta_IA': old['eta_IA'], 'm': list(old['m']),
               'dz': list(old['dz']), 'ia_density_weighted': bool(ia_density_weighted), 'baryons': baryons}
        mc.validate_mock_config(index, new, n_tomo)
        mocks[str(index)] = new
    return {'schema': mc.MOCK_SCHEMA, 'mocks': mocks}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('--ia-density-weighted', required=True, choices=('true', 'false'))
    ap.add_argument('--n-tomo', type=int, default=8)
    a = ap.parse_args()
    for path in (a.old, a.new):
        mc.assert_private_location(path, 'mock-configuration file')
    with open(a.old) as fh:
        legacy = json.load(fh)
    new = convert(legacy, a.ia_density_weighted == 'true', a.n_tomo)
    pr.write_json_atomic(a.new, new)
    print(f"wrote {a.new}: {len(new['mocks'])} mocks, ia_density_weighted = {a.ia_density_weighted}")
