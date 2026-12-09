#!/usr/bin/env python3
"""Check a truth table against the truth files written by the generator.

    python tools/compare_truth.py --truth /private/truth_table.json --truth-dir OUTPUT_DIR --run-tag TAG

For every row of the truth table (format: config/truth_table_TEMPLATE.json; 'old' is the generator index)
the file OUTPUT_DIR/truth_mock_{old:03d}_{TAG}.json is read and the simulation, cosmology, IA, m, dz and
baryon parameters are compared. The generator's file is what the code used; a difference means the table is
wrong for that data vector. Prints one line per row and exits with status 1 if anything differs or a file
is missing. Everything read and printed here is the truth of a blind challenge.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mock_config as mc                                                                    # noqa: E402

COSMOLOGY = {'Om': 'Omega_m', 's8': 'sigma_8', 'ns': 'n_s', 'h': 'h', 'Ob': 'Omega_b', 'mnu': 'm_nu',
             'w0': 'w0', 'wa': 'wa'}


def _close(a, b, rel=1e-4, absolute=1e-9):
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=absolute)


def differences(row, truth):
    """Names of the entries of a truth-table ROW that differ from a generator TRUTH file."""
    bad = []
    if row['sim'] != truth['sim_code']:
        bad.append('sim')
    for k, name in COSMOLOGY.items():
        if name in truth['cosmology'] and not _close(row[k], truth['cosmology'][name]):
            bad.append(k)
    if not _close(row['A1'], truth['A_IA']):
        bad.append('A1')
    if not _close(row['eta1'], truth['eta_IA']):
        bad.append('eta1')
    for k in ('m', 'dz'):
        if len(row[k]) != len(truth[k]) or not all(_close(a, b) for a, b in zip(row[k], truth[k])):
            bad.append(k)
    configured = truth.get('baryons_as_configured')
    if (row['bary'] is None) != (configured is None):
        bad.append('bary')
    elif configured is not None:
        expected = [configured['log10_M_c'], configured['theta_ej'], configured['log10_eta']]
        if not all(_close(a, b) for a, b in zip(row['bary'], expected)):
            bad.append('bary')
    return bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('truth', 'truth-dir', 'run-tag'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    mc.assert_private_location(a.truth, 'truth table')
    with open(a.truth) as fh:
        table = {k: v for k, v in json.load(fh).items() if not k.startswith('_')}
    failed = False
    for dv in sorted(table, key=int):
        row = table[dv]
        path = os.path.join(a.truth_dir, f"truth_mock_{int(row['old']):03d}_{a.run_tag}.json")
        if not os.path.exists(path):
            print(f'DV{int(dv):02d}: no generator truth file ({path})')
            failed = True
            continue
        with open(path) as fh:
            bad = differences(row, json.load(fh))
        print(f'DV{int(dv):02d}: ' + ('consistent' if not bad else 'DIFFERS in ' + ', '.join(bad)))
        failed = failed or bool(bad)
    sys.exit(1 if failed else 0)
