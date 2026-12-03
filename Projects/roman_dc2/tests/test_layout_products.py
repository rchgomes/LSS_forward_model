"""Data-vector layout and product records."""
import numpy as np
import pytest

import dc2_layout as layout
import products as pr


def test_layout_numbers():
    assert (layout.N_PAIRS, layout.DV_LENGTH, layout.MODELVECTOR_LENGTH) == (36, 1080, 2115)
    assert layout.PAIRS[:9] == [(0, i) for i in range(8)] + [(1, 1)] and layout.PAIRS[-1] == (7, 7)
    assert np.allclose(layout.THETA, [2.9, 3.9, 5.2, 7.0, 9.3, 12.5, 16.7, 22.4, 29.9, 40.1, 53.7, 71.9, 96.3,
                                      129, 172.8], rtol=0.01)


def test_selections_have_the_sizes_of_the_validation_tables():
    bins = range(1, 8)
    assert len(layout.select(bins, kmin=7)) == 448
    assert len(layout.select(bins)) == 840
    assert len(layout.select(anybin=0)) == 240
    assert len(layout.select(anybin=0, kmin=5)) == 160
    assert len(layout.select(anybin=0, kmin=7)) == 128
    assert set(layout.select(bins)).isdisjoint(layout.select(anybin=0))
    assert len(layout.select(range(8))) == 1080 and layout.select(range(8), xi='m').min() == 540
    assert layout.THETA[7] > 20 > layout.THETA[6] and layout.THETA[5] > 10 > layout.THETA[4]
    with pytest.raises(ValueError):
        layout.select()


def test_data_vector_order_and_modelvector_round_trip(tmp_path):
    results = {layout.pair_key(i, j): {'xi_plus': 100 * i + 10 * j + np.arange(15) / 100.,
                                       'xi_minus': -(100 * i + 10 * j + np.arange(15) / 100.)}
               for (i, j) in layout.PAIRS}
    dv = layout.build_data_vector(results)
    assert dv.shape == (1080,) and np.array_equal(dv[540:], -dv[:540])
    assert dv[15 * 8] == 110.0 and dv[15 * 8 + 14] == 110.14            # pair (1, 1) is the ninth
    layout.write_modelvector(dv, tmp_path / 'v.modelvector')
    assert np.allclose(layout.read_modelvector(tmp_path / 'v.modelvector'), dv, rtol=1e-8)
    assert len((tmp_path / 'v.modelvector').read_text().splitlines()) == 2115
    del results['7_7']
    with pytest.raises(KeyError):
        layout.build_data_vector(results)


def test_product_states(tmp_path):
    product = tmp_path / 'a.npy'
    key = {'kind': 'x', 'values': [1, 2.5], 'nested': {'b': np.float32(1.5), 'a': np.arange(3)}}
    assert pr.product_state(product, key) == 'missing'
    assert pr.require_reusable(product, key, 'file') is False
    pr.save_npy_atomic(product, {'x': 1})
    assert pr.product_state(product, key) == 'unrecorded'
    with pytest.raises(RuntimeError, match='no record'):
        pr.require_reusable(product, key, 'file')
    pr.write_sidecar(product, key, store_key=False, note='n')
    assert pr.product_state(product, key) == 'current' and pr.require_reusable(product, key, 'file')
    assert 'key' not in pr.read_sidecar(product) and pr.read_sidecar(product)['note'] == 'n'
    other = dict(key, values=[1, 2.6])
    assert pr.product_state(product, other) == 'stale'
    with pytest.raises(RuntimeError, match='different configuration'):
        pr.require_reusable(product, other, 'file')
    assert pr.require_reusable(product, other, 'file', overwrite=True) is False
    assert not list(tmp_path.glob('*.partial*')) and not list(tmp_path.glob('*.tmp'))


def test_key_hash_is_independent_of_order_and_number_type():
    a = {'x': 1, 'y': [np.int64(2), np.float64(0.5)], 'z': {'p': True, 'q': None}}
    b = {'z': {'q': None, 'p': True}, 'y': (2, 0.5), 'x': 1}
    assert pr.key_hash(a) == pr.key_hash(b) != pr.key_hash(dict(a, x=2))
