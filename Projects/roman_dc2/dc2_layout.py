"""Layout of the Roman CPIP DC2 cosmic-shear data vector, shared by measurement, theory and validation.

Length 1080: xi+ (540 values) then xi- (540). Within each, the 36 tomographic pairs in the order
(0,0), (0,1) ... (0,7), (1,1) ... (7,7), and 15 theta values per pair. theta bins are logarithmic between
2.5 and 200 arcmin. A .modelvector file has 2115 lines "index value"; lines from 1080 on are zero padding
(the 3x2pt layout of the challenge). Bin indices are 0-based here; "bin 1" of the documentation is index 0.
"""
import numpy as np

N_TOMO = 8
N_THETA = 15
THETA_MIN_ARCMIN = 2.5
THETA_MAX_ARCMIN = 200.0
PAIRS = [(i, j) for i in range(N_TOMO) for j in range(i, N_TOMO)]
N_PAIRS = len(PAIRS)                                   # 36
DV_LENGTH = 2 * N_PAIRS * N_THETA                      # 1080
MODELVECTOR_LENGTH = 2115
THETA_EDGES = np.geomspace(THETA_MIN_ARCMIN, THETA_MAX_ARCMIN, N_THETA + 1)      # arcmin
THETA = np.sqrt(THETA_EDGES[1:] * THETA_EDGES[:-1])                              # geometric centres


def pair_key(i, j):
    """Key of a tomographic pair in the dict written by the measurement ('i_j')."""
    return f'{i}_{j}'


def build_data_vector(results):
    """1080-vector from the measurement dict {'i_j': {'xi_plus': ..., 'xi_minus': ...}}."""
    xip = np.concatenate([np.asarray(results[pair_key(i, j)]['xi_plus'], dtype=float) for (i, j) in PAIRS])
    xim = np.concatenate([np.asarray(results[pair_key(i, j)]['xi_minus'], dtype=float) for (i, j) in PAIRS])
    if xip.size != N_PAIRS * N_THETA or xim.size != N_PAIRS * N_THETA:
        raise ValueError(f"expected {N_THETA} theta values for each of the {N_PAIRS} pairs")
    return np.concatenate([xip, xim])


def write_modelvector(data_vector, path):
    data_vector = np.asarray(data_vector, dtype=float)
    if data_vector.shape != (DV_LENGTH,):
        raise ValueError(f"data vector has shape {data_vector.shape}, expected ({DV_LENGTH},)")
    dv = np.zeros(MODELVECTOR_LENGTH)
    dv[:DV_LENGTH] = data_vector
    with open(path, 'w') as fh:
        for k, v in enumerate(dv):
            fh.write(f'{k} {v:.8e}\n')


def read_modelvector(path):
    a = np.loadtxt(path)
    if a.shape != (MODELVECTOR_LENGTH, 2) or not np.all(a[:, 0] == np.arange(MODELVECTOR_LENGTH)):
        raise ValueError(f'unexpected format: {path}')
    if not np.all(a[DV_LENGTH:, 1] == 0):
        raise ValueError(f'non-zero padding: {path}')
    return a[:DV_LENGTH, 1]


def select(bins=None, xi='pm', kmin=0, kmax=N_THETA, anybin=None):
    """Indices of the data vector: pairs with both bins in BINS, or (ANYBIN) the pairs that include that bin;
    theta indices kmin <= k < kmax; XI contains 'p' and/or 'm'."""
    if (bins is None) == (anybin is None):
        raise ValueError("give either bins or anybin")
    out = []
    for n, (i, j) in enumerate(PAIRS):
        ok = (i in bins and j in bins) if anybin is None else (i == anybin or j == anybin)
        if not ok:
            continue
        if 'p' in xi:
            out += list(range(N_THETA * n + kmin, N_THETA * n + kmax))
        if 'm' in xi:
            out += list(range(N_PAIRS * N_THETA + N_THETA * n + kmin, N_PAIRS * N_THETA + N_THETA * n + kmax))
    return np.array(sorted(out))
