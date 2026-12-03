"""Stage products with a record of what made them.

Every product of the pipeline gets a sidecar `<product>.meta.json` holding the hash of a key: a plain
description of everything the product depends on. A stage reuses a product only if its sidecar holds the hash
of the current key. A product without sidecar, or with another hash, is never reused silently: the stage
stops and says so. The sidecar is written after the product, and the product under a temporary name first,
so an interrupted job leaves nothing that looks complete.

Sidecars of products that depend on the mock configuration store the hash only, not the key.
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[2]


def plain(x):
    """JSON-serialisable copy of nested dicts, sequences, arrays and numpy scalars."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return [plain(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


def key_hash(key):
    """sha256 of the canonical JSON of KEY."""
    return hashlib.sha256(json.dumps(plain(key), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_hash():
    try:
        return subprocess.check_output(['git', '-C', str(REPOSITORY), 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def sidecar_path(product):
    return os.fspath(product) + '.meta.json'


def write_json_atomic(path, obj):
    tmp = os.fspath(path) + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(plain(obj), fh, indent=1)
    os.replace(tmp, path)


def write_sidecar(product, key, store_key=True, **info):
    meta = {'key_hash': key_hash(key), 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'package_git_hash': git_hash()}
    if store_key:
        meta['key'] = key
    meta.update(info)
    write_json_atomic(sidecar_path(product), meta)
    return meta


def read_sidecar(product):
    try:
        with open(sidecar_path(product)) as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def product_state(product, key):
    """'missing': no product; 'current': product with the sidecar of KEY; 'unrecorded': product without
    sidecar; 'stale': product made with another key."""
    if not os.path.exists(product):
        return 'missing'
    meta = read_sidecar(product)
    if meta is None:
        return 'unrecorded'
    return 'current' if meta.get('key_hash') == key_hash(key) else 'stale'


def require_reusable(product, key, what, overwrite=False):
    """True if PRODUCT is current and can be reused, False if it has to be made. A product that exists but
    was not made with KEY stops the run unless OVERWRITE (then it is remade)."""
    state = product_state(product, key)
    if state == 'current':
        return True
    if state in ('unrecorded', 'stale') and not overwrite:
        reason = ('has no record of how it was made' if state == 'unrecorded'
                  else 'was made with a different configuration')
        raise RuntimeError(f"{what} {product} exists but {reason}. Move it away, or run with --overwrite to "
                           "replace it" + (", or with --adopt to accept it as it is" if state == 'unrecorded' else '')
                           + ".")
    return False


def save_npy_atomic(path, obj):
    """np.save under a temporary name, then rename."""
    path = os.fspath(path)
    tmp = path[:-4] + '.partial.npy'
    np.save(tmp, obj, allow_pickle=True)
    os.replace(tmp, path)


def inside_repository(path):
    try:
        Path(path).resolve().relative_to(REPOSITORY)
        return True
    except ValueError:
        return False
