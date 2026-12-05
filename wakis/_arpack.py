# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Deterministic ARPACK start-vector helper for `eigs` and `eigsh`."""

import numpy as np


def arpack_v0(n, dtype=float, seed=0):
    """
    Deterministic ARPACK starting vector of length ``n`` [-] and ``dtype``.

    Draws standard normal entries from ``np.random.default_rng(seed)`` with a
    fixed default ``seed=0`` so that repeated `scipy.sparse.linalg.eigs` and
    `scipy.sparse.linalg.eigsh` calls are reproducible across runs and within
    the same process. For complex ``dtype``, real and imaginary parts are drawn
    sequentially as independent standard normal vectors.

    Parameters
    ----------
    n : int
        Vector length ``n >= 0`` [-].
    dtype : data-type, optional
        Target NumPy dtype (real or complex). Default ``float`` (``float64``).
    seed : int, optional
        Seed for ``np.random.default_rng(seed)`` [-]. Default ``0``.

    Returns
    -------
    v0 : ndarray of shape (n,)
        Deterministic starting vector with dtype ``np.dtype(dtype)``.
    """
    dt = np.dtype(dtype)
    rng = np.random.default_rng(seed)
    if np.issubdtype(dt, np.complexfloating):
        v0 = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        return v0.astype(dt, copy=False)
    return rng.standard_normal(n).astype(dt, copy=False)
