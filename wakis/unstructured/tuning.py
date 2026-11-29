# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Reduced-basis derivative tuning of S-parameters on morphed tetrahedral meshes.

Constructs a real orthonormal Galerkin basis from frequency-domain solution
vectors and their first and second shape derivatives at greedily selected
expansion frequencies, paired with a second-order Taylor expansion of the
Whitney stiffness and mass matrices (or exact morphed reassembly).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "TuningModel",
    "build_tuning_model",
    "resonance",
    "s_taylor",
]


def _pick_expansion(residuals):
    """Select the band-frequency index with the largest full-space residual."""
    return int(np.argmax(residuals))


def _second_order_terms(dp, terms2):
    """
    Evaluate the quadratic Taylor contribution ``1/2 sum_{i,j} dp_i dp_j (K_ij, M_ij)``.

    Parameters
    ----------
    dp : array_like, shape (n_par,)
        Parameter offsets.
    terms2 : tuple of (ndarray, ndarray)
        Reduced second-derivative tensors ``(K2_hat, M2_hat)`` of shape
        ``(n_par, n_par, rank, rank)``.

    Returns
    -------
    K2, M2 : ndarray of float, shape (rank, rank)
        Second-order reduced stiffness and mass corrections.
    """
    K2_hat, M2_hat = terms2
    dp_arr = np.atleast_1d(np.asarray(dp, dtype=float))
    w_ij = 0.5 * np.outer(dp_arr, dp_arr)
    K2 = np.einsum("ij,ijab->ab", w_ij, K2_hat)
    M2 = np.einsum("ij,ijab->ab", w_ij, M2_hat)
    return K2, M2


def _normalize_vels(vels):
    """Normalize `vels` to a list of `(n_nodes, 3)` float arrays."""
    v_arr = np.asarray(vels, dtype=float)
    if v_arr.ndim == 2:
        return [v_arr]
    return [np.asarray(v, dtype=float) for v in vels]


def _orthonormal_real_basis(complex_cols, svd_rtol):
    """
    Real orthonormal basis `Q` of `[Re X, Im X]` with unit-scaled columns via SVD.

    Parameters
    ----------
    complex_cols : list of ndarray, each shape (n_free, P)
        Complex solution / derivative blocks.
    svd_rtol : float
        Relative singular-value truncation threshold.

    Returns
    -------
    Q : ndarray of float, shape (n_free, rank)
        Orthonormal basis columns.
    s_kept : ndarray of float, shape (rank,)
        Retained singular values.
    """
    real_cols = []
    for blk in complex_cols:
        for col in (np.real(blk), np.imag(blk)):
            for c in range(col.shape[1]):
                v = col[:, c]
                nrm = float(np.linalg.norm(v))
                if nrm > 0.0:
                    real_cols.append(v / nrm)
    C = np.column_stack(real_cols)
    U_svd, s_svd, _ = np.linalg.svd(C, full_matrices=False)
    keep = s_svd >= float(svd_rtol) * s_svd[0]
    return U_svd[:, keep], s_svd[keep]


class TuningModel:
    """
    Reduced-order Galerkin model for fast S-parameter shape tuning.

    Attributes
    ----------
    n_par : int
        Number of geometric design parameters.
    rank : int
        Dimension of the real orthonormal reduced basis `Q`.
    converged : bool
        Whether the greedy expansion loop reached `max(residual) < tol_residual`.
    expansion_freqs_hz : ndarray of float
        Expansion frequencies selected by the greedy loop [Hz].
    residual_history : ndarray of float
        Maximum band residual at `dp = 0` after each greedy round.
    singular_values : ndarray of float
        Retained singular values of the column-scaled snapshot matrix.
    cond_max : float
        Largest 2-norm condition number of the reduced system matrix across
        `freqs_hz` at `dp = 0`.
    freqs_hz : ndarray of float
        Nominal frequency band [Hz].
    """

    def __init__(
        self,
        problem,
        vels,
        freqs_hz,
        order,
        Q,
        singular_values,
        converged,
        expansion_freqs_hz,
        residual_history,
        cond_max,
        K0,
        M0,
        K0_hat,
        M0_hat,
        K1_hat,
        M1_hat,
        K2_hat,
        M2_hat,
        W_hat,
    ):
        self.problem = problem
        self.vels = vels
        self.n_par = len(vels)
        self.order = int(order)
        self.Q = Q
        self.rank = int(Q.shape[1])
        self.singular_values = np.asarray(singular_values, dtype=float)
        self.converged = bool(converged)
        self.expansion_freqs_hz = np.asarray(expansion_freqs_hz, dtype=float)
        self.residual_history = np.asarray(residual_history, dtype=float)
        self.cond_max = float(cond_max)
        self.freqs_hz = np.asarray(freqs_hz, dtype=float)

        self._K0 = K0
        self._M0 = M0
        self._K0_hat = K0_hat
        self._M0_hat = M0_hat
        self._K1_hat = K1_hat
        self._M1_hat = M1_hat
        self._K2_hat = K2_hat
        self._M2_hat = M2_hat
        self._W_hat = W_hat

    def _taylor_reduced_operators(self, dp_arr):
        """Reduced `(K_hat, M_hat)` from the Taylor series in `dp_arr`."""
        K_hat = self._K0_hat + np.einsum("i,iab->ab", dp_arr, self._K1_hat)
        M_hat = self._M0_hat + np.einsum("i,iab->ab", dp_arr, self._M1_hat)
        if self.order == 2:
            K2, M2 = _second_order_terms(dp_arr, (self._K2_hat, self._M2_hat))
            K_hat = K_hat + K2
            M_hat = M_hat + M2
        return 0.5 * (K_hat + K_hat.T), 0.5 * (M_hat + M_hat.T)

    def s_matrix(self, dp, freqs_hz=None, matrix="taylor"):
        """
        Evaluate the reduced-model S-matrix at parameter offset `dp`.

        Parameters
        ----------
        dp : float or array_like, shape (n_par,)
            Parameter offset [m].
        freqs_hz : float or array_like, shape (nf,), optional
            Frequencies [Hz] (default `self.freqs_hz`).
        matrix : {"taylor", "exact"}, optional
            Use the projected Taylor expansion of `(K, M)` (default ``"taylor"``)
            or project the exactly reassembled `K(X(dp)), M(X(dp))` (``"exact"``).

        Returns
        -------
        S : ndarray of complex, shape (nf, P, P)
            Reduced-model scattering matrix across `freqs_hz`.
        """
        dp_arr = np.atleast_1d(np.asarray(dp, dtype=float))
        if dp_arr.shape != (self.n_par,):
            raise ValueError(f"dp must have shape {(self.n_par,)}, got {dp_arr.shape}")
        freqs = (
            self.freqs_hz
            if freqs_hz is None
            else np.atleast_1d(np.asarray(freqs_hz, dtype=float))
        )

        if matrix == "taylor":
            K_hat, M_hat = self._taylor_reduced_operators(dp_arr)
        elif matrix == "exact":
            nodes_dp = self.problem.morphed_nodes(self.vels, dp_arr)
            K_ex, M_ex = self.problem.assemble(nodes_m=nodes_dp)
            K_hat = self.Q.T @ (K_ex @ self.Q)
            M_hat = self.Q.T @ (M_ex @ self.Q)
            K_hat = 0.5 * (K_hat + K_hat.T)
            M_hat = 0.5 * (M_hat + M_hat.T)
        else:
            raise ValueError("matrix must be 'taylor' or 'exact'")

        P = self.problem.n_ports
        eye_p = np.eye(P, dtype=complex)
        W_hat = self._W_hat
        out = np.empty((freqs.size, P, P), dtype=complex)
        for k, f in enumerate(freqs):
            f_val = float(f)
            w = 2.0 * np.pi * f_val
            Y = self.problem.port_admittance(f_val)
            rY = np.sqrt(Y)
            A_hat = K_hat - (w**2) * M_hat + 1j * w * (W_hat * Y[None, :]) @ W_hat.T
            y = np.linalg.solve(A_hat, 1j * w * W_hat)
            out[k] = 2.0 * (rY[:, None] * (W_hat.T @ y) * rY[None, :]) - eye_p
        return out

    def residual(self, dp, freqs_hz=None):
        """
        Relative full-space residual ``max_e ||A(X(dp), f) Q y_e - b_e||_2 / ||b_e||_2``.

        Uses the exactly reassembled full sparse matrices `K(X(dp)), M(X(dp))`
        and the reduced solution `y_e` of the Taylor matrix model (matvecs only,
        no full factorization).

        Parameters
        ----------
        dp : float or array_like, shape (n_par,)
            Parameter offset [m].
        freqs_hz : float or array_like, shape (nf,), optional
            Frequencies [Hz] (default `self.freqs_hz`).

        Returns
        -------
        rho : ndarray of float, shape (nf,)
            Maximum relative residual across port excitations at each frequency.
        """
        dp_arr = np.atleast_1d(np.asarray(dp, dtype=float))
        if dp_arr.shape != (self.n_par,):
            raise ValueError(f"dp must have shape {(self.n_par,)}, got {dp_arr.shape}")
        freqs = (
            self.freqs_hz
            if freqs_hz is None
            else np.atleast_1d(np.asarray(freqs_hz, dtype=float))
        )

        if np.all(dp_arr == 0.0):
            K_ex, M_ex = self._K0, self._M0
        else:
            nodes_dp = self.problem.morphed_nodes(self.vels, dp_arr)
            K_ex, M_ex = self.problem.assemble(nodes_m=nodes_dp)

        K_hat, M_hat = self._taylor_reduced_operators(dp_arr)
        KQ = K_ex @ self.Q
        MQ = M_ex @ self.Q
        W = self.problem.W
        W_hat = self._W_hat
        w_norms = np.linalg.norm(W, axis=0)

        rho = np.empty(freqs.size, dtype=float)
        for k, f in enumerate(freqs):
            f_val = float(f)
            w = 2.0 * np.pi * f_val
            Y = self.problem.port_admittance(f_val)
            A_hat = K_hat - (w**2) * M_hat + 1j * w * (W_hat * Y[None, :]) @ W_hat.T
            y = np.linalg.solve(A_hat, 1j * w * W_hat)
            port_proj = Y[:, None] * (W_hat.T @ y)
            res_vec = KQ @ y - (w**2) * (MQ @ y) + 1j * w * (W @ port_proj - W)
            b_norms = w * w_norms
            rho[k] = float(np.max(np.linalg.norm(res_vec, axis=0) / b_norms))
        return rho


def build_tuning_model(
    problem,
    vels,
    freqs_hz,
    order=2,
    basis=("x0", "xi", "xij"),
    tol_residual=1e-6,
    max_expansions=12,
    svd_rtol=1e-10,
):
    """
    Build a reduced-basis derivative tuning model across `freqs_hz`.

    Parameters
    ----------
    problem : ShapeProblem
        Frequency-domain Whitney-Hodge shape problem.
    vels : sequence of array_like (n_nodes, 3) or array_like (n_par, n_nodes, 3)
        Nodal velocity fields per parameter (each validated via `check_velocity`).
    freqs_hz : array_like, shape (nf,)
        Frequency band [Hz].
    order : {1, 2}, optional
        Taylor expansion order for the system matrices `K(dp), M(dp)` (default ``2``).
    basis : tuple of str, optional
        Derivative orders included in the basis from ``{"x0", "xi", "xij"}``
        (default ``("x0", "xi", "xij")``; ``"x0"`` is always required).
    tol_residual : float, optional
        Greedy convergence threshold on the maximum relative band residual at
        `dp = 0` (default ``1e-6``).
    max_expansions : int, optional
        Maximum number of expansion frequencies (default ``12``).
    svd_rtol : float, optional
        Relative singular-value cutoff for orthonormalizing the real basis
        (default ``1e-10``).

    Returns
    -------
    TuningModel
        Assembled reduced-basis tuning model.
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    basis_set = set(basis)
    if "x0" not in basis_set or not basis_set.issubset({"x0", "xi", "xij"}):
        raise ValueError(
            "basis must be a subset of {'x0', 'xi', 'xij'} containing 'x0'"
        )
    v_list = _normalize_vels(vels)
    for v in v_list:
        problem.check_velocity(v)
    n_par = len(v_list)
    freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    if freqs.size == 0:
        raise ValueError("freqs_hz must be non-empty")

    K0, M0 = problem.assemble()
    K1 = []
    M1 = []
    for v in v_list:
        dK, dM = problem.assemble_derivative(v)
        K1.append(dK)
        M1.append(dM)

    need_second = (order == 2) or ("xij" in basis_set)
    K2 = [[None] * n_par for _ in range(n_par)]
    M2 = [[None] * n_par for _ in range(n_par)]
    if need_second:
        for i in range(n_par):
            for j in range(i, n_par):
                d2K, d2M = problem.assemble_second_derivative(v_list[i], v_list[j])
                K2[i][j] = K2[j][i] = d2K
                M2[i][j] = M2[j][i] = d2M

    need_xi = ("xi" in basis_set) or ("xij" in basis_set)
    need_xij = "xij" in basis_set

    W = problem.W
    w_norms = np.linalg.norm(W, axis=0)
    P = problem.n_ports
    n_free = problem.n_free

    Y_band = np.array([problem.port_admittance(float(f)) for f in freqs])
    w_band = 2.0 * np.pi * freqs

    snapshots = []
    expansion_freqs = []
    residual_history = []
    converged = False
    idx = int(len(freqs) // 2)

    Q = None
    s_kept = None
    K0_hat = None
    M0_hat = None
    W_hat = None

    for _ in range(int(max_expansions)):
        f_exp = float(freqs[idx])
        expansion_freqs.append(f_exp)
        w = 2.0 * np.pi * f_exp
        _, U0, lu = problem.solve(f_exp, K=K0, M=M0)
        snapshots.append(U0)

        Xi = []
        if need_xi:
            for i in range(n_par):
                rhs_i = K1[i] @ U0 - (w**2) * (M1[i] @ U0)
                xi = -np.reshape(lu.solve(rhs_i), (n_free, P))
                Xi.append(xi)
                if "xi" in basis_set:
                    snapshots.append(xi)

        if need_xij:
            for i in range(n_par):
                for j in range(i, n_par):
                    rhs_ij = (
                        (K2[i][j] @ U0 - (w**2) * (M2[i][j] @ U0))
                        + (K1[i] @ Xi[j] - (w**2) * (M1[i] @ Xi[j]))
                        + (K1[j] @ Xi[i] - (w**2) * (M1[j] @ Xi[i]))
                    )
                    xij = -np.reshape(lu.solve(rhs_ij), (n_free, P))
                    snapshots.append(xij)

        Q, s_kept = _orthonormal_real_basis(snapshots, svd_rtol)
        KQ0 = K0 @ Q
        MQ0 = M0 @ Q
        K0_hat = 0.5 * (Q.T @ KQ0 + (Q.T @ KQ0).T)
        M0_hat = 0.5 * (Q.T @ MQ0 + (Q.T @ MQ0).T)
        W_hat = Q.T @ W

        rho = np.empty(freqs.size, dtype=float)
        for k in range(freqs.size):
            wk = w_band[k]
            Yk = Y_band[k]
            A_hat = (
                K0_hat - (wk**2) * M0_hat + 1j * wk * (W_hat * Yk[None, :]) @ W_hat.T
            )
            y = np.linalg.solve(A_hat, 1j * wk * W_hat)
            port_proj = Yk[:, None] * (W_hat.T @ y)
            res_vec = KQ0 @ y - (wk**2) * (MQ0 @ y) + 1j * wk * (W @ port_proj - W)
            rho[k] = float(np.max(np.linalg.norm(res_vec, axis=0) / (wk * w_norms)))

        max_rho = float(np.max(rho))
        residual_history.append(max_rho)
        if max_rho < float(tol_residual):
            converged = True
            break
        if len(expansion_freqs) < int(max_expansions):
            idx = _pick_expansion(rho)

    rank = int(Q.shape[1])
    K1_hat = np.empty((n_par, rank, rank), dtype=float)
    M1_hat = np.empty((n_par, rank, rank), dtype=float)
    for i in range(n_par):
        Ki_h = Q.T @ (K1[i] @ Q)
        Mi_h = Q.T @ (M1[i] @ Q)
        K1_hat[i] = 0.5 * (Ki_h + Ki_h.T)
        M1_hat[i] = 0.5 * (Mi_h + Mi_h.T)

    K2_hat = np.zeros((n_par, n_par, rank, rank), dtype=float)
    M2_hat = np.zeros((n_par, n_par, rank, rank), dtype=float)
    if order == 2:
        for i in range(n_par):
            for j in range(i, n_par):
                Kij_h = Q.T @ (K2[i][j] @ Q)
                Mij_h = Q.T @ (M2[i][j] @ Q)
                Kij_h = 0.5 * (Kij_h + Kij_h.T)
                Mij_h = 0.5 * (Mij_h + Mij_h.T)
                K2_hat[i, j] = K2_hat[j, i] = Kij_h
                M2_hat[i, j] = M2_hat[j, i] = Mij_h

    cond_max = 0.0
    for k in range(freqs.size):
        wk = w_band[k]
        Yk = Y_band[k]
        A_hat = K0_hat - (wk**2) * M0_hat + 1j * wk * (W_hat * Yk[None, :]) @ W_hat.T
        cond_max = max(cond_max, float(np.linalg.cond(A_hat)))

    return TuningModel(
        problem=problem,
        vels=v_list,
        freqs_hz=freqs,
        order=order,
        Q=Q,
        singular_values=s_kept,
        converged=converged,
        expansion_freqs_hz=expansion_freqs,
        residual_history=residual_history,
        cond_max=cond_max,
        K0=K0,
        M0=M0,
        K0_hat=K0_hat,
        M0_hat=M0_hat,
        K1_hat=K1_hat,
        M1_hat=M1_hat,
        K2_hat=K2_hat,
        M2_hat=M2_hat,
        W_hat=W_hat,
    )


def s_taylor(problem, vels, freqs_hz, dp, order=1):
    """
    Taylor series of the S-matrix itself around `dp = 0` at every frequency.

    Evaluates `x_0`, `x_i`, and (for `order == 2`) `x_ij` by full sparse LU
    factorization and back-substitution at every frequency in `freqs_hz`.

    Parameters
    ----------
    problem : ShapeProblem
        Frequency-domain Whitney-Hodge shape problem.
    vels : sequence of array_like (n_nodes, 3) or array_like (n_par, n_nodes, 3)
        Nodal velocity fields per parameter.
    freqs_hz : float or array_like, shape (nf,)
        Frequencies [Hz].
    dp : float or array_like, shape (n_par,)
        Parameter offsets [m].
    order : {1, 2}, optional
        Taylor series order (default ``1``).

    Returns
    -------
    S : ndarray of complex, shape (nf, P, P)
        Taylor-extrapolated scattering matrix across `freqs_hz`.
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    v_list = _normalize_vels(vels)
    for v in v_list:
        problem.check_velocity(v)
    n_par = len(v_list)
    dp_arr = np.atleast_1d(np.asarray(dp, dtype=float))
    if dp_arr.shape != (n_par,):
        raise ValueError(f"dp must have shape {(n_par,)}, got {dp_arr.shape}")
    freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float))

    cache = getattr(problem, "_s_taylor_cache", None)
    if cache is None:
        cache = {}
        problem._s_taylor_cache = cache

    key = (
        freqs.tobytes(),
        tuple(v.tobytes() for v in v_list),
    )
    entry = cache.get(key)
    if entry is None or (order == 2 and entry["d2S"] is None):
        K0, M0 = problem.assemble()
        K1 = []
        M1 = []
        for v in v_list:
            dK, dM = problem.assemble_derivative(v)
            K1.append(dK)
            M1.append(dM)

        K2 = [[None] * n_par for _ in range(n_par)]
        M2 = [[None] * n_par for _ in range(n_par)]
        if order == 2:
            for i in range(n_par):
                for j in range(i, n_par):
                    d2K, d2M = problem.assemble_second_derivative(v_list[i], v_list[j])
                    K2[i][j] = K2[j][i] = d2K
                    M2[i][j] = M2[j][i] = d2M

        P = problem.n_ports
        n_free = problem.n_free
        W = problem.W
        S0_arr = np.empty((freqs.size, P, P), dtype=complex)
        dS1_arr = np.empty((freqs.size, n_par, P, P), dtype=complex)
        d2S_arr = (
            np.empty((freqs.size, n_par, n_par, P, P), dtype=complex)
            if order == 2
            else None
        )

        for k, f in enumerate(freqs):
            f_val = float(f)
            w = 2.0 * np.pi * f_val
            rY = np.sqrt(problem.port_admittance(f_val))
            S0, U0, lu = problem.solve(f_val, K=K0, M=M0)
            S0_arr[k] = S0

            Xi = []
            for i in range(n_par):
                rhs_i = K1[i] @ U0 - (w**2) * (M1[i] @ U0)
                xi = -np.reshape(lu.solve(rhs_i), (n_free, P))
                Xi.append(xi)
                dS1_arr[k, i] = 2.0 * (rY[:, None] * (W.T @ xi) * rY[None, :])

            if order == 2:
                for i in range(n_par):
                    for j in range(i, n_par):
                        rhs_ij = (
                            (K2[i][j] @ U0 - (w**2) * (M2[i][j] @ U0))
                            + (K1[i] @ Xi[j] - (w**2) * (M1[i] @ Xi[j]))
                            + (K1[j] @ Xi[i] - (w**2) * (M1[j] @ Xi[i]))
                        )
                        xij = -np.reshape(lu.solve(rhs_ij), (n_free, P))
                        d2S_ij = 2.0 * (rY[:, None] * (W.T @ xij) * rY[None, :])
                        d2S_arr[k, i, j] = d2S_arr[k, j, i] = d2S_ij

        entry = {"S0": S0_arr, "dS1": dS1_arr, "d2S": d2S_arr}
        cache[key] = entry

    out = entry["S0"] + np.einsum("i,kipq->kpq", dp_arr, entry["dS1"])
    if order == 2:
        w_ij = 0.5 * np.outer(dp_arr, dp_arr)
        out = out + np.einsum("ij,kijpq->kpq", w_ij, entry["d2S"])
    return out


def resonance(freqs_hz, s21):
    """
    Three-point parabolic peak of ``|s21|^2`` and linearly interpolated FWHM.

    Parameters
    ----------
    freqs_hz : array_like, shape (nf,)
        Strictly increasing frequency array [Hz].
    s21 : array_like, shape (nf,)
        Complex transmission ``S_{21}(f)`` (or magnitude).

    Returns
    -------
    f_peak_hz : float
        Parabolically interpolated resonance peak frequency [Hz].
    fwhm_hz : float
        Linearly interpolated full width at half maximum power [Hz].

    Raises
    ------
    ValueError
        If the peak lies on the boundary of `freqs_hz` or either half-power
        point lies outside the frequency window.
    """
    freqs = np.asarray(freqs_hz, dtype=float).ravel()
    p2 = np.abs(np.asarray(s21)).ravel() ** 2
    if freqs.size < 3 or p2.size != freqs.size:
        raise ValueError("freqs_hz and s21 must have the same length >= 3")

    k = int(np.argmax(p2))
    if k == 0 or k == freqs.size - 1:
        raise ValueError("resonance peak is on the boundary of the frequency window")

    xm = freqs[k - 1] - freqs[k]
    xp = freqs[k + 1] - freqs[k]
    ym, y0, yp = float(p2[k - 1]), float(p2[k]), float(p2[k + 1])
    denom = xm * xp * (xp - xm)
    a = (xm * (yp - y0) - xp * (ym - y0)) / denom
    b = ((xp**2) * (ym - y0) - (xm**2) * (yp - y0)) / denom
    if a >= 0.0:
        raise ValueError("parabolic fit at peak is not concave")
    x_pk = -b / (2.0 * a)
    f_peak_hz = float(freqs[k] + x_pk)
    p_peak = float(y0 - (b**2) / (4.0 * a))
    half = 0.5 * p_peak

    left_idx = np.flatnonzero(p2[:k] <= half)
    if left_idx.size == 0:
        raise ValueError("lower half-power point is outside the frequency window")
    i = int(left_idx[-1])
    f_left = freqs[i] + (half - p2[i]) / (p2[i + 1] - p2[i]) * (freqs[i + 1] - freqs[i])

    right_idx = np.flatnonzero(p2[k + 1 :] <= half)
    if right_idx.size == 0:
        raise ValueError("upper half-power point is outside the frequency window")
    j = int(k + 1 + right_idx[0])
    f_right = freqs[j - 1] + (half - p2[j - 1]) / (p2[j] - p2[j - 1]) * (
        freqs[j] - freqs[j - 1]
    )

    return f_peak_hz, float(f_right - f_left)
