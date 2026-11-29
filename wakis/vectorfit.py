# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Common-pole rational macromodeling of multiport S-parameters by relaxed
vector fitting [1-3], with Hamiltonian passivity assessment [4-6] and
iterative residue-perturbation passivity enforcement [7].

The multiport scattering matrix is represented in the Laplace domain
(s = 2j*pi*f, phasor convention exp(+j*omega*t)) as

    S(s) = D + sum_{m=1}^M R_m / (s - p_m),

where D is real (proper rational model), the poles p_m [rad/s] lie in the open
left half-plane (Re p_m < 0) and are shared by all matrix entries, and every
complex-conjugate pole pair (p, conj(p)) has conjugate residue matrices
(R, conj(R)) so that the impulse response is real.

References
----------
[1] B. Gustavsen and A. Semlyen, "Rational approximation of frequency domain
    responses by vector fitting," IEEE Trans. Power Deliv. 14(3), 1052-1061
    (1999), doi:10.1109/61.772353.
[2] B. Gustavsen, "Improving the pole relocating properties of vector
    fitting," IEEE Trans. Power Deliv. 21(3), 1587-1592 (2006),
    doi:10.1109/TPWRD.2005.860281.
[3] D. Deschrijver, M. Mrozowski, T. Dhaene, and D. De Zutter, "Macromodeling
    of multiport systems using a fast implementation of the vector fitting
    method," IEEE Microw. Wireless Compon. Lett. 18(6), 383-385 (2008),
    doi:10.1109/LMWC.2008.922585.
[4] S. Boyd, V. Balakrishnan, and P. Kabamba, "A bisection method for
    computing the H-infinity norm of a transfer matrix and related problems,"
    Math. Control Signals Syst. 2(3), 207-219 (1989), doi:10.1007/BF02551385.
[5] S. Grivet-Talocia, "Passivity enforcement via perturbation of Hamiltonian
    matrices," IEEE Trans. Circuits Syst. I 51(9), 1755-1769 (2004),
    doi:10.1109/TCSI.2004.834527.
[6] B. Gustavsen and A. Semlyen, "Fast passivity assessment for S-parameter
    rational models via a half-size test matrix," IEEE Trans. Microw. Theory
    Techn. 56(12), 2701-2708 (2008), doi:10.1109/TMTT.2008.2007319.
[7] T. Dhaene, D. Deschrijver, and N. Stevens, "Efficient algorithm for
    passivity enforcement of S-parameter-based macromodels," IEEE Trans.
    Microw. Theory Techn. 57(2), 415-420 (2009),
    doi:10.1109/TMTT.2008.2011201.
[8] P. Triverio, S. Grivet-Talocia, M. S. Nakhla, F. G. Canavero, and
    R. Achar, "Stability, causality, and passivity in electrical interconnect
    models," IEEE Trans. Adv. Packag. 30(4), 795-808 (2007),
    doi:10.1109/TADVP.2007.901567.
[9] S. Grivet-Talocia and B. Gustavsen, Passive Macromodeling: Theory and
    Applications, Wiley (2015), doi:10.1002/9781119140931.
"""

import json
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize_scalar

from wakis.sparameters import write_touchstone as _write_touchstone


def _laplace_s(freqs_hz):
    """Return Laplace variable s = 2j * pi * f [rad/s] for frequencies in Hz."""
    return 2j * np.pi * np.asarray(freqs_hz, dtype=float)


def _normalize_columns(mat):
    """Scale columns of a 2D array to unit Euclidean norm."""
    norms = np.linalg.norm(mat, axis=0)
    norms = np.where(norms > 0.0, norms, 1.0)
    return mat / norms[None, :], norms


def _partner_residue(residue):
    """Return the conjugate partner residue matrix for a conjugate pole pair."""
    return np.conj(residue)


def _pair_state_space_blocks(res_real, res_imag, n_ports):
    """Return real (B_pair, C_pair) state-space blocks for a conjugate pole pair."""
    eye = np.eye(n_ports, dtype=float)
    zeros = np.zeros((n_ports, n_ports), dtype=float)
    b_pair = np.vstack([2.0 * eye, zeros])
    c_pair = np.hstack([res_real, res_imag])
    return b_pair, c_pair


def _hamiltonian_matrix(a_mat, b_mat, c_mat, d_mat):
    """
    Assemble the real 2*n_x x 2*n_x scattering Hamiltonian matrix M [4, 5].

    With R = D^T D - I and Q = D D^T - I:

        M = [[A - B R^-1 D^T C,       -B R^-1 B^T      ],
             [C^T Q^-1 C,       -A^T + C^T D R^-1 B^T  ]]

    An imaginary eigenvalue j*omega_0 of M corresponds to a frequency where a
    singular value of S(j*omega_0) equals 1.
    """
    n_ports = d_mat.shape[0]
    eye = np.eye(n_ports, dtype=float)
    r_mat = d_mat.T @ d_mat - eye
    q_mat = d_mat @ d_mat.T - eye

    r_inv_dt_c = np.linalg.solve(r_mat, d_mat.T @ c_mat)
    r_inv_bt = np.linalg.solve(r_mat, b_mat.T)
    q_inv_c = np.linalg.solve(q_mat, c_mat)

    m11 = a_mat - b_mat @ r_inv_dt_c
    m12 = -b_mat @ r_inv_bt
    m21 = c_mat.T @ q_inv_c
    m22 = -a_mat.T + c_mat.T @ (d_mat @ r_inv_bt)
    return np.block([[m11, m12], [m21, m22]])


def _parse_pole_structure(poles_rad_s):
    """
    Partition poles into real poles and complex-conjugate pairs.

    Parameters
    ----------
    poles_rad_s : ndarray of complex, shape (M,)
        Poles [rad/s] containing real poles and both members of each
        complex-conjugate pair.

    Returns
    -------
    real_idx : list of int
        Indices of purely real poles.
    pair_idx : list of tuple of (int, int)
        Pairs of indices `(i_pos, i_neg)` with `Im(poles[i_pos]) > 0` and
        `poles[i_neg] == conj(poles[i_pos])`.
    """
    poles = np.asarray(poles_rad_s, dtype=complex).ravel()
    m_total = poles.size
    used = np.zeros(m_total, dtype=bool)
    real_idx = []
    pair_idx = []

    for i in range(m_total):
        if used[i]:
            continue
        scale = max(abs(poles[i]), 1.0)
        if abs(poles[i].imag) <= 1e-12 * scale:
            used[i] = True
            real_idx.append(i)
        else:
            best_j = -1
            best_dist = np.inf
            target = np.conj(poles[i])
            for j in range(i + 1, m_total):
                if not used[j]:
                    dist = abs(poles[j] - target)
                    if dist < best_dist:
                        best_dist = dist
                        best_j = j
            if best_j < 0 or best_dist > 1e-6 * scale:
                raise ValueError(
                    f"Pole {poles[i]} at index {i} has no complex-conjugate partner."
                )
            used[i] = True
            used[best_j] = True
            if poles[i].imag > 0:
                pair_idx.append((i, best_j))
            else:
                pair_idx.append((best_j, i))
    return real_idx, pair_idx


def _canonicalize_poles(eigvals):
    """
    Enforce strict left-half-plane stability and canonical pole ordering.

    Real poles are placed first (sorted by real part), followed by consecutive
    conjugate pairs `(p, conj(p))` with `Im(p) > 0` sorted by imaginary part.
    """
    vals = np.asarray(eigvals, dtype=complex).ravel()
    m_total = vals.size
    used = np.zeros(m_total, dtype=bool)
    real_poles = []
    pos_poles = []

    for i in range(m_total):
        if used[i]:
            continue
        scale = max(abs(vals[i]), 1.0)
        if abs(vals[i].imag) <= 1e-11 * scale:
            used[i] = True
            re = -abs(vals[i].real)
            if re == 0.0:
                re = -1e-6 * scale
            real_poles.append(complex(re, 0.0))
        else:
            best_j = -1
            best_dist = np.inf
            target = np.conj(vals[i])
            for j in range(i + 1, m_total):
                if not used[j]:
                    dist = abs(vals[j] - target)
                    if dist < best_dist:
                        best_dist = dist
                        best_j = j
            if best_j >= 0 and best_dist <= 1e-5 * scale:
                used[i] = True
                used[best_j] = True
                re = -abs(0.5 * (vals[i].real + vals[best_j].real))
                if re == 0.0:
                    re = -1e-6 * scale
                im = abs(0.5 * (vals[i].imag - vals[best_j].imag))
                pos_poles.append(complex(re, im))
            else:
                used[i] = True
                re = -abs(vals[i].real)
                if re == 0.0:
                    re = -1e-6 * scale
                real_poles.append(complex(re, 0.0))

    real_poles.sort(key=lambda z: z.real)
    pos_poles.sort(key=lambda z: z.imag)

    out = list(real_poles)
    for p in pos_poles:
        out.append(p)
        out.append(np.conj(p))
    return np.asarray(out, dtype=complex)


def _build_real_basis(s, poles_rad_s, include_d=True):
    """
    Build the complex Cauchy basis matrix Phi(s) for real-coefficient fitting.

    For each real pole p, one column `1 / (s - p)` is added. For each conjugate
    pair `(p, conj(p))` with `Im(p) > 0`, two columns are added:
    `phi_a = 1/(s - p) + 1/(s - conj(p))` and
    `phi_b = 1j/(s - p) - 1j/(s - conj(p))`.
    Also returns the real block-diagonal pole matrix `a_mat` and input vector
    `b_vec` satisfying `(s I - a_mat)^-1 b_vec = phi(s)`.
    """
    real_idx, pair_idx = _parse_pole_structure(poles_rad_s)
    m_poles = poles_rad_s.size
    n_cols = m_poles + (1 if include_d else 0)
    phi = np.empty((s.size, n_cols), dtype=complex)
    a_mat = np.zeros((m_poles, m_poles), dtype=float)
    b_vec = np.zeros(m_poles, dtype=float)

    col = 0
    for idx in real_idx:
        p = poles_rad_s[idx].real
        phi[:, col] = 1.0 / (s - p)
        a_mat[col, col] = p
        b_vec[col] = 1.0
        col += 1

    for idx_pos, _ in pair_idx:
        p = poles_rad_s[idx_pos]
        pc = np.conj(p)
        inv_p = 1.0 / (s - p)
        inv_pc = 1.0 / (s - pc)
        phi[:, col] = inv_p + inv_pc
        phi[:, col + 1] = 1j * (inv_p - inv_pc)
        a_mat[col, col] = p.real
        a_mat[col, col + 1] = p.imag
        a_mat[col + 1, col] = -p.imag
        a_mat[col + 1, col + 1] = p.real
        b_vec[col] = 2.0
        b_vec[col + 1] = 0.0
        col += 2

    if include_d:
        phi[:, col] = 1.0

    return phi, a_mat, b_vec, real_idx, pair_idx


def _initial_poles(freqs_hz, n_poles):
    """
    Default initial poles [rad/s] over the frequency band [1].

    Complex-conjugate pairs have imaginary parts linearly spaced over
    `2*pi*[f_min, f_max]` and `Re(p) = -Im(p) / 100`. When `n_poles` is odd,
    one real pole at `-2*pi*f_max` is included.
    """
    freqs = np.asarray(freqs_hz, dtype=float).ravel()
    f_min = float(np.min(freqs))
    f_max = float(np.max(freqs))
    if f_max <= 0.0:
        raise ValueError("Maximum frequency f_max must be positive.")
    f_lo = f_min if f_min > 0.0 else 1e-2 * f_max

    n_pairs = int(n_poles) // 2
    has_real = (int(n_poles) % 2) == 1
    poles = []
    if has_real:
        poles.append(complex(-2.0 * np.pi * f_max, 0.0))
    if n_pairs == 1:
        w = np.array([np.pi * (f_lo + f_max)])
    elif n_pairs > 1:
        w = 2.0 * np.pi * np.linspace(f_lo, f_max, n_pairs)
    else:
        w = np.empty(0, dtype=float)

    for wk in w:
        p = complex(-0.01 * wk, wk)
        poles.append(p)
        poles.append(np.conj(p))
    return np.asarray(poles, dtype=complex)


def _max_relative_pole_shift(old_poles, new_poles):
    """Compute maximum relative pole shift using optimal pole assignment."""
    old_p = np.asarray(old_poles, dtype=complex).ravel()
    new_p = np.asarray(new_poles, dtype=complex).ravel()
    denom = np.maximum(np.abs(new_p)[:, None], np.finfo(float).tiny)
    cost = np.abs(new_p[:, None] - old_p[None, :]) / denom
    row_ind, col_ind = linear_sum_assignment(cost)
    return float(np.max(cost[row_ind, col_ind]))


@dataclass
class RationalModel:
    """
    Common-pole proper rational macromodel of an N-port scattering matrix.

    Represents `S(s) = d + sum_m residues[m] / (s - poles_rad_s[m])` with
    `s = 2j * pi * f`.

    Attributes
    ----------
    poles_rad_s : ndarray of complex, shape (M,)
        Poles [rad/s] in the open left half-plane (`Re < 0`), storing both
        members of each complex-conjugate pair.
    residues : ndarray of complex, shape (M, N, N)
        Residue matrices [rad/s] for each pole.
    d : ndarray of float, shape (N, N)
        Real direct-coupling (asymptotic high-frequency) matrix [dimensionless].
    z0_ohm : float
        Port reference impedance [Ohm].
    fit_info : dict
        Diagnostic metrics from fitting (`n_iter`, `pole_shift`, `rms_error`,
        `max_error`, `cond`, `residue_dynamic_range`, and optional
        `heldout_rms`, `order_scan`).
    """

    poles_rad_s: np.ndarray
    residues: np.ndarray
    d: np.ndarray
    z0_ohm: float = 50.0
    fit_info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.poles_rad_s = np.asarray(self.poles_rad_s, dtype=complex).ravel()
        self.residues = np.asarray(self.residues, dtype=complex)
        self.d = np.asarray(self.d, dtype=float)
        if self.d.ndim == 0:
            self.d = self.d.reshape(1, 1)
        elif self.d.ndim == 1:
            n_p = int(np.sqrt(self.d.size))
            self.d = self.d.reshape(n_p, n_p)
        n_ports = self.d.shape[0]
        if self.residues.ndim == 1:
            self.residues = self.residues.reshape(self.poles_rad_s.size, 1, 1)
        elif self.residues.shape != (self.poles_rad_s.size, n_ports, n_ports):
            raise ValueError(
                f"Residues shape {self.residues.shape} incompatible with "
                f"{self.poles_rad_s.size} poles and {n_ports} ports."
            )
        self.z0_ohm = float(self.z0_ohm)

    def evaluate(self, freqs_hz, chunk=4096):
        """
        Evaluate the rational scattering matrix at frequencies `freqs_hz`.

        Parameters
        ----------
        freqs_hz : array_like
            Frequencies [Hz].
        chunk : int, optional
            Maximum number of frequencies evaluated per chunk (<= 4096).
            Default is 4096.

        Returns
        -------
        S : ndarray of complex, shape (K, N, N)
            Model response `S(2j * pi * freqs_hz)`.
        """
        freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float)).ravel()
        n_freqs = freqs.size
        n_ports = self.d.shape[0]
        out = np.empty((n_freqs, n_ports, n_ports), dtype=complex)
        step = max(1, min(int(chunk), 4096))

        for start in range(0, n_freqs, step):
            stop = min(start + step, n_freqs)
            s = _laplace_s(freqs[start:stop])
            block = np.broadcast_to(
                self.d.astype(complex)[None, :, :], (stop - start, n_ports, n_ports)
            ).copy()
            if self.poles_rad_s.size > 0:
                inv = 1.0 / (s[:, None] - self.poles_rad_s[None, :])
                block += np.einsum("km,mij->kij", inv, self.residues)
            out[start:stop] = block
        return out

    def to_state_space(self):
        """
        Construct the real state-space realization `(A, B, C, D)` of the model.

        Satisfies `C (s I - A)^-1 B + D = D + sum_m R_m / (s - p_m)` with real
        matrices `(A, B, C, D)` of state dimension `M * N`.

        Returns
        -------
        A : ndarray of float, shape (M*N, M*N)
            Block-diagonal state matrix [rad/s].
        B : ndarray of float, shape (M*N, N)
            Input matrix [dimensionless].
        C : ndarray of float, shape (N, M*N)
            Output matrix [rad/s].
        D : ndarray of float, shape (N, N)
            Direct feedthrough matrix [dimensionless].
        """
        real_idx, pair_idx = _parse_pole_structure(self.poles_rad_s)
        n_ports = self.d.shape[0]
        m_poles = self.poles_rad_s.size
        state_dim = m_poles * n_ports

        a_mat = np.zeros((state_dim, state_dim), dtype=float)
        b_mat = np.zeros((state_dim, n_ports), dtype=float)
        c_mat = np.zeros((n_ports, state_dim), dtype=float)
        eye = np.eye(n_ports, dtype=float)

        offset = 0
        for idx in real_idx:
            p_re = float(self.poles_rad_s[idx].real)
            r_re = np.real(self.residues[idx])
            sl = slice(offset, offset + n_ports)
            a_mat[sl, sl] = p_re * eye
            b_mat[sl, :] = eye
            c_mat[:, sl] = r_re
            offset += n_ports

        for idx_pos, _ in pair_idx:
            p = self.poles_rad_s[idx_pos]
            res = self.residues[idx_pos]
            sl1 = slice(offset, offset + n_ports)
            sl2 = slice(offset + n_ports, offset + 2 * n_ports)
            sl_pair = slice(offset, offset + 2 * n_ports)

            a_mat[sl1, sl1] = p.real * eye
            a_mat[sl1, sl2] = p.imag * eye
            a_mat[sl2, sl1] = -p.imag * eye
            a_mat[sl2, sl2] = p.real * eye

            b_pair, c_pair = _pair_state_space_blocks(
                np.real(res), np.imag(res), n_ports
            )
            b_mat[sl_pair, :] = b_pair
            c_mat[:, sl_pair] = c_pair
            offset += 2 * n_ports

        return a_mat, b_mat, c_mat, self.d.copy()

    def _sigma_max_array(self, freqs_hz):
        """Return largest singular value sigma_max(S(f)) at each frequency."""
        s_eval = self.evaluate(freqs_hz)
        return np.linalg.svd(s_eval, compute_uv=False)[:, 0]

    def _maximize_sigma_on_interval(self, f_lo, f_hi, n_grid=33):
        """Find `(f_peak_hz, sigma_peak)` on `[f_lo, f_hi]` by grid + bounded search."""
        if f_hi <= f_lo:
            val = float(self._sigma_max_array([f_lo])[0])
            return float(f_lo), val
        grid = np.linspace(f_lo, f_hi, int(n_grid))
        vals = self._sigma_max_array(grid)
        idx = int(np.argmax(vals))
        best_f = float(grid[idx])
        best_s = float(vals[idx])

        lo_b = float(grid[max(0, idx - 1)])
        hi_b = float(grid[min(grid.size - 1, idx + 1)])
        if hi_b > lo_b:
            res = minimize_scalar(
                lambda f: -float(self._sigma_max_array([f])[0]),
                bounds=(lo_b, hi_b),
                method="bounded",
                options={"xatol": max(1e-12 * hi_b, 1e-6)},
            )
            cand_s = float(-res.fun)
            if cand_s > best_s:
                best_s = cand_s
                best_f = float(res.x)
        return best_f, best_s

    def _global_sigma_peak(self, freqs_hz=None):
        """Compute global peak singular value of the model over all frequencies."""
        s_d = float(np.linalg.svd(self.d, compute_uv=False)[0])
        if s_d < 1.0:
            violations = self.passivity_violations()
            if violations:
                return max(float(v[3]) for v in violations)

        f_max_pole = (
            float(np.max(np.abs(self.poles_rad_s)) / (2.0 * np.pi))
            if self.poles_rad_s.size > 0
            else 1.0e9
        )
        f_top = max(2.0 * f_max_pole, 1.0)
        if freqs_hz is not None:
            f_arr = np.atleast_1d(np.asarray(freqs_hz, dtype=float)).ravel()
            if f_arr.size > 0:
                f_top = max(f_top, float(np.max(f_arr)))
        _, peak_band = self._maximize_sigma_on_interval(0.0, f_top, n_grid=257)
        if freqs_hz is not None and f_arr.size > 0:
            peak_pts = float(np.max(self._sigma_max_array(f_arr)))
            peak_band = max(peak_band, peak_pts)
        return max(peak_band, s_d)

    def singular_value_crossings_hz(self):
        """
        Frequencies [Hz] where any singular value of `S(j*omega)` equals 1 [4, 5].

        Constructs the real state-space Hamiltonian matrix `M`, selects
        eigenvalues with `|Re(lambda)| <= 1e-8 * |lambda|` and `Im(lambda) > 0`,
        and retains those satisfying `min_i |sigma_i(S(j*Im(lambda))) - 1| <= 1e-6`.

        Returns
        -------
        crossings_hz : ndarray of float
            Sorted positive crossing frequencies [Hz].
        """
        s_d = np.linalg.svd(self.d, compute_uv=False)
        if np.any(np.abs(s_d - 1.0) <= 1e-12):
            raise ValueError(
                "Hamiltonian passivity test requires no singular value of D to equal 1."
            )
        if self.poles_rad_s.size == 0:
            return np.empty(0, dtype=float)

        a_mat, b_mat, c_mat, d_mat = self.to_state_space()
        m_ham = _hamiltonian_matrix(a_mat, b_mat, c_mat, d_mat)
        eigvals = np.linalg.eigvals(m_ham)

        abs_lam = np.abs(eigvals)
        mask = (
            (abs_lam > 0.0)
            & (np.abs(eigvals.real) <= 1e-8 * abs_lam)
            & (eigvals.imag > 0.0)
        )
        cand_f = np.sort(eigvals[mask].imag / (2.0 * np.pi))
        if cand_f.size == 0:
            return np.empty(0, dtype=float)

        s_cand = self.evaluate(cand_f)
        sigmas = np.linalg.svd(s_cand, compute_uv=False)
        min_dev = np.min(np.abs(sigmas - 1.0), axis=1)
        valid_f = cand_f[min_dev <= 1e-6]
        if valid_f.size <= 1:
            return valid_f

        dedup = [float(valid_f[0])]
        for fk in valid_f[1:]:
            if abs(fk - dedup[-1]) > 1e-9 * max(abs(fk), 1.0):
                dedup.append(float(fk))
        return np.asarray(dedup, dtype=float)

    def passivity_violations(self):
        """
        Identify frequency bands where `sigma_max(S(j*omega)) > 1` [4, 5].

        Intervals `[0, f_1]`, `[f_k, f_{k+1}]`, and `[f_last, inf)` (tested at
        `2 * f_last`) bounded by `singular_value_crossings_hz()` are checked at
        their midpoint/test point; adjacent violating intervals are merged and
        the peak on each band is found by bounded scalar maximization.

        Returns
        -------
        violations : list of tuple of (float, float, float, float)
            List of `(f_lo_hz, f_hi_hz, f_peak_hz, sigma_peak)` for each
            violating frequency band.
        """
        s_d = float(np.linalg.svd(self.d, compute_uv=False)[0])
        if s_d >= 1.0:
            f_pole_max = (
                float(np.max(np.abs(self.poles_rad_s)) / (2.0 * np.pi))
                if self.poles_rad_s.size > 0
                else 1.0e9
            )
            f_peak, s_peak = self._maximize_sigma_on_interval(
                0.0, max(2.0 * f_pole_max, 1.0)
            )
            if s_d >= s_peak:
                return [(0.0, np.inf, np.inf, s_d)]
            return [(0.0, np.inf, f_peak, s_peak)]

        crossings = self.singular_value_crossings_hz()
        if crossings.size == 0:
            s_zero = float(self._sigma_max_array([0.0])[0])
            if s_zero > 1.0:
                f_pole_max = (
                    float(np.max(np.abs(self.poles_rad_s)) / (2.0 * np.pi))
                    if self.poles_rad_s.size > 0
                    else 1.0e9
                )
                f_peak, s_peak = self._maximize_sigma_on_interval(
                    0.0, max(2.0 * f_pole_max, 1.0)
                )
                return [(0.0, np.inf, f_peak, max(s_peak, s_zero))]
            return []

        raw_intervals = [(0.0, float(crossings[0]), 0.5 * float(crossings[0]))]
        for k in range(crossings.size - 1):
            f_a = float(crossings[k])
            f_b = float(crossings[k + 1])
            raw_intervals.append((f_a, f_b, 0.5 * (f_a + f_b)))
        raw_intervals.append((float(crossings[-1]), np.inf, 2.0 * float(crossings[-1])))

        test_pts = np.array([iv[2] for iv in raw_intervals], dtype=float)
        test_sigmas = self._sigma_max_array(test_pts)

        violating = [
            (iv[0], iv[1]) for iv, sig in zip(raw_intervals, test_sigmas) if sig > 1.0
        ]
        if not violating:
            return []

        merged = [violating[0]]
        for f_lo, f_hi in violating[1:]:
            prev_lo, prev_hi = merged[-1]
            if abs(f_lo - prev_hi) <= 1e-12 * max(abs(f_lo), 1.0):
                merged[-1] = (prev_lo, f_hi)
            else:
                merged.append((f_lo, f_hi))

        results = []
        for f_lo, f_hi in merged:
            if np.isfinite(f_hi):
                f_peak, s_peak = self._maximize_sigma_on_interval(f_lo, f_hi)
            else:
                f_top = max(
                    4.0 * max(f_lo, 1.0),
                    2.0 * float(np.max(np.abs(self.poles_rad_s)) / (2.0 * np.pi)),
                )
                f_peak, s_peak = self._maximize_sigma_on_interval(f_lo, f_top)
                if s_d > s_peak:
                    f_peak, s_peak = np.inf, s_d
            results.append((float(f_lo), float(f_hi), float(f_peak), float(s_peak)))
        return results

    def is_passive(self):
        """
        Return True iff the model is stable (`Re(p) < 0`) and `sigma_max(S) <= 1`
        for all real frequencies.

        Returns
        -------
        bool
        """
        if np.any(self.poles_rad_s.real >= 0.0):
            return False
        s_d = float(np.linalg.svd(self.d, compute_uv=False)[0])
        if s_d > 1.0:
            return False
        return len(self.passivity_violations()) == 0

    def enforce_passivity(self, freqs_hz, margin=1e-3, max_iter=50, n_band=21):
        """
        Enforce passivity (`sigma_max(S(j*omega)) <= 1`) with fixed poles [7].

        Clips singular values of `D` above `1 - margin`, then iteratively
        samples each passivity-violation band at `n_band` points plus its peak,
        evaluates the singular-value excess `U diag(max(sigma - (1 - margin), 0)) V^H`
        over the union of `freqs_hz` and the band samples, fits the excess with
        conjugate-symmetric residues (D = 0), and subtracts the fitted
        residues. Falls back to uniform scaling if a violation remains after
        `max_iter` iterations.

        Parameters
        ----------
        freqs_hz : array_like
            In-band reference frequencies [Hz] anchored during residue updates.
        margin : float, optional
            Target singular-value safety margin `1 - margin` [dimensionless].
            Default is 1e-3.
        max_iter : int, optional
            Maximum number of residue-perturbation iterations. Default is 50.
        n_band : int, optional
            Number of uniform sample points per violation band. Default is 21.

        Returns
        -------
        passive_model : RationalModel
            Passivity-enforced rational model.
        info : dict
            Enforcement diagnostics (`method`, `n_iter`, `rms_change`,
            `max_change`, `sigma_peak_before`, `sigma_peak_after`).
        """
        freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float)).ravel()
        sigma_peak_before = self._global_sigma_peak(freqs)

        if self.is_passive():
            unchanged = RationalModel(
                poles_rad_s=self.poles_rad_s.copy(),
                residues=self.residues.copy(),
                d=self.d.copy(),
                z0_ohm=self.z0_ohm,
                fit_info=dict(self.fit_info),
            )
            info = {
                "method": "residue_perturbation",
                "n_iter": 0,
                "rms_change": 0.0,
                "max_change": 0.0,
                "sigma_peak_before": float(sigma_peak_before),
                "sigma_peak_after": float(sigma_peak_before),
            }
            return unchanged, info

        s_before = self.evaluate(freqs)
        residues = self.residues.copy()
        d_mat = self.d.copy()
        target_ceil = 1.0 - float(margin)

        u_d, s_d, vh_d = np.linalg.svd(d_mat)
        if np.any(s_d > target_ceil):
            d_mat = (u_d * np.minimum(s_d, target_ceil)[None, :]) @ vh_d

        n_iter_done = 0
        cur_model = RationalModel(
            poles_rad_s=self.poles_rad_s.copy(),
            residues=residues.copy(),
            d=d_mat.copy(),
            z0_ohm=self.z0_ohm,
            fit_info=dict(self.fit_info),
        )

        for it in range(1, int(max_iter) + 1):
            violations = cur_model.passivity_violations()
            if not violations and cur_model.is_passive():
                break
            n_iter_done = it

            band_pts_list = [freqs]
            for f_lo, f_hi, f_peak, _ in violations:
                if np.isfinite(f_hi):
                    pts = np.linspace(f_lo, f_hi, int(n_band))
                    band_pts_list.append(pts)
                    band_pts_list.append(np.array([f_peak]))
                else:
                    f_top = max(
                        2.0 * (f_peak if np.isfinite(f_peak) else f_lo),
                        2.0 * f_lo,
                        float(np.max(freqs)),
                    )
                    pts = np.linspace(f_lo, f_top, int(n_band))
                    band_pts_list.append(pts)
                    if np.isfinite(f_peak):
                        band_pts_list.append(np.array([f_peak]))

            f_union = np.unique(np.concatenate(band_pts_list))
            s_union = cur_model.evaluate(f_union)
            u_s, sigmas, vh_s = np.linalg.svd(s_union)
            excess = np.maximum(sigmas - target_ceil, 0.0)
            delta_s = (u_s * excess[:, None, :]) @ vh_s

            s_lap = _laplace_s(f_union)
            delta_res, _, _ = _solve_residues(
                s_lap, delta_s, self.poles_rad_s, include_d=False
            )
            residues = residues - delta_res
            cur_model = RationalModel(
                poles_rad_s=self.poles_rad_s.copy(),
                residues=residues.copy(),
                d=d_mat.copy(),
                z0_ohm=self.z0_ohm,
                fit_info=dict(self.fit_info),
            )

        if cur_model.is_passive():
            method = "residue_perturbation"
        else:
            scale = 1.0 / (sigma_peak_before * (1.0 + float(margin)))
            cur_model = RationalModel(
                poles_rad_s=self.poles_rad_s.copy(),
                residues=self.residues * scale,
                d=self.d * scale,
                z0_ohm=self.z0_ohm,
                fit_info=dict(self.fit_info),
            )
            method = "uniform_scaling_fallback"

        s_after = cur_model.evaluate(freqs)
        diff = s_after - s_before
        rms_change = float(np.sqrt(np.mean(np.abs(diff) ** 2)))
        max_change = float(np.max(np.abs(diff)))
        sigma_peak_after = cur_model._global_sigma_peak(freqs)

        info = {
            "method": method,
            "n_iter": int(n_iter_done),
            "rms_change": rms_change,
            "max_change": max_change,
            "sigma_peak_before": float(sigma_peak_before),
            "sigma_peak_after": float(sigma_peak_after),
        }
        return cur_model, info

    def save(self, filename):
        """
        Save the rational model to a `.npz` archive.

        Parameters
        ----------
        filename : str or Path
            Destination path.
        """
        with open(filename, "wb") as fh:
            np.savez(
                fh,
                poles_rad_s=self.poles_rad_s,
                residues=self.residues,
                d=self.d,
                z0_ohm=np.asarray(self.z0_ohm, dtype=float),
                fit_info_json=np.asarray(json.dumps(self.fit_info)),
            )

    @classmethod
    def load(cls, filename):
        """
        Load a `RationalModel` from a `.npz` archive created by `save`.

        Parameters
        ----------
        filename : str or Path
            Source path.

        Returns
        -------
        RationalModel
        """
        with np.load(filename, allow_pickle=False) as data:
            fit_info = json.loads(str(data["fit_info_json"].item()))
            return cls(
                poles_rad_s=data["poles_rad_s"],
                residues=data["residues"],
                d=data["d"],
                z0_ohm=float(data["z0_ohm"].item()),
                fit_info=fit_info,
            )

    def write_touchstone(self, filename, freqs_hz, comment=None):
        """
        Evaluate the model on `freqs_hz` and export a Touchstone v1 `.sNp` file.

        Parameters
        ----------
        filename : str or Path
            Output `.sNp` path.
        freqs_hz : array_like
            Frequencies [Hz].
        comment : str, optional
            Optional header comment.
        """
        s_eval = self.evaluate(freqs_hz)
        _write_touchstone(filename, freqs_hz, s_eval, z0=self.z0_ohm, comment=comment)


def _solve_residues(s, S_mat, poles_rad_s, include_d=True):
    """
    Solve the linear least-squares problem for residues (and optional D).

    Uses unit-norm column scaling and returns `(residues, d, cond)`.
    """
    n_freqs, n_ports, _ = S_mat.shape
    n_resp = n_ports * n_ports
    h_flat = S_mat.reshape(n_freqs, n_resp)

    phi, _, _, real_idx, pair_idx = _build_real_basis(
        s, poles_rad_s, include_d=include_d
    )
    x_mat = np.vstack([phi.real, phi.imag])
    x_scaled, col_norms = _normalize_columns(x_mat)
    cond = float(np.linalg.cond(x_scaled))

    y_mat = np.vstack([h_flat.real, h_flat.imag])
    sol_scaled, *_ = np.linalg.lstsq(x_scaled, y_mat, rcond=None)
    sol = sol_scaled / col_norms[:, None]

    m_poles = poles_rad_s.size
    residues = np.zeros((m_poles, n_ports, n_ports), dtype=complex)
    col = 0
    for idx in real_idx:
        residues[idx] = sol[col].reshape(n_ports, n_ports)
        col += 1
    for idx_pos, idx_neg in pair_idx:
        r_pos = (sol[col] + 1j * sol[col + 1]).reshape(n_ports, n_ports)
        residues[idx_pos] = r_pos
        residues[idx_neg] = _partner_residue(r_pos)
        col += 2

    if include_d:
        d_mat = sol[col].reshape(n_ports, n_ports)
    else:
        d_mat = np.zeros((n_ports, n_ports), dtype=float)
    return residues, d_mat, cond


def vector_fit(
    freqs_hz,
    S,
    n_poles,
    n_iter=20,
    tol_pole=1e-10,
    initial_poles_rad_s=None,
    z0_ohm=50.0,
):
    """
    Fit a multiport scattering matrix with a common-pole rational model [1-3].

    Uses relaxed vector fitting [2] with a real-coefficient basis to enforce
    conjugate-symmetric poles and residues, and one QR factorization per
    response to compress the pole-identification system [3].

    Parameters
    ----------
    freqs_hz : array_like, shape (K,)
        Frequency samples [Hz].
    S : array_like of complex, shape (K, N, N) or (K,)
        Tabulated scattering parameters. A 1D array is treated as a 1-port.
    n_poles : int
        Total number of poles `M` (real poles plus both members of each
        complex-conjugate pair).
    n_iter : int, optional
        Maximum number of pole-relocation iterations. Default is 20.
    tol_pole : float, optional
        Relative pole-shift convergence tolerance [dimensionless].
        Default is 1e-10.
    initial_poles_rad_s : array_like of complex, optional
        Initial poles [rad/s] of length `n_poles`. If None, weakly damped
        conjugate pairs spanning `[f_min, f_max]` (plus one real pole when
        `n_poles` is odd) are used.
    z0_ohm : float, optional
        Reference impedance [Ohm]. Default is 50.0.

    Returns
    -------
    RationalModel
        Fitted common-pole rational macromodel.
    """
    freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float)).ravel()
    s_arr = np.asarray(S, dtype=complex)
    if s_arr.ndim == 1:
        s_arr = s_arr[:, None, None]
    if s_arr.shape[0] != freqs.size or s_arr.shape[1] != s_arr.shape[2]:
        raise ValueError(
            f"S shape {s_arr.shape} must be (len(freqs_hz), N, N) or (len(freqs_hz),)."
        )
    n_poles = int(n_poles)
    if n_poles < 1:
        raise ValueError("n_poles must be at least 1.")

    s = _laplace_s(freqs)
    n_freqs, n_ports, _ = s_arr.shape
    n_resp = n_ports * n_ports
    h_flat = s_arr.reshape(n_freqs, n_resp)

    if initial_poles_rad_s is None:
        poles = _initial_poles(freqs, n_poles)
    else:
        poles = _canonicalize_poles(initial_poles_rad_s)
        if poles.size != n_poles:
            raise ValueError(
                f"initial_poles_rad_s length {poles.size} does not match n_poles={n_poles}."
            )

    w_relax = float(np.linalg.norm(h_flat)) / float(n_freqs)
    if w_relax == 0.0:
        w_relax = 1.0

    pole_shift = np.inf
    iters_done = 0

    for it in range(1, int(n_iter) + 1):
        iters_done = it
        phi, a_mat, b_vec, _, _ = _build_real_basis(s, poles, include_d=True)
        phi_poles = phi[:, :n_poles]
        x1 = np.vstack([phi.real, phi.imag])
        x1_scaled, _ = _normalize_columns(x1)

        r22_blocks = []
        for e in range(n_resp):
            he = h_flat[:, e]
            phi_q = -he[:, None] * phi
            x2e = np.vstack([phi_q.real, phi_q.imag])
            _, r_mat = np.linalg.qr(np.hstack([x1_scaled, x2e]), mode="reduced")
            r22_blocks.append(r_mat[n_poles + 1 :, n_poles + 1 :])

        relax_row = np.empty(n_poles + 1, dtype=float)
        relax_row[:n_poles] = w_relax * np.sum(phi_poles.real, axis=0)
        relax_row[n_poles] = w_relax * float(n_freqs)

        m_q = np.vstack(r22_blocks + [relax_row[None, :]])
        rhs = np.zeros(m_q.shape[0], dtype=float)
        rhs[-1] = w_relax * float(n_freqs)

        m_q_scaled, q_norms = _normalize_columns(m_q)
        q_scaled, *_ = np.linalg.lstsq(m_q_scaled, rhs, rcond=None)
        q_all = q_scaled / q_norms
        q_vec = q_all[:n_poles]
        q_0 = float(q_all[n_poles])
        if abs(q_0) < 1e-8:
            q_0 = 1.0 if q_0 >= 0.0 else -1.0

        h_pole = a_mat - np.outer(b_vec, q_vec) / q_0
        eigvals = np.linalg.eigvals(h_pole)
        new_poles = _canonicalize_poles(eigvals)

        pole_shift = _max_relative_pole_shift(poles, new_poles)
        poles = new_poles
        if pole_shift < tol_pole:
            break

    residues, d_mat, cond = _solve_residues(s, s_arr, poles, include_d=True)

    r_norms = np.linalg.norm(residues, axis=(1, 2))
    r_min = float(np.min(r_norms)) if r_norms.size > 0 else 0.0
    r_max = float(np.max(r_norms)) if r_norms.size > 0 else 0.0
    dyn_range = r_max / max(r_min, np.finfo(float).tiny)

    model = RationalModel(
        poles_rad_s=poles,
        residues=residues,
        d=d_mat,
        z0_ohm=z0_ohm,
        fit_info={},
    )
    s_fit = model.evaluate(freqs)
    err = s_fit - s_arr
    rms_error = float(np.sqrt(np.mean(np.abs(err) ** 2)))
    max_error = float(np.max(np.abs(err)))

    model.fit_info = {
        "n_iter": int(iters_done),
        "pole_shift": float(pole_shift),
        "rms_error": rms_error,
        "max_error": max_error,
        "cond": cond,
        "residue_dynamic_range": float(dyn_range),
    }
    return model


def vector_fit_auto(
    freqs_hz,
    S,
    tol,
    n_poles_min=2,
    n_poles_max=40,
    **kw,
):
    """
    Fit a rational macromodel with automatic order selection by hold-out validation.

    Splits the frequency samples into even-indexed training samples and
    odd-indexed validation samples, scans `n_poles = n_poles_min, +1, ...`, and
    returns the first validated model whose held-out RMS error is at most `tol`
    (or the model with the smallest held-out RMS error if `tol` is not reached).

    Parameters
    ----------
    freqs_hz : array_like, shape (K,)
        Frequency samples [Hz].
    S : array_like of complex, shape (K, N, N) or (K,)
        Tabulated scattering parameters.
    tol : float
        Target held-out RMS error [dimensionless].
    n_poles_min : int, optional
        Minimum pole count to test. Default is 2.
    n_poles_max : int, optional
        Maximum pole count to test. Default is 40.
    **kw
        Forwarded to `vector_fit`.

    Returns
    -------
    RationalModel
        Validated model (fitted on the even-indexed frequencies).
    """
    freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float)).ravel()
    s_arr = np.asarray(S, dtype=complex)
    if s_arr.ndim == 1:
        s_arr = s_arr[:, None, None]

    freqs_train = freqs[0::2]
    s_train = s_arr[0::2]
    freqs_val = freqs[1::2]
    s_val = s_arr[1::2]

    max_order = min(int(n_poles_max), 2 * freqs_train.size - 2)
    min_order = max(1, int(n_poles_min))

    order_scan = []
    best_model = None
    best_heldout = np.inf

    for order in range(min_order, max_order + 1):
        model = vector_fit(freqs_train, s_train, n_poles=order, **kw)
        s_pred = model.evaluate(freqs_val)
        heldout_rms = float(np.sqrt(np.mean(np.abs(s_pred - s_val) ** 2)))
        order_scan.append(
            {
                "n_poles": int(order),
                "fit_rms": float(model.fit_info["rms_error"]),
                "heldout_rms": heldout_rms,
            }
        )
        if heldout_rms < best_heldout:
            best_heldout = heldout_rms
            best_model = model
        if heldout_rms <= tol:
            model.fit_info["heldout_rms"] = heldout_rms
            model.fit_info["order_scan"] = order_scan
            return model

    best_model.fit_info["heldout_rms"] = float(best_heldout)
    best_model.fit_info["order_scan"] = order_scan
    return best_model
