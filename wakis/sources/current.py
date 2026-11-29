# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""Soft electric and magnetic current sources and time profiles."""

import numpy as np

from ..field import Field


class GaussianSource:
    def __init__(self, frequency, fwidth, start_time=0.0, cutoff=5.0):
        """
        Gaussian pulse time profile for soft sources, with zero net charge.

        The signal is the normalized time derivative of a Gaussian-modulated
        sinusoid, s(t) = 1/(2*pi*frequency) * d/dt[g(t) sin(2*pi*frequency*tau)],
        with tau = t - t0, g(t) = exp(-tau**2 / (2*sigma_t**2)),
        sigma_t = 1/(2*pi*fwidth) and t0 = start_time + cutoff*sigma_t. Near
        `frequency` it is a Gaussian-modulated cosine of unit amplitude.

        Taking the derivative makes the time integral of the current vanish, so
        the source deposits no net charge. A plain Gaussian-modulated cosine has
        a small DC component that leaves a static dipole field behind, which
        never radiates away and spoils Fourier transforms of the fields.

        Parameters
        ----------
        frequency : float
            Centre frequency [Hz].
        fwidth : float
            Standard deviation of the spectral Gaussian [Hz].
        start_time : float, optional
            Time before which the source is off [s]. Default is 0.
        cutoff : float, optional
            Number of sigma_t from switch-on to the peak, and from the peak to
            switch-off. Default is 5 (truncation error ~exp(-12.5)).
        """
        if frequency <= 0 or fwidth <= 0:
            raise ValueError("frequency and fwidth must be > 0.")
        self.frequency = frequency
        self.fwidth = fwidth
        self.sigma_t = 1 / (2 * np.pi * fwidth)
        self.t0 = start_time + cutoff * self.sigma_t
        self.start_time = start_time
        self.end_time = self.t0 + cutoff * self.sigma_t

    def __call__(self, t):
        tau = t - self.t0
        w = 2 * np.pi * self.frequency
        envelope = np.exp(-(tau**2) / (2 * self.sigma_t**2))
        signal = envelope * (
            np.cos(w * tau) - tau / (w * self.sigma_t**2) * np.sin(w * tau)
        )
        return np.where((t >= self.start_time) & (t <= self.end_time), signal, 0.0)

    def fourier_transform(self, f):
        """
        Analytic Fourier transform S(f) = int s(t) exp(-2j*pi*f*t) dt of the
        untruncated signal, used to normalize frequency-domain results.

        Parameters
        ----------
        f : float or array_like
            Frequency [Hz].

        Returns
        -------
        complex or ndarray
            Spectrum [s].
        """
        f = np.asarray(f, dtype=float)
        # FT of g*sin is a pair of Gaussians at +/- frequency; d/dt adds 2j*pi*f
        spectral = np.exp(-((f - self.frequency) ** 2) / (2 * self.fwidth**2))
        spectral -= np.exp(-((f + self.frequency) ** 2) / (2 * self.fwidth**2))
        return (
            f
            / self.frequency
            * self.sigma_t
            * np.sqrt(2 * np.pi)
            / 2
            * spectral
            * np.exp(-2j * np.pi * f * self.t0)
        )


class ContinuousSource:
    def __init__(self, frequency, ramp_time=None, start_time=0.0, end_time=np.inf):
        """
        Continuous-wave time profile with a smooth turn-on for soft sources.

        The signal is s(t) = r(t) * sin(2*pi*frequency*(t - start_time)), where
        r(t) = sin^2(pi/2 * (t - start_time)/ramp_time) rises from 0 to 1 during
        `ramp_time`. The smooth ramp avoids exciting the broadband transients of
        an abrupt switch-on.

        Parameters
        ----------
        frequency : float
            Frequency [Hz].
        ramp_time : float, optional
            Turn-on time [s]. Default is 3 periods.
        start_time, end_time : float, optional
            Time window in which the source is on [s].
        """
        if frequency <= 0:
            raise ValueError("frequency must be > 0.")
        self.frequency = frequency
        self.ramp_time = 3 / frequency if ramp_time is None else ramp_time
        self.start_time = start_time
        self.end_time = end_time

    def __call__(self, t):
        tau = t - self.start_time
        ramp = np.sin(0.5 * np.pi * np.clip(tau / self.ramp_time, 0.0, 1.0)) ** 2
        signal = ramp * np.sin(2 * np.pi * self.frequency * tau)
        return np.where((tau >= 0) & (t <= self.end_time), signal, 0.0)


class CustomSource:
    def __init__(self, func, start_time=0.0, end_time=np.inf):
        """
        User-defined time profile for soft sources.

        Parameters
        ----------
        func : callable
            Function s(t) of the time [s] returning a real value.
        start_time, end_time : float, optional
            Time window in which the source is on [s].
        """
        self.func = func
        self.start_time = start_time
        self.end_time = end_time

    def __call__(self, t):
        if t < self.start_time or t > self.end_time:
            return 0.0
        return self.func(t)


def _fused_source(src, arr, a):
    """arr[idx] += w a - J_old, J_old = w a, in one GPU kernel (fused solvers)."""
    from ..gpu_fused import idx32, source_update

    if getattr(src, "_idx32", None) is None:
        src._idx32 = idx32(src.flat_idx)
        src.J_old = src.J_old.astype(src.weights.dtype)
    source_update(arr, src._idx32, src.weights, a, src.J_old)


class CurrentSource:
    _field = "J"  # field whose samples carry the current: 'J' (E edges) or 'H'

    def __init__(
        self,
        src_time,
        component="z",
        center=(0.0, 0.0, 0.0),
        size=(0.0, 0.0, 0.0),
        amplitude=1.0,
        amp_func=None,
    ):
        """
        Soft source: impressed electric current density J added to Ampere's law.

        Unlike sources that overwrite E or H, the current only adds a forcing
        term, dE/dt = eps^-1 (curl H - J), so fields scattered back onto the
        source pass through it unperturbed. This is the appropriate source for
        antennas, local density of states and scattering calculations.

        The amplitude is integrated over the directions in which `size` is zero,
        making the radiated fields independent of the mesh resolution:
        a point source has units of current moment [A m] (I*l of a Hertzian
        dipole), a line along `component` has units of current [A], a sheet has
        units of surface current density [A/m] and a volume has units of [A/m^2].

        Parameters
        ----------
        src_time : GaussianSource, ContinuousSource or CustomSource
            Time profile s(t) of the source.
        component : str, optional
            Direction of the current: 'x', 'y' or 'z'. 'Jz'/'Ez' is accepted.
            Default is 'z'.
        center : tuple of float, optional
            Centre of the source region (x, y, z) [m].
        size : tuple of float, optional
            Extent of the source region (sx, sy, sz) [m]. Zero means a single
            cell layer in that direction. Default is a point source.
        amplitude : float or complex, optional
            Source amplitude, see units above. Default is 1.
        amp_func : callable, optional
            Spatial profile amp_func(x, y, z) [m] multiplying `amplitude`. It
            may be complex, e.g. exp(1j*(kx*x + ky*y)) for an oblique plane
            wave in a Bloch-periodic cell.

        Notes
        -----
        J is evaluated at t + dt/2, the time at which it enters the E update. A
        point source snaps to the nearest edge of `component`. MPI and GPU
        execution paths are supported. Complex amplitudes or profiles require a
        solver with complex fields (``dtype=np.complex128``); the time profile
        s(t) stays real.
        """
        component = component[-1].lower()
        if component not in ("x", "y", "z"):
            raise ValueError(f"component must be 'x', 'y' or 'z', got {component!r}.")
        if any(s < 0 for s in size):
            raise ValueError("size must be non-negative.")
        self.src_time = src_time
        self.component = component
        self.center = np.asarray(center, dtype=float)
        self.size = np.asarray(size, dtype=float)
        self.amplitude = amplitude
        self.amp_func = amp_func
        self.is_first_update = True

    def _set_edges(self, solver):
        """Select the edges inside the source region and their current weights."""
        c = "xyz".index(self.component)
        indices, coords = solver.grid.region_indices(
            self._field, self.component, self.center, self.size
        )
        I, J, K = np.meshgrid(*indices, indexing="ij")
        X, Y, Z = np.meshgrid(*coords, indexing="ij")

        # Divide by the cell widths of the zero-size directions: the primary edge
        # length along the current and the dual widths transversally. For a point
        # source this is 1/(L_c * tA_c), the volume over which the E update
        # integrates J, so the current moment is mesh-independent.
        weights = np.full(
            I.shape, self.amplitude, dtype=np.result_type(float, self.amplitude)
        )
        for d in range(3):
            if self.size[d] > 0:
                continue
            # H samples swap primary and dual widths with respect to E/J
            widths = (
                solver.grid.L if (d == c) == (self._field == "J") else solver.grid.tL
            )
            w = widths[I, J, K, "xyz"[d]]
            if np.any(w <= 0):
                raise ValueError("Source lies on a zero-width boundary cell.")
            weights = weights / w
        if self.amp_func is not None:
            weights = weights * self.amp_func(X, Y, Z)
        if np.iscomplexobj(weights) and not np.iscomplexobj(solver.J.array):
            raise ValueError(
                "Complex source amplitudes need complex fields: create the "
                "solver with dtype=np.complex128."
            )

        N = solver.Nx * solver.Ny * solver.Nz
        # Lexicographic index of Field.array (Fortran order, components stacked)
        flat = c * N + I + solver.Nx * J + solver.Nx * solver.Ny * K
        self.flat_idx = solver.J.xp.asarray(flat.ravel())
        self.weights = solver.J.xp.asarray(weights.ravel(), dtype=solver.J.dtype)
        self.J_old = solver.J.xp.zeros_like(self.weights)

    def update(self, solver, t):
        """
        Add the source current at time t + dt/2 to the solver's J.

        Only the change since the previous call is added, so currents from
        conductivity or other sources sharing the same edges are preserved.

        Parameters
        ----------
        solver : SolverFIT3D
            Solver object.
        t : float
            Current simulation time [s].
        """
        if self.is_first_update:
            self._set_edges(solver)
            self.is_first_update = False

        a = float(self.src_time(t + solver.dt / 2))
        if getattr(solver, "fused", False):
            _fused_source(self, solver.J.array, a)
            return
        J_new = self.weights * a
        solver.J.array[self.flat_idx] += J_new - self.J_old
        self.J_old = J_new


class MagneticCurrentSource(CurrentSource):
    _field = "H"

    def __init__(
        self,
        src_time,
        component="z",
        center=(0.0, 0.0, 0.0),
        size=(0.0, 0.0, 0.0),
        amplitude=1.0,
        amp_func=None,
    ):
        """
        Soft source: impressed magnetic current density M added to Faraday's law.

        The H update becomes mu dH/dt = -curl E - M, the dual of how
        `CurrentSource` enters Ampere's law. Together with an electric current
        sheet it forms a Huygens (equivalence-principle) source radiating to one
        side only: K = n x H_inc and M_s = -n x E_inc on the surface with unit
        normal n pointing into the illuminated region.

        The amplitude is integrated over the directions in which `size` is zero,
        as for `CurrentSource`: a point source has units of magnetic moment
        [V m], a line along `component` of magnetic current [V], a sheet of
        surface magnetic current density [V/m] and a volume of [V/m^2].

        Parameters
        ----------
        src_time : GaussianSource, ContinuousSource or CustomSource
            Time profile s(t) of the source.
        component : str, optional
            Direction of the magnetic current: 'x', 'y' or 'z'. 'Mz'/'Hz' is
            accepted. Default is 'z'.
        center : tuple of float, optional
            Centre of the source region (x, y, z) [m].
        size : tuple of float, optional
            Extent of the source region (sx, sy, sz) [m]. Zero means a single
            cell layer in that direction. Default is a point source.
        amplitude : float, optional
            Source amplitude, see units above. Default is 1.
        amp_func : callable, optional
            Spatial profile amp_func(x, y, z) [m] multiplying `amplitude`.

        Notes
        -----
        M lives on the H samples: on the node along `component` and at the cell
        midpoints transversally, so a point source snaps to the nearest H edge
        of the dual grid. M is evaluated at t, the centre of the leapfrog H
        update from t - dt/2 to t + dt/2 (J is evaluated at t + dt/2). The
        first update allocates `solver.M`; solvers without magnetic sources
        skip the term.
        """
        super().__init__(src_time, component, center, size, amplitude, amp_func)

    def update(self, solver, t):
        """
        Add the source magnetic current at time t to the solver's M.

        Parameters
        ----------
        solver : SolverFIT3D
            Solver object.
        t : float
            Current simulation time [s].
        """
        if solver.M is None:
            solver.M = Field(
                solver.Nx,
                solver.Ny,
                solver.Nz,
                use_gpu=solver.use_gpu,
                dtype=solver.dtype,
                coordinates=solver.grid.dual_coords,
            )
        if self.is_first_update:
            self._set_edges(solver)
            self.is_first_update = False

        a = float(self.src_time(t))
        if getattr(solver, "fused", False):
            _fused_source(self, solver.M.array, a)
            return
        M_new = self.weights * a
        solver.M.array[self.flat_idx] += M_new - self.J_old
        self.J_old = M_new
