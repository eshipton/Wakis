# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""Particle-beam source."""

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.constants import c as c_light
from scipy.constants import epsilon_0, mu_0
from scipy.sparse.linalg import spsolve

Z0 = np.sqrt(mu_0 / epsilon_0)  # Wave impedance in free space [Ohms]


class Beam:
    #: TFSF injection stops once the bunch centre is this many sigmaz past the
    #: downstream injection plane (at 8 sigma the omitted Gaussian charge is
    #: about 6e-16 of the bunch; earlier truncation leaves an exit offset).
    tfsf_truncation = 8.0
    #: TEM template of the TFSF injection: 'staircase' (2D Poisson on the
    #: primal/dual cell lengths, nodes next to PEC edges grounded) or 'operator'
    #: (built from the solver's own curl and material operators, so that it
    #: is the discrete TEM field of conformal grids too). None selects
    #: 'operator' for ``scheme='tete'`` and 'staircase' otherwise.
    tfsf_template = None

    def __init__(
        self, xsource=0.0, ysource=0.0, beta=1.0, q=1e-9, sigmaz=None, ti=None
    ):
        """
        Updates the current J every timestep to introduce a gaussian beam moving in +z
        direction. Jz is deposited at the nearest transverse primal nodes and
        the longitudinal primal-edge midpoints, at time t + dt/2. The deposited
        Gaussian center is zmin + v*(t + dt/2 - ti), where zmin is the global
        low boundary.

        Parameters
        ----------
        xsource, ysource : float, optional
            Transverse position of the source [m]. Default is 0.
        beta : float, optional
            Relativistic beta of the beam [0-1.0]. Default is 1.0.
        q : float, optional
            Beam charge [C]. Default is 1e-9.
        sigmaz : float, optional
            Beam longitudinal sigma [m]. Required.
        ti : float, optional
            Injection time [s]. Default is 8.548921333333334 * sigmaz / v.

        Attributes
        ----------
        xsource, ysource : float
            Transverse position of the source [m].
        sigmaz : float
            Beam longitudinal sigma [m].
        q : float
            Beam charge [C].
        beta : float
            Relativistic beta of the beam.
        v : float
            Beam velocity [m/s].
        ti : float
            Injection time [s].
        is_first_update : bool
            Flag for first update call.
        ixs, iys : int
            Indices of the source in x and y (set on first update).
        zmin : float
            Minimum z position (set on first update).

        Notes
        -----
        TF/SF injection assumes beta=1 and straight vacuum pipe cross-sections
        at the injection planes. Incident fields are evaluated at staggered
        positions/times and injection ends eight rms bunch lengths after the
        bunch centre passes the exit plane to suppress Gaussian-tail offsets.
        """

        self.xsource, self.ysource = xsource, ysource
        self.sigmaz = sigmaz
        self.q = q
        self.beta = beta
        self.v = c_light * beta
        if ti is not None:
            self.ti = ti
        else:
            self.ti = 8.548921333333334 * self.sigmaz / self.v
        self.is_first_update = True
        self._tfsf_field_templates = {}

    def update(self, solver, t):
        """
        Update the current density J in the solver to represent the beam at time t.

        Parameters
        ----------
        solver : object
            Solver object with attributes x, y, z, dx, dy, dz, and J.
        t : float
            Current simulation time [s].
        """
        t = float(t)
        dt = float(solver.dt)
        if self.is_first_update:
            self._initialize(solver, t)
        tete = getattr(solver, "scheme", "yee") == "tete"
        if tete:
            # TE/TM: the Ez update is driven by the average of the transverse
            # H at times n and n+1, so the consistent current is the average
            # of Jz at t and t + dt (trapezoidal); it makes the sampled
            # ultrarelativistic self-field an exact discrete solution
            # (`wakis.tete`, physics guide)
            profile = 0.5 * (
                self._compute_longitudinal_profile(solver.tz[1:], t, self.zmin)
                + self._compute_longitudinal_profile(solver.tz[1:], t + dt, self.zmin)
            )
        else:
            profile = self._compute_longitudinal_profile(
                solver.tz[1:], t + 0.5 * dt, self.zmin
            )
        # The terminal Jz edge has zero primal length at the physical high face.
        if not solver.use_mpi or solver.rank == solver.size - 1:
            profile[-1] = 0.0
        if solver.source_type == "tfsf":
            self._update_tfsf(solver, t, profile)
        else:
            self._update_direct(solver, profile)

    def _compute_longitudinal_profile(self, z_pos, t, zmin):
        """Return the normalized Gaussian bunch profile at ``z_pos`` and ``t``."""
        z_pos = np.asarray(z_pos, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        source_offset = float(zmin) - self.v * float(self.ti)
        s = (z_pos - self.v * t) - source_offset
        return (
            1
            / np.sqrt(2 * np.pi * self.sigmaz**2)
            * np.exp(-(s**2) / (2 * self.sigmaz**2))
        )

    def _initialize(self, solver, t):
        """Locate the beam and prepare the selected injection mode once."""
        self.is_first_update = False
        self.ixs, self.iys = (
            np.abs(solver.x - self.xsource).argmin(),
            np.abs(solver.y - self.ysource).argmin(),
        )
        if hasattr(solver, "ZMIN"):  # support for MPI
            self.zmin = solver.ZMIN
        else:
            self.zmin = solver.z.min()
        if solver.source_type == "tfsf":
            self._initialize_tfsf(solver, t)
        else:
            self._initialize_direct(solver)

    def _initialize_direct(self, solver):
        """Allocate the previous current profile for direct injection."""
        self.Jold = np.zeros_like(solver.J[self.ixs, self.iys, :, "z"])

    def _initialize_tfsf(self, solver, t):
        """Set TF/SF planes, current history, and incident field templates."""
        if solver.verbose and solver.activate_cpml:
            print("[!] Beam uses Total-Field/Scattered-Field injection with CPML")
        elif solver.verbose and solver.activate_pml:
            print("[!] Beam uses Total-Field/Scattered-Field injection with PML")
        solver.injection_done = False
        self._set_tfsf_planes(solver)
        self._tfsf_field_templates = {}
        self.Jold = np.zeros_like(
            solver.J[self.ixs, self.iys, self.j_start : self.j_stop, "z"]
        )
        solver.J_max = (
            self.q
            * self.v
            / solver.tdx[self.ixs]
            / solver.tdy[self.iys]
            / np.sqrt(2 * np.pi * self.sigmaz**2)
        )
        if solver.verbose > 1:
            print(
                f"[!] Total-Field/Scattered-Field injection started at t={t:.3e}s, "
                f"Jmax={solver.J_max:.3e} Cm/s"
            )
        if self.at_low_boundary:
            self._calculate_tfsf_injected_fields(
                solver, z_index=self.j_start, side="low"
            )
        if self.at_high_boundary:
            self._calculate_tfsf_injected_fields(
                solver, z_index=self.j_stop, side="high"
            )

    def _update_direct(self, solver, profile):
        """Update the longitudinal current over the complete local domain."""
        # Keep the profile and sequential divisions in their original precision;
        # only the accumulated solver field is rounded to its selected dtype.
        # [C] [m/s] [1/m] / [m] / [m] = [A/m²]
        Jprofile = (
            self.q * self.v * profile / solver.tdx[self.ixs] / solver.tdy[self.iys]
        )
        dJ = Jprofile - self.Jold
        solver.J[self.ixs, self.iys, :, "z"] += dJ
        self.Jold = Jprofile

    def _update_tfsf(self, solver, t, profile):
        """Update the current and transverse fields inside the TF/SF region."""
        t = float(t)
        dt = float(solver.dt)
        # [C] [m/s] [1/m] / [m] / [m] = [A/m²]
        Jprofile = (
            self.q
            * self.v
            * profile[self.j_start : self.j_stop]
            / solver.tdx[self.ixs]
            / solver.tdy[self.iys]
        )
        dJ = Jprofile - self.Jold
        solver.J[self.ixs, self.iys, self.j_start : self.j_stop, "z"] += dJ
        self.Jold = Jprofile

        if solver.injection_done:
            return

        # Update transverse E and H fields on the injection planes using the
        # pre-calculated 2D templates.
        tete = getattr(solver, "scheme", "yee") == "tete"
        # TE/TM stores ex, ey at half-integer and hx, hy at integer times:
        # the injected E (H) is sampled half a step later (earlier) than Yee
        t_E = t + 0.5 * dt if tete else t
        t_H = t if tete else t + 0.5 * dt
        if self.at_low_boundary:
            Einj_x, Einj_y, _, _ = self.get_injected_2D_slice(
                solver, solver.z[self.j_start], t_E, side="low"
            )
            solver.E_trans[:, :, self.j_start, "x"] = Einj_x
            solver.E_trans[:, :, self.j_start, "y"] = Einj_y
            _, _, Hinj_x, Hinj_y = self.get_injected_2D_slice(
                solver, solver.tz[self.j_start + 1], t_H, side="low"
            )
            solver.H_trans[:, :, self.j_start, "x"] = -Hinj_x
            solver.H_trans[:, :, self.j_start, "y"] = -Hinj_y

        if self.at_high_boundary:
            Einj_x, Einj_y, _, _ = self.get_injected_2D_slice(
                solver, solver.z[self.j_stop], t_E, side="high"
            )
            solver.E_trans[:, :, self.j_stop, "x"] = -Einj_x
            solver.E_trans[:, :, self.j_stop, "y"] = -Einj_y
            _, _, Hinj_x, Hinj_y = self.get_injected_2D_slice(
                solver, solver.tz[self.j_stop + 1], t_H, side="high"
            )
            solver.H_trans[:, :, self.j_stop, "x"] = Hinj_x
            solver.H_trans[:, :, self.j_stop, "y"] = Hinj_y

        # At 8 sigma the omitted Gaussian charge is about 6e-16 of the bunch;
        # earlier truncation leaves an exit offset.
        z_source = self.zmin + self.v * (t + 0.5 * dt - self.ti)
        if z_source - self.high_plane > self.tfsf_truncation * self.sigmaz:
            solver.injection_done = True
            del solver.E_trans, solver.H_trans
            del self._tfsf_field_templates
            del solver.tf_dxz, solver.tf_dyz, solver.tf_dtxz, solver.tf_dtyz
            if solver.verbose > 1:
                print(
                    f"[!] Total-Field/Scattered-Field injection done at t={t:.3e}s, "
                    f"switching to regular field updates"
                )

    def _set_tfsf_planes(self, solver):
        """Set local current limits and the physical injection planes."""
        self.at_low_boundary = not solver.use_mpi or solver.rank == 0
        self.at_high_boundary = not solver.use_mpi or solver.rank == solver.size - 1
        low_pml = solver.bc_low[2].lower() in ("cpml", "pml")
        high_pml = solver.bc_high[2].lower() in ("cpml", "pml")

        # Apply the PML offset only on the corresponding physical z face.
        self.j_start = solver.n_pml + 1 if self.at_low_boundary and low_pml else 1
        high_offset = solver.n_pml + 2 if high_pml else 2
        if self.at_high_boundary:
            self.j_stop = solver.Nz - high_offset
        else:
            # Current slices exclude the stop; Nz - 1 includes the last physical cell.
            self.j_stop = solver.Nz - 1

        # All MPI ranks use the same global high plane to end injection together.
        if solver.use_mpi:
            global_stop = solver.NZ - high_offset
            self.high_plane = solver.Z[global_stop]
        else:
            self.high_plane = solver.z[self.j_stop]

    @staticmethod
    def _get_tfsf_pec_node_mask(solver, z_index):
        """Return the transverse potential nodes fixed to zero by PEC."""
        # The outer boundary is PEC, so only the interior nodes need inspection.
        pec_nodes = np.ones((solver.Nx, solver.Ny), dtype=bool)

        # A potential node is PEC when any incident electric edge is PEC.
        pec_nodes[1:-1, 1:-1] = (
            (solver.ieps[1:-1, 1:-1, z_index, "x"] == 0)
            | (solver.ieps[:-2, 1:-1, z_index, "x"] == 0)
            | (solver.ieps[1:-1, 1:-1, z_index, "y"] == 0)
            | (solver.ieps[1:-1, :-2, z_index, "y"] == 0)
            | (solver.ieps[1:-1, 1:-1, z_index, "z"] == 0)
            | (solver.ieps[1:-1, 1:-1, z_index - 1, "z"] == 0)
        )
        return pec_nodes

    def _solve_tfsf_transverse_potential(self, solver, z_index):
        """Solve the normalized transverse Poisson problem for TF/SF injection.

        The relativistic beam is represented by a line charge at ``(ixs, iys)``.
        Its normalized scalar potential satisfies the two-dimensional Poisson
        equation on the selected z-plane. The outer boundary and nodes incident
        to any PEC electric edge use the Dirichlet condition ``potential = 0``.
        TF/SF initialization completes the PEC edge constraints between
        these nodes so the potential and time-domain walls agree.
        Primal and dual edge lengths come from ``solver.L`` and ``solver.tL``
        on this plane, matching the lengths used by the time-domain operators.

        Every remaining node contributes one row of a five-point finite-
        difference stencil, ordered as::

            [center, east, west, north, south]

        with the center coefficient equal to the negative sum of the four
        directional coefficients. Rather than visiting the grid with nested
        Python loops, the method finds all free nodes first and calculates these
        five entries for every row as NumPy arrays. The row indices, column
        indices, and coefficients are then flattened into a COO sparse matrix
        and converted to CSR for the linear solve.

        Returns
        -------
        numpy.ndarray
            Normalized scalar potential with shape ``(Nx, Ny)``.
        """
        nx, ny = solver.Nx, solver.Ny
        node_count = nx * ny

        # Map each (x, y) node to its row in the flattened Poisson system.
        # PEC nodes use a Dirichlet row; the five-point stencil applies elsewhere.
        node_indices = np.arange(node_count).reshape(nx, ny)
        pec_nodes = self._get_tfsf_pec_node_mask(solver, z_index)
        free_x, free_y = np.nonzero(~pec_nodes)
        free_rows = node_indices[free_x, free_y]

        # Compute the four directional coefficients for every free node at once.
        # Each free row contains [center, east, west, north, south].
        lx = solver.L[:, :, z_index, "x"]
        ly = solver.L[:, :, z_index, "y"]
        tlx = solver.tL[:, :, z_index, "x"]
        tly = solver.tL[:, :, z_index, "y"]
        east = 1.0 / (lx[free_x, free_y] * tlx[free_x, free_y])
        west = 1.0 / (lx[free_x - 1, free_y] * tlx[free_x, free_y])
        north = 1.0 / (ly[free_x, free_y] * tly[free_x, free_y])
        south = 1.0 / (ly[free_x, free_y - 1] * tly[free_x, free_y])

        stencil_columns = np.column_stack(
            (
                free_rows,
                node_indices[free_x + 1, free_y],
                node_indices[free_x - 1, free_y],
                node_indices[free_x, free_y + 1],
                node_indices[free_x, free_y - 1],
            )
        )
        stencil_coefficients = np.column_stack(
            (-(east + west + north + south), east, west, north, south)
        )

        # PEC rows contain only a unit diagonal; append all free-node stencils.
        pec_rows = node_indices[pec_nodes]
        pec_columns = pec_rows
        pec_coefficients = np.ones(pec_rows.size, dtype=solver.dtype)

        free_matrix_rows = np.repeat(free_rows, 5)
        free_matrix_columns = stencil_columns.ravel()
        free_matrix_coefficients = stencil_coefficients.ravel()

        rows = np.concatenate((pec_rows, free_matrix_rows))
        columns = np.concatenate((pec_columns, free_matrix_columns))
        coefficients = np.concatenate((pec_coefficients, free_matrix_coefficients))

        # Excite the beam node with a normalized line charge, unless it lies on PEC.
        source_term = np.zeros(node_count, dtype=solver.dtype)
        source_node = node_indices[self.ixs, self.iys]
        source_term[source_node] = -1.0 / (c_light * epsilon_0)
        source_term[pec_nodes.ravel()] = 0.0

        # Assemble once in COO format, then convert to CSR for the sparse solve.
        matrix = sp.coo_matrix(
            (coefficients, (rows, columns)),
            shape=(node_count, node_count),
            dtype=solver.dtype,
        ).tocsr()
        potential = np.asarray(spsolve(matrix, source_term), dtype=solver.dtype)
        return potential.reshape((nx, ny))

    def _calculate_tfsf_injected_fields(self, solver, z_index, side):
        """Compute transverse TEM templates using the plane's primal edge lengths."""
        if self.beta != 1.0:
            raise NotImplementedError(
                "Only relativistic beta=1 is currently implemented."
            )
        if side not in ("low", "high"):
            raise ValueError("side must be either 'low' or 'high'")

        template = self.tfsf_template
        if template is None:
            tete = getattr(solver, "scheme", "yee") == "tete"
            template = "operator" if tete else "staircase"
        if template == "operator":
            self._tfsf_field_templates[side] = self._operator_template(solver, z_index)
            return

        potential = self._solve_tfsf_transverse_potential(solver, z_index)
        electric_x = np.zeros((solver.Nx, solver.Ny), dtype=solver.dtype)
        electric_y = np.zeros_like(electric_x)
        lx = solver.L[:-1, :, z_index, "x"]
        ly = solver.L[:, :-1, z_index, "y"]
        # Zero-length constrained edges carry no electric line integral.
        np.divide(
            -np.diff(potential, axis=0), lx, out=electric_x[:-1, :], where=lx != 0
        )
        np.divide(
            -np.diff(potential, axis=1), ly, out=electric_y[:, :-1], where=ly != 0
        )

        wave_impedance = np.dtype(solver.dtype).type(Z0)
        magnetic_x = -electric_y / wave_impedance
        magnetic_y = electric_x / wave_impedance
        self._tfsf_field_templates[side] = (
            electric_x,
            electric_y,
            magnetic_x,
            magnetic_y,
        )

    def _operator_template(self, solver, k):
        """
        Unit-current TEM template on the plane k from the solver's operators.

        With A = iDa iDmu C Ds and B = iDeps itDa C^H tDs (the solver's FIT
        operators, conformal metrics included), the self-field of a v = c
        line current is E_xy = -D phi (D: transverse gradient over the open
        edge lengths, so that A E has no h_z part), H_x = -(a_x dz / c) E_y,
        H_y = (a_y dz / c) E_x with a the longitudinal coefficients of A
        (H = z x E / Z0 on full cells), and phi solves the transverse
        equation (B H)_z = ieps_z J_z for J_z = 1 A/m^2 on the source edge.
        Nodes next to a closed edge (open length 0 or ieps = 0) are grounded. On
        staircase grids this is the 'staircase' template; on conformal grids
        it is the discrete TEM field the time step propagates.
        """
        Nx, Ny, N = solver.Nx, solver.Ny, solver.N
        nxy = Nx * Ny
        p = np.arange(nxy) + k * nxy  # flat indices of plane k
        q = p + nxy  # plane k + 1
        ieps = solver.ieps.toarray()
        ieps = ieps.get() if hasattr(ieps, "get") else np.asarray(ieps)
        Ds = solver.Ds.diagonal()
        # Open lengths; edges in staircase PEC (ieps = 0) carry no voltage
        lx = np.where(ieps[p] > 0, Ds[p], 0.0)
        ly = np.where(ieps[N + p] > 0, Ds[N + p], 0.0)
        rows_h = np.concatenate([p, N + p])
        A = (sp.csr_matrix(solver.iDa)[rows_h] @ solver.iDmu @ solver.C
             @ solver.Ds).tocsr()  # fmt: skip
        a_x = -np.asarray(A[np.arange(nxy), N + q]).ravel()
        a_y = np.asarray(A[nxy + np.arange(nxy), q]).ravel()
        B = (sp.csr_matrix(solver.iDeps)[2 * N + p] @ solver.itDa
             @ solver.C.conj().transpose() @ solver.tDs).tocsr()  # fmt: skip
        Bz = B[:, np.concatenate([p, N + p])]  # e_z <- (h_x, h_y) on plane k
        dz = solver.grid.dz[min(k, len(solver.grid.dz) - 1)]

        i, j = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")
        i, j = i.ravel(order="F"), j.ravel(order="F")
        node = i + j * Nx

        # Gradient over open lengths: e_x(i,j) = -(phi(i+1,j) - phi(i,j))/l_x
        def grad(l, step, last):
            ok = (l > 0) & ~last
            r = np.flatnonzero(ok)
            il = 1.0 / l[r]
            return sp.csr_matrix(
                (np.concatenate([il, -il]), (np.concatenate([r, r]),
                 np.concatenate([node[r], node[r] + step]))), shape=(nxy, nxy),
            )  # fmt: skip

        Dx = grad(lx, 1, i == Nx - 1)
        Dy = grad(ly, Nx, j == Ny - 1)
        # Free nodes: interior, all four transverse edges open
        free = (i > 0) & (i < Nx - 1) & (j > 0) & (j < Ny - 1)
        free &= (lx > 0) & (ly > 0)
        free &= np.roll(lx, 1) > 0
        free &= np.roll(ly, Nx) > 0
        free &= ieps[2 * N + p] > 0
        f = np.flatnonzero(free)
        # h_xy = R e_xy with e_xy = -[Dx; Dy] phi
        R = sp.bmat([[None, sp.diags(-a_x * dz / c_light)],
                     [sp.diags(a_y * dz / c_light), None]], format="csr")  # fmt: skip
        G = -sp.vstack([Dx, Dy]).tocsr()
        S = (Bz @ R @ G).tocsr()[f][:, f]
        src = self.ixs + self.iys * Nx
        rhs = np.zeros(f.size)
        where = np.flatnonzero(f == src)
        if where.size == 0:
            raise ValueError("Beam source node is not inside the open beam pipe.")
        rhs[where[0]] = ieps[2 * N + p[src]]
        phi = np.zeros(nxy)
        phi[f] = spsolve(S.tocsc(), rhs)
        e = G @ phi
        h = R @ e

        def plane(v):
            return v.reshape((Nx, Ny), order="F").astype(solver.dtype)

        return plane(e[:nxy]), plane(e[nxy:]), plane(h[:nxy]), plane(h[nxy:])

    def get_injected_2D_slice(self, solver, z_pos, t, side):
        """
        Evaluates the analytical 2D transverse E and H fields at a specific
        scalar z-coordinate and time t.

        Parameters
        ----------
        solver : object
            The solver instance containing the simulation grid and parameters.
        z_pos : float
            The exact staggered z-coordinate of the boundary plane [m].
        t : float
            The exact staggered simulation time [s].
        side : {'low', 'high'}
            Specifies which boundary plane to evaluate ('low' or 'high').

        Returns
        -------
        E_inj_x, E_inj_y, H_inj_x, H_inj_y : 2D numpy arrays of shape (Nx, Ny)
        """

        profile = self._compute_longitudinal_profile(z_pos, t, self.zmin)
        Jz_pos = self.q * self.v * profile  # [A]
        Jz_pos /= solver.tdx[self.ixs] * solver.tdy[self.iys]  # [A/m²]
        Jz_pos = np.asarray(Jz_pos, dtype=solver.dtype)

        electric_x, electric_y, magnetic_x, magnetic_y = self._tfsf_field_templates[
            side
        ]

        return (  # compatibility with np.float32
            np.multiply(electric_x, Jz_pos, dtype=solver.dtype),
            np.multiply(electric_y, Jz_pos, dtype=solver.dtype),
            np.multiply(magnetic_x, Jz_pos, dtype=solver.dtype),
            np.multiply(magnetic_y, Jz_pos, dtype=solver.dtype),
        )

    def plot(self, t):
        """
        Plot the time evolution of the beam current profile.

        Parameters
        ----------
        t : array_like
            Array of time values [s].
        """
        profile = self._compute_longitudinal_profile(0.0, t, 0.0)
        source = self.q * self.v * profile  # line current [A]

        fig, ax = plt.subplots()
        ax.plot(t, source, "darkorange")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Beam current [A]", color="darkorange")
        ax.set_ylim(0.0, +np.abs(source).max() * 1.3)

        fig.tight_layout()
        plt.show()
