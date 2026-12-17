# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import inspect
import time

import h5py
import numpy as np
from scipy.constants import c as c_light
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0 as mu_0
from scipy.sparse import csc_matrix as sparse_mat
from scipy.sparse import diags, hstack, vstack

from . import conformal, tete
from .boundaries import (
    BCsMixin,
    _assemble_curl,
    _dia_view,
    _scale_csr_lr,
    _scale_csr_lr_gpu,
)
from .dispersive import DispersiveMixin
from .field import Field
from .gain import GainMixin
from .logger import Logger
from .materials import material_lib
from .nonlinear import NonlinearMixin
from .plotting import PlotMixinSolver as PlotMixin
from .routines import RoutinesMixin
from .step_registry import StepRegistry, StepRegistryMixin
from .subcell import SubcellMixin
from .time_varying import TimeVaryingMixin

try:
    import cupy as cp

    # CSR: cuSPARSE runs the (non-transposed) CSR SpMV faster than CSC
    from cupyx.scipy.sparse import csr_matrix as gpu_sparse_mat

    imported_cupyx = True
except ImportError:
    imported_cupyx = False

_GPU_KERNELS = None


def _abort_world(comm, msg: str) -> None:
    """Write ``msg`` to ``sys.stderr`` and abort ``comm`` with exit code 1."""
    import sys

    sys.stderr.write(f"{msg}\n")
    sys.stderr.flush()
    comm.Abort(1)


def _gpu_kernels():
    """Fused CuPy kernels of the standard H and E updates (built on first use)."""
    global _GPU_KERNELS
    if _GPU_KERNELS is None:
        _GPU_KERNELS = (
            cp.ElementwiseKernel(
                "T curl, float64 dt", "T h", "h -= (T)dt * curl", "wakis_update_h"
            ),
            cp.ElementwiseKernel(
                "T curl, R ieps, T j, float64 dt",
                "T e",
                "e += (T)dt * (curl - ieps * j)",
                "wakis_update_e",
            ),
        )
    return _GPU_KERNELS


try:
    from sparse_dot_mkl import csr_matrix as mkl_sparse_mat
    from sparse_dot_mkl import dot_product_mkl

    imported_mkl = True
except ImportError:
    imported_mkl = False


class SolverFIT3D(
    PlotMixin,
    RoutinesMixin,
    BCsMixin,
    DispersiveMixin,
    GainMixin,
    NonlinearMixin,
    SubcellMixin,
    TimeVaryingMixin,
    StepRegistryMixin,
):
    def __init__(
        self,
        grid,
        wake=None,
        cfln=0.5,
        dt=None,
        bc_low=None,
        bc_high=None,
        use_stl=False,
        use_conductors=False,
        use_gpu=False,
        use_mpi=False,
        use_sibc=False,
        fmax=1e9,
        dtype=np.float64,
        n_pml=10,
        kappa_max=5,
        alpha_max=0.05,
        sigma_factor=1,
        pml_exp=4,
        source_type="direct",
        bg=[1.0, 1.0, 0.0],
        verbose=2,
        k_bloch=None,
        scheme="yee",
        fused=False,
    ):
        """
        3D time-domain electromagnetic solver based on the Finite Integration
        Technique (FIT).

        Using GridFIT3D's mesh and geometry, it handles the material assignment,
        boundary conditions and time-stepping.
        Supports CPU, optional GPU acceleration (cupyx) and MPI
        domain decomposition. Provides utilities for importing conductors and
        STL solids, applying PML/ABC boundaries, and saving/restoring solver
        state.

        Parameters
        ----------
        grid : GridFIT3D
            Instance providing mesh, coordinate arrays and geometry flags.
        wake : WakeSolver, optional
            Wakefield object with beam parameters used for wake computations.
        cfln : float, optional
            CFL number used to compute a stable timestep when ``dt`` is None.
        dt : float, optional
            Explicit timestep. If provided, it overrides the CFL-based value.
        bc_low, bc_high : list of str, optional
            Boundary conditions for low/high faces in (x, y, z) order. Default
            is periodic on all faces. With the default
            ``GridFIT3D(boundary_at_domain_edge=True)`` the non-periodic faces
            lie on the domain bounds (xmin, xmax, ...).
            ``'bloch'`` faces (paired on an axis) impose the Floquet-Bloch
            condition F(r + L) = F(r) exp(1j k_bloch L) with the domain length
            L along that axis; see ``k_bloch``.
        use_stl : bool, optional
            If True, assign permittivity/conductivity from grid.primal_masks
            and permeability from grid.dual_masks. Later solids take precedence
            in overlaps. TF/SF initialization additionally completes PEC edges
            between conductor nodes.
        use_conductors : bool, optional
            [LEGACY] will be removed in future releases.
            If True, import conductor geometry from ``conductors.py`` masks.
        use_sibc : bool, optional
            [LEGACY] will be removed in future releases.
            True raises NotImplementedError; default False.
        fmax : float, optional
            [LEGACY] will be removed in future releases.
            Nominal frequency of interest [Hz], stored as metadata; it does not
            restrict the simulated spectrum. Defaults to 1 GHz, or wake.fmax
            when a wake is supplied and the default value is retained.
        use_gpu : bool, optional
            Enable GPU acceleration via ``cupyx`` (if available).
        use_mpi : bool, optional
            Enable MPI execution for a subdivided grid.
        dtype : numpy dtype, optional
            Numeric dtype of the E, H and J fields (default ``np.float64``).
            ``np.complex128`` or ``np.complex64`` select complex fields, needed
            for Bloch boundaries with nonzero ``k_bloch``. Material tensors and
            the timestep always use the matching real precision.
        n_pml : int, optional
            Number of physical cells in each PML or CPML boundary layer.
            CPML magnetic corrections exclude the terminal storage plane.
        kappa_max : float, optional
            Maximum kappa value for CPML boundaries.
        alpha_max : float, optional
            Maximum alpha value for CPML boundaries.
        sigma_factor : float, optional
            Scaling factor for CPML conductivity profile.
        pml_exp : float, optional
            Exponent for CPML conductivity profile.
        source_type : str, optional
            Type of source injection: 'direct', or 'tfsf' for 'Total-Field/Scattered-Field'.
        bg : sequence or str, optional
            Background material [eps_r, mu_r, sigma] or a material key from
            the library. If a sigma value is provided conductivity handling is
            enabled.
        verbose : int or bool, optional
            Verbosity flag for initialization messages.
        k_bloch : sequence of 3 float, optional
            Bloch wavevector (kx, ky, kz) [rad/m] applied on axes with
            ``'bloch'`` faces; components on other axes must be zero. A
            nonzero component requires a complex ``dtype``. Default is zero.
        scheme : {'yee', 'tete'}, optional
            Time-stepping scheme. 'yee' (default) is the standard FIT/Yee
            leapfrog. 'tete' is the explicit TE/TM scheme of Dohlus and
            Zagorodnov (J. Comput. Phys. 228, 2822, 2009), dispersion-free
            along z at the magic step dt = dz/c (used when ``dt`` is None;
            ``cfln`` is ignored). It is stable for
            c dt <= min(dz, (dx^-2 + dy^-2)^-1/2), so it needs
            dz <= (dx^-2 + dy^-2)^-1/2 (e.g. dx = dy >= sqrt(2) dz) to run at
            the magic step. Supports PEC/PMC/periodic/Bloch walls, CPML on the
            z faces only, conformal PEC, conductivity, GPU and MPI; see
            `wakis.tete` for the limits.
        fused : bool, optional
            GPU only (``use_gpu=True``, no MPI): time-step with the fused
            kernels of `wakis.gpu_fused` (two kernels per step, also with
            CPML; sources and DFT/flux/mode monitors in one kernel each)
            instead of one CuPy operation per array expression. Same
            arithmetic up to round-off. Default False.

        Attributes
        ----------
        E, H, J : wakis.Field
            Electric field, magnetic field and current density containers.
            E/J carry grid.primal_coords; H carries grid.dual_coords.
            Access components via labels 'x','y','z'. Example:
            ``solver.E[:, :, n, 'z']`` gives Ez at z-index n.
        ieps, imu, sigma : wakis.Field
            Material tensors (inverse permittivity, inverse permeability and
            conductivity) stored per field component. ieps/sigma carry primal
            coordinates and imu carries dual coordinates.
        grid : GridFIT3D
            Reference to the input grid object, which owns the primal and dual
            metric fields (L, iA, tL, itA). Boundary corrections use
            solver-owned copies of the dual metrics, leaving this grid unchanged.
        L, iA : wakis.Field
            Aliases of the grid's primal edge lengths and inverse face areas.
        tL, itA : wakis.Field
            Solver-owned dual edge lengths and inverse dual face areas,
            including periodic boundary corrections.
        x, y, z : ndarray
            Aliases of the grid's primal node coordinates.
        tx, ty, tz : ndarray
            Aliases of the grid's dual node coordinates.
        dx, dy, dz : ndarray
            Aliases of the grid's primal cell widths.
        tdx, tdy, tdz : ndarray
            Dual cell widths along each axis, including boundary half-cells.
        dt : float
            Time-step used for time integration.
        cfln : float
            CFL number used when computing dt from grid spacing.
        """

        if use_sibc:
            raise NotImplementedError(
                "Surface impedance boundary conditions are not implemented."
            )

        if verbose:
            print("Initializing Electromagnetic solver...")
        self.verbose = verbose
        t0 = time.time()
        self.logger = Logger()

        # Flags
        self.step_0 = True
        self.nstep = int(0)
        self.plotter_active = False
        self.use_conductors = use_conductors
        self.use_stl = use_stl
        self.use_gpu = use_gpu
        self.use_mpi = use_mpi
        # MPI conformal FIT: remote face couplings (`conformal.ConformalHalo`)
        self._conformal_halo = None
        self.use_sibc = use_sibc
        self.fmax = fmax  # nominal frequency of interest [Hz]
        self.activate_abc = False  # Will turn true if abc BCs are chosen
        self.activate_pml = False  # Will turn true if pml BCs are chosen
        self.activate_cpml = False  # Will turn true if cpml BCs are chosen
        self.source_type = str(source_type).lower()  # 'direct' or 'tfsf'
        if self.source_type not in ("direct", "tfsf"):
            raise ValueError(
                f"Invalid source_type={source_type!r}; expected 'direct' or 'tfsf'."
            )
        self.use_conductivity = False  # Will turn true with conductive material or pml
        self.imported_mkl = imported_mkl  # Use MKL backend when available
        self.one_step = self._one_step
        self.step_registry = StepRegistry(self)
        self.scheme = str(scheme).lower()
        if self.scheme not in ("yee", "tete"):
            raise ValueError(f"Invalid scheme={scheme!r}; expected 'yee' or 'tete'.")

        if use_stl:
            self.use_conductors = False
        self.update_logger(["use_gpu", "use_mpi", "source_type"])

        # Grid
        self.grid = grid
        self.L = grid.L
        self.iA = grid.iA
        self.tL = grid.tL.copy()  # will change with periodic BCs
        self.itA = grid.itA.copy()  # will change with periodic BCs
        self.background = bg
        self.Nx = self.grid.Nx
        self.Ny = self.grid.Ny
        self.Nz = self.grid.Nz
        self.N = self.Nx * self.Ny * self.Nz

        self.dx, self.dy, self.dz = self.grid.dx, self.grid.dy, self.grid.dz
        self.x, self.y, self.z = self.grid.x, self.grid.y, self.grid.z
        self.tx, self.ty, self.tz = self.grid.tx, self.grid.ty, self.grid.tz
        self.update_logger(["grid", "background"])

        # Wake computation
        self.wake = wake
        if self.wake is not None:
            self.logger.wakeSolver = self.wake.logger.wakeSolver
        if wake is not None and fmax == 1e9:
            self.fmax = self.wake.fmax
        if verbose > 1:
            print(f"    * Maximum frequency set to fmax={self.fmax / 1e9} GHz")

        # Optional mid-step hooks executed between the H and E updates (wakis.particles)
        self._mid_step_fn = None
        self._mid_step_takes_arg = False
        self._mid_step_hooks = []
        self._mid_step_hook_takes_arg = []
        self._H_before_update = None
        self.particles_comm = "nccl"
        self._nccl_comm = None
        self._nccl_unavailable = False
        self._pinned_field_comm_bufs = {}
        self._profile_mpi = False
        self._last_ghost_exchange_s = 0.0

        # MPI init (before allocating GPU fields so each rank binds to its node-local GPU)
        if self.use_mpi:
            if self.grid.use_mpi:
                self._mpi_initialize()
                self.one_step = self._mpi_one_step
            else:
                print(
                    "[!] Grid not subdivided for MPI, set `use_mpi`=True also in \
                    `GridFIT3D` to enable MPI"
                )

        # Fields
        self.dtype = dtype
        self.E = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            use_gpu=self.use_gpu,
            dtype=self.dtype,
            coordinates=self.grid.primal_coords,
        )
        self.H = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            use_gpu=self.use_gpu,
            dtype=self.dtype,
            coordinates=self.grid.dual_coords,
        )
        self.J = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            use_gpu=self.use_gpu,
            dtype=self.dtype,
            coordinates=self.grid.primal_coords,
        )
        # Impressed magnetic current density [V/m^2], allocated by magnetic sources
        self.M = None
        # Off-diagonal permittivity couplings (wakis.tensor_averaging)
        self.tensor_operator = None
        self._owned_edge_sets = {}

        # Curl operator
        if verbose:
            print("Assembling operator matrices...")

        # Incidence matrices Px Py Pz
        # Terminal nodes have no forward primal edge on their respective axis.
        # Keep DIA storage for the precomputed CPML derivatives used each step.
        rows = np.arange(self.N)
        active_x = (rows % self.Nx != self.Nx - 1).astype(np.int8)
        self.Px = diags(
            [-active_x, active_x[:-1]],
            [0, 1],
            shape=(self.N, self.N),
            dtype=np.int8,
            format="dia",
        )

        active_y = ((rows // self.Nx) % self.Ny != self.Ny - 1).astype(np.int8)
        self.Py = diags(
            [-active_y, active_y[: -self.Nx]],
            [0, self.Nx],
            shape=(self.N, self.N),
            dtype=np.int8,
            format="dia",
        )

        active_z = ((rows // (self.Nx * self.Ny)) % self.Nz != self.Nz - 1).astype(
            np.int8
        )
        self.Pz = diags(
            [-active_z, active_z[: (-self.Nx * self.Ny)]],
            [0, (self.Nx * self.Ny)],
            shape=(self.N, self.N),
            dtype=np.int8,
            format="dia",
        )

        # Boundaries
        self.bc_low = ["Periodic"] * 3 if bc_low is None else bc_low
        self.bc_high = ["Periodic"] * 3 if bc_high is None else bc_high
        self.update_logger(["bc_low", "bc_high"])
        self._global_pml = any(
            str(x).lower() == "pml" for x in (*self.bc_low, *self.bc_high)
        )
        self._global_cpml = any(
            str(x).lower() == "cpml" for x in (*self.bc_low, *self.bc_high)
        )
        self.k_bloch = np.zeros(3) if k_bloch is None else np.asarray(k_bloch, float)
        if self.k_bloch.shape != (3,):
            raise ValueError("k_bloch must have three components (kx, ky, kz).")

        # Boundaries to C
        if verbose:
            print("Applying boundary conditions...")
        self._apply_bc_to_C()

        # Diagonal matrices for grid metrics
        self.Ds = _dia_view(self.L.toarray(), self.dtype)
        self.iDa = _dia_view(self.iA.toarray(), self.dtype)

        self.tDs = _dia_view(self.tL.toarray(), self.dtype)
        self.itDa = _dia_view(self.itA.toarray(), self.dtype)

        # Materials
        if verbose:
            print("Adding material tensors...")
        if type(bg) is str:
            bg = material_lib[bg.lower()]

        if len(bg) == 3 and bg[2] > 0.0:
            self.eps_bg, self.mu_bg, self.sigma_bg = (
                bg[0] * eps_0,
                bg[1] * mu_0,
                bg[2],
            )
            if not bg == [1.0, 1.0, 0.0]:
                self.use_conductivity = True
        else:
            self.eps_bg, self.mu_bg, self.sigma_bg = (
                bg[0] * eps_0,
                bg[1] * mu_0,
                0.0,
            )

        # Max conductivity that can be resolved without SIBC
        dn = np.sqrt(2) * min(self.dx.min(), self.dy.min(), self.dz.min())
        self.sigma_max = 10 / (np.pi * self.fmax * mu_0 * dn**2)
        if self.verbose > 1:
            print(f"    * Max resolved conductivity without SIBC: {self.sigma_max} S/m")

        # Materials and dt stay real for complex (Bloch) fields
        real_dtype = np.finfo(self.dtype).dtype.type
        self.ieps = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            dtype=real_dtype,
            coordinates=self.grid.primal_coords,
        )
        self.ieps.array.fill(1.0 / self.eps_bg)
        self.imu = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            dtype=real_dtype,
            coordinates=self.grid.dual_coords,
        )
        self.imu.array.fill(1.0 / self.mu_bg)
        self.sigma = Field(
            self.Nx,
            self.Ny,
            self.Nz,
            dtype=real_dtype,
            coordinates=self.grid.primal_coords,
        )
        self.sigma.array.fill(self.sigma_bg)

        if self.use_stl:
            self._apply_stl_materials()

        # Conformal FIT: open edge lengths and face areas, averaged materials
        use_conformal = getattr(self.grid, "conformal", False) or getattr(
            self.grid, "sheets", None
        )
        if use_conformal:
            if self.activate_pml or self.use_sibc:
                raise NotImplementedError(
                    "Conformal FIT does not support PML or SIBC; use CPML."
                )
            conformal.apply_conformal_materials(self)

        # Fill PML BCs
        if self.activate_pml:
            if verbose:
                print("Filling PML sigmas...")
            if self.source_type != "tfsf":
                self.source_type = (
                    "tfsf"  # Force Total-Field/Scattered-Field injection for PML
                )
                if verbose:
                    print(
                        "[!] PML works better with Total-Field/Scattered-Field injection, setting source_type='tfsf'"
                    )
                self.update_logger(["source_type"])
            self.n_pml = n_pml
            self._initialize_PML()
            self.update_logger(["n_pml"])
            if verbose > 1:
                print(f"    * PML thickness: {self.n_pml} cells")
        elif self._global_pml:
            if self.source_type != "tfsf":
                self.source_type = "tfsf"
                self.update_logger(["source_type"])
            self.n_pml = n_pml

        # Fill PML BCs
        if self.activate_cpml:
            if verbose:
                print("Filling CPML parameters...")
            self.one_step = self._one_step_cpml
            if self.source_type != "tfsf":
                self.source_type = "tfsf"  # Forced for CPML
                if verbose:
                    print(
                        "[!] CPML requires Total-Field/Scattered-Field injection, setting source_type='tfsf'"
                    )
                self.update_logger(["source_type"])
            self.n_pml = n_pml
            self.kappa_max = kappa_max
            self.alpha_max = alpha_max
            self.sigma_factor = sigma_factor
            self.pml_exp = pml_exp
            self._initialize_CPML()
            self.update_logger(
                ["n_pml", "kappa_max", "alpha_max", "sigma_factor", "pml_exp"]
            )
            if verbose > 1:
                print(f"    * CPML thickness: {self.n_pml} cells")
        elif self._global_cpml:
            if self.source_type != "tfsf":
                self.source_type = "tfsf"
                self.update_logger(["source_type"])
            self.n_pml = n_pml

        # TF/SF PEC constraints must precede material-dependent precomputation.
        if self.source_type == "tfsf":
            self._initialize_tfsf()

        # Timestep calculation
        if verbose:
            print("Calculating maximal stable timestep...")
        self.cfln = cfln
        if self.scheme == "tete":
            tete.check_supported(self)
        if dt is None and self.scheme == "tete":
            self.dt = tete.magic_dt(self)
        elif dt is None:
            dz_all = (
                np.diff(self.grid.Z)
                if getattr(self.grid, "Z", None) is not None
                else self.dz
            )
            self.dt = cfln / (
                c_light
                * np.sqrt(
                    1 / np.min(self.dx) ** 2
                    + 1 / np.min(self.dy) ** 2
                    + 1 / np.min(dz_all) ** 2
                )
            )
        else:
            self.dt = dt
        self.dt = real_dtype(self.dt)

        if self.use_conductivity:  # relaxation time criterion tau
            mask = np.logical_and(
                self.sigma.toarray() != 0,  # for non-conductive
                self.ieps.toarray() != 0,
            )  # for PEC eps=inf

            self.tau = (1 / self.ieps.toarray()[mask]) / self.sigma.toarray()[mask]

            if self.dt > self.tau.min():
                self.dt = real_dtype(self.tau.min())

        if self.use_mpi and self.grid.use_mpi:
            from mpi4py import MPI

            self.dt = real_dtype(self.comm.allreduce(float(self.dt), op=MPI.MIN))
        self.update_logger(["dt"])

        if self.verbose > 1:
            print(f"    * Simulation timestep: dt={self.dt:.3e} s")
        if self.verbose > 1 and wake is not None:
            wakelength = 1.0 if self.wake.wakelength is None else self.wake.wakelength
            tmax = (
                wakelength + self.wake.ti * self.wake.v + (self.z.max() - self.z.min())
            ) / self.wake.v  # [s]
            print(
                f"    * Total simulation time for wakelength={wakelength} m: tmax={tmax:.3e} s"
            )
            print(
                f"    * Total number of timesteps for wakelength={wakelength} m: Nt={int(tmax / self.dt)}"
            )

        if use_conformal and self.scheme == "yee":  # stable conformal time step
            conformal.apply_conformal_timestep(self, dt_given=dt is not None)
            if verbose > 1:
                print(f"    * Conformal timestep: dt={self.dt:.3e} s")

        # Pre-computing
        if verbose:
            print("Pre-computing...")
        self.iDeps = _dia_view(self.ieps.toarray(), self.dtype)
        self.iDmu = _dia_view(self.imu.toarray(), self.dtype)
        self.Dsigma = _dia_view(self.sigma.toarray(), self.dtype)

        if self.activate_cpml:
            self._initialize_CPML_matrices()  # Calculate diagonal matrices for CPML update equations
        else:
            dl_h = self.iDa.data[0] * self.iDmu.data[0] if self.iDa.format == "dia" else None
            dl_e = self.iDeps.data[0] * self.itDa.data[0] if self.itDa.format == "dia" else None
            Ct = self.C.conj().transpose()  # dual curl = C^H (conjugates Bloch phases)
            if use_gpu and imported_cupyx and self.scheme == "yee":
                self.ieps.to_gpu()
                self.sigma.to_gpu()
                self.imu.to_gpu()
                if dl_h is not None:
                    self.tDsiDmuiDaC = _scale_csr_lr_gpu(
                        self.C, dl_h, self.Ds.data[0], self.dtype, cp, gpu_sparse_mat
                    )
                else:
                    self.tDsiDmuiDaC = gpu_sparse_mat(self.iDa * self.iDmu * self.C * self.Ds)
                if dl_e is not None:
                    self.itDaiDepsDstC = _scale_csr_lr_gpu(
                        Ct, dl_e, self.tDs.data[0], self.dtype, cp, gpu_sparse_mat
                    )
                else:
                    self.itDaiDepsDstC = gpu_sparse_mat(self.iDeps * self.itDa * Ct * self.tDs)
            else:
                if dl_h is not None:
                    self.tDsiDmuiDaC = _scale_csr_lr(self.C, dl_h, self.Ds.data[0], self.dtype)
                else:
                    self.tDsiDmuiDaC = self.iDa * self.iDmu * self.C * self.Ds
                if dl_e is not None:
                    self.itDaiDepsDstC = _scale_csr_lr(Ct, dl_e, self.tDs.data[0], self.dtype)
                else:
                    self.itDaiDepsDstC = self.iDeps * self.itDa * Ct * self.tDs
            del dl_h, dl_e, Ct

        if self.source_type.lower() == "tfsf":
            self.E_trans = Field(
                self.Nx,
                self.Ny,
                self.Nz,
                dtype=self.dtype,
                use_gpu=self.use_gpu,
                coordinates=self.grid.primal_coords,
            )
            self.H_trans = Field(
                self.Nx,
                self.Ny,
                self.Nz,
                dtype=self.dtype,
                use_gpu=self.use_gpu,
                coordinates=self.grid.dual_coords,
            )
            self.injection_done = True
        self.tdx = self.tL[:, 0, 0, "x"]
        self.tdy = self.tL[0, :, 0, "y"]
        self.tdz = self.tL[0, 0, :, "z"]

        if self.scheme == "tete":
            self._setup_tete(dt_given=dt is not None)

        if imported_mkl and not self.use_gpu and self.scheme == "yee":  # MKL (CPU)
            if verbose:
                print("Using MKL backend for time-stepping...")
            if self.activate_cpml:
                self._move_CPML_to_mkl()
                self.one_step = self._one_step_cpml_mkl
            else:
                self.tDsiDmuiDaC = mkl_sparse_mat(self.tDsiDmuiDaC)
                self.itDaiDepsDstC = mkl_sparse_mat(self.itDaiDepsDstC)
                self.one_step = (
                    self._mpi_one_step_mkl if self.use_mpi else self._one_step_mkl
                )
            if self.source_type == "tfsf":
                self._move_tfsf_to_mkl()

        # Move to GPU
        if use_gpu:
            if verbose:
                print("Moving to GPU...")
            if imported_cupyx:
                self.ieps.to_gpu()
                self.sigma.to_gpu()
                # Used by magnetic currents every step: avoid host-to-device copies
                self.imu.to_gpu()
                if self.activate_cpml:
                    self._move_CPML_to_gpu()
                elif self.scheme == "yee" and not isinstance(
                    self.tDsiDmuiDaC, gpu_sparse_mat
                ):
                    self.tDsiDmuiDaC = gpu_sparse_mat(self.tDsiDmuiDaC)
                    self.itDaiDepsDstC = gpu_sparse_mat(self.itDaiDepsDstC)
                if self.source_type == "tfsf":
                    self._move_tfsf_to_gpu()
            else:
                raise ImportError(
                    "[!] cupyx could not be imported, please check CUDA installation"
                )

        self.fused = False
        self._fused_step = None
        if fused and self.scheme == "tete":
            raise NotImplementedError(
                "fused=True supports scheme='yee' only: the TE/TM step has its "
                "own sub-update order (wakis.tete); use fused=False."
            )
        if fused:
            self._install_fused()

        if self.tensor_operator is not None:  # conformal='tensor'
            self.tensor_operator.install(self)

        if self.activate_abc:
            self._initialize_abc()
            self._one_step_backend = self.one_step
            self.one_step = self._one_step_with_abc

        if self.use_stl:  # ADE for solids with a DispersiveMaterial, GainMaterial, NonlinearMaterial or TimeVaryingMaterial
            self._apply_stl_dispersive()
            self._apply_stl_gain()
            self._apply_stl_nonlinear()
            self._apply_stl_time_varying()
            if self.tensor_operator is not None:  # no couplings to ADE edges
                self.tensor_operator.install(self)

        if self.scheme == "tete":
            tete.check_supported_late(self)
            if self.activate_abc:  # pragma: no cover - rejected earlier
                raise NotImplementedError("scheme='tete' does not support ABC.")
            self.one_step = self._one_step_tete

        if any(bc.lower() == "periodic" for bc in self.bc_low):
            self._one_step_periodic = self.one_step
            self.one_step = self._one_step_with_periodic

        if verbose:
            print(f"Total solver initialization time: {time.time() - t0} s")

        self.solverInitializationTime = time.time() - t0
        self.update_logger(["solverInitializationTime"])
        self.step_registry.seal()

    def _install_fused(self):
        """Replace the CuPy step by `wakis.gpu_fused.FusedStep` when possible."""
        from .gpu_fused import FusedStep, eligible

        base = self.one_step in (self._one_step, self._one_step_cpml)
        if not (eligible(self) and base):
            if self.verbose:
                print(
                    "[!] fused=True needs use_gpu=True without MPI and float64 or "
                    "complex128 fields; using the standard step."
                )
            return
        self._fused_step = FusedStep(self)
        self.one_step = self._fused_step
        self.fused = True

    def _move_CPML_to_mkl(self):
        self.dxy = mkl_sparse_mat(self.dxy)
        self.dxz = mkl_sparse_mat(self.dxz)
        self.dyz = mkl_sparse_mat(self.dyz)
        self.dyx = mkl_sparse_mat(self.dyx)
        self.dzx = mkl_sparse_mat(self.dzx)
        self.dzy = mkl_sparse_mat(self.dzy)
        self.dtxy = mkl_sparse_mat(self.dtxy)
        self.dtxz = mkl_sparse_mat(self.dtxz)
        self.dtyz = mkl_sparse_mat(self.dtyz)
        self.dtyx = mkl_sparse_mat(self.dtyx)
        self.dtzx = mkl_sparse_mat(self.dtzx)
        self.dtzy = mkl_sparse_mat(self.dtzy)

    def _move_CPML_to_gpu(self):
        self.imu.to_gpu()
        self.dxy = gpu_sparse_mat(self.dxy)
        self.dxz = gpu_sparse_mat(self.dxz)
        self.dyz = gpu_sparse_mat(self.dyz)
        self.dyx = gpu_sparse_mat(self.dyx)
        self.dzx = gpu_sparse_mat(self.dzx)
        self.dzy = gpu_sparse_mat(self.dzy)
        self.dtxy = gpu_sparse_mat(self.dtxy)
        self.dtxz = gpu_sparse_mat(self.dtxz)
        self.dtyz = gpu_sparse_mat(self.dtyz)
        self.dtyx = gpu_sparse_mat(self.dtyx)
        self.dtzx = gpu_sparse_mat(self.dtzx)
        self.dtzy = gpu_sparse_mat(self.dtzy)

        # Move only the CPML convolutional terms to GPU that are used
        if self.bc_low[0].lower() == "cpml":
            self.psiHa_z_low = cp.asarray(self.psiHa_z_low)
            self.psiHb_y_low = cp.asarray(self.psiHb_y_low)
            self.psiEa_z_low = cp.asarray(self.psiEa_z_low)
            self.psiEb_y_low = cp.asarray(self.psiEb_y_low)
            self.pml_b_E_x_low = cp.asarray(self.pml_b_E_x_low)
            self.pml_b_H_x_low = cp.asarray(self.pml_b_H_x_low)
            self.pml_c_E_x_low = cp.asarray(self.pml_c_E_x_low)
            self.pml_c_H_x_low = cp.asarray(self.pml_c_H_x_low)
            self.idx_x_low = cp.asarray(self.idx_x_low)
        if self.bc_low[1].lower() == "cpml":
            self.psiHa_x_low = cp.asarray(self.psiHa_x_low)
            self.psiHb_z_low = cp.asarray(self.psiHb_z_low)
            self.psiEa_x_low = cp.asarray(self.psiEa_x_low)
            self.psiEb_z_low = cp.asarray(self.psiEb_z_low)
            self.pml_b_E_y_low = cp.asarray(self.pml_b_E_y_low)
            self.pml_b_H_y_low = cp.asarray(self.pml_b_H_y_low)
            self.pml_c_E_y_low = cp.asarray(self.pml_c_E_y_low)
            self.pml_c_H_y_low = cp.asarray(self.pml_c_H_y_low)
            self.idx_y_low = cp.asarray(self.idx_y_low)
        if self.bc_low[2].lower() == "cpml":
            self.psiHa_y_low = cp.asarray(self.psiHa_y_low)
            self.psiHb_x_low = cp.asarray(self.psiHb_x_low)
            self.psiEa_y_low = cp.asarray(self.psiEa_y_low)
            self.psiEb_x_low = cp.asarray(self.psiEb_x_low)
            self.pml_b_E_z_low = cp.asarray(self.pml_b_E_z_low)
            self.pml_b_H_z_low = cp.asarray(self.pml_b_H_z_low)
            self.pml_c_E_z_low = cp.asarray(self.pml_c_E_z_low)
            self.pml_c_H_z_low = cp.asarray(self.pml_c_H_z_low)
            self.idx_z_low = cp.asarray(self.idx_z_low)
        if self.bc_high[0].lower() == "cpml":
            self.psiHa_z_high = cp.asarray(self.psiHa_z_high)
            self.psiHb_y_high = cp.asarray(self.psiHb_y_high)
            self.psiEa_z_high = cp.asarray(self.psiEa_z_high)
            self.psiEb_y_high = cp.asarray(self.psiEb_y_high)
            self.pml_b_E_x_high = cp.asarray(self.pml_b_E_x_high)
            self.pml_b_H_x_high = cp.asarray(self.pml_b_H_x_high)
            self.pml_c_E_x_high = cp.asarray(self.pml_c_E_x_high)
            self.pml_c_H_x_high = cp.asarray(self.pml_c_H_x_high)
            self.idx_x_high = cp.asarray(self.idx_x_high)
            self.idx_H_x_high = cp.asarray(self.idx_H_x_high)
        if self.bc_high[1].lower() == "cpml":
            self.psiHa_x_high = cp.asarray(self.psiHa_x_high)
            self.psiHb_z_high = cp.asarray(self.psiHb_z_high)
            self.psiEa_x_high = cp.asarray(self.psiEa_x_high)
            self.psiEb_z_high = cp.asarray(self.psiEb_z_high)
            self.pml_b_E_y_high = cp.asarray(self.pml_b_E_y_high)
            self.pml_b_H_y_high = cp.asarray(self.pml_b_H_y_high)
            self.pml_c_E_y_high = cp.asarray(self.pml_c_E_y_high)
            self.pml_c_H_y_high = cp.asarray(self.pml_c_H_y_high)
            self.idx_y_high = cp.asarray(self.idx_y_high)
            self.idx_H_y_high = cp.asarray(self.idx_H_y_high)
        if self.bc_high[2].lower() == "cpml":
            self.psiHa_y_high = cp.asarray(self.psiHa_y_high)
            self.psiHb_x_high = cp.asarray(self.psiHb_x_high)
            self.psiEa_y_high = cp.asarray(self.psiEa_y_high)
            self.psiEb_x_high = cp.asarray(self.psiEb_x_high)
            self.pml_b_E_z_high = cp.asarray(self.pml_b_E_z_high)
            self.pml_b_H_z_high = cp.asarray(self.pml_b_H_z_high)
            self.pml_c_E_z_high = cp.asarray(self.pml_c_E_z_high)
            self.pml_c_H_z_high = cp.asarray(self.pml_c_H_z_high)
            self.idx_z_high = cp.asarray(self.idx_z_high)
            self.idx_H_z_high = cp.asarray(self.idx_H_z_high)

    def _move_tfsf_to_mkl(self):
        self.tf_dxz = mkl_sparse_mat(self.tf_dxz)
        self.tf_dyz = mkl_sparse_mat(self.tf_dyz)
        self.tf_dtxz = mkl_sparse_mat(self.tf_dtxz)
        self.tf_dtyz = mkl_sparse_mat(self.tf_dtyz)

    def _move_tfsf_to_gpu(self):
        if not self.activate_cpml:
            self.imu.to_gpu()
        self.tf_dxz = gpu_sparse_mat(self.tf_dxz)
        self.tf_dyz = gpu_sparse_mat(self.tf_dyz)
        self.tf_dtxz = gpu_sparse_mat(self.tf_dtxz)
        self.tf_dtyz = gpu_sparse_mat(self.tf_dtyz)

    def update_tensors(self, tensor="all"):
        """
        Update tensor matrices after material Field changes and precompute
        combined operators used for time-stepping.

        When ``ieps``, ``imu`` or ``sigma`` are modified this routine
        reconstructs the corresponding sparse diagonal matrices and the
        composite operator products used in the update equations. Use the
        ``tensor`` argument to restrict work to a single tensor for efficiency.

        Parameters
        ----------
        tensor : {'ieps','imu','sigma','all'}, optional
            Which tensor to update. Default is 'all' which recomputes every
            tensor and refreshes the precomputed time-stepping matrices.
        """
        if self.verbose:
            print(f'Re-computing tensor "{tensor}"...')

        if tensor == "ieps":
            self.iDeps = _dia_view(self.ieps.toarray(), self.dtype)
        elif tensor == "imu":
            self.iDmu = _dia_view(self.imu.toarray(), self.dtype)
        elif tensor == "sigma":
            self.Dsigma = _dia_view(self.sigma.toarray(), self.dtype)
        elif tensor == "all":
            self.iDeps = _dia_view(self.ieps.toarray(), self.dtype)
            self.iDmu = _dia_view(self.imu.toarray(), self.dtype)
            self.Dsigma = _dia_view(self.sigma.toarray(), self.dtype)

        if self.verbose:
            print("Re-Pre-computing ...")
        # Same assembly as __init__: the CSR layout (zeros dropped, index order) fixes the
        # summation order of the sparse matvec, so both paths must agree to stay bit-identical
        # (on the GPU, __init__ scales the curl on the device with _scale_csr_lr_gpu).
        on_gpu = (
            self.use_gpu
            and imported_cupyx
            and self.scheme == "yee"
            and not self.activate_cpml
        )
        scale_lr = (
            (lambda M, dl, dr, dt: _scale_csr_lr_gpu(M, dl, dr, dt, cp, gpu_sparse_mat))
            if on_gpu
            else _scale_csr_lr
        )
        if self.iDa.format == "dia" and self.iDmu.format == "dia":
            self.tDsiDmuiDaC = scale_lr(
                self.C, self.iDa.data[0] * self.iDmu.data[0], self.Ds.data[0], self.dtype
            )
        else:
            self.tDsiDmuiDaC = self.iDa * self.iDmu * self.C * self.Ds
        if self.iDeps.format == "dia" and self.itDa.format == "dia":
            self.itDaiDepsDstC = scale_lr(
                self.C.conj().transpose(),
                self.iDeps.data[0] * self.itDa.data[0],
                self.tDs.data[0],
                self.dtype,
            )
        else:
            self.itDaiDepsDstC = (
                self.iDeps * self.itDa * self.C.conj().transpose() * self.tDs
            )
        if self.scheme == "tete":
            if self.activate_cpml:
                raise NotImplementedError(
                    "update_tensors with scheme='tete' and CPML is not supported."
                )
            tete.install(self, tete.build_operators(self))
            self.tDsiDmuiDaC = self.itDaiDepsDstC = None
        elif imported_mkl and not self.use_gpu and not self.activate_cpml:
            self.tDsiDmuiDaC = mkl_sparse_mat(self.tDsiDmuiDaC)
            self.itDaiDepsDstC = mkl_sparse_mat(self.itDaiDepsDstC)
        elif on_gpu:
            if not isinstance(self.tDsiDmuiDaC, gpu_sparse_mat):
                self.tDsiDmuiDaC = gpu_sparse_mat(self.tDsiDmuiDaC)
            if not isinstance(self.itDaiDepsDstC, gpu_sparse_mat):
                self.itDaiDepsDstC = gpu_sparse_mat(self.itDaiDepsDstC)
        self.step_0 = False

    def _apply_stl_materials(self):
        """Assign material coefficients from primal and dual staggered masks.

        Solid order determines overlap precedence: later solids overwrite
        earlier ones. Unoccupied and inactive terminal entries retain the
        background coefficients. Primal masks locate ieps/sigma; dual masks
        locate imu. TF/SF-specific PEC constraints are applied separately during
        boundary initialization.

        Raises
        ------
        ValueError
            If a solid lacks a packed primal or dual mask (for example, an old grid
            restored from a scalar-mask HDF5 file).
        """
        self.stl_solids = self.grid.stl_solids
        self.stl_materials = self.grid.stl_materials
        self.stl_colors = self.grid.stl_colors

        for key in self.stl_solids:
            if key not in self.grid.primal_masks or key not in self.grid.dual_masks:
                raise ValueError(
                    f"Solid '{key}' has no material mask. "
                    "Recreate the grid using legacy or voxelize_rectilinear."
                )
            mask = self.grid.primal_masks[key].array
            eps = self.stl_materials[key][0] * eps_0
            mu = self.stl_materials[key][1] * mu_0
            sigma = self.stl_materials[key][2]
            if sigma > 0.0:
                if self.verbose and sigma > 10 * eps / eps_0:
                    print(
                        f"[!] High conductivity in solid '{key}' may reduce the "
                        "simulation timestep."
                    )
                self.use_conductivity = True

            # Direct assignment avoids inf*0 for PEC and preserves background values
            self.imu.array[self.grid.dual_masks[key].array] = 1.0 / mu
            self.ieps.array[mask] = 1.0 / eps
            self.sigma.array[mask] = sigma

    def _setup_tete(self, dt_given):
        """
        Build the TE/TM operators (`wakis.tete`) and certify the time step.

        The step is certified by Gershgorin bounds of the three TE/TM
        sub-operators (`tete.gershgorin_limits`), which are tight on uniform
        staircase grids (eq. 25 of Dohlus & Zagorodnov) and for the
        longitudinal operator on conformal grids. On conformal grids the
        small cut faces are first stabilized by scaling the e_z (and, if
        needed, h_z) masses (`tete.stabilize_transverse`). A dt above the
        bound raises ValueError (an unstable run is never useful).
        """
        ops = tete.build_operators(self)
        conformal = bool(getattr(self.grid, "conformal", False)) or bool(
            getattr(self.grid, "sheets", None)
        )
        self.tete_stabilization = {}
        if conformal:
            self.tete_stabilization = tete.stabilize_transverse(
                self, ops, self.dt, which=("ez",)
            )
            if tete.gershgorin_limits(ops)["te"] < self.dt:
                self.tete_stabilization.update(
                    tete.stabilize_transverse(self, ops, self.dt, which=("hz",))
                )
            if self.verbose > 1:
                print(f"    * TE/TM transverse stabilization: {self.tete_stabilization}")
        limits = tete.gershgorin_limits(ops)
        tete.install(self, ops)
        if not self.activate_cpml:  # free the Yee operators (blocks replace them)
            self.tDsiDmuiDaC = self.itDaiDepsDstC = None
        dt_max = min(limits.values())
        self.tete_dt_limits = limits
        magic = tete.magic_dt(self) if self.verbose else self.dt
        if not dt_given and self.verbose and abs(self.dt - magic) > 1e-12 * magic:
            print(
                f"[!] scheme='tete': dt={self.dt:.6e} s differs from the magic step "
                f"dz/c={magic:.6e} s (conductivity time constant); z dispersion "
                "is then not zero."
            )
        if self.verbose > 1:
            print(f"    * TE/TM stability limits (Gershgorin) [s]: {limits}")
        # 1e-9: the longitudinal bound equals dz/c up to round-off
        if self.dt > dt_max * (1 + 1e-9):
            raise ValueError(
                f"scheme='tete': dt={self.dt:.6e} s exceeds the stable limit "
                f"{dt_max:.6e} s ({limits}). The magic step dz/c needs "
                "dz <= (dx^-2 + dy^-2)^-1/2; pass a smaller dt explicitly to run "
                "(with dispersion along z)."
            )
        self.update_logger(["scheme"])

    def _one_step_tete(self):
        """One explicit TE/TM step (`wakis.tete.one_step`)."""
        tete.one_step(self)

    def _one_step_with_abc(self):
        """Wrap the selected backend timestep with the longitudinal Mur ABC."""
        self._capture_abc()
        self._one_step_backend()
        self._apply_abc()

    def _add_magnetic_current(self):
        """
        Add the impressed magnetic current to the H update.

        Faraday's law with magnetic current density M [V/m^2] reads
        mu dH/dt = -curl E - M. M is sampled at time n*dt, the centre of the
        leapfrog H update from (n-1/2)*dt to (n+1/2)*dt. The term is skipped
        when no magnetic source has allocated `self.M`.
        """
        if self.M is None:
            return
        imu = self.M.xp.asarray(self.imu.toarray())
        self.H.fromarray(self.H.toarray() - self.dt * imu * self.M.toarray())

    def _update_H(self):
        """
        H -= dt A E with A = ``tDsiDmuiDaC``, in place.

        dt scales the curl vector rather than the matrix (``dt * A`` would
        copy A every step); on the GPU the update is one fused kernel.
        """
        curl = self.tDsiDmuiDaC * self.E.toarray()
        if self._conformal_halo is not None:
            curl += self._conformal_halo.curl(self, self.E.toarray())
        if self.use_gpu:
            _gpu_kernels()[0](curl, self.dt, self.H.array)
        else:
            curl *= self.dt
            self.H.array -= curl

    def _update_E(self):
        """
        E += dt (B H - ieps J) with B = ``itDaiDepsDstC``, in place.

        Same arithmetic as ``E + dt * (B H - ieps J)`` without full-size
        temporaries; on the GPU the update is one fused kernel.
        """
        curl = self.itDaiDepsDstC * self.H.toarray()
        if self.use_gpu:
            _gpu_kernels()[1](
                curl, self.ieps.toarray(), self.J.toarray(), self.dt, self.E.array
            )
            return
        ieps_arr = self.ieps.toarray()
        J_arr = self.J.toarray()
        step = 262144
        for s0 in range(0, curl.size, step):
            s1 = min(s0 + step, curl.size)
            curl[s0:s1] -= ieps_arr[s0:s1] * J_arr[s0:s1]
        curl *= self.dt
        self.E.array += curl

    @staticmethod
    def _hook_takes_solver(fn) -> bool:
        """Return True if ``fn`` accepts a positional ``solver`` argument."""
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return True
        for param in sig.parameters.values():
            if param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            ):
                return True
        return False

    @property
    def mid_step(self):
        """Optional single mid-step callback executed between the H and E updates."""
        return self._mid_step_fn

    @mid_step.setter
    def mid_step(self, fn):
        self._mid_step_fn = fn
        self._mid_step_takes_arg = (
            self._hook_takes_solver(fn) if fn is not None else False
        )

    def register_mid_step(self, fn):
        """Register a callback ``fn(solver)`` or ``fn()`` executed between the H and E updates."""
        if fn not in self._mid_step_hooks:
            self._mid_step_hooks.append(fn)
            self._mid_step_hook_takes_arg.append(self._hook_takes_solver(fn))

    def _capture_mid_step_H(self):
        """Capture ``H^{n-1/2}`` into a preallocated buffer prior to the H update when a particle solver is attached."""
        ps = getattr(self, "_particle_solver", None)
        if ps is not None:
            # dt re-check BEFORE the H update: raising later would leave H at n+1/2 and E at n
            if float(self.dt) != ps._attached_dt:
                ps._check_cfl_dt(float(self.dt))
            H_arr = self.H.toarray()
            if self._H_before_update is None or self._H_before_update.shape != H_arr.shape:
                self._H_before_update = H_arr.copy()
            else:
                self.H.xp.copyto(self._H_before_update, H_arr)

    def _run_mid_step(self):
        """Invoke registered ``mid_step`` hooks between the H and E updates."""
        if self._mid_step_fn is not None:
            if self._mid_step_takes_arg:
                self._mid_step_fn(self)
            else:
                self._mid_step_fn()
        if self._mid_step_hooks:
            for fn, takes_arg in zip(
                self._mid_step_hooks, self._mid_step_hook_takes_arg
            ):
                if takes_arg:
                    fn(self)
                else:
                    fn()

    def _one_step_with_periodic(self):
        """Advance independent periodic samples, then fill boundary copies."""
        self._one_step_periodic()
        ex = self.E.to_matrix("x")
        ey = self.E.to_matrix("y")
        ez = self.E.to_matrix("z")
        hx = self.H.to_matrix("x")
        hy = self.H.to_matrix("y")
        hz = self.H.to_matrix("z")

        if self.bc_low[0].lower() == "periodic":
            phase = self.bloch_phase[0]
            ex[-1, :, :] = 0
            ey[-1, :, :] = phase * ey[0, :, :]
            ez[-1, :, :] = phase * ez[0, :, :]
            hx[-1, :, :] = phase * hx[0, :, :]
            hy[-1, :, :] = 0
            hz[-1, :, :] = 0

        if self.bc_low[1].lower() == "periodic":
            phase = self.bloch_phase[1]
            ex[:, -1, :] = phase * ex[:, 0, :]
            ey[:, -1, :] = 0
            ez[:, -1, :] = phase * ez[:, 0, :]
            hx[:, -1, :] = 0
            hy[:, -1, :] = phase * hy[:, 0, :]
            hz[:, -1, :] = 0

        if self.bc_low[2].lower() == "periodic":
            phase = self.bloch_phase[2]
            ex[:, :, -1] = phase * ex[:, :, 0]
            ey[:, :, -1] = phase * ey[:, :, 0]
            ez[:, :, -1] = 0
            hx[:, :, -1] = 0
            hy[:, :, -1] = 0
            hz[:, :, -1] = phase * hz[:, :, 0]

    def _one_step(self):
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())

        self._capture_mid_step_H()
        H_n = self._capture_dispersive_H()
        self._update_H()
        self._add_magnetic_current()

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.H.field_x -= (
                    self.dt * self.imu.field_x * self.tf_dxz * self.E_trans.field_y
                )
                self.H.field_y -= (
                    self.dt * self.imu.field_y * -self.tf_dyz * self.E_trans.field_x
                )
        self._update_dispersive_H(H_n)

        # include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + dJ)
            self.J_old = Jtemp

        self._run_mid_step()

        E_n = self._capture_gain_E()
        self._update_E()

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.E.field_x += (
                    self.dt * self.ieps.field_x * -self.tf_dtxz * self.H_trans.field_y
                )
                self.E.field_y += (
                    self.dt * self.ieps.field_y * self.tf_dtyz * self.H_trans.field_x
                )
        self._update_gain_E(E_n)

    def _one_step_cpml(self):
        # Including the convolutional terms for the CPML update equations
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())
            if self.verbose > 1:
                print("Starting time-stepping with CPML...")

        # Compute the curl of E fields
        dxyEz = self.dxy * self.E.field_z
        dxzEy = self.dxz * self.E.field_y
        dyxEz = self.dyx * self.E.field_z
        dyzEx = self.dyz * self.E.field_x
        dzxEy = self.dzx * self.E.field_y
        dzyEx = self.dzy * self.E.field_x

        # Manipulate the curl of E for Total-Field/Scattered-Field injection if applicable
        if self.source_type == "tfsf":
            if not self.injection_done:
                dxzEy -= self.tf_dxz * self.E_trans.field_y
                dyzEx -= self.tf_dyz * self.E_trans.field_x

        # Update the CPML convolutional terms for the magnetic field components
        if self.bc_low[0].lower() == "cpml":
            self.psiHa_z_low = (
                self.pml_b_H_x_low * self.psiHa_z_low
                + self.pml_c_H_x_low * dzxEy[self.idx_x_low]
            )
            self.psiHb_y_low = (
                self.pml_b_H_x_low * self.psiHb_y_low
                + self.pml_c_H_x_low * dyxEz[self.idx_x_low]
            )
        if self.bc_low[1].lower() == "cpml":
            self.psiHa_x_low = (
                self.pml_b_H_y_low * self.psiHa_x_low
                + self.pml_c_H_y_low * dxyEz[self.idx_y_low]
            )
            self.psiHb_z_low = (
                self.pml_b_H_y_low * self.psiHb_z_low
                + self.pml_c_H_y_low * dzyEx[self.idx_y_low]
            )
        if self.bc_low[2].lower() == "cpml":
            self.psiHa_y_low = (
                self.pml_b_H_z_low * self.psiHa_y_low
                + self.pml_c_H_z_low * dyzEx[self.idx_z_low]
            )
            self.psiHb_x_low = (
                self.pml_b_H_z_low * self.psiHb_x_low
                + self.pml_c_H_z_low * dxzEy[self.idx_z_low]
            )
        if self.bc_high[0].lower() == "cpml":
            self.psiHa_z_high = (
                self.pml_b_H_x_high * self.psiHa_z_high
                + self.pml_c_H_x_high * dzxEy[self.idx_H_x_high]
            )
            self.psiHb_y_high = (
                self.pml_b_H_x_high * self.psiHb_y_high
                + self.pml_c_H_x_high * dyxEz[self.idx_H_x_high]
            )
        if self.bc_high[1].lower() == "cpml":
            self.psiHa_x_high = (
                self.pml_b_H_y_high * self.psiHa_x_high
                + self.pml_c_H_y_high * dxyEz[self.idx_H_y_high]
            )
            self.psiHb_z_high = (
                self.pml_b_H_y_high * self.psiHb_z_high
                + self.pml_c_H_y_high * dzyEx[self.idx_H_y_high]
            )
        if self.bc_high[2].lower() == "cpml":
            self.psiHa_y_high = (
                self.pml_b_H_z_high * self.psiHa_y_high
                + self.pml_c_H_z_high * dyzEx[self.idx_H_z_high]
            )
            self.psiHb_x_high = (
                self.pml_b_H_z_high * self.psiHb_x_high
                + self.pml_c_H_z_high * dxzEy[self.idx_H_z_high]
            )

        # Update the magnetic field components using the curl of E
        self._capture_mid_step_H()
        H_n = self._capture_dispersive_H()
        self.H.field_x -= self.dt * self.imu.field_x * (dxyEz - dxzEy)
        self.H.field_y -= self.dt * self.imu.field_y * (dyzEx - dyxEz)
        self.H.field_z -= self.dt * self.imu.field_z * (dzxEy - dzyEx)

        # Add the CPML convolutional terms to the magnetic field components at the boundaries
        if self.bc_low[0].lower() == "cpml":
            self.H.field_y[self.idx_x_low] -= (
                self.dt * self.imu.field_y[self.idx_x_low] * -self.psiHb_y_low
            )
            self.H.field_z[self.idx_x_low] -= (
                self.dt * self.imu.field_z[self.idx_x_low] * self.psiHa_z_low
            )
        if self.bc_low[1].lower() == "cpml":
            self.H.field_x[self.idx_y_low] -= (
                self.dt * self.imu.field_x[self.idx_y_low] * self.psiHa_x_low
            )
            self.H.field_z[self.idx_y_low] -= (
                self.dt * self.imu.field_z[self.idx_y_low] * -self.psiHb_z_low
            )
        if self.bc_low[2].lower() == "cpml":
            self.H.field_x[self.idx_z_low] -= (
                self.dt * self.imu.field_x[self.idx_z_low] * -self.psiHb_x_low
            )
            self.H.field_y[self.idx_z_low] -= (
                self.dt * self.imu.field_y[self.idx_z_low] * self.psiHa_y_low
            )
        if self.bc_high[0].lower() == "cpml":
            self.H.field_y[self.idx_H_x_high] -= (
                self.dt * self.imu.field_y[self.idx_H_x_high] * -self.psiHb_y_high
            )
            self.H.field_z[self.idx_H_x_high] -= (
                self.dt * self.imu.field_z[self.idx_H_x_high] * self.psiHa_z_high
            )
        if self.bc_high[1].lower() == "cpml":
            self.H.field_x[self.idx_H_y_high] -= (
                self.dt * self.imu.field_x[self.idx_H_y_high] * self.psiHa_x_high
            )
            self.H.field_z[self.idx_H_y_high] -= (
                self.dt * self.imu.field_z[self.idx_H_y_high] * -self.psiHb_z_high
            )
        if self.bc_high[2].lower() == "cpml":
            self.H.field_x[self.idx_H_z_high] -= (
                self.dt * self.imu.field_x[self.idx_H_z_high] * -self.psiHb_x_high
            )
            self.H.field_y[self.idx_H_z_high] -= (
                self.dt * self.imu.field_y[self.idx_H_z_high] * self.psiHa_y_high
            )

        if self._conformal_halo is not None:  # MPI conformal: remote faces
            self.H.fromarray(
                self.H.toarray()
                - self.dt * self._conformal_halo.curl(self, self.E.toarray())
            )

        self._add_magnetic_current()
        self._update_dispersive_H(H_n)

        if self.use_mpi:
            self._mpi_communicate(self.H)

        # Include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + dJ)
            self.J_old = Jtemp

        # Exchange J on every rank, as `_mpi_one_step` does: interior ranks
        # without CPML faces step with it, and the exchanges must match.
        if self.use_mpi:
            self._mpi_communicate(self.J)

        self._run_mid_step()

        # Compute the curl of H fields
        dtxyHz = self.dtxy * self.H.field_z
        dtxzHy = self.dtxz * self.H.field_y
        dtyxHz = self.dtyx * self.H.field_z
        dtyzHx = self.dtyz * self.H.field_x
        dtzxHy = self.dtzx * self.H.field_y
        dtzyHx = self.dtzy * self.H.field_x

        # Manipulate the curl of H for Total-Field/Scattered-Field injection if applicable
        if self.source_type == "tfsf":
            if not self.injection_done:
                dtxzHy += self.tf_dtxz * self.H_trans.field_y
                dtyzHx += self.tf_dtyz * self.H_trans.field_x

        # Update the CPML convolutional terms for the electric field components
        if self.bc_low[0].lower() == "cpml":
            self.psiEa_z_low = (
                self.pml_b_E_x_low * self.psiEa_z_low
                + self.pml_c_E_x_low * dtzxHy[self.idx_x_low]
            )
            self.psiEb_y_low = (
                self.pml_b_E_x_low * self.psiEb_y_low
                + self.pml_c_E_x_low * dtyxHz[self.idx_x_low]
            )
        if self.bc_low[1].lower() == "cpml":
            self.psiEa_x_low = (
                self.pml_b_E_y_low * self.psiEa_x_low
                + self.pml_c_E_y_low * dtxyHz[self.idx_y_low]
            )
            self.psiEb_z_low = (
                self.pml_b_E_y_low * self.psiEb_z_low
                + self.pml_c_E_y_low * dtzyHx[self.idx_y_low]
            )
        if self.bc_low[2].lower() == "cpml":
            self.psiEa_y_low = (
                self.pml_b_E_z_low * self.psiEa_y_low
                + self.pml_c_E_z_low * dtyzHx[self.idx_z_low]
            )
            self.psiEb_x_low = (
                self.pml_b_E_z_low * self.psiEb_x_low
                + self.pml_c_E_z_low * dtxzHy[self.idx_z_low]
            )
        if self.bc_high[0].lower() == "cpml":
            self.psiEa_z_high = (
                self.pml_b_E_x_high * self.psiEa_z_high
                + self.pml_c_E_x_high * dtzxHy[self.idx_x_high]
            )
            self.psiEb_y_high = (
                self.pml_b_E_x_high * self.psiEb_y_high
                + self.pml_c_E_x_high * dtyxHz[self.idx_x_high]
            )
        if self.bc_high[1].lower() == "cpml":
            self.psiEa_x_high = (
                self.pml_b_E_y_high * self.psiEa_x_high
                + self.pml_c_E_y_high * dtxyHz[self.idx_y_high]
            )
            self.psiEb_z_high = (
                self.pml_b_E_y_high * self.psiEb_z_high
                + self.pml_c_E_y_high * dtzyHx[self.idx_y_high]
            )
        if self.bc_high[2].lower() == "cpml":
            self.psiEa_y_high = (
                self.pml_b_E_z_high * self.psiEa_y_high
                + self.pml_c_E_z_high * dtyzHx[self.idx_z_high]
            )
            self.psiEb_x_high = (
                self.pml_b_E_z_high * self.psiEb_x_high
                + self.pml_c_E_z_high * dtxzHy[self.idx_z_high]
            )

        # Update the electric field components using the curl of H and the current density
        E_n = self._capture_gain_E()
        self.E.field_x += (
            self.dt * self.ieps.field_x * (dtxyHz - dtxzHy)
            - self.dt * self.ieps.field_x * self.J.field_x
        )
        self.E.field_y += (
            self.dt * self.ieps.field_y * (dtyzHx - dtyxHz)
            - self.dt * self.ieps.field_y * self.J.field_y
        )
        self.E.field_z += (
            self.dt * self.ieps.field_z * (dtzxHy - dtzyHx)
            - self.dt * self.ieps.field_z * self.J.field_z
        )

        # Add the CPML convolutional terms to the electric field components at the boundaries
        if self.bc_low[0].lower() == "cpml":
            self.E.field_y[self.idx_x_low] += (
                self.dt * self.ieps.field_y[self.idx_x_low] * -self.psiEb_y_low
            )
            self.E.field_z[self.idx_x_low] += (
                self.dt * self.ieps.field_z[self.idx_x_low] * self.psiEa_z_low
            )
        if self.bc_low[1].lower() == "cpml":
            self.E.field_x[self.idx_y_low] += (
                self.dt * self.ieps.field_x[self.idx_y_low] * self.psiEa_x_low
            )
            self.E.field_z[self.idx_y_low] += (
                self.dt * self.ieps.field_z[self.idx_y_low] * -self.psiEb_z_low
            )
        if self.bc_low[2].lower() == "cpml":
            self.E.field_x[self.idx_z_low] += (
                self.dt * self.ieps.field_x[self.idx_z_low] * -self.psiEb_x_low
            )
            self.E.field_y[self.idx_z_low] += (
                self.dt * self.ieps.field_y[self.idx_z_low] * self.psiEa_y_low
            )
        if self.bc_high[0].lower() == "cpml":
            self.E.field_y[self.idx_x_high] += (
                self.dt * self.ieps.field_y[self.idx_x_high] * -self.psiEb_y_high
            )
            self.E.field_z[self.idx_x_high] += (
                self.dt * self.ieps.field_z[self.idx_x_high] * self.psiEa_z_high
            )
        if self.bc_high[1].lower() == "cpml":
            self.E.field_x[self.idx_y_high] += (
                self.dt * self.ieps.field_x[self.idx_y_high] * self.psiEa_x_high
            )
            self.E.field_z[self.idx_y_high] += (
                self.dt * self.ieps.field_z[self.idx_y_high] * -self.psiEb_z_high
            )
        if self.bc_high[2].lower() == "cpml":
            self.E.field_x[self.idx_z_high] += (
                self.dt * self.ieps.field_x[self.idx_z_high] * -self.psiEb_x_high
            )
            self.E.field_y[self.idx_z_high] += (
                self.dt * self.ieps.field_y[self.idx_z_high] * self.psiEa_y_high
            )
        self._update_gain_E(E_n)

        if self.use_mpi:
            self._mpi_communicate(self.E)

    def _one_step_mkl(self):
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())

        self._capture_mid_step_H()
        H_n = self._capture_dispersive_H()
        self.H.fromarray(
            self.H.toarray()
            - self.dt * dot_product_mkl(self.tDsiDmuiDaC, self.E.toarray())
        )
        self._add_magnetic_current()

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.H.field_x -= (
                    self.dt
                    * self.imu.field_x
                    * dot_product_mkl(self.tf_dxz, self.E_trans.field_y)
                )
                self.H.field_y -= (
                    self.dt
                    * self.imu.field_y
                    * -dot_product_mkl(self.tf_dyz, self.E_trans.field_x)
                )
        self._update_dispersive_H(H_n)

        # include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + dJ)
            self.J_old = Jtemp

        self._run_mid_step()

        E_n = self._capture_gain_E()
        self.E.fromarray(
            self.E.toarray()
            + self.dt
            * (
                dot_product_mkl(self.itDaiDepsDstC, self.H.toarray())
                - self.ieps.toarray() * self.J.toarray()
            )
        )

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.E.field_x += (
                    self.dt
                    * self.ieps.field_x
                    * -dot_product_mkl(self.tf_dtxz, self.H_trans.field_y)
                )
                self.E.field_y += (
                    self.dt
                    * self.ieps.field_y
                    * dot_product_mkl(self.tf_dtyz, self.H_trans.field_x)
                )
        self._update_gain_E(E_n)

    def _one_step_cpml_mkl(self):
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())

        # Compute the curl of E fields using MKL dot products
        dxyEz = dot_product_mkl(self.dxy, self.E.field_z)
        dxzEy = dot_product_mkl(self.dxz, self.E.field_y)
        dyxEz = dot_product_mkl(self.dyx, self.E.field_z)
        dyzEx = dot_product_mkl(self.dyz, self.E.field_x)
        dzxEy = dot_product_mkl(self.dzx, self.E.field_y)
        dzyEx = dot_product_mkl(self.dzy, self.E.field_x)

        # Manipulate the curl of E for Total-Field/Scattered-Field injection if applicable
        if self.source_type == "tfsf":
            if not self.injection_done:
                dxzEy -= dot_product_mkl(self.tf_dxz, self.E_trans.field_y)
                dyzEx -= dot_product_mkl(self.tf_dyz, self.E_trans.field_x)

        # Update the CPML convolutional terms for the magnetic field components
        if self.bc_low[0].lower() == "cpml":
            self.psiHa_z_low = (
                self.pml_b_H_x_low * self.psiHa_z_low
                + self.pml_c_H_x_low * dzxEy[self.idx_x_low]
            )
            self.psiHb_y_low = (
                self.pml_b_H_x_low * self.psiHb_y_low
                + self.pml_c_H_x_low * dyxEz[self.idx_x_low]
            )
        if self.bc_low[1].lower() == "cpml":
            self.psiHa_x_low = (
                self.pml_b_H_y_low * self.psiHa_x_low
                + self.pml_c_H_y_low * dxyEz[self.idx_y_low]
            )
            self.psiHb_z_low = (
                self.pml_b_H_y_low * self.psiHb_z_low
                + self.pml_c_H_y_low * dzyEx[self.idx_y_low]
            )
        if self.bc_low[2].lower() == "cpml":
            self.psiHa_y_low = (
                self.pml_b_H_z_low * self.psiHa_y_low
                + self.pml_c_H_z_low * dyzEx[self.idx_z_low]
            )
            self.psiHb_x_low = (
                self.pml_b_H_z_low * self.psiHb_x_low
                + self.pml_c_H_z_low * dxzEy[self.idx_z_low]
            )
        if self.bc_high[0].lower() == "cpml":
            self.psiHa_z_high = (
                self.pml_b_H_x_high * self.psiHa_z_high
                + self.pml_c_H_x_high * dzxEy[self.idx_H_x_high]
            )
            self.psiHb_y_high = (
                self.pml_b_H_x_high * self.psiHb_y_high
                + self.pml_c_H_x_high * dyxEz[self.idx_H_x_high]
            )
        if self.bc_high[1].lower() == "cpml":
            self.psiHa_x_high = (
                self.pml_b_H_y_high * self.psiHa_x_high
                + self.pml_c_H_y_high * dxyEz[self.idx_H_y_high]
            )
            self.psiHb_z_high = (
                self.pml_b_H_y_high * self.psiHb_z_high
                + self.pml_c_H_y_high * dzyEx[self.idx_H_y_high]
            )
        if self.bc_high[2].lower() == "cpml":
            self.psiHa_y_high = (
                self.pml_b_H_z_high * self.psiHa_y_high
                + self.pml_c_H_z_high * dyzEx[self.idx_H_z_high]
            )
            self.psiHb_x_high = (
                self.pml_b_H_z_high * self.psiHb_x_high
                + self.pml_c_H_z_high * dxzEy[self.idx_H_z_high]
            )

        # Update the magnetic field components using the curl of E
        self._capture_mid_step_H()
        H_n = self._capture_dispersive_H()
        self.H.field_x -= self.dt * self.imu.field_x * (dxyEz - dxzEy)
        self.H.field_y -= self.dt * self.imu.field_y * (dyzEx - dyxEz)
        self.H.field_z -= self.dt * self.imu.field_z * (dzxEy - dzyEx)

        # Add the CPML convolutional terms to the magnetic field components at the boundaries
        if self.bc_low[0].lower() == "cpml":
            self.H.field_y[self.idx_x_low] -= (
                self.dt * self.imu.field_y[self.idx_x_low] * -self.psiHb_y_low
            )
            self.H.field_z[self.idx_x_low] -= (
                self.dt * self.imu.field_z[self.idx_x_low] * self.psiHa_z_low
            )
        if self.bc_low[1].lower() == "cpml":
            self.H.field_x[self.idx_y_low] -= (
                self.dt * self.imu.field_x[self.idx_y_low] * self.psiHa_x_low
            )
            self.H.field_z[self.idx_y_low] -= (
                self.dt * self.imu.field_z[self.idx_y_low] * -self.psiHb_z_low
            )
        if self.bc_low[2].lower() == "cpml":
            self.H.field_x[self.idx_z_low] -= (
                self.dt * self.imu.field_x[self.idx_z_low] * -self.psiHb_x_low
            )
            self.H.field_y[self.idx_z_low] -= (
                self.dt * self.imu.field_y[self.idx_z_low] * self.psiHa_y_low
            )
        if self.bc_high[0].lower() == "cpml":
            self.H.field_y[self.idx_H_x_high] -= (
                self.dt * self.imu.field_y[self.idx_H_x_high] * -self.psiHb_y_high
            )
            self.H.field_z[self.idx_H_x_high] -= (
                self.dt * self.imu.field_z[self.idx_H_x_high] * self.psiHa_z_high
            )
        if self.bc_high[1].lower() == "cpml":
            self.H.field_x[self.idx_H_y_high] -= (
                self.dt * self.imu.field_x[self.idx_H_y_high] * self.psiHa_x_high
            )
            self.H.field_z[self.idx_H_y_high] -= (
                self.dt * self.imu.field_z[self.idx_H_y_high] * -self.psiHb_z_high
            )
        if self.bc_high[2].lower() == "cpml":
            self.H.field_x[self.idx_H_z_high] -= (
                self.dt * self.imu.field_x[self.idx_H_z_high] * -self.psiHb_x_high
            )
            self.H.field_y[self.idx_H_z_high] -= (
                self.dt * self.imu.field_y[self.idx_H_z_high] * self.psiHa_y_high
            )

        if self._conformal_halo is not None:  # MPI conformal: remote faces
            self.H.fromarray(
                self.H.toarray()
                - self.dt * self._conformal_halo.curl(self, self.E.toarray())
            )

        self._add_magnetic_current()
        self._update_dispersive_H(H_n)

        if self.use_mpi:
            self._mpi_communicate(self.H)

        # Include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            self.dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + self.dJ)
            self.J_old = Jtemp

        # Exchange J on every rank, as `_mpi_one_step` does: interior ranks
        # without CPML faces step with it, and the exchanges must match.
        if self.use_mpi:
            self._mpi_communicate(self.J)

        self._run_mid_step()

        # Compute the curl of H fields using MKL dot products
        dtxyHz = dot_product_mkl(self.dtxy, self.H.field_z)
        dtxzHy = dot_product_mkl(self.dtxz, self.H.field_y)
        dtyxHz = dot_product_mkl(self.dtyx, self.H.field_z)
        dtyzHx = dot_product_mkl(self.dtyz, self.H.field_x)
        dtzxHy = dot_product_mkl(self.dtzx, self.H.field_y)
        dtzyHx = dot_product_mkl(self.dtzy, self.H.field_x)

        # Manipulate the curl of H for Total-Field/Scattered-Field injection if applicable
        if self.source_type == "tfsf":
            if not self.injection_done:
                dtxzHy += dot_product_mkl(self.tf_dtxz, self.H_trans.field_y)
                dtyzHx += dot_product_mkl(self.tf_dtyz, self.H_trans.field_x)

        # Update the CPML convolutional terms for the electric field components
        if self.bc_low[0].lower() == "cpml":
            self.psiEa_z_low = (
                self.pml_b_E_x_low * self.psiEa_z_low
                + self.pml_c_E_x_low * dtzxHy[self.idx_x_low]
            )
            self.psiEb_y_low = (
                self.pml_b_E_x_low * self.psiEb_y_low
                + self.pml_c_E_x_low * dtyxHz[self.idx_x_low]
            )
        if self.bc_low[1].lower() == "cpml":
            self.psiEa_x_low = (
                self.pml_b_E_y_low * self.psiEa_x_low
                + self.pml_c_E_y_low * dtxyHz[self.idx_y_low]
            )
            self.psiEb_z_low = (
                self.pml_b_E_y_low * self.psiEb_z_low
                + self.pml_c_E_y_low * dtzyHx[self.idx_y_low]
            )
        if self.bc_low[2].lower() == "cpml":
            self.psiEa_y_low = (
                self.pml_b_E_z_low * self.psiEa_y_low
                + self.pml_c_E_z_low * dtyzHx[self.idx_z_low]
            )
            self.psiEb_x_low = (
                self.pml_b_E_z_low * self.psiEb_x_low
                + self.pml_c_E_z_low * dtxzHy[self.idx_z_low]
            )
        if self.bc_high[0].lower() == "cpml":
            self.psiEa_z_high = (
                self.pml_b_E_x_high * self.psiEa_z_high
                + self.pml_c_E_x_high * dtzxHy[self.idx_x_high]
            )
            self.psiEb_y_high = (
                self.pml_b_E_x_high * self.psiEb_y_high
                + self.pml_c_E_x_high * dtyxHz[self.idx_x_high]
            )
        if self.bc_high[1].lower() == "cpml":
            self.psiEa_x_high = (
                self.pml_b_E_y_high * self.psiEa_x_high
                + self.pml_c_E_y_high * dtxyHz[self.idx_y_high]
            )
            self.psiEb_z_high = (
                self.pml_b_E_y_high * self.psiEb_z_high
                + self.pml_c_E_y_high * dtzyHx[self.idx_y_high]
            )
        if self.bc_high[2].lower() == "cpml":
            self.psiEa_y_high = (
                self.pml_b_E_z_high * self.psiEa_y_high
                + self.pml_c_E_z_high * dtyzHx[self.idx_z_high]
            )
            self.psiEb_x_high = (
                self.pml_b_E_z_high * self.psiEb_x_high
                + self.pml_c_E_z_high * dtxzHy[self.idx_z_high]
            )

        # Update the electric field components using the curl of H and the current density
        E_n = self._capture_gain_E()
        self.E.field_x += (
            self.dt * self.ieps.field_x * (dtxyHz - dtxzHy)
            - self.dt * self.ieps.field_x * self.J.field_x
        )
        self.E.field_y += (
            self.dt * self.ieps.field_y * (dtyzHx - dtyxHz)
            - self.dt * self.ieps.field_y * self.J.field_y
        )
        self.E.field_z += (
            self.dt * self.ieps.field_z * (dtzxHy - dtzyHx)
            - self.dt * self.ieps.field_z * self.J.field_z
        )

        # Add the CPML convolutional terms to the electric field components at the boundaries
        if self.bc_low[0].lower() == "cpml":
            self.E.field_y[self.idx_x_low] += (
                self.dt * self.ieps.field_y[self.idx_x_low] * -self.psiEb_y_low
            )
            self.E.field_z[self.idx_x_low] += (
                self.dt * self.ieps.field_z[self.idx_x_low] * self.psiEa_z_low
            )
        if self.bc_low[1].lower() == "cpml":
            self.E.field_x[self.idx_y_low] += (
                self.dt * self.ieps.field_x[self.idx_y_low] * self.psiEa_x_low
            )
            self.E.field_z[self.idx_y_low] += (
                self.dt * self.ieps.field_z[self.idx_y_low] * -self.psiEb_z_low
            )
        if self.bc_low[2].lower() == "cpml":
            self.E.field_x[self.idx_z_low] += (
                self.dt * self.ieps.field_x[self.idx_z_low] * -self.psiEb_x_low
            )
            self.E.field_y[self.idx_z_low] += (
                self.dt * self.ieps.field_y[self.idx_z_low] * self.psiEa_y_low
            )
        if self.bc_high[0].lower() == "cpml":
            self.E.field_y[self.idx_x_high] += (
                self.dt * self.ieps.field_y[self.idx_x_high] * -self.psiEb_y_high
            )
            self.E.field_z[self.idx_x_high] += (
                self.dt * self.ieps.field_z[self.idx_x_high] * self.psiEa_z_high
            )
        if self.bc_high[1].lower() == "cpml":
            self.E.field_x[self.idx_y_high] += (
                self.dt * self.ieps.field_x[self.idx_y_high] * self.psiEa_x_high
            )
            self.E.field_z[self.idx_y_high] += (
                self.dt * self.ieps.field_z[self.idx_y_high] * -self.psiEb_z_high
            )
        if self.bc_high[2].lower() == "cpml":
            self.E.field_x[self.idx_z_high] += (
                self.dt * self.ieps.field_x[self.idx_z_high] * -self.psiEb_x_high
            )
            self.E.field_y[self.idx_z_high] += (
                self.dt * self.ieps.field_y[self.idx_z_high] * self.psiEa_y_high
            )
        self._update_gain_E(E_n)

        if self.use_mpi:
            self._mpi_communicate(self.E)

    def _mpi_initialize(self):
        self.comm = self.grid.comm
        self.rank = self.grid.rank
        self.size = self.grid.size

        self.NZ = self.grid.NZ
        self.ZMIN = self.grid.ZMIN
        self.ZMAX = self.grid.ZMAX
        self.Z = self.grid.Z
        local_rank = getattr(self.grid, "local_rank", None)
        local_size = getattr(self.grid, "local_size", None)
        if local_rank is None or local_size is None:
            shm_comm = self.comm.Split_type(MPI.COMM_TYPE_SHARED)
            try:
                local_rank = shm_comm.Get_rank()
                local_size = shm_comm.Get_size()
            finally:
                shm_comm.Free()
        self._local_rank = int(local_rank)
        self._local_size = int(local_size)
        if self.use_gpu:
            try:
                n_gpus = int(cp.cuda.runtime.getDeviceCount())
                if n_gpus > 0:
                    cp.cuda.Device(self._local_rank % n_gpus).use()
            except Exception:
                pass

    def _ensure_nccl_comm(self):
        """Initialize or return the cached GPU-to-GPU NCCL communicator."""
        if self._nccl_comm is not None:
            return self._nccl_comm
        if getattr(self, "_nccl_unavailable", False):
            return None
        if not (self.use_gpu and self.use_mpi and self.size > 1):
            return None
        from mpi4py import MPI

        local_ok = 0
        nccl_mod = None
        dev_id = 0
        try:
            from cupy.cuda import nccl as nccl_mod

            n_gpus = int(cp.cuda.runtime.getDeviceCount())
            local_rank = int(getattr(self, "_local_rank", self.rank))
            local_size = int(getattr(self, "_local_size", self.size))
            if local_size <= n_gpus and local_rank < n_gpus:
                dev_id = local_rank
                cp.cuda.Device(dev_id).use()
                local_ok = 1
        except Exception:
            local_ok = 0

        if int(self.comm.allreduce(local_ok, op=MPI.MIN)) == 0:
            self._nccl_unavailable = True
            return None

        import os
        import sys
        import weakref

        cache = getattr(SolverFIT3D, "_nccl_comm_cache", None)
        if cache is None:
            cache = {}
            SolverFIT3D._nccl_comm_cache = cache
        evicted = getattr(SolverFIT3D, "_nccl_evicted_comms", None)
        if evicted is None:
            evicted = {}
            SolverFIT3D._nccl_evicted_comms = evicted

        def _cuda_context_alive() -> bool:
            try:
                return (
                    cp is not None
                    and int(cp.cuda.driver.ctxGetCurrent()) != 0
                )
            except Exception:
                return False

        def _destroy_comm_quietly(
            c_obj, *, from_finalizer: bool = False
        ) -> None:
            # Skip ncclCommDestroy when invoked from a weakref finalizer during
            # interpreter shutdown (sys.is_finalizing()) or after the CUDA
            # driver context has already been destroyed/unloaded: calling into
            # the C/CUDA/NCCL runtime without an active context at process exit
            # can segfault or hang below the Python exception layer.
            if from_finalizer and (
                sys.is_finalizing() or not _cuda_context_alive()
            ):
                return
            if c_obj is not None and hasattr(c_obj, "destroy"):
                try:
                    c_obj.destroy()
                except Exception:
                    pass

        def _release_owner(c_obj, owner_set: set, tok: int) -> None:
            owner_set.discard(tok)
            ev_map = getattr(SolverFIT3D, "_nccl_evicted_comms", None)
            if ev_map is not None and id(c_obj) in ev_map and len(owner_set) == 0:
                ev_map.pop(id(c_obj), None)
                _destroy_comm_quietly(c_obj, from_finalizer=True)

        def _unpack_entry(entry):
            if isinstance(entry, tuple):
                if len(entry) == 3 and isinstance(entry[1], set):
                    return entry[0], entry[1], int(entry[2])
                if len(entry) == 2 and isinstance(entry[1], set):
                    return entry[0], entry[1], 0
            return entry, set(), 0

        owner_id = id(self)
        # Note: comm.py2f() Fortran handles can be reused by the MPI library after
        # a communicator is freed. A MIN-reduction on key presence proves only that
        # every rank has *an* entry under key, not that all ranks hold the *same*
        # collective communicator. Each cache entry therefore also stores a
        # per-communicator random tag generated at creation; we allreduce both MIN
        # and MAX of local_tag (-1 when missing) and rebuild if any rank misses
        # the key or if the tags differ across ranks.
        key = (int(self.comm.py2f()), int(self.size), int(self.rank), int(dev_id))
        if key in cache:
            _, _, cached_tag = _unpack_entry(cache[key])
            local_tag = int(cached_tag) if int(cached_tag) >= 0 else 0
        else:
            local_tag = -1
        min_tag = int(self.comm.allreduce(local_tag, op=MPI.MIN))
        max_tag = int(self.comm.allreduce(local_tag, op=MPI.MAX))
        force_reinit = (min_tag < 0) or (min_tag != max_tag)
        if force_reinit:
            old_entry = cache.pop(key, None)
            if old_entry is not None:
                if (
                    isinstance(old_entry, tuple)
                    and len(old_entry) in (2, 3)
                    and isinstance(old_entry[1], set)
                ):
                    old_comm, old_owners, _ = _unpack_entry(old_entry)
                    old_owners.discard(owner_id)
                    if len(old_owners) == 0:
                        evicted.pop(id(old_comm), None)
                        _destroy_comm_quietly(old_comm)
                    else:
                        evicted[id(old_comm)] = (old_comm, old_owners)
                else:
                    _destroy_comm_quietly(old_entry)
            uid = None
            comm_tag = 0
            uid_ok = 1
            if self.rank == 0:
                try:
                    uid = nccl_mod.get_unique_id()
                    comm_tag = int.from_bytes(os.urandom(7), "little") | 1
                except Exception:
                    uid_ok = 0
            if int(self.comm.allreduce(uid_ok, op=MPI.MIN)) == 0:
                self._nccl_unavailable = True
                return None
            uid, comm_tag = self.comm.bcast((uid, comm_tag), root=0)
            comm_tag = int(comm_tag)
            comm_obj = None
            try:
                comm_obj = nccl_mod.NcclCommunicator(self.size, uid, self.rank)
            except Exception as exc:
                _abort_world(
                    self.comm,
                    f"[!] Rank {self.rank}/{self.size} failed during collective "
                    f"NcclCommunicator initialization: {exc!r}",
                )
                self._nccl_unavailable = True
                return None
            owners = {owner_id}
            cache[key] = (comm_obj, owners, comm_tag)
        else:
            comm_obj, owners, comm_tag = _unpack_entry(cache[key])
            owners.add(owner_id)
            cache[key] = (comm_obj, owners, comm_tag)

        try:
            weakref.finalize(self, _release_owner, comm_obj, owners, owner_id)
        except TypeError:
            pass
        self._nccl_comm = comm_obj
        return self._nccl_comm

    def _mpi_one_step(self):
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())

        self._last_ghost_exchange_s = 0.0
        self._capture_mid_step_H()
        H_n = self._capture_dispersive_H()
        self._update_H()
        self._add_magnetic_current()

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.H.field_x -= (
                    self.dt * self.imu.field_x * self.tf_dxz * self.E_trans.field_y
                )
                self.H.field_y -= (
                    self.dt * self.imu.field_y * -self.tf_dyz * self.E_trans.field_x
                )
        self._update_dispersive_H(H_n)

        self._mpi_communicate(self.H)
        # include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + dJ)
            self.J_old = Jtemp
        self._mpi_communicate(self.J)
        self._run_mid_step()
        E_n = self._capture_gain_E()
        self._update_E()

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.E.field_x += (
                    self.dt * self.ieps.field_x * -self.tf_dtxz * self.H_trans.field_y
                )
                self.E.field_y += (
                    self.dt * self.ieps.field_y * self.tf_dtyz * self.H_trans.field_x
                )
        self._update_gain_E(E_n)

        self._mpi_communicate(self.E)

    def _mpi_one_step_mkl(self):
        if self.step_0:
            self._set_ghosts_to_0()
            self.step_0 = False
            self._attrcleanup()
            if self.source_type == "direct" or self.use_conductivity:
                self.J_old = np.zeros_like(self.J.toarray())

        self._last_ghost_exchange_s = 0.0
        self._capture_mid_step_H()
        H_n = self._capture_dispersive_H()
        curl = dot_product_mkl(self.tDsiDmuiDaC, self.E.toarray())
        if self._conformal_halo is not None:
            curl = curl + self._conformal_halo.curl(self, self.E.toarray())
        self.H.fromarray(self.H.toarray() - self.dt * curl)
        self._add_magnetic_current()

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.H.field_x -= (
                    self.dt
                    * self.imu.field_x
                    * dot_product_mkl(self.tf_dxz, self.E_trans.field_y)
                )
                self.H.field_y -= (
                    self.dt
                    * self.imu.field_y
                    * -dot_product_mkl(self.tf_dyz, self.E_trans.field_x)
                )
        self._update_dispersive_H(H_n)

        self._mpi_communicate(self.H)
        # include current computation
        if self.use_conductivity:
            Jtemp = self.sigma.toarray() * self.E.toarray()
            dJ = Jtemp - self.J_old
            self.J.fromarray(self.J.toarray() + dJ)
            self.J_old = Jtemp
        self._mpi_communicate(self.J)

        self._run_mid_step()

        E_n = self._capture_gain_E()
        self.E.fromarray(
            self.E.toarray()
            + self.dt
            * (
                dot_product_mkl(self.itDaiDepsDstC, self.H.toarray())
                - self.ieps.toarray() * self.J.toarray()
            )
        )

        if self.source_type == "tfsf":
            if not self.injection_done:
                self.E.field_x += (
                    self.dt
                    * self.ieps.field_x
                    * -dot_product_mkl(self.tf_dtxz, self.H_trans.field_y)
                )
                self.E.field_y += (
                    self.dt
                    * self.ieps.field_y
                    * dot_product_mkl(self.tf_dtyz, self.H_trans.field_x)
                )
        self._update_gain_E(E_n)

        self._mpi_communicate(self.E)

    def _mpi_communicate(self, field):
        do_prof = getattr(self, "_profile_mpi", False)
        if do_prof:
            if self.use_gpu:
                cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
        if self.use_gpu:
            self._mpi_communicate_gpu(field)
            if do_prof:
                cp.cuda.Stream.null.synchronize()
                self._last_ghost_exchange_s += time.perf_counter() - t0
            return

        # ghosts lo
        if self.rank > 0:
            for d in ["x", "y", "z"]:
                self.comm.Sendrecv(
                    field[:, :, 1, d],
                    recvbuf=field[:, :, 0, d],
                    dest=self.rank - 1,
                    sendtag=0,
                    source=self.rank - 1,
                    recvtag=1,
                )
        # ghosts hi
        if self.rank < self.size - 1:
            for d in ["x", "y", "z"]:
                self.comm.Sendrecv(
                    field[:, :, -2, d],
                    recvbuf=field[:, :, -1, d],
                    dest=self.rank + 1,
                    sendtag=1,
                    source=self.rank + 1,
                    recvtag=0,
                )
        if do_prof:
            self._last_ghost_exchange_s += time.perf_counter() - t0

    def _mpi_communicate_gpu(self, field):
        """
        Ghost-layer exchange of a GPU field, as `_mpi_communicate`.

        When ``self.particles_comm == "nccl"`` and an NCCL communicator is
        available, exchanges the contiguous z-boundary planes directly
        GPU-to-GPU via ``cupy.cuda.nccl`` without host staging. Otherwise falls
        back to host-staged ``MPI.Sendrecv`` using pinned host buffers
        (``cupyx.empty_pinned``).
        """
        if self.size <= 1:
            return
        nxy = self.Nx * self.Ny

        def layer(c, k):
            k = k % self.Nz
            return slice(c * self.N + k * nxy, c * self.N + (k + 1) * nxy)

        dt = field.array.dtype
        if getattr(self, "particles_comm", "nccl") == "nccl" and dt in (
            np.float32,
            np.float64,
        ):
            nccl_comm = self._ensure_nccl_comm()
            if nccl_comm is not None:
                from cupy.cuda import nccl

                nccl_dt = (
                    nccl.NCCL_FLOAT64 if dt == np.float64 else nccl.NCCL_FLOAT32
                )
                stream_ptr = cp.cuda.Stream.null.ptr
                nccl.groupStart()
                try:
                    for neighbour, send, recv in (
                        (self.rank - 1, 1, 0),
                        (self.rank + 1, -2, -1),
                    ):
                        if not 0 <= neighbour < self.size:
                            continue
                        for c in range(3):
                            s_v = field.array[layer(c, send)]
                            r_v = field.array[layer(c, recv)]
                            nccl_comm.send(
                                s_v.data.ptr, nxy, nccl_dt, neighbour, stream_ptr
                            )
                            nccl_comm.recv(
                                r_v.data.ptr, nxy, nccl_dt, neighbour, stream_ptr
                            )
                finally:
                    nccl.groupEnd()
                return

        bufs = self._pinned_field_comm_bufs.get(dt)
        if bufs is None or bufs[0].shape != (3, nxy):
            try:
                import cupyx

                send_h = cupyx.empty_pinned((3, nxy), dtype=dt)
                recv_h = cupyx.empty_pinned((3, nxy), dtype=dt)
            except Exception:
                send_h = np.empty((3, nxy), dtype=dt)
                recv_h = np.empty((3, nxy), dtype=dt)
            self._pinned_field_comm_bufs[dt] = (send_h, recv_h)
        else:
            send_h, recv_h = bufs

        for neighbour, send, recv, tags in (
            (self.rank - 1, 1, 0, (0, 1)),  # ghosts lo
            (self.rank + 1, -2, -1, (1, 0)),  # ghosts hi
        ):
            if not 0 <= neighbour < self.size:
                continue
            for c in range(3):
                field.array[layer(c, send)].get(out=send_h[c])
            cp.cuda.Stream.null.synchronize()
            self.comm.Sendrecv(
                send_h,
                recvbuf=recv_h,
                dest=neighbour,
                sendtag=tags[0],
                source=neighbour,
                recvtag=tags[1],
            )
            for c in range(3):
                field.array[layer(c, recv)].set(recv_h[c])

    def _mpi_allreduce_max(self, value) -> float:
        """
        Reduce scalar ``value`` across MPI ranks with ``MPI.MAX``.

        Collective under MPI: must be called the same number of times on every
        rank. Accepts Python floats or 0-d NumPy/CuPy arrays.

        Parameters
        ----------
        value : float or 0-d array_like
            Local scalar value to reduce.

        Returns
        -------
        float
            Global maximum across MPI ranks, or ``float(value)`` in serial mode.
        """
        val = float(value)
        if not getattr(self, "use_mpi", False):
            return val
        from mpi4py import MPI

        return float(self.comm.allreduce(val, op=MPI.MAX))

    def _mpi_allreduce_sum(self, value) -> float:
        """
        Reduce scalar ``value`` across MPI ranks with ``MPI.SUM``.

        Collective under MPI: must be called the same number of times on every
        rank. Accepts Python floats or 0-d NumPy/CuPy arrays.

        Parameters
        ----------
        value : float or 0-d array_like
            Local scalar value to reduce.

        Returns
        -------
        float
            Global sum across MPI ranks, or ``float(value)`` in serial mode.
        """
        val = float(value)
        if not getattr(self, "use_mpi", False):
            return val
        from mpi4py import MPI

        return float(self.comm.allreduce(val, op=MPI.SUM))

    def mpi_gather(self, field, x=None, y=None, z=None, component=None):
        """
        Gather a component or slice of a distributed Field from all MPI ranks.

        Assumes the field is split along the z-axis among ranks. The function
        collects local buffers, removes ghost cells and concatenates rank
        contributions to build a global NumPy array on the root rank (rank 0).

        Parameters
        ----------
        field : str or wakis.Field
            Field identifier ('E','H','J') optionally with a component suffix
            (e.g. 'Ex'), or a ``wakis.Field`` object. If no component is given
            the 'z' component is used by default.
        x, y, z : int or slice, optional
            Index or slice for each axis to gather. Defaults to the full range.
        component : {'x','y','z'} or slice, optional
            Component to gather when ``field`` is a Field object.

        Returns
        -------
        numpy.ndarray or None
            Assembled global array on rank 0; returns ``None`` on non-root ranks.
        """

        if x is None:
            x = slice(0, self.Nx)
        if y is None:
            y = slice(0, self.Ny)
        if z is None:
            z = slice(0, self.NZ)

        if type(field) is str:
            if len(field) == 2:  # support for e.g. field='Ex'
                component = field[1]
                field = field[0]
            elif len(field) == 4:  # support for Abs
                component = field[1:]
                field = field[0]
            elif component is None:
                component = "z"
                print("[!] `component` not specified, using default component='z'")

            if field == "E":
                local = self.E[x, y, :, component].ravel()
            elif field == "H":
                local = self.H[x, y, :, component].ravel()
            elif field == "J":
                local = self.J[x, y, :, component].ravel()
        else:
            if component is None:
                component = "z"
                print("[!] `component` not specified, using default component='z'")
            local = field[x, y, :, component].ravel()

        buffer = self.comm.gather(local, root=0)
        _field = None

        if self.rank == 0:
            # Leading shape of the gathered slice (z is always the last axis)
            if type(x) is int and type(y) is int:  # 1d array at x=a, y=b
                shape = ()
            elif type(x) is int:  # 2d slice at x=a
                shape = (y.stop - y.start,)
            elif type(y) is int:  # 2d slice at y=a
                shape = (x.stop - x.start,)
            else:  # both type slice -> 3d array
                shape = (x.stop - x.start, y.stop - y.start)
            _field = np.zeros((*shape, self.NZ))
            for r in range(self.size):
                z_global, z_local = self._mpi_rank_z_slices(r)
                _field[..., z_global] = np.reshape(buffer[r], (*shape, -1))[
                    ..., z_local
                ]
            _field = _field[..., z]

        return _field

    def _mpi_rank_z_slices(self, r):
        """
        Global and local z slices of the samples owned by rank `r`.

        Every rank owns NZ / size nodes; ranks > 0 start with one MPI ghost
        layer, ranks < size - 1 end with one.
        """
        nz = self.NZ // self.size
        lo = self.grid.n_ghosts if r > 0 else 0
        return np.s_[r * nz : (r + 1) * nz], np.s_[lo : lo + nz]

    def mpi_gather_asField(self, field):
        """
        Gather distributed field data from MPI ranks and return a global Field.

        Collects the full 3-component field (E, H or J) from each rank and
        reconstructs a single ``wakis.Field`` on the root rank. Ghost cells are
        removed when reassembling the per-rank buffers.

        Parameters
        ----------
        field : str or wakis.Field
            Identifier ('E','H','J') or a Field-like object to gather.

        Returns
        -------
        wakis.Field or None
            Global Field object assembled on rank 0. Returns ``None`` on other
            ranks.
        """

        source = getattr(self, field) if isinstance(field, str) else field
        coordinates = None
        if source.coordinates is not None:
            coordinates = {}
            global_midpoints = (self.Z[:-1] + self.Z[1:]) / 2
            for component, axes in source.coordinates.items():
                z_axis = self.Z if len(axes[2]) == self.Nz else global_midpoints
                coordinates[component] = (axes[0], axes[1], z_axis)
        _field = Field(self.Nx, self.Ny, self.NZ, coordinates=coordinates)

        for d in ["x", "y", "z"]:
            if type(field) is str:
                if field == "E":
                    local = self.E[:, :, :, d].ravel()
                elif field == "H":
                    local = self.H[:, :, :, d].ravel()
                elif field == "J":
                    local = self.J[:, :, :, d].ravel()
            else:
                local = field[:, :, :, d].ravel()

            buffer = self.comm.gather(local, root=0)
            if self.rank == 0:
                for r in range(self.size):
                    z_global, z_local = self._mpi_rank_z_slices(r)
                    _field[:, :, z_global, d] = np.reshape(
                        buffer[r], (self.Nx, self.Ny, -1)
                    )[:, :, z_local]

        return _field

    def _set_ghosts_to_0(self):
        """
        Zero-out ghost-cell field values used for MPI and boundary exchange.

        Clears any initial condition values that were accidentally placed in
        ghost cells so that subsequent MPI sends/receives and boundary updates
        behave correctly.
        """
        # Set H ghost quantities to 0
        for d in ["x", "y", "z"]:  # tangential to zero
            if d != "x" and self.bc_high[0].lower() != "periodic":
                self.H[-1, :, :, d] = 0.0
            if d != "y" and self.bc_high[1].lower() != "periodic":
                self.H[:, -1, :, d] = 0.0
            if d != "z" and self.bc_high[2].lower() != "periodic":
                self.H[:, :, -1, d] = 0.0

        # Set E ghost quantities to 0
        if self.bc_high[0].lower() != "periodic":
            self.E[-1, :, :, "x"] = 0.0
        if self.bc_high[1].lower() != "periodic":
            self.E[:, -1, :, "y"] = 0.0
        if self.bc_high[2].lower() != "periodic":
            self.E[:, :, -1, "z"] = 0.0

    def _apply_conductors(self):
        """
        Apply PEC conductor masking by zeroing inverse-permittivity inside
        conductor volumes.

        This enforces tangential electric field cancellation inside conductor
        regions by setting the local 1/epsilon to zero.
        """
        self.flag_in_conductors = (
            self.grid.flag_int_cell_yz[:-1, :, :]
            + self.grid.flag_int_cell_zx[:, :-1, :]
            + self.grid.flag_int_cell_xy[:, :, :-1]
        )

        self.ieps *= self.flag_in_conductors

    def _set_field_in_conductors_to_0(self):
        """
        Zero dynamic fields inside conductor masks.

        Ensures that any initial E/H fields mapped into conductor regions are
        removed before time-stepping, avoiding non-physical behaviour.
        """
        self.flag_cleanup = (
            self.grid.flag_int_cell_yz[:-1, :, :]
            + self.grid.flag_int_cell_zx[:, :-1, :]
            + self.grid.flag_int_cell_xy[:, :, :-1]
        )

        self.H *= self.flag_cleanup
        self.E *= self.flag_cleanup

    def _attrcleanup(self):
        # Fields
        if hasattr(self, "BC"):
            del self.BC
            del self.Dbc
            del self.Dbc_x, self.Dbc_y, self.Dbc_z

        # Matrices
        if self._conformal_halo is not None:  # needs C and Ds: build it first
            self._conformal_halo.prepare(self)
        del self.Px, self.Py, self.Pz
        del self.Ds, self.iDa, self.tDs, self.itDa
        del self.C

    def save_state(self, filename="solver_state.h5", close=True):
        """
        Save dynamic solver state (H, E, J) to an HDF5 file.

        Writes the core dynamic fields to ``filename``. When running under MPI
        the distributed fields are gathered to the root rank before saving.

        Parameters
        ----------
        filename : str, optional
            Output HDF5 filename. Default is "solver_state.h5".
        close : bool, optional
            If True (default) the file is closed before returning. If False an
            open ``h5py.File`` is returned for caller-managed operations.

        Returns
        -------
        h5py.File or None
            Open file object when ``close`` is False, otherwise None.
        """

        if self.use_mpi:  # MPI savestate
            H = self.mpi_gather_asField("H")
            E = self.mpi_gather_asField("E")
            J = self.mpi_gather_asField("J")
            state = None

            if self.rank == 0:
                state = h5py.File(filename, "w")
                state.create_dataset("H", data=H.toarray())
                state.create_dataset("E", data=E.toarray())
                state.create_dataset("J", data=J.toarray())
            # TODO: check for MPI-GPU

        elif self.use_gpu:  # GPU savestate
            state = h5py.File(filename, "w")
            state.create_dataset("H", data=self.H.toarray().get())
            state.create_dataset("E", data=self.E.toarray().get())
            state.create_dataset("J", data=self.J.toarray().get())

        else:  # CPU savestate
            state = h5py.File(filename, "w")
            state.create_dataset("H", data=self.H.toarray())
            state.create_dataset("E", data=self.E.toarray())
            state.create_dataset("J", data=self.J.toarray())

        if close and state is not None:
            state.close()
        else:
            return state  # Caller must close this manually

    def load_state(self, filename="solver_state.h5"):
        """
        Load dynamic solver state (H, E, J) from an HDF5 file and restore them.

        Parameters
        ----------
        filename : str, optional
            Input HDF5 filename. Default is "solver_state.h5".

        Notes
        -----
        Currently performs a simple load from a single-file state. MPI-aware
        redistribution of loaded arrays to worker ranks is TODO.
        """

        if self.use_mpi:  # TODO: test
            state = None
            if self.rank == 0:
                with h5py.File(filename, "r") as f:
                    state = {"E": f["E"][:], "H": f["H"][:], "J": f["J"][:]}
            # Local slab in global z indices, MPI ghost layers included
            nz = self.NZ // self.size
            zlo = self.rank * nz - (self.grid.n_ghosts if self.rank > 0 else 0)
            zz = np.s_[zlo : zlo + self.Nz]

            state = self.comm.bcast(state, root=0)
            for d in [0, 1, 2]:  # x,y,z
                self.E[:, :, :, d] = state["E"].reshape(
                    (self.Nx, self.Ny, self.NZ, 3), order="F"
                )[:, :, zz, d]
                self.H[:, :, :, d] = state["H"].reshape(
                    (self.Nx, self.Ny, self.NZ, 3), order="F"
                )[:, :, zz, d]
                self.J[:, :, :, d] = state["J"].reshape(
                    (self.Nx, self.Ny, self.NZ, 3), order="F"
                )[:, :, zz, d]

        else:  # CPU/GPU loadstate
            with h5py.File(filename, "r") as state:
                self.E.fromarray(state["E"][:])
                self.H.fromarray(state["H"][:])
                self.J.fromarray(state["J"][:])

    def read_state(self, filename="solver_state.h5"):
        """
        Open an HDF5 file for read-only access without loading its contents.

        Returns an open ``h5py.File`` object that the caller must close when
        finished. This is useful for inspecting saved state without restoring
        it into the solver.

        Parameters
        ----------
        filename : str, optional
            Input HDF5 filename. Default is "solver_state.h5".

        Returns
        -------
        h5py.File
            Open HDF5 file object in read mode.
        """
        return h5py.File(filename, "r")

    def add_beam(self, beam):
        """
        Install a linearized cold-fluid electron beam on the solver.

        Wraps ``self.one_step`` so the beam perturbation state ``(v1, rho1)``
        and small-signal current ``J1_s`` are advanced automatically before
        every electromagnetic step.

        Parameters
        ----------
        beam : LinearizedBeam
            Beam instance to couple into the solver.

        Returns
        -------
        LinearizedBeam
            The installed ``beam`` instance.
        """
        return beam.install(self)

    def reset_beam_state(self):
        """Reset the perturbation state of any installed `LinearizedBeam`."""
        for beam in getattr(self, "_beams", ()):
            beam.reset_state()

    def reset_fields(self):
        """
        Reset dynamic field arrays (E, H, J) to zero across the simulation.

        Useful when reusing a ``SolverFIT3D`` instance for a new run without
        reconstructing the entire object.
        """
        for d in ["x", "y", "z"]:
            self.E[:, :, :, d] = 0.0
            self.H[:, :, :, d] = 0.0
            self.J[:, :, :, d] = 0.0
        self.reset_dispersive_state()
        self.reset_gain_state()
        self.reset_nonlinear_state()
        self.reset_time_varying_state()
        self.reset_beam_state()
        self.step_registry.reset()

    def update_logger(self, attrs):
        """
        Copy selected solver attributes into the internal ``Logger`` object.

        Parameters
        ----------
        attrs : iterable of str
            Names of attributes to copy to ``self.logger.solver``. Special case
            'grid' copies the grid logger reference instead of a value.
        """
        for atr in attrs:
            if atr == "grid":
                self.logger.grid = self.grid.logger.grid
            else:
                self.logger.solver[atr] = getattr(self, atr)
