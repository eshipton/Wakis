# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Composition registry for the FIT electromagnetic time step (milestone M1).

Manages phase-ordered `StepModule` registrations, per-field edge/face ownership
(`exclusive`, `paint`, `yield`), level-`n` and level-`*` field captures, and
atomic composition validation without modifying the underlying base step
methods in `wakis.solverFIT3D`.
"""

import enum
import os
import warnings
from collections.abc import Callable
from typing import ClassVar

import numpy as np

_ALL_CAPABILITIES = (
    "gpu",
    "fused",
    "mpi",
    "mkl",
    "cpml",
    "abc",
    "periodic",
    "bloch",
    "complex_fields",
    "float32",
    "tete",
    "legacy_tfsf",
    "conductivity",
)

_PHASE_TIME_LEVELS = {
    10: "t_n = n*dt -> J^{n+1/2}, M^n",
    40: "H^{n-1/2}, H* -> H^{n+1/2}",
    60: "E^n, H^{n+1/2} -> J^{n+1/2}",
    80: "E^n, E* -> E^{n+1}",
    100: "E^{n+1}, H^{n+1/2} boundary closure",
}


class StepCompositionError(NotImplementedError):
    """
    Raised when modules cannot be composed.

    Subclass of `NotImplementedError` so existing
    ``pytest.raises(NotImplementedError)`` tests keep passing.
    """


class StepOverlapWarning(UserWarning):
    """Emitted whenever a ``paint`` claim takes rows from an earlier owner."""


class Phase(enum.IntEnum):
    """Canonical time-step phase identifiers."""

    SOURCES = 10
    H_CONSTITUTIVE = 40
    CURRENTS = 60
    E_CONSTITUTIVE = 80
    BOUNDARY = 100


def warn_overlap(winner: str, loser: str, n_rows: int, field: str = "E") -> None:
    """
    Emit a `StepOverlapWarning` when ``winner`` takes shared rows from ``loser``.

    Parameters
    ----------
    winner : str
        Name of the later module claiming the shared rows.
    loser : str
        Name of the earlier module losing the shared rows.
    n_rows : int
        Number of shared rows transferred.
    field : str, optional
        Field identifier (``"E"`` or ``"H"``). Default is ``"E"``.
    """
    warnings.warn(
        f"{winner} takes {int(n_rows)} {field} rows from {loser} "
        "(later material wins on shared edges)",
        StepOverlapWarning,
        stacklevel=2,
    )


def walk_base_slot(solver) -> tuple[str, Callable]:
    """
    Return the innermost wrapper slot name and the callable it holds.

    Parameters
    ----------
    solver : SolverFIT3D
        Initialized or initializing FIT solver instance.

    Returns
    -------
    slot_name : str
        Attribute name of the innermost step slot (one of ``"one_step"``,
        ``"_one_step_periodic"``, or ``"_one_step_backend"``).
    fn : callable
        Bound step callable currently stored in ``slot_name``.
    """
    name, f = "one_step", solver.one_step
    probe = f
    for legacy_slot in (
        "_one_step_nondispersive",
        "_one_step_nonnl",
        "_one_step_nontv",
        "_one_step_unnetworked",
        "_one_step_untensored",
    ):
        if probe in (
            getattr(solver, "_one_step_with_periodic", None),
            getattr(solver, "_one_step_with_abc", None),
        ):
            break
        if hasattr(solver, legacy_slot):
            probe = getattr(solver, legacy_slot)
    if probe == getattr(solver, "_one_step_with_periodic", None):
        name, f = "_one_step_periodic", solver._one_step_periodic
        probe = f
    if probe == getattr(solver, "_one_step_with_abc", None):
        name, f = "_one_step_backend", solver._one_step_backend
    return name, f


class StepContext:
    """
    Per-step execution context passed to `StepModule.capture` and `StepModule.apply`.

    Parameters
    ----------
    solver : SolverFIT3D
        Owning solver instance.

    Attributes
    ----------
    solver : SolverFIT3D
        Owning solver instance.
    xp : module
        Array module (``numpy`` or ``cupy``) from ``solver.E.xp``.
    n : int
        Index of the step being taken (mapping ``E^n -> E^{n+1}``).
    dt_s : float
        Time step ``dt`` [s].
    t_mhalf_s : float
        Half-step time ``(n - 0.5) * dt_s`` [s].
    t_n_s : float
        Integer-step time ``n * dt_s`` [s].
    t_half_s : float
        Half-step time ``(n + 0.5) * dt_s`` [s].
    t_np1_s : float
        Next integer-step time ``(n + 1) * dt_s`` [s].
    old : dict
        Mapping ``module -> module.capture(ctx)`` taken before the base step.
    star : dict
        Mapping ``module -> E.array[module.star_rows()].copy()`` taken after
        the base step and before any `Phase.E_CONSTITUTIVE` module runs, for
        modules with ``star_policy == "snapshot"``.
    """

    def __init__(self, solver):
        self.solver = solver
        self.xp = getattr(getattr(solver, "E", None), "xp", np)
        self._n: int = 0
        self.dt_s: float = 0.0
        self.t_mhalf_s: float = 0.0
        self.t_n_s: float = 0.0
        self.t_half_s: float = 0.0
        self.t_np1_s: float = 0.0
        self.old: dict = {}
        self.star: dict = {}

    @property
    def n(self) -> int:
        """Index of the step being taken (``E^n -> E^{n+1}``)."""
        return self._n

    @n.setter
    def n(self, value: int) -> None:
        n = int(value)
        dt_s = float(self.solver.dt)
        self._n = n
        self.xp = self.solver.E.xp
        self.dt_s = dt_s
        self.t_mhalf_s = (n - 0.5) * dt_s
        self.t_n_s = n * dt_s
        self.t_half_s = (n + 0.5) * dt_s
        self.t_np1_s = (n + 1) * dt_s

    def exchange(self, field: str = "E") -> None:
        """
        Exchange MPI ghost planes of ``field`` across ranks.

        Collective under MPI: must be called the same number of times and in
        the same order on every rank. Does nothing in serial mode.

        Parameters
        ----------
        field : str, optional
            Solver field attribute name (e.g. ``"E"`` or ``"H"``). Default is
            ``"E"``.
        """
        if getattr(self.solver, "use_mpi", False) and getattr(
            getattr(self.solver, "grid", None), "use_mpi", False
        ):
            self.solver._mpi_communicate(getattr(self.solver, field))

    def allreduce_max(self, value) -> float:
        """
        Return the maximum of scalar ``value`` across all MPI ranks.

        Collective under MPI: must be called the same number of times and in
        the same order on every rank. Returns ``float(value)`` in serial mode.

        Parameters
        ----------
        value : float or 0-d array_like
            Local scalar value (Python float, NumPy scalar/0-d array, or CuPy
            0-d array).

        Returns
        -------
        float
            Global maximum across ranks.
        """
        return self.solver._mpi_allreduce_max(value)


class StepModule:
    """
    Base class for modular time-step operators registered with `StepRegistry`.

    Attributes
    ----------
    name : str
        Module family identifier used in diagnostics and ``rejects``.
    phase : Phase
        Execution phase in the canonical step order.
    order : int
        Deterministic tie-breaker within ``phase``.
    field : str or None
        Owned field name (``"E"``, ``"H"``, or ``None``).
    owner_policy : str
        Row ownership policy (``"exclusive"``, ``"paint"``, or ``"yield"``).
    star_policy : str
        Foreign ``E*`` read policy (``"own"``, ``"snapshot"``, or ``"reject"``).
    backends : frozenset
        Supported execution backends (subset of ``{"numpy", "cupy", "fused", "mkl"}``).
    mpi : str
        MPI behaviour: ``"none"`` (rejected under MPI), ``"replica"``
        (edge-local; ghost rows evolve as local copies of the owner's rows), or
        ``"iterative"`` (the module issues collective calls itself inside
        ``apply()`` through the `StepContext` helpers; the registry still
        places its single final exchange for the module's ``halo``).
    halo : tuple
        Fields requiring a ghost exchange after the phase (e.g. ``("E",)``).
    is_linear : bool
        True if the update is linear in the state vector.
    runs_inline : bool
        True if executed at an inline call site inside the base step.
    needs_clock : bool
        True if ``apply`` requires ``ctx.n`` and the step times [s].
    supports : dict
        Mapping ``capability -> reason`` for unsupported solver capabilities.
    rejects : dict
        Mapping ``other_module_name -> reason`` for incompatible module pairs.
    """

    name: str = ""
    phase: Phase = Phase.E_CONSTITUTIVE
    order: int = 0
    field: str | None = "E"
    owner_policy: str = "exclusive"
    star_policy: str = "own"
    backends: frozenset = frozenset({"numpy"})
    mpi: str = "none"
    halo: tuple = ()
    is_linear: bool = True
    runs_inline: bool = False
    needs_clock: bool = False
    supports: ClassVar[dict] = {}
    rejects: ClassVar[dict] = {}

    def rows(self) -> np.ndarray:
        """Return sorted unique host ``int64`` flat row indices into ``3*N``."""
        return np.empty(0, dtype=np.int64)

    def star_rows(self) -> np.ndarray:
        """Return flat row indices on which ``apply`` reads ``E*`` (default: ``rows()``)."""
        return self.rows()

    def restrict(self, lost_rows: np.ndarray) -> None:
        """
        Relinquish ``lost_rows`` to a later owner.

        Parameters
        ----------
        lost_rows : np.ndarray
            Flat row indices taken over by another module.
        """
        raise StepCompositionError(
            f"{self.name or type(self).__name__} does not support row restriction."
        )

    def capture(self, ctx: StepContext):
        """
        Capture the level-``n`` field values on owned rows before the base step.

        Parameters
        ----------
        ctx : StepContext
            Active step context.

        Returns
        -------
        ndarray or None
            Copy of ``field.array[rows()]``, or ``None`` when ``field is None``.
        """
        if self.field is None:
            return None
        field_arr = getattr(ctx.solver, self.field).array
        r = self.rows()
        if ctx.xp is not np:
            r = ctx.xp.asarray(r)
        return field_arr[r].copy()

    def apply(self, ctx: StepContext) -> None:
        """Apply the module's constitutive or source update for the current step."""

    def fused_hooks(self, fused) -> tuple | None:
        """
        Return ``(pre, post)`` device-only callables for `FusedStep`, or ``None``.

        Full module hook implementations arrive in milestone M2.
        """
        return None

    def state(self) -> dict:
        """Return a dictionary ``key -> live_array`` of auxiliary state arrays."""
        return {}

    def set_state(self, state: dict) -> None:
        """Copy values from ``state`` into the module's live auxiliary arrays."""
        live = self.state()
        for key, value in state.items():
            if key in live:
                live[key][...] = value

    def reset(self) -> None:
        """Zero auxiliary state arrays and reset internal counters."""

    def transient_bytes(self) -> int:
        """
        Return per-step field capture buffer size [B].

        Defaults to ``rows().size * itemsize`` of the captured field ``self.field``
        when ``self.field`` is not ``None``, else ``0``.
        """
        if self.field is None:
            return 0
        solver = getattr(self, "solver", None)
        field_obj = getattr(solver, self.field, None) if solver is not None else None
        if field_obj is not None and hasattr(field_obj, "array"):
            itemsize = int(field_obj.array.dtype.itemsize)
        else:
            dtype = (
                getattr(solver, "dtype", np.float64)
                if solver is not None
                else np.float64
            )
            itemsize = int(np.dtype(dtype).itemsize)
        return int(np.asarray(self.rows()).size) * itemsize

    def memory_bytes(self) -> dict:
        """
        Return memory usage in bytes from live state arrays and per-step capture.

        Returns
        -------
        dict
            ``{"host": int, "device": int, "transient": int}`` byte counts [B].
        """
        host = 0
        device = 0
        for arr in self.state().values():
            if not hasattr(arr, "nbytes"):
                continue
            if isinstance(arr, np.ndarray):
                host += int(arr.nbytes)
            else:
                device += int(arr.nbytes)
        return {
            "host": host,
            "device": device,
            "transient": int(self.transient_bytes()),
        }

    @classmethod
    def estimate_bytes(cls, n_rows: int, dtype="float64", **params) -> dict:
        """
        Estimate memory usage [B] before construction for ``n_rows`` owned rows.

        Per-family formulas arrive in milestone M4.
        """
        raise NotImplementedError(f"{cls.__name__}.estimate_bytes is not implemented.")

    def transpose(self, stepper) -> object | None:
        """
        Return the exact Hermitian transpose block for ``stepper``, or ``None``.

        Full adjoint integration arrives in milestone M7.
        """
        return None

    def tangent_transpose(self, stepper, fwd: dict) -> object | None:
        """
        Return the tangent-linear transpose block at forward record ``fwd``, or ``None``.

        Full tangent-linear adjoint integration arrives in milestone M7.
        """
        return None


class StepRegistry:
    """
    Per-solver registry that validates ownership and composes the time step.

    Parameters
    ----------
    solver : SolverFIT3D
        Solver instance owning this registry.
    """

    def __init__(self, solver):
        self.solver = solver
        self.n_steps: int = 0
        # Cross-family overlap policy (spec 3.3, R3; owner decision): "paint" =
        # the later `paint` claim takes the shared rows from earlier owners and
        # one StepOverlapWarning is emitted per take-over; "error" = raise.
        self.overlap_policy: str = "paint"
        self.base: Callable | None = None
        self.composer: str = os.environ.get("WAKIS_STEP_COMPOSER", "registry")
        self.external_wrappers: int = 0
        self.sealed: bool = False

        self._ctx = StepContext(solver)
        self._modules: list[StepModule] = []
        self._id_of: dict[StepModule, int] = {}
        self._module_by_id: dict[int, StepModule] = {}
        self._next_id: int = 1
        self._owners: dict[str, np.ndarray] = {}
        self._direct_writes: dict[str, list[tuple[str, np.ndarray]]] = {}

        self._installed: bool = False
        self._installing: bool = False
        self._slot_name: str | None = None
        self._dirty: bool = False

        self._sources: tuple[StepModule, ...] = ()
        self._h_inline: tuple[StepModule, ...] = ()
        self._e_post: tuple[StepModule, ...] = ()
        self._snapshots: tuple[StepModule, ...] = ()
        self._snapshot_rows: dict[StepModule, object] = {}
        self._e_halo: bool = False
        self._mpi: bool = False
        self._after_step: list[Callable] = []

    def _is_fused(self) -> bool:
        fused = getattr(self.solver, "_fused_step", None)
        return fused is not None and getattr(self.solver, "one_step", None) is fused

    def _active_capabilities(self) -> list[str]:
        s = self.solver
        caps: list[str] = []
        if getattr(s, "use_gpu", False):
            caps.append("gpu")
        if getattr(s, "fused", False) or self._is_fused():
            caps.append("fused")
        if getattr(s, "use_mpi", False):
            caps.append("mpi")
        base_fn = self.base if self.base is not None else walk_base_slot(s)[1]
        mkl_steps = (
            getattr(s, "_one_step_mkl", None),
            getattr(s, "_one_step_cpml_mkl", None),
            getattr(s, "_mpi_one_step_mkl", None),
        )
        if base_fn in mkl_steps or (
            getattr(s, "imported_mkl", False)
            and not getattr(s, "use_gpu", False)
            and getattr(s, "scheme", "yee") == "yee"
        ):
            caps.append("mkl")
        if getattr(s, "activate_cpml", False) or getattr(s, "_global_cpml", False):
            caps.append("cpml")
        bc_all = (
            *getattr(s, "bc_low", ()),
            *getattr(s, "bc_high", ()),
        )
        if getattr(s, "activate_abc", False) or any(
            str(b).lower() == "abc" for b in bc_all
        ):
            caps.append("abc")
        if any(str(b).lower() == "periodic" for b in bc_all):
            caps.append("periodic")
        k_bloch = getattr(s, "k_bloch", None)
        if any(str(b).lower() == "bloch" for b in bc_all) or (
            k_bloch is not None and np.any(np.asarray(k_bloch) != 0.0)
        ):
            caps.append("bloch")
        dtype = getattr(s, "dtype", np.float64)
        e_field = getattr(s, "E", None)
        if np.issubdtype(dtype, np.complexfloating) or (
            e_field is not None and np.iscomplexobj(e_field.array)
        ):
            caps.append("complex_fields")
        dtype_obj = np.dtype(dtype)
        if dtype_obj in (np.dtype(np.float32), np.dtype(np.complex64)):
            caps.append("float32")
        if getattr(s, "scheme", "yee") == "tete":
            caps.append("tete")
        # CPML / PML force source_type="tfsf"; the legacy beam TF/SF (PML) block is active
        # only without CPML or while a beam injection is pending
        if getattr(s, "source_type", "direct") == "tfsf" and (
            not (
                getattr(s, "activate_cpml", False) or getattr(s, "_global_cpml", False)
            )
            or not getattr(s, "injection_done", True)
        ):
            caps.append("legacy_tfsf")
        if getattr(s, "use_conductivity", False):
            caps.append("conductivity")
        return caps

    def _ensure_owners(self, field: str) -> np.ndarray:
        if field not in self._owners:
            self._owners[field] = np.zeros(3 * self.solver.N, dtype=np.int16)
        return self._owners[field]

    def _rebuild_field_owners(self, field: str) -> None:
        field_mods = [m for m in self._modules if m.field == field]
        if field not in self._owners and not any(
            np.asarray(m.rows()).size > 0 for m in field_mods
        ):
            return
        owners_arr = self._ensure_owners(field)
        owners_arr[:] = 0
        # Yield modules are written first so non-yield owners take precedence
        # even before compile() restricts the yield modules.
        for m in field_mods:
            if m.owner_policy == "yield":
                r = np.asarray(m.rows(), dtype=np.int64)
                if r.size > 0:
                    owners_arr[r] = self._id_of[m]
        for m in field_mods:
            if m.owner_policy != "yield":
                r = np.asarray(m.rows(), dtype=np.int64)
                if r.size > 0:
                    owners_arr[r] = self._id_of[m]

    def _ensure_installed(self) -> None:
        # One install point for every module, during or after __init__ (spec 3.2):
        # the innermost slot, so the composed step runs inside the ABC and
        # periodic wrappers in every registration order (fixes D4).
        if self._installed or self._is_fused():
            return
        slot_name, base_fn = walk_base_slot(self.solver)
        self.base = base_fn
        self._slot_name = slot_name
        self._installing = True
        try:
            setattr(self.solver, slot_name, self.step)
        finally:
            self._installing = False
        self._installed = True

    def _canonical_modules(self) -> list[StepModule]:
        return [
            m
            for _, m in sorted(
                enumerate(self._modules),
                key=lambda pair: (
                    int(pair[1].phase),
                    int(pair[1].order),
                    str(pair[1].name),
                    pair[0],
                ),
            )
        ]

    def register(self, module: StepModule) -> StepModule:
        """
        Validate and atomically register ``module`` with the solver.

        PEC rows (``ieps == 0``) are never owned by the registry; each module
        filters PEC edges itself before returning ``rows()``.

        Parameters
        ----------
        module : StepModule
            Module instance to register (or re-register to re-claim ``rows()``).

        Returns
        -------
        StepModule
            The registered ``module``.

        Raises
        ------
        StepCompositionError
            If any capability, rejection, ownership, foreign-star, or MPI rule
            is violated. Rejected registrations leave the registry untouched.
        """
        if module.owner_policy not in ("exclusive", "paint", "yield"):
            raise StepCompositionError(
                f"Invalid owner_policy={module.owner_policy!r} on {module.name!r}."
            )
        if module.star_policy not in ("own", "snapshot", "reject"):
            raise StepCompositionError(
                f"Invalid star_policy={module.star_policy!r} on {module.name!r}."
            )
        if module.mpi not in ("none", "replica", "iterative"):
            raise StepCompositionError(
                f"Invalid mpi={module.mpi!r} on {module_label(module)!r}."
            )
        if self.overlap_policy not in ("paint", "error"):
            raise StepCompositionError(
                f"Invalid overlap_policy={self.overlap_policy!r}."
            )

        # R1: solver capabilities
        active_caps = self._active_capabilities()
        for cap in active_caps:
            reason = module.supports.get(cap)
            if reason:
                raise StepCompositionError(
                    f"{module.name} does not support {cap}: {reason}"
                )
        if "fused" in active_caps and not module.runs_inline:
            fused_step = getattr(self.solver, "_fused_step", None)
            if fused_step is not None and module.fused_hooks(fused_step) is None:
                reason = module.supports.get("fused", "no fused hooks provided")
                raise StepCompositionError(
                    f"{module.name} does not support fused: {reason}"
                )

        # R8: MPI support
        if "mpi" in active_caps and module.mpi == "none":
            reason = module.supports.get("mpi", "module declares mpi='none'")
            raise StepCompositionError(f"{module.name} does not support mpi: {reason}")

        # R2: declared pair rejections (both directions)
        for other in self._modules:
            if other is module:
                continue
            if module.rejects.get(other.name):
                reason = module.rejects[other.name]
                msg = (
                    reason
                    if (module.name in reason and other.name in reason)
                    else f"{module.name} and {other.name} cannot be combined: {reason}"
                )
                raise StepCompositionError(msg)
            if other.rejects.get(module.name):
                reason = other.rejects[module.name]
                msg = (
                    reason
                    if (module.name in reason and other.name in reason)
                    else f"{other.name} and {module.name} cannot be combined: {reason}"
                )
                raise StepCompositionError(msg)

        # R3 & R7: row ownership validation (no mutation yet)
        field = module.field
        new_rows = (
            np.unique(np.asarray(module.rows(), dtype=np.int64))
            if field is not None
            else np.empty(0, dtype=np.int64)
        )
        takeovers: list[tuple[StepModule, np.ndarray]] = []
        if field is not None:
            for label, dw_rows in self._direct_writes.get(field, ()):
                shared_dw = np.intersect1d(new_rows, dw_rows)
                if shared_dw.size > 0:
                    raise StepCompositionError(
                        f"{module.name} cannot claim {shared_dw.size} {field} "
                        f"rows written directly by {label}."
                    )
            if module.owner_policy != "yield":
                for other in self._modules:
                    if other is module or other.field != field:
                        continue
                    if other.owner_policy == "yield":
                        continue
                    other_rows = np.asarray(other.rows(), dtype=np.int64)
                    shared = np.intersect1d(new_rows, other_rows)
                    if shared.size == 0:
                        continue
                    if (
                        module.owner_policy == "exclusive"
                        or other.owner_policy == "exclusive"
                    ):
                        raise StepCompositionError(
                            f"{module.name} and {other.name} cannot share "
                            f"{shared.size} {field} rows (exclusive ownership)."
                        )
                    if self.overlap_policy == "error":
                        raise StepCompositionError(
                            f"{module.name} overlaps {other.name} on "
                            f"{shared.size} {field} rows (overlap_policy='error')."
                        )
                    takeovers.append((other, shared))

        # R5: foreign star_rows validation on prospective row ownership
        all_mods = list(self._modules)
        if module not in all_mods:
            all_mods.append(module)
        takeover_map = {other: shared for other, shared in takeovers}
        prospective_rows: dict[StepModule, np.ndarray] = {}
        non_yield_e_union = np.empty(0, dtype=np.int64)
        for m in all_mods:
            if m.field != "E":
                prospective_rows[m] = np.empty(0, dtype=np.int64)
                continue
            r = new_rows if m is module else np.asarray(m.rows(), dtype=np.int64)
            if m in takeover_map:
                r = np.setdiff1d(r, takeover_map[m])
            prospective_rows[m] = r
            if m.owner_policy != "yield":
                non_yield_e_union = np.union1d(non_yield_e_union, r)
        for m in all_mods:
            if m.field == "E" and m.owner_policy == "yield":
                prospective_rows[m] = np.setdiff1d(
                    prospective_rows[m], non_yield_e_union
                )

        prospective_star: dict[StepModule, np.ndarray] = {}
        for m in all_mods:
            if m.phase != Phase.E_CONSTITUTIVE:
                continue
            raw_rows = np.asarray(m.rows(), dtype=np.int64)
            raw_star = np.asarray(m.star_rows(), dtype=np.int64)
            if np.array_equal(raw_star, raw_rows):
                prospective_star[m] = prospective_rows[m]
            else:
                prospective_star[m] = raw_star

        for m in all_mods:
            if m.phase != Phase.E_CONSTITUTIVE:
                continue
            s_rows = prospective_star[m]
            if s_rows.size == 0:
                continue
            for other in all_mods:
                if other is m or other.field != "E":
                    continue
                x_m = np.intersect1d(s_rows, prospective_rows[other])
                if x_m.size > 0 and m.star_policy in ("reject", "own"):
                    raise StepCompositionError(
                        f"{m.name} reads {x_m.size} foreign E* rows owned by "
                        f"{other.name} (star_policy={m.star_policy!r})."
                    )

        # Commit mutations atomically
        for other, shared in takeovers:
            other.restrict(shared)
            self.warn_overlap(module.name, other.name, int(shared.size), field=field)

        if module not in self._modules:
            mod_id = self._next_id
            self._next_id += 1
            self._id_of[module] = mod_id
            self._module_by_id[mod_id] = module
            self._modules.append(module)

        if field is not None:
            self._rebuild_field_owners(field)

        if (not module.runs_inline) or module.needs_clock:
            self._ensure_installed()

        self._h_inline = tuple(
            m
            for m in self._canonical_modules()
            if m.phase == Phase.H_CONSTITUTIVE and m.runs_inline
        )
        self._dirty = True
        if self._is_fused():
            self.compile()
        return module

    def unregister(self, module: StepModule) -> None:
        """
        Remove ``module`` from the registry without modifying any step slot.

        Parameters
        ----------
        module : StepModule
            Module to remove.
        """
        if module not in self._modules:
            return
        self._modules.remove(module)
        mod_id = self._id_of.pop(module, None)
        if mod_id is not None:
            self._module_by_id.pop(mod_id, None)
        self._ctx.old.pop(module, None)
        self._ctx.star.pop(module, None)
        if module.field is not None and module.field in self._owners:
            self._rebuild_field_owners(module.field)
        self._h_inline = tuple(
            m
            for m in self._canonical_modules()
            if m.phase == Phase.H_CONSTITUTIVE and m.runs_inline
        )
        self.compile()

    def modules(self, phase: Phase | None = None) -> tuple[StepModule, ...]:
        """
        Return registered modules in canonical ``(phase, order, name)`` order.

        Parameters
        ----------
        phase : Phase or None, optional
            If provided, filter to modules in ``phase``. Default is ``None``.

        Returns
        -------
        tuple of StepModule
            Ordered registered modules.
        """
        ordered = self._canonical_modules()
        if phase is not None:
            return tuple(m for m in ordered if m.phase == phase)
        return tuple(ordered)

    def owners(self, field: str = "E") -> np.ndarray:
        """
        Return the ``int16[3*N]`` ownership map for ``field`` (``0`` = unowned).

        Allocated on first claim or query so a plain solver incurs zero
        allocation overhead during stepping.
        """
        return self._ensure_owners(field)

    def owner_of(self, row: int, field: str = "E") -> StepModule | None:
        """
        Return the `StepModule` owning flat index ``row`` of ``field``, or ``None``.

        Parameters
        ----------
        row : int
            Flat index in ``[0, 3*N)``.
        field : str, optional
            Field identifier (``"E"`` or ``"H"``). Default is ``"E"``.
        """
        if field not in self._owners:
            return None
        mod_id = int(self._owners[field][int(row)])
        if mod_id == 0:
            return None
        return self._module_by_id.get(mod_id)

    def declare_direct_write(self, field: str, rows: np.ndarray, label: str) -> None:
        """
        Declare direct field writes on ``rows`` outside the topological curl step (rule R7).

        Parameters
        ----------
        field : str
            Field identifier (``"E"`` or ``"H"``).
        rows : np.ndarray
            Flat row indices written directly by ``label``.
        label : str
            Caller identifier (e.g. ``"TFSFSource"``).

        Raises
        ------
        StepCompositionError
            If any of ``rows`` is already owned by a registered module on ``field``.
        """
        r = np.unique(np.asarray(rows, dtype=np.int64))
        if r.size > 0:
            for m in self._modules:
                if m.field == field and m.owner_policy != "yield":
                    shared = np.intersect1d(r, np.asarray(m.rows(), dtype=np.int64))
                    if shared.size > 0:
                        raise StepCompositionError(
                            f"{label} cannot write directly to {shared.size} "
                            f"{field} rows owned by {m.name}."
                        )
        self._direct_writes.setdefault(field, []).append((label, r))

    def compile(self) -> None:
        """Resolve ``yield`` owners, validate rule O4/R5, and build execution lists."""
        ordered = self._canonical_modules()

        # Resolve yield owners per field
        for field in ("E", "H"):
            field_mods = [m for m in ordered if m.field == field]
            if not field_mods:
                continue
            non_yield = [
                np.asarray(m.rows(), dtype=np.int64)
                for m in field_mods
                if m.owner_policy != "yield"
            ]
            claimed = (
                np.unique(np.concatenate(non_yield))
                if non_yield
                else np.empty(0, dtype=np.int64)
            )
            for m in field_mods:
                if m.owner_policy == "yield":
                    m_rows = np.asarray(m.rows(), dtype=np.int64)
                    shared = np.intersect1d(m_rows, claimed)
                    if shared.size > 0:
                        m.restrict(shared)
                    claimed = np.union1d(claimed, np.asarray(m.rows(), dtype=np.int64))
            self._rebuild_field_owners(field)

        # Validate O4 / R5 across E_CONSTITUTIVE modules
        e_mods = [m for m in ordered if m.phase == Phase.E_CONSTITUTIVE]
        for m in e_mods:
            s_rows = np.asarray(m.star_rows(), dtype=np.int64)
            if s_rows.size == 0:
                continue
            for other in ordered:
                if other is m or other.field != "E":
                    continue
                other_rows = np.asarray(other.rows(), dtype=np.int64)
                x_m = np.intersect1d(s_rows, other_rows)
                if x_m.size > 0 and m.star_policy in ("reject", "own"):
                    raise StepCompositionError(
                        f"{m.name} reads {x_m.size} foreign E* rows owned by "
                        f"{other.name} (star_policy={m.star_policy!r})."
                    )

        self._sources = tuple(
            m for m in ordered if m.phase == Phase.SOURCES and not m.runs_inline
        )
        self._h_inline = tuple(
            m for m in ordered if m.phase == Phase.H_CONSTITUTIVE and m.runs_inline
        )
        self._e_post = tuple(
            m for m in ordered if m.phase == Phase.E_CONSTITUTIVE and not m.runs_inline
        )
        self._snapshots = tuple(m for m in self._e_post if m.star_policy == "snapshot")
        xp = getattr(getattr(self.solver, "E", None), "xp", np)
        self._snapshot_rows = {
            m: (
                xp.asarray(m.star_rows())
                if xp is not np
                else np.asarray(m.star_rows(), dtype=np.int64)
            )
            for m in self._snapshots
        }
        self._e_halo = any("E" in getattr(m, "halo", ()) for m in self._e_post)
        self._mpi = bool(
            getattr(self.solver, "use_mpi", False)
            and getattr(getattr(self.solver, "grid", None), "use_mpi", False)
        )

        if self._is_fused():
            fused = self.solver._fused_step
            pre_hooks = []
            post_hooks = []
            for m in ordered:
                if m.runs_inline:
                    continue
                hooks = m.fused_hooks(fused)
                if hooks is None:
                    reason = m.supports.get("fused", "no fused hooks provided")
                    raise StepCompositionError(
                        f"{module_label(m)} does not support fused: {reason}"
                    )
                pre_fn, post_fn = hooks
                if pre_fn is not None:
                    pre_hooks.append(pre_fn)
                if post_fn is not None:
                    post_hooks.append(post_fn)
            fused.pre[:] = pre_hooks
            fused.post[:] = post_hooks

        self._dirty = False

    def step(self) -> None:
        """Execute one composed time step."""
        if self._dirty:
            self.compile()
        ctx = self._ctx
        ctx.n = self.n_steps
        for m in self._sources:
            m.apply(ctx)
        for m in self._e_post:
            ctx.old[m] = m.capture(ctx)
        self.base()
        if self._snapshots:
            e_arr = self.solver.E.array
            for m in self._snapshots:
                ctx.star[m] = e_arr[self._snapshot_rows[m]].copy()
        for m in self._e_post:
            m.apply(ctx)
        if self._mpi and self._e_halo:
            self.solver._mpi_communicate(self.solver.E)
        self.n_steps += 1
        for hook in self._after_step:
            hook(self.n_steps)

    def describe(self) -> str:
        """
        Return a human-readable summary of the composed step.

        Includes the base step name, backend, completed step count, time-level
        conventions, and each registered module's phase, name, and row count.
        """
        base_fn = self.base if self.base is not None else walk_base_slot(self.solver)[1]
        base_name = getattr(base_fn, "__name__", type(base_fn).__name__)
        caps = self._active_capabilities()
        if "fused" in caps:
            backend = "fused"
        elif "gpu" in caps:
            backend = "cupy"
        elif "mkl" in caps:
            backend = "mkl"
        else:
            backend = "numpy"
        lines = [
            (
                f"StepRegistry(base={base_name}, backend={backend}, "
                f"n_steps={self.n_steps}, external_wrappers={self.external_wrappers}, "
                "time_levels='E^n at n*dt, H^{n+1/2} at (n+1/2)*dt')"
            )
        ]
        for m in self.modules():
            n_rows = int(np.asarray(m.rows()).size) if m.field is not None else 0
            t_conv = _PHASE_TIME_LEVELS.get(int(m.phase), "")
            lines.append(
                f"  {m.phase.name} (order={m.order}): {m.name} "
                f"[field={m.field}, rows={n_rows}, policy={m.owner_policy}, "
                f"star={m.star_policy}, levels={t_conv}]"
            )
        return "\n".join(lines)

    def compat_matrix(self) -> dict:
        """Return pairwise and capability compatibility entries from module declarations."""
        extra = [
            m if getattr(type(m), "name", "") != m.name else type(m)
            for m in self.modules()
        ]
        return compat_matrix(list(module_catalogue().values()) + extra)

    def state_dict(self) -> dict:
        """Return ``"<module.name>.<key>" -> live_array`` across all registered modules."""
        out = {}
        for m in self.modules():
            for key, arr in m.state().items():
                out[f"{m.name}.{key}"] = arr
        return out

    def set_state(self, state: dict) -> None:
        """Restore module auxiliary state arrays from ``state``."""
        for m in self.modules():
            prefix = f"{m.name}."
            sub = {
                k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)
            }
            if sub:
                m.set_state(sub)

    def reset(self) -> None:
        """Reset all registered modules and set ``n_steps = 0``."""
        for m in self.modules():
            m.reset()
        self.n_steps = 0
        self._ctx.old.clear()
        self._ctx.star.clear()
        for hook in self._after_step:
            hook(0)

    def memory_bytes(self) -> dict:
        """Return summed ``{"host": int, "device": int, "transient": int}`` bytes [B]."""
        totals = {"host": 0, "device": 0, "transient": 0}
        for arr in self._owners.values():
            totals["host"] += int(arr.nbytes)
        for m in self.modules():
            mb = m.memory_bytes()
            for key in totals:
                totals[key] += int(mb.get(key, 0))
        return totals

    def transposes(self, stepper) -> dict:
        """
        Assemble per-phase lists of adjoint transpose blocks for ``stepper`` (rule R9).

        Full `AdjointStepper` integration arrives in milestone M7.

        Raises
        ------
        StepCompositionError
            If any registered module returns ``None`` from ``transpose(stepper)``.
        """
        out: dict[Phase, list] = {phase: [] for phase in Phase}
        for m in self.modules():
            block = m.transpose(stepper)
            if block is None:
                reason = m.supports.get("adjoint", "no transposed step is available.")
                raise StepCompositionError(
                    f"The adjoint does not support {m.name}: {reason}"
                )
            out[m.phase].append(block)
        return out

    def seal(self) -> None:
        """Mark ``SolverFIT3D.__init__`` construction finished."""
        self.sealed = True

    def add_after_step(self, hook: Callable) -> None:
        """Register ``hook(n_steps)`` to run after every composed step."""
        if hook not in self._after_step:
            self._after_step.append(hook)

    def warn_overlap(
        self, winner: str, loser: str, n_rows: int, field: str = "E"
    ) -> None:
        """Emit a `StepOverlapWarning` when ``winner`` takes rows from ``loser``."""
        warn_overlap(winner, loser, n_rows, field=field)

    def verify_reads(self, steps: int = 3) -> list[tuple[str, int]]:
        """
        Debug aid (spec section 6): detect undeclared foreign ``E*`` reads.

        For each `Phase.E_CONSTITUTIVE` module in turn, after the base step on
        a scratch copy of ``E``, fills the rows owned by all other modules with
        ``NaN`` (unless declared in ``star_rows()`` with
        ``star_policy == "snapshot"``), runs the module's ``apply`` on the
        scratch copy, and counts non-finite outputs on the module's own rows.

        Parameters
        ----------
        steps : int, optional
            Number of steps to probe. Default is 3.

        Returns
        -------
        list of tuple of (str, int)
            List of ``(module.name, n_flagged_rows)`` in canonical order.
        """
        if self._dirty:
            self.compile()
        flagged: dict[str, int] = {m.name: 0 for m in self._e_post}
        if not self._e_post:
            return []

        base_fn = self.base if self.base is not None else walk_base_slot(self.solver)[1]
        e_mods_all = [m for m in self._modules if m.field == "E"]

        for _ in range(steps):
            ctx = self._ctx
            ctx.n = self.n_steps
            for m in self._sources:
                m.apply(ctx)
            for m in self._e_post:
                ctx.old[m] = m.capture(ctx)
            base_fn()
            if self._snapshots:
                e_arr = self.solver.E.array
                for m in self._snapshots:
                    ctx.star[m] = e_arr[self._snapshot_rows[m]].copy()

            e_star_clean = self.solver.E.array.copy()
            for m in self._e_post:
                other_lists = [
                    np.asarray(other.rows(), dtype=np.int64)
                    for other in e_mods_all
                    if other is not m
                ]
                foreign_rows = (
                    np.unique(np.concatenate(other_lists))
                    if other_lists
                    else np.empty(0, dtype=np.int64)
                )
                if m.star_policy == "snapshot":
                    declared = np.asarray(m.star_rows(), dtype=np.int64)
                    poison_rows = np.setdiff1d(foreign_rows, declared)
                else:
                    poison_rows = foreign_rows

                saved_state = {k: v.copy() for k, v in m.state().items()}
                saved_old = (
                    [None if x is None else x.copy() for x in ctx.old[m]]
                    if isinstance(ctx.old[m], list)
                    else (
                        ctx.old[m].copy()
                        if hasattr(ctx.old[m], "copy")
                        else list(ctx.old[m])
                    )
                )
                saved_seen = (
                    list(m.seen)
                    if hasattr(m, "seen") and isinstance(m.seen, list)
                    else None
                )
                try:
                    self.solver.E.array[:] = e_star_clean
                    if poison_rows.size > 0:
                        self.solver.E.array[poison_rows] = np.nan
                    m.apply(ctx)
                    m_rows = np.asarray(m.rows(), dtype=np.int64)
                    out_vals = np.asarray(self.solver.E.array[m_rows])
                    n_bad = int(np.count_nonzero(~np.isfinite(out_vals)))
                    flagged[m.name] = max(flagged.get(m.name, 0), n_bad)
                finally:
                    self.solver.E.array[:] = e_star_clean
                    m.set_state(saved_state)
                    ctx.old[m] = saved_old
                    if saved_seen is not None:
                        m.seen[:] = saved_seen

            for m in self._e_post:
                m.apply(ctx)
            if self._mpi and self._e_halo:
                self.solver._mpi_communicate(self.solver.E)
            self.n_steps += 1
            for hook in self._after_step:
                hook(self.n_steps)

        return [(m.name, flagged[m.name]) for m in self._e_post]


def module_catalogue() -> dict[str, type]:
    """
    Return ``{cls.name: cls}`` for all built-in step-registry module classes.

    Imports are performed lazily inside this function to avoid circular imports.
    """
    from .beam_fluid import BeamModule
    from .dispersive import DispersiveEModule, DispersiveHModule
    from .gain import GainModule
    from .nonlinear import NonlinearModule
    from .tensor_averaging import TensorModule
    from .tensor_dispersive import NetworkModule
    from .time_varying import TimeVaryingEModule

    classes = (
        DispersiveEModule,
        DispersiveHModule,
        GainModule,
        NonlinearModule,
        TimeVaryingEModule,
        TensorModule,
        NetworkModule,
        BeamModule,
    )
    return {cls.name: cls for cls in classes}


def compat_matrix(modules=None) -> dict[tuple[str, str], str]:
    """
    Build the pairwise and capability compatibility matrix from module declarations.

    Parameters
    ----------
    modules : iterable of StepModule subclasses or instances, optional
        Modules to include. Defaults to ``module_catalogue().values()``.

    Returns
    -------
    dict
        Mapping from ``(name_a, name_b)`` and ``(name_a, capability)`` to
        ``"supported"`` or a non-empty rejection/exclusivity reason string.
    """
    raw = list(module_catalogue().values()) if modules is None else list(modules)
    by_name: dict[str, object] = {}
    for m in raw:
        name = getattr(m, "name", "")
        if name and name not in by_name:
            by_name[name] = m
    mods = list(by_name.values())

    matrix: dict[tuple[str, str], str] = {}
    for i, a in enumerate(mods):
        for b in mods[i:]:
            a_rejects = getattr(a, "rejects", None) or {}
            b_rejects = getattr(b, "rejects", None) or {}
            if a_rejects.get(b.name):
                reason = a_rejects[b.name]
            elif b_rejects.get(a.name):
                reason = b_rejects[a.name]
            elif (
                a is not b
                and getattr(a, "field", None) is not None
                and getattr(a, "field", None) == getattr(b, "field", None)
                and "yield"
                not in (getattr(a, "owner_policy", ""), getattr(b, "owner_policy", ""))
                and "exclusive"
                in (getattr(a, "owner_policy", ""), getattr(b, "owner_policy", ""))
            ):
                n1, n2 = sorted((a.name, b.name))
                reason = (
                    f"exclusive: {n1} and {n2} cannot share "
                    f"{a.field} rows (disjoint rows are supported)"
                )
            else:
                reason = "supported"
            matrix[(a.name, b.name)] = reason
            matrix[(b.name, a.name)] = reason

        a_supports = getattr(a, "supports", None) or {}
        a_backends = getattr(a, "backends", frozenset())
        a_mpi = getattr(a, "mpi", "replica")
        for cap in _ALL_CAPABILITIES:
            if a_supports.get(cap):
                matrix[(a.name, cap)] = a_supports[cap]
            elif cap == "mpi" and a_mpi not in ("replica", "iterative"):
                matrix[(a.name, cap)] = (
                    "mpi='none'" if a_mpi == "none" else f"mpi={a_mpi!r}"
                )
            elif cap == "fused" and "fused" not in a_backends:
                matrix[(a.name, cap)] = "no fused GPU hooks"
            else:
                matrix[(a.name, cap)] = "supported"
    return matrix


def module_label(module: StepModule) -> str:
    """Return a non-empty label for ``module``."""
    return module.name or type(module).__name__


class StepRegistryMixin:
    """Mixin for `SolverFIT3D` providing ``one_step`` and ``_edge_owners`` properties."""

    @property
    def one_step(self):
        """Return the active single-step callable."""
        return self.__dict__["_one_step_callable"]

    @one_step.setter
    def one_step(self, fn):
        self.__dict__["_one_step_callable"] = fn

    @property
    def _edge_owners(self) -> np.ndarray:
        """Return the read-only ``int16`` ownership map for electric field edges."""
        return self.step_registry.owners("E")
