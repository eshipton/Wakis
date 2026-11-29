# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Case definitions, registry, gates and pre-registered predictions of the
cross-solver RF benchmark suite (`wakis.benchmarks.rf`).

Cases hold only physical problem definitions (geometry in SI units, materials,
frequency band, quantity of interest, reference metadata, accuracy gate, target
thresholds, and resolution ladder). Every numerical solver choice belongs to
the solver arms (`wakis.benchmarks.rf.arms`).
"""

import json
from dataclasses import dataclass

import numpy as np
from scipy.constants import c as c0

from ...analytic.pec_sphere import pec_sphere_coefficients, pec_sphere_rcs_m2
from ...analytic.rect_waveguide import (
    inductive_post_s_params,
    inductive_post_uncertainty,
    te10_slab_s_params,
)
from .metrics import rcs_error_db, s_error_abs

SUITE_VERSION = "0.1"

SCORED = ("sphere-rcs", "wr90-slab", "wr90-post")

PREDICTIONS = {
    "P1": (
        "sphere-rcs, wakis-cart-conformal: reaches 0.5 dB at or before "
        "15 cells per radius; error about first order."
    ),
    "P2": (
        "sphere-rcs, wakis-cart-staircase: does not reach 0.5 dB on the "
        "ladder (radius error O(h), sigma ~ a^6 at the Rayleigh end)."
    ),
    "P3": (
        "wr90-slab: error about second order in h (grid dispersion); "
        "0.05 reached at or before 31 cells across a."
    ),
    "P4": (
        "wr90-post: conformal reaches 0.05 at or before 46 cells across a; "
        "staircase is worse at equal resolution and about first order."
    ),
    "P5": "wr90-empty: error <= 0.05 from 20 cells across a.",
    "P6": (
        "the largest RCS dB error of a converging arm sits near the first "
        "minimum of the Mie curve, not at the Rayleigh end."
    ),
}

__all__ = [
    "PREDICTIONS",
    "RF_CASES",
    "SCORED",
    "SUITE_VERSION",
    "RFCase",
    "get_rf_case",
    "list_rf_cases",
]

_REF_VALUE_CACHE = {}
_REF_UNC_CACHE = {}


def _gate_pass(error, gate):
    """Return True when a finite error meets the gate (error <= gate)."""
    return bool(np.isfinite(error) and error <= gate)


@dataclass(frozen=True)
class RFCase:
    """
    Immutable definition of an RF benchmark case.

    Attributes
    ----------
    name : str
        Case identifier.
    status : {'active', 'control', 'staged'}
        Whether the case is scored (`'active'`), a solver-floor check
        (`'control'`), or registered for a later milestone (`'staged'`).
    kind : {'rcs', 'sparams'}
        Observable category.
    description : str
        Concise physical description of the problem.
    geometry : dict or None
        Physical geometry parameters in SI units (``None`` for staged cases).
    materials : dict
        Material definitions.
    freqs_hz : tuple of float
        Exact evaluation frequencies [Hz].
    qoi : dict
        Quantity-of-interest specification (ports, polarisation, conventions).
    reference : dict
        Reference solution metadata (``kind``, ``function``, ``citation``).
    metric : str
        Primary error metric name (``'rcs_max_abs_db'`` or ``'s_max_abs'``).
    gate : float or None
        Pre-registered accuracy gate (``None`` for staged cases).
    targets : tuple of float
        Accuracy targets ``(gate, ...)`` for ladder analysis.
    ladder : tuple of int
        Resolution ladder (coarse to fine).
    resolution_label : str
        Description of the resolution parameter.
    """

    name: str
    status: str
    kind: str
    description: str
    geometry: dict | None
    materials: dict
    freqs_hz: tuple
    qoi: dict
    reference: dict
    metric: str
    gate: float | None
    targets: tuple
    ladder: tuple
    resolution_label: str

    def to_dict(self):
        """
        Return a plain JSON-serialisable dictionary describing the case.

        Returns
        -------
        dict
            Plain dictionary suitable for ``json.dumps`` and the external-tool
            ``case.json`` protocol.
        """
        data = {
            "suite_version": SUITE_VERSION,
            "name": self.name,
            "status": self.status,
            "kind": self.kind,
            "description": self.description,
            "geometry": self.geometry,
            "materials": self.materials,
            "freqs_hz": [float(f) for f in self.freqs_hz],
            "qoi": self.qoi,
            "reference": self.reference,
            "metric": self.metric,
            "gate": float(self.gate) if self.gate is not None else None,
            "targets": [float(t) for t in self.targets],
            "ladder": [int(q) for q in self.ladder],
            "resolution_label": self.resolution_label,
        }
        return json.loads(json.dumps(data))

    def reference_values(self):
        """
        Compute (and cache) the independent reference spectrum over ``freqs_hz``.

        Returns
        -------
        dict
            ``{'rcs_m2': ndarray}`` for RCS cases or
            ``{'s11': ndarray, 's21': ndarray}`` for S-parameter cases.

        Raises
        ------
        ValueError
            If the case status is ``'staged'``.
        """
        if self.status == "staged":
            raise ValueError("staged")
        if self.name not in _REF_VALUE_CACHE:
            freqs = np.asarray(self.freqs_hz, dtype=float)
            if self.name == "sphere-rcs":
                rcs = pec_sphere_rcs_m2(self.geometry["radius_m"], freqs)
                _REF_VALUE_CACHE[self.name] = {"rcs_m2": rcs}
            elif self.name == "wr90-empty":
                s11, s21 = te10_slab_s_params(
                    self.geometry["a_m"],
                    1.0,
                    0.0,
                    freqs,
                    self.geometry["l_ref_m"],
                )
                _REF_VALUE_CACHE[self.name] = {"s11": s11, "s21": s21}
            elif self.name == "wr90-slab":
                s11, s21 = te10_slab_s_params(
                    self.geometry["a_m"],
                    self.materials["slab"]["eps_r"],
                    self.geometry["thickness_m"],
                    freqs,
                    self.geometry["l_ref_m"],
                )
                _REF_VALUE_CACHE[self.name] = {"s11": s11, "s21": s21}
            elif self.name == "wr90-post":
                s11, s21 = inductive_post_s_params(
                    self.geometry["a_m"],
                    self.geometry["radius_m"],
                    freqs,
                    self.geometry["l_ref_m"],
                    x0_m=self.geometry["x0_m"],
                )
                _REF_VALUE_CACHE[self.name] = {"s11": s11, "s21": s21}
            else:
                raise KeyError(f"No reference implementation for case {self.name!r}.")
        out = _REF_VALUE_CACHE[self.name]
        return {k: v.copy() for k, v in out.items()}

    def reference_uncertainty(self):
        """
        Return the numerical uncertainty of the reference solution in the case metric units.

        Must be at most ``gate / 100`` (Decision D1).

        Returns
        -------
        float
            Reference uncertainty [dB for RCS, dimensionless for S-parameters].

        Raises
        ------
        ValueError
            If the case status is ``'staged'``.
        """
        if self.status == "staged":
            raise ValueError("staged")
        if self.name not in _REF_UNC_CACHE:
            freqs = np.asarray(self.freqs_hz, dtype=float)
            if self.name == "sphere-rcs":
                a_m = self.geometry["radius_m"]
                xs = 2.0 * np.pi * freqs * a_m / c0
                q0 = []
                q1 = []
                for x in xs:
                    a0, b0 = pec_sphere_coefficients(float(x))
                    n0 = np.arange(1, a0.size + 1)
                    q0.append(
                        np.abs(np.sum((2 * n0 + 1) * (-1.0) ** n0 * (a0 - b0))) ** 2
                        / x**2
                    )
                    a1, b1 = pec_sphere_coefficients(float(x), n_terms=a0.size + 10)
                    n1 = np.arange(1, a1.size + 1)
                    q1.append(
                        np.abs(np.sum((2 * n1 + 1) * (-1.0) ** n1 * (a1 - b1))) ** 2
                        / x**2
                    )
                _REF_UNC_CACHE[self.name] = rcs_error_db(
                    np.asarray(q0) * np.pi * a_m**2,
                    np.asarray(q1) * np.pi * a_m**2,
                )
            elif self.name in ("wr90-empty", "wr90-slab"):
                ref = self.reference_values()
                pwr = np.abs(np.abs(ref["s11"]) ** 2 + np.abs(ref["s21"]) ** 2 - 1.0)
                _REF_UNC_CACHE[self.name] = float(np.max(pwr))
            elif self.name == "wr90-post":
                _REF_UNC_CACHE[self.name] = inductive_post_uncertainty(
                    self.geometry["a_m"],
                    self.geometry["radius_m"],
                    freqs,
                    self.geometry["l_ref_m"],
                    x0_m=self.geometry["x0_m"],
                )
            else:
                raise KeyError(f"No uncertainty implementation for {self.name!r}.")
        return float(_REF_UNC_CACHE[self.name])

    def evaluate(self, result):
        """
        Evaluate a solver arm's output dictionary against the case reference and gate.

        Parameters
        ----------
        result : dict
            For ``kind == 'rcs'``: ``rcs_m2`` of shape ``(n_freq,)`` and
            optional ``rcs_xpol_m2``.
            For ``kind == 'sparams'``: complex ``s11`` and ``s21`` of shape
            ``(n_freq,)`` at the case reference planes.

        Returns
        -------
        dict
            ``metric``, ``error``, ``error_unit``, ``gate``, ``gate_pass``,
            ``target_pass``, ``argmax_freq_hz``, ``reference_uncertainty``,
            ``diagnostics``, and ``spectra``.

        Raises
        ------
        ValueError
            If the case is ``'staged'`` or the result arrays have the wrong shape.
        RuntimeError
            If ``reference_uncertainty() > gate / 100``.
        """
        if self.status == "staged":
            raise ValueError("staged")
        ref_unc = self.reference_uncertainty()
        if ref_unc > self.gate / 100.0:
            raise RuntimeError(
                f"Case {self.name!r} reference uncertainty {ref_unc:.3e} exceeds "
                f"gate / 100 = {self.gate / 100.0:.3e}."
            )
        freqs = np.asarray(self.freqs_hz, dtype=float)
        ref = self.reference_values()

        if self.kind == "rcs":
            if "rcs_m2" not in result:
                raise ValueError("RCS result dict must contain 'rcs_m2'.")
            rcs = np.asarray(result["rcs_m2"], dtype=float)
            if rcs.shape != freqs.shape:
                raise ValueError(
                    f"Expected rcs_m2 shape {freqs.shape}, got {rcs.shape}."
                )
            ref_rcs = ref["rcs_m2"]
            error = rcs_error_db(rcs, ref_rcs)
            if np.isfinite(error):
                err_curve = np.abs(10.0 * np.log10(rcs / ref_rcs))
                argmax_freq_hz = float(freqs[int(np.argmax(err_curve))])
                err_list = [float(v) for v in err_curve]
                rcs_list = [float(v) for v in rcs]
            else:
                argmax_freq_hz = float(freqs[0])
                err_list = [
                    float(abs(10.0 * np.log10(v / r)))
                    if (np.isfinite(v) and v > 0.0)
                    else None
                    for v, r in zip(rcs, ref_rcs)
                ]
                rcs_list = [float(v) if np.isfinite(v) else None for v in rcs]

            xpol_db = None
            if result.get("rcs_xpol_m2") is not None:
                xpol = np.asarray(result["rcs_xpol_m2"], dtype=float)
                if xpol.shape != freqs.shape:
                    raise ValueError(
                        f"Expected rcs_xpol_m2 shape {freqs.shape}, got {xpol.shape}."
                    )
                if np.all(np.isfinite(xpol)) and np.max(xpol) > 0.0:
                    xpol_db = float(10.0 * np.log10(np.max(xpol) / np.max(ref_rcs)))

            gate_pass = _gate_pass(error, self.gate)
            target_pass = {f"{t:g}": bool(_gate_pass(error, t)) for t in self.targets}
            return {
                "metric": self.metric,
                "error": float(error),
                "error_unit": "dB",
                "gate": float(self.gate),
                "gate_pass": gate_pass,
                "target_pass": target_pass,
                "argmax_freq_hz": argmax_freq_hz,
                "reference_uncertainty": float(ref_unc),
                "diagnostics": {"xpol_db": xpol_db},
                "spectra": {
                    "freq_hz": [float(f) for f in freqs],
                    "rcs_m2": rcs_list,
                    "rcs_ref_m2": [float(v) for v in ref_rcs],
                    "err_db": err_list,
                },
            }

        if self.kind == "sparams":
            if "s11" not in result or "s21" not in result:
                raise ValueError(
                    "S-parameter result dict must contain 's11' and 's21'."
                )
            s11 = np.asarray(result["s11"], dtype=complex)
            s21 = np.asarray(result["s21"], dtype=complex)
            if s11.shape != freqs.shape or s21.shape != freqs.shape:
                raise ValueError(
                    f"Expected s11, s21 shape {freqs.shape}, got "
                    f"{(s11.shape, s21.shape)}."
                )
            s11_ref = ref["s11"]
            s21_ref = ref["s21"]
            error = s_error_abs(s11, s21, s11_ref, s21_ref)
            if np.isfinite(error):
                err_curve = np.maximum(np.abs(s11 - s11_ref), np.abs(s21 - s21_ref))
                argmax_freq_hz = float(freqs[int(np.argmax(err_curve))])
                power_balance_max = float(
                    np.max(np.abs(np.abs(s11) ** 2 + np.abs(s21) ** 2 - 1.0))
                )
                err_list = [float(v) for v in err_curve]
                s11_re = [float(v.real) for v in s11]
                s11_im = [float(v.imag) for v in s11]
                s21_re = [float(v.real) for v in s21]
                s21_im = [float(v.imag) for v in s21]
            else:
                argmax_freq_hz = float(freqs[0])
                power_balance_max = float("inf")
                err_list = [None] * freqs.size
                s11_re = [float(v.real) if np.isfinite(v) else None for v in s11]
                s11_im = [float(v.imag) if np.isfinite(v) else None for v in s11]
                s21_re = [float(v.real) if np.isfinite(v) else None for v in s21]
                s21_im = [float(v.imag) if np.isfinite(v) else None for v in s21]

            gate_pass = _gate_pass(error, self.gate)
            target_pass = {f"{t:g}": bool(_gate_pass(error, t)) for t in self.targets}
            return {
                "metric": self.metric,
                "error": float(error),
                "error_unit": "abs",
                "gate": float(self.gate),
                "gate_pass": gate_pass,
                "target_pass": target_pass,
                "argmax_freq_hz": argmax_freq_hz,
                "reference_uncertainty": float(ref_unc),
                "diagnostics": {"power_balance_max": power_balance_max},
                "spectra": {
                    "freq_hz": [float(f) for f in freqs],
                    "s11_real": s11_re,
                    "s11_imag": s11_im,
                    "s21_real": s21_re,
                    "s21_imag": s21_im,
                    "s11_ref_real": [float(v.real) for v in s11_ref],
                    "s11_ref_imag": [float(v.imag) for v in s11_ref],
                    "s21_ref_real": [float(v.real) for v in s21_ref],
                    "s21_ref_imag": [float(v.imag) for v in s21_ref],
                    "err_abs": err_list,
                },
            }

        raise ValueError(f"Unsupported case kind {self.kind!r}.")


def _build_cases():
    a_sphere = 0.05
    x_sphere = np.round(np.linspace(0.5, 3.0, 26), 12)
    freqs_sphere = tuple(float(x * c0 / (2.0 * np.pi * a_sphere)) for x in x_sphere)

    a_wr90 = 22.86e-3
    b_wr90 = 10.16e-3
    l_ref_wr90 = 0.020
    freqs_wr90 = tuple(float(f) for f in np.linspace(8.2e9, 12.4e9, 43))
    wr90_ladder = (13, 20, 31, 46, 61)
    wr90_targets = (0.05, 0.02, 0.01)
    wr90_qoi = {
        "quantity": "S11, S21",
        "mode": "TE10",
        "port1_z_m": -l_ref_wr90,
        "port2_z_m": l_ref_wr90,
        "time_convention": "exp(+j w t)",
    }

    cases = [
        RFCase(
            name="sphere-rcs",
            status="active",
            kind="rcs",
            description=(
                "PEC sphere of radius 0.05 m in vacuum under +z plane-wave "
                "incidence (E along x), monostatic co-polarised backscatter RCS."
            ),
            geometry={
                "shape": "sphere",
                "radius_m": a_sphere,
                "center_m": [0.0, 0.0, 0.0],
                "incidence_direction": "+z",
                "incident_polarization": "x",
                "Size_parameters_ka": [float(x) for x in x_sphere],
            },
            materials={"sphere": "pec", "background": {"eps_r": 1.0, "mu_r": 1.0}},
            freqs_hz=freqs_sphere,
            qoi={
                "quantity": "rcs_m2",
                "polarization": "co-pol (x)",
                "direction": "backscatter (theta=pi, phi=0)",
                "time_convention": "exp(+j w t)",
            },
            reference={
                "kind": "analytic",
                "function": "wakis.analytic.pec_sphere:pec_sphere_rcs_m2",
                "citation": "BohrenHuffman1983",
            },
            metric="rcs_max_abs_db",
            gate=0.5,
            targets=(0.5, 0.2, 0.1),
            ladder=(6, 8, 11, 15, 21),
            resolution_label="cells_per_radius",
        ),
        RFCase(
            name="wr90-empty",
            status="control",
            kind="sparams",
            description=(
                "Empty WR-90 PEC rectangular waveguide section between "
                "z = -20 mm and z = +20 mm (port/dispersion floor control)."
            ),
            geometry={
                "guide": "WR-90",
                "a_m": a_wr90,
                "b_m": b_wr90,
                "l_ref_m": l_ref_wr90,
                "obstacle": None,
            },
            materials={"walls": "pec", "fill": {"eps_r": 1.0, "mu_r": 1.0}},
            freqs_hz=freqs_wr90,
            qoi=wr90_qoi,
            reference={
                "kind": "analytic",
                "function": "wakis.analytic.rect_waveguide:te10_slab_s_params",
                "citation": "Marcuvitz1951",
            },
            metric="s_max_abs",
            gate=0.05,
            targets=wr90_targets,
            ladder=wr90_ladder,
            resolution_label="cells_across_a",
        ),
        RFCase(
            name="wr90-slab",
            status="active",
            kind="sparams",
            description=(
                "Lossless dielectric slab (eps_r = 2.5, thickness 12 mm) "
                "filling the full WR-90 cross-section, centred at z = 0."
            ),
            geometry={
                "guide": "WR-90",
                "a_m": a_wr90,
                "b_m": b_wr90,
                "l_ref_m": l_ref_wr90,
                "obstacle": "slab",
                "thickness_m": 0.012,
                "z_faces_m": [-0.006, 0.006],
            },
            materials={
                "walls": "pec",
                "background": {"eps_r": 1.0, "mu_r": 1.0},
                "slab": {"eps_r": 2.5, "mu_r": 1.0},
            },
            freqs_hz=freqs_wr90,
            qoi=wr90_qoi,
            reference={
                "kind": "analytic",
                "function": "wakis.analytic.rect_waveguide:te10_slab_s_params",
                "citation": "Marcuvitz1951",
            },
            metric="s_max_abs",
            gate=0.05,
            targets=wr90_targets,
            ladder=wr90_ladder,
            resolution_label="cells_across_a",
        ),
        RFCase(
            name="wr90-post",
            status="active",
            kind="sparams",
            description=(
                "Full-height circular PEC inductive post (radius 1.5 mm) "
                "centred at x = a/2, z = 0 in WR-90."
            ),
            geometry={
                "guide": "WR-90",
                "a_m": a_wr90,
                "b_m": b_wr90,
                "l_ref_m": l_ref_wr90,
                "obstacle": "cylinder",
                "axis": "y",
                "radius_m": 1.5e-3,
                "x0_m": 0.5 * a_wr90,
                "z0_m": 0.0,
            },
            materials={
                "walls": "pec",
                "background": {"eps_r": 1.0, "mu_r": 1.0},
                "post": "pec",
            },
            freqs_hz=freqs_wr90,
            qoi=wr90_qoi,
            reference={
                "kind": "semi-analytic-mas",
                "function": "wakis.analytic.rect_waveguide:inductive_post_s_params",
                "citation": "Leviatan1983",
            },
            metric="s_max_abs",
            gate=0.05,
            targets=wr90_targets,
            ladder=wr90_ladder,
            resolution_label="cells_across_a",
        ),
    ]

    staged_specs = [
        (
            "microstrip-line",
            "sparams",
            "Uniform microstrip transmission line (staged; Hammerstad-Jensen sanity bound only).",
            "HammerstadJensen1980",
        ),
        (
            "hairpin-filter",
            "sparams",
            "Planar coupled-line hairpin bandpass filter (staged).",
            "HammerstadJensen1980",
        ),
        (
            "patch-antenna",
            "sparams",
            "Rectangular microstrip patch antenna on a standard substrate (staged).",
            "HammerstadJensen1980",
        ),
        (
            "patch-thin-substrate",
            "sparams",
            "Rectangular microstrip patch antenna on a 0.1 mm substrate (staged).",
            "HammerstadJensen1980",
        ),
    ]
    for name, kind, desc, cite in staged_specs:
        cases.append(
            RFCase(
                name=name,
                status="staged",
                kind=kind,
                description=desc,
                geometry=None,
                materials={},
                freqs_hz=(),
                qoi={},
                reference={"kind": "staged", "function": "", "citation": cite},
                metric="s_max_abs",
                gate=None,
                targets=(),
                ladder=(),
                resolution_label="",
            )
        )

    return {c.name: c for c in cases}


RF_CASES = _build_cases()


def list_rf_cases(status=None):
    """
    List registered RF benchmark case names, optionally filtered by status.

    Parameters
    ----------
    status : {'active', 'control', 'staged'} or None, optional
        If provided, return only cases with ``case.status == status``.

    Returns
    -------
    list of str
        Case names in registry order.
    """
    if status is None:
        return list(RF_CASES.keys())
    return [name for name, c in RF_CASES.items() if c.status == status]


def get_rf_case(name):
    """
    Look up an :class:`RFCase` by name.

    Parameters
    ----------
    name : str
        Case name.

    Returns
    -------
    RFCase

    Raises
    ------
    KeyError
        If ``name`` is not in ``RF_CASES``.
    """
    try:
        return RF_CASES[name]
    except KeyError:
        raise KeyError(
            f"Unknown RF benchmark case {name!r}; available: {list(RF_CASES)}"
        ) from None
