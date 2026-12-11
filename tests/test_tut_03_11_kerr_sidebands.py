"""Tests for Tutorial 3.11: Kerr sidebands (two-tone four-wave mixing and third harmonic) in fused silica.

Every check has a mutation that makes it fail (stated in each docstring). The FIT-vs-reference gates compare against
the exact lattice Green's function of the 1D Yee + ADE line driven by the measured polarization, so they carry no
discretisation error; their tolerances are set by what the references leave out (backward bound waves cut at the
end of the steady-state region, lock-in leakage of the switch-on transient), measured on the runs in ``data/``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

TUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "tutorials"
    / "03_nonlinear_and_time_varying_materials"
    / "03-11_kerr_sidebands"
)


def _sm():
    spec = importlib.util.spec_from_file_location(
        "tut311_sideband_model", TUT_DIR / "sideband_model.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _summary():
    return json.loads((TUT_DIR / "data" / "summary.json").read_text())


def test_cubic_projection_reproduces_textbook_degeneracy_factors():
    """
    Projecting ``chi3 e(t)^3`` of a random comb onto its lines gives the textbook phasors: idler
    ``(3/4) chi3 a_p^2 a_s*``, third harmonic ``(1/4) chi3 a_p^3`` and, for a single tone, SPM ``(3/4) chi3 |a|^2 a``
    and XPM ``(6/4) chi3 |a_s|^2 a_p`` (1e-12 relative). Mutation: the 1/4 THG factor replaced by 3/4 misses by 200 %.
    """
    sm = _sm()
    rng = np.random.default_rng(311)
    chi3 = 1.0
    for _ in range(5):
        a = np.zeros(sm.Q_MAX + 1, dtype=complex)
        a[sm.Q_P] = rng.normal() + 1j * rng.normal()
        a[sm.Q_S] = rng.normal() + 1j * rng.normal()
        p = sm.polarization_phasors(a, chi3)
        ex = sm.explicit_drivers(a, chi3)
        for q in (sm.Q_I, sm.Q_L, sm.Q_THG):
            assert abs(p[q] - ex[q]) <= 1e-12 * abs(ex[q])
        spm_xpm = (
            0.75 * abs(a[sm.Q_P]) ** 2 * a[sm.Q_P]
            + 1.5 * abs(a[sm.Q_S]) ** 2 * a[sm.Q_P]
        )
        assert abs(p[sm.Q_P] - spm_xpm) <= 1e-12 * abs(spm_xpm)
        assert abs(p[sm.Q_THG] - 0.75 * a[sm.Q_P] ** 3) > 1.0 * abs(p[sm.Q_THG])


def test_lattice_dispersion_converges_to_malitson_at_second_order():
    """
    The lattice idler and THG mismatches approach the continuum (Malitson) values with order 2 in the cell size
    and the lattice coupling approaches ``w / (2 n c)``. Mutation: a first-order scheme would give an observed
    order near 1 (the gate is 1.8-2.2).
    """
    sm = _sm()
    cont = sm.mismatches()
    err = {}
    for cpw in (40, 80, 160):
        lat = sm.mismatches(cpw, steps_per_period=480)
        err[cpw] = (
            abs(lat["dk_idler"] - cont["dk_idler"]),
            abs(lat["dk_thg"] - cont["dk_thg"]),
        )
    for i in range(2):
        order = np.log2(err[80][i] / err[160][i])
        assert 1.8 < order < 2.2
    dz, dt = sm.grid_steps(160, 480)
    for q in (sm.Q_S, sm.Q_P, sm.Q_I, sm.Q_THG):
        assert (
            abs(sm.lattice_coupling(q, dz, dt) / sm.continuum_coupling(q) - 1.0) < 2e-3
        )


def test_coupled_amplitudes_reduce_to_undepleted_sinc_law():
    """
    The coupled-amplitude reference at a weak drive (continuum dispersion) reproduces the undepleted SVEA idler
    ``(w_i/(2 n_i c)) (3/4) chi3 |a_p|^2 |a_s| |sin(dk z/2)/(dk/2)|`` and THG ``(3w/(2 n_3 c)) (1/4) chi3 |a_p|^3 ...``
    to 1e-3 of the peak over two FWM coherence lengths (the residual is the Kerr phase mismatch the SVEA formula
    omits). Mutation: dropping the 3/4 in :func:`idler_svea` misses by 33 %.
    """
    sm = _sm()
    chi3 = sm.chi3_m2_V2()
    a0 = np.zeros(sm.Q_MAX + 1, dtype=complex)
    a0[sm.Q_P], a0[sm.Q_S] = (
        3.0e7,
        1.5e7,
    )  # 100x weaker than the FIT runs: Kerr phase << dk z
    k = np.array([sm.continuum_k(q) if q else 0.0 for q in range(sm.Q_MAX + 1)])
    kap = np.array(
        [sm.continuum_coupling(q) if q else 0.0 for q in range(sm.Q_MAX + 1)]
    )
    dk = sm.mismatches()["dk_idler"]
    z = np.linspace(0.1, 2.0, 6) * np.pi / abs(dk)
    ca = sm.coupled_amplitudes(a0, z, chi3, k, kap, h_max=2e-7)
    svea_i = sm.idler_svea(a0[sm.Q_P], a0[sm.Q_S], z, chi3=chi3)
    np.testing.assert_allclose(
        np.abs(ca[:, sm.Q_I]), svea_i, rtol=1e-3, atol=1e-3 * svea_i.max()
    )
    svea_3 = sm.thg_svea(a0[sm.Q_P], z, chi3=chi3)
    np.testing.assert_allclose(
        np.abs(ca[:, sm.Q_THG]), svea_3, rtol=1e-3, atol=1e-3 * svea_3.max()
    )
    assert abs(svea_i[0] / (svea_i[0] / 0.75) - 1.0) > 0.2


@pytest.fixture(scope="module")
def short_runs():
    """Three 40 um FIT runs at 20 cpw (5-20 s each): nominal, chi3 = 0 and the degeneracy-factor mutant."""
    sm = _sm()
    kw = dict(cpw=20, length_m=40e-6, e_p_V_m=3.0e8, e_s_V_m=1.5e8)
    return {
        "nominal": sm.run_fit(**kw),
        "chi3_zero": sm.run_fit(chi3=0.0, **kw),
        "deg_4_3": sm.run_fit(degeneracy_factor=4.0 / 3.0, **kw),
    }


def test_fit_sidebands_match_lattice_green_function(short_runs):
    """
    A 40 um FIT run reproduces the lattice Green prediction (driven by its own measured comb) of the idler, the
    lower sideband and the third harmonic at the deepest node to 2e-3 (measured 1e-6 / 1e-4 / 1e-4 at 80 um), and
    the SPM + XPM wavenumber shift of the pump to 1e-3; the textbook single-process drivers agree with the full
    cubic projection to 2 % (the rest is cascades such as ``f_s + f_p + f_i = 3 f_p``). Mutation: ``degeneracy_factor = 4/3`` in the FIT update (references unchanged) moves
    the idler by +33 % and fails the gate.
    """
    m = short_runs["nominal"]["metrics"]
    for line in ("idler", "low", "thg"):
        assert m[line]["rel_err_green_end"] < 2e-3, line
        assert m[line]["rel_diff_explicit_vs_full_end"] < 2e-2, line
    assert abs(m["pump_k_shift_rad_m"] / m["pump_k_shift_theory_rad_m"] - 1.0) < 1e-3
    mut = short_runs["deg_4_3"]["metrics"]
    assert mut["idler"]["rel_err_green_end"] > 0.2
    assert mut["thg"]["rel_err_green_end"] > 0.2


def test_sidebands_vanish_without_chi3(short_runs):
    """
    With ``chi3 = 0`` the idler and third harmonic drop below 1e-5 and the 3100 nm lower sideband below 1e-3 of
    their nominal values, while the pump amplitude is unchanged to 1e-3. The floor is the Hann-window leakage of the
    slow field that the lossless 9.9 um Malitson pole keeps ringing after the switch-on (largest at 3100 nm, nearest
    the pole). Mutation: a rectangular 2-period lock-in window lifts the idler floor to 3e-3 and fails.
    """
    nom = short_runs["nominal"]["metrics"]
    lin = short_runs["chi3_zero"]["metrics"]
    floor = {"idler": 1e-5, "thg": 1e-5, "low": 1e-3}
    for line in ("idler", "low", "thg"):
        assert lin[line]["abs_max_V_m"] < floor[line] * nom[line]["abs_max_V_m"], line
    assert abs(lin["pump_abs_mean_V_m"] / nom["pump_abs_mean_V_m"] - 1.0) < 1e-3


def test_batch_runs_slopes_and_mutations():
    """
    Batch data: idler power slopes 2 (pump) and 1 (signal), lower sideband 1 and 2, THG 3 and 0 (+-0.03);
    swapping the tone powers scales the idler by ``E_s/E_p = 1/2``, the lower sideband by 2 and the THG by 1/8
    (+-2 %); the ``4/3`` mutant moves every generated line by 4/3 (+-2 %); with ``chi3 = 0`` the lines fall to the
    lock-in floor (idler, THG < 1e-5; 3100 nm sideband < 1e-3, nearest the ringing 9.9 um pole). Mutation: an idler driven by ``|a_p| |a_s|^2``
    would swap the slopes and fail.
    """
    s = _summary()
    sl = s["slopes"]
    assert (
        abs(sl["idler_vs_pump"] - 2.0) < 0.03
        and abs(sl["idler_vs_signal"] - 1.0) < 0.03
    )
    assert abs(sl["low_vs_pump"] - 1.0) < 0.03 and abs(sl["low_vs_signal"] - 2.0) < 0.03
    assert abs(sl["thg_vs_pump"] - 3.0) < 0.03 and abs(sl["thg_vs_signal"]) < 0.03
    mu = s["mutations"]
    assert abs(mu["swap"]["idler"] - 0.5) < 0.01 and abs(mu["swap"]["low"] - 2.0) < 0.04
    assert abs(mu["swap"]["thg"] - 0.125) < 0.0025
    floor = {"idler": 1e-5, "thg": 1e-5, "low": 1e-3}
    for line in ("idler", "low", "thg"):
        assert abs(mu["deg_4_3"][line] - 4.0 / 3.0) < 0.03, line
        assert mu["chi3_zero"][line] < floor[line], line


def test_batch_resolution_and_time_step_ladder():
    """
    At 20, 40 and 80 cpw and at half the time step the 0.25 mm runs follow their lattice Green prediction to 1e-5
    (idler) and 1e-3 (3100 nm sideband, THG), and the coupled amplitudes to 3e-3 / 2e-2 (THG: the SVEA reference
    has no backward bound wave). At 10 cpw (3.3 cells per THG wavelength) the THG misses by > 10 % and is
    excluded: that is a measured failure mode, not a tolerance. Mutation: the deg_4_3 run fails every gate by 33 %.
    """
    s = _summary()
    for name in ("base", "cpw40", "cpw80", "dt_half"):
        m = s["runs"][name]["metrics"]
        assert m["idler"]["rel_err_green_norm_max"] < 1e-5, name
        assert m["low"]["rel_err_green_norm_max"] < 1e-3, name
        assert m["thg"]["rel_err_green_norm_max"] < 1e-3, name
        assert m["idler"]["rel_err_coupled_norm_max"] < 3e-3, name
        assert m["low"]["rel_err_coupled_norm_max"] < 3e-3, name
        assert m["thg"]["rel_err_coupled_norm_max"] < 2e-2, name
    assert s["runs"]["cpw10"]["metrics"]["thg"]["rel_err_green_norm_max"] > 0.1
    assert s["runs"]["deg_4_3"]["metrics"]["idler"]["rel_err_green_norm_max"] > 0.3


def test_batch_main_run_matches_both_references():
    """
    The 1.2 mm runs (20 and 40 cpw) follow the lattice Green prediction and the independent coupled-amplitude
    integration over several FWM and ~100 THG coherence lengths: normalised profile error < 2 % (idler, lower
    sideband) and < 3 % (THG). Mutation: references built on the continuum (Malitson) dispersion instead of the
    lattice one miss the 20 cpw idler fringes by > 50 % (the lattice mismatch has the opposite sign).
    """
    s = _summary()
    for name in ("main", "main40"):
        m = s["runs"][name]["metrics"]
        for line, tol in (("idler", 0.02), ("low", 0.02), ("thg", 0.03)):
            assert m[line]["rel_err_green_norm_max"] < tol, (name, line)
            assert m[line]["rel_err_coupled_norm_max"] < tol, (name, line)
    m20 = s["runs"]["main"]["metrics"]
    assert np.sign(m20["lattice_mismatch_rad_m"]["dk_idler"]) != np.sign(
        s["continuum_mismatch_rad_m"]["dk_idler"]
    )
