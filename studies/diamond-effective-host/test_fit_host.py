"""
Integration and mutation tests for the diamond effective 1D Lorentz host fitter and Raman mapping.

Verifies:
- Second-order convergence of ``host_model.k_discrete`` to ``host_model.k_continuous`` as ``dz, dt -> 0``.
- Multi-start fit accuracy, stability, and propagation on ``melchert_fig1``.
- Mutation failure when shifting the IR pole frequency by +2 % (fails ``beta2`` gate).
- Mutation failure when zeroing the UV pole oscillator strength ``delta_eps = 0``.
- Grid-dispersion scaling between ``dz = 25 nm`` and ``dz = 12.5 nm`` versus ``k_continuous``.
- Exactness of the Maxwell-to-GNLSE Raman envelope mapping, ``H_2 = 0`` reduction, and physical
  phonon-line Lorentzian FWHM agreement.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
for _p in (str(STUDY_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402
from scipy.constants import c, nano, pi, tera  # noqa: E402

import diamond_raman  # noqa: E402
import fit_host  # noqa: E402
import host_model  # noqa: E402
import plot_fit  # noqa: E402

DEFAULT_ORDER_RATIO_BOUNDS = (3.0, 5.0)
DEFAULT_IR_MUTATION_FACTOR = 1.0 + fit_host.DEFAULT_TOL_BETA2
DEFAULT_ROUNDTRIP_TOL = 1.0e-12
DEFAULT_FWHM_REL_TOL = fit_host.DEFAULT_TOL_BETA2 / 2.0


@pytest.fixture(scope="module")
def melchert_target() -> dict:
    """Load the Melchert et al. (2023) Fig. 1 dispersion target once per module."""
    return fit_host.load_target("melchert_fig1")


@pytest.fixture(scope="module")
def fitted_melchert_dz25() -> dict:
    """Fit the effective 1D host to ``melchert_fig1`` at ``dz = 25 nm`` on a compact start grid."""
    return fit_host.fit_host(
        "melchert_fig1",
        dz_nm=fit_host.DEFAULT_DZ_NM,
        ir_starts_thz=fit_host.DEFAULT_IR_STARTS_THZ[2:4],
        uv_starts_thz=fit_host.DEFAULT_UV_STARTS_THZ[2:],
        eps_inf_starts=fit_host.DEFAULT_EPS_INF_STARTS[1:2],
        ir_de_starts=fit_host.DEFAULT_IR_DE_STARTS[1:2],
        uv_de_starts=fit_host.DEFAULT_UV_DE_STARTS,
        workers=2,
    )


@pytest.fixture(scope="module")
def fitted_melchert_dz12p5() -> dict:
    """Fit the effective 1D host to ``melchert_fig1`` at ``dz = 12.5 nm`` on the same compact start grid."""
    return fit_host.fit_host(
        "melchert_fig1",
        dz_nm=fit_host.DEFAULT_DZ_NM / 2.0,
        ir_starts_thz=fit_host.DEFAULT_IR_STARTS_THZ[2:4],
        uv_starts_thz=fit_host.DEFAULT_UV_STARTS_THZ[2:],
        eps_inf_starts=fit_host.DEFAULT_EPS_INF_STARTS[1:2],
        ir_de_starts=fit_host.DEFAULT_IR_DE_STARTS[1:2],
        uv_de_starts=fit_host.DEFAULT_UV_DE_STARTS,
        workers=2,
    )


def test_host_model_second_order_convergence(
    ratio_bounds: tuple[float, float] = DEFAULT_ORDER_RATIO_BOUNDS,
) -> None:
    """
    Verify that ``k_discrete -> k_continuous`` at second order as ``dz, dt -> 0`` at fixed Courant number.

    For a single-pole lossless Lorentz host evaluated at the pump frequency, halving ``dz`` (and ``dt``
    at fixed Courant factor) reduces ``|k_discrete - k_continuous|`` by a factor in ``[3, 5]``.
    """
    ms = fit_host.load_material_sources()
    w0 = 2.0 * pi * c / (float(ms["pump_case_A"]["wavelength_nm"]) * nano)

    single_pole_host = {
        "eps_inf": float(fit_host.DEFAULT_EPS_INF_STARTS[1]),
        "poles": [
            {
                "delta_eps": float(fit_host.DEFAULT_IR_DE_STARTS[1]),
                "omega_0_rad_s": float(
                    2.0 * pi * fit_host.DEFAULT_IR_STARTS_THZ[2] * tera
                ),
                "gamma_rad_s": 0.0,
            }
        ],
    }

    dz_coarse = fit_host.DEFAULT_DZ_NM * nano
    dxt_coarse = fit_host.DEFAULT_DX_TRANSVERSE_NM * nano
    dt_coarse = host_model.grid_dt(dz_coarse, dxt_coarse, fit_host.DEFAULT_COURANT)

    dz_fine = dz_coarse / 2.0
    dxt_fine = dxt_coarse / 2.0
    dt_fine = host_model.grid_dt(dz_fine, dxt_fine, fit_host.DEFAULT_COURANT)

    k_cont = float(host_model.k_continuous(single_pole_host, w0))
    k_disc_coarse = float(
        host_model.k_discrete(single_pole_host, w0, dz_coarse, dt_coarse)
    )
    k_disc_fine = float(host_model.k_discrete(single_pole_host, w0, dz_fine, dt_fine))

    err_coarse = abs(k_disc_coarse - k_cont)
    err_fine = abs(k_disc_fine - k_cont)
    assert err_fine > 0.0
    ratio = err_coarse / err_fine
    assert ratio_bounds[0] <= ratio <= ratio_bounds[1], (
        f"Expected second-order convergence ratio in {ratio_bounds}, got {ratio:.6f}"
    )


def test_fit_melchert_fig1_passes(fitted_melchert_dz25: dict) -> None:
    """
    Verify that the reduced-grid fit on ``melchert_fig1`` is stable, propagating, and passes ``check_fit``.
    """
    assert fitted_melchert_dz25["stable"] is True
    assert fitted_melchert_dz25["propagating"] is True
    chk = fit_host.check_fit(fitted_melchert_dz25)
    assert chk["passed"] is True, (
        f"Expected check_fit to pass, failed with: {chk['reasons']}"
    )
    assert fitted_melchert_dz25["zdw"]["target_differs_from_reference"] is True


def test_mutation_ir_pole_shift_fails_beta2(
    fitted_melchert_dz25: dict,
    melchert_target: dict,
    ir_freq_scale: float = DEFAULT_IR_MUTATION_FACTOR,
) -> None:
    """
    Mutation test: multiplying the IR pole frequency by 1.02 must cause ``check_fit`` to fail on ``beta2``.
    """
    mutated_host = copy.deepcopy(fitted_melchert_dz25["host"])
    ir_poles = [
        p
        for p in mutated_host["poles"]
        if p["omega_0_rad_s"] < fitted_melchert_dz25["pump"]["omega_0_rad_s"]
    ]
    assert len(ir_poles) >= 1
    ir_poles[0]["omega_0_rad_s"] = float(ir_poles[0]["omega_0_rad_s"]) * float(
        ir_freq_scale
    )

    eval_mut = fit_host.evaluate_host(
        mutated_host, melchert_target, fitted_melchert_dz25["grid"]
    )
    chk = fit_host.check_fit(eval_mut)
    assert chk["passed"] is False, (
        "Expected check_fit to fail after +2% IR pole frequency shift."
    )
    assert any("beta2" in reason for reason in chk["reasons"]), (
        f"Expected failure reason to include beta2, got {chk['reasons']}"
    )


def test_mutation_uv_pole_zero_delta_eps_fails(
    fitted_melchert_dz25: dict,
    melchert_target: dict,
) -> None:
    """
    Mutation test: setting the UV pole ``delta_eps`` to 0 must cause ``check_fit`` to fail.
    """
    mutated_host = copy.deepcopy(fitted_melchert_dz25["host"])
    uv_poles = [
        p
        for p in mutated_host["poles"]
        if p["omega_0_rad_s"] > fitted_melchert_dz25["pump"]["omega_0_rad_s"]
    ]
    assert len(uv_poles) >= 1
    uv_poles[0]["delta_eps"] = 0.0

    eval_mut = fit_host.evaluate_host(
        mutated_host, melchert_target, fitted_melchert_dz25["grid"]
    )
    chk = fit_host.check_fit(eval_mut)
    assert chk["passed"] is False, (
        "Expected check_fit to fail when UV pole delta_eps is set to 0."
    )
    assert any(
        ("beta2" in r) or ("beta3" in r) or ("zdw" in r.lower()) for r in chk["reasons"]
    ), f"Expected failure on beta2, beta3, or ZDW, got {chk['reasons']}"


def test_discrete_vs_continuous_grid_dispersion_shrinks_with_dz(
    fitted_melchert_dz25: dict,
    fitted_melchert_dz12p5: dict,
) -> None:
    """
    Verify that evaluating the ``dz = 25 nm`` discrete fit with ``k_continuous`` changes pump ``beta2``
    by more than the ``dz = 12.5 nm`` discrete fit does.
    """
    b2_d_25 = float(fitted_melchert_dz25["pump"]["discrete"]["beta2"])
    b2_c_25 = float(fitted_melchert_dz25["pump"]["continuous"]["beta2"])
    b2_d_12p5 = float(fitted_melchert_dz12p5["pump"]["discrete"]["beta2"])
    b2_c_12p5 = float(fitted_melchert_dz12p5["pump"]["continuous"]["beta2"])

    diff_cont_vs_disc_25 = abs(b2_c_25 - b2_d_25)
    diff_cont_vs_disc_12p5 = abs(b2_c_12p5 - b2_d_12p5)
    diff_disc_12p5_vs_25 = abs(b2_d_12p5 - b2_d_25)

    assert diff_cont_vs_disc_25 > diff_cont_vs_disc_12p5
    assert diff_cont_vs_disc_25 > diff_disc_12p5_vs_25
    assert (
        fitted_melchert_dz25["discrete_vs_continuous"]["pump_rel_diff"]
        > fitted_melchert_dz12p5["discrete_vs_continuous"]["pump_rel_diff"]
    )


def test_diamond_raman_mapping_and_phonon_fwhm(
    fitted_melchert_dz25: dict,
    roundtrip_tol: float = DEFAULT_ROUNDTRIP_TOL,
    fwhm_rel_tol: float = DEFAULT_FWHM_REL_TOL,
) -> None:
    """
    Verify the diamond Raman envelope mapping, ``H_2 = 0`` limit, and ``phonon_line`` numerical FWHM.
    """
    raman_res = diamond_raman.compute_diamond_raman(host_json=fitted_melchert_dz25)
    ms = fit_host.load_material_sources()
    f_r_source = float(ms["raman_melchert"]["f_R"])

    for v_name in ("melchert", "phonon_line"):
        v_data = raman_res["variants"][v_name]
        mapping = v_data["envelope_mapping"]
        h2_c = complex(
            v_data["H_R_2omega0"]["continuous"]["real"],
            v_data["H_R_2omega0"]["continuous"]["imag"],
        )
        f_mx = float(mapping["f_maxwell"])
        f_env_rec = diamond_raman.envelope_f_from_maxwell_f(f_mx, h2=h2_c)
        assert abs(f_env_rec - f_r_source) <= float(roundtrip_tol)

        # With H2 forced to 0, mapping reduces to 3 * f / (2 + f)
        f_mx_h2_zero = diamond_raman.solve_maxwell_f(f_r_source, h2=0.0)
        expected_h2_zero = (3.0 * f_r_source) / (2.0 + f_r_source)
        assert abs(f_mx_h2_zero - expected_h2_zero) <= float(roundtrip_tol)
        assert abs(float(mapping["f_maxwell_without_h2"]) - expected_h2_zero) <= float(
            roundtrip_tol
        )

    ph_data = raman_res["variants"]["phonon_line"]
    tau_2_ph = float(ph_data["tau_2_s"])
    fwhm_lor_thz = (1.0 / (pi * tau_2_ph)) / tera
    fwhm_num_thz = float(ph_data["numerical_fwhm_thz"])
    rel_err_fwhm = abs(fwhm_num_thz - fwhm_lor_thz) / fwhm_lor_thz
    assert rel_err_fwhm < float(fwhm_rel_tol), (
        f"Expected phonon_line numerical FWHM within {fwhm_rel_tol} of 1/(pi*tau_2), got {rel_err_fwhm:.6g}"
    )


def test_plot_fit_smoke(fitted_melchert_dz25: dict, tmp_path: Path) -> None:
    """Smoke test that ``plot_fit`` generates ``fig_host_beta2`` and ``fig_raman_diamond`` without error."""
    png_b2, pdf_b2 = plot_fit.plot_host_beta2([fitted_melchert_dz25], tmp_path)
    png_r, pdf_r = plot_fit.plot_raman_diamond(tmp_path)
    for path in (png_b2, pdf_b2, png_r, pdf_r):
        assert path.exists()
        assert path.stat().st_size > 0
