# Chapter 3 · Nonlinear and Time-Varying Materials

Materials whose response depends on the field itself (Kerr $\chi^{(3)}$, second-order $\chi^{(2)}$, delayed Raman
response) or on time ($\varepsilon(t)$, $\sigma(t)$). The tutorials need only Chapters 1–2: plane waves, slabs and
dispersive media. Later chapters revisit these materials in devices: the diamond-waveguide soliton and thin-film
lithium niobate (TFLN) second-harmonic generation in [Chapter 6](../06_guided_waves/README.md), quasi-phase matching
and quasi-BIC second-harmonic generation in [Chapter 7](../07_periodic_structures/README.md), and supercontinuum as a
light source in [Chapter 8](../08_light_sources/README.md).

## Tutorials

- **Tutorial 3.1 · Kerr self-phase modulation** (planned) — intensity-dependent refractive index, nonlinear phase and
  spectral broadening of a pulse in a Kerr medium.
- **Tutorial 3.2 · Second-harmonic generation and Maker fringes** (planned) — $\chi^{(2)}$ slab, phase mismatch and
  Maker fringes, validated against the exact lattice Green-function sum
  ([`studies/chi2-maker/`](../../studies/chi2-maker/)).
- **[Tutorial 3.3 · Raman solitons in diamond: full Maxwell against the GNLSE](03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.ipynb)** ([`soliton_maxwell_gnlse.py`](03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.py)) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.ipynb) — Replicates case A of Melchert et al. (2023) (diamond, 1035 nm, $N = 7$) with sub-cycle FIT Maxwell in a 1D diamond host fitted on the discrete grid dispersion: fission, dispersive wave and Raman self-frequency shift against the GNLSE and field-resolved forward models (FME/BFME); the cycle-averaged 2/3 Raman weight and 1D shock factor; a model ladder as an error budget; exact lattice tests of the Kerr/Raman update and the locked backward field behind the $\Delta n/(2n_0)$ bias of forward models.
- **[Tutorial 3.4 · Time interfaces and photonic time crystals](03-04_time_varying_media/time_varying_media.ipynb)** ([`time_varying_media.py`](03-04_time_varying_media/time_varying_media.py)) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-04_time_varying_media/time_varying_media.ipynb) — Temporal interfaces $\varepsilon_r(t)$, $\sigma(t)$, and flash-ionized Drude plasmas $\omega_p(t)$ (`wakis.time_varying`): integral derivation of $\mathbf{D}$ and $\mathbf{B}$ continuity across a temporal jump, $\mathbf{D}$-conserving FIT leapfrog time centering, Morgenthaler (1958) / Mendonça & Shukla (2002) temporal Fresnel coefficients, frequency conversion $\omega_2 = \omega_1\sqrt{\varepsilon_1/\varepsilon_2}$, energy non-conservation vs. wave-action conservation, photonic time crystals $\varepsilon_r(t) = \bar{\varepsilon}_r(1 + m\cos\Omega t)$ with Floquet/Mathieu momentum band gaps and parametric amplification $\gamma_{\max} \approx m\Omega/8$ (Lyubarov *et al.*, *Science* 2022), and switched-capacitor microwave transmission lines and temporal Fabry–Pérot slabs (Moussa *et al.*, *Nat. Phys.* 2023).
