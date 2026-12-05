### Diamond production run (25 nm host, Melchert Raman)

| Quantity | Value | Source file |
| :--- | :--- | :--- |
| Pump wavelength $\lambda_0$ | 1035.0 nm | `data/diamond/host_melchert_fig1_discrete_dz25nm.json` |
| Pulse duration $t_0$ | 20.0 fs | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Soliton order $N$ | 7.0274 | `data/diamond/diamond_raman_host_melchert_fig1_discrete_dz25nm.json` |
| Dispersion length $L_D$ | 3.0989 mm | `data/diamond/diamond_raman_host_melchert_fig1_discrete_dz25nm.json` |
| Phase index $n_0$ | 1.806724 | `data/diamond/host_melchert_fig1_discrete_dz25nm.json` |
| Group index $n_g$ | 1.917937 | `data/diamond/host_melchert_fig1_discrete_dz25nm.json` |
| GVD $\beta_2$ | -129.08 $\mathrm{fs^2/mm}$ | `data/diamond/host_melchert_fig1_discrete_dz25nm.json` |
| Lower ZDW | 841.00 nm | `data/diamond/host_melchert_fig1_discrete_dz25nm.json` |
| Longitudinal cell size $\Delta z$ | 25.0 nm | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Time step $\Delta t$ | 0.07501 fs | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Courant number | 0.90 | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Grid cells $N_z$ | 12505 | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Periodic box length $L$ | 312.625 µm (0.312625 mm) | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Box multiple $L / (v_g t_0)$ | 100 | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Number of passes | 10 | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Steps per pass | 26665 | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Total steps | 255885 | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Envelope Raman fraction $f_R$ | 0.20 | `data/diamond/diamond_raman_host_melchert_fig1_discrete_dz25nm.json` |
| Maxwell Raman fraction $f_{\mathrm{Maxwell}}$ | 0.272553 | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Raman time constant $\tau_1$ | 4.00 fs | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Raman damping time $\tau_2$ | 5.70 fs | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Kerr susceptibility $\chi^{(3)}$ | 1.0427e-21 $\mathrm{m^2/V^2}$ | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Launch peak electric field $E_0$ | 3.6538 GV/m (3.6538e+09 V/m) | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |
| Probe distances | [0.261, 0.573, 0.886, 1.198, 1.511, 1.824, 2.136, 2.449, 2.762] mm | `data/diamond/prod_comparison_metrics.json` |
| Total wall time | 1209.79 s | `data/diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json` |

### Table 1: Controlled-Host Periodic-Box Maxwell and GNLSE Discretization Parameters by Pulse Duration $T_0$

| Parameter | Symbol [Unit] | $T_0 = 15\;\mathrm{fs}$ | $T_0 = 30\;\mathrm{fs}$ | $T_0 = 60\;\mathrm{fs}$ |
| :--- | :--- | :---: | :---: | :---: |
| Longitudinal cell size | $\Delta z$ [nm] | 25.0 | 25.0 | 25.0 |
| Time step (1D Courant $S_{1\mathrm{D}} = 0.8994$) | $\Delta t$ [fs] | 0.07501 | 0.07501 | 0.07501 |
| Cells per medium wavelength | $\lambda_{\mathrm{med}}/\Delta z$ [-] | 39.97 | 39.97 | 39.97 |
| Longitudinal grid cells | $N_z$ [-] | 1309 | 2618 | 5236 |
| Transverse grid cells and pitch | $N_x \times N_y$, $\Delta x_\perp$ [µm] | 1$\times$1 (1.0) | 1$\times$1 (1.0) | 1$\times$1 (1.0) |
| Periodic box length | $L_{\mathrm{dom}}$ [µm] | 32.725 | 65.450 | 130.900 |
| Effective box width in pulse durations | $L_{\mathrm{dom}}/(v_g T_0)$ [-] | 23.78 | 23.78 | 23.78 |
| Dispersion length | $L_D = T_0^2/|\beta_2|$ [µm] | 10.908 | 43.631 | 174.525 |
| Box length in dispersion lengths | $L_{\mathrm{dom}}/L_D$ [-] | 3.000 | 1.500 | 0.750 |
| Number of periodic box transits | $N_{\mathrm{passes}}$ [-] | 4 | 8 | 16 |
| Total propagation distance | $Z_{\mathrm{tot}}/L_D$ ($Z_{\mathrm{tot}}$ [µm]) | 12.00 (130.9) | 12.00 (523.6) | 12.00 (2094.4) |
| Steps per pass / total Maxwell steps | $N_{\mathrm{steps,pass}} / N_{\mathrm{steps}}$ [-] | 4755 / 22110 | 9510 / 83859 | 19020 / 319875 |
| Launch peak intensity ($N = 1$) | $I_0$ [$\mathrm{W/m^2}$] | 7.257e+14 | 1.814e+14 | 4.536e+13 |
| Launch peak electric field | $E_0$ [MV/m] | 603.76 | 301.88 | 150.94 |
| Probe coordinate | $z_{\mathrm{probe}}$ [µm] | 10.912 | 21.812 | 43.637 |
| GNLSE time window and grid size | $T_w$ [ps], $N_T$ [-] | 1.00, 16384 | 1.00, 16384 | 1.00, 16384 |
| Maxwell wall time ($M_0$, $f_R = 0$) | $t_{\mathrm{wall},M_0}$ [s] | 8.27 | 51.27 | 449.54 |
| Maxwell wall time ($M_1$, $f_R = 0.18$) | $t_{\mathrm{wall},M_1}$ [s] | 8.57 | 54.98 | 461.74 |

### Table 2: Controlled-Host Lorentz–Kerr–Raman Material and Mapped GNLSE Parameters

| Parameter | Symbol | Value | Unit |
| :--- | :--- | :---: | :---: |
| High-frequency background permittivity | $\varepsilon_\infty$ | 3.9375 | - |
| Lorentz pole oscillator strength | $\Delta\varepsilon$ | 3.0000 | - |
| Lorentz resonance frequency | $f_p$ | 120.00 | THz |
| Carrier frequency | $f_0$ | 200.00 | THz |
| Vacuum carrier wavelength | $\lambda_0$ | 1.49896 | µm |
| Phase refractive index at $f_0$ | $n_0 = n(f_0)$ | 1.5000 | - |
| Group index at $f_0$ (discrete / continuous) | $n_g(f_0)$ | 3.26716 / 3.25781 | - |
| Group velocity at $f_0$ (discrete) | $v_g(f_0)$ | 9.175922e+07 | m/s |
| GVD at $f_0$ (discrete / continuous) | $\beta_2(f_0)$ | -2.06274e-23 / -2.06323e-23 | $\mathrm{s^2/m}$ |
| GVD at $f_0$ in waveguide units (discrete / continuous) | $\beta_2(f_0)$ | -20627.43 / -20632.34 | $\mathrm{fs^2/mm}$ |
| Third-order Kerr susceptibility | $\chi^{(3)}$ | 2.400e-19 | $\mathrm{m^2/V^2}$ |
| Nonlinear refractive index | $n_2$ | 3.01384e-17 | $\mathrm{m^2/W}$ |
| Nonlinear coefficient | $\gamma$ | 1.26331e-10 | $\mathrm{W^{-1}m^{-1}}$ |
| Nominal Maxwell Raman fraction | $f_R$ | 0.1800 | - |
| Raman response time constants | $\tau_1, \tau_2$ | 12.20, 32.00 | fs |
| Mapped GNLSE effective Raman fraction | $f_{R,\mathrm{eff}} = 2f_R/(3-f_R)$ | 0.127660 | - |
| Mapped GNLSE nonlinear scale | $\gamma_{\mathrm{scale}} = 1 - f_R/3$ | 0.9400 | - |
| Spectral centroid analysis band | $[f_{\min}, f_{\max}]$ | $[120, 300]$ | THz |
