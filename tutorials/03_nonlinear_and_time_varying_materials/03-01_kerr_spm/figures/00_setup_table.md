| Category | Item | Specification |
| :--- | :--- | :--- |
| Domain | 1D periodic box | 1 × 1 × 15270 cells, L_box = 406.1 µm (10 v_g T0) |
| Discretization | Δz, Δt | Δz = 26.59 nm (40 cells/λ at ω0), cΔt/Δz = 0.9, Δt = 79.8 as |
| Boundary | x, y, z | periodic (plane wave; the pulse wraps around the box) |
| Material | host | ε∞ = 1.5, lossless Lorentz Δε = 0.6 at 300 nm; n0 = 1.4572, n_g = 1.4738 |
| Material | Kerr | χ3 = 2.00e-19 m²/V², n2 = 2.661e-17 m²/W, instantaneous, Newton per-edge update |
| Source | initial condition | forward Gaussian, λ0 = 1550 nm, T0 = 200 fs, E^0/H^-1/2/pole state from the discrete dispersion relation |
| Monitor | probe | E_x(t) after L = 0.9000 mm, one box period |
| Variation | intensity sweep | φ_max = 0.5π … 4.5π (Agrawal Fig. 4.2 values), linear reference run |
| Variation | mutations | χ3 × 4/3 (drop the 3/4) and −χ3 at φ = 2.5π |
| Variation | convergence | 16, 20, 28, 40, 56, 80 cells/λ at φ = 2.5π |
| Variation | dispersive case | T0 = 40 fs, φ = 2.5π |
