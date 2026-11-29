---
name: wakis-design-loop
description: Structured electromagnetic simulation and parameter-sweep workflow using the Wakis MCP server (`wakis-mcp`). Use when designing or analyzing waveguides, antennas, photonic slab waveguides, or periodic metasurface unit cells through Wakis templates.
---

# Wakis MCP Design-Loop Guide (R1-R8)

Follow rules R1-R8 whenever setting up, running, or interpreting electromagnetic simulations through the Wakis MCP server (`wakis-mcp`):

- **R1** Start from `list_templates` / `describe_template`; state the goal as numbers with units (band, target |S11|, ...).
- **R2** `build_model`, then `render_plot(kind="mesh")` and read the design values before any run.
- **R3** `preflight` before every run; report memory and time to the user; never try to evade a refusal by shrinking the mesh below the template's documented accuracy (see `wakis://templates/{name}`): say what the user would need (more memory, export) instead.
- **R4** Check convergence before trusting a number: repeat the final design with `cells_per_wavelength` x 1.5 and report the change.
- **R5** Check invariants: passive structures have |S11| <= 1 and power balance <= 1 (lossless: = 1 within the template's documented tolerance); a `stopped_by: step_budget` result is not converged.
- **R6** Separate what the solver computed from what you infer; quote the template's validation notes and limits.
- **R7** Change one or two parameters per step; keep a table of (parameters, key metrics, job_id) for the user.
- **R8** Export or remote runs cost the user money or time: give the estimate and ask before `run(where="remote")`.
