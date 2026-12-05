# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

import time

import h5py
import numpy as np
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0 as mu_0
from tqdm import tqdm

from wakis.plotting import PlotMixinSolver as PlotMixin
from wakis.sources import Beam


def _end_time(src):
    """Time [s] after which a source injects nothing (inf if unknown)."""
    end_time = getattr(src, "end_time", None)
    if end_time is None:
        end_time = getattr(getattr(src, "src_time", None), "end_time", np.inf)
    return end_time


class RoutinesMixin:
    """Run electromagnetic and wakefield simulations for ``SolverFIT3D``.

    Provides the time-stepping routines for field output, plotting, and wake
    calculations, along with their plotting defaults.
    """

    def emsolve(
        self,
        Nt,
        source=None,
        callback=None,
        save=False,
        fields=["E"],
        components=["Abs"],
        save_every=1,
        subdomain=None,
        plot=False,
        plot_every=1,
        use_etd=False,
        plot3d=False,
        monitors=None,
        stop_when_energy_decayed=None,
        stop_condition=None,
        **kwargs,
    ):
        """
        Run the simulation and save the selected field components in HDF5 files for
        every timestep. Each field will be saved in a separate HDF5 file 'Xy.h5'
        where X is the field and y the component.

        Parameters
        ----------
        Nt : int
            Number of timesteps to run.
        source : object or list of objects, optional
            Source object(s) from `sources.py` defining the time-dependent
            excitation. Each should have an update function
            `source.update(solver, t)`.
        monitors : list of objects, optional
            Frequency-domain monitors (e.g. `DFTMonitor`, `FluxMonitor`) updated
            after every timestep with `monitor.update(solver, t)`.
        stop_when_energy_decayed : float or tuple (float, int), optional
            Steady-state energy criterion: stop before `Nt` once all sources
            have ended (their `end_time`) and the total field energy
            (see `field_energy`) has fallen below this fraction of its maximum,
            e.g. 1e-4 for -40 dB. The energy is checked every 50 timesteps, or
            every `check_every` with `(fraction, check_every)`. `self.Nt` is set
            to the number of timesteps run. Default is None (run `Nt` steps).
        stop_condition : callable, optional
            Custom stopping rule called as ``stop_condition(solver, n)`` after
            monitors and the energy check of timestep ``n``. If it returns
            True, ``self.Nt`` is set to ``n + 1`` and the time loop terminates.
            Default is None.
        callback : callable, optional
            Function to call at each timestep as `callback(solver, t)`.
        save : bool, optional
            Flag to enable saving the field in HDF5 format.
        fields : list of str, optional
            3D field magnitude ('E', 'H', or 'J') to save. 'Ex', 'Hy', etc., is also
            accepted and will override the `components` parameter. Default is ['E'].
        components : list of str, optional
            Field component ('x', 'y', 'z', 'Abs') to save. It will be overridden if a
            component is specified in the `field` parameter. Default is ['Abs'].
        save_every : int, optional
            Number of timesteps between saves. Default is 1.
        subdomain : list or None, optional
            Slice [x, y, z] of the domain to be saved. Default is None (full domain).
        plot : bool, optional
            Flag to enable 2D plotting. Default is False.
        plot_every : int, optional
            Number of timesteps between consecutive plots. Default is 1.
        use_etd : bool, optional
            If True, use exponential time differencing. Default is False.
        plot3d : bool, optional
            Flag to enable 3D plotting. Default is False.
        **kwargs
            Keyword arguments to be passed to the Plot2D or Plot3D function.

            Default keyword arguments are provided by
            :meth:`get_plotting_kwargs` for 2D and 3D plots.

        Raises
        ------
        ImportError
            If the hdf5 dependency cannot be imported.

        Dependencies
        -----------
        h5py

        Notes
        -----
        - First-order extrapolating ABC faces are applied within each field update.
        - If `callback` is provided, it is called as `callback(self, t)` at each step.
        - The plotting keyword arguments are merged with defaults for 2D/3D plotting.
        - Fused GPU solvers (``SolverFIT3D(..., fused=True)``) run steps 1 to
          Nt - 1 as CUDA-graph replays when the sources and monitors are fused
          types and no plotting, saving or callback is requested (set
          ``solver.use_graphs = False`` to keep the per-step loop); results are
          identical to the per-step fused loop.
        """
        self.Nt = Nt
        if source is not None:
            self.source = source
        if monitors is not None:
            self.monitors = monitors
        # Times in float64: n * dt in float32 rounds differently under NumPy 1.x and 2.x
        times = np.arange(Nt) * float(self.dt)

        if save:
            hfs = {}
            for field in fields:
                if len(field) == 1:
                    for component in components:
                        hfs[field + component] = h5py.File(
                            field + component + ".h5", "w"
                        )
                else:
                    hfs[field] = h5py.File(field + ".h5", "w")

            for hf in hfs.values():
                hf["x"], hf["y"], hf["z"] = self.x, self.y, self.z
                hf["dx"], hf["dy"], hf["dz"] = (
                    self.dx,
                    self.dy,
                    self.dz,
                )
                hf["t"] = times[::save_every]

            if subdomain is not None:
                xx, yy, zz = subdomain
            else:
                xx, yy, zz = (
                    slice(0, self.Nx),
                    slice(0, self.Ny),
                    slice(0, self.Nz),
                )

        if plot:
            plotkw = {
                "field": "E",
                "component": "z",
                "plane": "ZY",
                "pos": 0.5,
                "cmap": "rainbow",
                "patch_reverse": True,
                "title": "Ez",
                "off_screen": True,
                "interpolation": "spline36",
            }
            plotkw.update(kwargs)

        if plot3d:
            plotkw = {
                "field": "E",
                "component": "z",
                "add_stl": None,
                "stl_opacity": 0.0,
                "stl_colors": "white",
                "title": "Ez",
                "cmap": "jet",
                "clip_box": False,
                "clip_normal": "-y",
                "off_screen": True,
                "zoom": 1.0,
                "nan_opacity": 1.0,
            }

            plotkw.update(kwargs)

        sources = source if isinstance(source, (list, tuple)) else [source]
        sources = [src for src in sources if src is not None]
        monitors = [] if monitors is None else list(monitors)
        post_steps = [src.post_step for src in sources if hasattr(src, "post_step")]
        if stop_when_energy_decayed is not None:
            decay, check_every = (
                (stop_when_energy_decayed, 50)
                if np.isscalar(stop_when_energy_decayed)
                else stop_when_energy_decayed
            )
            t_off = max([_end_time(src) for src in sources], default=0.0)
            energy_max = 0.0

        # Fused GPU solvers: steps 1.. as CUDA graph replays when every
        # per-step operation is device resident (wakis.gpu_fused.FusedLoop)
        graph = (
            getattr(self, "fused", False)
            and getattr(self, "use_graphs", True)
            and stop_condition is None
            and not (save or plot or plot3d or callback is not None)
        )
        if graph:
            from .gpu_fused import FusedLoop

            graph = FusedLoop.supported(self, sources, monitors, post_steps)

        # Time loop
        for n in tqdm(range(Nt), disable=not self.verbose):
            if graph and n == 1:
                loop = FusedLoop(self, sources, monitors, Nt)
                n0 = 1
                while n0 < Nt:
                    if stop_when_energy_decayed is None:
                        n1 = Nt
                    else:  # next energy check after step n1 - 1
                        ce = int(check_every)
                        n1 = min(Nt, -(-n0 // ce) * ce + 1)
                    loop.run(n0, n1)
                    n0 = n1
                    m = n1 - 1
                    if (
                        stop_when_energy_decayed is not None
                        and m % int(check_every) == 0
                    ):
                        energy = self.field_energy()
                        energy_max = max(energy_max, energy)
                        if times[m] > t_off and energy < decay * energy_max:
                            self.Nt = m + 1
                            break
                loop.close()
                break
            for src in sources:
                src.update(self, times[n])

            if save and n % save_every == 0:
                for field in hfs.keys():
                    try:
                        d = getattr(self, field[0])[xx, yy, zz, field[1:]]
                    except AttributeError:
                        raise (
                            f'Component {field} not valid. Input must have a \
                              field ["E", "H", "J"] and a component ["x", "y", "z", "Abs"]'
                        )

                    # Save timestep in HDF5
                    hfs[field]["#" + str(n).zfill(5)] = d

            # Advance
            self.one_step()

            # Lumped elements correct their edges right after the step
            for post_step in post_steps:
                post_step(self, times[n])

            for monitor in monitors:
                monitor.update(self, times[n])

            if stop_when_energy_decayed is not None and n % int(check_every) == 0:
                energy = self.field_energy()
                energy_max = max(energy_max, energy)
                if times[n] > t_off and energy < decay * energy_max:
                    self.Nt = n + 1
                    break

            if stop_condition is not None and stop_condition(self, n):
                self.Nt = n + 1
                break

            # Plot
            if plot and n % plot_every == 0:
                self.plot2D(n=n, **plotkw)

            if plot3d and n % plot_every == 0:
                self.plot3D(n=n, **plotkw)

            # Callback func(solver, t)
            if callback is not None:
                callback(self, times[n])

        # End
        if save:
            for hf in hfs.values():
                hf.close()

    def field_energy(self):
        """
        Total electromagnetic energy in the domain [J].

        W = 1/2 sum(eps E^2 dl dA) + 1/2 sum(mu H^2 dl~ dA~), summed over the
        primary edges (E) and dual edges (H) with their cell volumes. Edges
        inside perfect conductors (ieps = 0) carry no energy.

        Returns
        -------
        float
            Field energy [J], summed over MPI ranks.
        """
        xp = self.E.xp
        ieps = xp.asarray(self.ieps.toarray())
        imu = xp.asarray(self.imu.toarray())
        itA = self.grid.itA.toarray()
        dA = np.divide(1.0, itA, out=np.zeros_like(itA), where=itA != 0)
        vol_E_h = self.grid.L.toarray() * dA
        iA = self.grid.iA.toarray()
        A = np.divide(1.0, iA, out=np.zeros_like(iA), where=iA != 0)
        vol_H_h = self.grid.tL.toarray() * A
        if self.use_mpi and getattr(self, "size", 1) > 1:
            _, z_local = self._mpi_rank_z_slices(self.rank)
            own_z = np.zeros(self.Nz, dtype=bool)
            own_z[z_local] = True
            own_mask = np.broadcast_to(
                own_z[None, None, :, None], (self.Nx, self.Ny, self.Nz, 3)
            ).reshape(-1, order="F")
            vol_E_h = np.where(own_mask, vol_E_h, 0.0)
            vol_H_h = np.where(own_mask, vol_H_h, 0.0)
        vol_E = xp.asarray(vol_E_h)
        vol_H = xp.asarray(vol_H_h)
        eps = xp.where(ieps != 0, 1 / xp.where(ieps != 0, ieps, 1), 0)
        mu = xp.where(imu != 0, 1 / xp.where(imu != 0, imu, 1), 0)
        for g in getattr(self, "_time_varying_groups", ()):
            eps[g["idx"]] = eps_0 * g["eps_eff_current"]
        for g in getattr(self, "_time_varying_h_groups", ()):
            mu[g["idx"]] = mu_0 * g["mu_eff_current"]
        energy = 0.5 * float(
            xp.sum(eps * vol_E * xp.abs(self.E.toarray()) ** 2)
            + xp.sum(mu * vol_H * xp.abs(self.H.toarray()) ** 2)
        )
        if self.use_mpi:
            energy = self.grid.comm.allreduce(energy)
        return energy

    def wakesolve(
        self,
        wakelength=None,
        wake=None,
        callback=None,
        compute_plane="both",
        plot=False,
        plot_func=None,
        plot_from=None,
        plot_every=1,
        plot_until=None,
        save_J=False,
        add_space=None,  # for legacy
        use_field_monitor=False,
        field_monitor=None,
        use_edt=None,  # deprecated
        **kwargs,
    ):
        """
        Run the EM simulation and compute the longitudinal (z) and transverse (x, y)
        wake potential WP(s) and impedance Z(s).

        The `Ez` field is saved every timestep in a subdomain (xtest, ytest, z) around
        the beam trajectory in HDF5 format file `Ez.h5`. The saved x/y coordinates
        are primal nodes; z contains physical primal-edge midpoints, with dz
        their integration lengths. The zero-length terminal edge is excluded.
        Domain boundaries are recovered from the first/last midpoint and dz.
        Ez is saved before advancing at t=n*dt; optional Jz is at t=(n+1/2)*dt.

        The computed results are available as attributes of the WakeSolver object:
            - wake potential: WP (longitudinal), WPx, WPy (transverse) [V/pC]
            - impedance: Z (longitudinal), Zx, Zy (transverse) [Ohm]
            - normalized bunch profile: lambdas (distance) [1/m],
              lambdaf (spectrum) [dimensionless]

        By default, these results are also saved as `.txt` files in the
        WakeSolver results folder. Set `WakeSolver(save=False)` to disable
        txt output.

        Parameters
        ----------
        wakelength : float
            Desired length of the wake in [m] to be computed.

            Maximum simulation time in [s] can be computed from the wakelength
            parameter as:

            .. math::

               t_{max} = t_{inj} + (wakelength + (z_{max}-z_{min}))/c
        wake : object, optional
            `WakeSolver` object containing the information needed to run the wake solver
            calculation. See Wake docstring for more information. Can be passed at
            `Solver` instantiation as parameter too.
        callback : callable, optional
            Function to call at each timestep as `callback(solver, t)`.
        compute_plane : str, optional
            Which planes to compute: 'both', 'longitudinal', or 'transverse'.
            Default is 'both'.
        plot : bool, optional
            Flag to enable 2D plotting. Default is False.
        plot_func: callable, optional
            Plotting function to be called during the timestepping
        plot_from : int, optional
            Timestep to start plotting from. Default is int(self.ti / self.dt).
        plot_every : int, optional
            Number of timesteps between consecutive plots. Default is 1.
        plot_until : int, optional
            Timestep to stop plotting at. Default is Nt.
        save_J : bool, optional
            Flag to enable saving the current J in a different HDF5 file 'Jz.h5'.
        add_space : int, optional
            Legacy support for skip_cells.
        use_field_monitor : bool, optional
            Flag to enable monitoring the field monitor during simulation.
        field_monitor : object, optional
            FieldMonitor class instance.
        use_edt : bool, optional
            Deprecated. If True, use exponential time differencing.
        **kwargs
            Keyword arguments to be passed to the Plot2D function.
            Defaults are provided by :meth:`get_plotting_kwargs`.

        Raises
        ------
        AttributeError
            If the Wake object is not provided.
        ImportError
            If the hdf5 dependency cannot be imported.

        Dependencies
        -----------
        h5py

        Notes
        -----
        - The plotting keyword arguments are merged with defaults for 2D plotting.
        - The wake solver results are available as attributes after the run.
        - If `callback` is provided, it is called as `callback(self, t)` at each step.
        """

        if wake is not None:
            self.wake = wake
        if self.wake is None:
            raise AttributeError(
                "Wake solver information not passed to the solver instantiation"
            )

        if wakelength is None:
            wakelength = self.wake.wakelength

        beam_wavelength = self.wake.v / self.wake.fmax
        cells_per_wavelength = beam_wavelength / np.max(self.dz)
        if cells_per_wavelength < 20 and (not self.use_mpi or self.rank == 0):
            if self.verbose:
                print(
                    f"[!] Beam wavelength spans only {cells_per_wavelength:.1f} longitudinal "
                    "cells; at least 20 are recommended."
                )

        if add_space is not None:  # legacy support
            self.wake.skip_cells = add_space

        # plot params defaults
        if plot_func is None:
            plot_func = self.plot2D  # default plotting function
        if plot:
            plotkw = self.get_plotting_kwargs(plot_func.__name__)
            plotkw.update(kwargs)

        # integration path (test position)
        self.xtest, self.ytest = self.wake.xtest, self.wake.ytest
        self.ixt, self.iyt = (
            np.abs(self.x - self.xtest).argmin(),
            np.abs(self.y - self.ytest).argmin(),
        )
        if compute_plane.lower() == "longitudinal":
            xx, yy = self.ixt, self.iyt
        else:
            n = self.wake.n_transverse_cells
            if not (n <= self.ixt < self.Nx - n and n <= self.iyt < self.Ny - n):
                raise ValueError(
                    "The test position needs neighboring x/y nodes for the transverse wake stencil."
                )
            xx, yy = (
                slice(self.ixt - n, self.ixt + n + 1),
                slice(self.iyt - n, self.iyt + n + 1),
            )

        # Compute simulation time
        self.wake.wakelength = wakelength
        self.ti = self.wake.ti
        self.v = self.wake.v
        # Ez and Jz are longitudinal primal-edge averages, located at edge
        # midpoints. Exclude the zero-length terminal edge from the saved field.
        if self.use_mpi:
            z = 0.5 * (self.Z[:-1] + self.Z[1:])
            dz = np.diff(self.Z)
            zz = slice(0, self.NZ - 1)
        else:
            z = self.tz[1:-1]
            dz = self.dz
            zz = slice(0, self.Nz - 1)

        tmax = (wakelength + self.ti * self.v + np.sum(dz)) / self.v  # [s]
        Nt = int(tmax / self.dt)
        self.tmax, self.Nt = tmax, Nt
        times = np.arange(Nt) * float(self.dt)

        # Add beam source
        beam = Beam(
            q=self.wake.q,
            sigmaz=self.wake.sigmaz,
            beta=self.wake.beta,
            ti=self.wake.ti,
            xsource=self.wake.xsource,
            ysource=self.wake.ysource,
        )

        # hdf5
        self.Ez_file = self.wake.Ez_file
        hf = None  # needed for MPI
        if self.use_mpi:
            if self.rank == 0:
                hf = h5py.File(self.Ez_file, "w")
                hf["x"], hf["y"], hf["z"] = self.x[xx], self.y[yy], z
                hf["dx"], hf["dy"], hf["dz"] = self.dx, self.dy, dz
                hf["t"] = times

                if save_J:
                    hfJ = h5py.File("Jz.h5", "w")
                    hfJ["x"], hfJ["y"], hfJ["z"] = (
                        self.x[xx],
                        self.y[yy],
                        z,
                    )
                    hfJ["dx"], hfJ["dy"], hfJ["dz"] = (
                        self.dx,
                        self.dy,
                        dz,
                    )
                    hfJ["t"] = times + float(self.dt) / 2
        else:
            hf = h5py.File(self.Ez_file, "w")
            hf["x"], hf["y"], hf["z"] = self.x[xx], self.y[yy], z
            hf["dx"], hf["dy"], hf["dz"] = (
                self.dx,
                self.dy,
                dz,
            )
            hf["t"] = times

            if save_J:
                hfJ = h5py.File("Jz.h5", "w")
                hfJ["x"], hfJ["y"], hfJ["z"] = self.x[xx], self.y[yy], z
                hfJ["dx"], hfJ["dy"], hfJ["dz"] = (
                    self.dx,
                    self.dy,
                    dz,
                )
                hfJ["t"] = times + float(self.dt) / 2

        def save_to_h5(self, hf, field, x, y, z, comp, n):
            if self.use_mpi:
                _field = self.mpi_gather(field, x, y, z, comp)
                if self.rank == 0:
                    hf["#" + str(n).zfill(5)] = _field
            else:
                hf["#" + str(n).zfill(5)] = getattr(self, field)[x, y, z, comp]

        if plot_until is None:
            plot_until = Nt
        if plot_from is None:
            plot_from = int(self.ti / self.dt)

        if self.verbose:
            print("Running electromagnetic time-domain simulation...")

        t0 = time.time()
        for n in tqdm(range(Nt), disable=not self.verbose):
            # Initial condition
            beam.update(self, times[n])

            # Save
            save_to_h5(self, hf, "E", xx, yy, zz, "z", n)
            if save_J:
                save_to_h5(self, hfJ, "J", xx, yy, zz, "z", n)

            # Advance
            self.one_step()

            if use_field_monitor and field_monitor is not None:
                field_monitor.update(self.E, self.dt)

            # Plot
            if plot:
                if n % plot_every == 0 and n < plot_until and n > plot_from:
                    plot_func(n=n, **plotkw)
                else:
                    pass

            # Callback func(solver, t)
            if callback is not None:
                callback(self, times[n])

        # End of time loop
        if self.use_mpi:
            if self.rank == 0:
                hf.close()
                if save_J:
                    hfJ.close()

                # Compute wakefield magnitudes is done inside WakeSolver
                self.wake.solve(compute_plane=compute_plane)
        else:
            hf.close()
            if save_J:
                hfJ.close()

            # Compute wakefield magnitudes is done inside WakeSolver
            self.wake.solve(compute_plane=compute_plane)

        # Forward parameters to logger
        self.logger.wakeSolver = self.wake.logger.wakeSolver
        self.logger.wakeSolver["wakelength"] = wakelength
        self.logger.wakeSolver["simulationTime"] = time.time() - t0
        self.logger.save_logs()

    def get_plotting_kwargs(self, name="plot2D"):
        if name == "plot1D":
            plotkw = {
                "field": "E",
                "component": "z",
                "line": "z",
                "pos": [0.8, 0.6, 0.5, 0.4, 0.2],
                "xscale": "linear",
                "yscale": "linear",
                "xlim": None,
                "ylim": None,
                "figsize": [8, 4],
                "title": "plot1D",
                "off_screen": True,
                "colors": [
                    "#5ccfe6",
                    "#fdb6d0",
                    "#ffae57",
                    "#bae67e",
                    "#ffd580",
                    "#a2aabc",
                ],
            }

        elif name == "plot2D":
            plotkw = {
                "field": "E",
                "component": "z",
                "plane": "ZY",
                "pos": 0.5,
                "norm": None,
                "vmin": None,
                "vmax": None,
                "figsize": [8, 4],
                "cmap": "rainbow",
                "patch_alpha": 0.1,
                "patch_reverse": True,
                "add_patch": False,
                "title": "plot2D",
                "off_screen": True,
                "interpolation": "spline36",
                "dpi": 100,
                "return_handles": False,
            }
        elif name == "plot3D":
            plotkw = {
                "field": "E",
                "component": "z",
                "clim": None,
                "hide_solids": None,
                "show_solids": None,
                "add_stl": None,
                "stl_opacity": 0.0,
                "stl_colors": "white",
                "title": "plot3D",
                "cmap": "jet",
                "clip_interactive": True,
                "clip_normal": "-y",
                "clip_box": False,
                "clip_bounds": None,
                "off_screen": True,
                "zoom": 1.0,
                "camera_position": None,
                "nan_opacity": 1.0,
            }
        elif name == "plot3DonSTL":
            plotkw = {
                "field": "E",
                "component": "z",
                "clim": None,
                "cmap": "rainbow",
                "log_scale": False,
                "stl_with_field": list(self.grid.stl_solids.keys())[0],
                "field_opacity": 1.0,
                "tolerance": None,
                "stl_transparent": list(self.grid.stl_solids.keys()),
                "stl_opacity": 0.1,
                "stl_colors": list(self.grid.stl_colors.values()),
                "clip_plane": True,
                "clip_interactive": False,
                "clip_normal": "-y",
                "clip_origin": [0, 0, 0],
                "clip_box": False,
                "clip_bounds": None,
                "title": "plot3DonSTL",
                "off_screen": True,
                "zoom": 1.2,
                "camera_position": None,
            }

        else:
            raise ValueError(
                f"Plotting function {name} not recognized. \n"
                f"Available options are: plot1D, plot2D, plot3D, plot3DonSTL."
            )
        return plotkw
