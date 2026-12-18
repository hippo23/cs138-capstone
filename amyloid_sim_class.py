import time
import numpy as np
import nibabel as nib
import tempfile
import os
import zipfile
import io
import matplotlib.pyplot as plt
from compute_explicit_spread_step import (
    compute_explicit_ftcs_step,
    compute_explicit_ftcs_step_slope,
)
from compute_implicit_spread_step import (
    compute_implicit_conjugate_gradient,
    compute_implicit_gauss_seidel,
    compute_implicit_jacobian,
)
from scipy.ndimage import gaussian_filter as np_gaussian_filter
from amyloid_helpers import harmonic_mean_8_corners, get_array_module

try:
    import cupy as _cp
    from cupyx.scipy.ndimage import gaussian_filter

    _cp.random.seed(24)
except ImportError:
    _cp = np

np.random.seed(24)


class AmyloidSimulation:
    def __init__(
        self,
        valid_mask,
        fiber,
        seed_mask,
        wm_mask,
        gm_mask,
        max_seed_value=0.05,
        min_seed_value=0.001,
        wm_ext=1.5,
        wm_axn=3.0,
        wm_alpha=0.6,
        gm_ext=1.5,
        gm_axn=0.0,
        gm_alpha=0.3,
        stability_factor=0.6,
        target_time=1.0,
        gpu=False,
        save_frames=[],
    ):
        """
        Parameters:
        -----------
        valid_mask : numpy.ndarray : Mask indicating valid areas for simulation
        seed_mask : numpy.ndarray : Mask indicating seeding region.
        fiber : numpy.ndarray : 3D array storing normalized direction of fibers for all matter in the brain.
        wm_mask : numpy.ndarray : Mask indicating all valid white matter.
        gm_mask : numpy.ndarray : Mask indicating all valid gray matter.
        min_seed_value : float : minimum initial concentration within seeding region
        max_seed_value : float : maximum initiial concentration within seeding region
        wm_ext : float : Extracellular diffusion for white matter
        wm_axn : float : Axonal transportation for white matter
        wm_alpha : float : Growth rate for white matter
        gm_ext : float : Extracellular diffusion for gray matter
        gm_axn : float : Axonal transportation for gray matter
        gm_alpha : float : Growth rate for gray matter
        stability_factor : float : Factor to reduce timestep (0-1) for stability control
        target_time : float : Target simulation time (seconds)
        gpu : bool : Whether to compute using GPU or CPU
        """

        if gpu:
            self.xp = _cp
        else:
            self.xp = np

        self.valid_mask = valid_mask.astype(bool)
        self.biomarker_maximum = self.xp.sum(valid_mask)
        self.fiber = fiber
        self.wm_mask = wm_mask
        self.gm_mask = gm_mask

        self.c = self.xp.zeros(self.valid_mask.shape, dtype=self.xp.float32)
        noise = self.xp.random.uniform(
            min_seed_value, max_seed_value, size=self.valid_mask.shape
        )

        if gpu:
            noise = gaussian_filter(noise, sigma=2.0)
        else:
            noise = np_gaussian_filter(noise, sigma=2.0)

        self.c[seed_mask] = noise[seed_mask]

        self.wm_ext = float(wm_ext)  # cm^2 / year
        self.wm_axn = float(wm_axn)  # cm^2 / year
        self.wm_alpha = float(wm_alpha)  # year^(-1)
        self.gm_ext = float(gm_ext)  # cm^2 / year
        self.gm_axn = float(gm_axn)  # cm^2 / year
        self.gm_alpha = float(gm_alpha)  # year^(-1)

        print(
            f"WM: Extracellular Diffusion {self.wm_ext} cm^2 / year; Axonal Transport {self.wm_axn} cm^2 / year; Growth Rate: {self.wm_alpha} / year"
        )
        print(
            f"GM: Extracellular Diffusion {self.gm_ext} cm^2 / year; Axonal Transport {self.gm_axn} cm^2 / year; Growth Rate: {self.gm_alpha} / year"
        )

        self.stability_factor = float(stability_factor)
        self.target_time = float(target_time)

        self.dx = 0.1
        self.dy = 0.1
        self.dz = 0.1

        # we pre-compute the diffusion matrix used in calculation, as this is a heavy computation step.
        print("PRE-PROCESSING DIFFUSION MATRIX...")
        ext_diff = self.xp.zeros(self.c.shape, dtype=self.xp.float32)
        ext_diff[self.wm_mask] = self.wm_ext
        ext_diff[self.gm_mask] = self.gm_ext
        ext_diff[~self.valid_mask] = 0.0

        dir_outer_prod = self.fiber[..., :, None] * self.fiber[..., None, :]
        axonal_diff = self.xp.zeros(self.c.shape + (3, 3), dtype=self.xp.float32)
        axonal_diff[self.wm_mask] = self.wm_axn * dir_outer_prod[self.wm_mask]
        axonal_diff[self.gm_mask] = self.gm_axn * dir_outer_prod[self.gm_mask]

        # NOTE: Just the axonal diffusion.
        axonal_diff[~self.valid_mask] = 0.0
        diffusion = ext_diff[..., None, None] * self.xp.eye(3) + axonal_diff
        diffusion_pad = self.xp.pad(
            diffusion, pad_width=((1, 1), (1, 1), (1, 1), (0, 0), (0, 0)), mode="edge"
        )

        # NOTE: This is the calculation of the axonal diffusion matrix for the 8 quadrants (refer to eq. (6) and (8) in the documentation).
        self.diff_ppp = harmonic_mean_8_corners(
            diffusion_pad[1:-1, 1:-1, 1:-1],
            diffusion_pad[1:-1, 1:-1, 2:],
            diffusion_pad[1:-1, 2:, 1:-1],
            diffusion_pad[1:-1, 2:, 2:],
            diffusion_pad[2:, 1:-1, 1:-1],
            diffusion_pad[2:, 1:-1, 2:],
            diffusion_pad[2:, 2:, 1:-1],
            diffusion_pad[2:, 2:, 2:],
        )
        self.diff_mpp = harmonic_mean_8_corners(
            diffusion_pad[:-2, 1:-1, 1:-1],
            diffusion_pad[:-2, 1:-1, 2:],
            diffusion_pad[:-2, 2:, 1:-1],
            diffusion_pad[:-2, 2:, 2:],
            diffusion_pad[1:-1, 1:-1, 1:-1],
            diffusion_pad[1:-1, 1:-1, 2:],
            diffusion_pad[1:-1, 2:, 1:-1],
            diffusion_pad[1:-1, 2:, 2:],
        )
        self.diff_pmp = harmonic_mean_8_corners(
            diffusion_pad[1:-1, :-2, 1:-1],
            diffusion_pad[1:-1, :-2, 2:],
            diffusion_pad[1:-1, 1:-1, 1:-1],
            diffusion_pad[1:-1, 1:-1, 2:],
            diffusion_pad[2:, :-2, 1:-1],
            diffusion_pad[2:, :-2, 2:],
            diffusion_pad[2:, 1:-1, 1:-1],
            diffusion_pad[2:, 1:-1, 2:],
        )
        self.diff_ppm = harmonic_mean_8_corners(
            diffusion_pad[1:-1, 1:-1, :-2],
            diffusion_pad[1:-1, 1:-1, 1:-1],
            diffusion_pad[1:-1, 2:, :-2],
            diffusion_pad[1:-1, 2:, 1:-1],
            diffusion_pad[2:, 1:-1, :-2],
            diffusion_pad[2:, 1:-1, 1:-1],
            diffusion_pad[2:, 2:, :-2],
            diffusion_pad[2:, 2:, 1:-1],
        )
        self.diff_mmp = harmonic_mean_8_corners(
            diffusion_pad[:-2, :-2, 1:-1],
            diffusion_pad[:-2, :-2, 2:],
            diffusion_pad[:-2, 1:-1, 1:-1],
            diffusion_pad[:-2, 1:-1, 2:],
            diffusion_pad[1:-1, :-2, 1:-1],
            diffusion_pad[1:-1, :-2, 2:],
            diffusion_pad[1:-1, 1:-1, 1:-1],
            diffusion_pad[1:-1, 1:-1, 2:],
        )
        self.diff_mpm = harmonic_mean_8_corners(
            diffusion_pad[:-2, 1:-1, :-2],
            diffusion_pad[:-2, 1:-1, 1:-1],
            diffusion_pad[:-2, 2:, :-2],
            diffusion_pad[:-2, 2:, 1:-1],
            diffusion_pad[1:-1, 1:-1, :-2],
            diffusion_pad[1:-1, 1:-1, 1:-1],
            diffusion_pad[1:-1, 2:, :-2],
            diffusion_pad[1:-1, 2:, 1:-1],
        )
        self.diff_pmm = harmonic_mean_8_corners(
            diffusion_pad[1:-1, :-2, :-2],
            diffusion_pad[1:-1, :-2, 1:-1],
            diffusion_pad[1:-1, 1:-1, :-2],
            diffusion_pad[1:-1, 1:-1, 1:-1],
            diffusion_pad[2:, :-2, :-2],
            diffusion_pad[2:, :-2, 1:-1],
            diffusion_pad[2:, 1:-1, :-2],
            diffusion_pad[2:, 1:-1, 1:-1],
        )
        self.diff_mmm = harmonic_mean_8_corners(
            diffusion_pad[:-2, :-2, :-2],
            diffusion_pad[:-2, :-2, 1:-1],
            diffusion_pad[:-2, 1:-1, :-2],
            diffusion_pad[:-2, 1:-1, 1:-1],
            diffusion_pad[1:-1, :-2, :-2],
            diffusion_pad[1:-1, :-2, 1:-1],
            diffusion_pad[1:-1, 1:-1, :-2],
            diffusion_pad[1:-1, 1:-1, 1:-1],
        )

        print("DONE PRE-PROCESSING DIFFUSION MATRIX...")

        max_diff = max(self.wm_ext + self.wm_axn, self.gm_ext + self.gm_axn)
        self.dt = self.stability_factor / (
            2.0 * max_diff * (1.0 / self.dx**2 + 1.0 / self.dy**2 + 1.0 / self.dz**2)
            + max(self.wm_alpha, self.gm_alpha)
        )

        print(f"\u0394t = {self.dt}")
        self.current_step = 0

        # extra stuff for saving results
        self.save_frames = save_frames
        self.activation_threshold = 0.95
        self.activation_time = self.xp.full(
            self.c.shape, self.xp.nan, dtype=self.xp.float64
        )

    def explicit_ftcs(self):
        self.c = compute_explicit_ftcs_step(
            self.c,
            self.valid_mask,
            self.wm_mask,
            self.gm_mask,
            self.wm_alpha,
            self.gm_alpha,
            self.diff_ppp,
            self.diff_mpp,
            self.diff_pmp,
            self.diff_ppm,
            self.diff_mmp,
            self.diff_mpm,
            self.diff_pmm,
            self.diff_mmm,
            self.dx,
            self.dy,
            self.dz,
            self.dt,
        )

    def runge_kutta(self):
        # NOTE: I'm not sure if this is the correct way, but I'm pretty sure Runge-Kutta is just the
        # same step but weighed four times with slightly different c.
        k1 = compute_explicit_ftcs_step_slope(
            self.c,
            self.valid_mask,
            self.wm_mask,
            self.gm_mask,
            self.wm_alpha,
            self.gm_alpha,
            self.diff_ppp,
            self.diff_mpp,
            self.diff_pmp,
            self.diff_ppm,
            self.diff_mmp,
            self.diff_mpm,
            self.diff_pmm,
            self.diff_mmm,
            self.dx,
            self.dy,
            self.dz,
            self.dt,
        )

        rk2_c = self.c + 0.5 * self.dt * k1

        k2 = compute_explicit_ftcs_step_slope(
            rk2_c,
            self.valid_mask,
            self.wm_mask,
            self.gm_mask,
            self.wm_alpha,
            self.gm_alpha,
            self.diff_ppp,
            self.diff_mpp,
            self.diff_pmp,
            self.diff_ppm,
            self.diff_mmp,
            self.diff_mpm,
            self.diff_pmm,
            self.diff_mmm,
            self.dx,
            self.dy,
            self.dz,
            self.dt,
        )

        rk3_c = self.c + 0.5 * self.dt * k2

        k3 = compute_explicit_ftcs_step_slope(
            rk3_c,
            self.valid_mask,
            self.wm_mask,
            self.gm_mask,
            self.wm_alpha,
            self.gm_alpha,
            self.diff_ppp,
            self.diff_mpp,
            self.diff_pmp,
            self.diff_ppm,
            self.diff_mmp,
            self.diff_mpm,
            self.diff_pmm,
            self.diff_mmm,
            self.dx,
            self.dy,
            self.dz,
            self.dt,
        )

        rk4_c = self.c + self.dt * k3

        k4 = compute_explicit_ftcs_step_slope(
            rk4_c,
            self.valid_mask,
            self.wm_mask,
            self.gm_mask,
            self.wm_alpha,
            self.gm_alpha,
            self.diff_ppp,
            self.diff_mpp,
            self.diff_pmp,
            self.diff_ppm,
            self.diff_mmp,
            self.diff_mpm,
            self.diff_pmm,
            self.diff_mmm,
            self.dx,
            self.dy,
            self.dz,
            self.dt,
        )

        self.c = self.c + (self.dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    def implicit_euler(self, method=0):
        if method == 0:
            self.c = compute_implicit_jacobian(
                self.c,
                self.valid_mask,
                self.wm_mask,
                self.gm_mask,
                self.wm_alpha,
                self.gm_alpha,
                self.diff_ppp,
                self.diff_mpp,
                self.diff_pmp,
                self.diff_ppm,
                self.diff_mmp,
                self.diff_mpm,
                self.diff_pmm,
                self.diff_mmm,
                self.dx,
                self.dy,
                self.dz,
                self.dt,
            )
        elif method == 1:
            self.c = compute_implicit_gauss_seidel(
                self.c,
                self.valid_mask,
                self.wm_mask,
                self.gm_mask,
                self.wm_alpha,
                self.gm_alpha,
                self.diff_ppp,
                self.diff_mpp,
                self.diff_pmp,
                self.diff_ppm,
                self.diff_mmp,
                self.diff_mpm,
                self.diff_pmm,
                self.diff_mmm,
                self.dx,
                self.dy,
                self.dz,
                self.dt,
            )
        else:
            self.c = compute_implicit_conjugate_gradient(
                self.c,
                self.valid_mask,
                self.wm_mask,
                self.gm_mask,
                self.wm_alpha,
                self.gm_alpha,
                self.diff_ppp,
                self.diff_mpp,
                self.diff_pmp,
                self.diff_ppm,
                self.diff_mmp,
                self.diff_mpm,
                self.diff_pmm,
                self.diff_mmm,
                self.dx,
                self.dy,
                self.dz,
                self.dt,
            )

    def run_simulation(
        self, output_freq=100, biomarker_frequency=0.5, method=0, implicit_method=0
    ):
        results = []
        time_steps_list = []
        total_time = 0.0
        start_run_time = time.time()

        initial_sim_time_offset = 0.0

        # Initialize once per run (or before loop): NaN means not yet activated (> 0.95)
        step = 0

        biomarker_results = []
        while True:
            self.current_step = step

            if method == 0:
                self.explicit_ftcs()
            elif method == 1:
                self.runge_kutta()
            elif method == 2:
                self.dt = 0.05 / max(self.wm_alpha, self.gm_alpha)
                self.implicit_euler(implicit_method)

            current_dt = self.dt
            total_time += current_dt
            sim_time = total_time + initial_sim_time_offset

            # Record simulation time on first crossing above threshold; once set, never overwrite
            newly_activated = self.xp.isnan(self.activation_time) & (
                self.c > self.activation_threshold
            )
            if bool(self.xp.any(newly_activated)):
                self.activation_time[newly_activated] = sim_time

            if step % output_freq == 0:
                # compute maximum concentration
                max_c = self.xp.nanmax(self.c)

                print(
                    f"Step {step} ",
                    f"Sim Time: {sim_time:.7f} years / {self.target_time} years (+{current_dt:.7e} years), "
                    f"Max Concentration: {max_c:.10f}",
                )

            if len(self.save_frames) > 0 and total_time >= self.save_frames[0]:
                self.save_frames.pop(0)
                results.append(self.xp.clip(self.c, 0.0, 1.0))

            if total_time >= biomarker_frequency * len(biomarker_results):
                masked_vals = self.c[self.valid_mask]
                masked_sum = float(self.xp.sum(masked_vals))
                biomarker_saturation = masked_sum / self.biomarker_maximum

                c_min = float(self.xp.min(masked_vals)) if masked_vals.size > 0 else self.xp.nan
                c_max = float(self.xp.max(masked_vals)) if masked_vals.size > 0 else self.xp.nan
                has_nonfinite = bool(not self.xp.all(self.xp.isfinite(masked_vals)))
                prev_sat = biomarker_results[-1] if biomarker_results else None
                delta_sat = (
                    biomarker_saturation - prev_sat if prev_sat is not None else self.xp.nan
                )

                print(
                    f"[DEBUG Biomarker] t={total_time:.4f} (idx={len(biomarker_results)}) | "
                    f"sum={masked_sum:.6e} / max={self.biomarker_maximum:.6e} | "
                    f"sat={biomarker_saturation:.6e} (dsat={delta_sat:+.6e}) | "
                    f"c_range=[{c_min:.4e}, {c_max:.4e}] | nonfinite={has_nonfinite}"
                )

                biomarker_results.append(biomarker_saturation)

            if total_time >= self.target_time:
                print(
                    f" Simulation time reached target time {self.target_time} years. Stopping."
                )
                # Ensure the very last state is saved if stopping due to time
                results.append(self.c.copy())
                time_steps_list.append(sim_time)
                break

            step += 1

        end_run_time = time.time()
        print(
            f"\nSimulation finished in {end_run_time - start_run_time:.2f} seconds (wall clock)."
        )

        total_run_time = end_run_time - start_run_time

        return (
            results,
            time_steps_list,
            self.activation_time.copy(),
            biomarker_results,
            total_run_time,
        )

    @staticmethod
    def _to_numpy(arr):
        if isinstance(arr, (list, tuple)):
            converted = [AmyloidSimulation._to_numpy(item) for item in arr]
            return np.asarray(converted)
        if isinstance(arr, _cp.ndarray) or hasattr(arr, "get"):
            return arr.get()
        return np.asarray(arr)

    def visualize_results(
        self,
        results,
        affine,
        save_frames,
        activation_time,
        biomarker_results,
        biomarker_frequency,
        total_run_time,
        output_path=None,
    ):
        if not output_path:
            return None

        zip_path = f"{output_path}.zip"
        base_name = os.path.basename(output_path)

        # Convert activation_time and biomarker_results from GPU (CuPy) to NumPy if needed
        act_np = self._to_numpy(activation_time)
        affine_np = self._to_numpy(affine)
        biomarker_np = self._to_numpy(biomarker_results)

        activated_mask = np.isfinite(act_np)
        num_activated = int(np.sum(activated_mask))

        # 1. Biomarker saturation over time plot (using NumPy arrays for Matplotlib)
        x_np = np.arange(len(biomarker_np)) * biomarker_frequency
        fig, ax = plt.subplots()
        ax.plot(
            x_np,
            biomarker_np,
            marker="o",
            linestyle="-",
            color="tab:blue",
        )
        ax.set_xlabel("Time (years)")
        ax.set_ylabel("Biomarker Saturation (0 - 1)")
        ax.set_title("Biomarker Temporal Evolution")
        ax.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()

        biomarker_buf = io.BytesIO()
        fig.savefig(biomarker_buf, format="png", dpi=300)
        plt.close(fig)

        # 2. Store frame NIfTIs, activation_time (.nii.gz and .npy), plot, and summary in ZIP
        with tempfile.TemporaryDirectory() as tmp_dir:
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
                for index, frame in enumerate(results):
                    frame_np = self._to_numpy(frame)

                    frame_label = (
                        save_frames[index]
                        if index < len(save_frames)
                        else f"final_{index}"
                    )
                    frame_filename = f"{base_name}_{frame_label}.nii.gz"
                    temp_file_path = os.path.join(tmp_dir, frame_filename)

                    img = nib.Nifti1Image(frame_np, affine_np)
                    nib.save(img, temp_file_path)
                    zipf.write(temp_file_path, arcname=frame_filename)

                # Save activation_time as NIfTI (.nii.gz)
                act_nii_name = f"{base_name}_activation_time.nii.gz"
                act_nii_path = os.path.join(tmp_dir, act_nii_name)
                act_img = nib.Nifti1Image(act_np, affine_np)
                nib.save(act_img, act_nii_path)
                zipf.write(act_nii_path, arcname=act_nii_name)

                # Save activation_time as NumPy (.npy)
                act_npy_name = f"{base_name}_activation_time.npy"
                act_npy_path = os.path.join(tmp_dir, act_npy_name)
                np.save(act_npy_path, act_np)
                zipf.write(act_npy_path, arcname=act_npy_name)

                # Save biomarker graph
                zipf.writestr("biomarker_evolution.png", biomarker_buf.getvalue())

                summary_lines = [
                    f"Total Run Time: {total_run_time:.2f} seconds",
                    f"Activated Voxels: {num_activated}",
                ]
                zipf.writestr("simulation_info.txt", "\n".join(summary_lines) + "\n")

        print(
            f"Saved {len(results)} frames and activation map (.nii.gz & .npy) to {zip_path}"
        )
        return zip_path
