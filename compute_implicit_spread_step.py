import time
import numpy as np
from amyloid_helpers import get_array_module, checkpoint

try:
    import cupy as _cp
except ImportError:
    _cp = None


def _get_array_module(arr):
    if _cp is not None and isinstance(arr, _cp.ndarray):
        return _cp
    return np


def _tensor_vec_mul(diff_c, gx, gy, gz, xp):
    fx = diff_c[..., 0, 0] * gx + diff_c[..., 0, 1] * gy + diff_c[..., 0, 2] * gz
    fy = diff_c[..., 1, 0] * gx + diff_c[..., 1, 1] * gy + diff_c[..., 1, 2] * gz
    fz = diff_c[..., 2, 0] * gx + diff_c[..., 2, 1] * gy + diff_c[..., 2, 2] * gz
    return fx, fy, fz


def _A(
    c,
    valid_mask,
    wm_mask,
    gm_mask,
    wm_alpha,
    gm_alpha,
    diff_ppp,
    diff_mpp,
    diff_pmp,
    diff_ppm,
    diff_mmp,
    diff_mpm,
    diff_pmm,
    diff_mmm,
    dx,
    dy,
    dz,
    dt,
):
    # -------- some setup stuff -----------
    xp = get_array_module(c)

    # ---------- actual logic ------------
    c_g = xp.asarray(c)
    valid_g = xp.asarray(valid_mask, dtype=bool)
    wm_g = xp.asarray(wm_mask, dtype=bool)
    gm_g = xp.asarray(gm_mask, dtype=bool)

    diff_ppp_g = xp.asarray(diff_ppp)
    diff_mpp_g = xp.asarray(diff_mpp)
    diff_pmp_g = xp.asarray(diff_pmp)
    diff_ppm_g = xp.asarray(diff_ppm)
    diff_mmp_g = xp.asarray(diff_mmp)
    diff_mpm_g = xp.asarray(diff_mpm)
    diff_pmm_g = xp.asarray(diff_pmm)
    diff_mmm_g = xp.asarray(diff_mmm)

    # some other constants we will need
    inv_4dx = 0.25 / dx
    inv_4dy = 0.25 / dy
    inv_4dz = 0.25 / dz

    c_pad = xp.pad(c_g, pad_width=1, mode="edge")

    c_mmm = c_pad[:-2, :-2, :-2]
    c_mm0 = c_pad[:-2, :-2, 1:-1]
    c_mmp = c_pad[:-2, :-2, 2:]
    c_m0m = c_pad[:-2, 1:-1, :-2]
    c_m00 = c_pad[:-2, 1:-1, 1:-1]
    c_m0p = c_pad[:-2, 1:-1, 2:]
    c_mpm = c_pad[:-2, 2:, :-2]
    c_mp0 = c_pad[:-2, 2:, 1:-1]
    c_mpp = c_pad[:-2, 2:, 2:]

    c_0mm = c_pad[1:-1, :-2, :-2]
    c_0m0 = c_pad[1:-1, :-2, 1:-1]
    c_0mp = c_pad[1:-1, :-2, 2:]
    c_00m = c_pad[1:-1, 1:-1, :-2]
    c_000 = c_pad[1:-1, 1:-1, 1:-1]
    c_00p = c_pad[1:-1, 1:-1, 2:]
    c_0pm = c_pad[1:-1, 2:, :-2]
    c_0p0 = c_pad[1:-1, 2:, 1:-1]
    c_0pp = c_pad[1:-1, 2:, 2:]

    c_pmm = c_pad[2:, :-2, :-2]
    c_pm0 = c_pad[2:, :-2, 1:-1]
    c_pmp = c_pad[2:, :-2, 2:]
    c_p0m = c_pad[2:, 1:-1, :-2]
    c_p00 = c_pad[2:, 1:-1, 1:-1]
    c_p0p = c_pad[2:, 1:-1, 2:]
    c_ppm = c_pad[2:, 2:, :-2]
    c_pp0 = c_pad[2:, 2:, 1:-1]
    c_ppp = c_pad[2:, 2:, 2:]

    # NOTE: compute the gradients (this is for the inner gradient of c, if you look at the equation (9) in the documentation of
    # the methods).
    dx_ppp = (
        (c_p00 - c_000) + (c_pp0 - c_0p0) + (c_p0p - c_00p) + (c_ppp - c_0pp)
    ) * inv_4dx
    dy_ppp = (
        (c_0p0 - c_000) + (c_pp0 - c_p00) + (c_0pp - c_00p) + (c_ppp - c_p0p)
    ) * inv_4dy
    dz_ppp = (
        (c_00p - c_000) + (c_p0p - c_p00) + (c_0pp - c_0p0) + (c_ppp - c_pp0)
    ) * inv_4dz

    dx_mpp = (
        (c_000 - c_m00) + (c_0p0 - c_mp0) + (c_00p - c_m0p) + (c_0pp - c_mpp)
    ) * inv_4dx
    dy_mpp = (
        (c_mp0 - c_m00) + (c_0p0 - c_000) + (c_mpp - c_m0p) + (c_0pp - c_00p)
    ) * inv_4dy
    dz_mpp = (
        (c_m0p - c_m00) + (c_00p - c_000) + (c_mpp - c_mp0) + (c_0pp - c_0p0)
    ) * inv_4dz

    dx_pmp = (
        (c_pm0 - c_0m0) + (c_p00 - c_000) + (c_pmp - c_0mp) + (c_p0p - c_00p)
    ) * inv_4dx
    dy_pmp = (
        (c_000 - c_0m0) + (c_p00 - c_pm0) + (c_00p - c_0mp) + (c_p0p - c_pmp)
    ) * inv_4dy
    dz_pmp = (
        (c_0mp - c_0m0) + (c_pmp - c_pm0) + (c_00p - c_000) + (c_p0p - c_p00)
    ) * inv_4dz

    dx_ppm = (
        (c_p0m - c_00m) + (c_ppm - c_0pm) + (c_p00 - c_000) + (c_pp0 - c_0p0)
    ) * inv_4dx
    dy_ppm = (
        (c_0pm - c_00m) + (c_ppm - c_p0m) + (c_0p0 - c_000) + (c_pp0 - c_p00)
    ) * inv_4dy
    dz_ppm = (
        (c_000 - c_00m) + (c_p00 - c_p0m) + (c_0p0 - c_0pm) + (c_pp0 - c_ppm)
    ) * inv_4dz

    dx_mmp = (
        (c_0m0 - c_mm0) + (c_000 - c_m00) + (c_0mp - c_mmp) + (c_00p - c_m0p)
    ) * inv_4dx
    dy_mmp = (
        (c_m00 - c_mm0) + (c_000 - c_0m0) + (c_m0p - c_mmp) + (c_00p - c_0mp)
    ) * inv_4dy
    dz_mmp = (
        (c_mmp - c_mm0) + (c_0mp - c_0m0) + (c_m0p - c_m00) + (c_00p - c_000)
    ) * inv_4dz

    dx_mpm = (
        (c_00m - c_m0m) + (c_0pm - c_mpm) + (c_000 - c_m00) + (c_0p0 - c_mp0)
    ) * inv_4dx
    dy_mpm = (
        (c_mpm - c_m0m) + (c_0pm - c_00m) + (c_mp0 - c_m00) + (c_0p0 - c_000)
    ) * inv_4dy
    dz_mpm = (
        (c_m00 - c_m0m) + (c_000 - c_00m) + (c_mp0 - c_mpm) + (c_0p0 - c_0pm)
    ) * inv_4dz

    dx_pmm = (
        (c_pmm - c_0mm) + (c_p0m - c_00m) + (c_pm0 - c_0m0) + (c_p00 - c_000)
    ) * inv_4dx
    dy_pmm = (
        (c_00m - c_0mm) + (c_p0m - c_pmm) + (c_000 - c_0m0) + (c_p00 - c_pm0)
    ) * inv_4dy
    dz_pmm = (
        (c_0m0 - c_0mm) + (c_pm0 - c_pmm) + (c_000 - c_00m) + (c_p00 - c_p0m)
    ) * inv_4dz

    dx_mmm = (
        (c_0mm - c_mmm) + (c_00m - c_m0m) + (c_0m0 - c_mm0) + (c_000 - c_m00)
    ) * inv_4dx
    dy_mmm = (
        (c_m0m - c_mmm) + (c_00m - c_0mm) + (c_m00 - c_mm0) + (c_000 - c_0m0)
    ) * inv_4dy
    dz_mmm = (
        (c_mm0 - c_mmm) + (c_0m0 - c_0mm) + (c_m00 - c_m0m) + (c_000 - c_00m)
    ) * inv_4dz
    # t0 = checkpoint(verbose_midstep, f"{step_tag} 2/5 8-octant gradients", t_step_start, t0)

    # NOTE: This is where we combine the gradients with the diffusion matrix, referring to the numerator of
    # eq. (8) in the documentation.
    fx_ppp, fy_ppp, fz_ppp = _tensor_vec_mul(diff_ppp_g, dx_ppp, dy_ppp, dz_ppp, xp)
    fx_mpp, fy_mpp, fz_mpp = _tensor_vec_mul(diff_mpp_g, dx_mpp, dy_mpp, dz_mpp, xp)
    fx_pmp, fy_pmp, fz_pmp = _tensor_vec_mul(diff_pmp_g, dx_pmp, dy_pmp, dz_pmp, xp)
    fx_ppm, fy_ppm, fz_ppm = _tensor_vec_mul(diff_ppm_g, dx_ppm, dy_ppm, dz_ppm, xp)
    fx_mmp, fy_mmp, fz_mmp = _tensor_vec_mul(diff_mmp_g, dx_mmp, dy_mmp, dz_mmp, xp)
    fx_mpm, fy_mpm, fz_mpm = _tensor_vec_mul(diff_mpm_g, dx_mpm, dy_mpm, dz_mpm, xp)
    fx_pmm, fy_pmm, fz_pmm = _tensor_vec_mul(diff_pmm_g, dx_pmm, dy_pmm, dz_pmm, xp)
    fx_mmm, fy_mmm, fz_mmm = _tensor_vec_mul(diff_mmm_g, dx_mmm, dy_mmm, dz_mmm, xp)

    # NOTE: This is the full calculation of the divergence, referring to the full equation in eq. (8) of
    # the documentation.
    div_x = (
        (fx_ppp + fx_pmp + fx_ppm + fx_pmm) - (fx_mpp + fx_mmp + fx_mpm + fx_mmm)
    ) / (4.0 * dx)

    div_y = (
        (fy_ppp + fy_mpp + fy_ppm + fy_mpm) - (fy_pmp + fy_mmp + fy_pmm + fy_mmm)
    ) / (4.0 * dy)

    div_z = (
        (fz_ppp + fz_mpp + fz_pmp + fz_mmp) - (fz_ppm + fz_mpm + fz_pmm + fz_mmm)
    ) / (4.0 * dz)

    div_flux = div_x + div_y + div_z

    ax = c_g - dt * (div_flux)

    return ax


def compute_implicit_jacobian(
    c,
    valid_mask,
    wm_mask,
    gm_mask,
    wm_alpha,
    gm_alpha,
    diff_ppp,
    diff_mpp,
    diff_pmp,
    diff_ppm,
    diff_mmp,
    diff_mpm,
    diff_pmm,
    diff_mmm,
    dx,
    dy,
    dz,
    dt,
    verbose_midstep=True,
    tol=10e-9,
    step_idx=None,
    max_iter=1000,
):
    xp = get_array_module(c)
    step_tag = f"step {step_idx}" if step_idx is not None else "step"
    if verbose_midstep:
        print(
            f"--- {step_tag} started (shape={c.shape}, dtype={c.dtype}, backend={xp.__name__}) ---",
            flush=True,
        )

    t_step_start = time.perf_counter()
    t0 = t_step_start

    c_g = xp.asarray(c)
    valid_g = xp.asarray(valid_mask, dtype=bool)
    wm_g = xp.asarray(wm_mask, dtype=bool)
    gm_g = xp.asarray(gm_mask, dtype=bool)

    diff_ppp_g = xp.asarray(diff_ppp)
    diff_mpp_g = xp.asarray(diff_mpp)
    diff_pmp_g = xp.asarray(diff_pmp)
    diff_ppm_g = xp.asarray(diff_ppm)
    diff_mmp_g = xp.asarray(diff_mmp)
    diff_mpm_g = xp.asarray(diff_mpm)
    diff_pmm_g = xp.asarray(diff_pmm)
    diff_mmm_g = xp.asarray(diff_mmm)

    alpha = xp.zeros(c_g.shape, dtype=xp.float32)
    alpha[wm_g] = wm_alpha
    alpha[gm_g] = gm_alpha
    c_pad = xp.pad(c_g, pad_width=1, mode="edge")
    # t0 = checkpoint(verbose_midstep, f"{step_tag} 1/5 setup+pad", t_step_start, t0)

    inv_4dx = 0.25 / dx
    inv_4dy = 0.25 / dy
    inv_4dz = 0.25 / dz

    x_cf = (
        # 1. x-gradient component (D_xx -> index [..., 0, 0]): sums across i+1/2 and i-1/2
        (
            -(diff_ppp[..., 0, 0] + diff_mpp[..., 0, 0])
            - (diff_pmp[..., 0, 0] + diff_mmp[..., 0, 0])
            - (diff_ppm[..., 0, 0] + diff_mpm[..., 0, 0])
            - (diff_pmm[..., 0, 0] + diff_mmm[..., 0, 0])
        )
        * inv_4dx
        +
        # 2. y-gradient component (D_xy -> index [..., 0, 1]): differences across i+1/2 and i-1/2
        (
            -(diff_ppp[..., 0, 1] - diff_mpp[..., 0, 1])
            + (diff_pmp[..., 0, 1] - diff_mmp[..., 0, 1])
            - (diff_ppm[..., 0, 1] - diff_mpm[..., 0, 1])
            + (diff_pmm[..., 0, 1] - diff_mmm[..., 0, 1])
        )
        * inv_4dy
        +
        # 3. z-gradient component (D_xz -> index [..., 0, 2]): differences across i+1/2 and i-1/2
        (
            -(diff_ppp[..., 0, 2] - diff_mpp[..., 0, 2])
            - (diff_pmp[..., 0, 2] - diff_mmp[..., 0, 2])
            + (diff_ppm[..., 0, 2] - diff_mpm[..., 0, 2])
            + (diff_pmm[..., 0, 2] - diff_mmm[..., 0, 2])
        )
        * inv_4dz
    ) * inv_4dx

    y_cf = (
        (
            -(diff_ppp[..., 1, 0] - diff_pmp[..., 1, 0])
            + (diff_mpp[..., 1, 0] - diff_mmp[..., 1, 0])
            - (diff_ppm[..., 1, 0] - diff_pmm[..., 1, 0])
            + (diff_mpm[..., 1, 0] - diff_mmm[..., 1, 0])
        )
        * inv_4dx
        + (
            -(diff_ppp[..., 1, 1] + diff_pmp[..., 1, 1])
            - (diff_mpp[..., 1, 1] + diff_mmp[..., 1, 1])
            - (diff_ppm[..., 1, 1] + diff_pmm[..., 1, 1])
            - (diff_mpm[..., 1, 1] + diff_mmm[..., 1, 1])
        )
        * inv_4dy
        + (
            -(diff_ppp[..., 1, 2] - diff_pmp[..., 1, 2])
            - (diff_mpp[..., 1, 2] - diff_mmp[..., 1, 2])
            + (diff_ppm[..., 1, 2] - diff_pmm[..., 1, 2])
            + (diff_mpm[..., 1, 2] - diff_mmm[..., 1, 2])
        )
        * inv_4dz
    ) * inv_4dy

    z_cf = (
        (
            -(diff_ppp[..., 2, 0] - diff_ppm[..., 2, 0])
            + (diff_mpp[..., 2, 0] - diff_mpm[..., 2, 0])
            - (diff_pmp[..., 2, 0] - diff_pmm[..., 2, 0])
            + (diff_mmp[..., 2, 0] - diff_mmm[..., 2, 0])
        )
        * inv_4dx
        + (
            -(diff_ppp[..., 2, 1] - diff_ppm[..., 2, 1])
            - (diff_mpp[..., 2, 1] - diff_mpm[..., 2, 1])
            + (diff_pmp[..., 2, 1] - diff_pmm[..., 2, 1])
            + (diff_mmp[..., 2, 1] - diff_mmm[..., 2, 1])
        )
        * inv_4dy
        + (
            -(diff_ppp[..., 2, 2] + diff_ppm[..., 2, 2])
            - (diff_mpp[..., 2, 2] + diff_mpm[..., 2, 2])
            - (diff_pmp[..., 2, 2] + diff_pmm[..., 2, 2])
            - (diff_mmp[..., 2, 2] + diff_mmm[..., 2, 2])
        )
        * inv_4dz
    ) * inv_4dz

    c000_cf = x_cf + y_cf + z_cf

    denom = 1 - dt * c000_cf

    b = dt * alpha * c_g * (1 - c_g) + c_g
    x = c_g.copy()
    x_pad = xp.pad(x, pad_width=1, mode="edge")

    ax = _A(
        x,
        valid_mask,
        wm_mask,
        gm_mask,
        wm_alpha,
        gm_alpha,
        diff_ppp,
        diff_mpp,
        diff_pmp,
        diff_ppm,
        diff_mmp,
        diff_mpm,
        diff_pmm,
        diff_mmm,
        dx,
        dy,
        dz,
        dt,
    )

    r = b - ax

    # and then proceed with the actual jacobian iteration
    for it in range(max_iter):
        max_r = xp.max(xp.abs(r))
        if verbose_midstep:
            max_r_val = float(max_r.get()) if hasattr(max_r, "get") else float(max_r)
            ratio = max_r_val / tol if tol > 0 else float("inf")
            print(
                f"[DEBUG] step={step_idx}, iter={it}, max|r|={max_r_val:.3e}, tol={tol:.3e}, ratio={ratio:.2f}x"
            )
        if max_r < tol:
            break

        c_mmm = x_pad[:-2, :-2, :-2]
        c_mm0 = x_pad[:-2, :-2, 1:-1]
        c_mmp = x_pad[:-2, :-2, 2:]
        c_m0m = x_pad[:-2, 1:-1, :-2]
        c_m00 = x_pad[:-2, 1:-1, 1:-1]
        c_m0p = x_pad[:-2, 1:-1, 2:]
        c_mpm = x_pad[:-2, 2:, :-2]
        c_mp0 = x_pad[:-2, 2:, 1:-1]
        c_mpp = x_pad[:-2, 2:, 2:]

        c_0mm = x_pad[1:-1, :-2, :-2]
        c_0m0 = x_pad[1:-1, :-2, 1:-1]
        c_0mp = x_pad[1:-1, :-2, 2:]
        c_00m = x_pad[1:-1, 1:-1, :-2]
        c_000 = x_pad[1:-1, 1:-1, 1:-1]
        c_00p = x_pad[1:-1, 1:-1, 2:]
        c_0pm = x_pad[1:-1, 2:, :-2]
        c_0p0 = x_pad[1:-1, 2:, 1:-1]
        c_0pp = x_pad[1:-1, 2:, 2:]

        c_pmm = x_pad[2:, :-2, :-2]
        c_pm0 = x_pad[2:, :-2, 1:-1]
        c_pmp = x_pad[2:, :-2, 2:]
        c_p0m = x_pad[2:, 1:-1, :-2]
        c_p00 = x_pad[2:, 1:-1, 1:-1]
        c_p0p = x_pad[2:, 1:-1, 2:]
        c_ppm = x_pad[2:, 2:, :-2]
        c_pp0 = x_pad[2:, 2:, 1:-1]
        c_ppp = x_pad[2:, 2:, 2:]

        # NOTE: compute the gradients (this is for the inner gradient of c, if you look at the equation (9) in the documentation of
        # the methods).
        dx_ppp = (
            (c_p00 - c_000) + (c_pp0 - c_0p0) + (c_p0p - c_00p) + (c_ppp - c_0pp)
        ) * inv_4dx
        dy_ppp = (
            (c_0p0 - c_000) + (c_pp0 - c_p00) + (c_0pp - c_00p) + (c_ppp - c_p0p)
        ) * inv_4dy
        dz_ppp = (
            (c_00p - c_000) + (c_p0p - c_p00) + (c_0pp - c_0p0) + (c_ppp - c_pp0)
        ) * inv_4dz

        dx_mpp = (
            (c_000 - c_m00) + (c_0p0 - c_mp0) + (c_00p - c_m0p) + (c_0pp - c_mpp)
        ) * inv_4dx
        dy_mpp = (
            (c_mp0 - c_m00) + (c_0p0 - c_000) + (c_mpp - c_m0p) + (c_0pp - c_00p)
        ) * inv_4dy
        dz_mpp = (
            (c_m0p - c_m00) + (c_00p - c_000) + (c_mpp - c_mp0) + (c_0pp - c_0p0)
        ) * inv_4dz

        dx_pmp = (
            (c_pm0 - c_0m0) + (c_p00 - c_000) + (c_pmp - c_0mp) + (c_p0p - c_00p)
        ) * inv_4dx
        dy_pmp = (
            (c_000 - c_0m0) + (c_p00 - c_pm0) + (c_00p - c_0mp) + (c_p0p - c_pmp)
        ) * inv_4dy
        dz_pmp = (
            (c_0mp - c_0m0) + (c_pmp - c_pm0) + (c_00p - c_000) + (c_p0p - c_p00)
        ) * inv_4dz

        dx_ppm = (
            (c_p0m - c_00m) + (c_ppm - c_0pm) + (c_p00 - c_000) + (c_pp0 - c_0p0)
        ) * inv_4dx
        dy_ppm = (
            (c_0pm - c_00m) + (c_ppm - c_p0m) + (c_0p0 - c_000) + (c_pp0 - c_p00)
        ) * inv_4dy
        dz_ppm = (
            (c_000 - c_00m) + (c_p00 - c_p0m) + (c_0p0 - c_0pm) + (c_pp0 - c_ppm)
        ) * inv_4dz

        dx_mmp = (
            (c_0m0 - c_mm0) + (c_000 - c_m00) + (c_0mp - c_mmp) + (c_00p - c_m0p)
        ) * inv_4dx
        dy_mmp = (
            (c_m00 - c_mm0) + (c_000 - c_0m0) + (c_m0p - c_mmp) + (c_00p - c_0mp)
        ) * inv_4dy
        dz_mmp = (
            (c_mmp - c_mm0) + (c_0mp - c_0m0) + (c_m0p - c_m00) + (c_00p - c_000)
        ) * inv_4dz

        dx_mpm = (
            (c_00m - c_m0m) + (c_0pm - c_mpm) + (c_000 - c_m00) + (c_0p0 - c_mp0)
        ) * inv_4dx
        dy_mpm = (
            (c_mpm - c_m0m) + (c_0pm - c_00m) + (c_mp0 - c_m00) + (c_0p0 - c_000)
        ) * inv_4dy
        dz_mpm = (
            (c_m00 - c_m0m) + (c_000 - c_00m) + (c_mp0 - c_mpm) + (c_0p0 - c_0pm)
        ) * inv_4dz

        dx_pmm = (
            (c_pmm - c_0mm) + (c_p0m - c_00m) + (c_pm0 - c_0m0) + (c_p00 - c_000)
        ) * inv_4dx
        dy_pmm = (
            (c_00m - c_0mm) + (c_p0m - c_pmm) + (c_000 - c_0m0) + (c_p00 - c_pm0)
        ) * inv_4dy
        dz_pmm = (
            (c_0m0 - c_0mm) + (c_pm0 - c_pmm) + (c_000 - c_00m) + (c_p00 - c_p0m)
        ) * inv_4dz

        dx_mmm = (
            (c_0mm - c_mmm) + (c_00m - c_m0m) + (c_0m0 - c_mm0) + (c_000 - c_m00)
        ) * inv_4dx
        dy_mmm = (
            (c_m0m - c_mmm) + (c_00m - c_0mm) + (c_m00 - c_mm0) + (c_000 - c_0m0)
        ) * inv_4dy
        dz_mmm = (
            (c_mm0 - c_mmm) + (c_0m0 - c_0mm) + (c_m00 - c_m0m) + (c_000 - c_00m)
        ) * inv_4dz
        # t0 = checkpoint(verbose_midstep, f"{step_tag} 2/5 8-octant gradients", t_step_start, t0)

        # NOTE: This is where we combine the gradients with the diffusion matrix, referring to the numerator of
        # eq. (8) in the documentation.
        fx_ppp, fy_ppp, fz_ppp = _tensor_vec_mul(diff_ppp_g, dx_ppp, dy_ppp, dz_ppp, xp)
        fx_mpp, fy_mpp, fz_mpp = _tensor_vec_mul(diff_mpp_g, dx_mpp, dy_mpp, dz_mpp, xp)
        fx_pmp, fy_pmp, fz_pmp = _tensor_vec_mul(diff_pmp_g, dx_pmp, dy_pmp, dz_pmp, xp)
        fx_ppm, fy_ppm, fz_ppm = _tensor_vec_mul(diff_ppm_g, dx_ppm, dy_ppm, dz_ppm, xp)
        fx_mmp, fy_mmp, fz_mmp = _tensor_vec_mul(diff_mmp_g, dx_mmp, dy_mmp, dz_mmp, xp)
        fx_mpm, fy_mpm, fz_mpm = _tensor_vec_mul(diff_mpm_g, dx_mpm, dy_mpm, dz_mpm, xp)
        fx_pmm, fy_pmm, fz_pmm = _tensor_vec_mul(diff_pmm_g, dx_pmm, dy_pmm, dz_pmm, xp)
        fx_mmm, fy_mmm, fz_mmm = _tensor_vec_mul(diff_mmm_g, dx_mmm, dy_mmm, dz_mmm, xp)
        # t0 = checkpoint(verbose_midstep, f"{step_tag} 3/5 fluxes", t_step_start, t0)

        # NOTE: This is the full calculation of the divergence, referring to the full equation in eq. (8) of
        # the documentation.
        div_x = (
            (fx_ppp + fx_pmp + fx_ppm + fx_pmm) - (fx_mpp + fx_mmp + fx_mpm + fx_mmm)
        ) / (4.0 * dx)

        div_y = (
            (fy_ppp + fy_mpp + fy_ppm + fy_mpm) - (fy_pmp + fy_mmp + fy_pmm + fy_mmm)
        ) / (4.0 * dy)

        div_z = (
            (fz_ppp + fz_mpp + fz_pmp + fz_mmp) - (fz_ppm + fz_mpm + fz_pmm + fz_mmm)
        ) / (4.0 * dz)

        div_flux = div_x + div_y + div_z
        # t0 = checkpoint(verbose_midstep, f"{step_tag} 4/5 divergence", t_step_start, t0)

        num = b + dt * (div_flux - x * c000_cf)
        x = num / denom
        x *= valid_g

        # update the residual
        ax = _A(
            x,
            valid_mask,
            wm_mask,
            gm_mask,
            wm_alpha,
            gm_alpha,
            diff_ppp,
            diff_mpp,
            diff_pmp,
            diff_ppm,
            diff_mmp,
            diff_mpm,
            diff_pmm,
            diff_mmm,
            dx,
            dy,
            dz,
            dt,
        )

        r = b - ax

        r[~valid_mask] = 0

        # update the x-pad
        x_pad[1:-1, 1:-1, 1:-1] = x

    return x

def compute_implicit_gauss_seidel(
    c,
    valid_mask,
    wm_mask,
    gm_mask,
    wm_alpha,
    gm_alpha,
    diff_ppp,
    diff_mpp,
    diff_pmp,
    diff_ppm,
    diff_mmp,
    diff_mpm,
    diff_pmm,
    diff_mmm,
    dx,
    dy,
    dz,
    dt,
    verbose_midstep=True,
    tol=1e-4,
    step_idx=None,
    max_iter=1000,
):
    xp = get_array_module(c)
    step_tag = f"step {step_idx}" if step_idx is not None else "step"
    if verbose_midstep:
        print(
            f"--- {step_tag} started (shape={c.shape}, dtype=float64, backend={xp.__name__}) ---",
            flush=True,
        )

    c_g = xp.asarray(c, dtype=xp.float64)
    valid_g = xp.asarray(valid_mask, dtype=bool)
    wm_g = xp.asarray(wm_mask, dtype=bool)
    gm_g = xp.asarray(gm_mask, dtype=bool)

    diff_ppp_g = xp.asarray(diff_ppp, dtype=xp.float64)
    diff_mpp_g = xp.asarray(diff_mpp, dtype=xp.float64)
    diff_pmp_g = xp.asarray(diff_pmp, dtype=xp.float64)
    diff_ppm_g = xp.asarray(diff_ppm, dtype=xp.float64)
    diff_mmp_g = xp.asarray(diff_mmp, dtype=xp.float64)
    diff_mpm_g = xp.asarray(diff_mpm, dtype=xp.float64)
    diff_pmm_g = xp.asarray(diff_pmm, dtype=xp.float64)
    diff_mmm_g = xp.asarray(diff_mmm, dtype=xp.float64)

    dx = float(dx)
    dy = float(dy)
    dz = float(dz)
    dt = float(dt)

    alpha = xp.zeros(c_g.shape, dtype=xp.float64)
    alpha[wm_g] = float(wm_alpha)
    alpha[gm_g] = float(gm_alpha)

    inv_4dx = 0.25 / dx
    inv_4dy = 0.25 / dy
    inv_4dz = 0.25 / dz

    # Exact partial derivative of div_flux wrt c_000 (diagonal + corrected cross-terms)
    x_cf = (
        (
            -(diff_ppp_g[..., 0, 0] + diff_mpp_g[..., 0, 0])
            - (diff_pmp_g[..., 0, 0] + diff_mmp_g[..., 0, 0])
            - (diff_ppm_g[..., 0, 0] + diff_mpm_g[..., 0, 0])
            - (diff_pmm_g[..., 0, 0] + diff_mmm_g[..., 0, 0])
        )
        * inv_4dx
        + (
            -(diff_ppp_g[..., 0, 1] + diff_mpp_g[..., 0, 1])
            + (diff_pmp_g[..., 0, 1] - diff_mmp_g[..., 0, 1])
            - (diff_ppm_g[..., 0, 1] + diff_mpm_g[..., 0, 1])
            + (diff_pmm_g[..., 0, 1] - diff_mmm_g[..., 0, 1])
        )
        * inv_4dy
        + (
            -(diff_ppp_g[..., 0, 2] + diff_mpp_g[..., 0, 2])
            - (diff_pmp_g[..., 0, 2] - diff_mmp_g[..., 0, 2])
            + (diff_ppm_g[..., 0, 2] - diff_mpm_g[..., 0, 2])
            + (diff_pmm_g[..., 0, 2] - diff_mmm_g[..., 0, 2])
        )
        * inv_4dz
    ) * inv_4dx

    y_cf = (
        (
            -(diff_ppp_g[..., 1, 0] + diff_pmp_g[..., 1, 0])
            + (diff_mpp_g[..., 1, 0] - diff_mmp_g[..., 1, 0])
            - (diff_ppm_g[..., 1, 0] + diff_mpm_g[..., 1, 0])
            + (diff_pmm_g[..., 1, 0] - diff_mmm_g[..., 1, 0])
        )
        * inv_4dx
        + (
            -(diff_ppp_g[..., 1, 1] + diff_pmp_g[..., 1, 1])
            - (diff_mpp_g[..., 1, 1] + diff_mmp_g[..., 1, 1])
            - (diff_ppm_g[..., 1, 1] + diff_pmm_g[..., 1, 1])
            - (diff_mpm_g[..., 1, 1] + diff_mmm_g[..., 1, 1])
        )
        * inv_4dy
        + (
            -(diff_ppp_g[..., 1, 2] + diff_pmp_g[..., 1, 2])
            - (diff_mpp_g[..., 1, 2] - diff_mmp_g[..., 1, 2])
            + (diff_ppm_g[..., 1, 2] - diff_mpm_g[..., 1, 2])
            + (diff_pmm_g[..., 1, 2] - diff_mmm_g[..., 1, 2])
        )
        * inv_4dz
    ) * inv_4dy

    z_cf = (
        (
            -(diff_ppp_g[..., 2, 0] + diff_ppm_g[..., 2, 0])
            + (diff_mpp_g[..., 2, 0] - diff_mpm_g[..., 2, 0])
            - (diff_pmp_g[..., 2, 0] + diff_mmp_g[..., 2, 0])
            + (diff_pmm_g[..., 2, 0] - diff_mmm_g[..., 2, 0])
        )
        * inv_4dx
        + (
            -(diff_ppp_g[..., 2, 1] + diff_ppm_g[..., 2, 1])
            - (diff_mpp_g[..., 2, 1] - diff_mpm_g[..., 2, 1])
            + (diff_pmp_g[..., 2, 1] - diff_mmp_g[..., 2, 1])
            + (diff_pmm_g[..., 2, 1] - diff_mmm_g[..., 2, 1])
        )
        * inv_4dy
        + (
            -(diff_ppp_g[..., 2, 2] + diff_ppm_g[..., 2, 2])
            - (diff_mpp_g[..., 2, 2] + diff_mpm_g[..., 2, 2])
            - (diff_pmp_g[..., 2, 2] + diff_pmm_g[..., 2, 2])
            - (diff_mmp_g[..., 2, 2] + diff_mmm_g[..., 2, 2])
        )
        * inv_4dz
    ) * inv_4dz

    c000_cf = x_cf + y_cf + z_cf
    denom = 1.0 - dt * c000_cf

    b = dt * alpha * c_g * (1.0 - c_g) + c_g
    b[~valid_g] = 0.0

    x = c_g.copy()
    x[~valid_g] = 0.0
    x_pad = xp.pad(x, pad_width=1, mode="edge")

    ax = _A(
        x,
        valid_g,
        wm_g,
        gm_g,
        float(wm_alpha),
        float(gm_alpha),
        diff_ppp_g,
        diff_mpp_g,
        diff_pmp_g,
        diff_ppm_g,
        diff_mmp_g,
        diff_mpm_g,
        diff_pmm_g,
        diff_mmm_g,
        dx,
        dy,
        dz,
        dt,
    )
    r = b - ax
    r[~valid_g] = 0.0

    # 8 parity phases in 3D: (pi, pj, pk) in {0, 1}^3
    phases = [(pi, pj, pk) for pi in (0, 1) for pj in (0, 1) for pk in (0, 1)]

    for it in range(max_iter):
        max_r = xp.max(xp.abs(r))
        if verbose_midstep:
            max_r_val = float(max_r.get()) if hasattr(max_r, "get") else float(max_r)
            ratio = max_r_val / tol if tol > 0 else float("inf")
            print(
                f"[DEBUG] step={step_idx}, iter={it}, max|r|={max_r_val:.3e}, tol={tol:.3e}, ratio={ratio:.2f}x"
            )
        if max_r < tol:
            break

        # Update one 3D parity subgrid at a time so each color sees fresh neighbors
        for pi, pj, pk in phases:
            c_mmm = x_pad[:-2, :-2, :-2]
            c_mm0 = x_pad[:-2, :-2, 1:-1]
            c_mmp = x_pad[:-2, :-2, 2:]
            c_m0m = x_pad[:-2, 1:-1, :-2]
            c_m00 = x_pad[:-2, 1:-1, 1:-1]
            c_m0p = x_pad[:-2, 1:-1, 2:]
            c_mpm = x_pad[:-2, 2:, :-2]
            c_mp0 = x_pad[:-2, 2:, 1:-1]
            c_mpp = x_pad[:-2, 2:, 2:]

            c_0mm = x_pad[1:-1, :-2, :-2]
            c_0m0 = x_pad[1:-1, :-2, 1:-1]
            c_0mp = x_pad[1:-1, :-2, 2:]
            c_00m = x_pad[1:-1, 1:-1, :-2]
            c_000 = x_pad[1:-1, 1:-1, 1:-1]
            c_00p = x_pad[1:-1, 1:-1, 2:]
            c_0pm = x_pad[1:-1, 2:, :-2]
            c_0p0 = x_pad[1:-1, 2:, 1:-1]
            c_0pp = x_pad[1:-1, 2:, 2:]

            c_pmm = x_pad[2:, :-2, :-2]
            c_pm0 = x_pad[2:, :-2, 1:-1]
            c_pmp = x_pad[2:, :-2, 2:]
            c_p0m = x_pad[2:, 1:-1, :-2]
            c_p00 = x_pad[2:, 1:-1, 1:-1]
            c_p0p = x_pad[2:, 1:-1, 2:]
            c_ppm = x_pad[2:, 2:, :-2]
            c_pp0 = x_pad[2:, 2:, 1:-1]
            c_ppp = x_pad[2:, 2:, 2:]

            dx_ppp = (
                (c_p00 - c_000) + (c_pp0 - c_0p0) + (c_p0p - c_00p) + (c_ppp - c_0pp)
            ) * inv_4dx
            dy_ppp = (
                (c_0p0 - c_000) + (c_pp0 - c_p00) + (c_0pp - c_00p) + (c_ppp - c_p0p)
            ) * inv_4dy
            dz_ppp = (
                (c_00p - c_000) + (c_p0p - c_p00) + (c_0pp - c_0p0) + (c_ppp - c_pp0)
            ) * inv_4dz

            dx_mpp = (
                (c_000 - c_m00) + (c_0p0 - c_mp0) + (c_00p - c_m0p) + (c_0pp - c_mpp)
            ) * inv_4dx
            dy_mpp = (
                (c_mp0 - c_m00) + (c_0p0 - c_000) + (c_mpp - c_m0p) + (c_0pp - c_00p)
            ) * inv_4dy
            dz_mpp = (
                (c_m0p - c_m00) + (c_00p - c_000) + (c_mpp - c_mp0) + (c_0pp - c_0p0)
            ) * inv_4dz

            dx_pmp = (
                (c_pm0 - c_0m0) + (c_p00 - c_000) + (c_pmp - c_0mp) + (c_p0p - c_00p)
            ) * inv_4dx
            dy_pmp = (
                (c_000 - c_0m0) + (c_p00 - c_pm0) + (c_00p - c_0mp) + (c_p0p - c_pmp)
            ) * inv_4dy
            dz_pmp = (
                (c_0mp - c_0m0) + (c_pmp - c_pm0) + (c_00p - c_000) + (c_p0p - c_p00)
            ) * inv_4dz

            dx_ppm = (
                (c_p0m - c_00m) + (c_ppm - c_0pm) + (c_p00 - c_000) + (c_pp0 - c_0p0)
            ) * inv_4dx
            dy_ppm = (
                (c_0pm - c_00m) + (c_ppm - c_p0m) + (c_0p0 - c_000) + (c_pp0 - c_p00)
            ) * inv_4dy
            dz_ppm = (
                (c_000 - c_00m) + (c_p00 - c_p0m) + (c_0p0 - c_0pm) + (c_pp0 - c_ppm)
            ) * inv_4dz

            dx_mmp = (
                (c_0m0 - c_mm0) + (c_000 - c_m00) + (c_0mp - c_mmp) + (c_00p - c_m0p)
            ) * inv_4dx
            dy_mmp = (
                (c_m00 - c_mm0) + (c_000 - c_0m0) + (c_m0p - c_mmp) + (c_00p - c_0mp)
            ) * inv_4dy
            dz_mmp = (
                (c_mmp - c_mm0) + (c_0mp - c_0m0) + (c_m0p - c_m00) + (c_00p - c_000)
            ) * inv_4dz

            dx_mpm = (
                (c_00m - c_m0m) + (c_0pm - c_mpm) + (c_000 - c_m00) + (c_0p0 - c_mp0)
            ) * inv_4dx
            dy_mpm = (
                (c_mpm - c_m0m) + (c_0pm - c_00m) + (c_mp0 - c_m00) + (c_0p0 - c_000)
            ) * inv_4dy
            dz_mpm = (
                (c_m00 - c_m0m) + (c_000 - c_00m) + (c_mp0 - c_mpm) + (c_0p0 - c_0pm)
            ) * inv_4dz

            dx_pmm = (
                (c_pmm - c_0mm) + (c_p0m - c_00m) + (c_pm0 - c_0m0) + (c_p00 - c_000)
            ) * inv_4dx
            dy_pmm = (
                (c_00m - c_0mm) + (c_p0m - c_pmm) + (c_000 - c_0m0) + (c_p00 - c_pm0)
            ) * inv_4dy
            dz_pmm = (
                (c_0m0 - c_0mm) + (c_pm0 - c_pmm) + (c_000 - c_00m) + (c_p00 - c_p0m)
            ) * inv_4dz

            dx_mmm = (
                (c_0mm - c_mmm) + (c_00m - c_m0m) + (c_0m0 - c_mm0) + (c_000 - c_m00)
            ) * inv_4dx
            dy_mmm = (
                (c_m0m - c_mmm) + (c_00m - c_0mm) + (c_m00 - c_mm0) + (c_000 - c_0m0)
            ) * inv_4dy
            dz_mmm = (
                (c_mm0 - c_mmm) + (c_0m0 - c_0mm) + (c_m00 - c_m0m) + (c_000 - c_00m)
            ) * inv_4dz

            fx_ppp, fy_ppp, fz_ppp = _tensor_vec_mul(
                diff_ppp_g, dx_ppp, dy_ppp, dz_ppp, xp
            )
            fx_mpp, fy_mpp, fz_mpp = _tensor_vec_mul(
                diff_mpp_g, dx_mpp, dy_mpp, dz_mpp, xp
            )
            fx_pmp, fy_pmp, fz_pmp = _tensor_vec_mul(
                diff_pmp_g, dx_pmp, dy_pmp, dz_pmp, xp
            )
            fx_ppm, fy_ppm, fz_ppm = _tensor_vec_mul(
                diff_ppm_g, dx_ppm, dy_ppm, dz_ppm, xp
            )
            fx_mmp, fy_mmp, fz_mmp = _tensor_vec_mul(
                diff_mmp_g, dx_mmp, dy_mmp, dz_mmp, xp
            )
            fx_mpm, fy_mpm, fz_mpm = _tensor_vec_mul(
                diff_mpm_g, dx_mpm, dy_mpm, dz_mpm, xp
            )
            fx_pmm, fy_pmm, fz_pmm = _tensor_vec_mul(
                diff_pmm_g, dx_pmm, dy_pmm, dz_pmm, xp
            )
            fx_mmm, fy_mmm, fz_mmm = _tensor_vec_mul(
                diff_mmm_g, dx_mmm, dy_mmm, dz_mmm, xp
            )

            div_x = (
                (fx_ppp + fx_pmp + fx_ppm + fx_pmm)
                - (fx_mpp + fx_mmp + fx_mpm + fx_mmm)
            ) / (4.0 * dx)
            div_y = (
                (fy_ppp + fy_mpp + fy_ppm + fy_mpm)
                - (fy_pmp + fy_mmp + fy_pmm + fy_mmm)
            ) / (4.0 * dy)
            div_z = (
                (fz_ppp + fz_mpp + fz_pmp + fz_mmp)
                - (fz_ppm + fz_mpm + fz_pmm + fz_mmm)
            ) / (4.0 * dz)
            div_flux = div_x + div_y + div_z

            num = b + dt * (div_flux - c_000 * c000_cf)
            x_cand = num / denom

            sl = (slice(pi, None, 2), slice(pj, None, 2), slice(pk, None, 2))
            x_sub = xp.where(valid_g[sl], x_cand[sl], 0.0)
            x[sl] = x_sub
            x_pad[(pi + 1) : -1 : 2, (pj + 1) : -1 : 2, (pk + 1) : -1 : 2] = x_sub

            # Keep outer ghost ring consistent with updated boundary voxels
            x_pad[0, 1:-1, 1:-1] = x[0, :, :]
            x_pad[-1, 1:-1, 1:-1] = x[-1, :, :]
            x_pad[1:-1, 0, 1:-1] = x[:, 0, :]
            x_pad[1:-1, -1, 1:-1] = x[:, -1, :]
            x_pad[1:-1, 1:-1, 0] = x[:, :, 0]
            x_pad[1:-1, 1:-1, -1] = x[:, :, -1]

        ax = _A(
            x,
            valid_g,
            wm_g,
            gm_g,
            float(wm_alpha),
            float(gm_alpha),
            diff_ppp_g,
            diff_mpp_g,
            diff_pmp_g,
            diff_ppm_g,
            diff_mmp_g,
            diff_mpm_g,
            diff_pmm_g,
            diff_mmm_g,
            dx,
            dy,
            dz,
            dt,
        )
        r = b - ax
        r[~valid_g] = 0.0

    return x.astype(c.dtype, copy=False)

def compute_implicit_conjugate_gradient(
    c,
    valid_mask,
    wm_mask,
    gm_mask,
    wm_alpha,
    gm_alpha,
    diff_ppp,
    diff_mpp,
    diff_pmp,
    diff_ppm,
    diff_mmp,
    diff_mpm,
    diff_pmm,
    diff_mmm,
    dx,
    dy,
    dz,
    dt,
    verbose_midstep=True,
    tol=10e-10,
    step_idx=None,
    max_iter=1000,
):

    xp = get_array_module(c)

    c_g = xp.asarray(c)
    wm_g = xp.asarray(wm_mask, dtype=bool)
    gm_g = xp.asarray(gm_mask, dtype=bool)
    valid_g = xp.asarray(valid_mask, dtype=bool)

    # our initial guess
    x = c_g.copy()
    # our target value in the system
    b = xp.zeros_like(c_g)

    # alpha matrix for each cell
    alpha = xp.zeros_like(c_g)
    alpha[wm_g] = wm_alpha
    alpha[gm_g] = gm_alpha

    # because we are using IMEX (so that conjugate gradient can actually solver the linear system)
    # our b = alpha * c_curr (1 - c_curr) + c_curr. Boundary conditions are always zero outside of
    # valid cells, so we don't need to account for that.
    b = dt * alpha * c_g * (1 - c_g) + c_g

    ax = _A(
        x,
        valid_mask,
        wm_mask,
        gm_mask,
        wm_alpha,
        gm_alpha,
        diff_ppp,
        diff_mpp,
        diff_pmp,
        diff_ppm,
        diff_mmp,
        diff_mpm,
        diff_pmm,
        diff_mmm,
        dx,
        dy,
        dz,
        dt,
    )
    r = b - ax
    d = r

    b[~valid_g] = 0
    r[~valid_g] = 0
    d[~valid_g] = 0

    for it in range(max_iter):
        max_r = xp.max(xp.abs(r))
        if verbose_midstep:
            max_r_val = float(max_r.get()) if hasattr(max_r, "get") else float(max_r)
            ratio = max_r_val / tol if tol > 0 else float("inf")
            print(
                f"[DEBUG] step={step_idx}, iter={it}, max|r|={max_r_val:.3e}, tol={tol:.3e}, ratio={ratio:.2f}x"
            )
        if max_r < tol:
            break

        ad = _A(
            d,
            valid_mask,
            wm_mask,
            gm_mask,
            wm_alpha,
            gm_alpha,
            diff_ppp,
            diff_mpp,
            diff_pmp,
            diff_ppm,
            diff_mmp,
            diff_mpm,
            diff_pmm,
            diff_mmm,
            dx,
            dy,
            dz,
            dt,
        )
        # otherwise, we need to calculate the next guess
        dTAd = xp.vdot(d, ad)
        dir_shift = xp.vdot(r, r) / dTAd

        x_next = x + dir_shift * d
        r_next = r - dir_shift * ad
        beta = xp.vdot(r_next, r_next) / xp.vdot(r, r)
        d_next = r_next + beta * d

        x = x_next
        r = r_next
        d = d_next

        x[~valid_g] = 0
        r[~valid_g] = 0
        d[~valid_g] = 0

    return x
