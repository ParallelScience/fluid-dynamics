# filename: codebase/step_2.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import glob
import numpy as np
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt
from datetime import datetime
from step_1 import make_slice_figure_scalar


def find_derivative_files(data_dir):
    """
    Discover and index derivative and temporal derivative files produced in Step 1.

    Parameters
    ----------
    data_dir : str
        Directory where derivative files are stored.

    Returns
    -------
    deriv_map : dict
        Mapping from time index t (int) to filepath of spectral derivative NPZ for that time.
    temp_map : dict
        Mapping from start time index t (int) to filepath of temporal derivative NPZ for interval t->t+1.

    Notes
    -----
    - Derivative files are expected to match: derivatives_spectral_tXX_*.npz
    - Temporal files are expected to match: temporal_derivs_dt1_tXX_to_tYY_*.npz
    - If multiple files per key are found, the first sorted by name is used.
    """
    deriv_files = sorted(glob.glob(os.path.join(data_dir, "derivatives_spectral_t*.npz")))
    temp_files = sorted(glob.glob(os.path.join(data_dir, "temporal_derivs_dt1_t*_to_t*.npz")))
    deriv_map = {}
    for f in deriv_files:
        base = os.path.basename(f)
        try:
            idx_start = base.index("t") + 1
            idx_end = base.index("_", idx_start)
            tstr = base[idx_start:idx_end]
            t = int(tstr)
            if t not in deriv_map:
                deriv_map[t] = f
        except Exception:
            continue
    temp_map = {}
    for f in temp_files:
        base = os.path.basename(f)
        try:
            idx_t = base.index("t") + 1
            idx_to = base.index("_to_")
            tstr = base[idx_t:idx_to]
            t = int(tstr)
            if t not in temp_map:
                temp_map[t] = f
        except Exception:
            continue
    return deriv_map, temp_map


def load_deriv_fields_for_time(deriv_filepath):
    """
    Load spatial derivative fields for a given time slice from the NPZ file.

    Parameters
    ----------
    deriv_filepath : str
        Path to NPZ file saving derivatives for a specific time.

    Returns
    -------
    div_rhov : ndarray
        Divergence of mass flux, shape (n, n, n), units density per time.
    adv : ndarray
        Advective acceleration components (3, n, n, n), units length per time^2.
    """
    data = np.load(deriv_filepath)
    div_rhov = data["div_rhov"].astype(np.float64)
    adv = data["advective_accel"].astype(np.float64)
    return div_rhov, adv


def load_temp_fields_for_interval(temp_filepath):
    """
    Load temporal derivative fields for a given time interval from the NPZ file.

    Parameters
    ----------
    temp_filepath : str
        Path to NPZ file saving temporal derivatives for an interval t->t+1.

    Returns
    -------
    drho_dt : ndarray
        Density time derivative, shape (n, n, n), units density per time.
    dv_dt : ndarray
        Velocity time derivative components (3, n, n, n), units length per time^2.
    """
    data = np.load(temp_filepath)
    drho_dt = data["drho_dt"].astype(np.float64)
    dv_dt = data["dv_dt"].astype(np.float64)
    return drho_dt, dv_dt


def compute_scalar_metrics(target, residual):
    """
    Compute scalar error metrics between a target field and its residual.

    Parameters
    ----------
    target : ndarray
        Target scalar field, shape (...), units arbitrary.
    residual : ndarray
        Residual scalar field, shape (...), same units as target.

    Returns
    -------
    mae : float
        Mean absolute error of residual, same units as target.
    rmse : float
        Root mean square error of residual, same units as target.
    mre : float
        Mean relative error, dimensionless, computed as mean(|R|/(|T|+eps)).
    eps : float
        Epsilon used to stabilize relative error denominator.

    Notes
    -----
    - Epsilon is chosen as max(1e-12, 1e-6 * std(|target|)) to reduce division by near-zero risk while preserving scale.
    """
    r = residual.ravel()
    t = target.ravel()
    abs_r = np.abs(r)
    mae = float(np.mean(abs_r))
    rmse = float(np.sqrt(np.mean(r * r)))
    t_abs = np.abs(t)
    eps = max(1e-12, 1e-6 * float(np.std(t_abs)))
    mre = float(np.mean(abs_r / (t_abs + eps)))
    return mae, rmse, mre, eps


def compute_vector_metrics(target_vec, residual_vec):
    """
    Compute vector error metrics using magnitudes of target and residual vectors.

    Parameters
    ----------
    target_vec : ndarray
        Target vector field, shape (3, n, n, n), units arbitrary.
    residual_vec : ndarray
        Residual vector field, shape (3, n, n, n), same units as target.

    Returns
    -------
    mae : float
        Mean absolute error of residual magnitude.
    rmse : float
        Root mean square error of residual magnitude.
    mre : float
        Mean relative error based on magnitudes: mean(|R|/(|T|+eps)).
    eps : float
        Epsilon used for relative error stabilization.

    Notes
    -----
    - Epsilon is scaled from the standard deviation of the target magnitudes.
    """
    rx = residual_vec[0]
    ry = residual_vec[1]
    rz = residual_vec[2]
    tx = target_vec[0]
    ty = target_vec[1]
    tz = target_vec[2]
    rmag = np.sqrt(rx * rx + ry * ry + rz * rz)
    tmag = np.sqrt(tx * tx + ty * ty + tz * tz)
    r_flat = rmag.ravel()
    t_flat = tmag.ravel()
    mae = float(np.mean(np.abs(r_flat)))
    rmse = float(np.sqrt(np.mean(r_flat * r_flat)))
    eps = max(1e-12, 1e-6 * float(np.std(t_flat)))
    mre = float(np.mean(r_flat / (t_flat + eps)))
    return mae, rmse, mre, eps


def save_residuals(filepath, r_m, r_v):
    """
    Save residual fields to a compressed NPZ file.

    Parameters
    ----------
    filepath : str
        Output NPZ filepath.
    r_m : ndarray
        Scalar mass residual, shape (n, n, n), units density per time.
    r_v : ndarray
        Vector momentum residual, shape (3, n, n, n), units length per time^2.

    Returns
    -------
    outpath : str
        The saved file path.

    Notes
    -----
    - Arrays are saved in float32 to reduce disk usage.
    """
    r_m32 = r_m.astype(np.float32)
    r_v32 = r_v.astype(np.float32)
    np.savez_compressed(filepath, R_M=r_m32, R_V=r_v32)
    return filepath


def make_histogram(values, title, xlabel, plot_name, plot_idx, timestamp_str, data_dir):
    """
    Create and save a histogram plot for non-negative values.

    Parameters
    ----------
    values : ndarray
        1D array of values to histogram, units per xlabel.
    title : str
        Plot title.
    xlabel : str
        X-axis label including units.
    plot_name : str
        Base filename for the plot.
    plot_idx : int
        Plot sequence number.
    timestamp_str : str
        Timestamp used in filename.
    data_dir : str
        Directory where the plot is saved.

    Returns
    -------
    filepath : str
        The saved plot filepath.

    Notes
    -----
    - Uses 100 bins; log-scale is applied on x-axis if strictly positive data span >= 1e3 dynamic range.
    - Grid and tight layout are enforced.
    """
    arr = values[np.isfinite(values)]
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.5))
    if arr.size > 0:
        dmin = float(np.min(arr))
        dmax = float(np.max(arr))
        use_logx = False
        if dmin > 0.0 and dmax > 0.0:
            if dmax / dmin >= 1e3:
                use_logx = True
        ax.hist(arr, bins=100, color="tab:blue", alpha=0.85)
        if use_logx:
            ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    filepath = os.path.join(data_dir, plot_name + "_" + str(plot_idx) + "_" + timestamp_str + ".png")
    plt.savefig(filepath, dpi=300)
    plt.close(fig)
    return filepath


if __name__ == '__main__':
    data_dir = "data/"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    L = 1.0
    n = 128
    z_index = n // 2
    extent = [0.0, L, 0.0, L]
    deriv_map, temp_map = find_derivative_files(data_dir)
    if len(deriv_map) == 0 or len(temp_map) == 0:
        print("Required derivative or temporal files not found in data/. Please run Step 1 first.")
        sys.exit(1)
    intervals = []
    for t in range(0, max(deriv_map.keys()) + 1):
        if t in temp_map and t in deriv_map:
            intervals.append(t)
    intervals = [t for t in intervals if (t + 1) in deriv_map and t in temp_map]
    if len(intervals) == 0:
        print("No valid time intervals found for residual computation.")
        sys.exit(1)
    rep_t = 4
    if rep_t not in intervals:
        rep_t = intervals[len(intervals) // 2]
    saved_residual_files = []
    for t in intervals:
        deriv_file_t = deriv_map[t]
        temp_file_t = temp_map[t]
        div_rhov_t, adv_t = load_deriv_fields_for_time(deriv_file_t)
        drho_dt_t, dv_dt_t = load_temp_fields_for_interval(temp_file_t)
        s_m = -div_rhov_t
        t_m = drho_dt_t
        r_m = t_m - s_m
        s_v = -adv_t
        t_v = dv_dt_t
        r_v = t_v - s_v
        outpath = os.path.join(data_dir, "residuals_balance_t" + str(t).zfill(2) + "_to_t" + str(t + 1).zfill(2) + "_" + timestamp + ".npz")
        saved = save_residuals(outpath, r_m, r_v)
        saved_residual_files.append(saved)
        if t == rep_t:
            r_m_abs = np.abs(r_m)
            r_v_mag = np.sqrt(r_v[0] * r_v[0] + r_v[1] * r_v[1] + r_v[2] * r_v[2])
            s_v_mag = np.sqrt(s_v[0] * s_v[0] + s_v[1] * s_v[1] + s_v[2] * s_v[2])
            t_v_mag = np.sqrt(t_v[0] * t_v[0] + t_v[1] * t_v[1] + t_v[2] * t_v[2])
            s_m_slice = s_m[..., z_index]
            t_m_slice = t_m[..., z_index]
            r_m_slice = r_m[..., z_index]
            s_v_slice = s_v_mag[..., z_index]
            t_v_slice = t_v_mag[..., z_index]
            r_v_slice = r_v_mag[..., z_index]
            plot_idx = 1
            p1 = make_slice_figure_scalar([
                s_m_slice,
                t_m_slice,
                r_m_slice
            ], [
                "S_M = - div(rho v) slice z=L/2",
                "T_M = d rho / dt slice z=L/2",
                "R_M = T_M - S_M slice z=L/2"
            ], extent, "Density rate [arb. units per time]", "mass_balance_slices", plot_idx, timestamp, data_dir)
            print(p1)
            plot_idx += 1
            p2 = make_histogram(
                r_m_abs.ravel(),
                "Histogram of |R_M| over domain (t=" + str(t) + " to t=" + str(t + 1) + ")",
                "|R_M| [arb. units per time]",
                "mass_balance_hist",
                plot_idx,
                timestamp,
                data_dir
            )
            print(p2)
            plot_idx = 1
            p3 = make_slice_figure_scalar([
                s_v_slice,
                t_v_slice,
                r_v_slice
            ], [
                "|S_V| = |-(v·∇)v| slice z=L/2",
                "|T_V| = |dv/dt| slice z=L/2",
                "|R_V| = |T_V - S_V| slice z=L/2"
            ], extent, "Acceleration [arb. length per time^2]", "momentum_balance_slices", plot_idx, timestamp, data_dir)
            print(p3)
            plot_idx += 1
            p4 = make_histogram(
                r_v_mag.ravel(),
                "Histogram of |R_V| over domain (t=" + str(t) + " to t=" + str(t + 1) + ")",
                "|R_V| [arb. length per time^2]",
                "momentum_balance_hist",
                plot_idx,
                timestamp,
                data_dir
            )
            print(p4)
            mae_m, rmse_m, mre_m, eps_m = compute_scalar_metrics(t_m, r_m)
            mae_v, rmse_v, mre_v, eps_v = compute_vector_metrics(t_v, r_v)
            print("Representative interval t=" + str(t) + " to t=" + str(t + 1) + " mass residual metrics:")
            print("MAE=" + str(mae_m) + ", RMSE=" + str(rmse_m) + ", MRE=" + str(mre_m) + ", eps=" + str(eps_m))
            print("Representative interval t=" + str(t) + " to t=" + str(t + 1) + " momentum residual magnitude metrics:")
            print("MAE=" + str(mae_v) + ", RMSE=" + str(rmse_v) + ", MRE=" + str(mre_v) + ", eps=" + str(eps_v))
    print("Saved residual files:")
    for p in saved_residual_files:
        print(p)