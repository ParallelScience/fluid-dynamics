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
from step_1 import build_k_grids, compute_and_save_derivatives_per_t, compute_and_save_temporal_derivs_per_interval, make_slice_figure_scalar

def robust_parse_int_after_token(name, token):
    """
    Parse an integer immediately following a specific token within a filename.

    Parameters
    ----------
    name : str
        Filename to parse.
    token : str
        Token string immediately before the integer sequence.

    Returns
    -------
    val : int or None
        Parsed integer if token is found and digits follow; otherwise None.

    Notes
    -----
    - The parser locates the first occurrence of token and reads consecutive digits following it.
    - Returns None when the token is not found or when no digits follow the token.
    """
    pos = name.find(token)
    if pos < 0:
        return None
    start = pos + len(token)
    end = start
    while end < len(name) and name[end].isdigit():
        end += 1
    if end == start:
        return None
    try:
        return int(name[start:end])
    except Exception:
        return None


def find_derivative_files(data_dir):
    """
    Discover derivative and temporal derivative files and map them to time indices.

    Parameters
    ----------
    data_dir : str
        Directory where files are stored.

    Returns
    -------
    deriv_map : dict
        Mapping t -> filepath for derivatives_spectral_tXX_*.npz.
    temp_map : dict
        Mapping t -> filepath for temporal_derivs_dt1_tXX_to_tYY_*.npz.

    Notes
    -----
    - Derivative time index is parsed after token 'derivatives_spectral_t'.
    - Temporal interval start index is parsed after token 'dt1_t'.
    - When multiple files for the same key exist, the lexicographically first is retained.
    """
    deriv_files = sorted(glob.glob(os.path.join(data_dir, "derivatives_spectral_t*.npz")))
    temp_files = sorted(glob.glob(os.path.join(data_dir, "temporal_derivs_dt1_t*_to_t*.npz")))
    deriv_map = {}
    for f in deriv_files:
        base = os.path.basename(f)
        t = robust_parse_int_after_token(base, "derivatives_spectral_t")
        if t is None:
            t = robust_parse_int_after_token(base, "_t")
        if t is not None and t not in deriv_map:
            deriv_map[t] = f
    temp_map = {}
    for f in temp_files:
        base = os.path.basename(f)
        t = robust_parse_int_after_token(base, "dt1_t")
        if t is None:
            t = robust_parse_int_after_token(base, "_t")
        if t is not None and t not in temp_map:
            temp_map[t] = f
    return deriv_map, temp_map


def ensure_derivatives_exist(data_dir, data_path, timestamp_str):
    """
    Ensure required spectral and temporal derivative files exist; compute them if missing.

    Parameters
    ----------
    data_dir : str
        Directory to save files.
    data_path : str
        Absolute path to the provided system.npy dataset.
    timestamp_str : str
        Timestamp to tag output filenames.

    Returns
    -------
    deriv_map : dict
        Mapping t -> derivatives file paths.
    temp_map : dict
        Mapping t -> temporal derivatives file paths.

    Notes
    -----
    - If any required files are missing, the function computes derivatives for all times and all intervals.
    - Uses FFT-based derivatives under periodic boundary conditions.
    """
    deriv_map, temp_map = find_derivative_files(data_dir)
    need_compute = False
    if len(deriv_map) < 10 or len(temp_map) < 9:
        need_compute = True
    if not need_compute:
        return deriv_map, temp_map
    data = np.load(data_path)
    v_all = data[:, 0:3, ...]
    rho_all = data[:, 3, ...]
    n_time = data.shape[0]
    n = data.shape[2]
    L = 1.0
    dt = 1.0
    kx, ky, kz, k2 = build_k_grids(n, L)
    for t in range(n_time):
        rho_t = rho_all[t]
        vx_t = v_all[t, 0]
        vy_t = v_all[t, 1]
        vz_t = v_all[t, 2]
        compute_and_save_derivatives_per_t(t, rho_t, vx_t, vy_t, vz_t, kx, ky, kz, k2, timestamp_str, data_dir)
    for t in range(n_time - 1):
        rho_t = rho_all[t]
        rho_tp1 = rho_all[t + 1]
        vx_t = v_all[t, 0]
        vy_t = v_all[t, 1]
        vz_t = v_all[t, 2]
        vx_tp1 = v_all[t + 1, 0]
        vy_tp1 = v_all[t + 1, 1]
        vz_tp1 = v_all[t + 1, 2]
        compute_and_save_temporal_derivs_per_interval(t, rho_t, rho_tp1, vx_t, vy_t, vz_t, vx_tp1, vy_tp1, vz_tp1, dt, timestamp_str, data_dir)
    deriv_map, temp_map = find_derivative_files(data_dir)
    return deriv_map, temp_map


def load_deriv_fields_for_time(deriv_filepath):
    """
    Load required spatial derivatives for a specific time.

    Parameters
    ----------
    deriv_filepath : str
        File path to derivatives_spectral_tXX_*.npz.

    Returns
    -------
    div_rhov : ndarray
        Divergence of mass flux ∇·(ρv), shape (n, n, n), units density per time.
    adv : ndarray
        Advective acceleration (v·∇)v, shape (3, n, n, n), units length per time^2.
    """
    data = np.load(deriv_filepath)
    div_rhov = data["div_rhov"].astype(np.float64)
    adv = data["advective_accel"].astype(np.float64)
    return div_rhov, adv


def load_temp_fields_for_interval(temp_filepath):
    """
    Load temporal derivatives for a given interval.

    Parameters
    ----------
    temp_filepath : str
        File path to temporal_derivs_dt1_tXX_to_tYY_*.npz.

    Returns
    -------
    drho_dt : ndarray
        Density time derivative Δρ/Δt, shape (n, n, n), units density per time.
    dv_dt : ndarray
        Velocity time derivative Δv/Δt, shape (3, n, n, n), units length per time^2.
    """
    data = np.load(temp_filepath)
    drho_dt = data["drho_dt"].astype(np.float64)
    dv_dt = data["dv_dt"].astype(np.float64)
    return drho_dt, dv_dt


def compute_scalar_metrics(target, residual):
    """
    Compute scalar error metrics between a target field and a residual field.

    Parameters
    ----------
    target : ndarray
        Target scalar field T, units arbitrary, shape (...).
    residual : ndarray
        Residual scalar field R, units same as T, shape (...).

    Returns
    -------
    mae : float
        Mean absolute error of R, units of T.
    rmse : float
        Root mean square error of R, units of T.
    mre : float
        Mean relative error mean(|R|/(|T|+eps)), dimensionless.
    eps : float
        Stabilization constant added to |T| in denominator.

    Notes
    -----
    - eps is chosen as max(1e-12, 1e-6 * std(|T|)) to avoid division-by-near-zero while preserving scale.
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
    Compute vector error metrics using magnitudes of target and residual vector fields.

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
        Mean relative error based on magnitudes mean(|R|/(|T|+eps)).
    eps : float
        Stabilization constant used in the denominator.

    Notes
    -----
    - Magnitudes are computed pointwise to form scalar fields for metric evaluation.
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
    Save scalar and vector residual fields into a compressed NPZ file.

    Parameters
    ----------
    filepath : str
        Output path for the residual file.
    r_m : ndarray
        Scalar residual field R_M, shape (n, n, n), units density per time.
    r_v : ndarray
        Vector residual field R_V, shape (3, n, n, n), units length per time^2.

    Returns
    -------
    outpath : str
        The path to the saved NPZ file.

    Notes
    -----
    - Arrays are saved as float32 to reduce disk usage while preserving essential precision.
    """
    r_m32 = r_m.astype(np.float32)
    r_v32 = r_v.astype(np.float32)
    np.savez_compressed(filepath, R_M=r_m32, R_V=r_v32)
    return filepath


def make_histogram(values, title, xlabel, plot_name, plot_idx, timestamp_str, data_dir):
    """
    Save a histogram for a 1D array of values with clear labeling and high resolution.

    Parameters
    ----------
    values : ndarray
        1D array of values to histogram, units per xlabel.
    title : str
        Plot title, concise and descriptive.
    xlabel : str
        X-axis label including units.
    plot_name : str
        Base filename used for the plot.
    plot_idx : int
        Plot sequence index for filename uniqueness.
    timestamp_str : str
        Timestamp string for filename uniqueness.
    data_dir : str
        Directory where the plot is saved.

    Returns
    -------
    filepath : str
        The file path of the saved histogram.

    Notes
    -----
    - Uses 100 bins and sets x-axis to log-scale if strictly positive values span >= 1e3 dynamic range.
    - Includes grid lines and tight layout for readability.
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
    filepath = data_dir + plot_name + "_" + str(plot_idx) + "_" + timestamp_str + ".png"
    plt.savefig(filepath, dpi=300)
    plt.close(fig)
    return filepath


if __name__ == '__main__':
    data_dir = "data/"
    data_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Brandeis/Fluids/data/system.npy"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    deriv_map, temp_map = ensure_derivatives_exist(data_dir, data_path, timestamp)
    intervals = []
    for t in sorted(temp_map.keys()):
        if t in deriv_map and (t + 1) in deriv_map:
            intervals.append(t)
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
        outpath = data_dir + "residuals_balance_t" + str(t).zfill(2) + "_to_t" + str(t + 1).zfill(2) + "_" + timestamp + ".npz"
        saved = save_residuals(outpath, r_m, r_v)
        saved_residual_files.append(saved)
        if t == rep_t:
            n = r_m.shape[0]
            z_index = n // 2
            L = 1.0
            extent = [0.0, L, 0.0, L]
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
            p1 = make_slice_figure_scalar(
                [s_m_slice, t_m_slice, r_m_slice],
                ["S_M = - div(rho v) slice z=L/2", "T_M = d rho / dt slice z=L/2", "R_M = T_M - S_M slice z=L/2"],
                extent,
                "Density rate [arb. units per time]",
                "mass_balance_slices",
                plot_idx,
                timestamp,
                data_dir
            )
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
            p3 = make_slice_figure_scalar(
                [s_v_slice, t_v_slice, r_v_slice],
                ["|S_V| = |-(v·∇)v| slice z=L/2", "|T_V| = |dv/dt| slice z=L/2", "|R_V| = |T_V - S_V| slice z=L/2"],
                extent,
                "Acceleration [arb. length per time^2]",
                "momentum_balance_slices",
                plot_idx,
                timestamp,
                data_dir
            )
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