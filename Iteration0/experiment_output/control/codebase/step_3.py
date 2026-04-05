# filename: codebase/step_3.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import glob
import numpy as np
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt
from datetime import datetime
from step_2 import ensure_derivatives_exist, load_temp_fields_for_interval, compute_scalar_metrics, compute_vector_metrics, find_derivative_files


def find_residual_files_map(data_dir):
    """
    Build a mapping from interval start index t to the corresponding residual file path.

    Parameters
    ----------
    data_dir : str
        Directory where residual files are stored.

    Returns
    -------
    residual_map : dict
        Dictionary mapping t (int) to filepath (str) for files matching residuals_balance_tXX_to_tYY_*.npz.

    Notes
    -----
    - In case multiple files for the same t exist, the lexicographically first file is retained.
    - The function parses the start index immediately after the token 'residuals_balance_t'.
    """
    files = sorted(glob.glob(data_dir + "residuals_balance_t*_to_t*.npz"))
    residual_map = {}
    token = "residuals_balance_t"
    for f in files:
        base = f.split('/')[-1]
        pos = base.find(token)
        if pos < 0:
            continue
        start = pos + len(token)
        end = start
        while end < len(base) and base[end].isdigit():
            end += 1
        if end == start:
            continue
        try:
            t = int(base[start:end])
            if t not in residual_map:
                residual_map[t] = f
        except Exception:
            continue
    return residual_map


def pearsonr_stable(x, y):
    """
    Compute the Pearson correlation coefficient between two 1D arrays in a numerically stable way.

    Parameters
    ----------
    x : ndarray
        1D array of values.
    y : ndarray
        1D array of values, same shape as x.

    Returns
    -------
    r : float
        Pearson correlation coefficient in [-1, 1]. Returns np.nan if undefined.

    Notes
    -----
    - Uses centered covariance divided by product of standard deviations.
    - If either standard deviation is zero or arrays are empty, returns np.nan.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = x.size
    if n == 0 or y.size != n:
        return np.nan
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    sx = np.sqrt(np.mean(xm * xm))
    sy = np.sqrt(np.mean(ym * ym))
    if sx <= 0.0 or sy <= 0.0:
        return np.nan
    r = np.mean(xm * ym) / (sx * sy)
    return float(r)


def make_metrics_summary_plot(t_list, mass_metrics, mom_metrics, plot_name, plot_idx, timestamp_str, data_dir):
    """
    Create and save a 2x3 multi-panel figure summarizing MAE, RMSE, and MRE over time
    for mass (top row) and momentum (bottom row) balance residuals.

    Parameters
    ----------
    t_list : list of int
        Sorted list of interval start indices.
    mass_metrics : dict
        Dictionary with keys 'mae', 'rmse', 'mre' mapped to lists over intervals.
    mom_metrics : dict
        Dictionary with keys 'mae', 'rmse', 'mre' mapped to lists over intervals.
    plot_name : str
        Base filename for the saved plot.
    plot_idx : int
        Plot sequence index used in file naming.
    timestamp_str : str
        Timestamp string for filename uniqueness.
    data_dir : str
        Directory to save the plot.

    Returns
    -------
    filepath : str
        The filepath of the saved plot.

    Notes
    -----
    - Top row (mass): y-units are density per time for MAE and RMSE, dimensionless for MRE.
    - Bottom row (momentum): y-units are length per time^2 for MAE and RMSE, dimensionless for MRE.
    - Grid and tight layout are applied for readability.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 8.0))
    titles_top = ["Mass MAE", "Mass RMSE", "Mass MRE"]
    ylabels_top = ["MAE [density per time]", "RMSE [density per time]", "MRE [dimensionless]"]
    titles_bot = ["Momentum MAE", "Momentum RMSE", "Momentum MRE"]
    ylabels_bot = ["MAE [length per time^2]", "RMSE [length per time^2]", "MRE [dimensionless]"]
    x = np.array(t_list, dtype=np.int64)
    top_vals = [np.array(mass_metrics["mae"]), np.array(mass_metrics["rmse"]), np.array(mass_metrics["mre"])]
    bot_vals = [np.array(mom_metrics["mae"]), np.array(mom_metrics["rmse"]), np.array(mom_metrics["mre"])]
    for j in range(3):
        ax = axes[0, j]
        ax.plot(x, top_vals[j], marker="o", linestyle="-", color="tab:blue", label="Mass")
        ax.set_title(titles_top[j])
        ax.set_xlabel("Interval start t [index]")
        ax.set_ylabel(ylabels_top[j])
        ax.grid(True, linestyle="--", alpha=0.4)
    for j in range(3):
        ax = axes[1, j]
        ax.plot(x, bot_vals[j], marker="s", linestyle="-", color="tab:orange", label="Momentum")
        ax.set_title(titles_bot[j])
        ax.set_xlabel("Interval start t [index]")
        ax.set_ylabel(ylabels_bot[j])
        ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    filepath = data_dir + plot_name + "_" + str(plot_idx) + "_" + timestamp_str + ".png"
    plt.savefig(filepath, dpi=300)
    plt.close(fig)
    return filepath


def make_quiver_slice_plot(rv_vec, extent, z_index, step, plot_name, plot_idx, timestamp_str, data_dir):
    """
    Create and save a quiver plot for the momentum residual vector field on a 2D slice.

    Parameters
    ----------
    rv_vec : ndarray
        Momentum residual vector field, shape (3, n, n, n), units length per time^2.
    extent : list or tuple
        Extent for axes [xmin, xmax, ymin, ymax], in spatial arbitrary units.
    z_index : int
        Index for the z-slice to visualize.
    step : int
        Subsampling step to reduce arrow density.
    plot_name : str
        Base filename for the saved plot.
    plot_idx : int
        Plot sequence index used in file naming.
    timestamp_str : str
        Timestamp string for filename uniqueness.
    data_dir : str
        Directory where the plot is saved.

    Returns
    -------
    filepath : str
        The filepath of the saved plot.

    Notes
    -----
    - Uses the x and y components of the residual vector for arrows.
    - Units: axes in arbitrary length units; vector components in length per time^2.
    - Grid and tight layout are applied for clarity.
    """
    rvx = rv_vec[0][..., z_index]
    rvy = rv_vec[1][..., z_index]
    n = rvx.shape[0]
    xs = np.linspace(extent[0], extent[1], n)[::step]
    ys = np.linspace(extent[2], extent[3], n)[::step]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    U = rvx[::step, ::step]
    V = rvy[::step, ::step]
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 6.5))
    ax.quiver(X, Y, U, V, angles="xy", scale_units="xy", scale=None, color="k", width=0.0015)
    ax.set_title("Momentum residual quiver at z=L/2")
    ax.set_xlabel("x [arb. units]")
    ax.set_ylabel("y [arb. units]")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    filepath = data_dir + plot_name + "_" + str(plot_idx) + "_" + timestamp_str + ".png"
    plt.savefig(filepath, dpi=300)
    plt.close(fig)
    return filepath


def make_scatter_correlation_plots(rv_vec, fp_vec, fv_vec, sample_size, plot_name, plot_idx, timestamp_str, data_dir):
    """
    Create and save a multi-panel scatter plot to visualize correlations between residual momentum components
    and hypothesized force components (pressure-like FP and viscous-like Fν).

    Parameters
    ----------
    rv_vec : ndarray
        Residual momentum vector field, shape (3, n, n, n).
    fp_vec : ndarray
        Hypothesized pressure-gradient-like force vector field, shape (3, n, n, n).
    fv_vec : ndarray
        Hypothesized viscous-like force vector field, shape (3, n, n, n).
    sample_size : int
        Maximum number of points to subsample for plotting.
    plot_name : str
        Base filename for the saved plot.
    plot_idx : int
        Plot sequence index for filename uniqueness.
    timestamp_str : str
        Timestamp string for filename uniqueness.
    data_dir : str
        Directory where the plot is saved.

    Returns
    -------
    filepath : str
        The filepath of the saved plot.

    Notes
    -----
    - The top row shows R_V component vs FP component for x, y, z.
    - The bottom row shows R_V component vs Fν component for x, y, z.
    - Pearson r for each pair is displayed in the subplot title.
    - Only a subsample is plotted for speed; correlations are computed over the full domain elsewhere.
    """
    comps = ["x", "y", "z"]
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.0))
    rng = np.random.RandomState(12345)
    n = rv_vec.shape[1]
    total_pts = n * n * n
    m = min(sample_size, total_pts)
    if m < total_pts:
        idx = rng.choice(total_pts, size=m, replace=False)
    else:
        idx = np.arange(total_pts, dtype=np.int64)
    for j in range(3):
        rvj = rv_vec[j].ravel()
        fpj = fp_vec[j].ravel()
        fvj = fv_vec[j].ravel()
        rv_s = rvj[idx]
        fp_s = fpj[idx]
        fv_s = fvj[idx]
        ax_top = axes[0, j]
        ax_top.scatter(fp_s, rv_s, s=5, alpha=0.3, color="tab:blue")
        ax_top.set_title("R_V" + comps[j] + " vs FP" + comps[j])
        ax_top.set_xlabel("FP" + comps[j] + " [length per time^2]")
        ax_top.set_ylabel("R_V" + comps[j] + " [length per time^2]")
        ax_top.grid(True, linestyle="--", alpha=0.4)
        ax_bot = axes[1, j]
        ax_bot.scatter(fv_s, rv_s, s=5, alpha=0.3, color="tab:orange")
        ax_bot.set_title("R_V" + comps[j] + " vs Fnu" + comps[j])
        ax_bot.set_xlabel("Fnu" + comps[j] + " [length per time^2]")
        ax_bot.set_ylabel("R_V" + comps[j] + " [length per time^2]")
        ax_bot.grid(True, linestyle="--", alpha=0.4)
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
    residual_map = find_residual_files_map(data_dir)
    intervals = []
    for t in sorted(temp_map.keys()):
        if t in residual_map:
            intervals.append(t)
    if len(intervals) == 0:
        print("No residual files found. Please run step_2 to generate residuals.")
        exit(1)
    mass_mae = []
    mass_rmse = []
    mass_mre = []
    mom_mae = []
    mom_rmse = []
    mom_mre = []
    for t in intervals:
        temp_file = residual_map[t].replace("residuals_balance", "temporal_derivs_dt1").replace("_to_t" + str(t + 1).zfill(2), "")
        if not os.path.exists(temp_file):
            drho_dt_t, dv_dt_t = load_temp_fields_for_interval(temp_map[t])
        else:
            drho_dt_t, dv_dt_t = load_temp_fields_for_interval(temp_file)
        data_res = np.load(residual_map[t])
        r_m = data_res["R_M"].astype(np.float64)
        r_v = data_res["R_V"].astype(np.float64)
        mae_m, rmse_m, mre_m, eps_m = compute_scalar_metrics(drho_dt_t, r_m)
        mae_v, rmse_v, mre_v, eps_v = compute_vector_metrics(dv_dt_t, r_v)
        mass_mae.append(mae_m)
        mass_rmse.append(rmse_m)
        mass_mre.append(mre_m)
        mom_mae.append(mae_v)
        mom_rmse.append(rmse_v)
        mom_mre.append(mre_v)
    mass_metrics = {"mae": mass_mae, "rmse": mass_rmse, "mre": mass_mre}
    mom_metrics = {"mae": mom_mae, "rmse": mom_rmse, "mre": mom_mre}
    p_summary = make_metrics_summary_plot(
        intervals,
        mass_metrics,
        mom_metrics,
        "residual_metrics_summary",
        1,
        timestamp,
        data_dir
    )
    print(p_summary)
    avg_mass_mae = float(np.mean(mass_mae))
    avg_mass_rmse = float(np.mean(mass_rmse))
    avg_mass_mre = float(np.mean(mass_mre))
    avg_mom_mae = float(np.mean(mom_mae))
    avg_mom_rmse = float(np.mean(mom_rmse))
    avg_mom_mre = float(np.mean(mom_mre))
    print("Per-interval mass residual MAE values: " + str(mass_mae))
    print("Per-interval mass residual RMSE values: " + str(mass_rmse))
    print("Per-interval mass residual MRE values: " + str(mass_mre))
    print("Average mass residual metrics over all intervals:")
    print("MAE=" + str(avg_mass_mae) + " [density per time], RMSE=" + str(avg_mass_rmse) + " [density per time], MRE=" + str(avg_mass_mre) + " [dimensionless]")
    print("Per-interval momentum residual MAE values: " + str(mom_mae))
    print("Per-interval momentum residual RMSE values: " + str(mom_rmse))
    print("Per-interval momentum residual MRE values: " + str(mom_mre))
    print("Average momentum residual metrics over all intervals:")
    print("MAE=" + str(avg_mom_mae) + " [length per time^2], RMSE=" + str(avg_mom_rmse) + " [length per time^2], MRE=" + str(avg_mom_mre) + " [dimensionless]")
    rep_t = 4
    if rep_t not in intervals:
        rep_t = intervals[len(intervals) // 2]
    res_file = residual_map[rep_t]
    res_data = np.load(res_file)
    r_v_rep = res_data["R_V"].astype(np.float64)
    n = r_v_rep.shape[1]
    L = 1.0
    extent = [0.0, L, 0.0, L]
    z_index = n // 2
    step = max(1, n // 32)
    p_quiver = make_quiver_slice_plot(r_v_rep, extent, z_index, step, "rv_quiver", 1, timestamp, data_dir)
    print(p_quiver)
    if rep_t not in deriv_map:
        print("Missing derivatives for representative time t=" + str(rep_t))
        exit(1)
    deriv_file_t = deriv_map[rep_t]
    deriv_data = np.load(deriv_file_t)
    grad_rho = deriv_data["grad_rho"].astype(np.float64)
    lap_v = deriv_data["lap_v"].astype(np.float64)
    data_full = np.load(data_path)
    rho_t = data_full[rep_t, 3].astype(np.float64)
    eps_rho = 1e-12
    inv_rho = 1.0 / (np.abs(rho_t) + eps_rho)
    fp_x = -inv_rho * grad_rho[0]
    fp_y = -inv_rho * grad_rho[1]
    fp_z = -inv_rho * grad_rho[2]
    fp_vec = np.stack([fp_x, fp_y, fp_z], axis=0)
    fv_vec = lap_v
    rvx = r_v_rep[0].ravel()
    rvy = r_v_rep[1].ravel()
    rvz = r_v_rep[2].ravel()
    fpx = fp_vec[0].ravel()
    fpy = fp_vec[1].ravel()
    fpz = fp_vec[2].ravel()
    fnx = fv_vec[0].ravel()
    fny = fv_vec[1].ravel()
    fnz = fv_vec[2].ravel()
    r_rvx_fpx = pearsonr_stable(rvx, fpx)
    r_rvy_fpy = pearsonr_stable(rvy, fpy)
    r_rvz_fpz = pearsonr_stable(rvz, fpz)
    r_rvx_fnx = pearsonr_stable(rvx, fnx)
    r_rvy_fny = pearsonr_stable(rvy, fny)
    r_rvz_fnz = pearsonr_stable(rvz, fnz)
    print("Pearson correlations between momentum residual components and hypothesized pressure-like term at t=" + str(rep_t) + ":")
    print("corr(R_Vx, FPx)=" + str(r_rvx_fpx) + ", corr(R_Vy, FPy)=" + str(r_rvy_fpy) + ", corr(R_Vz, FPz)=" + str(r_rvz_fpz))
    print("Pearson correlations between momentum residual components and hypothesized viscous-like term at t=" + str(rep_t) + ":")
    print("corr(R_Vx, Fnux)=" + str(r_rvx_fnx) + ", corr(R_Vy, Fnuy)=" + str(r_rvy_fny) + ", corr(R_Vz, Fnuz)=" + str(r_rvz_fnz))
    p_scatter = make_scatter_correlation_plots(r_v_rep, fp_vec, fv_vec, 50000, "rv_force_correlation_scatter", 1, timestamp, data_dir)
    print(p_scatter)