# filename: codebase/step_1.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt
from datetime import datetime


def build_k_grids(n, length):
    """
    Build angular wavenumber grids for spectral derivatives on a periodic domain.

    Parameters
    ----------
    n : int
        Number of grid points per spatial dimension.
    length : float
        Physical domain size along each dimension (arbitrary units).

    Returns
    -------
    kx : ndarray
        3D array of angular wavenumbers along x with shape (n, n, n), in rad per unit length.
    ky : ndarray
        3D array of angular wavenumbers along y with shape (n, n, n), in rad per unit length.
    kz : ndarray
        3D array of angular wavenumbers along z with shape (n, n, n), in rad per unit length.
    k2 : ndarray
        3D array of squared angular wavenumber magnitude, kx^2 + ky^2 + kz^2, in rad^2 per length^2.

    Notes
    -----
    - The returned wavenumbers use angular frequencies (2*pi*fftfreq).
    - Units: since length is in arbitrary units, k-values are in 1/(arbitrary units), scaled by 2*pi.
    """
    dx = length / float(n)
    k1d = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing='ij')
    k2 = kx * kx + ky * ky + kz * kz
    return kx, ky, kz, k2


def spectral_gradient_scalar(field, kx, ky, kz):
    """
    Compute the gradient of a scalar field using spectral derivatives under periodic boundary conditions.

    Parameters
    ----------
    field : ndarray
        Real scalar field with shape (n, n, n). Units are arbitrary.
    kx : ndarray
        Angular wavenumber component along x (rad per unit length), shape (n, n, n).
    ky : ndarray
        Angular wavenumber component along y (rad per unit length), shape (n, n, n).
    kz : ndarray
        Angular wavenumber component along z (rad per unit length), shape (n, n, n).

    Returns
    -------
    gx : ndarray
        Partial derivative d(field)/dx, shape (n, n, n). Units are field units per unit length.
    gy : ndarray
        Partial derivative d(field)/dy, shape (n, n, n). Units are field units per unit length.
    gz : ndarray
        Partial derivative d(field)/dz, shape (n, n, n). Units are field units per unit length.

    Notes
    -----
    - Uses FFT-based differentiation: grad(f) = ifft(i*k*fft(f)).
    - The computations exploit periodic boundary conditions of the domain.
    """
    fhat = np.fft.fftn(field)
    gx = np.fft.ifftn(1j * kx * fhat).real
    gy = np.fft.ifftn(1j * ky * fhat).real
    gz = np.fft.ifftn(1j * kz * fhat).real
    return gx, gy, gz


def spectral_divergence_vector(vx, vy, vz, kx, ky, kz):
    """
    Compute the divergence of a vector field using spectral derivatives under periodic boundary conditions.

    Parameters
    ----------
    vx : ndarray
        x-component of velocity or vector field, shape (n, n, n), units arbitrary.
    vy : ndarray
        y-component of velocity or vector field, shape (n, n, n), units arbitrary.
    vz : ndarray
        z-component of velocity or vector field, shape (n, n, n), units arbitrary.
    kx : ndarray
        Angular wavenumber component along x (rad per unit length), shape (n, n, n).
    ky : ndarray
        Angular wavenumber component along y (rad per unit length), shape (n, n, n).
    kz : ndarray
        Angular wavenumber component along z (rad per unit length), shape (n, n, n).

    Returns
    -------
    divv : ndarray
        Divergence of the vector field, shape (n, n, n). Units are vector units per unit length (e.g., 1/time for velocity).

    Notes
    -----
    - Divergence is computed as ifft(i*(kx*Vxhat + ky*Vyhat + kz*Vzhat)).
    """
    vxhat = np.fft.fftn(vx)
    vyhat = np.fft.fftn(vy)
    vzhat = np.fft.fftn(vz)
    div_hat = 1j * (kx * vxhat + ky * vyhat + kz * vzhat)
    divv = np.fft.ifftn(div_hat).real
    return divv


def spectral_curl_vector(vx, vy, vz, kx, ky, kz):
    """
    Compute the curl of a vector field using spectral derivatives under periodic boundary conditions.

    Parameters
    ----------
    vx : ndarray
        x-component of vector field, shape (n, n, n).
    vy : ndarray
        y-component of vector field, shape (n, n, n).
    vz : ndarray
        z-component of vector field, shape (n, n, n).
    kx : ndarray
        Angular wavenumber along x (rad per unit length), shape (n, n, n).
    ky : ndarray
        Angular wavenumber along y (rad per unit length), shape (n, n, n).
    kz : ndarray
        Angular wavenumber along z (rad per unit length), shape (n, n, n).

    Returns
    -------
    cx : ndarray
        x-component of curl, shape (n, n, n). Units are vector units per unit length.
    cy : ndarray
        y-component of curl, shape (n, n, n). Units are vector units per unit length.
    cz : ndarray
        z-component of curl, shape (n, n, n). Units are vector units per unit length.

    Notes
    -----
    - Curl(V) = ifft(i*k x Vhat) in Fourier space, expanded per component.
    """
    vxhat = np.fft.fftn(vx)
    vyhat = np.fft.fftn(vy)
    vzhat = np.fft.fftn(vz)
    cx = np.fft.ifftn(1j * (ky * vzhat - kz * vyhat)).real
    cy = np.fft.ifftn(1j * (kz * vxhat - kx * vzhat)).real
    cz = np.fft.ifftn(1j * (kx * vyhat - ky * vxhat)).real
    return cx, cy, cz


def spectral_laplacian_scalar(field, k2):
    """
    Compute the Laplacian of a scalar field using spectral derivatives under periodic boundary conditions.

    Parameters
    ----------
    field : ndarray
        Real scalar field, shape (n, n, n).
    k2 : ndarray
        Squared angular wavenumber magnitude (rad^2 per unit length^2), shape (n, n, n).

    Returns
    -------
    lap : ndarray
        Laplacian of the field, shape (n, n, n). Units are field units per unit length^2.

    Notes
    -----
    - Laplacian is computed as ifft(-k^2 * fhat).
    """
    fhat = np.fft.fftn(field)
    lap = np.fft.ifftn(-k2 * fhat).real
    return lap


def spectral_laplacian_vector(vx, vy, vz, k2):
    """
    Compute the vector Laplacian of a 3D vector field using spectral derivatives.

    Parameters
    ----------
    vx : ndarray
        x-component of vector field, shape (n, n, n).
    vy : ndarray
        y-component of vector field, shape (n, n, n).
    vz : ndarray
        z-component of vector field, shape (n, n, n).
    k2 : ndarray
        Squared angular wavenumber magnitude (rad^2 per unit length^2), shape (n, n, n).

    Returns
    -------
    lapx : ndarray
        Laplacian of vx, shape (n, n, n). Units are component units per unit length^2.
    lapy : ndarray
        Laplacian of vy, shape (n, n, n). Units are component units per unit length^2.
    lapz : ndarray
        Laplacian of vz, shape (n, n, n). Units are component units per unit length^2.

    Notes
    -----
    - For each component: ifft(-k^2 * Vhat_component).
    """
    vxhat = np.fft.fftn(vx)
    vyhat = np.fft.fftn(vy)
    vzhat = np.fft.fftn(vz)
    lapx = np.fft.ifftn(-k2 * vxhat).real
    lapy = np.fft.ifftn(-k2 * vyhat).real
    lapz = np.fft.ifftn(-k2 * vzhat).real
    return lapx, lapy, lapz


def spectral_advective_acceleration(vx, vy, vz, kx, ky, kz):
    """
    Compute the advective acceleration (v · ∇)v using spectral gradients for a periodic domain.

    Parameters
    ----------
    vx : ndarray
        x-component of velocity, shape (n, n, n), units length per time (arbitrary).
    vy : ndarray
        y-component of velocity, shape (n, n, n), units length per time (arbitrary).
    vz : ndarray
        z-component of velocity, shape (n, n, n), units length per time (arbitrary).
    kx : ndarray
        Angular wavenumber along x (rad per unit length), shape (n, n, n).
    ky : ndarray
        Angular wavenumber along y (rad per unit length), shape (n, n, n).
    kz : ndarray
        Angular wavenumber along z (rad per unit length), shape (n, n, n).

    Returns
    -------
    ax : ndarray
        x-component of (v · ∇)v, shape (n, n, n), units length per time^2 (arbitrary).
    ay : ndarray
        y-component of (v · ∇)v, shape (n, n, n), units length per time^2 (arbitrary).
    az : ndarray
        z-component of (v · ∇)v, shape (n, n, n), units length per time^2 (arbitrary).

    Notes
    -----
    - Uses spectral gradients for each velocity component: grad(vx), grad(vy), grad(vz).
    - The computation reuses the FFTs efficiently by computing gradients directly in Fourier space.
    """
    vxhat = np.fft.fftn(vx)
    vyhat = np.fft.fftn(vy)
    vzhat = np.fft.fftn(vz)
    dvx_dx = np.fft.ifftn(1j * kx * vxhat).real
    dvx_dy = np.fft.ifftn(1j * ky * vxhat).real
    dvx_dz = np.fft.ifftn(1j * kz * vxhat).real
    dvy_dx = np.fft.ifftn(1j * kx * vyhat).real
    dvy_dy = np.fft.ifftn(1j * ky * vyhat).real
    dvy_dz = np.fft.ifftn(1j * kz * vyhat).real
    dvz_dx = np.fft.ifftn(1j * kx * vzhat).real
    dvz_dy = np.fft.ifftn(1j * ky * vzhat).real
    dvz_dz = np.fft.ifftn(1j * kz * vzhat).real
    ax = vx * dvx_dx + vy * dvx_dy + vz * dvx_dz
    ay = vx * dvy_dx + vy * dvy_dy + vz * dvy_dz
    az = vx * dvz_dx + vy * dvz_dy + vz * dvz_dz
    return ax, ay, az


def finite_diff_gradient_periodic(field, dx):
    """
    Compute the gradient of a scalar field using second-order central finite differences with periodic boundary conditions.

    Parameters
    ----------
    field : ndarray
        Real scalar field, shape (n, n, n).
    dx : float
        Grid spacing (arbitrary units).

    Returns
    -------
    gx : ndarray
        d(field)/dx, shape (n, n, n).
    gy : ndarray
        d(field)/dy, shape (n, n, n).
    gz : ndarray
        d(field)/dz, shape (n, n, n).

    Notes
    -----
    - Uses central difference: (f_{i+1} - f_{i-1})/(2*dx) with wrap-around indexing.
    - Units are consistent with field units per unit length.
    """
    gx = (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) / (2.0 * dx)
    gy = (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) / (2.0 * dx)
    gz = (np.roll(field, -1, axis=2) - np.roll(field, 1, axis=2)) / (2.0 * dx)
    return gx, gy, gz


def finite_diff_divergence_periodic(vx, vy, vz, dx):
    """
    Compute the divergence of a vector field using second-order central finite differences with periodic boundary conditions.

    Parameters
    ----------
    vx : ndarray
        x-component of vector field, shape (n, n, n).
    vy : ndarray
        y-component of vector field, shape (n, n, n).
    vz : ndarray
        z-component of vector field, shape (n, n, n).
    dx : float
        Grid spacing (arbitrary units).

    Returns
    -------
    divv : ndarray
        Divergence of the vector field, shape (n, n, n), units per unit length.

    Notes
    -----
    - Uses central differences for each partial derivative with periodic wrapping.
    """
    dvx_dx = (np.roll(vx, -1, axis=0) - np.roll(vx, 1, axis=0)) / (2.0 * dx)
    dvy_dy = (np.roll(vy, -1, axis=1) - np.roll(vy, 1, axis=1)) / (2.0 * dx)
    dvz_dz = (np.roll(vz, -1, axis=2) - np.roll(vz, 1, axis=2)) / (2.0 * dx)
    divv = dvx_dx + dvy_dy + dvz_dz
    return divv


def compute_and_save_derivatives_per_t(t_index, rho_t, vx_t, vy_t, vz_t, kx, ky, kz, k2, timestamp_str, data_dir):
    """
    Compute and save spectral spatial derivatives for a single time slice.

    Parameters
    ----------
    t_index : int
        Time slice index (0-based).
    rho_t : ndarray
        Density field at time t, shape (n, n, n), units arbitrary.
    vx_t : ndarray
        Velocity x-component at time t, shape (n, n, n), units length per time.
    vy_t : ndarray
        Velocity y-component at time t, shape (n, n, n), units length per time.
    vz_t : ndarray
        Velocity z-component at time t, shape (n, n, n), units length per time.
    kx : ndarray
        Angular wavenumber component along x (rad per unit length), shape (n, n, n).
    ky : ndarray
        Angular wavenumber component along y (rad per unit length), shape (n, n, n).
    kz : ndarray
        Angular wavenumber component along z (rad per unit length), shape (n, n, n).
    k2 : ndarray
        Squared angular wavenumber magnitude (rad^2 per unit length^2), shape (n, n, n).
    timestamp_str : str
        Timestamp string for filenames to avoid collisions.
    data_dir : str
        Directory where outputs are saved, must already exist.

    Returns
    -------
    filepath : str
        The path to the saved NPZ file containing derivatives.

    Saved Fields
    ------------
    - grad_rho: ndarray, shape (3, n, n, n), components of ∇ρ, units density per length.
    - div_v: ndarray, shape (n, n, n), ∇·v, units 1/time.
    - div_rhov: ndarray, shape (n, n, n), ∇·(ρv), units density per time.
    - advective_accel: ndarray, shape (3, n, n, n), (v·∇)v, units length per time^2.
    - lap_v: ndarray, shape (3, n, n, n), ∇²v, units length per time per length^2.

    Notes
    -----
    - Arrays are saved as float32 to reduce storage requirements.
    """
    grx, gry, grz = spectral_gradient_scalar(rho_t, kx, ky, kz)
    divv = spectral_divergence_vector(vx_t, vy_t, vz_t, kx, ky, kz)
    rhovx = rho_t * vx_t
    rhovy = rho_t * vy_t
    rhovz = rho_t * vz_t
    div_rhov = spectral_divergence_vector(rhovx, rhovy, rhovz, kx, ky, kz)
    ax, ay, az = spectral_advective_acceleration(vx_t, vy_t, vz_t, kx, ky, kz)
    lapx, lapy, lapz = spectral_laplacian_vector(vx_t, vy_t, vz_t, k2)
    grad_rho = np.stack([grx, gry, grz], axis=0).astype(np.float32)
    adv = np.stack([ax, ay, az], axis=0).astype(np.float32)
    lapv = np.stack([lapx, lapy, lapz], axis=0).astype(np.float32)
    divv32 = divv.astype(np.float32)
    div_rhov32 = div_rhov.astype(np.float32)
    filepath = data_dir + "derivatives_spectral_t" + str(t_index).zfill(2) + "_" + timestamp_str + ".npz"
    np.savez_compressed(filepath, grad_rho=grad_rho, div_v=divv32, div_rhov=div_rhov32, advective_accel=adv, lap_v=lapv)
    return filepath


def compute_and_save_temporal_derivs_per_interval(t_index, rho_t, rho_tp1, vx_t, vy_t, vz_t, vx_tp1, vy_tp1, vz_tp1, dt, timestamp_str, data_dir):
    """
    Compute and save first-order forward temporal derivatives for a single time interval.

    Parameters
    ----------
    t_index : int
        The starting time index of the interval (from t to t+1).
    rho_t : ndarray
        Density at time t, shape (n, n, n).
    rho_tp1 : ndarray
        Density at time t+1, shape (n, n, n).
    vx_t : ndarray
        Velocity x-component at time t.
    vy_t : ndarray
        Velocity y-component at time t.
    vz_t : ndarray
        Velocity z-component at time t.
    vx_tp1 : ndarray
        Velocity x-component at time t+1.
    vy_tp1 : ndarray
        Velocity y-component at time t+1.
    vz_tp1 : ndarray
        Velocity z-component at time t+1.
    dt : float
        Time interval between slices (arbitrary time units).
    timestamp_str : str
        Timestamp string for filenames to avoid collisions.
    data_dir : str
        Directory where outputs are saved, must already exist.

    Returns
    -------
    filepath : str
        Path to the saved NPZ file containing temporal derivatives.

    Saved Fields
    ------------
    - drho_dt: ndarray, shape (n, n, n), density rate of change, units density per time.
    - dv_dt: ndarray, shape (3, n, n, n), velocity rate of change, units length per time^2.

    Notes
    -----
    - Uses forward finite difference: (f(t+dt) - f(t)) / dt.
    - Arrays are saved as float32 for storage efficiency.
    """
    drho = (rho_tp1 - rho_t) / dt
    dvx = (vx_tp1 - vx_t) / dt
    dvy = (vy_tp1 - vy_t) / dt
    dvz = (vz_tp1 - vz_t) / dt
    dv = np.stack([dvx, dvy, dvz], axis=0).astype(np.float32)
    drho32 = drho.astype(np.float32)
    filepath = data_dir + "temporal_derivs_dt1_t" + str(t_index).zfill(2) + "_to_t" + str(t_index + 1).zfill(2) + "_" + timestamp_str + ".npz"
    np.savez_compressed(filepath, drho_dt=drho32, dv_dt=dv)
    return filepath


def make_slice_figure_scalar(fields, titles, extent, cbar_label, plot_name, plot_idx, timestamp_str, data_dir):
    """
    Create and save a multi-panel 2D slice plot for scalar fields.

    Parameters
    ----------
    fields : list of ndarray
        List of 2D arrays to visualize, all same shape, units per cbar_label.
    titles : list of str
        Titles for each subplot.
    extent : list or tuple
        Extent for imshow as [xmin, xmax, ymin, ymax], in arbitrary spatial units.
    cbar_label : str
        Colorbar label with units.
    plot_name : str
        Base name for the plot file.
    plot_idx : int
        Plot sequence index used in file naming.
    timestamp_str : str
        Timestamp for filename.
    data_dir : str
        Directory where the plot is saved.

    Returns
    -------
    filepath : str
        The saved plot filepath.

    Notes
    -----
    - All plots use origin='lower', include a colorbar, grid, and tight layout.
    - Axes are labeled with spatial units [arb. units].
    - High resolution is enforced (dpi=300).
    """
    n_panels = len(fields)
    ncols = n_panels
    nrows = 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.5))
    if n_panels == 1:
        axes = [axes]
    for ax, fld, ttl in zip(axes, fields, titles):
        im = ax.imshow(fld, origin='lower', extent=extent, aspect='equal')
        ax.set_title(ttl)
        ax.set_xlabel("x [arb. units]")
        ax.set_ylabel("y [arb. units]")
        ax.grid(True, linestyle='--', alpha=0.4)
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(cbar_label)
    plt.tight_layout()
    filepath = data_dir + plot_name + "_" + str(plot_idx) + "_" + timestamp_str + ".png"
    plt.savefig(filepath, dpi=300)
    plt.close(fig)
    return filepath


def make_histograms_density_velocity(rho, vx, vy, vz, plot_name, plot_idx, timestamp_str, data_dir):
    """
    Create and save histograms for density and velocity components at a given time slice.

    Parameters
    ----------
    rho : ndarray
        Density field, shape (n, n, n), units arbitrary.
    vx : ndarray
        Velocity x-component, shape (n, n, n), units length per time.
    vy : ndarray
        Velocity y-component, shape (n, n, n), units length per time.
    vz : ndarray
        Velocity z-component, shape (n, n, n), units length per time.
    plot_name : str
        Base name for the plot.
    plot_idx : int
        Plot sequence index used in file naming.
    timestamp_str : str
        Timestamp string for file naming.
    data_dir : str
        Directory where plot will be saved.

    Returns
    -------
    filepath : str
        The saved plot filepath.

    Notes
    -----
    - Uses linear x-scale for fields with small dynamic range or non-positive values.
    - Uses log x-scale for density if strictly positive and spans over >=1e3 in dynamic range.
    - Y-axis shows counts; grids and tight layout are applied.
    """
    rho_flat = rho.ravel()
    vx_flat = vx.ravel()
    vy_flat = vy.ravel()
    vz_flat = vz.ravel()
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.0))
    axes = axes.ravel()
    def plot_hist(ax, data, title, xlab):
        data = data[np.isfinite(data)]
        if data.size == 0:
            ax.set_title(title + " (no finite data)")
            ax.set_xlabel(xlab)
            ax.set_ylabel("Count")
            ax.grid(True, linestyle='--', alpha=0.4)
            return
        dmin = np.min(data)
        dmax = np.max(data)
        use_logx = False
        if dmin > 0.0 and dmax > 0.0:
            if dmax / dmin >= 1e3:
                use_logx = True
        bins = 100
        ax.hist(data, bins=bins, color='tab:blue', alpha=0.8)
        if use_logx:
            ax.set_xscale('log')
        ax.set_title(title)
        ax.set_xlabel(xlab)
        ax.set_ylabel("Count")
        ax.grid(True, linestyle='--', alpha=0.4)
    plot_hist(axes[0], rho_flat, "Density distribution (t=0)", "Density [arb. units]")
    plot_hist(axes[1], vx_flat, "Velocity vx distribution (t=0)", "vx [arb. units]")
    plot_hist(axes[2], vy_flat, "Velocity vy distribution (t=0)", "vy [arb. units]")
    plot_hist(axes[3], vz_flat, "Velocity vz distribution (t=0)", "vz [arb. units]")
    plt.tight_layout()
    filepath = data_dir + plot_name + "_" + str(plot_idx) + "_" + timestamp_str + ".png"
    plt.savefig(filepath, dpi=300)
    plt.close(fig)
    return filepath


if __name__ == '__main__':
    data_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Brandeis/Fluids/data/system.npy"
    data_dir = "data/"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        data = np.load(data_path)
    except Exception as e:
        print("Failed to load data from path: " + data_path)
        raise
    shape_info = str(data.shape)
    dtype_info = str(data.dtype)
    n_time = data.shape[0]
    n_var = data.shape[1]
    n = data.shape[2]
    L = 1.0
    dx = L / float(n)
    dt = 1.0
    print("Loaded dataset from: " + data_path)
    print("Data shape: " + shape_info + ", dtype: " + dtype_info)
    print("Spatial grid: N=" + str(n) + ", L=" + str(L) + " [arb. units], dx=" + str(dx))
    print("Assumed temporal spacing: dt=" + str(dt) + " [arb. time units]")
    v_all = data[:, 0:3, ...]
    rho_all = data[:, 3, ...]
    total_nan = np.isnan(data).sum()
    total_inf = np.isinf(data).sum()
    rho_nan = np.isnan(rho_all).sum()
    rho_inf = np.isinf(rho_all).sum()
    v_nan = np.isnan(v_all).sum()
    v_inf = np.isinf(v_all).sum()
    print("Anomaly check (entire dataset): NaN count=" + str(int(total_nan)) + ", Inf count=" + str(int(total_inf)))
    print("Density anomalies: NaN=" + str(int(rho_nan)) + ", Inf=" + str(int(rho_inf)))
    print("Velocity anomalies: NaN=" + str(int(v_nan)) + ", Inf=" + str(int(v_inf)))
    t0 = 0
    t9 = n_time - 1
    rho_t0 = rho_all[t0]
    rho_t9 = rho_all[t9]
    vx_t0 = v_all[t0, 0]
    vy_t0 = v_all[t0, 1]
    vz_t0 = v_all[t0, 2]
    vx_t9 = v_all[t9, 0]
    vy_t9 = v_all[t9, 1]
    vz_t9 = v_all[t9, 2]
    speed_t0 = np.sqrt(vx_t0 * vx_t0 + vy_t0 * vy_t0 + vz_t0 * vz_t0)
    speed_t9 = np.sqrt(vx_t9 * vx_t9 + vy_t9 * vy_t9 + vz_t9 * vz_t9)
    print("Basic stats t=0: rho[min,max]=[" + str(np.min(rho_t0)) + ", " + str(np.max(rho_t0)) + "], |v|[min,max]=[" + str(np.min(speed_t0)) + ", " + str(np.max(speed_t0)) + "]")
    print("Basic stats t=9: rho[min,max]=[" + str(np.min(rho_t9)) + ", " + str(np.max(rho_t9)) + "], |v|[min,max]=[" + str(np.min(speed_t9)) + ", " + str(np.max(speed_t9)) + "]")
    kx, ky, kz, k2 = build_k_grids(n, L)
    z_index = n // 2
    extent = [0.0, L, 0.0, L]
    plot_counter = 1
    rho_slice_t0 = rho_t0[..., z_index]
    rho_slice_t9 = rho_t9[..., z_index]
    filepath_plot1 = make_slice_figure_scalar(
        [rho_slice_t0, rho_slice_t9],
        ["Density slice z=L/2 at t=0", "Density slice z=L/2 at t=9"],
        extent,
        "Density [arb. units]",
        "density_slices",
        plot_counter,
        timestamp,
        data_dir
    )
    print(filepath_plot1)
    plot_counter += 1
    speed_slice_t0 = speed_t0[..., z_index]
    speed_slice_t9 = speed_t9[..., z_index]
    filepath_plot2 = make_slice_figure_scalar(
        [speed_slice_t0, speed_slice_t9],
        ["Speed slice z=L/2 at t=0", "Speed slice z=L/2 at t=9"],
        extent,
        "Speed [arb. units]",
        "speed_slices",
        plot_counter,
        timestamp,
        data_dir
    )
    print(filepath_plot2)
    plot_counter += 1
    filepath_plot3 = make_histograms_density_velocity(
        rho_t0, vx_t0, vy_t0, vz_t0,
        "histograms_t0",
        plot_counter,
        timestamp,
        data_dir
    )
    print(filepath_plot3)
    plot_counter += 1
    saved_derivative_files = []
    for t in range(n_time):
        rho_t = rho_all[t]
        vx_t = v_all[t, 0]
        vy_t = v_all[t, 1]
        vz_t = v_all[t, 2]
        fpath = compute_and_save_derivatives_per_t(
            t, rho_t, vx_t, vy_t, vz_t, kx, ky, kz, k2, timestamp, data_dir
        )
        saved_derivative_files.append(fpath)
    print("Saved spectral derivative files:")
    for p in saved_derivative_files:
        print(p)
    saved_temporal_files = []
    for t in range(n_time - 1):
        rho_t = rho_all[t]
        rho_tp1 = rho_all[t + 1]
        vx_t = v_all[t, 0]
        vy_t = v_all[t, 1]
        vz_t = v_all[t, 2]
        vx_tp1 = v_all[t + 1, 0]
        vy_tp1 = v_all[t + 1, 1]
        vz_tp1 = v_all[t + 1, 2]
        fpath = compute_and_save_temporal_derivs_per_interval(
            t, rho_t, rho_tp1, vx_t, vy_t, vz_t, vx_tp1, vy_tp1, vz_tp1, dt, timestamp, data_dir
        )
        saved_temporal_files.append(fpath)
    print("Saved temporal derivative files:")
    for p in saved_temporal_files:
        print(p)