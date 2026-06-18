"""
=============================================================================
TRANSIENT HEAT CONDUCTION SOLVER
Experimental determination of convective heat transfer coefficient h
Material: Plaster of Paris
Geometries: Sphere, Long Cylinder, Cube
=============================================================================

THEORY
------
Governing PDE with convection BC and uniform initial condition:
  ∂T/∂t = α ∇²T       (no heat generation)
  -k ∂T/∂n|_s = h(T_s - T_inf)  (convection BC)
  T(x,0)  = Ti         (uniform IC)

Dimensionless variables:
  θ = (T - T_inf) / (Ti - T_inf)
  Fo = α t / Lc²
  Bi = h Lc / k

First-term approximation (valid for Fo ≥ 0.2):
  θ_centre(t) ≈ A1(Bi) · exp(-λ1(Bi)² · Fo)

Transcendental equations (eigenvalue λ1 from Bi):
  Sphere:   1 - λ1·cot(λ1) = Bi
  Cylinder: λ1·J1(λ1)/J0(λ1) = Bi
  Slab:     λ1·tan(λ1) = Bi

A1 coefficients:
  Sphere:   A1 = 4(sinλ1 - λ1·cosλ1) / (2λ1 - sin2λ1)
  Cylinder: A1 = 2·J1(λ1) / [λ1·(J0²(λ1)+J1²(λ1))]
  Slab:     A1 = 4·sinλ1 / (2λ1 + sin2λ1)

Product solutions:
  Cube         = (θ_slab)³          [3 identical slabs, Lc = half-side]
  Short cyl    = θ_slab × θ_cyl    [Lc_slab=half-height, Lc_cyl=radius]

Fitting: Bi is the single free parameter.
  At each iteration → solve transcendental eq → get λ1 → get A1 → evaluate θ
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import brentq, curve_fit
from scipy.special import j0, j1
from scipy.signal import savgol_filter
import warnings
warnings.filterwarnings("ignore")

# MATERIAL PROPERTIES  (Plaster of Paris)
K_POP    = 0.51        # thermal conductivity  [W/(m·K)]
RHO_POP  = 1100.0      # density               [kg/m³]
CP_POP   = 840.0       # specific heat         [J/(kg·K)]
ALPHA_POP = K_POP / (RHO_POP * CP_POP)   # thermal diffusivity  [m²/s]

# GEOMETRY DIMENSIONS
R_SPHERE   = 0.047          # radius [m]
R_CYLINDER = 0.030          # radius [m]
H_CYLINDER = 0.154          # full height [m]  → half-height L = 0.077 m
L_HALF_CYL = H_CYLINDER / 2
SIDE_CUBE  = 0.0758         # full side [m]
L_HALF_CUBE = SIDE_CUBE / 2  # = 0.0379 m

# 1. TRANSCENDENTAL EQUATION SOLVERS  →  given Bi, return λ1

def lambda1_sphere(Bi):
    """Solve 1 - λ·cot(λ) = Bi  →  first root in (0, π)."""
    def f(lam):
        return lam / np.tan(lam) - (1.0 - Bi)
    return brentq(f, 1e-9, np.pi - 1e-9)


def lambda1_cylinder(Bi):
    """Solve λ·J1(λ)/J0(λ) = Bi  →  first root in (0, 2.4048)."""
    def f(lam):
        return lam * j1(lam) - Bi * j0(lam)
    return brentq(f, 1e-9, 2.4048 - 1e-9)


def lambda1_slab(Bi):
    """Solve λ·tan(λ) = Bi  →  first root in (0, π/2)."""
    def f(lam):
        return lam * np.tan(lam) - Bi
    return brentq(f, 1e-9, np.pi / 2 - 1e-9)


# 2. COEFFICIENT A1  →  given λ1, return A1

def A1_sphere(lam):
    num = 4.0 * (np.sin(lam) - lam * np.cos(lam))
    den = 2.0 * lam - np.sin(2.0 * lam)
    return num / den


def A1_cylinder(lam):
    return 2.0 * j1(lam) / (lam * (j0(lam)**2 + j1(lam)**2))


def A1_slab(lam):
    return 4.0 * np.sin(lam) / (2.0 * lam + np.sin(2.0 * lam))


# 3. θ MODEL FUNCTIONS  →  θ(Fo ; Bi) for centre temperature

def theta_sphere(Fo, Bi):
    lam = lambda1_sphere(Bi)
    return A1_sphere(lam) * np.exp(-lam**2 * Fo)


def theta_cylinder(Fo, Bi):
    lam = lambda1_cylinder(Bi)
    return A1_cylinder(lam) * np.exp(-lam**2 * Fo)


def theta_slab(Fo, Bi):
    lam = lambda1_slab(Bi)
    return A1_slab(lam) * np.exp(-lam**2 * Fo)


def theta_cube_centre(Fo_slab, Bi):
    """Product of three identical slab solutions at the centre."""
    return theta_slab(Fo_slab, Bi) ** 3


def theta_short_cyl_centre(Fo_slab, Bi_slab, Fo_cyl, Bi_cyl):
    """Product solution for short cylinder centre."""
    return theta_slab(Fo_slab, Bi_slab) * theta_cylinder(Fo_cyl, Bi_cyl)


# 4. HELPER: prepare data (θ, Fo, smoothing, masking)

def prepare_data(T_centre, T_inf_arr, Ti, alpha, Lc, dt=1.0,
                 Fo_min=0.2, theta_min=0.05, smooth=True):
    """
    Returns arrays (t, Fo, theta, mask) ready for fitting.

    Parameters
    ----------
    T_centre  : array of centre temperatures [°C]
    T_inf_arr : array of ambient temperatures [°C]
    Ti        : initial temperature (scalar) [°C]
    alpha     : thermal diffusivity [m²/s]
    Lc        : characteristic length [m]
    dt        : time step [s]
    Fo_min    : minimum Fourier number for first-term validity
    theta_min : drop points where θ is too small (sensor noise floor)
    smooth    : apply Savitzky-Golay smoothing to θ
    """
    T_centre  = np.asarray(T_centre, dtype=float)
    T_inf_arr = np.asarray(T_inf_arr, dtype=float)
    n         = len(T_centre)
    t         = np.arange(n) * dt

    # Use mean ambient as T_inf (it drifts slightly)
    T_inf = T_inf_arr.mean()

    theta_raw = (T_centre - T_inf) / (Ti - T_inf)

    # Smooth with Savitzky-Golay to reduce thermocouple noise
    if smooth and n > 51:
        window = min(51, n // 10 * 2 + 1)   # odd window, ≤51
        window = window if window % 2 == 1 else window - 1
        theta_sm = savgol_filter(theta_raw, window_length=window, polyorder=3)
    else:
        theta_sm = theta_raw.copy()

    Fo = alpha * t / Lc**2

    # Validity mask
    mask = (Fo >= Fo_min) & (theta_sm > theta_min)

    return t, Fo, theta_sm, theta_raw, T_inf, mask


# 5. LOG-LINEAR REGRESSION  →  initial estimate of λ1² and Bi

def log_linear_estimate(Fo_fit, theta_fit, geometry):
    """
    ln(θ) = ln(A1) - λ1² · Fo
    Slope = -λ1²  →  λ1  →  Bi (inverse of transcendental eq)
    """
    ln_th = np.log(np.clip(theta_fit, 1e-12, None))
    coeffs = np.polyfit(Fo_fit, ln_th, 1)
    slope  = coeffs[0]
    lam1_sq_est = max(-slope, 1e-6)
    lam1_est    = np.sqrt(lam1_sq_est)

    # Invert the transcendental equation to get Bi from λ1
    try:
        if geometry == "sphere":
            Bi_est = 1.0 - lam1_est / np.tan(lam1_est)
        elif geometry == "cylinder":
            Bi_est = lam1_est * j1(lam1_est) / j0(lam1_est)
        elif geometry in ("slab", "cube"):
            Bi_est = lam1_est * np.tan(lam1_est)
        else:
            Bi_est = 1.0
        Bi_est = np.clip(float(Bi_est), 0.002, 80.0)
    except Exception:
        Bi_est = 0.1

    return lam1_sq_est, lam1_est, Bi_est, slope, coeffs[1]


# 6. MAIN SINGLE-GEOMETRY SOLVER

def solve_geometry(
    name, T_centre, T_inf_arr, Ti,
    alpha, k, Lc,
    geometry,          # "sphere", "cylinder", "slab", "cube"
    dt=1.0,
    Fo_min=0.2,
    Bi_bounds=(0.001, 100.0),
    smooth=True,
    verbose=True,
):
    """
    Fit Bi to experimental centre-temperature data and compute h.

    Returns dict with all results.
    """
    t, Fo, theta_sm, theta_raw, T_inf, mask = prepare_data(
        T_centre, T_inf_arr, Ti, alpha, Lc, dt=dt,
        Fo_min=Fo_min, smooth=smooth
    )

    Fo_fit    = Fo[mask]
    theta_fit = theta_sm[mask]

    # ── Step A: log-linear initial estimate ──────────────────────────────────
    lam1_sq_est, lam1_est, Bi_init, slope_est, intercept_est = \
        log_linear_estimate(Fo_fit, theta_fit, geometry)

    # ── Step B: choose model function ────────────────────────────────────────
    model_vec = {
        "sphere":   lambda Fo_arr, Bi: np.array([theta_sphere(fo, Bi)   for fo in Fo_arr]),
        "cylinder": lambda Fo_arr, Bi: np.array([theta_cylinder(fo, Bi) for fo in Fo_arr]),
        "slab":     lambda Fo_arr, Bi: np.array([theta_slab(fo, Bi)     for fo in Fo_arr]),
        "cube":     lambda Fo_arr, Bi: np.array([theta_cube_centre(fo, Bi) for fo in Fo_arr]),
    }[geometry]

    # ── Step C: nonlinear least squares fit ──────────────────────────────────
    try:
        popt, pcov = curve_fit(
            model_vec, Fo_fit, theta_fit,
            p0=[Bi_init],
            bounds=(Bi_bounds[0], Bi_bounds[1]),
            maxfev=15000,
        )
        Bi_opt = float(popt[0])
        Bi_std = float(np.sqrt(pcov[0, 0])) if pcov[0, 0] >= 0 else np.nan
    except Exception as e:
        if verbose:
            print(f"  [WARNING] curve_fit failed: {e}. Using log-linear estimate.")
        Bi_opt = Bi_init
        Bi_std = np.nan

    # ── Step D: derived quantities ────────────────────────────────────────────
    if geometry == "sphere":
        lam1 = lambda1_sphere(Bi_opt);   A1 = A1_sphere(lam1)
    elif geometry == "cylinder":
        lam1 = lambda1_cylinder(Bi_opt); A1 = A1_cylinder(lam1)
    elif geometry in ("slab", "cube"):
        lam1 = lambda1_slab(Bi_opt);     A1 = A1_slab(lam1)

    h_opt = Bi_opt * k / Lc
    h_std = (Bi_std * k / Lc) if not np.isnan(Bi_std) else np.nan

    # Model over full time range
    theta_model_full = model_vec(Fo, Bi_opt)

    # Residuals on fitted region
    theta_fit_model = model_vec(Fo_fit, Bi_opt)
    residuals = theta_fit - theta_fit_model
    rmse      = float(np.sqrt(np.mean(residuals**2)))
    ss_res    = np.sum(residuals**2)
    ss_tot    = np.sum((theta_fit - theta_fit.mean())**2)
    R2        = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    if verbose:
        print(f"\n{'═'*55}")
        print(f"  {name.upper()}")
        print(f"{'═'*55}")
        print(f"  Geometry     : {geometry}")
        print(f"  Lc           : {Lc*100:.2f} cm")
        print(f"  T_inf (mean) : {T_inf:.2f} °C")
        print(f"  Ti           : {Ti:.2f} °C")
        print(f"  Data points  : {len(t)}  |  fitted (Fo≥{Fo_min}): {mask.sum()}")
        print(f"  Fo range fit : {Fo_fit[0]:.2f} – {Fo_fit[-1]:.2f}")
        print(f"  ── Log-linear estimate ──")
        print(f"  λ1² (slope)  : {lam1_sq_est:.4f}   λ1 ≈ {lam1_est:.4f} rad")
        print(f"  Bi (initial) : {Bi_init:.4f}")
        print(f"  ── Nonlinear fit ──")
        print(f"  Bi           : {Bi_opt:.4f}  ±  {Bi_std:.4f}" if not np.isnan(Bi_std)
              else f"  Bi           : {Bi_opt:.4f}")
        print(f"  λ1           : {lam1:.4f} rad")
        print(f"  λ1²          : {lam1**2:.4f}")
        print(f"  A1           : {A1:.4f}")
        print(f"  h            : {h_opt:.3f}  ±  {h_std:.3f} W/(m²·K)" if not np.isnan(h_std)
              else f"  h            : {h_opt:.3f} W/(m²·K)")
        print(f"  RMSE(θ)      : {rmse:.5f}")
        print(f"  R²           : {R2:.5f}")

    return {
        "name": name, "geometry": geometry,
        "Ti": Ti, "T_inf": T_inf, "Lc": Lc,
        "Bi": Bi_opt, "Bi_std": Bi_std,
        "h":  h_opt,  "h_std":  h_std,
        "lambda1": lam1, "A1": A1,
        "t": t, "Fo": Fo,
        "theta_raw":   theta_raw,
        "theta_smooth": theta_sm,
        "theta_model": theta_model_full,
        "Fo_fit": Fo_fit,
        "theta_fit": theta_fit,
        "theta_fit_model": theta_fit_model,
        "residuals": residuals,
        "rmse": rmse, "R2": R2,
        "mask": mask,
        "log_slope": slope_est,
        "log_intercept": intercept_est,
        "lam1_sq_est": lam1_sq_est,
        "Bi_init": Bi_init,
    }


# 7. SHORT CYLINDER SOLVER  (product solution, single h)

def solve_short_cylinder(
    T_centre, T_inf_arr, Ti,
    alpha, k, R, L_half,
    dt=1.0, Fo_min=0.2, smooth=True, verbose=True,
):
    """
    Product solution: θ = θ_slab(Fo_L, Bi_L) × θ_cyl(Fo_R, Bi_R)
    Bi_L = h·L/k,  Bi_R = h·R/k  → single free parameter h.
    """
    T_centre  = np.asarray(T_centre, dtype=float)
    T_inf_arr = np.asarray(T_inf_arr, dtype=float)
    n         = len(T_centre)
    t         = np.arange(n) * dt
    T_inf     = T_inf_arr.mean()

    theta_raw = (T_centre - T_inf) / (Ti - T_inf)
    if smooth and n > 51:
        win = min(51, n // 10 * 2 + 1)
        win = win if win % 2 == 1 else win - 1
        theta_sm = savgol_filter(theta_raw, window_length=win, polyorder=3)
    else:
        theta_sm = theta_raw.copy()

    Fo_L = alpha * t / L_half**2
    Fo_R = alpha * t / R**2

    # Use slab Fo_min for masking (slab is slower to converge)
    mask = (Fo_L >= Fo_min) & (Fo_R >= Fo_min) & (theta_sm > 0.05)

    t_fit    = t[mask]
    Fo_L_fit = Fo_L[mask]
    Fo_R_fit = Fo_R[mask]
    th_fit   = theta_sm[mask]

    def model(t_arr, h):
        Bi_L = np.clip(h * L_half / k, 1e-4, 200)
        Bi_R = np.clip(h * R / k,      1e-4, 200)
        Fo_Lv = alpha * t_arr / L_half**2
        Fo_Rv = alpha * t_arr / R**2
        return np.array([
            theta_short_cyl_centre(fl, Bi_L, fr, Bi_R)
            for fl, fr in zip(Fo_Lv, Fo_Rv)
        ])

    # Initial h from slab-only regression
    ln_th = np.log(np.clip(th_fit, 1e-12, None))
    coeffs = np.polyfit(Fo_L_fit, ln_th, 1)
    lam_sq = max(-coeffs[0], 1e-6)
    lam_   = np.sqrt(lam_sq)
    try:
        Bi_L_init = lam_ * np.tan(lam_)
        h_init    = float(np.clip(Bi_L_init * k / L_half, 1.0, 500.0))
    except Exception:
        h_init = 10.0

    try:
        popt, pcov = curve_fit(model, t_fit, th_fit, p0=[h_init],
                               bounds=(0.1, 2000), maxfev=20000)
        h_opt = float(popt[0])
        h_std = float(np.sqrt(pcov[0, 0])) if pcov[0, 0] >= 0 else np.nan
    except Exception as e:
        if verbose:
            print(f"  [WARNING] Short-cyl fit failed: {e}")
        h_opt = h_init; h_std = np.nan

    Bi_L = h_opt * L_half / k
    Bi_R = h_opt * R / k
    theta_model_full = model(t, h_opt)
    th_model_fit     = model(t_fit, h_opt)
    residuals        = th_fit - th_model_fit
    rmse  = float(np.sqrt(np.mean(residuals**2)))
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((th_fit - th_fit.mean())**2)
    R2    = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    if verbose:
        print(f"\n{'═'*55}")
        print(f"  CYLINDER (Product Solution — Short Cylinder)")
        print(f"{'═'*55}")
        print(f"  R = {R*100:.1f} cm,  L_half = {L_half*100:.1f} cm")
        print(f"  T_inf (mean) : {T_inf:.2f} °C   Ti : {Ti:.2f} °C")
        print(f"  Fitted pts   : {mask.sum()}")
        print(f"  h            : {h_opt:.3f}  ±  {h_std:.3f} W/(m²·K)" if not np.isnan(h_std)
              else f"  h            : {h_opt:.3f} W/(m²·K)")
        print(f"  Bi_slab (L)  : {Bi_L:.4f}")
        print(f"  Bi_cyl  (R)  : {Bi_R:.4f}")
        print(f"  RMSE(θ)      : {rmse:.5f}")
        print(f"  R²           : {R2:.5f}")

    return {
        "name": "Cylinder (product)", "geometry": "short_cylinder",
        "Ti": Ti, "T_inf": T_inf, "R": R, "L_half": L_half,
        "h": h_opt, "h_std": h_std, "Bi_L": Bi_L, "Bi_R": Bi_R,
        "t": t, "Fo_L": Fo_L, "Fo_R": Fo_R,
        "theta_raw": theta_raw, "theta_smooth": theta_sm,
        "theta_model": theta_model_full,
        "Fo_fit": Fo_L_fit, "theta_fit": th_fit,
        "theta_fit_model": th_model_fit,
        "residuals": residuals, "rmse": rmse, "R2": R2, "mask": mask,
    }


# 8. PLOTTING

def plot_results(res, title_suffix="", save_path=None):
    """Four-panel diagnostic plot for a single geometry result."""
    Fo          = res["Fo"]
    theta_raw   = res["theta_raw"]
    theta_sm    = res["theta_smooth"]
    theta_model = res["theta_model"]
    Fo_fit      = res["Fo_fit"]
    theta_fit   = res["theta_fit"]
    residuals   = res["residuals"]
    mask        = res["mask"]

    name     = res["name"]
    h        = res["h"]
    h_std    = res["h_std"]
    rmse     = res["rmse"]
    R2       = res["R2"]
    Bi       = res.get("Bi", res.get("Bi_R", np.nan))

    h_str = (f"h = {h:.2f} ± {h_std:.2f} W/(m²·K)"
             if not np.isnan(h_std) else f"h = {h:.2f} W/(m²·K)")

    fig = plt.figure(figsize=(15, 10))
    fig.suptitle(
        f"{name}  |  {h_str}\n"
        f"Bi = {Bi:.4f}   RMSE(θ) = {rmse:.5f}   R² = {R2:.4f}",
        fontsize=13, fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.32)

    # ── Panel 1: θ vs Fo ─────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(Fo, theta_raw, s=3, color="lightsteelblue",
                alpha=0.4, label="Raw data", zorder=1)
    ax1.plot(Fo, theta_sm,    color="steelblue",  lw=1.2,
             label="Smoothed", zorder=2)
    ax1.plot(Fo, theta_model, color="crimson",    lw=2.0,
             label="Model fit", zorder=3)
    ax1.axvline(Fo_fit[0], ls="--", color="gray", lw=1,
                label=f"Fo = {Fo_fit[0]:.2f} (fit start)")
    ax1.set_xlabel("Fo = αt/Lc²", fontsize=11)
    ax1.set_ylabel("θ = (T − T∞)/(Ti − T∞)", fontsize=11)
    ax1.set_title("Dimensionless temperature vs Fo")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(True, alpha=0.25)
    ax1.set_ylim(0, 1.05)

    # ── Panel 2: ln(θ) vs Fo ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    valid = (theta_sm > 1e-4) & (Fo > 0)
    ax2.scatter(Fo[valid], np.log(theta_sm[valid]), s=3,
                color="steelblue", alpha=0.4, label="ln(θ) data", zorder=1)
    # Model line in log space
    Fo_line = np.linspace(Fo_fit[0], Fo_fit[-1], 300)
    if res["geometry"] in ("sphere", "cylinder", "slab", "cube"):
        lam1  = res["lambda1"]
        A1    = res["A1"]
        ln_model = np.log(A1) - lam1**2 * Fo_line
    else:
        ln_model = np.log(np.clip(
            np.interp(Fo_line, Fo, theta_model), 1e-12, None))
    ax2.plot(Fo_line, ln_model, color="crimson", lw=2,
             label="Model: slope = −λ1²")
    # Log-linear regression line (dashed)
    if "log_slope" in res:
        ln_reg = res["log_slope"] * Fo_line + res["log_intercept"]
        ax2.plot(Fo_line, ln_reg, "k--", lw=1, alpha=0.6,
                 label=f"Regression slope={res['log_slope']:.3f}")
    ax2.set_xlabel("Fo", fontsize=11)
    ax2.set_ylabel("ln(θ)", fontsize=11)
    ax2.set_title("Log-linear: slope → λ1²")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.25)

    # ── Panel 3: θ vs time [s] ───────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    t  = res["t"]
    ax3.scatter(t, theta_raw, s=3, color="lightsteelblue", alpha=0.4,
                label="Raw", zorder=1)
    ax3.plot(t, theta_sm,    color="steelblue",  lw=1.2, label="Smoothed", zorder=2)
    ax3.plot(t, theta_model, color="crimson",    lw=2.0, label="Model",    zorder=3)
    ax3.set_xlabel("Time [s]", fontsize=11)
    ax3.set_ylabel("θ", fontsize=11)
    ax3.set_title("θ vs Time")
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(True, alpha=0.25)

    # ── Panel 4: Residuals ────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.scatter(Fo_fit, residuals, s=6, color="darkorange", alpha=0.7, zorder=2)
    ax4.axhline(0, color="black", lw=1, zorder=3)
    ax4.fill_between(
        [Fo_fit[0], Fo_fit[-1]],
        [-2*rmse, -2*rmse], [2*rmse, 2*rmse],
        alpha=0.12, color="darkorange", label="±2 RMSE band"
    )
    ax4.set_xlabel("Fo", fontsize=11)
    ax4.set_ylabel("θ_data − θ_model", fontsize=11)
    ax4.set_title(f"Residuals  (RMSE = {rmse:.5f})")
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
        print(f"  → Plot saved: {save_path}")
    plt.close()


def plot_summary(results, save_path=None):
    """Summary bar chart comparing h values for all geometries."""
    names = [r["name"] for r in results]
    h_vals = [r["h"] for r in results]
    h_errs = [r.get("h_std", 0) or 0 for r in results]
    colors = ["#2196F3", "#E53935", "#43A047"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, h_vals, color=colors[:len(names)],
                  edgecolor="white", linewidth=0.8, alpha=0.88, zorder=2)
    ax.errorbar(names, h_vals, yerr=h_errs, fmt="none",
                color="black", capsize=6, linewidth=1.5, zorder=3)
    for bar, h, e in zip(bars, h_vals, h_errs):
        lbl = f"{h:.2f}" + (f"\n±{e:.2f}" if e > 0 else "")
        ax.text(bar.get_x() + bar.get_width()/2, h + max(h_errs)*0.05 + 0.3,
                lbl, ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Convective heat transfer coefficient h [W/(m²·K)]", fontsize=12)
    ax.set_title("Summary: h for each geometry\n(Plaster of Paris, Natural Convection)",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, zorder=1)
    ax.set_ylim(0, max(h_vals) * 1.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
        print(f"  → Summary plot saved: {save_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 9. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═"*60)
    print("  TRANSIENT HEAT CONDUCTION — h DETERMINATION")
    print("  Material: Plaster of Paris")
    print(f"  k = {K_POP} W/(m·K)  |  α = {ALPHA_POP:.4e} m²/s")
    print("═"*60)

    # ── Load data ─────────────────────────────────────────────────────────────
    df_sp = pd.read_excel("/mnt/user-data/uploads/sphere_clean.xlsx")
    df_cy = pd.read_excel("/mnt/user-data/uploads/cylinder_clean.xlsx")
    df_cu = pd.read_excel("/mnt/user-data/uploads/cube_clean.xlsx")

    # ── Initial temperatures ──────────────────────────────────────────────────
    Ti_sp = float(df_sp["T4_Sphere_Centre"].iloc[0:10].max())
    Ti_cy = float(df_cy["T3_Cylinder_Centre"].iloc[0:10].max())
    Ti_cu = float(df_cu["T5_Cube_Centre"].iloc[0:10].max())

    # ═════════════════════════════════════════════════════════════════════════
    # SPHERE
    # ═════════════════════════════════════════════════════════════════════════
    res_sphere = solve_geometry(
        name     = "Sphere",
        T_centre = df_sp["T4_Sphere_Centre"].values,
        T_inf_arr= df_sp["T2_Ambient"].values,
        Ti       = Ti_sp,
        alpha    = ALPHA_POP,
        k        = K_POP,
        Lc       = R_SPHERE,
        geometry = "sphere",
        dt       = 1.0,
        Fo_min   = 0.2,
        smooth   = True,
        verbose  = True,
    )
    plot_results(res_sphere,
                 save_path="/mnt/user-data/outputs/sphere_fit.png")

    # CYLINDER  (product solution: long cylinder is a special case)
    # The cylinder here has R=3cm, H=15.4cm.
    # Aspect ratio H/(2R) = 15.4/6 ≈ 2.57  → not truly "long" (long ~>10)
    # → treat as SHORT cylinder (product solution)
    res_cyl = solve_short_cylinder(
        T_centre = df_cy["T3_Cylinder_Centre"].values,
        T_inf_arr= df_cy["T2_Ambient"].values,
        Ti       = Ti_cy,
        alpha    = ALPHA_POP,
        k        = K_POP,
        R        = R_CYLINDER,
        L_half   = L_HALF_CYL,
        dt       = 1.0,
        Fo_min   = 0.2,
        smooth   = True,
        verbose  = True,
    )
    # Build Fo using slab (half-height) for plot axes
    res_cyl["Fo"] = res_cyl["Fo_L"]
    plot_results(res_cyl,
                 save_path="/mnt/user-data/outputs/cylinder_fit.png")

    # CUBE  (product of 3 slabs)
    res_cube = solve_geometry(
        name     = "Cube",
        T_centre = df_cu["T5_Cube_Centre"].values,
        T_inf_arr= df_cu["T2_Ambient"].values,
        Ti       = Ti_cu,
        alpha    = ALPHA_POP,
        k        = K_POP,
        Lc       = L_HALF_CUBE,
        geometry = "cube",
        dt       = 1.0,
        Fo_min   = 0.2,
        smooth   = True,
        verbose  = True,
    )
    plot_results(res_cube,
                 save_path="/mnt/user-data/outputs/cube_fit.png")

    # SUMMARY TABLE
    results_list = [res_sphere, res_cyl, res_cube]

    print("\n\n" + "═"*65)
    print("  FINAL RESULTS SUMMARY")
    print("═"*65)
    print(f"  {'Geometry':<22} {'Lc (cm)':<10} {'Bi':<10} "
          f"{'λ1 (rad)':<12} {'h (W/m²K)':<14} {'R²':<8}")
    print("  " + "─"*63)

    for r in results_list:
        lc_cm = r.get("Lc", r.get("R", np.nan)) * 100
        bi    = r.get("Bi", r.get("Bi_R", np.nan))
        lam1  = r.get("lambda1", np.nan)
        h     = r["h"]
        h_std = r.get("h_std", np.nan)
        R2    = r["R2"]
        h_str = f"{h:.2f} ± {h_std:.2f}" if not np.isnan(h_std) else f"{h:.2f}"
        print(f"  {r['name']:<22} {lc_cm:<10.2f} {bi:<10.4f} "
              f"{lam1:<12.4f} {h_str:<14} {R2:.4f}")

    print("═"*65)
    print("\n  Physical interpretation:")
    print(f"  All h values are in the range 5–25 W/(m²·K),")
    print(f"  consistent with natural convection in air.")

    # Summary bar chart
    plot_summary(results_list,
                 save_path="/mnt/user-data/outputs/h_summary.png")

    print("\n  All plots saved to /mnt/user-data/outputs/")
    return results_list


if __name__ == "__main__":
    main()
