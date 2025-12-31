# ================================================================
# Full code: ρ_T vs μ_TAT sweep with mean ⟨N⟩ phase-boundary visualization
# ================================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import zoom, gaussian_filter
import os 

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False
    def njit(f=None, **kwargs):
        if f is None:
            def _dec(g): return g
            return _dec
        return f


# === erf approximation ===
@njit
def erf_approx(x):
    sign = 1.0 if x >= 0 else -1.0
    x = abs(x)
    a1, a2, a3, a4, a5 = (
        0.254829592, -0.284496736,
        1.421413741, -1.453152027, 1.061405429
    )
    p = 0.3275911
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t*np.exp(-x*x))
    return sign*y


# === truncated normal moments ===
@njit
def truncated_moments(mean, std):
    tiny = 1e-14
    if std <= tiny:
        if mean > 0:
            return 1.0, mean, mean**2
        else:
            return 0.0, 0.0, 0.0
    alpha = -mean/std
    phi = 0.5*(1.0 + erf_approx(-alpha/np.sqrt(2.0)))
    if phi < 1e-14:
        return 0.0, 0.0, 0.0
    lambda_alpha = np.exp(-0.5*alpha*alpha)/(np.sqrt(2.0*np.pi)*phi)
    N1 = mean + std*lambda_alpha
    N2 = mean*mean + std*std + std*mean*lambda_alpha
    return phi, N1, N2


# === main solver ===
@njit
def solve_two_teams_full(
    mu_TT, mu_TAT, mu_ATT, mu_ATAT,
    sigma_TT, sigma_TAT, sigma_ATT, sigma_ATAT,
    gamma_TT, gamma_TAT, gamma_ATT, gamma_ATAT,
    zeta_T, zeta_AT,
    K_T, K_AT,
    rho_T, rho_AT,
    tol=1e-2, max_iter=1000, alpha=0.6
):
    phi_T, phi_AT = 0.5, 0.5
    N1_T, N1_AT = 1.0, 1.0
    N2_T, N2_AT = 1.0, 1.0
    V_T, V_AT = 1.0, 1.0

    for it in range(max_iter):
        u_tilde_T = 1.0 + (rho_T*V_T*(gamma_TT*sigma_TT*sigma_TT)
                           + rho_AT*V_AT*(gamma_TAT*sigma_TAT*sigma_ATT))
        u_tilde_AT = 1.0 + (rho_AT*V_AT*(gamma_ATAT*sigma_ATAT*sigma_ATAT)
                            + rho_T*V_T*(gamma_ATT*sigma_ATT*sigma_TAT))
        if u_tilde_T <= 1e-6 or u_tilde_AT <= 1e-6:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, it

        mu_sum_T = mu_TT*rho_T*N1_T + mu_TAT*rho_AT*N1_AT
        mu_sum_AT = mu_ATAT*rho_AT*N1_AT + mu_ATT*rho_T*N1_T

        N0_mean_T = (K_T + mu_sum_T)/u_tilde_T
        N0_mean_AT = (K_AT + mu_sum_AT)/u_tilde_AT

        N0_var_T = (zeta_T**2 + (sigma_TT**2)*rho_T*N2_T +
                    (sigma_TAT**2)*rho_AT*N2_AT)/(u_tilde_T**2)
        N0_var_AT = (zeta_AT**2 + (sigma_ATAT**2)*rho_AT*N2_AT +
                     (sigma_ATT**2)*rho_T*N2_T)/(u_tilde_AT**2)

        if N0_var_T < 0 or N0_var_AT < 0:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, it

        phi_T_new, N1_T_new, N2_T_new = truncated_moments(N0_mean_T, np.sqrt(N0_var_T))
        phi_AT_new, N1_AT_new, N2_AT_new = truncated_moments(N0_mean_AT, np.sqrt(N0_var_AT))

        if phi_T_new < 0 or phi_T_new > 1 or phi_AT_new < 0 or phi_AT_new > 1:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, it

        V_T_new = phi_T_new/u_tilde_T
        V_AT_new = phi_AT_new/u_tilde_AT

        delta = max(abs(phi_T_new-phi_T), abs(phi_AT_new-phi_AT),
                    abs(N1_T_new-N1_T), abs(N1_AT_new-N1_AT),
                    abs(N2_T_new-N2_T), abs(N2_AT_new-N2_AT),
                    abs(V_T_new-V_T), abs(V_AT_new-V_AT))

        phi_T = alpha*phi_T_new + (1-alpha)*phi_T
        phi_AT = alpha*phi_AT_new + (1-alpha)*phi_AT
        N1_T = alpha*N1_T_new + (1-alpha)*N1_T
        N1_AT = alpha*N1_AT_new + (1-alpha)*N1_AT
        N2_T = alpha*N2_T_new + (1-alpha)*N2_T
        N2_AT = alpha*N2_AT_new + (1-alpha)*N2_AT
        V_T = alpha*V_T_new + (1-alpha)*V_T
        V_AT = alpha*V_AT_new + (1-alpha)*V_AT

        if delta < tol:
            return phi_T, phi_AT, N1_T, N1_AT, N2_T, N2_AT, V_T, V_AT, it+1

    return phi_T, phi_AT, N1_T, N1_AT, N2_T, N2_AT, V_T, V_AT, max_iter


# === Phase boundary plot for mean ⟨N⟩ ===
def plot_meanN_phase_boundaries(N1T_map, N1AT_map, conv_map,
                                rho_T_vals, mu_TAT_vals,
                                title_prefix="ρ_T vs μ_TAT: Mean ⟨N⟩ Phase Boundaries"):
    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=500)
    upscale = 2.5

    # Smooth/interpolate
    N1T_s = gaussian_filter(zoom(N1T_map, upscale, order=1), sigma=0.8)
    N1AT_s = gaussian_filter(zoom(N1AT_map, upscale, order=1), sigma=0.8)
    conv_s = zoom(conv_map.astype(float), upscale, order=0)

    x_new = np.linspace(rho_T_vals[0], rho_T_vals[-1], N1T_s.shape[0])
    y_new = np.linspace(mu_TAT_vals[0], mu_TAT_vals[-1], N1T_s.shape[1])
    X, Y = np.meshgrid(x_new, y_new, indexing="ij")

    lw = 0.5

    # Contours for ⟨N_T⟩
    ax.contour(X, Y, N1T_s, levels=[0.01], colors="black", linewidths=lw)
    #ax.contour(X, Y, N1T_s, levels=[0.5], colors="green", linewidths=lw)
    ax.contour(X, Y, N1T_s, levels=[0.99], colors="lime", linewidths=lw)

    # Contours for ⟨N_AT⟩
    ax.contour(X, Y, N1AT_s, levels=[0.01], colors="blue", linewidths=lw)
    #ax.contour(X, Y, N1AT_s, levels=[0.5], colors="orange", linewidths=lw)
    ax.contour(X, Y, N1AT_s, levels=[0.99], colors="red", linewidths=lw)

    # Non-converged region
    ax.contour(X, Y, 1 - conv_s, levels=[0.01], colors="gray",
               linewidths=0.9, linestyles="--")

    # Region classification (optional heuristic)
    region = np.zeros_like(N1T_s)
    region[(N1T_s > 0.5) & (N1AT_s > 0.5)] = 1  # coexistence
    region[(N1T_s > 0.9) & (N1AT_s < 0.1)] = 2  # tumor-dominant
    region[(N1T_s < 0.1) & (N1AT_s > 0.9)] = 3  # anti-tumor-dominant
    region[(N1T_s < 0.1) & (N1AT_s < 0.1)] = 4  # extinction

    for label, color, text in [
        (1, "gray", "Coexistence"),
        (2, "green", "Tumor-dominant"),
        (3, "blue", "Anti-tumor-dominant"),
        (4, "black", "Extinction"),
    ]:
        mask = region == label
        if np.any(mask):
            coords = np.argwhere(mask)
            x_c = int(np.median(coords[:, 0]))
            y_c = int(np.median(coords[:, 1]))
            ax.text(x_new[x_c], y_new[y_c], text, color=color,
                    fontsize=8, weight="bold", ha="center", va="center", alpha=0.85)

    ax.set_title(r"$\rho_{T}$ vs $\mu^{T\!-\!AT}$: Mean $\langle N\rangle$ Phase Boundaries",
             fontsize=12, weight="bold")
    ax.set_xlabel(r"$\rho_{T}$", fontsize=11)
    ax.set_ylabel(r"$\mu^{T\!-\!AT}$", fontsize=11)
    ax.tick_params(labelsize=9)
    ax.set_aspect('auto')

    from matplotlib.lines import Line2D
    legend_lines = [
        Line2D([0], [0], color="black", lw=0.5, label="⟨N_T⟩ ≈ 0.0"),
        #Line2D([0], [0], color="green", lw=0.5, label="⟨N_T⟩ ≈ 0.5"),
        Line2D([0], [0], color="lime", lw=0.5, label="⟨N_T⟩ ≈ 1"),
        Line2D([0], [0], color="blue", lw=0.5, label="⟨N_AT⟩ ≈ 0.0"),
        #Line2D([0], [0], color="orange", lw=0.5, label="⟨N_AT⟩ ≈ 0.5"),
        Line2D([0], [0], color="red", lw=0.5, label="⟨N_AT⟩ ≈ 1"),
        Line2D([0], [0], color="gray", lw=0.5, ls="--", label="Non-converged region"),
    ]
    ax.legend(handles=legend_lines, loc="upper right",
              frameon=True, fontsize=7.5, framealpha=0.8,
              facecolor='white', edgecolor='none')

    plt.tight_layout()
    plt.show()


# === main sweep ===
'''if __name__ == "__main__":
    fixed = {
        "mu_TT": +1.0, "mu_TAT": -1.0, "mu_ATT": -1.0, "mu_ATAT": +1.0,
        "sigma_TT": 0.0, "sigma_TAT": 0.0, "sigma_ATT": 0.0, "sigma_ATAT": 0.0,
        "gamma_TT": 0.0, "gamma_TAT": 0.0, "gamma_ATT": 0.0, "gamma_ATAT": 0.0,
        "zeta_T": 0.0, "zeta_AT": 0.0,
        "K_T": 1.0, "K_AT": 1.0,
        "rho_T": 0.5, "rho_AT": 0.5,
    }

    rho_T_vals = np.linspace(0.1, 1, 150)
    mu_TAT_vals = np.linspace(-2, 2, 150)
    n1, n2 = len(rho_T_vals), len(mu_TAT_vals)

    N1T_map = np.full((n1, n2), np.nan)
    N1AT_map = np.full_like(N1T_map, np.nan)
    conv_map = np.zeros_like(N1T_map, dtype=bool)

    for i, rho_T in enumerate(rho_T_vals):
        for j, mu_TAT in enumerate(mu_TAT_vals):
            p = fixed.copy()
            p["rho_T"], p["rho_AT"], p["mu_TAT"] = rho_T, 1.0 - rho_T, mu_TAT
            res = solve_two_teams_full(
                p["mu_TT"], p["mu_TAT"], p["mu_ATT"], p["mu_ATAT"],
                p["sigma_TT"], p["sigma_TAT"], p["sigma_ATT"], p["sigma_ATAT"],
                p["gamma_TT"], p["gamma_TAT"], p["gamma_ATT"], p["gamma_ATAT"],
                p["zeta_T"], p["zeta_AT"], p["K_T"], p["K_AT"],
                p["rho_T"], p["rho_AT"],
                tol=1e-2, max_iter=1000, alpha=0.6
            )
            phi_T, phi_AT, N1_T, N1_AT, *_ , it = res
            if not np.isnan(phi_T):
                N1T_map[i, j] = N1_T
                N1AT_map[i, j] = N1_AT
                if it < 1000:
                    conv_map[i, j] = True

    plot_meanN_phase_boundaries(N1T_map, N1AT_map, conv_map,
                                rho_T_vals, mu_TAT_vals,
                                title_prefix="ρ_T vs μ_TAT: Mean ⟨N⟩ Phase Boundaries")
'''

def plot_meanN_phase_boundaries(N1T_map, N1AT_map, conv_map,
                                rho_T_vals, mu_TAT_vals,
                                title_prefix="ρ_T vs μ_TAT: Mean ⟨N⟩ Phase Boundaries",
                                save_name=None):
    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=500)
    upscale = 2.5

    # Smooth/interpolate
    N1T_s = gaussian_filter(zoom(N1T_map, upscale, order=1), sigma=0.8)
    N1AT_s = gaussian_filter(zoom(N1AT_map, upscale, order=1), sigma=0.8)
    conv_s = zoom(conv_map.astype(float), upscale, order=0)

    x_new = np.linspace(rho_T_vals[0], rho_T_vals[-1], N1T_s.shape[0])
    y_new = np.linspace(mu_TAT_vals[0], mu_TAT_vals[-1], N1T_s.shape[1])
    X, Y = np.meshgrid(x_new, y_new, indexing="ij")

    lw = 0.5
    ax.contour(X, Y, N1T_s, levels=[0.01], colors="black", linewidths=lw)
    ax.contour(X, Y, N1T_s, levels=[0.99], colors="lime", linewidths=lw)
    ax.contour(X, Y, N1AT_s, levels=[0.01], colors="blue", linewidths=lw)
    ax.contour(X, Y, N1AT_s, levels=[0.99], colors="red", linewidths=lw)

    # Non-converged region
    ax.contour(X, Y, 1 - conv_s, levels=[0.01], colors="gray",
               linewidths=0.9, linestyles="--")

    # Region labeling (optional, as before)
    region = np.zeros_like(N1T_s)
    region[(N1T_s > 0.5) & (N1AT_s > 0.5)] = 1
    region[(N1T_s > 0.9) & (N1AT_s < 0.1)] = 2
    region[(N1T_s < 0.1) & (N1AT_s > 0.9)] = 3
    region[(N1T_s < 0.1) & (N1AT_s < 0.1)] = 4

    for label, color, text in [
        (1, "gray", "Coexistence"),
        (2, "green", "Tumor-dominant"),
        (3, "blue", "Anti-tumor-dominant"),
        (4, "black", "Extinction"),
    ]:
        mask = region == label
        if np.any(mask):
            coords = np.argwhere(mask)
            x_c = int(np.median(coords[:, 0]))
            y_c = int(np.median(coords[:, 1]))
            ax.text(x_new[x_c], y_new[y_c], text, color=color,
                    fontsize=8, weight="bold", ha="center", va="center", alpha=0.85)

    ax.set_title(r"$\rho_{T}$ vs $\mu^{T\!-\!AT}$: Mean $\langle N\rangle$ Phase Boundaries",
             fontsize=12, weight="bold")
    ax.set_xlabel(r"$\rho_{T}$", fontsize=11)
    ax.set_ylabel(r"$\mu^{T\!-\!AT}$", fontsize=11)    
    ax.tick_params(labelsize=9)
    ax.set_aspect('auto')

    from matplotlib.lines import Line2D
    legend_lines = [
        Line2D([0], [0], color="black", lw=0.5, label=r"$\langle N^{T}\rangle \approx 0$"),
        Line2D([0], [0], color="lime", lw=0.5, label=r"$\langle N^{T}\rangle \approx 1$"),
        Line2D([0], [0], color="blue", lw=0.5, label=r"$\langle N^{AT}\rangle \approx 0$"),
        Line2D([0], [0], color="red", lw=0.5, label=r"$\langle N^{AT}\rangle \approx 1$"),
        Line2D([0], [0], color="gray", lw=0.5, ls="--",
            label="Non-converged region"),
    ]
    ax.legend(handles=legend_lines, loc="upper right",
              frameon=True, fontsize=7.5, framealpha=0.8,
              facecolor='white', edgecolor='none')

    plt.tight_layout()

    # === Save as panel_E ===
    if save_name is not None:
        os.makedirs("plots", exist_ok=True)
        out_png = f"plots/{save_name}.png"
        out_pdf = f"plots/{save_name}.pdf"
        plt.savefig(out_png, dpi=500, bbox_inches="tight")
        plt.savefig(out_pdf, bbox_inches="tight")
        print(f"Saved: {out_png} and {out_pdf}")
        plt.close(fig)
    else:
        plt.show()


# === main sweep ===
if __name__ == "__main__":
    fixed = {
        "mu_TT": +1.0, "mu_TAT": -1.0, "mu_ATT": -1.0, "mu_ATAT": +1.0,
        "sigma_TT": 0.0, "sigma_TAT": 0.0, "sigma_ATT": 0.0, "sigma_ATAT": 0.0,
        "gamma_TT": 0.0, "gamma_TAT": 0.0, "gamma_ATT": 0.0, "gamma_ATAT": 0.0,
        "zeta_T": 0.0, "zeta_AT": 0.0,
        "K_T": 1.0, "K_AT": 1.0,
        "rho_T": 0.5, "rho_AT": 0.5,
    }

    rho_T_vals = np.linspace(0.1, 1, 150)
    mu_TAT_vals = np.linspace(-2, 2, 150)
    n1, n2 = len(rho_T_vals), len(mu_TAT_vals)
    N1T_map = np.full((n1, n2), np.nan)
    N1AT_map = np.full_like(N1T_map, np.nan)
    conv_map = np.zeros_like(N1T_map, dtype=bool)

    for i, rho_T in enumerate(rho_T_vals):
        for j, mu_TAT in enumerate(mu_TAT_vals):
            p = fixed.copy()
            p["rho_T"], p["rho_AT"], p["mu_TAT"] = rho_T, 1.0 - rho_T, mu_TAT
            res = solve_two_teams_full(
                p["mu_TT"], p["mu_TAT"], p["mu_ATT"], p["mu_ATAT"],
                p["sigma_TT"], p["sigma_TAT"], p["sigma_ATT"], p["sigma_ATAT"],
                p["gamma_TT"], p["gamma_TAT"], p["gamma_ATT"], p["gamma_ATAT"],
                p["zeta_T"], p["zeta_AT"], p["K_T"], p["K_AT"],
                p["rho_T"], p["rho_AT"],
                tol=1e-2, max_iter=1000, alpha=0.6
            )
            phi_T, phi_AT, N1_T, N1_AT, *_ , it = res
            if not np.isnan(phi_T):
                N1T_map[i, j] = N1_T
                N1AT_map[i, j] = N1_AT
                if it < 1000:
                    conv_map[i, j] = True

    # === Save the figure as panel_E ===
    plot_meanN_phase_boundaries(N1T_map, N1AT_map, conv_map,
                                rho_T_vals, mu_TAT_vals,
                                title_prefix="ρ_T vs μ_TAT: Mean ⟨N⟩ Phase Boundaries",
                                save_name="panel_E")
