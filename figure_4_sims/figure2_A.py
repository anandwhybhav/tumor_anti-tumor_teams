import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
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


# =========================================
# Math utilities
# =========================================
@njit
def erf_approx(x):
    """Fast erf approximation."""
    sign = 1.0 if x >= 0 else -1.0
    x = abs(x)
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    p = 0.3275911
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t * np.exp(-x*x))
    return sign * y


@njit
def truncated_moments(mean, std):
    """
    Moments of a N(mean, std^2) truncated at 0 (i.e., X = max(0, Z)).
    Returns: (phi, N1, N2)
    """
    tiny = 1e-14
    if std <= tiny:
        if mean > 0:
            return 1.0, mean, mean**2
        else:
            return 0.0, 0.0, 0.0

    alpha = -mean / std
    phi = 0.5 * (1.0 + erf_approx(-alpha / np.sqrt(2.0)))
    if phi < 1e-14:
        return 0.0, 0.0, 0.0

    lambda_alpha = np.exp(-0.5 * alpha * alpha) / (np.sqrt(2.0 * np.pi) * phi)
    N1 = mean + std * lambda_alpha
    N2 = mean*mean + std*std + std * mean * lambda_alpha
    return phi, N1, N2


# =========================================
# Core solver
# =========================================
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
    N1_T, N1_AT, N2_T, N2_AT, V_T, V_AT = 1.0, 1.0, 1.0, 1.0, 1.0, 1.0

    for it in range(max_iter):
        u_tilde_T = 1.0 + (rho_T * V_T * (gamma_TT * sigma_TT**2)
                           + rho_AT * V_AT * (gamma_TAT * sigma_TAT * sigma_ATT))
        u_tilde_AT = 1.0 + (rho_AT * V_AT * (gamma_ATAT * sigma_ATAT**2)
                            + rho_T * V_T * (gamma_ATT * sigma_ATT * sigma_TAT))
        if u_tilde_T <= 1e-6 or u_tilde_AT <= 1e-6:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, it

        mu_sum_T  = mu_TT * rho_T * N1_T + mu_TAT * rho_AT * N1_AT
        mu_sum_AT = mu_ATAT * rho_AT * N1_AT + mu_ATT * rho_T * N1_T

        N0_mean_T  = (K_T + mu_sum_T) / u_tilde_T
        N0_mean_AT = (K_AT + mu_sum_AT) / u_tilde_AT

        N0_var_T  = (zeta_T**2 + sigma_TT**2 * rho_T * N2_T + sigma_TAT**2 * rho_AT * N2_AT) / (u_tilde_T**2)
        N0_var_AT = (zeta_AT**2 + sigma_ATAT**2 * rho_AT * N2_AT + sigma_ATT**2 * rho_T * N2_T) / (u_tilde_AT**2)

        if N0_var_T < 0 or N0_var_AT < 0:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, it

        phi_T_new, N1_T_new, N2_T_new = truncated_moments(N0_mean_T, np.sqrt(N0_var_T))
        phi_AT_new, N1_AT_new, N2_AT_new = truncated_moments(N0_mean_AT, np.sqrt(N0_var_AT))

        if not (0 <= phi_T_new <= 1 and 0 <= phi_AT_new <= 1):
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, it

        V_T_new, V_AT_new = phi_T_new / u_tilde_T, phi_AT_new / u_tilde_AT
        delta = max(abs(phi_T_new - phi_T), abs(phi_AT_new - phi_AT),
                    abs(N1_T_new - N1_T), abs(N1_AT_new - N1_AT),
                    abs(N2_T_new - N2_T), abs(N2_AT_new - N2_AT),
                    abs(V_T_new - V_T), abs(V_AT_new - V_AT))

        phi_T = alpha * phi_T_new + (1 - alpha) * phi_T
        phi_AT = alpha * phi_AT_new + (1 - alpha) * phi_AT
        N1_T = alpha * N1_T_new + (1 - alpha) * N1_T
        N1_AT = alpha * N1_AT_new + (1 - alpha) * N1_AT
        N2_T = alpha * N2_T_new + (1 - alpha) * N2_T
        N2_AT = alpha * N2_AT_new + (1 - alpha) * N2_AT
        V_T = alpha * V_T_new + (1 - alpha) * V_T
        V_AT = alpha * V_AT_new + (1 - alpha) * V_AT

        if delta < tol:
            return phi_T, phi_AT, N1_T, N1_AT, N2_T, N2_AT, V_T, V_AT, it + 1
    return phi_T, phi_AT, N1_T, N1_AT, N2_T, N2_AT, V_T, V_AT, max_iter


# =========================================
# Mapping + plotting helpers
# =========================================
def compute_phase_map(param_vals1, param_vals2, fixed_params, param1_name, param2_name,
                      base_tol=1e-2, sensitivity=1.0, alpha=0.6, max_iter=1000):
    n1, n2 = len(param_vals1), len(param_vals2)
    phi_T_map = np.full((n1, n2), np.nan)
    phi_AT_map = np.full_like(phi_T_map, np.nan)
    N1T_map = np.full_like(phi_T_map, np.nan)
    N1AT_map = np.full_like(phi_T_map, np.nan)
    conv_map = np.zeros_like(phi_T_map, dtype=bool)

    tol = base_tol * sensitivity
    for i in range(n1):
        for j in range(n2):
            params = fixed_params.copy()
            params[param1_name] = param_vals1[i]
            params[param2_name] = param_vals2[j]
            res = solve_two_teams_full(
                params['mu_TT'], params['mu_TAT'], params['mu_ATT'], params['mu_ATAT'],
                params['sigma_TT'], params['sigma_TAT'], params['sigma_ATT'], params['sigma_ATAT'],
                params['gamma_TT'], params['gamma_TAT'], params['gamma_ATT'], params['gamma_ATAT'],
                params['zeta_T'], params['zeta_AT'], params['K_T'], params['K_AT'],
                params['rho_T'], params['rho_AT'],
                tol=tol, max_iter=max_iter, alpha=alpha
            )
            phi_T, phi_AT, N1_T, N1_AT, *_ , it = res
            if not np.isnan(phi_T):
                phi_T_map[i, j], phi_AT_map[i, j] = phi_T, phi_AT
                N1T_map[i, j], N1AT_map[i, j] = N1_T, N1_AT
                if it < max_iter:
                    conv_map[i, j] = True
    return phi_T_map, phi_AT_map, N1T_map, N1AT_map, conv_map


# =========================================
# Save individual panels for later assembly
# =========================================
def save_split_panels(phi_T_map, phi_AT_map, N1T_map, N1AT_map, conv_map,
                      p1_vals, p2_vals, p1_label, p2_label,
                      title_prefix, folder_name="plots/figure1"):
    os.makedirs(folder_name, exist_ok=True)

    panels = [
        (phi_T_map,  r"$\phi^{T}$ (Tumor)",          "A", "viridis", (0, 1)),
        (phi_AT_map, r"$\phi^{AT}$ (Anti-tumor)",    "B", "viridis", (0, 1)),
        (N1T_map,    r"$\langle N^{T}\rangle$ (Tumor)",      "D", "plasma",  (0, 1.2)),
        (N1AT_map,   r"$\langle N^{AT}\rangle$ (Anti-tumor)","E","plasma",  (0, 1.2))
    ]

    for map_data, title, label, cmap, (vmin, vmax) in panels:
        fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
        data_display = np.copy(map_data)
        if "⟨N" in title or "N_" in title:  # avoid values > 1.2
            data_display = np.clip(data_display, 0, 1.2)

        im = ax.imshow(np.ma.masked_invalid(data_display.T),
                       origin='lower', aspect='auto',
                       extent=[p1_vals[0], p1_vals[-1], p2_vals[0], p2_vals[-1]],
                       cmap=cmap, vmin=vmin, vmax=vmax)

        # === Titles & axis labels ===
        #ax.set_title(title, fontsize=13, weight="bold")
        ax.set_xlabel(p1_label, fontsize=12)
        ax.set_ylabel(p2_label, fontsize=12)

        # === Red overlay for non-converged ===
        mask = ~conv_map.T
        ax.imshow(mask, origin='lower', aspect='auto',
                  extent=[p1_vals[0], p1_vals[-1], p2_vals[0], p2_vals[-1]],
                  cmap=mcolors.ListedColormap(['none', (0.7, 0, 0, 0.8)]),
                  interpolation='nearest')

        # === Colorbar ===
        cbar = fig.colorbar(im, ax=ax)
        if "N_" in title:  # mean abundance panels
            ticks = np.linspace(0, 1.2, 7)
            tick_labels = [f"{t:.1f}" if t < 1.2 else "≥1.2" for t in ticks]
            cbar.set_ticks(ticks)
            cbar.set_ticklabels(tick_labels)
            cbar.ax.set_ylabel(r"Mean population $\langle N\rangle$",
                               rotation=270, labelpad=15)
        else:
            cbar.ax.set_ylabel(r"Survival fraction $\phi$",
                               rotation=270, labelpad=15)

        # === Legend patch for divergent regions ===
        red_patch = plt.Line2D([0], [0], color=(0.7, 0, 0, 0.8), lw=6,
                               label="Exponential growth / GLV breakdown")
        ax.legend(handles=[red_patch],
                  loc="upper center", bbox_to_anchor=(0.5, 1.18),
                  fontsize=9, frameon=False)

        fig.tight_layout()
        out_png = os.path.join(folder_name, f"panel_{label}.png")
        out_pdf = os.path.join(folder_name, f"panel_{label}.pdf")
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.savefig(out_pdf, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {label}: {out_png}")

# =========================================
# Run sweep and save split panels
# =========================================
if __name__ == "__main__":
    fixed = {
        'mu_TT': +1.0,  'mu_TAT': -1.0,  'mu_ATT': -1.0,  'mu_ATAT': +1.0,
        'sigma_TT': 0.2,'sigma_TAT': 0.2,'sigma_ATT': 0.2,'sigma_ATAT': 0.2,
        'gamma_TT': 0.0,'gamma_TAT': 0.0,'gamma_ATT': 0.0,'gamma_ATAT': 0.0,
        'zeta_T': 0.2,  'zeta_AT': 0.2,
        'K_T': 1.0,     'K_AT': 1.0,
        'rho_T': 0.5,   'rho_AT': 0.5
    }

    mu_TT_vals = np.linspace(-2, 2, 100)
    mu_ATAT_vals = np.linspace(-2, 2, 100)

    print("Computing phase map...")
    phi_T, phi_AT, N1T, N1AT, conv = compute_phase_map(mu_TT_vals, mu_ATAT_vals, fixed, "mu_TT", "mu_ATAT")

    print("Saving individual panels for Figure 1...")
    save_split_panels(
        phi_T, phi_AT, N1T, N1AT, conv,
        mu_TT_vals, mu_ATAT_vals,
        r"$\mu^{T\!-\!T}$",           # x-axis label
        r"$\mu^{AT\!-\!AT}$",         # y-axis label
        r"Sweep $\mu^{T\!-\!T}$ vs $\mu^{AT\!-\!AT}$",
        folder_name="plots/"
    )

    
