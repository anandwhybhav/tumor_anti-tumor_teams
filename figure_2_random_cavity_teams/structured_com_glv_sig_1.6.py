import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os

# ==========================================================
# Build interaction matrix (two teams, mean-field scaling)
# ==========================================================
def build_interaction_matrix(n_T, n_AT,
                             mu_TT, mu_ATAT, mu_TAT,
                             sigma_TT, sigma_ATAT, sigma_TAT,
                             rng=None):
    if rng is None:
        rng = np.random.default_rng()
    S = n_T + n_AT
    # mean-field scaling
    scale_TT = mu_TT / S
    scale_ATAT = mu_ATAT / S
    scale_TAT = mu_TAT / S

    A_TT = rng.normal(loc=scale_TT, scale=sigma_TT/np.sqrt(S), size=(n_T, n_T))
    A_ATAT = rng.normal(loc=scale_ATAT, scale=sigma_ATAT/np.sqrt(S), size=(n_AT, n_AT))
    A_TAT = rng.normal(loc=scale_TAT, scale=sigma_TAT/np.sqrt(S), size=(n_T, n_AT))
    A_ATT = rng.normal(loc=scale_TAT, scale=sigma_TAT/np.sqrt(S), size=(n_AT, n_T))

    np.fill_diagonal(A_TT, 0.0)
    np.fill_diagonal(A_ATAT, 0.0)

    top = np.concatenate([A_TT, A_TAT], axis=1)
    bot = np.concatenate([A_ATT, A_ATAT], axis=1)
    return np.concatenate([top, bot], axis=0)

# ==========================================================
# GLV with logistic self-limitation
# ==========================================================
def glv_rhs(t, N, K_vec, A):
    return N * (K_vec - N + A @ N)

def simulate(n_T, n_AT,
             mu_TT, mu_ATAT, mu_TAT,
             sigma_TT, sigma_ATAT, sigma_TAT,
             K_bar, zeta,
             T, seed):
    rng = np.random.default_rng()
    A = build_interaction_matrix(n_T, n_AT,
                                 mu_TT, mu_ATAT, mu_TAT,
                                 sigma_TT, sigma_ATAT, sigma_TAT,
                                 rng=rng)
    S = n_T + n_AT
    K_vec = K_bar + zeta * rng.normal(size=S)
    N0 = np.abs(0.5 + 0.1 * rng.normal(size=S))

    sol = solve_ivp(glv_rhs, [0, T], N0,
                    args=(K_vec, A),
                    dense_output=True, rtol=1e-6, atol=1e-8)
    t_vals = np.linspace(0, T, 400)
    N_vals = sol.sol(t_vals)
    return t_vals, N_vals, S

# ==========================================================
# Multi-panel plotting
# ==========================================================
# ==========================================================
# Split into individual panels
# ==========================================================
def multi_plot_split(sigma_value, tag):
    params = [
        (0.5, 0.5, -1.0, "P"),
        (1.2, 0.5, -1.0, "Q"),
        (1.8, 0.5, -1.0, "R"),
    ]

    plt.rcParams.update({
        "font.size": 14,
        "font.family": "serif",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.linewidth": 1.2,
        "lines.linewidth": 1.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 5,
        "ytick.major.size": 5
    })

    os.makedirs("plots", exist_ok=True)

    # === First pass: find global y limits ===
    all_ymin, all_ymax = np.inf, -np.inf
    cached_sims = []
    for mu_TT, mu_ATAT, mu_TAT, label in params:
        t_vals, N_vals, S = simulate(
            n_T=20, n_AT=20,
            mu_TT=mu_TT, mu_ATAT=mu_ATAT, mu_TAT=mu_TAT,
            sigma_TT=sigma_value, sigma_ATAT=sigma_value, sigma_TAT=sigma_value,
            K_bar=1.0, zeta=0.0,
            T=100, seed=42
        )
        ymin, ymax = N_vals.min(), N_vals.max()
        all_ymin = min(all_ymin, ymin)
        all_ymax = max(all_ymax, ymax)
        cached_sims.append((mu_TT, mu_ATAT, mu_TAT, label, t_vals, N_vals, S))

    # Add small margin
    y_margin = 0.05 * (all_ymax - all_ymin)
    ylims = (all_ymin - y_margin, all_ymax + y_margin)

    # === Second pass: plot using common y scale ===
    for mu_TT, mu_ATAT, mu_TAT, label, t_vals, N_vals, S in cached_sims:
        fig, ax = plt.subplots(figsize=(6, 5))

        n_T = 10
        for i in range(n_T):
            ax.plot(t_vals, N_vals[i], color='red', alpha=0.8)
        for j in range(n_T, S):
            ax.plot(t_vals, N_vals[j], color='green', alpha=0.8)

        ax.set_ylim(ylims)
        '''ax.set_title(
            fr"$\mu^{{T\!-T}} = {mu_TT},\; \mu^{{AT\!-AT}} = {mu_ATAT},\; \sigma^{{\mathrm{{all}}}} = 1.6$",
            pad=8
        )'''

        ax.set_xlabel("Time")
        ax.set_ylabel("Population")

        # Panel label
        #ax.text(-0.15, 1.08, label, transform=ax.transAxes,
        #        fontsize=16, fontweight='bold', va='top', ha='left')

        # Legend
        handles = [
            plt.Line2D([0], [0], color='red', lw=2, label="Tumor Team (T)"),
            plt.Line2D([0], [0], color='green', lw=2, label="Anti-Tumor Team (AT)")
        ]
        ax.legend(handles=handles, loc="center right", frameon=False)

        filename = f"plots/panel_{label}_sigma_{tag}.png"
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {filename}")


# ==========================================================
# Example run
# ==========================================================
if __name__ == "__main__":
    multi_plot_split(sigma_value=1.6, tag="1.6")
