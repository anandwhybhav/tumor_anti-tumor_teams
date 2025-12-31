import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.integrate import solve_ivp
import os

# ==========================================================
# Define species and team assignment
# ==========================================================
species = ["M1", "Th1", "CTC", "NK", "Mature DC",
           "Treg", "Th2", "M2", "MDSC", "Tumor"]

anti_tumor_team = ["M1", "Th1", "CTC", "NK", "Mature DC"]
pro_tumor_team  = ["Treg", "Th2", "M2", "MDSC", "Tumor"]

anti_idx = [species.index(x) for x in anti_tumor_team]
pro_idx  = [species.index(x) for x in pro_tumor_team]

# ==========================================================
# Empirical adjacency (signs only)
# ==========================================================
A_sign = np.array([
[ 0,   1,   1,  1,  1,  0,   0, -1,   0,  -1],
[ 1,   0,   0,  0,  0,  0,  -1,  0,   0,  -1],
[ 1,   0,   0,  0,  0,  0,  -1,  0,   0,  -1],
[ 1,   0,   0,  0,  0,  0,  -1,  0,   0,  -1],
[ 0,   1,   1,  1,  0,  0,   0,  0,   0,  -1],
[-1,  -1,  -1, -1,  0,  0,   0,  0,   0,   0],
[ 0,  -1,   0,  0,  0,  0,   0,  1,   0,   0],
[-1,   0,   0,  0, -1,  0,   1,  0,   1,   0],
[ 0,  -1,  -1, -1,  0,   1,  0,  0,   0,   0],
[ 0,   0,   0,  0,  0,   0,  0,  0,   0,   0]
])

# ==========================================================
# Sample matrix with separate team statistics
# ==========================================================
def sample_team_matrix(A_sign,
                       mu_TT, mu_ATAT, mu_TAT, mu_ATT,
                       sigma_TT, sigma_ATAT, sigma_TAT, sigma_ATT,
                       anti_idx, pro_idx, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    S = A_sign.shape[0]
    A = np.zeros_like(A_sign, dtype=float)

    for i in range(S):      # target (affected)
        for j in range(S):  # source (affector)
            s = A_sign[i, j]
            if s == 0:
                continue
            if j in anti_idx and i in anti_idx:
                mu, sigma = mu_ATAT, sigma_ATAT
            elif j in pro_idx and i in pro_idx:
                mu, sigma = mu_TT, sigma_TT
            elif j in anti_idx and i in pro_idx:
                mu, sigma = mu_TAT, sigma_TAT
            elif j in pro_idx and i in anti_idx:
                mu, sigma = mu_ATT, sigma_ATT
            A[i, j] = abs(s) * rng.normal(mu / S, sigma / np.sqrt(S))
    return A

# ==========================================================
# GLV solver
# ==========================================================
def glv_rhs(t, N, K_vec, A):
    return N * (K_vec - N + A @ N)

def simulate_empirical(A_sign,
                       mu_TT=+1.0, mu_ATAT=+1.0, mu_TAT=-1.0, mu_ATT=-1.0,
                       sigma_TT=0.4, sigma_ATAT=0.4, sigma_TAT=0.4, sigma_ATT=0.4,
                       K_bar=1.0, zeta=0.25, T=100, seed=42):
    rng = np.random.default_rng()
    A_emp = sample_team_matrix(A_sign, mu_TT, mu_ATAT, mu_TAT, mu_ATT,
                               sigma_TT, sigma_ATAT, sigma_TAT, sigma_ATT,
                               anti_idx, pro_idx, rng)
    S = A_emp.shape[0]
    K_vec = K_bar + zeta * rng.normal(size=S)
    N0 = np.abs(0.5 + 0.1 * rng.normal(size=S))

    sol = solve_ivp(glv_rhs, [0, T], N0,
                    args=(K_vec, A_emp),
                    dense_output=True, rtol=1e-6, atol=1e-8)
    t_vals = np.linspace(0, T, 400)
    N_vals = sol.sol(t_vals)
    return t_vals, N_vals, A_emp

# ==========================================================
# Plotting helpers
# ==========================================================
def plot_trajectories(t, N, iteration, save_folder="plots"):
    os.makedirs(save_folder, exist_ok=True)
    cmap_anti = plt.cm.Greens
    cmap_pro  = plt.cm.Reds
    anti_colors = [cmap_anti(i / (len(anti_idx) + 1)) for i in range(1, len(anti_idx) + 1)]
    pro_colors  = [cmap_pro(i / (len(pro_idx) + 1))   for i in range(1, len(pro_idx) + 1)]

    plt.figure(figsize=(8,5))
    for k, idx in enumerate(anti_idx):
        plt.plot(t, N[idx], color=anti_colors[k], lw=2, label=species[idx] + " (anti)")
    for k, idx in enumerate(pro_idx):
        plt.plot(t, N[idx], color=pro_colors[k], lw=2, label=species[idx] + " (pro)")

    plt.xlabel("Time", fontsize=12)
    plt.ylabel("Population", fontsize=12)
    plt.title(f"GLV Dynamics ", fontsize=13, weight="bold")
    plt.ylim(bottom=0)
    plt.tight_layout()
    plt.legend(fontsize=8, frameon=False, ncol=2)
    fname = os.path.join(save_folder, f"glv_dynamics_iter{iteration}.png")
    plt.savefig(fname, dpi=600, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname}")

def plot_empirical_matrix(A_emp, iteration, save_folder="plots"):
    os.makedirs(save_folder, exist_ok=True)
    df = pd.DataFrame(A_emp, index=species, columns=species)
    plt.figure(figsize=(7,6))
    sns.heatmap(df, cmap="bwr", center=0,
                linewidths=0.4, linecolor="gray",
                cbar_kws={'label': 'Interaction strength'},
                square=True)
    plt.title(f"Empirical Immune–Tumor Matrix (Iter {iteration})", fontsize=13)
    plt.xlabel("Source (affector j)")
    plt.ylabel("Target (affected i)")
    plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0)
    plt.tight_layout()
    fname = os.path.join(save_folder, f"adj_matrix_iter{iteration}.png")
    plt.savefig(fname, dpi=600, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname}")

# ==========================================================
# Run two iterations
# ==========================================================
if __name__ == "__main__":
    sig = 0.8
    for iteration in [1, 2]:
        t, N, A_emp = simulate_empirical(
            A_sign,
            mu_TT=+1.0, mu_ATAT=+1.0, mu_TAT=-1.0, mu_ATT=-1.0,
            sigma_TT=sig, sigma_ATAT=sig, sigma_TAT=sig, sigma_ATT=sig,
            T=100, seed=42 + iteration  # different seeds per iteration
        )
        plot_trajectories(t, N, iteration)
        plot_empirical_matrix(A_emp, iteration)
