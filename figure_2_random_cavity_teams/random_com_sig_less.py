#GLV perturbation
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
# ==========================================================
# Unified plot style (matches multi_plot_split)
# ==========================================================
plt.rcParams.update({
    "font.size": 15,
    "font.family": "serif",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 1.2,
    "lines.linewidth": 1.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "figure.figsize": (6, 5),
    "axes.labelsize": 17,
    "axes.titlesize": 19,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13
})

# ==========================================================
# Build interaction matrix with team structure
# ==========================================================
def build_interaction_matrix(n_x, n_y,
                             mu_xx, mu_xy, mu_yx, mu_yy,
                             sigma_xx, sigma_xy, sigma_yx, sigma_yy,
                             rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n_tot = n_x + n_y
    A = np.zeros((n_tot, n_tot))

    # Intra-X block
    A[:n_x, :n_x] = rng.normal(loc=mu_xx/n_x,
                                scale=sigma_xx/np.sqrt(n_x),
                                size=(n_x, n_x))
    np.fill_diagonal(A[:n_x, :n_x], -1.0)

    # Intra-Y block
    A[n_x:, n_x:] = rng.normal(loc=mu_yy/n_y,
                                scale=sigma_yy/np.sqrt(n_y),
                                size=(n_y, n_y))
    np.fill_diagonal(A[n_x:, n_x:], -1.0)

    # Cross blocks
    A[:n_x, n_x:] = rng.normal(loc=mu_xy/n_y,
                                scale=sigma_xy/np.sqrt(n_y),
                                size=(n_x, n_y))
    A[n_x:, :n_x] = rng.normal(loc=mu_yx/n_x,
                                scale=sigma_yx/np.sqrt(n_x),
                                size=(n_y, n_x))
    return A
def build_interaction_matrix(n_x, n_y,
                             mu_xx, mu_xy, mu_yx, mu_yy,
                             sigma_xx, sigma_xy, sigma_yx, sigma_yy,
                             rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n_tot = n_x + n_y
    A = np.zeros((n_tot, n_tot))

    # Intra-X block
    A[:n_x, :n_x] = rng.normal(loc=mu_xx/n_tot,
                                scale=sigma_xx/np.sqrt(n_tot),
                                size=(n_x, n_x))
    np.fill_diagonal(A[:n_x, :n_x], -1.0)

    # Intra-Y block
    A[n_x:, n_x:] = rng.normal(loc=mu_yy/n_tot,
                                scale=sigma_yy/np.sqrt(n_tot),
                                size=(n_y, n_y))
    np.fill_diagonal(A[n_x:, n_x:], -1.0)

    # Cross X→Y
    A[:n_x, n_x:] = rng.normal(loc=mu_xy/n_tot,
                                scale=sigma_xy/np.sqrt(n_tot),
                                size=(n_x, n_y))

    # Cross Y→X
    A[n_x:, :n_x] = rng.normal(loc=mu_yx/n_tot,
                                scale=sigma_yx/np.sqrt(n_tot),
                                size=(n_y, n_x))

    return A

# ==========================================================
# GLV dynamics
# ==========================================================
def glv_rhs(t, N, r, A):
    return N * (r + A @ N)

# ==========================================================
# Simulate baseline
# ==========================================================
def simulate(n_x, n_y,
             mu_xx, mu_xy, mu_yx, mu_yy,
             sigma_xx, sigma_xy, sigma_yx, sigma_yy,
             K_x=1.0, K_y=1.0,
             T=80, n_steps=1500,
             seed=None):
    rng = np.random.default_rng()
    n_tot = n_x + n_y
    A = build_interaction_matrix(n_x, n_y,
                                 mu_xx, mu_xy, mu_yx, mu_yy,
                                 sigma_xx, sigma_xy, sigma_yx, sigma_yy,
                                 rng)
    r = np.concatenate([np.full(n_x, K_x), np.full(n_y, K_y)])
    N0 = rng.uniform(0.5, 1.5, size=n_tot)
    t_eval = np.linspace(0, T, n_steps)
    sol = solve_ivp(glv_rhs, [0, T], N0, args=(r, A),
                    t_eval=t_eval, rtol=1e-6, atol=1e-8)
    return sol.t, sol.y, A, r, N0

# ==========================================================
# Perturbation experiment
# ==========================================================
# ==========================================================
# Perturbation experiment with change detection
# ==========================================================
def simulate_with_perturbation(A, r, N0, T=100, t_p=50, perturb_scale=1.0, n_steps=2000, tol=1e-1):
    t_eval1 = np.linspace(0, t_p, n_steps//2)
    sol1 = solve_ivp(glv_rhs, [0, t_p], N0, args=(r, A),
                     t_eval=t_eval1, rtol=1e-6, atol=1e-8)

    # Apply perturbation
    Np = sol1.y[:, -1] * (1 + perturb_scale * np.random.randn(len(N0)))
    Np = np.clip(Np, 1e-6, None)

    t_eval2 = np.linspace(t_p, T, n_steps//2)
    sol2 = solve_ivp(glv_rhs, [t_p, T], Np, args=(r, A),
                     t_eval=t_eval2, rtol=1e-6, atol=1e-8)

    # Concatenate trajectories
    t_full = np.concatenate([sol1.t, sol2.t])
    N_full = np.concatenate([sol1.y, sol2.y], axis=1)

    # --- Change detection ---
    before = sol1.y[:, -1]
    after = sol2.y[:, -1]
    changed = np.linalg.norm(before - after) > tol

    return t_full, N_full, changed

# ==========================================================
# Different initial conditions
# ==========================================================
def test_initial_conditions(n_trials=3, **kwargs):
    finals = []
    for seed in range(n_trials):
        t, N, A, r, N0 = simulate(**kwargs, seed=seed)
        finals.append(N[:, -1])
    return np.array(finals)

# ==========================================================
# Main test script
# ==========================================================
if __name__ == "__main__":
    # Parameters
    params = dict(
        n_x=20, n_y=20,
        mu_xx=-1.1, mu_xy=-1.1, mu_yx=-1.1, mu_yy=-1.1,
        sigma_xx=0.2, sigma_xy=0.2, sigma_yx=0.2, sigma_yy=0.2,
        T=80, n_steps=1500
    )

    # Baseline
# Baseline
# Baseline plot
# Baseline
t, N, A, r, N0 = simulate(**params, seed=0)

plt.figure()

# Random colors for each species (same style as before)
rng = np.random.default_rng(0)
colors = rng.random((N.shape[0], 3))  # random RGB colors

for i in range(N.shape[0]):
    plt.plot(t, N[i], color=colors[i], alpha=0.85)

#plt.title(r"Unstructured community: $\mu = -1.1,\; \sigma = 0.2$", pad=8)
plt.xlabel("Time")
plt.ylabel("Population")

plt.tight_layout()

plt.savefig("plots/random_community_sig_02.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()
