import numpy as np
import matplotlib.pyplot as plt
from numba import njit
plt.rcParams.update({
    "font.size": 15,
    "axes.labelsize": 17,
    "axes.titlesize": 19,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13
})

# -----------------------------------------------------------
# === Truncated Gaussian Moments + erf Approximation ===
# -----------------------------------------------------------
@njit
def erf_approx(x):
    sign = 1 if x >= 0 else -1
    x = abs(x)
    t = 1.0 / (1.0 + 0.5 * x)
    tau = t * np.exp(-x**2 - 1.26551223 + t * (
        1.00002368 + t*(0.37409196 + t*(0.09678418 +
        t*(-0.18628806 + t*(0.27886807 + t*(-1.13520398 +
        t*(1.48851587 + t*(-0.82215223 + t*0.17087277)))))))))
    return sign * (1 - tau)

@njit
def truncated_moments_numba(mean, std):
    if std <= 1e-14:
        return 1.0, mean, mean**2
    alpha = -mean/std
    phi = 0.5 * (1 + erf_approx(-alpha/np.sqrt(2)))
    if phi < 1e-14:
        return 0.0, 0.0, 0.0
    lam = np.exp(-0.5*alpha**2)/(np.sqrt(2*np.pi)*phi)
    N1 = mean + std*lam
    N2 = mean**2 + std**2 + std*mean*lam
    return phi, N1, N2

# -----------------------------------------------------------
# === Main Self-Consistent Solver (unchanged) ===
# -----------------------------------------------------------
@njit
def solve_all_numba(mu, sigma, gamma, zeta, K_bar, u, v_init=1.0, 
                    tol=1e-1, max_iter=1000):

    v = v_init
    phi, N1, N2 = 0.1, 1.0, 1.0
    converged = False

    for _ in range(max_iter):
        sigma2gv = sigma**2 * gamma * v
        u_bar = u + phi * sigma2gv
        if abs(u_bar) < 1e-12:
            return np.nan, np.nan, np.nan, np.nan, np.nan

        N0_mean = (K_bar + phi*mu*N1)/u_bar
        N0_std  = np.sqrt((zeta**2 + sigma**2 * phi*N2) / (u_bar*u_bar))
        phi_new, N1_new, N2_new = truncated_moments_numba(N0_mean, N0_std)

        u_bar_new = u + phi_new * sigma2gv
        if abs(u_bar_new) < 1e-12:
            return np.nan, np.nan, np.nan, np.nan, np.nan

        v_new = phi_new/u_bar_new

        if max(abs(phi_new-phi), abs(N1_new-N1), abs(N2_new-N2), abs(v_new-v)) < tol:
            return phi_new, N1_new, N2_new, u_bar_new, N2_new/(phi_new*N1_new**2)

        # damp
        alpha = 0.5
        phi = alpha*phi_new+(1-alpha)*phi
        N1  = alpha*N1_new+(1-alpha)*N1
        N2  = alpha*N2_new+(1-alpha)*N2
        v   = alpha*v_new +(1-alpha)*v

    return np.nan, np.nan, np.nan, np.nan, np.nan

# -----------------------------------------------------------
# === Set grid ===
# -----------------------------------------------------------
mu_vals    = np.linspace(-2, 2, 80)
sigma_vals = np.linspace(0, 2, 80)

gamma = 0.0
zeta  = 0.0
K_bar = 1.0
u_used = 1.0

phi_map  = np.full((len(mu_vals), len(sigma_vals)), np.nan)
chi_uns  = np.full_like(phi_map, np.nan)
chi_simp = np.full_like(phi_map, np.nan)
den_map  = np.full_like(phi_map, np.nan)

# -----------------------------------------------------------
# === Compute φ, χ (simplified + unsimplified), denominator ===
# -----------------------------------------------------------
for i, mu in enumerate(mu_vals):
    for j, sigma in enumerate(sigma_vals):

        phi, N1, N2, u_eff, _ = solve_all_numba(mu, sigma, gamma, zeta, K_bar, u_used)
        phi_map[i, j] = phi

        if not (np.isfinite(phi) and phi > 0 and np.isfinite(u_eff)):
            continue

        # v from u_eff relation (when gamma!=0)
        if abs(gamma) > 1e-14:
            v = (u_used - u_eff)/(phi*sigma**2*gamma)
        else:
            v = 0.0

        # === simplified χ ===
        denom_s = u_used - phi*sigma**2*(1 + gamma*v)
        if abs(denom_s) > 1e-14:
            chi_simp[i, j] = 1.0/denom_s
        den_map[i, j] = denom_s

        # === unsimplified χ ===
        denom_u = (u_used - phi*sigma**2*gamma*v)**2 - phi*sigma**2
        if abs(denom_u) > 1e-14:
            chi_uns[i, j] = 1.0/denom_u


# -----------------------------------------------------------
# === Overlay: zero-denominator curve ===
# -----------------------------------------------------------
def overlay_denom_zero(ax, mu_vals, sigma_vals, denom_map):
    mu_c, sig_c = [], []
    for i, mu in enumerate(mu_vals):
        row = denom_map[i]
        valid = np.isfinite(row)
        if np.sum(valid) < 2:
            continue
        s = sigma_vals
        g = row
        for j in range(len(s)-1):
            if valid[j] and valid[j+1]:
                if g[j] == 0 or g[j]*g[j+1] < 0:
                    # linear interpolation
                    s1, s2 = s[j], s[j+1]
                    s_star = s1 - g[j]*(s2-s1)/(g[j+1] - g[j])
                    mu_c.append(mu)
                    sig_c.append(s_star)
                    break

    # Draw curve
    if len(mu_c) > 2:
        idx = np.argsort(mu_c)
        mu_arr  = np.array(mu_c)[idx]
        sig_arr = np.array(sig_c)[idx]
        ax.plot(mu_arr, sig_arr, 'r--', lw=2, label='denominator = 0')

        # === Add label "Multiple Attractors / MA" slightly above the curve ===
        mid = len(mu_arr) // 2      # midpoint index
        ax.text(mu_arr[mid], sig_arr[mid] + 0.06,   # bump above curve
                "Multiple Attractors ",
                color='Orange', fontsize=11,
                ha='center', va='bottom')


# -----------------------------------------------------------
# === Plot: χ simplified, χ unsimplified, φ + denominator curve ===
# -----------------------------------------------------------
# -----------------------------------------------------------
# === Build convergence mask: True = converged, False = bad ===
# -----------------------------------------------------------
conv_map = np.isfinite(phi_map) & (phi_map >= 0) & (phi_map <= 1)


# -----------------------------------------------------------
# Utility: draw red mask
# -----------------------------------------------------------
from matplotlib import colors as mcolors
from matplotlib.patches import Patch

from matplotlib.patches import Patch
import matplotlib.colors as mcolors

def overlay_nonconverged(ax, conv_map, extent):
    mask = ~conv_map.T  # transpose for imshow orientation

    # === SAME red overlay as two-team code ===
    ax.imshow(
        mask,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap=mcolors.ListedColormap(['none', (0.7, 0, 0, 1)]),
        interpolation='nearest'
    )

    # === SAME legend style ===
    legend_elements = [Patch(
        facecolor=(0.7, 0, 0, 1), edgecolor='none',
        label="Red = Exponential growth / GLV breakdown"
    )]

    ax.legend(
        handles=legend_elements,
        loc="upper left",
        fontsize=8,
        frameon=True,
        framealpha=0.8,
        facecolor="white",
        edgecolor="none"
    )


# -----------------------------------------------------------
# === Plot: χ unsimplified ===
# -----------------------------------------------------------


# -----------------------------------------------------------
# === Plot: φ with denominator-zero curve + red nonconv mask ===
# -----------------------------------------------------------
# -----------------------------------------------------------
# === Define extent for imshow (missing earlier) ===
# -----------------------------------------------------------
extent = [mu_vals[0], mu_vals[-1], sigma_vals[0], sigma_vals[-1]]

# -----------------------------------------------------------
# === Plot: φ with denominator-zero curve + red nonconv mask ===
# -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(6,5))

im = ax.imshow(phi_map.T, origin='lower', aspect='auto', extent=extent,
               cmap='viridis', vmin=0, vmax=1)
plt.colorbar(im, pad =0.03, ax=ax, label=r"Survival fraction $\phi$")

overlay_denom_zero(ax, mu_vals, sigma_vals, den_map)
overlay_nonconverged(ax, conv_map, extent)

#ax.set_title(r'$\phi $')
ax.set_xlabel('μ')
ax.set_ylabel('σ')

plt.tight_layout()

plt.savefig("plots/multiple_attract_random.png", dpi=300)
plt.savefig("plots/multiple_attract_random.pdf")
