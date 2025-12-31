# =========================================
# ========== FINAL PANEL PLOTS A–D ========
# =========================================

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

os.makedirs("plots/panels", exist_ok=True)

def save_single_panel(map_data, conv_map,
                      p1_vals, p2_vals,
                      p1_label, p2_label,
                      title, cmap, vmin, vmax,
                      filename, cbar_label):
    """
    Saves one clean panel for manuscript use.
    Includes:
    - heatmap
    - formal colorbar label
    - breakdown mask
    - legend
    """

    fig, ax = plt.subplots(figsize=(6, 5))

    # Clip ⟨N⟩ values
    data_display = np.copy(map_data)
    if "⟨N" in title:
        data_display = np.clip(data_display, 0, 1.2)

    # Main heatmap
    im = ax.imshow(np.ma.masked_invalid(data_display.T),
                   origin='lower', aspect='auto',
                   extent=[p1_vals[0], p1_vals[-1],
                           p2_vals[0], p2_vals[-1]],
                   cmap=cmap, vmin=vmin, vmax=vmax)

    # Title + labels
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel(p1_label)
    ax.set_ylabel(p2_label)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.set_ylabel(cbar_label, rotation=270, labelpad=15)

    # If it is an N plot, set ticks
    if "⟨N" in title:
        ticks = np.linspace(0, 1.2, 7)
        cbar.set_ticks(ticks)
        tick_labels = [f"{t:.1f}" if t < 1.2 else "≥1.2" for t in ticks]
        cbar.set_ticklabels(tick_labels)

    # Red breakdown overlay
    mask = ~conv_map.T
    ax.imshow(mask,
              origin='lower', aspect='auto',
              extent=[p1_vals[0], p1_vals[-1],
                      p2_vals[0], p2_vals[-1]],
              cmap=mcolors.ListedColormap(['none', (0.7, 0, 0, 1)]),
              interpolation='nearest')

    # Legend (inside)
    legend_elements = [
        Patch(facecolor=(0.7, 0, 0, 1), edgecolor='none',
              label="Red = Exponential growth / Breakdown of GLVs")
    ]
    ax.legend(handles=legend_elements,
              loc="upper left",
              fontsize=9,
              frameon=True, framealpha=0.85,
              facecolor="white", edgecolor="none")

    fig.tight_layout()

    # Save
    out_png = f"plots/panels/{filename}.png"
    out_pdf = f"plots/panels/{filename}.pdf"
    fig.savefig(out_png, dpi=350)
    fig.savefig(out_pdf)
    plt.close(fig)

    print(f"Saved {filename}: {out_png}")


# =====================================================
# =========== PRODUCE PANELS A, B, C, D ===============
# =====================================================

# Use Sweep A arrays:
# rho_T_vals, mu_TAT_vals, phi_T_map, phi_AT_map, N1T_map, N1AT_map, conv_map

# Transpose for consistent orientation (x=ρT, y=μTAT)
phi_T_T  = phi_T_map.T
phi_AT_T = phi_AT_map.T
N1T_T    = N1T_map.T
N1AT_T   = N1AT_map.T
conv_T   = conv_map.T

# PANEL A — φᵀ
save_single_panel(
    phi_T_T, conv_T,
    rho_T_vals, mu_TAT_vals,
    r"$\rho_{T}$", r"$\mu^{T-AT}$",
    r"$\phi^{T}$ (Tumor)",
    cmap="viridis", vmin=0, vmax=1,
    filename="panel_A",
    cbar_label=r"Active fraction $\phi^{T}$"
)

# PANEL B — φᴬᵀ
save_single_panel(
    phi_AT_T, conv_T,
    rho_T_vals, mu_TAT_vals,
    r"$\rho_{T}$", r"$\mu^{T-AT}$",
    r"$\phi^{AT}$ (Anti-tumor)",
    cmap="viridis", vmin=0, vmax=1,
    filename="panel_B",
    cbar_label=r"Active fraction $\phi^{AT}$"
)

# PANEL C — ⟨Nᵀ⟩
save_single_panel(
    N1T_T, conv_T,
    rho_T_vals, mu_TAT_vals,
    r"$\rho_{T}$", r"$\mu^{T-AT}$",
    r"$\langle N^{T}\rangle$ (Tumor)",
    cmap="plasma", vmin=0, vmax=1.2,
    filename="panel_C",
    cbar_label=r"Mean population $\langle N_{T}\rangle$"
)

# PANEL D — ⟨Nᴬᵀ⟩
save_single_panel(
    N1AT_T, conv_T,
    rho_T_vals, mu_TAT_vals,
    r"$\rho_{T}$", r"$\mu^{T-AT}$",
    r"$\langle N^{AT}\rangle$ (Anti-tumor)",
    cmap="plasma", vmin=0, vmax=1.2,
    filename="panel_D",
    cbar_label=r"Mean population $\langle N_{AT}\rangle$"
)

