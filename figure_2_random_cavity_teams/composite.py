import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

plt.rcParams.update({
    "font.size": 15,
    "axes.labelsize": 17,
    "axes.titlesize": 19,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13
})


try:
    from numba import njit
except Exception:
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
    sign = 1.0 if x >= 0 else -1.0
    x = abs(x)
    a1,a2,a3,a4,a5 = 0.254829592,-0.284496736,1.421413741,-1.453152027,1.061405429
    p=0.3275911
    t=1.0/(1.0+p*x)
    y=1.0-(((((a5*t+a4)*t+a3)*t+a2)*t+a1)*t*np.exp(-x*x))
    return sign*y


@njit
def truncated_moments(mean,std):
    tiny=1e-14
    if std<=tiny:
        if mean>0: return 1.0,mean,mean**2
        else: return 0.0,0.0,0.0
    alpha=-mean/std
    phi=0.5*(1.0+erf_approx(-alpha/np.sqrt(2.0)))
    if phi<1e-14: return 0.0,0.0,0.0
    lam=np.exp(-0.5*alpha*alpha)/(np.sqrt(2*np.pi)*phi)
    N1=mean+std*lam
    N2=mean*mean+std*std+std*mean*lam
    return phi,N1,N2


@njit
def solve_two_teams_full(mu_TT,mu_TAT,mu_ATT,mu_ATAT,
                         sigma_TT,sigma_TAT,sigma_ATT,sigma_ATAT,
                         gamma_TT,gamma_TAT,gamma_ATT,gamma_ATAT,
                         zeta_T,zeta_AT,K_T,K_AT,
                         rho_T,rho_AT,tol=1e-2,max_iter=1000,alpha=0.6):
    phi_T,phi_AT=0.5,0.5
    N1_T,N1_AT=1.0,1.0
    N2_T,N2_AT=1.0,1.0
    V_T,V_AT=1.0,1.0
    for it in range(max_iter):
        uT=1.0+(rho_T*V_T*(gamma_TT*sigma_TT*sigma_TT)+rho_AT*V_AT*(gamma_TAT*sigma_TAT*sigma_ATT))
        uA=1.0+(rho_AT*V_AT*(gamma_ATAT*sigma_ATAT*sigma_ATAT)+rho_T*V_T*(gamma_ATT*sigma_ATT*sigma_TAT))
        if uT<=1e-6 or uA<=1e-6:
            return np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,it
        mu_sum_T=mu_TT*rho_T*N1_T+mu_TAT*rho_AT*N1_AT
        mu_sum_AT=mu_ATAT*rho_AT*N1_AT+mu_ATT*rho_T*N1_T
        N0_mean_T=(K_T+mu_sum_T)/uT
        N0_mean_AT=(K_AT+mu_sum_AT)/uA
        N0_var_T=(zeta_T**2+(sigma_TT**2)*rho_T*N2_T+(sigma_TAT**2)*rho_AT*N2_AT)/(uT**2)
        N0_var_AT=(zeta_AT**2+(sigma_ATAT**2)*rho_AT*N2_AT+(sigma_ATT**2)*rho_T*N2_T)/(uA**2)
        if N0_var_T<0 or N0_var_AT<0: return np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,it
        phi_Tn,N1_Tn,N2_Tn=truncated_moments(N0_mean_T,np.sqrt(N0_var_T))
        phi_ATn,N1_ATn,N2_ATn=truncated_moments(N0_mean_AT,np.sqrt(N0_var_AT))
        if phi_Tn<0 or phi_Tn>1 or phi_ATn<0 or phi_ATn>1:
            return np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan,it
        V_Tn=phi_Tn/uT; V_ATn=phi_ATn/uA
        delta=max(abs(phi_Tn-phi_T),abs(phi_ATn-phi_AT),
                  abs(N1_Tn-N1_T),abs(N1_ATn-N1_AT),
                  abs(N2_Tn-N2_T),abs(N2_ATn-N2_AT),
                  abs(V_Tn-V_T),abs(V_ATn-V_AT))
        phi_T=alpha*phi_Tn+(1-alpha)*phi_T
        phi_AT=alpha*phi_ATn+(1-alpha)*phi_AT
        N1_T=alpha*N1_Tn+(1-alpha)*N1_T
        N1_AT=alpha*N1_ATn+(1-alpha)*N1_AT
        N2_T=alpha*N2_Tn+(1-alpha)*N2_T
        N2_AT=alpha*N2_ATn+(1-alpha)*N2_AT
        V_T=alpha*V_Tn+(1-alpha)*V_T
        V_AT=alpha*V_ATn+(1-alpha)*V_AT
        if delta<tol: return phi_T,phi_AT,N1_T,N1_AT,N2_T,N2_AT,V_T,V_AT,it+1
    return phi_T,phi_AT,N1_T,N1_AT,N2_T,N2_AT,V_T,V_AT,max_iter


# ================================================================
# Function to save each panel individually
# ================================================================
def save_individual_panels(phi_T_map,phi_AT_map,N1T_map,N1AT_map,conv_map,
                           p1_vals,p2_vals,p1_label,p2_label,
                           title_prefix,base_filename):
    os.makedirs("plots",exist_ok=True)
    from matplotlib.patches import Patch
    panels = [
        (phi_T_map,  r"$\phi^{T}$ (Tumor)",             "A", "viridis", (0, 1)),
        (phi_AT_map, r"$\phi^{AT}$ (Anti-tumor)",       "B", "viridis", (0, 1)),
        (N1T_map,    r"$\langle N^{T}\rangle$ (Tumor)",       "C", "plasma", (0, 1.2)),
        (N1AT_map,   r"$\langle N^{AT}\rangle$ (Anti-tumor)", "D", "plasma", (0, 1.2)),
    ]

    for map_data,title,label,cmap,(vmin,vmax) in panels:
        fig,ax=plt.subplots(figsize=(5,4))
        data=np.copy(map_data)
        if "N" in title: data=np.clip(data,0,1.2)

        im=ax.imshow(np.ma.masked_invalid(data.T),origin="lower",aspect="auto",
                     extent=[p1_vals[0],p1_vals[-1],p2_vals[0],p2_vals[-1]],
                     cmap=cmap,vmin=vmin,vmax=vmax)
        ax.set_xlabel(p1_label)
        ax.set_ylabel(p2_label)
        #ax.set_title(title,fontsize=12)
        cbar=plt.colorbar(im, pad =0.03, ax=ax)
        if "N" in title:
            ticks=np.linspace(0,1.2,7)
            cbar.set_ticks(ticks)
            tick_labels=[f"{t:.1f}" if t<1.2 else "≥1.2" for t in ticks]
            cbar.set_ticklabels(tick_labels)
            cbar.ax.set_ylabel("Mean ⟨N⟩",rotation=270,labelpad=15)

        # === Red overlay for non-converged regions ===
        mask=~conv_map.T
        ax.imshow(mask,origin="lower",aspect="auto",
                  extent=[p1_vals[0],p1_vals[-1],p2_vals[0],p2_vals[-1]],
                  cmap=mcolors.ListedColormap(['none',(0.7,0,0,1)]),
                  interpolation='nearest')

        # === Add small legend to indicate red meaning ===
        legend_elements=[Patch(facecolor=(0.7,0,0,1),edgecolor='none',
                               label="Red = Exponential growth / GLV breakdown")]
        ax.legend(handles=legend_elements,loc="upper left",
                  fontsize=8,frameon=True,framealpha=0.8,
                  facecolor="white",edgecolor="none")

        # === Save outputs ===
        out_png=f"plots/{base_filename}_panel_{label}.png"
        out_pdf=f"plots/{base_filename}_panel_{label}.pdf"
        plt.tight_layout()
        plt.savefig(out_png,dpi=400)
        plt.savefig(out_pdf)
        plt.close(fig)
        print(f"Saved panel {label}: {out_png}")

# ================================================================
# Mapping helper
# ================================================================
def compute_phase_map(param_vals1,param_vals2,fixed,param1_name,param2_name,
                      base_tol=1e-2,alpha=0.6,max_iter=1000):
    n1,n2=len(param_vals1),len(param_vals2)
    phi_T=np.full((n1,n2),np.nan)
    phi_AT=np.full_like(phi_T,np.nan)
    N1T=np.full_like(phi_T,np.nan)
    N1AT=np.full_like(phi_T,np.nan)
    conv=np.zeros_like(phi_T,dtype=bool)
    for i,v1 in enumerate(param_vals1):
        for j,v2 in enumerate(param_vals2):
            p=fixed.copy()
            p[param1_name]=v1; p[param2_name]=v2
            res=solve_two_teams_full(
                p['mu_TT'],p['mu_TAT'],p['mu_ATT'],p['mu_ATAT'],
                p['sigma_TT'],p['sigma_TAT'],p['sigma_ATT'],p['sigma_ATAT'],
                p['gamma_TT'],p['gamma_TAT'],p['gamma_ATT'],p['gamma_ATAT'],
                p['zeta_T'],p['zeta_AT'],p['K_T'],p['K_AT'],
                p['rho_T'],p['rho_AT'],tol=base_tol,max_iter=max_iter,alpha=alpha)
            a,b,c,d,*_,it=res
            if not np.isnan(a):
                phi_T[i,j],phi_AT[i,j]=a,b
                N1T[i,j],N1AT[i,j]=c,d
                if it<max_iter: conv[i,j]=True
    return phi_T,phi_AT,N1T,N1AT,conv


# ================================================================
# Full sweeps with panel saving
# ================================================================


# =========================================
# Plot: (phi_T - phi_AT) vs sigma_all
# =========================================
# =========================================
# Plot: (phi_T - phi_AT) vs sigma_all for multiple (mu_TT, mu_ATAT)
# =========================================


# =========================================
# Plot: φ^T and φ^AT vs σ_all for multiple (μ_TT, μ_ATAT)
# =========================================

# =========================================
# Plot: ⟨N_T⟩ and ⟨N_AT⟩ vs σ_all for multiple (μ_TT, μ_ATAT)
# =========================================


# ============================================================
# Heatmap: phi_T and phi_AT vs (μ_team, sigma_all)
# ============================================================
# ============================================================
# Heatmap: phi_T and phi_AT vs (σ_all, μ_team) -- AXES SWITCHED
# ============================================================
if __name__ == "__main__":
    os.makedirs("plots", exist_ok=True)

    # New axes ordering:
    sigma_vals   = np.linspace(0.0, 2.0, 150)   # Y-axis
    mu_team_vals = np.linspace(-1.0, 2.0, 120)  # X-axis

    phiT_map  = np.full((len(sigma_vals), len(mu_team_vals)), np.nan)
    phiAT_map = np.full_like(phiT_map, np.nan)
    conv_map  = np.zeros_like(phiT_map, dtype=bool)

    fixed = {
        "gamma_TT": 0.0, "gamma_TAT": 0.0, "gamma_ATT": 0.0, "gamma_ATAT": 0.0,
        "zeta_T": 0.0, "zeta_AT": 0.0,
        "K_T": 1.0, "K_AT": 1.0,
        "rho_T": 0.5, "rho_AT": 0.5,
    }

    for i, sigma_all in enumerate(sigma_vals):         # now vertical axis
        for j, mu_team in enumerate(mu_team_vals):     # now horizontal axis

            mu_TT = mu_ATAT = mu_team
            mu_TAT = mu_ATT = -mu_team

            sigma_TT = sigma_TAT = sigma_ATT = sigma_ATAT = sigma_all

            phi_T, phi_AT, *_ , it = solve_two_teams_full(
                mu_TT, mu_TAT, mu_ATT, mu_ATAT,
                sigma_TT, sigma_TAT, sigma_ATT, sigma_ATAT,
                fixed["gamma_TT"], fixed["gamma_TAT"],
                fixed["gamma_ATT"], fixed["gamma_ATAT"],
                fixed["zeta_T"], fixed["zeta_AT"],
                fixed["K_T"], fixed["K_AT"],
                fixed["rho_T"], fixed["rho_AT"],
                tol=1e-2, max_iter=800, alpha=0.2
            )

            phiT_map[i, j]  = phi_T
            phiAT_map[i, j] = phi_AT
            if it < 800:
                conv_map[i, j] = True

    # ============================================================
    # Plotting (axes swapped)
    def plot_heatmap(data, title, filename):
        plt.figure(figsize=(6,5))

        im = plt.imshow(
            np.ma.masked_invalid(data),
            origin="lower",
            aspect="auto",
            extent=[mu_team_vals[0], mu_team_vals[-1],
                    sigma_vals[0], sigma_vals[-1]],
            cmap="viridis",
            vmin=0, vmax=1
        )

        plt.colorbar(im, label=r" Survival fraction $\phi^T$")
        plt.xlabel(r"$\mu_{\mathrm{team}}$")
        plt.ylabel(r"$\sigma^{\mathrm{all}}$")

        # --- Bold title (math + text)
        #plt.title(title, fontsize=14, fontweight="bold")

        mask = ~conv_map
        plt.imshow(
            mask,
            origin="lower",
            aspect="auto",
            extent=[mu_team_vals[0], mu_team_vals[-1],
                    sigma_vals[0], sigma_vals[-1]],
            cmap=mcolors.ListedColormap(['none', (0.7,0,0,1)]),
            interpolation="nearest"
        )

        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=(0.7,0,0,1), edgecolor='none',
                  label="Red = Exponential growth / GLV breakdown")
        ]
        plt.legend(handles=legend_elements, loc="upper left",
                   fontsize=9, frameon=True, framealpha=0.85,
                   facecolor="white", edgecolor="none")

        plt.tight_layout()
        plt.savefig(f"plots/{filename}.png", dpi=350)
        plt.savefig(f"plots/{filename}.pdf")
        plt.show()
        plt.close()

        print(f"Saved heatmap: plots/{filename}.png")

    plot_heatmap(phiT_map,
                 r"$\phi^{T}$ (Tumor team)",
                 "heatmap_phiT_swapped")

    plot_heatmap(phiAT_map,
                 r"$\phi^{AT}$ (Anti-tumor team)",
                 "heatmap_phiAT_swapped")

