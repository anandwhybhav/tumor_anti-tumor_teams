# === Panel C: Phase boundaries (φ_T, φ_AT) ===
import numpy as np, matplotlib.pyplot as plt, matplotlib.colors as mcolors, os
from scipy.ndimage import zoom, gaussian_filter
from matplotlib.lines import Line2D

# --- Numerical core (same as your base solver) ---
def erf_approx(x):
    sign = 1 if x >= 0 else -1
    x = abs(x)
    a1,a2,a3,a4,a5,p = 0.254829592,-0.284496736,1.421413741,-1.453152027,1.061405429,0.3275911
    t = 1/(1+p*x)
    y = 1-(((((a5*t+a4)*t+a3)*t+a2)*t+a1)*t*np.exp(-x*x))
    return sign*y
def truncated_moments(m,s):
    if s<=1e-14: return (1.,m,m**2) if m>0 else (0.,0.,0.)
    a=-m/s; phi=0.5*(1+erf_approx(-a/np.sqrt(2)))
    if phi<1e-14: return 0,0,0
    lam=np.exp(-0.5*a*a)/(np.sqrt(2*np.pi)*phi)
    return phi,m+s*lam,m*m+s*s+s*m*lam
def solve_two_teams_full(mu_TT,mu_TAT,mu_ATT,mu_ATAT,
                         sigma_TT,sigma_TAT,sigma_ATT,sigma_ATAT,
                         gamma_TT,gamma_TAT,gamma_ATT,gamma_ATAT,
                         zeta_T,zeta_AT,K_T,K_AT,rho_T,rho_AT,
                         tol=1e-2,max_iter=1000,alpha=0.6):
    phi_T=phi_AT=N1_T=N1_AT=N2_T=N2_AT=V_T=V_AT=1.0
    for _ in range(max_iter):
        uT=1+(rho_T*V_T*(gamma_TT*sigma_TT**2)+rho_AT*V_AT*(gamma_TAT*sigma_TAT*sigma_ATT))
        uA=1+(rho_AT*V_AT*(gamma_ATAT*sigma_ATAT**2)+rho_T*V_T*(gamma_ATT*sigma_ATT*sigma_TAT))
        if uT<=1e-12 or uA<=1e-12: return [np.nan]*9
        muT=mu_TT*rho_T*N1_T+mu_TAT*rho_AT*N1_AT; muA=mu_ATAT*rho_AT*N1_AT+mu_ATT*rho_T*N1_T
        mT=(K_T+muT)/uT; mA=(K_AT+muA)/uA
        vT=(zeta_T**2+sigma_TT**2*rho_T*N2_T+sigma_TAT**2*rho_AT*N2_AT)/uT**2
        vA=(zeta_AT**2+sigma_ATAT**2*rho_AT*N2_AT+sigma_ATT**2*rho_T*N2_T)/uA**2
        if vT<0 or vA<0: return [np.nan]*9
        pT,nT2,nT3=truncated_moments(mT,np.sqrt(vT)); pA,nA2,nA3=truncated_moments(mA,np.sqrt(vA))
        if not(0<=pT<=1 and 0<=pA<=1): return [np.nan]*9
        vTn,vAn=pT/uT,pA/uA
        d=max(abs(pT-phi_T),abs(pA-phi_AT),abs(nT2-N1_T),abs(nA2-N1_AT))
        phi_T=alpha*pT+(1-alpha)*phi_T; phi_AT=alpha*pA+(1-alpha)*phi_AT
        N1_T=alpha*nT2+(1-alpha)*N1_T; N1_AT=alpha*nA2+(1-alpha)*N1_AT
        N2_T,N2_AT,V_T,V_AT=1,1,alpha*vTn+(1-alpha)*V_T,alpha*vAn+(1-alpha)*V_AT
        if d<tol: return phi_T,phi_AT,N1_T,N1_AT,N2_T,N2_AT,V_T,V_AT,_
    return phi_T,phi_AT,N1_T,N1_AT,N2_T,N2_AT,V_T,V_AT,max_iter
def compute_phase_map(xv,yv,fixed,p1,p2):
    n1,n2=len(xv),len(yv)
    φT,φA,conv=np.full((n1,n2),np.nan),np.full((n1,n2),np.nan),np.zeros((n1,n2),bool)
    for i,x in enumerate(xv):
        for j,y in enumerate(yv):
            p=fixed.copy(); p[p1]=x; p[p2]=y
            φt,φa,*_,it=solve_two_teams_full(
                p['mu_TT'],p['mu_TAT'],p['mu_ATT'],p['mu_ATAT'],
                p['sigma_TT'],p['sigma_TAT'],p['sigma_ATT'],p['sigma_ATAT'],
                p['gamma_TT'],p['gamma_TAT'],p['gamma_ATT'],p['gamma_ATAT'],
                p['zeta_T'],p['zeta_AT'],p['K_T'],p['K_AT'],p['rho_T'],p['rho_AT'])
            if not np.isnan(φt): φT[i,j],φA[i,j],conv[i,j]=φt,φa,it<1000
    return φT,φA,conv

def plot_phase_boundaries(φT, φA, conv, xv, yv, p1lab, p2lab, title, savepath):
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=500)
    up = 2.5
    φTs = gaussian_filter(zoom(φT, up, order=1), 1)
    φAs = gaussian_filter(zoom(φA, up, order=1), 1)
    convs = zoom(conv.astype(float), up, order=0)

    X, Y = np.meshgrid(
        np.linspace(xv[0], xv[-1], φTs.shape[0]),
        np.linspace(yv[0], yv[-1], φTs.shape[1]),
        indexing="ij"
    )

    lw = 0.6
    # --- Contours for φ_T and φ_AT ---
    ax.contour(X, Y, φTs, levels=[0.01], colors="black", lw=lw)
    ax.contour(X, Y, φTs, levels=[0.99], colors="green", lw=lw)
    ax.contour(X, Y, φAs, levels=[0.01], colors="blue", lw=lw)
    ax.contour(X, Y, φAs, levels=[0.99], colors="orange", lw=lw)

    # --- Red dotted contour (manual enforcement) ---
    cset = ax.contour(X, Y, 1 - convs, levels=[0.01], colors="red", lw=lw)
    for c in cset.collections:
        c.set_linestyle("dotted")

    # === REGION CLASSIFICATION & LABELS ===
    region = np.zeros_like(φTs)
    region[(φTs > 0.9) & (φAs > 0.9)] = 1   # Coexistence
    region[(φTs > 0.9) & (φAs < 0.1)] = 2   # Tumor-dominant
    region[(φTs < 0.1) & (φAs > 0.9)] = 3   # Anti-tumor-dominant
    region[(φTs < 0.1) & (φAs < 0.1)] = 4   # Extinction

    region_labels = {
        1: ("Coexistence", "gray"),
        2: ("Tumor-dominant", "green"),
        3: ("Anti-tumor-dominant", "blue"),
        4: ("Extinction", "black"),
    }

    for label_id, (text, color) in region_labels.items():
        mask = region == label_id
        if np.any(mask):
            yc, xc = np.mean(np.argwhere(mask), axis=0)
            ax.text(
                X[int(yc), int(xc)],
                Y[int(yc), int(xc)],
                text,
                color=color,
                fontsize=8,
                weight="bold",
                ha="center",
                va="center",
                alpha=0.85,
            )

    # === Axes and titles ===
    ax.set_title(f"{title}: Phase Boundaries", fontsize=11, weight="bold")
    ax.set_xlabel(p1lab)
    ax.set_ylabel(p2lab)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=9)

    # === Legend (inside plot, semi-transparent) ===
    from matplotlib.lines import Line2D
    legend = [
        Line2D([0], [0], color="black", lw=lw, label="φ_T ≈ 0"),
        Line2D([0], [0], color="green", lw=lw, label="φ_T ≈ 1"),
        Line2D([0], [0], color="blue", lw=lw, label="φ_AT ≈ 0"),
        Line2D([0], [0], color="orange", lw=lw, label="φ_AT ≈ 1"),
        Line2D([0], [0], color="red", lw=lw, ls=":", label="Non-converged"),
    ]
    leg = ax.legend(
        handles=legend,
        loc="upper right",  # inside the plot
        fontsize=8,
        frameon=True,
        ncol=1,
        handlelength=2.5
    )
    leg.get_frame().set_alpha(0.6)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("none")

    plt.tight_layout()
    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    plt.savefig(savepath + ".png", dpi=500, bbox_inches="tight")
    plt.savefig(savepath + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved {savepath}.(png/pdf)")


if __name__=="__main__":
    fixed={'mu_TT':1,'mu_TAT':-1,'mu_ATT':-1,'mu_ATAT':1,
           'sigma_TT':0.2,'sigma_TAT':0.2,'sigma_ATT':0.2,'sigma_ATAT':0.2,
           'gamma_TT':0,'gamma_TAT':0,'gamma_ATT':0,'gamma_ATAT':0,
           'zeta_T':0,'zeta_AT':0,'K_T':1,'K_AT':1,'rho_T':0.5,'rho_AT':0.5}
    xv=np.linspace(-2,2,150); yv=np.linspace(-2,2,150)
    print("Computing φ map…"); φT,φA,conv=compute_phase_map(xv,yv,fixed,"mu_TT","mu_ATAT")
    plot_phase_boundaries(
        φT, φA, conv, xv, yv,
        r"$\mu^{T\!-\!T}$",          # x-axis label
        r"$\mu^{AT\!-\!AT}$",        # y-axis label
        "Tumor vs Anti-tumor",
        "plots/figure1/panel_C"
    )
