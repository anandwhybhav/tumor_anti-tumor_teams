import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ==========================================================
# Define species and adjacency matrix
# ==========================================================
species = ["M1", "Th1", "CTC", "NK", "Mature DC",
           "Treg", "Th2", "M2", "MDSC", "Tumor"]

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

def influence_matrix(adj):
    inf= np.array(adj.copy())
    almax=np.array(adj.copy())
    almax[almax!=0]=1
    
    for i in range(2,11):
        infl=np.linalg.matrix_power(adj,i).astype(float)
        alamxp=np.linalg.matrix_power(almax,i).astype(float)
        inf = inf + np.divide(infl, alamxp, out= np.zeros_like(infl), where = alamxp!=0)
    inf=inf/10
    cinf=inf.copy()
    return(cinf)

# ==========================================================
# Plot adjacency matrix (tidy colorbar placement)
# ==========================================================
fig, ax = plt.subplots(figsize=(7,6))

sns.heatmap(pd.DataFrame(A_sign, index=species, columns=species),
            cmap="bwr", center=0, linewidths=0.4, linecolor="gray",
            cbar_kws={'label': 'Interaction sign'}, square=True, ax=ax)

# Title and labels
ax.set_title("Immune–Tumor Interaction Matrix", fontsize=13)
ax.set_xlabel("Source")
ax.set_ylabel("Target")
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

# --- Clean up colorbar
colorbar = ax.collections[0].colorbar
colorbar.set_ticks([-1, 1])
colorbar.set_ticklabels(["−1 (Inhibition)", "+1 (Activation)"])
colorbar.ax.tick_params(size=0)  # hide tick marks

# --- Adjust layout so colorbar doesn't overlap
plt.subplots_adjust(left=0.18, right=0.88, top=0.92, bottom=0.15)
plt.savefig("plots/adj_plot.png")
plt.show()


Cinf = influence_matrix(A_sign)

# ==========================================================
# Plot influence matrix (same style as adjacency matrix)
# ==========================================================
fig, ax = plt.subplots(figsize=(7,6))

sns.heatmap(pd.DataFrame(Cinf, index=species, columns=species),
            cmap="bwr", center=0, linewidths=0.4, linecolor="gray",
            cbar_kws={'label': 'Influence score'}, square=True, ax=ax)

# Titles and labels
ax.set_title("Immune–Tumor Influence Matrix", fontsize=13)
ax.set_xlabel("Source")
ax.set_ylabel("Target")
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

# --- Clean up colorbar: symmetric ticks
colorbar = ax.collections[0].colorbar
vmax = np.max(np.abs(Cinf))
colorbar.set_ticks([-vmax, 0, vmax])
colorbar.set_ticklabels([f"{-vmax:.2f}", "0", f"{vmax:.2f}"])
colorbar.ax.tick_params(size=0)

# --- Adjust layout so colorbar doesn't overlap
plt.subplots_adjust(left=0.18, right=0.88, top=0.92, bottom=0.15)

plt.savefig("plots/influence_matrix.png")
plt.show()