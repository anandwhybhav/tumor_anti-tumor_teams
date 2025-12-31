import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# === Define species ===
species = ["M1", "Th1", "CTC", "NK", "Mature DC", "Treg", "Th2", "M2", "MDSC", "Tumor"]

# === Adjacency matrix (+1 = activation, -1 = inhibition, 0 = none) ===
A = np.array([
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

adj = pd.DataFrame(A, index=species, columns=species)

# === Plot heatmap ===
plt.figure(figsize=(7, 6))
sns.heatmap(
    adj, cmap="bwr", center=0, linewidths=0.5, linecolor='gray',
    cbar_kws={'label': 'Interaction type'},
    square=True, annot=False
)

plt.title("Immune–Tumor Interaction Adjacency Matrix", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Target", fontsize=11)
plt.ylabel("Source", fontsize=11)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)



# Save high-res for manuscript
plt.tight_layout()
plt.savefig("plots/immune_tumor_adj_matrix.png", dpi=600, bbox_inches="tight")
plt.show()
