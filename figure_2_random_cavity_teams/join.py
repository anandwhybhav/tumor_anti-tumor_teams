import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.offsetbox import AnchoredText
import matplotlib.image as mpimg
import os

# === Paths to individual panel images ===
panel_dir = "plots/"
panels = {
    "A": os.path.join(panel_dir, "multiple_attract_random.png"),
    "B": os.path.join(panel_dir, "random_community_sig_02.png"),
    "C": os.path.join(panel_dir, "random_community.png"),
    "D": os.path.join(panel_dir, "heatmap_phiT_swapped.png"),
    "E": os.path.join(panel_dir, "panel_P_sigma_0.2.png"),
    "F": os.path.join(panel_dir, "panel_P_sigma_1.6.png"),
}

# === Layout: 3 columns × 2 rows ===
fig = plt.figure(figsize=(13, 8), dpi=500)
gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.05, hspace=0.05)

# === Helper to add each panel ===
def add_panel(ax, path, label):
    if not os.path.exists(path):
        ax.text(0.5, 0.5, f"Missing\n{label}", ha="center", va="center",
                color="red", fontsize=10)
        ax.axis("off")
        return
    img = mpimg.imread(path)
    ax.imshow(img)
    ax.axis("off")

    # Add the label outside upper-left corner
    at = AnchoredText(label, prop=dict(size=16, weight="bold"),
                      frameon=False, loc="upper left",
                      bbox_to_anchor=(-0.08, 1.05),
                      bbox_transform=ax.transAxes, borderpad=0)
    ax.add_artist(at)

# === Build figure ===
labels = ["A", "B", "C", "D", "E", "F"]
axes = []
for i in range(2):
    for j in range(3):
        ax = fig.add_subplot(gs[i, j])
        label = labels[i*3 + j]
        add_panel(ax, panels[label], label)
        axes.append(ax)

# === Optional caption ===
'''fig.text(0.5, 0.02,
         "Figure 1 | Combined phase diagrams and mean-field analyses of tumor–anti-tumor ecosystems.",
         ha="center", va="center", fontsize=11)
'''

# === Save combined figure ===
os.makedirs("plots/figure1", exist_ok=True)
outfile_png = os.path.join("plots/", "figure1_combined.png")
outfile_pdf = os.path.join("plots/", "figure1_combined.pdf")

plt.savefig(outfile_png, dpi=500, bbox_inches="tight")
plt.savefig(outfile_pdf, bbox_inches="tight")
plt.close(fig)

print(f"✅ Saved combined figure:\n  {outfile_png}\n  {outfile_pdf}")



