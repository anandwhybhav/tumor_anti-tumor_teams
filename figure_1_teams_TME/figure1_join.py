import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.offsetbox import AnchoredText
import matplotlib.image as mpimg
import os

# === Paths to individual panel images ===
panel_dir = "plots/"
panels = {
    "A": os.path.join(panel_dir, "abrameri_1.png"),
    "B": os.path.join(panel_dir, "adj_plot.png"),
    "C": os.path.join(panel_dir, "influence_matrix.png"),
}

# === Layout: 2 rows × 2 columns, C spans entire bottom row ===
fig = plt.figure(figsize=(9, 7), dpi=500)
gs = gridspec.GridSpec(
    2, 2, figure=fig,
    height_ratios=[1, 1.0],   # bottom panel slightly larger
    wspace=0.05, hspace=0.12
)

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

    # Add panel label
    at = AnchoredText(label, prop=dict(size=16, weight="bold"),
                      frameon=False, loc="upper left",
                      bbox_to_anchor=(-0.08, 1.05),
                      bbox_transform=ax.transAxes, borderpad=0)
    ax.add_artist(at)

# === Build figure ===
# Top row: A, B
axA = fig.add_subplot(gs[0, 0])
add_panel(axA, panels["A"], "A")

axB = fig.add_subplot(gs[0, 1])
add_panel(axB, panels["B"], "B")

# Bottom row: C spanning both columns
axC = fig.add_subplot(gs[1, :])
add_panel(axC, panels["C"], "C")

# === Save combined figure ===
os.makedirs(panel_dir, exist_ok=True)
outfile_png = os.path.join(panel_dir, "figure1_combined.png")
outfile_pdf = os.path.join(panel_dir, "figure1_combined.pdf")

plt.savefig(outfile_png, dpi=500, bbox_inches="tight")
plt.savefig(outfile_pdf, bbox_inches="tight")
plt.close(fig)

print(f"✅ Saved combined figure:\n  {outfile_png}\n  {outfile_pdf}")
