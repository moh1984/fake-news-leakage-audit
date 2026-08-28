import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
EDGE = "#2F3A45"
C_IN, C_EMB, C_CNN, C_POOL = "#E8EAED", "#CFE3F7", "#9EC9EE", "#CDE8D4"
C_CAT, C_DROP, C_OUT = "#F7D6D0", "#FBE9A8", "#D6C2E8"
C_LSTM, C_DENSE = "#7FB3E0", "#BFE3C6"


def box(ax, x, y, w, h, label, sub=None, color="#EEE", fs=10, subfs=8.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                lw=1.2, edgecolor=EDGE, facecolor=color, zorder=2))
    ax.text(x + w / 2, y + h / 2 + (1.7 if sub else 0), label, ha="center", va="center",
            fontsize=fs, fontweight="bold", color="#1A2430", zorder=3)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 2.3, sub, ha="center", va="center",
                fontsize=subfs, style="italic", color="#3C4A58", zorder=3)


def arrow(ax, x1, y1, x2, y2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                 lw=1.15, color=EDGE, connectionstyle=f"arc3,rad={rad}",
                                 zorder=1))


# ---------------- Figure 1: CNN baseline (ratio 2.42) ----------------
fig, ax = plt.subplots(figsize=(12.0, 5.60))
ax.set_xlim(0, 120); ax.set_ylim(0, 56.0); ax.axis("off")
box(ax, 2, 17, 15, 10, "Input text", "256 tokens", C_IN)
box(ax, 20, 17, 13, 10, "Embedding", "GloVe 300-d\n256 x 300", C_EMB, subfs=7.8)
ys = [33, 17, 1]
for k, y in zip((3, 4, 5), ys):
    box(ax, 38, y, 17, 11, f"Conv1D  k={k}", "128 filters, ReLU\n256 x 128", C_CNN, subfs=7.8)
    box(ax, 59, y, 15, 11, "Global", "max-pool\n128", C_POOL, subfs=7.8)
    arrow(ax, 33, 22, 37.8, y + 5.5, rad=0.05 if y > 22 else -0.05)
    arrow(ax, 55, y + 5.5, 58.8, y + 5.5)
    arrow(ax, 74, y + 5.5, 78.8, 22, rad=-0.05 if y > 22 else 0.05)
box(ax, 79, 17, 13, 10, "Concatenate", "384", C_CAT)
box(ax, 95, 17, 10, 10, "Dropout", "p = 0.5", C_DROP)
box(ax, 108, 17, 10, 10, "Dense", "128, ReLU\nsigmoid", C_OUT, subfs=7.8)
arrow(ax, 17, 22, 19.8, 22); arrow(ax, 92, 22, 94.8, 22); arrow(ax, 105, 22, 107.8, 22)
ax.text(60, 52.8, "Multi-scale convolutional baseline", ha="center", fontsize=12,
        fontweight="bold", color="#14202B")
ax.text(60, 49.4, "output shapes for a 256-token input; 510,593 trainable parameters",
        ha="center", fontsize=8.6, style="italic", color="#4A5866")
plt.tight_layout(pad=0.3); plt.savefig(FIG / "g_cnn.png", dpi=190, facecolor="white"); plt.close()

# ---------------- Figure 2: BiLSTM baseline (ratio 3.86) ----------------
fig, ax = plt.subplots(figsize=(12.0, 3.11))
ax.set_xlim(0, 120); ax.set_ylim(0, 31.1); ax.axis("off")
box(ax, 2, 8, 15, 11, "Input text", "256 tokens", C_IN)
box(ax, 20, 8, 15, 11, "Embedding", "GloVe 300-d\n256 x 300", C_EMB, subfs=7.8)
box(ax, 38, 8, 20, 11, "Bidirectional LSTM", "128 units per direction\nfinal state, 256",
    C_LSTM, fs=9.5, subfs=7.6)
box(ax, 61, 8, 14, 11, "Dropout", "p = 0.3", C_DROP)
box(ax, 78, 8, 14, 11, "Dense", "64, ReLU", C_DENSE)
box(ax, 95, 8, 15, 11, "Output", "1, sigmoid", C_OUT)
for x1, x2 in [(17, 19.8), (35, 37.8), (58, 60.8), (75, 77.8), (92, 94.8)]:
    arrow(ax, x1, 13.5, x2, 13.5)
ax.text(48, 24.5, "Forward \u2192", ha="center", fontsize=9, color="#1F6FB2", style="italic")
ax.text(48, 3.5, "\u2190 Backward", ha="center", fontsize=9, color="#C0504D", style="italic")
ax.text(60, 28.6, "Bidirectional recurrent baseline", ha="center", fontsize=12,
        fontweight="bold", color="#14202B")
plt.tight_layout(pad=0.3); plt.savefig(FIG / "g_bilstm.png", dpi=190, facecolor="white"); plt.close()

# ---------------- Figure 4: the evaluation protocol (ratio 3.05) ----------------
fig, ax = plt.subplots(figsize=(13.0, 4.26))
ax.set_xlim(0, 130); ax.set_ylim(0, 42.6); ax.axis("off")
C1, C2, C3, C4, C5 = "#CFE3F7", "#F7D6D0", "#FBE9A8", "#BFE3C6", "#D6C2E8"

stages = [
    (2, C1, "1  Collect", "WELFake, LIAR,\nFakeNewsNet, COVID-19", "96,626 documents"),
    (27, C2, "2  Audit and scrub", "5 publisher artifacts\nremoved before tokenising",
     "31,701 docs (32.8%)\nat 99.7% purity"),
    (52, C2, "3  Deduplicate", "exact duplicates on\nthe cleaned text",
     "9,133 removed\n87,408 remain"),
    (77, C3, "4  Assign groups", "Tier 1: outlet / speaker\nTier 2: MinHash cluster",
     "74,783 groups\nlargest 57 articles"),
    (102, C4, "5  Split by source", "70 / 15 / 15, stratified\nper dataset",
     "no group in two\npartitions (asserted)"),
]
for x, c, title, body, res in stages:
    box(ax, x, 16, 22, 17, "", None, c)
    ax.text(x + 11, 30.2, title, ha="center", fontsize=9.8, fontweight="bold", color="#14202B")
    ax.text(x + 11, 25.0, body, ha="center", fontsize=7.7, color="#2F3A45")
    ax.text(x + 11, 12.4, res, ha="center", fontsize=7.5, style="italic", color="#1F6FB2")
for x in (24, 49, 74, 99):
    arrow(ax, x, 24.5, x + 2.8, 24.5)

# second row runs right to left, continuing the serpentine from step 5
box(ax, 77, 1.5, 22, 8, "6  Train", "7 architectures x 3 seeds", C5, fs=9.5, subfs=7.5)
box(ax, 52, 1.5, 22, 8, "7  Export", "per-article predictions", C5, fs=9.5, subfs=7.5)
box(ax, 27, 1.5, 22, 8, "8  Analyse", "tables from predictions", C5, fs=9.5, subfs=7.5)
arrow(ax, 126, 16, 126, 5.5)
arrow(ax, 126, 5.5, 99.2, 5.5)
arrow(ax, 77, 5.5, 74.2, 5.5)
arrow(ax, 52, 5.5, 49.2, 5.5)
ax.text(60, 39.5, "Evaluation protocol", ha="center", fontsize=12.5, fontweight="bold",
        color="#14202B")
ax.text(60, 36.3, "steps 2, 3 and 5 each address a distinct leakage channel; the italic line "
                  "under each step is the corresponding check reported in Section 4",
        ha="center", fontsize=8.4, style="italic", color="#4A5866")
plt.tight_layout(pad=0.3); plt.savefig(FIG / "g_protocol.png", dpi=190, facecolor="white"); plt.close()
print("figures 1, 2, 4 regenerated")
