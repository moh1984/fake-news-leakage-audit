import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"

# ---------------- Figure 3: architecture ----------------
fig, ax = plt.subplots(figsize=(13.0, 6.08))  # ratio ~2.14
ax.set_xlim(0, 130); ax.set_ylim(0, 60.8); ax.axis("off")

C_IN   = "#E8EAED"
C_EMB  = "#CFE3F7"
C_CNN  = "#9EC9EE"
C_CAT  = "#F7D6D0"
C_LSTM = "#7FB3E0"
C_ATT  = "#FBE9A8"
C_CTX  = "#BFE3C6"
C_CLS  = "#D6C2E8"
EDGE   = "#2F3A45"

def box(x, y, w, h, label, shape, color, fs=9.5):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2",
                       linewidth=1.2, edgecolor=EDGE, facecolor=color, zorder=2)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2 + (1.9 if shape else 0), label, ha="center", va="center",
            fontsize=fs, fontweight="bold", color="#1A2430", zorder=3)
    if shape:
        ax.text(x + w/2, y + h/2 - 2.6, shape, ha="center", va="center",
                fontsize=8.2, style="italic", color="#3C4A58", zorder=3)

def arrow(x1, y1, x2, y2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                 arrowstyle="-|>", mutation_scale=11, linewidth=1.15,
                 color=EDGE, connectionstyle=f"arc3,rad={rad}", zorder=1))

def stage(x, w, text):
    ax.text(x + w/2, 3.0, text, ha="center", va="center", fontsize=9.2,
            fontweight="bold", style="italic", color="#1F6FB2")

# stage bands
for x0, w0 in [(1.5, 17), (20.5, 20), (43.5, 15), (61, 18), (82, 18), (103, 25)]:
    ax.add_patch(FancyBboxPatch((x0, 6.5), w0, 47, boxstyle="round,pad=0,rounding_size=1.0",
                 linewidth=0.8, edgecolor="#C7D0D8", facecolor="#FAFBFC", zorder=0))

# 1 input / embedding
box(2.5, 38, 15, 9, "Input Text", "256 tokens (int IDs)", C_IN)
box(2.5, 22, 15, 9, "Embedding", "GloVe 840B, 256x300", C_EMB)
arrow(10, 38, 10, 31.2)
stage(1.5, 17, "Input")

# 2 CNN branches
box(21.5, 42, 18, 8.4, "Conv1D  k=3, 128", "same pad -> 256x128", C_CNN)
box(21.5, 26.5, 18, 8.4, "Conv1D  k=4, 128", "same pad -> 256x128", C_CNN)
box(21.5, 11, 18, 8.4, "Conv1D  k=5, 128", "same pad -> 256x128", C_CNN)
for yy in (46.2, 30.7, 15.2):
    arrow(17.5, 26.5, 21.3, yy, rad=0.06)
stage(20.5, 20, "Multi-scale CNN")

# 3 concat
box(44.5, 22, 13, 12, "Concatenate", "(time axis kept)\n256 x 384", C_CAT)
for yy in (46.2, 30.7, 15.2):
    arrow(39.7, yy, 44.3, 28.2, rad=-0.06)
stage(43.5, 15, "Fusion")

# 4 BiLSTM
box(62, 22, 16, 12, "BiLSTM", "128 x 2 units\n256 x 256  (h_i)", C_LSTM)
arrow(57.7, 28, 61.8, 28)
stage(61, 18, "Sequential\ncontext")

# 5 attention
box(83, 30, 16, 11, "Additive attention", "e=W_a tanh(W_u h+b_u)\nalpha = softmax(e)", C_ATT)
box(83, 13, 16, 9.5, "Context vector", "c = sum(alpha_i h_i)\n1 x 256", C_CTX)
arrow(78.2, 30, 82.8, 35.5, rad=-0.08)
arrow(78.2, 26, 82.8, 18.5, rad=0.08)
arrow(91, 30, 91, 22.7)
stage(82, 18, "Attention")

# 6 classifier
box(104.5, 38, 22, 8.4, "Dense 128 + ReLU", "1 x 128", C_CLS)
box(104.5, 25.5, 22, 8.4, "Dropout p = 0.5", "1 x 128", C_CLS)
box(104.5, 13, 22, 8.4, "Dense 1 + Sigmoid", "P(fake) in [0, 1]", C_CLS)
arrow(99.2, 18, 104.3, 41.5, rad=-0.12)
arrow(115.5, 38, 115.5, 34.1)
arrow(115.5, 25.5, 115.5, 21.6)
stage(103, 25, "Classifier")

ax.text(65, 56.3, "output shapes for a 256-token input; 19,085,570 parameters in total, of which 1,085,570 are trainable",
        ha="center", va="center", fontsize=9.0, style="italic", color="#4A5866")

plt.tight_layout(pad=0.3)
plt.savefig(FIG / "fig3_new.png", dpi=190, facecolor="white")
plt.close()

# ---------------- Figure 7: corrected confusion matrix ----------------
TN, FP, FN, TP = 6314, 549, 543, 6510
N = TN + FP + FN + TP
cm = np.array([[TN, FP], [FN, TP]])

fig, ax = plt.subplots(figsize=(6.4, 5.05))  # ratio ~1.27
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
labels = [["True negative", "False positive"], ["False negative", "True positive"]]
for i in range(2):
    for j in range(2):
        v = cm[i, j]
        col = "white" if v > cm.max() * 0.55 else "#12212F"
        ax.text(j, i - 0.10, f"{v:,}", ha="center", va="center",
                fontsize=17, fontweight="bold", color=col)
        ax.text(j, i + 0.10, f"({v / N * 100:.1f}%)", ha="center", va="center",
                fontsize=12.5, fontweight="bold", color=col)
        ax.text(j, i + 0.27, labels[i][j], ha="center", va="center",
                fontsize=9.5, color=col)

ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["Predicted real", "Predicted fake"], fontsize=11)
ax.set_yticklabels(["Actual real", "Actual fake"], fontsize=11)
ax.set_title(f"Confusion matrix \u2014 hybrid CNN\u2013BiLSTM\ncombined test set, N = {N:,}",
             fontsize=12.5, fontweight="bold", pad=11)
cbar = plt.colorbar(im, fraction=0.046, pad=0.03)
cbar.ax.tick_params(labelsize=9)
acc = (TN + TP) / N * 100
ax.set_xlabel(f"accuracy {acc:.1f}%   |   recall {TP/(TP+FN)*100:.1f}%   |   "
              f"specificity {TN/(TN+FP)*100:.1f}%", fontsize=9.5, labelpad=9)
plt.tight_layout(pad=0.4)
plt.savefig(FIG / "fig7_new.png", dpi=190, facecolor="white")
plt.close()
print("done", acc)
