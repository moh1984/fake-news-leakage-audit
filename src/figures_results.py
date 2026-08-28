import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, glob
from pathlib import Path
from sklearn.metrics import confusion_matrix, accuracy_score

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
ROOT = Path(__file__).resolve().parents[1]
P = str(ROOT / "results" / "predictions") + "/"
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
ORDER = ["cnn_only", "bilstm_only", "bilstm_additive", "cnn_bilstm", "cnn_bilstm_dotprod",
         "cnn_unilstm_additive", "cnn_bilstm_additive"]
NICE = {"cnn_only": "CNN", "bilstm_only": "BiLSTM", "bilstm_additive": "BiLSTM\n+additive",
        "cnn_bilstm": "CNN+BiLSTM",
        "cnn_bilstm_dotprod": "CNN+BiLSTM\n+dot-prod", "cnn_unilstm_additive": "CNN+UniLSTM\n+additive",
        "cnn_bilstm_additive": "CNN+BiLSTM\n+additive"}
BLUE, ORANGE, GREEN, PURPLE, GREY = "#3B78B0", "#E8873A", "#4C9A63", "#8E6BAF", "#9AA5AE"

rows = []
for f in sorted(glob.glob(P + "*__v2.csv")):
    d = pd.read_csv(f); d["pred"] = (d.prob >= .5).astype(int); d["ok"] = d.pred == d.label
    per = {ds: g.ok.mean()*100 for ds, g in d.groupby("dataset")}
    tn, fp, fn, tp = confusion_matrix(d.label, d.pred, labels=[0,1]).ravel()
    rows.append(dict(model=d.model.iloc[0], seed=d.seed.iloc[0], acc=d.ok.mean()*100,
                     macro=np.mean(list(per.values())), rec=tp/(tp+fn)*100,
                     spec=tn/(tn+fp)*100, **per))
if not rows:
    raise SystemExit(f"no prediction files matching *__v2.csv in {P}\n"
                     "Run the notebook first, or check the repository layout.")
R = pd.DataFrame(rows)
M = R.groupby("model").mean(numeric_only=True)
S = R.groupby("model").std(ddof=1, numeric_only=True)

# ---------- Fig 5: corpus composition + leakage audit (5.51 x 2.05, ratio 2.69) ----------
fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.09))
comp = pd.DataFrame({"Real": [34522, 7121, 5507, 537], "Fake": [28805, 5630, 4872, 414]},
                    index=["WELFake", "LIAR", "COVID-19", "FakeNewsNet"])
x = np.arange(len(comp))
ax[0].bar(x-.2, comp.Real, .4, label="Real", color=GREEN, edgecolor="#33414E", lw=.6)
ax[0].bar(x+.2, comp.Fake, .4, label="Fake", color="#C0504D", edgecolor="#33414E", lw=.6)
for i, (r, f) in enumerate(zip(comp.Real, comp.Fake)):
    ax[0].text(i-.2, r+900, f"{r:,}", ha="center", fontsize=7)
    ax[0].text(i+.2, f+900, f"{f:,}", ha="center", fontsize=7)
ax[0].set_xticks(x); ax[0].set_xticklabels(comp.index, fontsize=8)
ax[0].set_ylabel("Articles"); ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title("(a) Corpus composition (N = 87,408)", fontsize=9, fontweight="bold")
ax[0].set_ylim(0, 40000)
for s in ("top", "right"): ax[0].spines[s].set_visible(False)

art = pd.DataFrame({"docs": [21282, 6115, 4056, 4010, 681],
                    "purity": [99.9, 100.0, 99.9, 99.8, 99.0]},
                   index=["(Reuters)\ndateline", "Featured\nimage via", "Getty\nImages",
                          "Twitter\nembed", "Photo\ncredit"])
y = np.arange(len(art))
b = ax[1].barh(y, art.docs, .6, color=ORANGE, edgecolor="#33414E", lw=.6)
for i, (n, p) in enumerate(zip(art.docs, art.purity)):
    ax[1].text(n+400, i, f"{n:,}  ({p:.1f}% pure)", va="center", fontsize=7.5)
ax[1].set_yticks(y); ax[1].set_yticklabels(art.index, fontsize=7.5)
ax[1].invert_yaxis(); ax[1].set_xlim(0, 30000)
ax[1].set_xlabel("Documents containing the artifact")
ax[1].set_title("(b) Publisher artifacts: 31,701 documents (32.8%)", fontsize=9, fontweight="bold")
for s in ("top", "right"): ax[1].spines[s].set_visible(False)
plt.tight_layout(pad=0.6); plt.savefig(FIG / "f_corpus.png", dpi=190, facecolor="white"); plt.close()

# ---------- Fig 6: architecture comparison with seed error bars (6.15 x 2.80, ratio 2.19) ----------
fig, ax = plt.subplots(figsize=(10.5, 4.79))
mets = [("acc", "Pooled accuracy", BLUE), ("macro", "Macro average", ORANGE)]
xs = np.arange(len(ORDER)); w = .34
for i, (k, lab, col) in enumerate(mets):
    ax.bar(xs + (i-.5)*w, [M.loc[m, k] for m in ORDER], w,
           yerr=[S.loc[m, k] for m in ORDER], capsize=3, label=lab,
           color=col, edgecolor="#33414E", lw=.6,
           error_kw=dict(lw=1, ecolor="#33414E"))
    for j, m in enumerate(ORDER):
        ax.text(j + (i-.5)*w, M.loc[m, k] + S.loc[m, k] + .5,
                f"{M.loc[m,k]:.2f}", ha="center", fontsize=7)
ax.set_xticks(xs); ax.set_xticklabels([NICE[m] for m in ORDER], fontsize=8)
ax.set_ylabel("Accuracy (%)"); ax.set_ylim(72, 93)
ax.legend(fontsize=8, frameon=False, loc="upper right", ncol=2)
ax.axhline(M["acc"].mean(), ls=":", lw=.8, color=GREY)
ax.set_title("Seven architectures, three seeds each; error bars are the seed standard deviation",
             fontsize=9, fontweight="bold")
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.6); plt.savefig(FIG / "f_models.png", dpi=190, facecolor="white"); plt.close()

# ---------- Fig 7: confusion matrix, best model (3.50 x 2.76, ratio 1.27) ----------
d = pd.read_csv(P + "cnn_only__s42__v2.csv")
cm = confusion_matrix(d.label, (d.prob >= .5).astype(int), labels=[0,1])
N = cm.sum()
fig, ax = plt.subplots(figsize=(5.6, 4.42))
im = ax.imshow(cm, cmap="Blues")
lbl = [["True negative", "False positive"], ["False negative", "True positive"]]
for i in range(2):
    for j in range(2):
        c = "white" if cm[i, j] > cm.max()*.55 else "#12212F"
        ax.text(j, i-.10, f"{cm[i,j]:,}", ha="center", fontsize=16, fontweight="bold", color=c)
        ax.text(j, i+.09, f"({cm[i,j]/N*100:.1f}%)", ha="center", fontsize=11, color=c)
        ax.text(j, i+.25, lbl[i][j], ha="center", fontsize=8.5, color=c)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Predicted real", "Predicted fake"], fontsize=9)
ax.set_yticklabels(["Actual real", "Actual fake"], fontsize=9)
acc = np.trace(cm)/N*100
ax.set_title(f"CNN baseline, seed 42 (N = {N:,})", fontsize=10, fontweight="bold", pad=9)
ax.set_xlabel(f"accuracy {acc:.2f}%   recall {cm[1,1]/cm[1].sum()*100:.2f}%   "
              f"specificity {cm[0,0]/cm[0].sum()*100:.2f}%", fontsize=8.5, labelpad=8)
plt.colorbar(im, fraction=.046, pad=.03)
plt.tight_layout(pad=0.5); plt.savefig(FIG / "f_cm.png", dpi=190, facecolor="white"); plt.close()

# ---------- Fig 8: per-dataset accuracy vs majority (5.47 x 2.58, ratio 2.12) ----------
fig, ax = plt.subplots(figsize=(10.4, 4.91))
DS = ["WELFake", "COVID-19", "FakeNewsNet", "LIAR"]
MAJ = {"WELFake": 54.51, "COVID-19": 53.05, "FakeNewsNet": 56.64, "LIAR": 55.86}
SHARE = {"WELFake": 72.5, "COVID-19": 11.9, "FakeNewsNet": 1.1, "LIAR": 14.6}
xs = np.arange(len(DS)); w = .115
for i, m in enumerate(ORDER):
    ax.bar(xs + (i-3.0)*w, [M.loc[m, ds] for ds in DS], w,
           yerr=[S.loc[m, ds] for ds in DS], capsize=2,
           label=NICE[m].replace("\n", " "), edgecolor="#33414E", lw=.4,
           error_kw=dict(lw=.7, ecolor="#33414E"))
for j, ds in enumerate(DS):
    ax.hlines(MAJ[ds], j-.5, j+.5, colors="#C0504D", lw=1.8, zorder=5)
    ax.text(j-0.48, MAJ[ds]+0.8, f"majority {MAJ[ds]:.1f}", ha="left", fontsize=7,
            color="#C0504D", fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels([f"{ds}\n({SHARE[ds]}% of test set)" for ds in DS], fontsize=8)
ax.set_ylabel("Accuracy (%)"); ax.set_ylim(48, 103)
ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center")
ax.set_title("Per-dataset accuracy against the majority baseline (red line)",
             fontsize=9, fontweight="bold")
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.6); plt.savefig(FIG / "f_slices.png", dpi=190, facecolor="white"); plt.close()

# ---------- Fig 9 (slot 12): stability (5.59 x 2.54, ratio 2.20) ----------
fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.82))
xs = np.arange(len(ORDER))
ax[0].bar(xs, [S.loc[m, "rec"] for m in ORDER], .6, color=PURPLE, edgecolor="#33414E", lw=.6)
for j, m in enumerate(ORDER):
    ax[0].text(j, S.loc[m, "rec"]+.12, f"{S.loc[m,'rec']:.2f}", ha="center", fontsize=7.5)
ax[0].set_xticks(xs); ax[0].set_xticklabels([NICE[m] for m in ORDER], fontsize=7, rotation=30, ha="right")
ax[0].set_ylabel("Recall SD across seeds (points)")
ax[0].set_title("(a) Operating-point stability", fontsize=9, fontweight="bold")
for s in ("top", "right"): ax[0].spines[s].set_visible(False)

spread_acc = M["acc"].max() - M["acc"].min(); sd_acc = S["acc"].mean()
spread_mac = M["macro"].max() - M["macro"].min(); sd_mac = S["macro"].mean()
lbls = ["Pooled\naccuracy", "Macro\naverage"]
xs2 = np.arange(2)
ax[1].bar(xs2-.19, [spread_acc, spread_mac], .38, label="Spread between the seven models",
          color=BLUE, edgecolor="#33414E", lw=.6)
ax[1].bar(xs2+.19, [2.5*sd_acc, 2.5*sd_mac], .38,
          label="Expected spread from seed noise alone", color=GREY, edgecolor="#33414E", lw=.6)
for i, (a, b) in enumerate([(spread_acc, 2.5*sd_acc), (spread_mac, 2.5*sd_mac)]):
    ax[1].text(i-.19, a+.06, f"{a:.2f}", ha="center", fontsize=8)
    ax[1].text(i+.19, b+.06, f"{b:.2f}", ha="center", fontsize=8)
ax[1].set_xticks(xs2); ax[1].set_xticklabels(lbls, fontsize=8)
ax[1].set_ylabel("Points"); ax[1].legend(fontsize=7, frameon=False, loc="upper left")
ax[1].set_title("(b) Architectural spread vs seed noise", fontsize=9, fontweight="bold")
ax[1].set_ylim(0, max(spread_mac, 2.5*sd_mac)*1.45)
for s in ("top", "right"): ax[1].spines[s].set_visible(False)
plt.tight_layout(pad=0.6); plt.savefig(FIG / "f_stability.png", dpi=190, facecolor="white"); plt.close()

print("figures written")
print(f"spread acc={spread_acc:.2f} vs 2.5sd={2.5*sd_acc:.2f} | "
      f"macro={spread_mac:.2f} vs {2.5*sd_mac:.2f}")
