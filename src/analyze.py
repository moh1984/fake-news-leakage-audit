"""
Rebuild every prediction-derived results table and statistic in the paper from the
per-article prediction files.

The only inputs are the CSVs in results/predictions/, one per (architecture, seed),
each with columns: uid, dataset, domain, group, label, prob, model, seed.
No GPU, no model weights, no re-training. Runs in seconds.

    python src/analyze.py --preds results/predictions --out results/tables

This exists because the original study lost its result files and could not be checked.
Publishing predictions rather than only summary numbers means any reader can verify
every figure in the paper, and can compute statistics we did not think to report.
"""
import argparse, glob, json, os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

PROPOSED = "cnn_bilstm_additive"
DOMINANT = "WELFake"          # 72.5% of the corpus; reported separately throughout
ORDER = ["cnn_only", "bilstm_only", "bilstm_additive", "cnn_bilstm",
         "cnn_bilstm_dotprod", "cnn_unilstm_additive", "cnn_bilstm_additive"]


# --------------------------------------------------------------------------- metrics
def metrics(y, p, thr=0.5):
    """Every headline metric, plus the majority baseline the slice should be read against."""
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(
        n=len(y),
        accuracy=accuracy_score(y, yh) * 100,
        precision=precision_score(y, yh, zero_division=0) * 100,
        recall=recall_score(y, yh, zero_division=0) * 100,
        f1=f1_score(y, yh, zero_division=0) * 100,
        specificity=tn / (tn + fp) * 100 if tn + fp else np.nan,
        auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
        majority=max(y.mean(), 1 - y.mean()) * 100,
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def bootstrap_ci(y, p, n=1000, seed=42):
    """Class-stratified bootstrap. Note this measures test-set sampling variance only;
    it says nothing about training variance, which is what the seed columns capture."""
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    acc = []
    for _ in range(n):
        b = np.concatenate([rng.choice(i0, len(i0), True), rng.choice(i1, len(i1), True)])
        acc.append(accuracy_score(y[b], (p[b] >= .5).astype(int)) * 100)
    return float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def mcnemar(y, pa, pb):
    """Paired test on the same articles. Reports the discordant counts, which carry
    more information than the p-value on a test set this large."""
    a = ((pa >= .5).astype(int) == y)
    b = ((pb >= .5).astype(int) == y)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    if n01 + n10 == 0:
        return dict(n01=0, n10=0, chi2=0.0, p=1.0)
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return dict(n01=n01, n10=n10, chi2=float(chi2), p=float(stats.chi2.sf(chi2, 1)))


def cohen_h(p1, p2):
    """Effect size for a difference of proportions. Cohen's d is not appropriate here."""
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


# --------------------------------------------------------------------------- loading
def load(preds_dir, suffix="__v2"):
    rows, raw = [], {}
    for f in sorted(glob.glob(os.path.join(preds_dir, f"*{suffix}.csv"))):
        d = pd.read_csv(f).sort_values("uid").reset_index(drop=True)
        key = (d["model"].iloc[0], int(d["seed"].iloc[0]))
        raw[key] = d
        m = metrics(d["label"].values, d["prob"].values)
        per = {ds: accuracy_score(g["label"], (g["prob"] >= .5).astype(int)) * 100
               for ds, g in d.groupby("dataset")}
        nw = d[d["dataset"] != DOMINANT]
        rows.append(dict(model=key[0], seed=key[1], **m,
                         macro=np.mean(list(per.values())),
                         without_dominant=accuracy_score(
                             nw["label"], (nw["prob"] >= .5).astype(int)) * 100,
                         **{f"acc_{k}": v for k, v in per.items()}))
    if not rows:
        raise SystemExit(f"no prediction files matching *{suffix}.csv in {preds_dir}")
    R = pd.DataFrame(rows)
    R["_o"] = R["model"].map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return R.sort_values(["_o", "seed"]).drop(columns="_o").reset_index(drop=True), raw


# --------------------------------------------------------------------------- tables
def table_performance(R, out):
    """Mean and SD across seeds. The SD column is the one the original study omitted
    and without which none of its 1-2 point claims can be assessed."""
    keep = ["accuracy", "macro", "without_dominant", "precision", "recall",
            "specificity", "f1", "auc"] + [c for c in R.columns if c.startswith("acc_")]
    g = R.groupby("model", sort=False)[keep]
    T = pd.concat([g.mean().round(2).add_suffix("_mean"),
                   g.std(ddof=1).round(2).add_suffix("_sd"),
                   R.groupby("model", sort=False).size().rename("n_seeds")], axis=1)
    T = T.reindex([m for m in ORDER if m in T.index])
    T.to_csv(Path(out) / "table_performance.csv")
    return T


def table_significance(R, raw, out, reference=PROPOSED, seed=42):
    """Paired McNemar between the reference architecture and each alternative,
    Bonferroni-corrected, plus Welch t-tests on the seed-level accuracies."""
    if (reference, seed) not in raw:
        return None
    y = raw[(reference, seed)]["label"].values
    pr = raw[(reference, seed)]["prob"].values
    others = [m for m in R["model"].unique() if m != reference]
    k = len(others)
    rows = []
    for m in others:
        if (m, seed) not in raw:
            continue
        po = raw[(m, seed)]["prob"].values
        r = mcnemar(y, pr, po)
        a1 = accuracy_score(y, (pr >= .5).astype(int))
        a2 = accuracy_score(y, (po >= .5).astype(int))
        x = R[R.model == reference]["accuracy"].values
        z = R[R.model == m]["accuracy"].values
        tt = stats.ttest_ind(x, z, equal_var=False) if min(len(x), len(z)) > 1 else (np.nan,) * 2
        rows.append(dict(reference=reference, other=m,
                         delta_acc=round((a1 - a2) * 100, 2),
                         n01=r["n01"], n10=r["n10"], chi2=round(r["chi2"], 2),
                         p_mcnemar=r["p"], p_bonferroni=min(1.0, r["p"] * k),
                         cohen_h=round(cohen_h(a1, a2), 3),
                         welch_p_over_seeds=round(float(tt[1]), 4)
                         if not np.isnan(tt[1]) else np.nan))
    S = pd.DataFrame(rows)
    S.to_csv(Path(out) / "table_significance.csv", index=False)
    return S


def table_slices(raw, out, model=PROPOSED, seed=42):
    """Per-dataset accuracy against the majority baseline. This decomposition is the
    central diagnostic: a pooled figure on a corpus this unbalanced reports the
    composition of the corpus more than the ability of the model."""
    if (model, seed) not in raw:
        model, seed = list(raw)[0]
    d = raw[(model, seed)]
    rows = []
    for ds, g in d.groupby("dataset"):
        m = metrics(g["label"].values, g["prob"].values)
        rows.append(dict(dataset=ds, n=m["n"],
                         accuracy=round(m["accuracy"], 2),
                         majority=round(m["majority"], 2),
                         lift=round(m["accuracy"] - m["majority"], 2),
                         auc=round(m["auc"], 4),
                         share_of_test=round(m["n"] / len(d) * 100, 1),
                         contribution=round(m["n"] / len(d) * m["accuracy"], 2)))
    S = pd.DataFrame(rows).sort_values("share_of_test", ascending=False)
    tot = metrics(d["label"].values, d["prob"].values)
    S.loc[len(S)] = dict(dataset="POOLED", n=len(d),
                         accuracy=round(tot["accuracy"], 2),
                         majority=round(tot["majority"], 2),
                         lift=round(tot["accuracy"] - tot["majority"], 2),
                         auc=round(tot["auc"], 4), share_of_test=100.0,
                         contribution=round(tot["accuracy"], 2))
    S.to_csv(Path(out) / "table_slices.csv", index=False)
    return S, model, seed


def table_ablation(R, out, reference=PROPOSED):
    """Table 8. Generated here rather than typed: an earlier draft carried hand-entered
    p-values that differed from the data by up to 0.02. Nothing followed from the
    difference, but a paper about reproducibility should not contain a table its own
    files cannot reproduce."""
    rows = []
    ref = R[R.model == reference]
    for m in [x for x in ORDER if x in set(R.model)] + \
             [x for x in R.model.unique() if x not in ORDER]:
        s_ = R[R.model == m]
        if m == reference:
            continue
        t, p = (stats.ttest_ind(s_["macro"], ref["macro"], equal_var=False)
                if min(len(s_), len(ref)) > 1 else (np.nan, np.nan))
        rows.append(dict(ablation=m,
                         accuracy=round(s_["accuracy"].mean(), 2),
                         accuracy_sd=round(s_["accuracy"].std(ddof=1), 2),
                         macro=round(s_["macro"].mean(), 2),
                         macro_sd=round(s_["macro"].std(ddof=1), 2),
                         delta_macro=round(s_["macro"].mean() - ref["macro"].mean(), 2),
                         welch_p=round(float(p), 4),
                         recall_sd=round(s_["recall"].std(ddof=1), 2)))
    rows.append(dict(ablation=f"{reference} (complete model)",
                     accuracy=round(ref["accuracy"].mean(), 2),
                     accuracy_sd=round(ref["accuracy"].std(ddof=1), 2),
                     macro=round(ref["macro"].mean(), 2),
                     macro_sd=round(ref["macro"].std(ddof=1), 2),
                     delta_macro=np.nan, welch_p=np.nan,
                     recall_sd=round(ref["recall"].std(ddof=1), 2)))
    A = pd.DataFrame(rows).sort_values("macro", ascending=False)
    A.to_csv(Path(out) / "table_ablation.csv", index=False)
    return A


def table_stability(R, out):
    """Seed-to-seed SD per architecture. Reported because operating-point stability
    matters as much as accuracy for anything that would actually be deployed."""
    keep = ["accuracy", "recall", "specificity", "macro", "without_dominant"]
    T = R.groupby("model", sort=False)[keep].std(ddof=1).round(2)
    T = T.reindex([m for m in ORDER if m in T.index]).add_suffix("_sd")
    T.to_csv(Path(out) / "table_stability.csv")
    return T


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/predictions")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--suffix", default="__v2")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    R, raw = load(a.preds, a.suffix)
    R.round(3).to_csv(Path(a.out) / "per_run.csv", index=False)
    print(f"loaded {len(raw)} runs: "
          f"{R.groupby('model').size().to_dict()}\n")

    print("=" * 76); print("PERFORMANCE (mean over seeds)"); print("=" * 76)
    print(table_performance(R, a.out).to_string())

    print("\n" + "=" * 76); print("SEED-TO-SEED STANDARD DEVIATION"); print("=" * 76)
    print(table_stability(R, a.out).to_string())
    print("\nAn architecture whose recall SD exceeds a point is not deployable at a")
    print("fixed threshold, whatever its mean accuracy.")

    S = table_significance(R, raw, a.out)
    if S is not None and len(S):
        print("\n" + "=" * 76); print(f"SIGNIFICANCE vs {PROPOSED}"); print("=" * 76)
        print(S.to_string(index=False))
        print("\nRead cohen_h alongside p. On 13k test articles a difference can be")
        print("significant and negligible at the same time; h < 0.2 is below Cohen's")
        print("threshold for a small effect.")

    A = table_ablation(R, a.out)
    print("\n" + "=" * 76); print("ABLATION (Table 8), generated from the prediction files")
    print("=" * 76)
    print(A.to_string(index=False))
    print("\nEvery p-value here is a Welch test on the three seed-level macro accuracies.")

    T, m, sd = table_slices(raw, a.out)
    print("\n" + "=" * 76); print(f"PER-DATASET DECOMPOSITION ({m}, seed {sd})"); print("=" * 76)
    print(T.to_string(index=False))
    print("\n'contribution' shows how many points of the pooled accuracy each dataset")
    print("supplies. 'lift' is accuracy minus the majority baseline: a lift near zero")
    print("means the model has learned nothing on that slice.")

    summary = dict(
        runs=len(raw),
        architectures=sorted(R["model"].unique()),
        seeds=sorted(int(s) for s in R["seed"].unique()),
        pooled_accuracy={k: round(v, 2)
                         for k, v in R.groupby("model")["accuracy"].mean().items()},
        macro_accuracy={k: round(v, 2)
                        for k, v in R.groupby("model")["macro"].mean().items()},
        without_dominant={k: round(v, 2)
                          for k, v in R.groupby("model")["without_dominant"].mean().items()},
    )
    with open(Path(a.out) / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {a.out}/: per_run.csv, table_performance.csv, table_stability.csv,")
    print("table_significance.csv, table_ablation.csv, table_slices.csv, summary.json")
    print("\nNot regenerated here: linear_baseline.csv, dataset_composition.csv and")
    print("leakage_audit.csv are produced by the notebook, which needs the corpora. They are")
    print("released as generated; this script covers everything derivable from predictions.")


if __name__ == "__main__":
    main()
