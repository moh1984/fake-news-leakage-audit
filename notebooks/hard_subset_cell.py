# ============================================================================
# HARD-SUBSET EXPERIMENT — train and test on LIAR + COVID-19 only
#
# Why this is a different question from the `noWEL` column already reported:
#   noWEL  = models trained on everything, scored on the non-WELFake test items.
#   here   = WELFake removed from TRAINING as well.
# WELFake supplies 72.5% of the gradient updates in the pooled run, so every
# architecture is effectively tuned for long general-news articles. If the
# architectural differences we failed to find were being masked by that
# dominance, they should appear once it is removed. If they still do not
# appear, the negative result is much harder to argue with.
#
# Cost: ~30 min (the subset is a quarter of the corpus).
# ============================================================================
import numpy as np, pandas as pd, time, gc, json
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, accuracy_score

HARD_SETS   = ["LIAR", "COVID-19"]
HARD_MODELS = ["cnn_only", "bilstm_only", "cnn_bilstm_additive"]
HARD_SEEDS  = [42, 1337, 2024]
TAG         = "hard"

# The existing source-aware split is reused unchanged: each dataset is already
# partitioned 70/15/15 with no group crossing a partition, so filtering rows
# preserves both properties. The tokenizer/vocabulary is the pooled one; it is
# identical for all three architectures, so the comparison stays fair.
sub = df[df.dataset.isin(HARD_SETS)]
S = {s: sub[sub.split == s] for s in ["train", "val", "test"]}
print("=" * 78); print("HARD SUBSET:", " + ".join(HARD_SETS)); print("=" * 78)
for s in ["train", "val", "test"]:
    print(f"  {s:5s} n={len(S[s]):6,}  fake={S[s].label.mean()*100:5.1f}%  "
          f"groups={S[s].group.nunique():,}")
assert not (set(S['train'].group) & set(S['test'].group)), "group leak"

Xh = {s: encode(S[s]["clean"].tolist()) for s in S}
Yh = {s: S[s]["label"].values.astype("float32") for s in S}
yte = Yh["test"]
maj = max(yte.mean(), 1 - yte.mean()) * 100
print(f"\n  majority baseline on this test set: {maj:.2f}%")

def mtr(y, p):
    yh = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, yh)*100, f1=f1_score(y, yh, zero_division=0)*100,
                auc=roc_auc_score(y, p), spec=tn/(tn+fp)*100, rec=tp/(tp+fn)*100)

# ---------------------------------------------------------------- reference
print("\n--- linear reference (deterministic, no seed variance) ---")
pipe = make_pipeline(TfidfVectorizer(max_features=100_000, ngram_range=(1, 2),
                                     min_df=2, sublinear_tf=True),
                     LogisticRegression(max_iter=3000))
pipe.fit(S["train"]["clean"], S["train"]["label"])
lin_p = pipe.predict_proba(S["test"]["clean"])[:, 1]
lin = mtr(yte, lin_p)
print(f"  TF-IDF + LogReg   acc={lin['acc']:.2f}  auc={lin['auc']:.4f}  "
      f"lift={lin['acc']-maj:+.2f}")
for ds in HARD_SETS:
    i = S["test"].reset_index(drop=True).index[S["test"].reset_index(drop=True).dataset == ds]
    print(f"    {ds:10s} acc={accuracy_score(yte[i], (lin_p[i] >= .5).astype(int))*100:.2f}")

# ---------------------------------------------------------------- neural
rows = []
for variant in HARD_MODELS:
    for seed in HARD_SEEDS:
        tag = f"{variant}__s{seed}__{TAG}"
        fp_ = OUT/f"preds/{tag}.csv"
        if fp_.exists():
            print(f"[skip] {tag}")
        else:
            set_seed(seed)
            with STRATEGY.scope():
                model = build(variant)
                model.compile(optimizer=keras.optimizers.Adam(CFG["LR"]),
                              loss="binary_crossentropy",
                              metrics=["accuracy", keras.metrics.AUC(name="auc")])
            cbs = [keras.callbacks.EarlyStopping(monitor="val_auc", mode="max",
                                                 patience=8, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max",
                                                     factor=0.5, patience=3, min_lr=1e-6)]
            t0 = time.time()
            model.fit(Xh["train"], Yh["train"], validation_data=(Xh["val"], Yh["val"]),
                      epochs=CFG["EPOCHS"], batch_size=CFG["BATCH"], callbacks=cbs, verbose=0)
            p = model.predict(Xh["test"], batch_size=256, verbose=0).ravel()
            o = S["test"][["uid", "dataset", "domain", "group"]].reset_index(drop=True)
            o["label"] = yte.astype(int); o["prob"] = p
            o["model"] = variant; o["seed"] = seed
            o.to_csv(fp_, index=False)
            print(f"  [{variant:20s} s{seed:<5}] trained in {(time.time()-t0)/60:.1f} min")
            keras.backend.clear_session(); del model; gc.collect()

        d = pd.read_csv(fp_)
        m = mtr(d.label.values, d.prob.values)
        per = {ds: ((g.prob >= .5).astype(int) == g.label).mean()*100
               for ds, g in d.groupby("dataset")}
        rows.append(dict(model=variant, seed=seed, **m, **per,
                         macro=np.mean(list(per.values()))))

H = pd.DataFrame(rows)
H.to_csv(OUT/"tables/hard_subset.csv", index=False)
pd.set_option("display.width", 200)
print("\n" + "=" * 78); print("PER-RUN RESULTS"); print("=" * 78)
print(H.round(2).to_string(index=False))

print("\n=== mean +/- sd over seeds ===")
cols = ["acc", "macro", "auc", "spec", "rec"] + HARD_SETS
for v in HARD_MODELS:
    s = H[H.model == v]
    print(f"  {v:22s} " + "  ".join(
        f"{c}={s[c].mean():.2f}±{s[c].std(ddof=1):.2f}" for c in cols))
print(f"  {'linear (no variance)':22s} acc={lin['acc']:.2f}  auc={lin['auc']:.4f}")
print(f"  {'majority':22s} acc={maj:.2f}")

print("\n=== pairwise Welch t-tests on seed-level accuracy ===")
for a in range(len(HARD_MODELS)):
    for b in range(a+1, len(HARD_MODELS)):
        A, B = HARD_MODELS[a], HARD_MODELS[b]
        for c in ["acc", "macro"]:
            x = H[H.model == A][c].values; y = H[H.model == B][c].values
            t, p = stats.ttest_ind(x, y, equal_var=False)
            print(f"  {A:20s} vs {B:20s} [{c:5s}] "
                  f"Δ={x.mean()-y.mean():+6.2f}  p={p:.4f}" + ("  *" if p < .05 else ""))

# ------------------------------------------------- did removing WELFake help?
print("\n" + "=" * 78)
print("TRAINED WITHOUT WELFAKE  vs  TRAINED ON EVERYTHING")
print("(same test articles in both columns)")
print("=" * 78)
uids = set(pd.read_csv(OUT/f"preds/{HARD_MODELS[0]}__s42__{TAG}.csv").uid)
for v in HARD_MODELS:
    pooled = []
    for f in (OUT/"preds").glob(f"{v}__s*__v2.csv"):
        d = pd.read_csv(f); d = d[d.uid.isin(uids)]
        pooled.append(((d.prob >= .5).astype(int) == d.label).mean()*100)
    if not pooled: continue
    hard = H[H.model == v]["acc"]
    print(f"  {v:22s} pooled-trained={np.mean(pooled):6.2f}  "
          f"hard-only={hard.mean():6.2f}  Δ={hard.mean()-np.mean(pooled):+6.2f}")
print("\nA positive Δ means WELFake was actively hurting performance on the hard")
print("data by dominating the gradient. A negative Δ means it was providing")
print("useful transferable signal despite the domain gap.")
