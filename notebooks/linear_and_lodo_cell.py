# ============================================================================
# LINEAR BASELINE  +  LEAVE-ONE-DATASET-OUT
# Run AFTER the v2 re-run finishes. Part A is CPU-only (~5 min, no GPU quota).
# Part B costs about one GPU-hour.
# ============================================================================
import numpy as np, pandas as pd, json, time, gc
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, accuracy_score

RUN_LINEAR = True
RUN_LODO   = True
LODO_MODELS = ["cnn_bilstm_additive", "cnn_only"]   # drop cnn_only to halve the cost

def slice_metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, yh)*100, f1=f1_score(y, yh, zero_division=0)*100,
                auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
                spec=tn/(tn+fp)*100 if tn+fp else np.nan,
                rec=tp/(tp+fn)*100 if tp+fn else np.nan,
                majority=max(y.mean(), 1-y.mean())*100)

# ===========================================================================
# PART A — linear baseline on the SAME source-aware split
# If a bigram logistic regression matches the neural models, nothing in the
# architecture sections is load-bearing. This is the cheapest decisive test.
# ===========================================================================
if RUN_LINEAR:
    print("=" * 78); print("PART A — TF-IDF + LOGISTIC REGRESSION"); print("=" * 78)
    tr = df[df.split == "train"]; te = df[df.split == "test"]

    def fit_linear(tr_, te_, tag):
        if len(tr_) < 200 or len(te_) < 50:
            return None
        pipe = make_pipeline(
            TfidfVectorizer(max_features=100_000, ngram_range=(1, 2),
                            min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=3000, C=1.0))
        t0 = time.time()
        pipe.fit(tr_["clean"], tr_["label"])
        prob = pipe.predict_proba(te_["clean"])[:, 1]
        m = slice_metrics(te_["label"].values, prob)
        m.update(setting=tag, n_train=len(tr_), n_test=len(te_),
                 fit_s=round(time.time()-t0, 1))
        return m, prob

    lin_rows = []
    out = fit_linear(tr, te, "Combined (source-aware split)")
    lin_rows.append(out[0])
    combined_prob = out[1]

    for ds in sorted(df.dataset.unique()):                    # trained per dataset
        r = fit_linear(tr[tr.dataset == ds], te[te.dataset == ds], f"{ds} (own model)")
        if r: lin_rows.append(r[0])

    te_c = te.reset_index(drop=True)                          # combined model, per dataset
    for ds in sorted(df.dataset.unique()):
        idx = te_c.index[te_c.dataset == ds]
        if len(idx) < 50: continue
        m = slice_metrics(te_c.loc[idx, "label"].values, combined_prob[idx])
        m.update(setting=f"{ds} (combined model)", n_train=len(tr), n_test=len(idx), fit_s=0)
        lin_rows.append(m)

    LIN = pd.DataFrame(lin_rows)[["setting","n_train","n_test","acc","f1","auc",
                                  "spec","rec","majority","fit_s"]].round(2)
    LIN["lift"] = (LIN["acc"] - LIN["majority"]).round(2)
    LIN.to_csv(OUT/"tables/linear_baseline.csv", index=False)
    print(LIN.to_string(index=False))

    # head-to-head against the neural models already trained
    print("\n--- linear vs neural, combined test set ---")
    lin_acc = LIN.iloc[0]["acc"]
    for f in sorted((OUT/"preds").glob("*__v2.csv")):
        d = pd.read_csv(f)
        a = ((d.prob >= .5).astype(int) == d.label).mean()*100
        print(f"  {d.model.iloc[0]:22s} s{d.seed.iloc[0]:<5} {a:6.2f}   "
              f"linear {lin_acc:.2f}   Δ={a-lin_acc:+.2f}")
    print("\nA neural model that does not clearly beat this row does not justify its cost.")

# ===========================================================================
# PART B — leave-one-dataset-out: the claim the title makes and the paper
# never measured. Every reported 'cross-domain' number comes from a pooled
# corpus in which all four datasets appear during training.
# ===========================================================================
if RUN_LODO:
    print("\n" + "=" * 78); print("PART B — LEAVE-ONE-DATASET-OUT"); print("=" * 78)
    print("Caveat for the paper: the tokenizer/vocabulary is the one fitted on the")
    print("pooled training set, so held-out vocabulary is visible. This inflates LODO")
    print("slightly, i.e. it biases AGAINST the collapse we expect to see.\n")

    lodo_rows = []
    for held in sorted(df.dataset.unique()):
        tr_df = df[(df.dataset != held) & (df.split != "test")]
        va_df = df[(df.dataset != held) & (df.split == "val")]
        tr_df = tr_df[tr_df.split == "train"]
        te_df = df[df.dataset == held]
        if len(tr_df) < 1000 or len(te_df) < 100:
            print(f"[skip] {held}: too small"); continue

        Xa = encode(tr_df["clean"].tolist()); ya = tr_df["label"].values.astype("float32")
        Xb = encode(va_df["clean"].tolist()); yb = va_df["label"].values.astype("float32")
        Xc = encode(te_df["clean"].tolist()); yc = te_df["label"].values.astype("float32")

        for variant in LODO_MODELS:
            tag = f"LODO_{held}_{variant}"
            if (OUT/f"preds/{tag}.csv").exists():
                print(f"[skip] {tag}"); continue
            print(f"\n--- hold out {held}: train {len(tr_df):,} / test {len(te_df):,} "
                  f"| {variant} ---")
            set_seed(42)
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
            model.fit(Xa, ya, validation_data=(Xb, yb), epochs=CFG["EPOCHS"],
                      batch_size=CFG["BATCH"], callbacks=cbs, verbose=0)
            prob = model.predict(Xc, batch_size=256, verbose=0).ravel()

            o = te_df[["uid","dataset","domain","group"]].reset_index(drop=True)
            o["label"] = yc.astype(int); o["prob"] = prob
            o["model"] = variant; o["seed"] = 42
            o.to_csv(OUT/f"preds/{tag}.csv", index=False)

            m = slice_metrics(yc, prob)
            m.update(held_out=held, model=variant, n_test=len(te_df),
                     minutes=round((time.time()-t0)/60, 1))
            lodo_rows.append(m)
            print(f"    acc={m['acc']:.2f}  majority={m['majority']:.2f}  "
                  f"lift={m['acc']-m['majority']:+.2f}  auc={m['auc']:.4f}  "
                  f"({m['minutes']:.1f} min)")
            keras.backend.clear_session(); del model; gc.collect()

    if lodo_rows:
        L = pd.DataFrame(lodo_rows)
        L["lift"] = (L["acc"] - L["majority"]).round(2)
        L = L[["held_out","model","n_test","acc","majority","lift","auc","f1","minutes"]].round(2)
        L.to_csv(OUT/"tables/lodo.csv", index=False)
        print("\n" + "=" * 78)
        print("TRUE CROSS-DOMAIN TRANSFER")
        print("=" * 78)
        print(L.to_string(index=False))
        print("\nRead 'lift' and 'auc', not 'acc'. A lift near zero with AUC near 0.5")
        print("means the model transfers nothing to the unseen domain, whatever the")
        print("headline accuracy happens to be.")

        print("\n--- pooled (in-distribution) vs LODO, same architecture ---")
        for variant in LODO_MODELS:
            pooled = []
            for f in (OUT/"preds").glob(f"{variant}__s*__v2.csv"):
                d = pd.read_csv(f)
                for ds, g in d.groupby("dataset"):
                    pooled.append((ds, ((g.prob >= .5).astype(int) == g.label).mean()*100))
            if not pooled: continue
            P = pd.DataFrame(pooled, columns=["dataset","acc"]).groupby("dataset")["acc"].mean()
            print(f"\n  {variant}")
            for _, r in L[L.model == variant].iterrows():
                p_in = P.get(r.held_out, np.nan)
                print(f"    {r.held_out:12s} pooled={p_in:6.2f}  LODO={r.acc:6.2f}  "
                      f"drop={r.acc-p_in:+6.2f}")

print("\nDone. Both tables are in /kaggle/working/tables/.")
