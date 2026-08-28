# ============================================================================
# TWO REMAINING PIECES
#   A. bilstm_additive — BiLSTM + additive attention, no convolutional branch.
#      This is the fifth row Reviewer A asked for and the one our submitted
#      version claimed was worst (-3.1 points, "the CNN branch is the single
#      most impactful component"). It was never actually trained.
#      NOTE: this architecture is published — Mohapatra et al. 2022, ref [27].
#      It is completed here to finish the ablation, NOT as a proposed model.
#   B. TF-IDF + logistic regression on the same source-aware split.
#      CPU only, deterministic, no GPU quota, ~5 minutes.
# Run order matters: A needs the GPU, B does not.
# ============================================================================
import numpy as np, pandas as pd, time, json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, f1_score

RUN_A, RUN_B = True, True

# ---------------------------------------------------------------- A
if RUN_A:
    print("=" * 76); print("A. bilstm_additive (BiLSTM + additive attention, no CNN)")
    print("=" * 76)
    _orig_build = build

    def build(variant, return_attention=False):
        if variant != "bilstm_additive":
            return _orig_build(variant, return_attention)
        inp  = layers.Input((CFG["MAX_LEN"],), dtype="int32", name="tokens")
        mask = layers.Lambda(lambda t: tf.cast(tf.not_equal(t, 0), tf.float32),
                             output_shape=(CFG["MAX_LEN"],), name="mask")(inp)
        emb_layer = layers.Embedding(VOCAB, CFG["EMB_DIM"], trainable=False,
                                     name="embedding")
        e = emb_layer(inp)
        rec = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(e)
        h, att = AdditiveAttention(256, name="attn")([rec, mask])
        h = layers.Dense(128, activation="relu",
                         kernel_regularizer=keras.regularizers.l2(CFG["L2"]))(h)
        h = layers.Dropout(0.5)(h)
        out = layers.Dense(1, activation="sigmoid", name="prob")(h)
        m = keras.Model(inp, [out, att] if return_attention else out, name=variant)
        emb_layer.set_weights([EMB])
        return m

    for s in [42, 1337, 2024]:
        train_one_v2("bilstm_additive", s)
    build = _orig_build          # restore, so later cells are unaffected
    print("\ndone — put the three CSVs in results/predictions/ and re-run analyze.py")

# ---------------------------------------------------------------- B
if RUN_B:
    print("\n" + "=" * 76)
    print("B. TF-IDF + LOGISTIC REGRESSION — same split, no GPU, no seed variance")
    print("=" * 76)

    def sm(y, p):
        yh = (p >= .5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
        return dict(acc=accuracy_score(y, yh)*100, f1=f1_score(y, yh, zero_division=0)*100,
                    auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
                    spec=tn/(tn+fp)*100 if tn+fp else np.nan,
                    rec=tp/(tp+fn)*100 if tp+fn else np.nan,
                    majority=max(y.mean(), 1-y.mean())*100)

    tr, te = df[df.split == "train"], df[df.split == "test"]

    def fit(a, b, tag):
        if len(a) < 200 or len(b) < 50:
            return None, None
        pipe = make_pipeline(
            TfidfVectorizer(max_features=100_000, ngram_range=(1, 2),
                            min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=3000, C=1.0))
        t0 = time.time(); pipe.fit(a["clean"], a["label"])
        pr = pipe.predict_proba(b["clean"])[:, 1]
        m = sm(b["label"].values, pr)
        m.update(setting=tag, n_train=len(a), n_test=len(b), fit_s=round(time.time()-t0, 1))
        return m, pr

    rows = []
    m0, prob_all = fit(tr, te, "Combined (one model)")
    rows.append(m0)
    te_r = te.reset_index(drop=True)
    for ds in sorted(df.dataset.unique()):                       # combined model, per slice
        i = te_r.index[te_r.dataset == ds]
        if len(i) < 50: continue
        m = sm(te_r.loc[i, "label"].values, prob_all[i])
        m.update(setting=f"  -> on {ds}", n_train=len(tr), n_test=len(i), fit_s=0)
        rows.append(m)
    for ds in sorted(df.dataset.unique()):                       # per-dataset models
        m, _ = fit(tr[tr.dataset == ds], te[te.dataset == ds], f"{ds} (own model)")
        if m: rows.append(m)

    LIN = pd.DataFrame(rows)[["setting","n_train","n_test","acc","f1","auc",
                              "spec","rec","majority","fit_s"]].round(2)
    LIN["lift"] = (LIN["acc"] - LIN["majority"]).round(2)
    LIN.to_csv(OUT/"tables/linear_baseline.csv", index=False)
    print(LIN.to_string(index=False))

    # ---- the comparison that matters ----
    lin_acc = LIN.iloc[0]["acc"]; lin_auc = LIN.iloc[0]["auc"]
    print(f"\nlinear on the pooled test set: acc={lin_acc:.2f}  auc={lin_auc:.4f}")
    print("\n--- every neural run against it ---")
    agg = {}
    for f in sorted((OUT/"preds").glob("*__v2.csv")):
        d = pd.read_csv(f)
        agg.setdefault(d.model.iloc[0], []).append(
            accuracy_score(d.label, (d.prob >= .5).astype(int))*100)
    for k, v in sorted(agg.items(), key=lambda x: -np.mean(x[1])):
        print(f"  {k:22s} {np.mean(v):6.2f} ± {np.std(v, ddof=1) if len(v)>1 else 0:.2f}"
              f"   Δ vs linear = {np.mean(v)-lin_acc:+6.2f}")
    print("\nIf the gap is smaller than the GPU-hours the neural models cost, the")
    print("architecture sections are not load-bearing and the paper should say so.")

print("\nAll done.")
