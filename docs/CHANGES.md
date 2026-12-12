# Changes from the submitted manuscript

The submitted version of this work (BEEI 12782) claimed that a hybrid CNN–LSTM model with
additive attention outperformed a CNN baseline by 3.9 accuracy points and a BiLSTM baseline
by 6.8. Attempting to reproduce those numbers for the revision, we could not. This document
records what changed and why, including the retraction of our own central claim.

We list the errors we found in our own work because a reader is entitled to know which parts
of the submitted version were wrong, and because the errors are instructive: most were
detectable from the manuscript alone, without data or compute.

---

## 1. The central claim does not reproduce

| Comparison | Submitted | Measured (3-seed mean) |
|---|---|---|
| Hybrid − CNN | +3.9 | −0.61 |
| Hybrid − BiLSTM | +6.8 | −0.58 |
| CNN − BiLSTM | +2.9 | +0.03 |

All three are differences of three-seed means in pooled accuracy. The paired seed-42 figures used
for McNemar's test are slightly larger (−0.76 and −0.69); the two should not be quoted
interchangeably.

The third row matters most. The submitted version reported CNN ahead of BiLSTM by 2.9
points; measured, they are separated by 0.03 points (p = 0.79), and on the macro average
BiLSTM leads by 1.14. **The 85.4% reported for the BiLSTM baseline is the anomaly in the
submitted version, not the 92.2% reported for the hybrid.** A baseline that far below its
achievable performance makes any improvement over it meaningless.

**Consequence for the paper.** The architectural contribution is withdrawn. The contribution
is restated as the evaluation protocol and the leakage audit, which is what the measurements
support.

## 2. Errors detectable from the submitted manuscript alone

Each of these is an internal contradiction, found by re-deriving numbers from other numbers
in the same document.

| # | Error | Submitted | Correct |
|---|---|---|---|
| 1 | Confusion matrix vs headline accuracy | Fig. 7 implies 96.6% | text says 92.2% — irreconcilable |
| 2 | Fake column of the dataset table | sums to 47,994, total stated 47,012 | off by 982 |
| 3 | Macro-averaged accuracy | 91.5% | mean of the four stated values is 90.6% |
| 4 | Confidence-interval comparison | compares upper bounds to upper bounds | establishes nothing |
| 5 | Mean document length | 287 tokens | size-weighted mean is ~341 |
| 6 | Domain accuracies vs per-dataset | political 91.8% | LIAR + FakeNewsNet give 88.5% |

Error 2 has an independent confirmation in the manuscript's own Figure 5, whose pie chart
percentages sum to 101.1% — impossible unless the denominator is smaller than the true total.

Error 6 is now explained: the true political-domain accuracy under this protocol is 58.6%,
not 88.5% and certainly not 91.8%.

## 3. Claims withdrawn

**Five-fold cross-validation.** Section 5.1 of the submitted version described it. No
cross-validation results appear anywhere in the manuscript, and none was run. Withdrawn.

**Temporal ordering in the split.** Described in Section 5.1. None of the four corpora
carries a usable per-article timestamp. Withdrawn.

**Specificity.** Promised in Section 3.5 and never reported. Now reported for every
architecture — and it changes the ranking: the proposed model was among the *worst* on
specificity, which is the metric the submitted version emphasised in its deployment
discussion.

**Transformer comparison.** The contribution list claimed comparison with BERT and RoBERTa.
No transformer was trained. The claim is corrected to describe contextualisation against
literature-reported figures, with a controlled comparison added separately.

## 4. Corrections of fact

**Two misattributed citations.** The diffusion-speed claim was attributed to a survey that
does not report it; it belongs to Vosoughi, Roy and Aral (*Science*, 2018). The claim about
robustness to zero-padding was supported by a citation to the GloVe paper, which does not
address it; that citation has been removed.

**Reference numbering in the state-of-the-art table.** BERT and TRANSFAKE were cited as [30]
and [31], both pointing to the wrong entries. Figure 12 carried four further incorrect
numbers. Both corrected; the figure was redrawn.

**Parameter count.** "~16M parameters" was the total including the frozen GloVe embedding
matrix. The trainable count is 1,085,570. Both are now stated. The comparison against
BERT-base (110M, all trainable) is against 1.1M, which strengthens rather than weakens the
efficiency argument.

**Attention layer parameter count.** The layer specification omitted the `b_u` bias term:
66,049, not 65,793.

## 5. Substantive additions

**Publisher-artifact audit.** Not present in the submitted version. 31,701 of the 96,626
collected documents (32.8%; the audit precedes deduplication) carry patterns that predict the label at ~99.7% purity by string matching.
This is a leakage channel that source-aware splitting does not close, because the artifact
travels inside the article.

**Duplicate asymmetry.** 22.3% of WELFake's fake class are exact duplicates against 1.4% of
its real class — a fifteen-fold difference that leaks one class preferentially under a
random split.

**Per-dataset decomposition against majority baselines.** WELFake supplies 69.59 of the
89.30 pooled accuracy points; LIAR averages a lift of under half a point over its majority baseline
with AUC 0.57–0.59 across every run. The submitted version reported 88.4% on LIAR, which
exceeds the published range for binary LIAR (62–70%) by eighteen points.

**Seed variance.** Three seeds per architecture. Recall SD ranges from 0.07 (CNN) to 6.20
(CNN+BiLSTM). The submitted version reported single runs with no variance, and its smallest
ablation delta (1.2 points) falls inside the seed noise of the models it compares.

**Ablation expanded** from three variants to seven, covering the full path from single
components to the complete model, as requested by Reviewer A. One requested variant — the recurrent branch with attention but no
convolution, reported in the submitted version as the worst at -3.1 points — had never been
trained. It ranks first of the seven on macro-averaged accuracy.

**Linear reference point.** Not present in the submitted version. A TF-IDF logistic regression
on the same partition reaches 88.05% against 89.30% for the best neural architecture; per-dataset
linear models reach a macro average of 81.10%, exceeding every neural macro average and beating
all seven architectures on LIAR and FakeNewsNet. Without this reference, a 1.17-point spread
between architectures is uninterpretable.

**Published predictions.** One CSV per (architecture, seed) with per-article labels and
probabilities. Every prediction-derived results table is regenerated from these in seconds;
the corpus-composition, leakage-audit and linear-baseline tables are regenerated by the released
notebook, which needs the corpora themselves. This is the safeguard whose
absence made the submitted version uncheckable — and it is why the original result files,
once lost, could not be recovered.

## 6. Data changes forced by availability

**COVID-19 corpus.** The curated 8,000-article set described in the submitted version is
unrecoverable. Replaced by the published Constraint@AAAI2021 dataset (Patwa et al.), 10,379
articles after cleaning. These are social-media posts, not articles; the register and length
differ substantially.

**FakeNewsNet.** The public release ships identifiers and URLs, not article bodies, and many
links are dead. We use titles only — mean length 10 tokens, against the 350 reported in the
submitted version's dataset table.

**Corpus size.** 87,408 articles, not 92,771. Test set 13,111, not 13,916.

---

## Note on process

Most of the errors in section 2 required no data and no compute — only re-deriving each
figure from the others in the same document. We did not perform that check before
submission. The reporting rules in [`PROTOCOL.md`](PROTOCOL.md) §6 exist so that the same
class of error is caught automatically next time: the pipeline now fails if the per-domain
accuracies do not reconstruct the pooled figure; every prediction-derived results table is
generated from the published prediction files rather than transcribed by hand; and the
corpus-derived tables are generated by the released notebook.


---

## Post-hoc correction to the released artifacts

Recorded here rather than silently fixed, since the reproducibility argument of this paper
depends on the released files being exactly what they claim to be.

**Article identifiers in the `bilstm_additive` predictions.** That variant was trained in a
later session in which the FakeNewsNet loader picked up its two source files twice, giving
2,104 rows instead of 1,052 before deduplication. Article identifiers are assigned by position
immediately after concatenation and before duplicates are removed, so every COVID-19 article --
the block that follows FakeNewsNet in the concatenation order -- received an identifier offset
by 1,052. Deduplication then restored the identical 87,408 articles in the identical order, so
the trained model, the partition and the predictions are unaffected; only the identifier labels
on 1,557 of the 13,111 test rows were wrong.

The correspondence was established row by row rather than assumed: in file order, all seven
prediction files agree exactly on dataset, domain, source group and label for all 13,111 rows,
and identifiers agree exactly for WELFake, LIAR and FakeNewsNet, diverging only across the
COVID-19 block. The identifier column in the three `bilstm_additive` files was relabelled
accordingly. No probability, label or metric changed.

**Bonferroni correction.** An earlier draft of the manuscript reported p-values corrected for
five comparisons; there are six alternatives against the reference architecture. The values in
the paper now come directly from `src/analyze.py` (0.019, 0.021, 0.000055). All three remain
significant and no conclusion changes.

**Notebook and results were briefly out of step.** The released notebook carried the earlier
loss-based stopping configuration with six architectures at one seed, while the published
results come from AUC-based stopping with seven architectures at three seeds. The notebook now
matches the protocol described in the paper and defines `train_one_v2`, the function that
produced the released files.
