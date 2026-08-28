# Evaluation protocol

Everything a reader needs to reproduce our partitions and preprocessing exactly, and to
apply the same protocol to a different corpus. Where a choice is contestable we say so.

---

## 1. Why the protocol is the contribution

Reported accuracies for fake news detection on public benchmarks span roughly 60% to 99%.
That spread is too wide to be explained by architecture. Our position is that it is largely
produced by three leakage channels, none of which is closed by the evaluation practice that
dominates this literature — a random train/test split over a pooled corpus.

| Channel | Where it lives | Closed by |
|---|---|---|
| Publisher artifacts | inside the article text | scrubbing (§3) |
| Duplicate articles | across partitions | exact-duplicate removal (§4) |
| Outlet / speaker fingerprints | across partitions | source-aware splitting (§5) |

The first is the one we consider most consequential and least discussed. Source-aware
splitting — the safeguard our own earlier draft relied on — does **not** close it, because
the artifact travels inside the article into whichever partition the article is assigned to.

---

## 2. Corpus

Four public corpora, combined without re-sampling:

| Dataset | Articles | Real | Fake | Mean tokens | Domain |
|---|---|---|---|---|---|
| WELFake | 63,327 | 34,522 | 28,805 | 562 | General news |
| LIAR | 12,751 | 7,121 | 5,630 | 18 | Political |
| COVID-19 (Constraint@AAAI2021) | 10,379 | 5,507 | 4,872 | 27 | Health |
| FakeNewsNet (PolitiFact) | 951 | 537 | 414 | 10 | Political |
| **Combined** | **87,408** | **47,687** | **39,721** | 413 | Mixed |

Counts are post-cleaning and post-deduplication. Rows sum to the combined row; this is
stated because it did not hold in our earlier draft.

Three deviations from that draft, forced by data availability:

- **COVID-19.** (source: https://github.com/diptamath/covid_fake_news) The curated
  8,000-article corpus described in the submitted version is
  unrecoverable. It is replaced by the published Constraint@AAAI2021 dataset (Patwa et al.),
  which is social-media posts rather than articles. The domain label is retained; the
  register is different and the mean length is far shorter.
- **FakeNewsNet.** The public release ships identifiers and URLs, not article bodies, and
  many links are now dead. We use **titles only** (mean 10 tokens). The 143-article test
  slice is too small to support a per-dataset claim, and we report its seed SD wherever we
  quote it.
- **LIAR.** Six-way labels are binarised as {pants-fire, false, barely-true} → fake and
  {half-true, mostly-true, true} → real. This is the standard mapping; we state it because
  the mapping determines the achievable accuracy and is frequently left unspecified.

---

## 3. Publisher-artifact scrubbing

WELFake inherits a Reuters-sourced portion in which the wire dateline survives ordinary
preprocessing — lower-casing, punctuation stripping and stop-word removal all leave the
token `reuters` intact. Measured on our corpus before scrubbing:

| Pattern | Documents | Share | Purity | Predicts |
|---|---|---|---|---|
| `(Reuters)` dateline | 21,282 | 22.03% | 99.9% | real |
| `Featured image via …` | 6,115 | 6.33% | **100.0%** | fake |
| `Getty Images` | 4,056 | 4.20% | 99.9% | fake |
| Twitter embed URL | 4,010 | 4.15% | 99.8% | fake |
| Photo credit line | 681 | 0.70% | 99.0% | fake |

*Purity* is the share of matching documents belonging to a single class. **31,701 documents of the 96,626 collected —
32.8%, measured before deduplication — carry at least one artifact and are separable by string matching at
about 99.7% accuracy, with no learning at all.**

The arithmetic consequence is direct. If a model scores ~99.7% on that 32.8% and *X* on the
rest, its headline accuracy is `0.328 × 0.997 + 0.672 × X`. Reaching 92% requires only
88.5% on the artifact-free remainder; 88% true skill produces a 91.8% headline. Between
four and seven points of any accuracy reported on WELFake without scrubbing is attributable
to these patterns alone.

All five patterns are removed before tokenisation. `src/leakage_audit.py` regenerates the
table above on any corpus, and we recommend running it before reporting a WELFake result.

**Honest limitation.** Scrubbing is a blunt instrument. Removing `Getty Images` removes a
genuine stylistic signal along with the shortcut, and we cannot separate the two. We report
results with scrubbing and consider them the conservative estimate.

---

## 4. Deduplication

9,133 exact duplicates (on the cleaned text) were removed — 9.5% of the corpus. The
distribution is extremely asymmetric:

| WELFake | Before | After | Removed | Share of class |
|---|---|---|---|---|
| Fake | 37,057 | 28,805 | 8,252 | **22.3%** |
| Real | 35,028 | 34,522 | 506 | 1.4% |

Fake articles are duplicated at roughly **fifteen times** the rate of real ones. Under a
random split this leaks one class far more than the other, inflating recall specifically —
the metric this literature most often highlights. The cause is WELFake's construction: it
aggregates four sources (Kaggle, McIntire, Reuters, BuzzFeed) that overlap.

We verified that scrubbing did not create these duplicates: recomputing without scrubbing
gives 9,132, a difference of **one document**. The duplication is a property of the corpus,
not an artefact of our pipeline.

---

## 5. Source-aware splitting

Every article is assigned exactly one group id, and no group id appears in more than one
partition.

**Tier 1 — explicit source, used wherever the corpus carries one.**
FakeNewsNet: registered domain of the article URL (386 distinct outlets over 951 articles).
LIAR: the `speaker` field (3,309 distinct speakers). LIAR has no outlet; the speaker is the
entity whose stylistic fingerprint a model could memorise across the split.

**Tier 2 — proxy source, where no source field exists (WELFake, COVID-19).**
Near-duplicate cluster from MinHash/LSH over 5-gram shingles (64 permutations, 16 bands ×
4 rows, Jaccard threshold ≈ 0.5), transitively closed. This blocks syndicated copies,
templated output of a single outlet, and re-publications appearing on both sides.

74,783 groups over 87,408 articles. Largest cluster: 57 articles (0.08% of the corpus) —
no giant component.

**Limitation, stated plainly.** Tier 2 is weak where it matters most. WELFake yields 61,296
groups over 63,327 articles — 1.03 articles per group. After exact duplicates are removed
there is almost no near-duplication left, so source isolation does not meaningfully
constrain the split on 72% of the corpus. The protocol removes source leakage *where source
can be identified*; on WELFake it approximates a random split. We consider artifact
scrubbing (§3) the effective safeguard for that portion.

**Temporal ordering is not applied.** Our earlier draft claimed it. None of the four corpora
carries a usable per-article timestamp, so the claim has been withdrawn.

**Partitions.** 70 / 15 / 15 by article count, assigned greedily group-by-group per dataset
so that class balance and dataset proportions are preserved:

| Split | n | % | Fake % | Groups |
|---|---|---|---|---|
| train | 61,185 | 70.00 | 45.44 | 52,705 |
| val | 13,112 | 15.00 | 45.45 | 11,038 |
| test | 13,111 | 14.99 | 45.44 | 11,040 |

Each dataset is represented 15/70/15 in the three partitions to within 0.1 points.
`results/split_assignments.csv` gives the per-article assignment.

---

## 6. Reporting rules

These follow from the measurements and are the practical output of the protocol.

**Report the pooled figure, the macro average, and the per-dataset breakdown together.**
WELFake is 72.5% of the test set and supplies 69.59 of the 89.30 pooled accuracy
points for the convolutional baseline. Excluding it drops accuracy to 71.55%. A single pooled number on a corpus this unbalanced
reports its composition more than the model's ability.

**Report every per-dataset accuracy against its majority baseline.** LIAR averages 56.29%
across all 21 runs against a 55.86% majority — a lift of under half a point — with AUC between
0.57 and 0.59 in every one of them. Accuracy alone conceals this completely.

**Report seed-to-seed standard deviation, not only bootstrap intervals.** A bootstrap CI
measures test-set sampling variance and says nothing about training variance. Recall SD across three seeds ranges from 0.07 (CNN) to 6.20 (CNN+BiLSTM) in our runs. Differences of
one to two points cannot be claimed from single runs.

**Use Cohen's h, not Cohen's d, for differences of proportions.** On 13k test articles a
difference can be statistically significant and practically negligible at once; our
significant comparisons all give h between 0.01 and 0.04, far below Cohen's 0.20 threshold
for a small effect.

**Publish per-article predictions, not only summary tables.** `results/predictions/` holds
one CSV per (architecture, seed) with uid, dataset, group, label and predicted probability.
Every prediction-derived table in the paper — performance, significance, ablation, stability,
per-dataset — is regenerated from these by `src/analyze.py` in seconds, with no GPU and no model
weights. The corpus-composition, leakage-audit and linear-baseline tables come from the released
notebook instead, since they need the corpora themselves. This is the check that would have
caught the arithmetic errors in our earlier draft.
