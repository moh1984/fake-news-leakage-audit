# A leakage-audited comparison of neural architectures for fake news detection

A cross-dataset evaluation protocol, and a negative result.

Companion repository for the article published in *Bulletin of Electrical Engineering and
Informatics*, Vol. 15, No. 6, December 2026, pp. 5514–5531,
[doi:10.11591/eei.v15i6.12782](https://doi.org/10.11591/eei.v15i6.12782). The article is open
access under the CC BY-SA licence and a copy is in
[`docs/`](docs/Alkhazaleh2026_BEEI_leakage-audited-comparison.pdf). All released results are
reproducible from the code here together with the public source corpora documented below;
nothing is quoted from a run we cannot reproduce.

---

## Summary of findings

**1. A third of the corpus is separable without learning.** Five publisher artifacts —
Reuters datelines, image-credit lines, embedded tweet URLs — appear in 31,701 of the 96,626
documents collected (32.8%, measured before deduplication) and predict the label at
~99.7% purity by string matching alone. They
survive ordinary preprocessing and they are *inside the text*, so source-aware splitting
does not remove them. Between four and seven points of any accuracy reported on WELFake
without scrubbing is attributable to these patterns.

**2. Fake articles are duplicated fifteen times more often than real ones.** 22.3% of
WELFake's fake class are exact duplicates against 1.4% of its real class. Under a random
split this leaks one class preferentially and inflates recall specifically.

**3. After both channels are mitigated, no robust separation between the architectures is
detected.** Seven variants, three seeds each, one protocol:

| Architecture | Pooled acc | Macro acc | Without WELFake | Recall SD |
|---|---|---|---|---|
| CNN only | 89.30 ± 0.16 | 77.86 ± 0.82 | 71.55 ± 0.51 | 0.07 |
| BiLSTM only | 89.27 ± 0.17 | 79.00 ± 0.73 | 72.70 ± 0.41 | 2.28 |
| BiLSTM + additive attn [27] | 89.02 ± 0.47 | 79.12 ± 1.19 | 72.21 ± 1.13 | 3.28 |
| CNN + BiLSTM (no attention) | 88.13 ± 0.27 | 76.96 ± 1.07 | 69.92 ± 1.61 | 6.20 |
| CNN + BiLSTM + dot-product attn | 88.98 ± 0.79 | 77.57 ± 1.82 | 71.08 ± 1.33 | 3.41 |
| CNN + UniLSTM + additive attn | 88.70 ± 0.26 | 77.57 ± 1.02 | 71.36 ± 0.50 | 1.97 |
| CNN + BiLSTM + additive attn | 88.69 ± 0.17 | 77.43 ± 0.71 | 71.02 ± 0.33 | 3.50 |

The three single-branch models lead. The spread between the macro-averaged accuracies is
2.16 points, smaller than the 2.63 expected from seed variation alone, and no pairwise
difference in macro-averaged accuracy reaches significance under a Welch test on the
seed-level values. The few significant differences on pooled accuracy, including every
significant McNemar comparison, carry Cohen's h below 0.04 — statistically significant but
practically negligible.

With three seeds the design has limited power to detect small differences. This is an
**absence of detected separation, not evidence of equivalence.**

**4. A linear classifier is within 1.25 points of the best neural model.** A TF-IDF logistic
regression fitted in 77 seconds on CPU reaches 88.05% pooled, against 89.30% for the best
neural architecture and 88.69% for the hybrid our earlier draft proposed. One linear model per
dataset gives a macro average of **81.10%**, higher than any neural macro average here, and
beats all seven architectures on LIAR (59.05 against the best neural result, 57.97) and on
FakeNewsNet (78.32 against 73.43). The neural models lead only on WELFake, by 0.82 points, at
roughly fourteen times the per-model training cost. The LIAR result also settles an
interpretation: the failure there is a property of the data, not of neural capacity.

**5. Stability separates the architectures where accuracy does not.** CNN reproduces its
recall to ±0.07 points across seeds. The composite models swing by up to 6.2 points in
recall and 4.7 in specificity. A model whose operating point moves twelve points with the
random seed is not deployable at a fixed threshold, whatever its mean accuracy.

**6. The pooled number is not measuring what it appears to.** WELFake is 72.5% of the test
set and contributes 69.59 of the 89.30 pooled accuracy points. Remove it and accuracy falls
to 71.55%. On LIAR, every architecture and seed we ran gives an AUC between 0.57 and 0.59, and
thresholded accuracy averages 56.29% across all 21 runs against a 55.86% majority baseline — a
lift of under half a point. The convolutional baseline the article reports in detail sits
**below** that baseline, at 55.44 ± 0.82% for a lift of −0.42. The models learn essentially
nothing there, and the pooled figure hides it completely.

---

## What changed relative to the submitted manuscript

The published article is a substantial revision of the submitted manuscript, including
retraction of our own central claim. See [`docs/CHANGES.md`](docs/CHANGES.md) for the full
list. The largest items:

- The submitted version reported the hybrid model outperforming CNN by 3.9 points and
  BiLSTM by 6.8. **Neither reproduces.** Measured across three seeds the differences are
  under one point and not significant, with the ordering reversed in places.
- Six numerical inconsistencies in the submitted tables have been corrected, including a
  confusion matrix implying 96.6% accuracy where the text reported 92.2%, and a dataset
  table whose fake column summed to 982 more than its stated total.
- The claim of five-fold cross-validation has been withdrawn; it was never run.
- The claim of temporal ordering in the split has been withdrawn; no corpus carries usable
  timestamps.

---

## Repository layout

```
src/analyze.py                  rebuild the prediction-derived tables (CPU, seconds)
src/leakage_audit.py            measure publisher-artifact separability on any corpus
src/verify_tables.py            check a manuscript or letter .docx against the CSVs
src/verify_docs.py              check this README, PROTOCOL and CHANGES against the same CSVs
src/make_figures.py             regenerate all nine figures from results/
src/figures_results.py          the three figure generators make_figures.py calls
src/figures_baselines_and_protocol.py
src/figures_architecture_and_confusion.py
notebooks/reproduction.ipynb    the full training pipeline, Kaggle-ready
notebooks/*_cell.py             the individual notebook cells, kept reviewable as plain Python
docs/PROTOCOL.md                the evaluation protocol in reproducible detail
docs/CHANGES.md                 what changed from the submitted manuscript, and why
docs/Alkhazaleh2026_BEEI_leakage-audited-comparison.pdf    the published article
results/split_assignments.csv   per-article partition, the check on the leakage claims
results/predictions/            per-article predictions, one CSV per (architecture, seed)
results/tables/                 generated tables
results/histories/              per-run training logs: epochs, wall-clock time, latency
```

The manuscript and the response letter are not redistributed here; `verify_tables.py` takes a
path to either.

## Reproducing the analysis

No GPU required. The tables in the paper come from the prediction files, not from
re-training:

```bash
pip install -r requirements.txt
python src/analyze.py --preds results/predictions --out results/tables
python src/make_figures.py          # regenerates all nine figures into figures/
python src/verify_docs.py           # checks the prose in this repository
```

All three run from a clone with no arguments and no GPU. They were verified on a copy of this
repository with the original checkout removed from the filesystem, after an absolute path left
in one figure script made an earlier check pass on the author's machine and fail everywhere
else.

Each prediction file carries `uid, dataset, domain, group, label, prob, model, seed`. Any
statistic we did not think to report can be computed from them.

To check that the manuscript matches these files rather than a stale copy of them:

```bash
$ python src/verify_tables.py path/to/manuscript.docx .
```

This compares every numeric cell in every table against the generated CSVs, flags any two tables
with identical bodies, and checks the response letter against the manuscript: every figure it
quotes, every table and section it points to, the architecture count, and one contradiction we
kept re-introducing (asserting that no difference is significant and then describing the
significant ones). The last check exists because the two documents are submitted together and read
together: three numbers we had corrected in the manuscript were still asserted in the letter. We added it after a copy/paste error replaced the corpus table
with a duplicate of the results table — an error that every targeted check missed, because each
check only looked for what it already expected to find.

## Reproducing the training

`notebooks/reproduction.ipynb` runs end to end on a Kaggle notebook with a single T4.
Attach WELFake, LIAR and GloVe 840B-300d from the Kaggle dataset catalogue; FakeNewsNet
(`KaiDMML/FakeNewsNet`) and the Constraint@AAAI2021 COVID-19 corpus
(`diptamath/covid_fake_news`) are downloaded from their own repositories by the notebook.
Full corpus preparation takes about ten minutes; the seven architectures at three seeds take
4.10 GPU-hours.

The notebook asserts rather than assumes. It fails loudly if a corpus is missing, if any
group crosses a partition boundary, or if the per-domain accuracies do not reconstruct the
pooled figure — the last of which is a check the submitted manuscript would not have passed.

---

## Limitations

- **English only.** No claim is made about other languages.
- **Text only.** No social context, propagation, or images.
- **FakeNewsNet is titles, not articles.** The public release ships URLs; many are dead. Its
  143-article test slice carries a seed SD of 2.5–5.3 points and no per-dataset claim should
  be made from it.
- **Tier-2 source isolation is weak on WELFake.** 1.03 articles per group means the split
  approximates a random one on 72% of the corpus. Artifact scrubbing is what protects that
  portion; see [`docs/PROTOCOL.md`](docs/PROTOCOL.md) §5.
- **Scrubbing is blunt.** It removes genuine stylistic signal along with the shortcut, and
  we cannot separate the two. Our numbers are the conservative estimate.
- **This is a cross-dataset, not a cross-domain, evaluation.** Every corpus appears in training;
  leave-one-dataset-out transfer is unmeasured.
- **Source isolation is not complete.** See the WELFake note below; the three leakage channels are
  mitigated, not eliminated.
- **A negative result is not proof of absence.** We detect no robust separation between seven
  architectures *on this corpus under this protocol*, with three seeds each. That is an absence
  of detected separation, not evidence of equivalence; a larger or better-matched corpus, or
  more seeds, might separate them.

## Citation

```bibtex
@article{Alkhazaleh2026,
  author  = {Alkhazaleh, Mohammad and Baklizi, Mahmoud and Alzghoul, Musab and Al Sardy, Loui},
  title   = {A leakage-audited comparison of neural architectures for fake news detection:
             a cross-dataset evaluation},
  journal = {Bulletin of Electrical Engineering and Informatics},
  volume  = {15},
  number  = {6},
  pages   = {5514--5531},
  month   = dec,
  year    = {2026},
  issn    = {2302-9285},
  doi     = {10.11591/eei.v15i6.12782}
}
```

See also `CITATION.cff`. If you use the protocol rather than the results, `docs/PROTOCOL.md` is
the part worth citing.

## License

MIT for the code (see `LICENSE`). The published article is open access under CC BY-SA. The
four corpora retain their original licences and are not redistributed here; the notebook
fetches them from their sources.

