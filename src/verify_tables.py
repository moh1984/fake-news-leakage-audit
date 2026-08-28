"""
Cross-check every numeric cell in the manuscript tables against the repository CSVs.

Written after a copy/paste error replaced the corpus-composition table with a copy of the
per-dataset results table, which passed every targeted check because each check only looked
for what it already expected to find. This script does the opposite: it takes the tables as
they are, works out which repository file each one should correspond to, and reports every
mismatch.

    python verify_tables.py <manuscript.docx> <repo_root>
"""
import re
import sys
from pathlib import Path

import docx
import pandas as pd


def norm(s):
    """Strip formatting so '96.06 ± 0.13' and '96.06' compare on the leading number."""
    s = str(s).strip().replace("\u00b1", "±").replace("\u2212", "-")
    return re.sub(r"\s+", " ", s)


def lead(s):
    m = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", norm(s))
    return float(m.group().replace(",", "")) if m else None


def grid(t):
    return [[norm(c.text) for c in r.cells] for r in t.rows]


def check(name, table, expected, tol=0.005):
    """expected: list of rows, each a list of (label, value) — value None means skip."""
    g = grid(table)
    bad = []
    for ri, row in enumerate(expected):
        if ri >= len(g):
            bad.append(f"row {ri} missing from the document"); continue
        for ci, want in enumerate(row):
            if want is None or ci >= len(g[ri]):
                continue
            got = g[ri][ci]
            if isinstance(want, str):
                if norm(want).lower() not in got.lower():
                    bad.append(f"r{ri}c{ci}: expected '{want}', found '{got}'")
            else:
                v = lead(got)
                if v is None or abs(v - want) > tol:
                    bad.append(f"r{ri}c{ci}: expected {want}, found '{got}'")
    print(f"\n{name}: {'OK' if not bad else str(len(bad)) + ' MISMATCH(ES)'}")
    for b in bad:
        print("   ", b)
    return not bad


def flat(path):
    d = docx.Document(path)
    out = [p.text for p in d.paragraphs]
    for t in d.tables:
        for r in t.rows:
            for c in r.cells:
                out.append(c.text)
    return "\n".join(out)


def check_letter(doc, repo):
    """A response letter and its manuscript are read together, so they must agree.

    Every figure the letter quotes should be findable in the manuscript, with one class of
    exception: the letter also describes errors in the *submitted* version, and those numbers
    are deliberately absent from the revision. Those are listed explicitly rather than
    pattern-matched, so that a new stale number cannot hide among them.
    """
    letter = repo / "docs" / "response_letter.docx"
    if not letter.exists():
        print("\nResponse letter: not in the repository, skipped")
        return True
    M, L = flat(doc), flat(letter)

    # figures quoted when describing the SUBMITTED version, correctly absent from the revision
    HISTORICAL = {"92,771", "13,916", "47,012", "47,994", "96.6%", "91.5%", "90.6%",
                  "92.2%", "65,793", "101.1%", "982", "36.3%", "88.5%", "3.9", "6.8", "3.1"}

    bad = []
    for tok in set(re.findall(r"\d[\d,]*\.\d+%?|\d{2,3},\d{3}", L)):
        if tok in HISTORICAL or tok.rstrip("%") in M or tok in M:
            continue
        bad.append(tok)
    print(f"\nResponse letter vs manuscript: "
          f"{'OK' if not bad else str(len(bad)) + ' figure(s) not found in the manuscript'}")
    for b in sorted(bad):
        i = L.find(b)
        print(f"    {b}: ...{L[max(0, i - 80):i + 60]}")

    cited = {int(x) for x in re.findall(r"Table (\d+)", L)}
    present = {int(x) for x in re.findall(r"^Table (\d+)\.", M, re.M)}
    missing = sorted(cited - present)
    if missing:
        print(f"    letter cites Table(s) {missing}, which the manuscript does not define")
        bad.append("table refs")

    # every subsection the letter points to must exist as a heading
    heads = {h for h in re.findall(r"^(\d(?:\.\d)+)\.", M, re.M)}
    refs = {x.rstrip(".") for x in re.findall(r"Section[s]? (\d(?:\.\d)+)", L)}
    absent = sorted(r for r in refs if r not in heads)
    if absent:
        print(f"    letter points to Section(s) {absent}, absent from the manuscript")
        bad.append("section refs")

    # counts that go stale whenever a variant is added to the study.
    # Matched loosely on purpose: earlier versions of this check looked for specific
    # phrasings ("all six architectures", "the six architectures") and missed
    # "six neural architectures" and a bare "six architectures over the same embeddings".
    N_ARCH = 7
    WORD = {4: "four", 5: "five", 6: "six"}
    for doc_name, text in (("letter", L), ("manuscript", M)):
        for n, w in WORD.items():
            if n >= N_ARCH:
                continue
            hits = re.findall(rf"\b{w}\b[^.]{{0,45}}?architectur\w*", text)
            hits += re.findall(rf"ranks? \w+ of (?:the )?{w}\b", text)
            if hits:
                print(f"    {doc_name} says {hits[0]!r}; the study compares {N_ARCH}")
                bad.append("architecture count")

    # unqualified absolutes about the architecture result. The study finds no significant
    # difference in MACRO-averaged accuracy; a few pooled-accuracy differences do survive
    # correction, so any sweeping "no differences" or "entirely" claim contradicts the paper.
    for doc_name, text in (("letter", L), ("manuscript", M)):
        for pat in (r"removes the architectural differences entirely",
                    r"no differences? (?:at all|whatsoever)",
                    r"architectures are identical",
                    r"eliminat\w+ (?:the )?architectural differences"):
            if re.search(pat, text, re.I):
                print(f"    {doc_name} makes an unqualified claim matching {pat!r}")
                bad.append("absolute claim")

    # internal notes-to-self that must not reach the editor
    TODO = [r"[Tt]he authors should (verify|confirm|check)",
            r"\bTODO\b", r"\bFIXME\b", r"to be (inserted|added|confirmed) before",
            r"\[insert ", r"we still need to"]
    for pat in TODO:
        m = re.search(pat, L)
        if m:
            i = m.start()
            print(f"    letter contains an internal note: ...{L[max(0,i-40):i+70]!r}")
            bad.append("internal note")

    # stale cross-references: a response that describes another response's content
    # can outlive the wording it summarises. These pairs must not co-occur.
    CONTRADICTORY = [
        ("have and have not been individually verified", "Every entry has now been checked"),
        ("at proof stage", "Every entry has now been checked"),
        ("we did not run it", "we fine-tuned transformer baselines"),
    ]
    for a, b in CONTRADICTORY:
        if a in L and b in L:
            print(f"    letter contains both {a!r} and {b!r}, which contradict")
            bad.append("stale cross-reference")

    # a claim and its own counter-claim in the same breath
    if re.search(r"no pairwise difference is significant\.\s*The differences that survive", L):
        print("    letter asserts no significant difference, then describes significant ones")
        bad.append("significance contradiction")
    return not bad


def main():
    doc = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).resolve().parents[1] / "docs" / "manuscript.docx"
    repo = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1]
    d = docx.Document(doc)
    T = d.tables
    ok = True

    comp = pd.read_csv(repo / "results/tables/dataset_composition.csv", index_col=0)
    exp = [["Dataset", "Articles", "Real", "Fake", "Mean tokens", "Domain"]]
    for ds in ["WELFake", "LIAR", "COVID-19", "FakeNewsNet", "Combined"]:
        r = comp.loc[ds]
        exp.append([ds, float(r.Total), float(r.Real), float(r.Fake), float(r.AvgLen), None])
    ok &= check("Table 3  corpus composition", T[3], exp, tol=0.51)

    aud = pd.read_csv(repo / "results/tables/leakage_audit.csv")
    aud = aud[aud.docs > 100].sort_values("docs", ascending=False)
    exp = [["Artifact", "Documents", "Share", "Purity", None]]
    for _, r in aud.iterrows():
        exp.append([None, float(r.docs), float(r.pct), float(r.purity), r.predicts])
    ok &= check("Table 4  leakage audit", T[4], exp, tol=0.06)

    perf = pd.read_csv(repo / "results/tables/table_performance.csv", index_col=0)
    order = ["cnn_only", "bilstm_only", "bilstm_additive", "cnn_bilstm",
             "cnn_bilstm_dotprod", "cnn_unilstm_additive", "cnn_bilstm_additive"]
    exp = [["Architecture", "Accuracy", "Macro", "Recall", "Specificity", "F1"]]
    for m in order:
        r = perf.loc[m]
        exp.append([None, r.accuracy_mean, r.macro_mean, r.recall_mean,
                    r.specificity_mean, r.f1_mean])
    ok &= check("Table 6  performance", T[6], exp)

    sl = pd.read_csv(repo / "results/tables/slices_cnn_only.csv")
    exp = [["Dataset", "Share", "Accuracy", "Majority", "Lift", "AUC", "Contribution"]]
    for ds in ["WELFake", "COVID-19", "FakeNewsNet", "LIAR", "Pooled"]:
        r = sl[sl.dataset == ds].iloc[0]
        exp.append([ds, r.share, r.acc, r.maj, r.lift, r.auc, r.contrib])
    ok &= check("Table 7  per-dataset decomposition", T[7], exp, tol=0.0051)

    ab = pd.read_csv(repo / "results/tables/table_ablation.csv")
    exp = [["Ablation", "Accuracy", "Macro", None, "Welch", "Recall"]]
    for _, r in ab.iterrows():
        exp.append([None, r.accuracy, r.macro,
                    None if pd.isna(r.delta_macro) else float(r.delta_macro),
                    None if pd.isna(r.welch_p) else float(r.welch_p),
                    float(r.recall_sd)])
    ok &= check("Table 8  ablation", T[8], exp, tol=0.0051)

    lin = pd.read_csv(repo / "results/tables/linear_baseline.csv")
    def get(tag, col="acc"):
        row = lin[lin.setting.str.strip() == tag]
        return float(row.iloc[0][col]) if len(row) else None
    exp = [["Configuration", "WELFake", "COVID-19", "FakeNewsNet", "LIAR", None],
           ["Majority", 54.51, 53.05, 56.64, 55.86, None],
           ["Linear, one pooled", get("-> on WELFake"), get("-> on COVID-19"),
            get("-> on FakeNewsNet"), get("-> on LIAR"), None],
           ["Linear, one model per", get("WELFake (own model)"), get("COVID-19 (own model)"),
            get("FakeNewsNet (own model)"), get("LIAR (own model)"), None]]
    ok &= check("Table 10  linear baseline", T[10], exp, tol=0.011)

    # duplicate-table detector: the failure mode that started this
    print("\nDuplicate-table check:")
    sigs = {}
    for i, t in enumerate(T):
        if len(t.rows) < 3:
            continue
        s = "|".join("".join(r) for r in grid(t)[1:])
        if s in sigs:
            print(f"    tables {sigs[s]} and {i} are IDENTICAL"); ok = False
        sigs[s] = i
    else:
        print("    no two tables have identical bodies")

    ok &= check_letter(doc, repo)

    print("\n" + ("ALL CHECKS PASSED" if ok else "MISMATCHES FOUND — see above"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
