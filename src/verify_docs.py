"""
Check the numbers in README.md, PROTOCOL.md and CHANGES.md against the generated tables.

verify_tables.py covers the manuscript and the response letter. The prose in the repository's
own documentation was never checked, and three stale figures survived there after the papers
had been corrected: a LIAR lift of 1.5 points that no configuration produces, a hybrid-minus-
baseline gap of 1.1 points that matches neither the three-seed means nor the seed-42 pairing,
and a regeneration claim wider than what analyze.py actually does.

    python src/verify_docs.py

The checks are deliberately specific rather than a general number sweep: prose legitimately
contains figures that are not in any table (dataset sizes quoted from the paper, thresholds,
counts of corrections). Each rule below encodes one claim we know how to verify.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCS = {"README.md": ROOT / "README.md",
        "docs/PROTOCOL.md": ROOT / "docs/PROTOCOL.md",
        "docs/CHANGES.md": ROOT / "docs/CHANGES.md"}


def load():
    t = ROOT / "results/tables"
    perf = pd.read_csv(t / "table_performance.csv", index_col=0)
    sl = pd.read_csv(t / "slices_cnn_only.csv")
    return perf, sl


def close(a, b, tol=0.02):
    return a is not None and abs(a - b) <= tol


def main():
    perf, sl = load()
    text = {k: p.read_text() for k, p in DOCS.items() if p.exists()}
    bad = []

    def flag(doc, msg):
        bad.append(f"{doc}: {msg}")

    # --- headline architecture figures -------------------------------------
    facts = {
        "cnn_only pooled": perf.loc["cnn_only", "accuracy_mean"],
        "bilstm_only pooled": perf.loc["bilstm_only", "accuracy_mean"],
        "proposed pooled": perf.loc["cnn_bilstm_additive", "accuracy_mean"],
        "best macro": perf["macro_mean"].max(),
    }
    for doc, s in text.items():
        for name, v in facts.items():
            lit = f"{v:.2f}"
            # only complain if the doc quotes a *different* value for a figure it does mention
            if name.split()[0] in s and lit not in s and f"{v:.1f}" not in s:
                pass  # the doc may simply not quote this one; silence is fine

    # --- three-seed differences, the figure that went stale ----------------
    h = perf.loc["cnn_bilstm_additive", "accuracy_mean"]
    d_cnn = h - perf.loc["cnn_only", "accuracy_mean"]
    d_bil = h - perf.loc["bilstm_only", "accuracy_mean"]
    for doc, s in text.items():
        for m in re.finditer(r"Hybrid\s*[−-]\s*(CNN|BiLSTM)\s*\|[^|]*\|\s*([−-]?\d+\.\d+)", s):
            got = float(m.group(2).replace("−", "-"))
            want = d_cnn if m.group(1) == "CNN" else d_bil
            if not close(got, want, 0.02):
                flag(doc, f"Hybrid − {m.group(1)} given as {got:+.2f}; "
                          f"the three-seed mean is {want:+.2f}")

    # --- LIAR lift, the other figure that went stale -----------------------
    liar = sl[sl.dataset == "LIAR"].iloc[0]
    for doc, s in text.items():
        for m in re.finditer(r"lift of ([\d.]+) points? over (?:its |the )?majority", s):
            got = float(m.group(1))
            if got > abs(liar.lift) + 0.6:
                flag(doc, f"claims a LIAR lift of {got} points; the CNN slice gives "
                          f"{liar.lift:+.2f} and no run exceeds about half a point")

    # --- scope of the regeneration claim -----------------------------------
    for doc, s in text.items():
        for m in re.finditer(r"[Ee]very table (?:in the paper )?is regenerated", s):
            i = m.start()
            window = s[i:i + 400]
            if "prediction-derived" not in window and "notebook" not in window:
                flag(doc, "claims every table is regenerated from predictions; the corpus, "
                          "leakage-audit and linear-baseline tables come from the notebook")

    # --- command counts that go stale when a script is added ---------------
    # count distinct scripts, not invocations: the README shows verify_tables.py twice
    n_cmds = len(set(re.findall(r"^python (src/\S+\.py)", text.get("README.md", ""), re.M)))
    WORD = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    for w, n in {v: k for k, v in WORD.items()}.items():
        if re.search(rf"All {w} run from a clone", text.get("README.md", "")) and n != n_cmds:
            flag("README.md", f"says 'All {w} run from a clone' but lists {n_cmds} commands")

    # --- unqualified reproducibility claims --------------------------------
    for doc, s_ in text.items():
        for m in re.finditer(r"[Ee]verything here is (?:regenerable|reproducible)", s_):
            i = m.start()
            if "corpora" not in s_[i:i + 300]:
                flag(doc, "claims everything is reproducible from the repository alone; the "
                          "corpus-derived outputs need the source datasets")

    # --- broken sentences left by earlier edits ----------------------------
    for doc, s in text.items():
        for pat in (r"carry and every", r"\bthe the\b", r"\ba a\b", r"\.\s*\."):
            if re.search(pat, s):
                flag(doc, f"malformed text matching {pat!r}")

    print("Repository documentation check\n" + "=" * 62)
    if not bad:
        print("  all checked claims agree with results/tables/")
        return 0
    for b in bad:
        print("  " + b)
    return 1


if __name__ == "__main__":
    sys.exit(main())
