"""
Measure how separable a corpus is by publisher artifacts alone — no learning involved.

    python src/leakage_audit.py --csv corpus.csv --text-col text --label-col label

Run this before reporting any accuracy on WELFake, ISOT, or any corpus whose "real" class
was crawled from a single wire service. If a pattern matches a non-trivial share of the
documents at high purity, a model can reach that share of the corpus by string matching,
and the headline accuracy is not measuring what it appears to measure.

Source-aware splitting does NOT close this channel: the artifact travels inside the article
into whichever partition the article is assigned to.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Patterns observed in WELFake, ISOT and their derivatives. Extend for a new corpus:
# anything a publisher's workflow stamps onto the text is a candidate.
PATTERNS = {
    "reuters_dateline":   r"\([Rr]euters\)",
    "reuters_word":       r"\breuters\b",
    "featured_image_via": r"[Ff]eatured image via[^.]*",
    "getty":              r"\b[Gg]etty [Ii]mages\b",
    "photo_credit":       r"\b[Pp]hoto (?:credit|by)[^.]*",
    "twitter_embed":      r"pic\.twitter\.com/\S+",
    "ap_dateline":        r"\(AP\)",
    "read_more":          r"[Rr]ead more:?\s*http",
}


def audit(df, text_col="text", label_col="label", patterns=None):
    """Per-pattern coverage and purity. Purity is the share of matching documents
    belonging to a single class; anything above ~0.90 on a non-trivial count is a
    shortcut a model will find."""
    patterns = patterns or PATTERNS
    rows = []
    for name, pat in patterns.items():
        hit = df[text_col].astype(str).str.contains(pat, regex=True, na=False)
        n = int(hit.sum())
        if n == 0:
            rows.append(dict(artifact=name, documents=0, share_pct=0.0,
                             purity_pct=np.nan, predicts=None))
            continue
        fake_rate = df.loc[hit, label_col].mean()
        rows.append(dict(artifact=name, documents=n,
                         share_pct=round(n / len(df) * 100, 2),
                         purity_pct=round(max(fake_rate, 1 - fake_rate) * 100, 1),
                         predicts="fake" if fake_rate > .5 else "real"))
    A = pd.DataFrame(rows).sort_values("documents", ascending=False)

    combined = pd.Series(False, index=df.index)
    for pat in patterns.values():
        combined |= df[text_col].astype(str).str.contains(pat, regex=True, na=False)
    n_any = int(combined.sum())
    frac = n_any / len(df)
    purity = float(A.loc[A.documents > 0, "purity_pct"].mean()) / 100 if n_any else np.nan
    return A, dict(documents_with_any=n_any, share=frac, mean_purity=purity)


def headline_arithmetic(frac, purity, targets=(0.95, 0.92, 0.90, 0.88)):
    """Given a shortcut of this size and purity, what true skill on the REMAINDER does
    each headline accuracy actually require?"""
    return pd.DataFrame([
        dict(headline_pct=round(t * 100, 1),
             required_on_remainder_pct=round((t - frac * purity) / (1 - frac) * 100, 1))
        for t in targets])


def scrub(df, text_col="text", patterns=None):
    """Remove the artifacts in place. Blunt by design: this also removes genuine
    stylistic signal, and the two cannot be separated. Treat scrubbed results as the
    conservative estimate."""
    patterns = patterns or PATTERNS
    out = df.copy()
    for pat in patterns.values():
        out[text_col] = out[text_col].astype(str).str.replace(pat, " ", regex=True)
    out[text_col] = out[text_col].str.replace(r"\s+", " ", regex=True).str.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--out", default=None, help="write the audit table here")
    ap.add_argument("--write-scrubbed", default=None, help="write a scrubbed copy here")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    A, s = audit(df, a.text_col, a.label_col)
    print(f"corpus: {len(df):,} documents, {df[a.label_col].mean()*100:.1f}% positive\n")
    print(A.to_string(index=False))
    print(f"\n{s['documents_with_any']:,} documents ({s['share']*100:.1f}%) carry at least "
          f"one artifact, separable at ~{s['mean_purity']*100:.1f}% purity by string "
          f"matching alone.\n")

    if s["share"] > 0.01:
        print("With a shortcut of that size, each headline accuracy requires only this")
        print("much genuine skill on the artifact-free remainder:\n")
        print(headline_arithmetic(s["share"], s["mean_purity"]).to_string(index=False))

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        A.to_csv(a.out, index=False)
        print(f"\nwrote {a.out}")
    if a.write_scrubbed:
        scrub(df, a.text_col).to_csv(a.write_scrubbed, index=False)
        print(f"wrote {a.write_scrubbed}")


if __name__ == "__main__":
    main()
