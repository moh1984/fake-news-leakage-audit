# ============================================================================
# SESSION RESTORE — run once, immediately after the CONFIG cell, in a NEW session.
#
# Copies the prediction and history files from your saved notebook version into
# /kaggle/working, so that train_one_v2 skips the eighteen runs already completed
# instead of retraining them. Without this, re-running the RERUN cell would cost
# four GPU-hours to reproduce work you already have.
#
# Prerequisite: Add Input -> "Your Work" -> Notebooks -> select your saved version.
# ============================================================================
import shutil
from pathlib import Path

src = None
for cand in Path("/kaggle/input").glob("*"):
    if (cand / "preds").exists() or list(cand.glob("preds/*.csv")):
        src = cand
        break

if src is None:
    print("No previous notebook output found under /kaggle/input.")
    print("Attach it via  Add Input -> Your Work -> Notebooks  and re-run this cell.")
    print("Without it, Part A of the final cell will retrain from scratch (~4 GPU-hours);")
    print("Part B (the linear baseline) does not need it and will work either way.")
else:
    print(f"found previous output at {src}")
    n = 0
    for sub in ["preds", "models", "tables"]:
        s = src / sub
        if not s.exists():
            continue
        (OUT / sub).mkdir(parents=True, exist_ok=True)
        for f in s.glob("*"):
            if f.is_file():
                shutil.copy(f, OUT / sub / f.name)
                n += 1
    preds = sorted((OUT / "preds").glob("*__v2.csv"))
    print(f"restored {n} files, of which {len(preds)} are v2 prediction files")
    got = {}
    for f in preds:
        got.setdefault(f.name.split("__")[0], []).append(f.name.split("__")[1])
    for k in sorted(got):
        print(f"   {k:24s} seeds {sorted(got[k])}")
    if len(preds) < 18:
        print(f"\nWarning: expected 18, found {len(preds)}. The missing runs will be retrained.")
    else:
        print("\nAll eighteen runs present — train_one_v2 will skip them.")
