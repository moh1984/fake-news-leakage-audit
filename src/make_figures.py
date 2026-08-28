"""
Regenerate every figure in the manuscript from the files in results/.

    python src/make_figures.py

Figures 1-4 are schematics of the architectures and the protocol; figures 5-9 are generated
from results/predictions/ and results/tables/. Keeping them scripted rather than drawn by hand
is what allows a number in a figure to be checked against the same source as the tables: an
earlier draft carried "500 tokens" in three architecture diagrams long after the protocol had
moved to 256, because the diagrams were images rather than code.

The three generator scripts in this directory are called in order:
    figures_architecture_and_confusion.py   Figures 3 and 7
    figures_results.py                      Figures 5, 6, 8, 9
    figures_baselines_and_protocol.py       Figures 1, 2, 4
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).parent
for script in ["figures_architecture_and_confusion.py",
               "figures_results.py",
               "figures_baselines_and_protocol.py"]:
    p = HERE / script
    if not p.exists():
        print(f"  missing: {script}"); continue
    print(f"running {script} ...")
    runpy.run_path(str(p), run_name="__main__")
print("\nAll figures regenerated. Compare any number in a figure against results/tables/.")
