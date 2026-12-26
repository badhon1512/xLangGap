"""Add the checkpoint contrast with the A+ grid extended by 1e-5 to Table 3.

Reads results/cluster/stats/alow_contrast_cg.json (alow_contrast_cg.py) and writes
paper/submission_v2/tables_sa/summary_cg_alow.tex: summary_cg.tex with one extra row under the checkpoint row and one
caption sentence. summary_cg.tex itself is not changed.
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
from pathlib import Path

ROOT = REPO_ROOT
SRC = ROOT / "paper/submission_v2/tables_sa/summary_cg.tex"
DST = ROOT / "paper/submission_v2/tables_sa/summary_cg_alow.tex"


def fmt(x: float) -> str:
    return f"{x:.2f}".replace("-", "$-$")


def cell(s: dict) -> str:
    txt = f"{fmt(s['point'])} {{\\scriptsize[{fmt(s['lo'])}, {fmt(s['hi'])}]}}"
    return f"\\textbf{{{txt}}}" if s["lo"] > 0 or s["hi"] < 0 else txt


def main() -> None:
    d = json.loads((ROOT / "results/cluster/stats/alow_contrast_cg.json").read_text(encoding="utf-8"))
    row = ("\\quad A\\textsuperscript{+} grid with $10^{-5}$ & "
           + " & ".join(cell(d[f]["contrast_extended_A"]) for f in ("gemma", "qwen", "xlmr", "muril")) + " \\\\")
    lines = SRC.read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("Checkpoint (A"))
    lines.insert(i + 1, row)
    t = "\n".join(lines) + "\n"
    old = "Extended conditions select the learning rate from $\\{2\\times10^{-5}, 10^{-4}, 3\\times10^{-4}\\}$."
    assert t.count(old) == 1
    t = t.replace(old, old + " \\emph{A\\textsuperscript{+} grid with $10^{-5}$}: A\\textsuperscript{+} also "
                  "considers $10^{-5}$ (Appendix~\\ref{app:repro}).")
    DST.write_text(t, encoding="utf-8")
    print(row)
    print("wrote", DST)


if __name__ == "__main__":
    main()
