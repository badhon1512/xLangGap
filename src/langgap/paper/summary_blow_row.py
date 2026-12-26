"""Table 3 with the checkpoint contrast when both grids are extended by 1e-5.

Reads results/cluster/stats/blow_contrast_cg.json (blow_contrast_cg.py) and writes
paper/submission_v2/tables_sa/summary_cg_blow.tex: summary_cg.tex with one extra row under the checkpoint row and one
caption sentence. summary_cg.tex and summary_cg_alow.tex are not changed.
"""
from __future__ import annotations

import json
from pathlib import Path

from langgap.paper.summary_alow_row import ROOT, SRC, cell

DST = ROOT / "paper/submission_v2/tables_sa/summary_cg_blow.tex"


def main() -> None:
    d = json.loads((ROOT / "results/cluster/stats/blow_contrast_cg.json").read_text(encoding="utf-8"))
    row = ("\\quad Grids with $10^{-5}$ & "
           + " & ".join(cell(d[f]["contrast_extended_both"]) for f in ("gemma", "qwen", "xlmr", "muril")) + " \\\\")
    lines = SRC.read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("Checkpoint (A"))
    lines.insert(i + 1, row)
    t = "\n".join(lines) + "\n"
    old = "Extended conditions select the learning rate from $\\{2\\times10^{-5}, 10^{-4}, 3\\times10^{-4}\\}$."
    assert t.count(old) == 1
    t = t.replace(old, old + " \\emph{Grids with $10^{-5}$}: A\\textsuperscript{+} and B\\textsuperscript{+} also "
                  "consider $10^{-5}$ (Appendix~\\ref{app:repro}).")
    bt = "BT: back-translated English."
    assert t.count(bt) == 1
    t = t.replace(bt, "\\emph{Target vs.\\ BT English}: gap on the target-language text minus gap on its back-translation "
                  "into English (Appendix~\\ref{app:bt}).")
    note = "$^\\dagger$MuRIL does not train under A."
    assert t.count(note) == 1
    t = t.replace(note, note + " Rows use separate bootstrap draws; bold intervals are unadjusted.")
    DST.write_text(t, encoding="utf-8")
    print(row)
    print("wrote", DST)


if __name__ == "__main__":
    main()
