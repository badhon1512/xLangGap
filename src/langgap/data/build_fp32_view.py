"""Build ~/acling_fp32view: a results tree in which the decoder runs are the FP32-master-weight reruns.

Layout: results/cluster/<scope>/<cond>/<locale>/<family>. For Gemma and Qwen3 every family directory links to the
FP32 run (results/cluster/fp32/<cond>/... for the full scope, results/cluster/fp32/<scope>/<cond>/... otherwise);
if no FP32 run exists, the directory is left out (never a bf16 fallback), so analyses skip it. Encoder families
(xlmr, muril) link to the original runs, which were trained in float32. tfidf links unchanged; stats is a new empty
directory. src, data, configs, cluster, artifacts are linked; run the analyses with LANGGAP_ROOT=~/acling_fp32view
so they read this tree. Rerun to refresh after more FP32 runs finish.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

SRC = Path.home() / "acling"
VIEW = Path.home() / "acling_fp32view"
DECODERS = {"gemma", "qwen"}
ENCODERS = {"xlmr", "muril"}
SCOPES = ["full", "lc25", "lc50", "delex"] + [f"q_{l}_{k}" for l in
          ["bn-BD", "hi-IN", "kn-IN", "ml-IN", "ta-IN", "te-IN", "ur-PK"] for k in ("clean", "control")]


def link(target: Path, name: Path) -> None:
    name.parent.mkdir(parents=True, exist_ok=True)
    if name.is_symlink() or name.exists():
        name.unlink()
    name.symlink_to(target, target_is_directory=True)


def main() -> None:
    res = VIEW / "results/cluster"
    if res.exists():
        shutil.rmtree(res)
    res.mkdir(parents=True)
    (res / "stats").mkdir()
    link(SRC / "results/cluster/tfidf", res / "tfidf")
    for d in ("src", "data", "configs", "cluster", "artifacts"):
        if (SRC / d).exists():
            link(SRC / d, VIEW / d)
    n_dec = n_enc = n_missing = 0
    for scope in SCOPES:
        bf = SRC / "results/cluster" / scope
        fp = SRC / "results/cluster/fp32" / ("" if scope == "full" else scope)
        conds = set()
        for base in (bf, fp):
            if base.exists():
                conds |= {p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith(("fp32", "delex", "lc", "q_"))}
        for cond in sorted(conds):
            locs = set()
            for base in (bf / cond, fp / cond):
                if base.exists():
                    locs |= {p.name for p in base.iterdir() if p.is_dir()}
            for loc in sorted(locs):
                for fam in sorted(DECODERS | ENCODERS):
                    target = (fp if fam in DECODERS else bf) / cond / loc / fam
                    if target.exists():
                        link(target, res / scope / cond / loc / fam)
                        n_dec += fam in DECODERS
                        n_enc += fam in ENCODERS
                    elif fam in DECODERS and (bf / cond / loc / fam).exists():
                        n_missing += 1
    print(f"view at {VIEW}: decoder runs linked to fp32 {n_dec}, encoder runs {n_enc}, decoder settings without fp32 {n_missing}")


if __name__ == "__main__":
    main()
