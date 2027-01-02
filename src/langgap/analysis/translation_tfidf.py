"""Does translation alone cost English its lead? TF-IDF classifiers on machine-translated English (CPU only).

For each South Asian target, the main word and character TF-IDF pipelines (run_tfidf_grid.py, unchanged) are trained and
tested on back-translated English (bt: target text translated into English) and on round-trip English (rt: original
English translated into the target and back), both from NLLB-200. Predictions: results/cluster/tfidf_translation/.
Statistics (paired intent-stratified item bootstrap, B = 5000, means over the seven targets): original English minus the
target (en_target), minus bt (en_bt), minus rt (en_rt), and bt minus target; type-token ratio of the training split and
share of test items with a word form unseen in training, with the normalization of fig_complexity.py.
Outputs: results/cluster/stats/translation_tfidf.json, paper/submission_v2/tables_sa/translation_tfidf.tex
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from langgap.classical import run_tfidf_grid as grid
from langgap.paths import REPO_ROOT as ROOT
from langgap.stats import bootstrap_gaps as bg

OUT = ROOT / "results/cluster/tfidf_translation"
STATS = ROOT / "results/cluster/stats/translation_tfidf.json"
TEX = ROOT / "paper/submission_v2/tables_sa/translation_tfidf.tex"
SA, EN = grid.SOUTH_ASIAN, grid.EN


def run(job):
    grid.OUT = OUT
    if not (OUT / job[0] / f"{job[1]}_{job[2]}.jsonl").exists():
        grid.run(job)


def word_stats(path) -> dict[str, float]:
    from langgap.paper.fig_complexity import normalize
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    train = [w for r in rows if r["partition"] == "train" for w in normalize(r["utt"]).split()]
    vocab = set(train)
    test = [normalize(r["utt"]).split() for r in rows if r["partition"] == "test"]
    return {"ttr": len(vocab) / len(train), "unseen_items": 100 * float(np.mean([any(w not in vocab for w in t) for t in test]))}


def main() -> None:
    jobs = [(k, f, l, f"data/processed/massive8_{k}/{l}.jsonl") for k in ("bt", "rt") for f in ("word", "char") for l in SA]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run, jobs))
    ref = bg.read(ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], np.random.default_rng(bg.SEED + 1240))
    n = len(ids)
    W = np.stack([np.ones(n)] + [np.bincount(r, minlength=n) for r in sc.samples]).astype(np.float32)
    G = np.eye(sc.k, dtype=np.float32)[sc.gold]
    g = W @ G

    def vec(path):
        p = sc.encode(bg.read(path))
        P = np.zeros((n, sc.k), np.float32)
        P[np.flatnonzero(p >= 0), p[p >= 0]] = 1
        den = g + W @ P
        f1 = np.where(den > 0, 2 * (W @ (G * P)) / np.maximum(den, 1), 0.0)
        return 100 * (f1 * (g > 0)).sum(1) / (g > 0).sum(1)

    def stat(v):
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        return {"point": bg.R2(v[0]), "lo": bg.R2(lo), "hi": bg.R2(hi)}

    main_dir = ROOT / "results/cluster/tfidf/full"
    out: dict = {"scores": {}, "gaps": {}, "words": {}}
    for f in ("word", "char"):
        en = vec(main_dir / f"{f}_{EN}.jsonl")
        m = {"target": np.mean([vec(main_dir / f"{f}_{l}.jsonl") for l in SA], axis=0),
             **{k: np.mean([vec(OUT / k / f"{f}_{l}.jsonl") for l in SA], axis=0) for k in ("bt", "rt")}}
        out["scores"][f] = {"en": bg.R2(en[0]), **{k: bg.R2(v[0]) for k, v in m.items()}}
        out["gaps"][f] = {**{f"en_{k}": stat(en - v) for k, v in m.items()}, "bt_target": stat(m["bt"] - m["target"]),
                          "gap_minus_rt_cost": stat(m["rt"] - m["target"])}
    out["words"]["en"] = word_stats(ROOT / f"data/processed/massive8/{EN}.jsonl")
    for k, d in (("target", "massive8"), ("bt", "massive8_bt"), ("rt", "massive8_rt")):
        s = [word_stats(ROOT / f"data/processed/{d}/{l}.jsonl") for l in SA]
        out["words"][k] = {a: float(np.mean([x[a] for x in s])) for a in s[0]}
    STATS.write_text(json.dumps(out, indent=1), encoding="utf-8")

    f2 = lambda x: f"{x:.2f}".replace("-", "$-$")

    def cell(s):
        t = f"{f2(s['point'])} {{\\scriptsize[{f2(s['lo'])}, {f2(s['hi'])}]}}"
        return f"\\textbf{{{t}}}" if s["lo"] > 0 or s["hi"] < 0 else t
    words = lambda k: f"{out['words'][k]['ttr']:.3f} & {out['words'][k]['unseen_items']:.0f}"
    L = ["\\begin{table}[!htbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{@{}lllrr@{}}",
         "\\toprule", "Text & Word & Char. & TTR & Uns. \\\\", "\\midrule", f"Original English & -- & -- & {words('en')} \\\\"]
    for k, lab in (("target", "Target language"), ("bt", "Back-translated"), ("rt", "Round trip")):
        L.append(f"{lab} & {cell(out['gaps']['word'][f'en_{k}'])} & {cell(out['gaps']['char'][f'en_{k}'])} & {words(k)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Translated English trails original English although its word-form diversity is the same. Deficit against "
          "original English in Macro-F1 points for the main word and character TF-IDF classifiers, trained and tested on "
          "each text (means over the seven targets, item-only 95\\% intervals; bold intervals exclude zero), training "
          "type-token ratio (TTR), and share of test items with an unseen word form (Uns., \\%). "
          "The bootstrap draw differs from that of Table~\\ref{tab:core}.}",
          "\\label{tab:translation-tfidf}", "\\end{table}"]
    TEX.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=0).replace("\n", " "))


if __name__ == "__main__":
    main()
