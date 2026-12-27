"""Error analysis of target-only errors and the shared-learning-rate checkpoint contrast.

errors: for Gemma and Qwen3 under A+ and B+ (full splits, original grids, seeds 42-44), a target-only error is an
    (item, seed, language) where English is correct and the target is wrong. We report, pooled over the seven targets:
    - the share of target-only errors whose predicted intent lies in the gold scenario (MASSIVE scenario = label
      prefix), against the same share for English-only errors;
    - the share of target-only errors on items with an unseen target word / without unanimous judge approval,
      against the share of such items among all items;
    - the most frequent (gold, predicted) confusions;
    - example items: English correct in all seeds and the target wrong in all seeds, for both models under A+, in at
      least five of seven languages.
contrast: A+ minus B+ gap with one learning rate shared by all languages and both conditions (1e-4, seed 42), against
    the per-language selection of seed 42 (paired intent-stratified bootstrap).
Output: results/cluster/stats/error_analysis.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.analysis import shared_lr as sl  # noqa: E402

LANGS, EN = bg.SOUTH_ASIAN, bg.EN
FAMS = ("gemma", "qwen")


def words(u: str) -> list[str]:
    return u.casefold().split()


def load(loc: str):
    rows = [json.loads(x) for x in (bg.ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8")]
    return rows, {r["id"]: r for r in rows if r["partition"] == "test"}


def scen(label: str) -> str:
    return label.split("_", 1)[0]


def errors(sc, ids, labels) -> dict:
    bg.RUN_SEEDS = (42, 43, 44)
    unseen, flagged = {}, {}
    for loc in LANGS:
        rows, test = load(loc)
        vocab = {w for r in rows if r["partition"] == "train" for w in words(r["utt"])}
        unseen[loc] = np.array([any(w not in vocab for w in words(test[i]["utt"])) for i in ids])
        cids = set(bg.read(bg.ROOT / "results/cluster/tfidf" / f"q_{loc}_clean" / f"word_{EN}.jsonl"))
        flagged[loc] = np.array([i not in cids for i in ids])
    gold = sc.gold
    out: dict = {}
    allwrong: dict = {}
    for fam in FAMS:
        for cond in ("A_plus", "B_plus"):
            enc = {l: bg.encode_seeds(sc, bg.neural_preds("full", cond, l, fam)) for l in [EN, *LANGS]}
            ok = {l: enc[l] == gold[None, :] for l in enc}
            t_same = t_n = e_same = e_n = 0
            t_unseen = t_flag = 0
            base_unseen = base_flag = 0.0
            conf = Counter()
            for l in LANGS:
                tmask = ok[EN] & ~ok[l]            # seeds x items
                emask = ~ok[EN] & ok[l]
                tp = enc[l][tmask]
                tg = np.broadcast_to(gold, tmask.shape)[tmask]
                t_n += len(tp)
                t_same += sum(scen(labels[g]) == scen(labels[p]) for g, p in zip(tg, tp) if p >= 0)
                conf.update((labels[g], labels[p]) for g, p in zip(tg, tp) if p >= 0)
                ep = enc[EN][emask]
                eg = np.broadcast_to(gold, emask.shape)[emask]
                e_n += len(ep)
                e_same += sum(scen(labels[g]) == scen(labels[p]) for g, p in zip(eg, ep) if p >= 0)
                cols = np.nonzero(tmask)[1]
                t_unseen += unseen[l][cols].sum()
                t_flag += flagged[l][cols].sum()
                base_unseen += unseen[l].mean() / len(LANGS)
                base_flag += flagged[l].mean() / len(LANGS)
                if cond == "A_plus":
                    allwrong.setdefault(l, []).append(ok[EN].all(0) & (~ok[l]).all(0))
            out[f"{fam}|{cond}"] = {
                "target_only_errors": int(t_n), "english_only_errors": int(e_n),
                "same_scenario_target_only_pct": round(100 * t_same / t_n, 1),
                "same_scenario_english_only_pct": round(100 * e_same / e_n, 1),
                "unseen_share_of_target_only_pct": round(100 * t_unseen / t_n, 1),
                "unseen_share_of_items_pct": round(100 * base_unseen, 1),
                "flagged_share_of_target_only_pct": round(100 * t_flag / t_n, 1),
                "flagged_share_of_items_pct": round(100 * base_flag, 1),
                "top_confusions": [[g, p, c] for (g, p), c in conf.most_common(10)]}
            print(fam, cond, {k: v for k, v in out[f"{fam}|{cond}"].items() if k != "top_confusions"}, flush=True)
    # consistent examples: both models, A+, all seeds
    _, en_test = load(EN)
    tests = {l: load(l)[1] for l in LANGS}
    count = sum(np.logical_and(*allwrong[l]).astype(int) for l in LANGS)
    examples = []
    bg.RUN_SEEDS = (42,)
    pred42 = {l: bg.encode_seeds(sc, bg.neural_preds("full", "A_plus", l, "gemma"))[0] for l in LANGS}
    for j in np.argsort(-count, kind="stable")[:40]:
        if count[j] < 5:
            break
        i = ids[j]
        langs = [l for l in LANGS if allwrong[l][0][j] and allwrong[l][1][j]]
        preds = Counter(labels[pred42[l][j]] for l in langs if pred42[l][j] >= 0)
        examples.append({"id": i, "n_langs": int(count[j]), "langs": langs, "gold": labels[gold[j]],
                         "english": en_test[i]["utt"], "english_annot": en_test[i].get("annot_utt", ""),
                         "gemma_pred_seed42": preds.most_common(3),
                         "unseen_langs": [l for l in langs if unseen[l][j]],
                         "flagged_langs": [l for l in langs if flagged[l][j]]})
    out["examples"] = examples
    out["n_items_consistent_ge5"] = int((count >= 5).sum())
    out["n_items"] = len(ids)
    return out


def contrast(sc) -> dict:
    out = {}
    for fam in FAMS:
        enc = {}
        for cond in ("A_plus", "B_plus"):
            for l in [EN, *LANGS]:
                sel = sl.selected(fam, cond, l)
                enc[cond, "sel", l] = bg.encode_seeds(sc, [bg.read(sl.pred_path(fam, cond, l, sel))])
                enc[cond, "shared", l] = bg.encode_seeds(sc, [bg.read(sl.pred_path(fam, cond, l, "0.0001"))])
        f1 = lambda c, v, l, r: bg.seed_mean_f1(sc, enc[c, v, l], r)
        gap = lambda c, v, r: np.mean([f1(c, v, EN, r) - f1(c, v, l, r) for l in LANGS], axis=0)
        for v in ("sel", "shared"):
            out[f"{fam}|A_plus-B_plus|{v}"] = sc.stat(lambda r, v=v: gap("A_plus", v, r) - gap("B_plus", v, r))
        print(fam, {k: v["point"] for k, v in out.items() if k.startswith(fam)}, flush=True)
    return out


def main() -> None:
    bg.PAPER = "--cg" in sys.argv  # rerun on the paper's main-grid runs; writes <name>_cg.json
    rng = np.random.default_rng(bg.SEED + 71)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    labels = {v: k for k, v in sc.index.items()}
    res = ({} if bg.PAPER else {"contrast_shared_lr_seed42": contrast(sc)})  # the shared-rate contrast has fixed runs
    res.update(errors(sc, ids, labels))
    (bg.ROOT / f"results/cluster/stats/error_analysis{'_cg' if bg.PAPER else ''}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
