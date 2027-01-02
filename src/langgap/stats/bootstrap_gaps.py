#!/usr/bin/env python
"""Paired, intent-stratified bootstrap (5,000 replicates) for English-minus-target Macro-F1 gaps.

For every system (TF-IDF word/char now; neural model x condition x seed later) and South Asian locale:
  full scope:  gap = EN - XX on the full test set
  quality:     gap_clean, gap_control (same test IDs) and their difference clean - control,
               plus each language's own clean - control change.
Macro-F1 is averaged over intents with gold support in the (resampled) test set, as in the paper.
Usage: bootstrap_gaps.py tfidf   ->  results/cluster/stats/tfidf_gaps.json
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import sys
from pathlib import Path

import numpy as np

ROOT = REPO_ROOT
EN = "en-US"
SOUTH_ASIAN = ["ur-PK", "kn-IN", "ml-IN", "bn-BD", "te-IN", "hi-IN", "ta-IN"]
B = 5000
SEED = 20261218
# Item resamples shared by every table that reports the main word and character TF-IDF gaps (learners, translation
# and feature-sweep tables). A Scorer draws its resamples when it is built, so the same generator seed gives the same
# draw and the same interval for the same gap.
TFIDF_DRAW = SEED + 1202


def read(path: Path) -> dict[str, tuple[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return {(r := json.loads(line))["id"]: (r["gold_label"], r["predicted_label"]) for line in handle}


class R2(float):
    """A value rounded to two decimals, as written to the JSON outputs, that keeps the unrounded value in .raw.
    Tables printed with one decimal use the unrounded value, so they are not rounded twice."""

    def __new__(cls, x, ndigits: int = 2):
        obj = super().__new__(cls, round(float(x), ndigits))
        obj.raw = float(x)
        return obj


def unrounded(x) -> float:
    return getattr(x, "raw", x)


def fmt1(x) -> str:
    """One decimal from the unrounded value; values that round to zero print as 0.0."""
    v = round(unrounded(x), 1)
    return "0.0" if v == 0 else f"{v:.1f}"


class Scorer:
    """Vectorized Macro-F1 over shared bootstrap index sets for one test-ID list."""

    def __init__(self, ids: list[str], gold: list[str], rng: np.random.Generator) -> None:
        labels = sorted(set(gold))
        self.index = {label: i for i, label in enumerate(labels)}
        self.k = len(labels)
        self.gold = np.array([self.index[g] for g in gold])
        by_class = [np.flatnonzero(self.gold == c) for c in range(self.k)]
        # intent-stratified resampling: each intent keeps its test count
        self.samples = np.stack([np.concatenate([rng.choice(rows, len(rows)) for rows in by_class]) for _ in range(B)])
        self.ids = ids

    def encode(self, preds: dict[str, tuple[str, str]]) -> np.ndarray:
        return np.array([self.index.get(preds[i][1], -1) for i in self.ids])

    def macro_f1(self, pred: np.ndarray, rows: np.ndarray | None = None, keep: np.ndarray | None = None) -> np.ndarray:
        """Macro-F1 per row set; with keep (bool per item), only kept items count (subset of the same resample)."""
        rows = np.arange(len(self.gold))[None, :] if rows is None else rows
        g, p = self.gold[rows], pred[rows]
        k = self.k + 1  # extra bin that collects dropped items
        if keep is not None:
            m = keep[rows]
            g, p = np.where(m, g, self.k), np.where(m, p, -1)
        n = rows.shape[0]
        offset = (np.arange(n) * k)[:, None]
        gold_n = np.bincount((g + offset).ravel(), minlength=n * k).reshape(n, k)
        hit = (g == p)
        tp = np.bincount((g + offset)[hit], minlength=n * k).reshape(n, k)
        valid = p >= 0
        pred_n = np.bincount((p + offset)[valid], minlength=n * k).reshape(n, k)
        gold_n, tp, pred_n = gold_n[:, :self.k], tp[:, :self.k], pred_n[:, :self.k]
        denom = gold_n + pred_n
        f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
        present = gold_n > 0
        return 100 * (f1 * present).sum(1) / present.sum(1)

    def stat(self, fn) -> dict[str, float]:
        point = float(fn(None)[0])
        reps = fn(self.samples)
        lo, hi = np.percentile(reps, [2.5, 97.5])
        return {"point": R2(point), "lo": R2(lo), "hi": R2(hi),
                "p_le_0": round(float((reps <= 0).mean()), 4)}


def tfidf() -> dict:
    root = ROOT / "results/cluster/tfidf"
    rng = np.random.default_rng(SEED)
    out: dict = {"bootstrap_samples": B, "seeds": list(RUN_SEEDS), "full": {}, "quality": {}}
    for feat in ("word", "char"):
        en = read(root / "full" / f"{feat}_{EN}.jsonl")
        ids = sorted(en)
        sc = Scorer(ids, [en[i][0] for i in ids], rng)
        pe = sc.encode(en)
        for loc in SOUTH_ASIAN:
            px = sc.encode(read(root / "full" / f"{feat}_{loc}.jsonl"))
            out["full"][f"{feat}|{loc}"] = sc.stat(lambda r: sc.macro_f1(pe, r) - sc.macro_f1(px, r))
        for loc in SOUTH_ASIAN:
            P = {(kind, l): read(root / f"q_{loc}_{kind}{'cd' if FIXED and kind == 'control' else ''}" / f"{feat}_{l}.jsonl")
                 for kind in ("clean", "control") for l in (EN, loc)}
            ids = sorted(P["clean", EN])
            q = Scorer(ids, [P["clean", EN][i][0] for i in ids], rng)
            e = {k: encode_seeds(q, [v]) for k, v in P.items()}  # one TF-IDF run per setting
            gap = lambda kind, r: seed_mean_f1(q, e[kind, EN], r) - seed_mean_f1(q, e[kind, loc], r)
            out["quality"][f"{feat}|{loc}"] = {
                "gap_clean": q.stat(lambda r: gap("clean", r)),
                "gap_control": q.stat(lambda r: gap("control", r)),
                "gap_change": q.stat(lambda r: gap("clean", r) - gap("control", r)),
                "target_change": q.stat(lambda r: seed_mean_f1(q, e["clean", loc], r) - seed_mean_f1(q, e["control", loc], r)),
                "english_change": q.stat(lambda r: seed_mean_f1(q, e["clean", EN], r) - seed_mean_f1(q, e["control", EN], r)),
                "test_items": len(ids),
            }
            print(feat, loc, out["quality"][f"{feat}|{loc}"]["gap_change"], flush=True)
    return out


FAMILIES = ("qwen", "gemma", "xlmr")
CONDITIONS = ("A", "A_plus", "B", "B_plus", "C", "C_plus")
# condition contrasts on the same test items: positive = first condition has the larger gap
CONTRASTS = (("A", "A_plus"), ("B", "B_plus"), ("C", "C_plus"), ("A_plus", "B_plus"), ("A_plus", "C_plus"),
             ("B_plus", "C_plus"), ("A", "B"), ("B", "C"))


RUN_SEEDS = (42,)  # set by the command line: "neural" = seed 42, "neural3" = seeds 42, 43, 44


FIXED = False  # set by a trailing "f" on the mode (e.g. neural3f): use the confounder-fixed runs
DECODERS = ("gemma", "qwen")


def resolve(scope: str, condition: str, family: str) -> tuple[str, str]:
    """Map a logical (scope, condition) to the directory of the confounder-fixed runs.
    Full data: A+/B+ on the common LR grid (_cg); C+ on the common grid, decoders with the no-EOS
    tokenizer (_ne); decoder C with the no-EOS tokenizer. Clean/control: decoder C/C+ without EOS;
    control = clean-development control (controlcd). A_lr1e4 and controld2/3 map to themselves."""
    if not FIXED:
        return scope, condition
    dec = family in DECODERS
    if scope.endswith("_control"):
        scope += "cd"
    if scope == "full":
        if condition in ("A_plus", "B_plus"):
            condition += "_cg"
        elif condition == "C_plus":
            condition = "C_plus_ne" if dec else "C_plus_cg"
        elif condition == "C" and dec:
            condition = "C_ne"
    elif condition in ("C", "C_plus") and dec:
        condition += "_ne"
    return scope, condition


PAPER = False  # map the main conditions to the runs reported in the paper (see paper_dir)


def paper_dir(family: str, condition: str) -> tuple[str, str] | None:
    """Runs of the paper's main grid: decoders in FP32 (A+/B+ on the common grid, C and C+ without the end token),
    encoders under full/ (A+/B+/C+ on the common grid). Same mapping as table3_cg.main_dir."""
    dec = family in DECODERS
    if condition in ("A", "B"):
        return ("fp32" if dec else "full"), condition
    if condition == "C":
        return ("fp32", "C_ne") if dec else ("full", "C")
    if condition == "C_plus":
        return ("fp32", "C_plus_ne") if dec else ("full", "C_plus_cg")
    if condition in ("A_plus", "B_plus"):
        return ("fp32" if dec else "full"), condition + "_cg"
    return None


def neural_preds(scope: str, condition: str, locale: str, family: str):
    """Predictions of every seed in RUN_SEEDS, or None if any seed is missing (keeps comparisons paired)."""
    out = []
    mapped = paper_dir(family, condition) if PAPER and scope in ("full", "fp32") else None
    scope, condition = mapped if mapped else resolve(scope, condition, family)
    for seed in RUN_SEEDS:
        hits = list((ROOT / "results/cluster" / scope / condition / locale / family).glob(f"*/final/seed{seed}/test_metrics.json"))
        if not hits:
            return None
        out.append(read(hits[0].parent / "test_predictions.jsonl"))
    return out


def encode_seeds(scorer: "Scorer", preds: list) -> np.ndarray:
    return np.stack([scorer.encode(p) for p in preds])  # seeds x items


SEED_BOOT = False  # "neural3s": also resample the seeds of every run within each bootstrap replicate
_SEED_W: dict = {}
_SEED_RNG = np.random.default_rng(SEED + 1)


def _seed_weights(encoded: np.ndarray, n_rep: int) -> np.ndarray:
    """Per-replicate weights over the seeds of one run (multinomial draw with replacement), fixed per run, so a
    run that enters several statistics uses the same seed draw in each replicate. Runs are trained independently,
    so every run gets its own draw."""
    key = id(encoded)
    if key not in _SEED_W:
        n = encoded.shape[0]
        _SEED_W[key] = (encoded, _SEED_RNG.multinomial(n, [1 / n] * n, size=B) / n)  # keep a reference: ids stay unique
    return _SEED_W[key][1][:n_rep]


def seed_mean_f1(scorer: "Scorer", encoded: np.ndarray, rows, keep=None) -> np.ndarray:
    """Macro-F1 averaged over seeds; the same resampled items are used for every seed."""
    per_seed = np.stack([scorer.macro_f1(e, rows, keep) for e in encoded])  # seeds x replicates
    if SEED_BOOT and rows is not None and per_seed.shape[1] > 1:
        return (_seed_weights(encoded, per_seed.shape[1]).T * per_seed).sum(0)
    return per_seed.mean(0)


def neural() -> dict:
    """Gaps for every finished model x condition x locale; missing runs are skipped and listed."""
    rng = np.random.default_rng(SEED)
    out: dict = {"bootstrap_samples": B, "seeds": list(RUN_SEEDS), "full": {}, "full_contrasts": {}, "quality": {}, "missing": []}
    ref = read(ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")  # same test IDs and gold labels
    ids = sorted(ref)
    sc = Scorer(ids, [ref[i][0] for i in ids], rng)
    for family in FAMILIES:
        enc = {}
        for cond in CONDITIONS:
            for loc in [EN, *SOUTH_ASIAN]:
                p = neural_preds("full", cond, loc, family)
                if p is None:
                    out["missing"].append(f"full|{cond}|{family}|{loc}")
                else:
                    enc[cond, loc] = encode_seeds(sc, p)
        for cond in CONDITIONS:
            for loc in SOUTH_ASIAN:
                if (cond, EN) in enc and (cond, loc) in enc:
                    g = lambda r, c=cond, l=loc: seed_mean_f1(sc, enc[c, EN], r) - seed_mean_f1(sc, enc[c, l], r)
                    out["full"][f"{family}|{cond}|{loc}"] = sc.stat(g)
        for c1, c2 in CONTRASTS:
            for loc in SOUTH_ASIAN:
                if all((c, l) in enc for c in (c1, c2) for l in (EN, loc)):
                    gap = lambda c, l, r: seed_mean_f1(sc, enc[c, EN], r) - seed_mean_f1(sc, enc[c, l], r)
                    out["full_contrasts"][f"{family}|{c1}-{c2}|{loc}"] = sc.stat(
                        lambda r, l=loc, a=c1, b=c2: gap(a, l, r) - gap(b, l, r))
        # language-averaged gaps and contrasts: all languages share the full test IDs, so one resample serves all
        for cond in CONDITIONS:
            if all((cond, l) in enc for l in [EN, *SOUTH_ASIAN]):
                out.setdefault("full_mean", {})[f"{family}|{cond}"] = sc.stat(lambda r, c=cond: np.mean(
                    [seed_mean_f1(sc, enc[c, EN], r) - seed_mean_f1(sc, enc[c, l], r) for l in SOUTH_ASIAN], axis=0))
        for c1, c2 in CONTRASTS:
            if all((c, l) in enc for c in (c1, c2) for l in [EN, *SOUTH_ASIAN]):
                gap = lambda c, l, r: seed_mean_f1(sc, enc[c, EN], r) - seed_mean_f1(sc, enc[c, l], r)
                out.setdefault("full_contrast_means", {})[f"{family}|{c1}-{c2}"] = sc.stat(
                    lambda r, a=c1, b=c2: np.mean([gap(a, l, r) - gap(b, l, r) for l in SOUTH_ASIAN], axis=0))
        # test side: same full-data models, gap on all test items minus gap on the clean test items of the same resample
        for loc in SOUTH_ASIAN:
            clean_ids = set(read(ROOT / "results/cluster/tfidf" / f"q_{loc}_clean" / f"word_{EN}.jsonl"))
            keep = np.array([i in clean_ids for i in ids])
            for cond in ("A", "A_plus", "B_plus", "C_plus"):
                if (cond, EN) not in enc or (cond, loc) not in enc:
                    continue
                if neural_preds(f"q_{loc}_clean", cond, loc, family) is None:
                    continue  # keep the same settings as the clean/control comparison
                gfull = lambda r, c=cond, l=loc: seed_mean_f1(sc, enc[c, EN], r) - seed_mean_f1(sc, enc[c, l], r)
                gsub = lambda r, c=cond, l=loc, m=keep: seed_mean_f1(sc, enc[c, EN], r, m) - seed_mean_f1(sc, enc[c, l], r, m)
                out.setdefault("test_side", {})[f"{family}|{cond}|{loc}"] = {
                    "gap_full_test": sc.stat(gfull), "gap_clean_items": sc.stat(gsub),
                    "drop": sc.stat(lambda r, a=gfull, b=gsub: a(r) - b(r))}
        print("full done", family, flush=True)
    for loc in SOUTH_ASIAN:
        gold_src = read(ROOT / "results/cluster/tfidf" / f"q_{loc}_clean" / f"word_{EN}.jsonl")
        qids = sorted(gold_src)
        q = Scorer(qids, [gold_src[i][0] for i in qids], rng)
        for family in FAMILIES:
            for cond in CONDITIONS:
                P = {(kind, l): neural_preds(f"q_{loc}_{kind}", cond, l, family)
                     for kind in ("clean", "control") for l in (EN, loc)}
                if any(v is None for v in P.values()):
                    continue  # not run (Urdu/Kannada extended runs dropped) or not finished
                e = {k: encode_seeds(q, v) for k, v in P.items()}
                gap = lambda kind, r: seed_mean_f1(q, e[kind, EN], r) - seed_mean_f1(q, e[kind, loc], r)
                out["quality"][f"{family}|{cond}|{loc}"] = {
                    "gap_clean": q.stat(lambda r: gap("clean", r)),
                    "gap_control": q.stat(lambda r: gap("control", r)),
                    "gap_change": q.stat(lambda r: gap("clean", r) - gap("control", r)),
                    "target_change": q.stat(lambda r: seed_mean_f1(q, e["clean", loc], r) - seed_mean_f1(q, e["control", loc], r)),
                    "english_change": q.stat(lambda r: seed_mean_f1(q, e["clean", EN], r) - seed_mean_f1(q, e["control", EN], r)),
                    "test_items": len(qids),
                }
        print("quality done", loc, flush=True)
    if FIXED:
        # XLM-R: clean minus control for the two further control samples (same clean test items)
        for loc in SOUTH_ASIAN:
            gold_src = read(ROOT / "results/cluster/tfidf" / f"q_{loc}_clean" / f"word_{EN}.jsonl")
            qids = sorted(gold_src)
            q = Scorer(qids, [gold_src[i][0] for i in qids], rng)
            for cond in CONDITIONS:
                for draw in ("controld2", "controld3"):
                    P = {(kind, l): neural_preds(f"q_{loc}_{kind}", cond, l, "xlmr")
                         for kind in ("clean", draw) for l in (EN, loc)}
                    if any(v is None for v in P.values()):
                        continue
                    e = {k: encode_seeds(q, v) for k, v in P.items()}
                    gap = lambda kind, r: seed_mean_f1(q, e[kind, EN], r) - seed_mean_f1(q, e[kind, loc], r)
                    out.setdefault("quality_redraw", {})[f"xlmr|{cond}|{loc}|{draw}"] = {
                        "gap_control": q.stat(lambda r: gap(draw, r)),
                        "gap_change": q.stat(lambda r: gap("clean", r) - gap(draw, r))}
    return out


def _stat(point: float, reps: np.ndarray) -> dict[str, float]:
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"point": round(float(point), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2),
            "p_le_0": round(float((reps <= 0).mean()), 4)}


R_MASKS = 20      # random-removal masks inside the bootstrap (averaged)
R_POINT = 200     # random-removal masks for the point-estimate reference range
R_MATCHED, R_MATCHED_POINT = 10, 100  # difficulty-matched masks (per setting)


def testside() -> dict:
    """Full-data models scored on test subsets of the same resample.
    strict: the clean test items (all judges: intent ok, grammar >= 3, spelling == 2);
    intent_ok: all judges rate the intent as preserved (grammar and spelling ignored);
    random: the same number of items per intent as strict, removed at random (judge scores ignored).
    drop = gap(all items) - gap(subset); excess = drop(strict) - mean drop(random)."""
    rng = np.random.default_rng(SEED)
    mask_rng = np.random.default_rng(SEED + 1)
    subsets = json.loads((ROOT / "results/cluster/stats/test_subsets.json").read_text(encoding="utf-8"))
    ref = read(ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = Scorer(ids, [ref[i][0] for i in ids], rng)
    out: dict = {"bootstrap_samples": B, "seeds": list(RUN_SEEDS), "random_masks": R_MASKS, "settings": {}, "means": {}}
    masks = {}
    for loc in SOUTH_ASIAN:
        strict = np.array([i in set(subsets[loc]["strict"]) for i in ids])
        clean_ids = set(read(ROOT / "results/cluster/tfidf" / f"q_{loc}_clean" / f"word_{EN}.jsonl"))
        assert strict.sum() == len(clean_ids) and all(strict[ids.index(i)] for i in clean_ids), loc
        intent = np.array([i in set(subsets[loc]["intent_ok"]) for i in ids])
        majority = np.array([i in set(subsets[loc]["majority_ok"]) for i in ids])

        def rand_mask() -> np.ndarray:
            m = np.zeros(len(ids), bool)
            for c in range(sc.k):
                rows = np.flatnonzero(sc.gold == c)
                m[mask_rng.choice(rows, int(strict[rows].sum()), replace=False)] = True
            return m
        masks[loc] = {"strict": strict, "intent_ok": intent, "majority_ok": majority,
                      "random": [rand_mask() for _ in range(R_MASKS)],
                      "random_point": [rand_mask() for _ in range(R_POINT)],
                      "n": {"all": len(ids), "strict": int(strict.sum()), "intent_ok": int(intent.sum()),
                            "majority_ok": int(majority.sum())}}
    pool: dict = {}
    for family in FAMILIES:
        for cond in ("A", "A_plus", "B_plus", "C_plus"):
            for loc in SOUTH_ASIAN:
                if neural_preds(f"q_{loc}_clean", cond, loc, family) is None:
                    continue  # same settings as the clean/control comparison
                pe, pl = neural_preds("full", cond, EN, family), neural_preds("full", cond, loc, family)
                if pe is None or pl is None:
                    continue
                ee, el = encode_seeds(sc, pe), encode_seeds(sc, pl)
                M = masks[loc]

                def f1(enc, rows, keep=None):
                    return seed_mean_f1(sc, enc, rows, keep)
                pt = {"en_all": f1(ee, None)[0], "xx_all": f1(el, None)[0]}
                bs = {"en_all": f1(ee, sc.samples), "xx_all": f1(el, sc.samples)}
                for name in ("strict", "intent_ok", "majority_ok"):
                    pt[f"en_{name}"], pt[f"xx_{name}"] = f1(ee, None, M[name])[0], f1(el, None, M[name])[0]
                    bs[f"en_{name}"], bs[f"xx_{name}"] = f1(ee, sc.samples, M[name]), f1(el, sc.samples, M[name])
                bs["en_random"] = np.mean([f1(ee, sc.samples, m) for m in M["random"]], axis=0)
                bs["xx_random"] = np.mean([f1(el, sc.samples, m) for m in M["random"]], axis=0)
                # difficulty-matched random removal: within each intent, match the number of items the
                # English model gets right (majority over seeds) and wrong, as in the strict subset
                en_ok = np.mean([e == sc.gold for e in ee], axis=0) >= 0.5

                def matched_mask() -> np.ndarray:
                    m = np.zeros(len(ids), bool)
                    for c in range(sc.k):
                        for ok in (False, True):
                            rows = np.flatnonzero((sc.gold == c) & (en_ok == ok))
                            m[mask_rng.choice(rows, int(M["strict"][rows].sum()), replace=False)] = True
                    return m
                mm = [matched_mask() for _ in range(R_MATCHED)]
                mp = [matched_mask() for _ in range(R_MATCHED_POINT)]
                bs["en_matched"] = np.mean([f1(ee, sc.samples, m) for m in mm], axis=0)
                bs["xx_matched"] = np.mean([f1(el, sc.samples, m) for m in mm], axis=0)
                pt["en_matched"] = float(np.mean([f1(ee, None, m)[0] for m in mp]))
                pt["xx_matched"] = float(np.mean([f1(el, None, m)[0] for m in mp]))
                rp_en = np.array([f1(ee, None, m)[0] for m in M["random_point"]])
                rp_xx = np.array([f1(el, None, m)[0] for m in M["random_point"]])
                pt["en_random"], pt["xx_random"] = rp_en.mean(), rp_xx.mean()
                gap = lambda d, s: d[f"en_{s}"] - d[f"xx_{s}"]
                res, keep_reps = {"n": M["n"]}, {}
                for name in ("strict", "intent_ok", "majority_ok", "random", "matched"):
                    drop_p, drop_b = gap(pt, "all") - gap(pt, name), gap(bs, "all") - gap(bs, name)
                    keep_reps[name] = drop_b
                    res[f"drop_{name}"] = _stat(drop_p, drop_b)
                    res[f"en_change_{name}"] = _stat(pt[f"en_{name}"] - pt["en_all"], bs[f"en_{name}"] - bs["en_all"])
                    res[f"xx_change_{name}"] = _stat(pt[f"xx_{name}"] - pt["xx_all"], bs[f"xx_{name}"] - bs["xx_all"])
                rand_drops = gap({"en_all": pt["en_all"], "xx_all": pt["xx_all"], "en_r": rp_en, "xx_r": rp_xx}, "all") - (rp_en - rp_xx)
                res["random_drop_point_range"] = [round(float(x), 2) for x in np.percentile(rand_drops, [2.5, 97.5])]
                res["gap_all"] = _stat(gap(pt, "all"), gap(bs, "all"))
                res["gap_strict"] = _stat(gap(pt, "strict"), gap(bs, "strict"))
                exc_p = (gap(pt, "all") - gap(pt, "strict")) - (gap(pt, "all") - gap(pt, "random"))
                res["excess_strict_vs_random"] = _stat(exc_p, keep_reps["strict"] - keep_reps["random"])
                exc_m = (gap(pt, "all") - gap(pt, "strict")) - (gap(pt, "all") - gap(pt, "matched"))
                res["excess_strict_vs_matched"] = _stat(exc_m, keep_reps["strict"] - keep_reps["matched"])
                out["settings"][f"{family}|{cond}|{loc}"] = res
                pool.setdefault((family, cond), []).append((exc_p, keep_reps["strict"] - keep_reps["random"],
                                                            gap(pt, "all") - gap(pt, "intent_ok"), keep_reps["intent_ok"],
                                                            exc_m, keep_reps["strict"] - keep_reps["matched"]))
            print("testside", family, cond, flush=True)
    for (family, cond), items in pool.items():
        out["means"][f"{family}|{cond}"] = {
            "languages": len(items),
            "excess_strict_vs_random": _stat(np.mean([i[0] for i in items]), np.mean([i[1] for i in items], axis=0)),
            "drop_intent_ok": _stat(np.mean([i[2] for i in items]), np.mean([i[3] for i in items], axis=0)),
            "excess_strict_vs_matched": _stat(np.mean([i[4] for i in items]), np.mean([i[5] for i in items], axis=0))}
    allx = [i for v in pool.values() for i in v]
    out["means"]["all"] = {"settings": len(allx),
                           "excess_strict_vs_random": _stat(np.mean([i[0] for i in allx]), np.mean([i[1] for i in allx], axis=0)),
                           "drop_intent_ok": _stat(np.mean([i[2] for i in allx]), np.mean([i[3] for i in allx], axis=0)),
                           "excess_strict_vs_matched": _stat(np.mean([i[4] for i in allx]), np.mean([i[5] for i in allx], axis=0))}
    return out


def per_class_f1(sc: "Scorer", pred: np.ndarray, rows) -> tuple[np.ndarray, np.ndarray]:
    """Per-intent F1 (rows x k) over all items of each row set, and which intents have gold support."""
    rows = np.arange(len(sc.gold))[None, :] if rows is None else rows
    g, p = sc.gold[rows], pred[rows]
    n, k = rows.shape[0], sc.k
    offset = (np.arange(n) * k)[:, None]
    gold_n = np.bincount((g + offset).ravel(), minlength=n * k).reshape(n, k)
    tp = np.bincount((g + offset)[g == p], minlength=n * k).reshape(n, k)
    valid = p >= 0
    pred_n = np.bincount((np.where(valid, p, 0) + offset)[valid], minlength=n * k).reshape(n, k)
    denom = gold_n + pred_n
    return 100 * np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0), gold_n > 0


def frequency() -> dict:
    """Gap on the rarest and most frequent thirds of the test intents by training count (identical across languages).
    Per-intent F1 is computed on all test items; the gap averages it over the intents of one third."""
    rng = np.random.default_rng(SEED)
    ref = read(ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = Scorer(ids, [ref[i][0] for i in ids], rng)
    counts: dict[str, int] = {}
    with (ROOT / "data/processed/massive8" / f"{EN}.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if r["partition"] == "train":
                counts[r["intent"]] = counts.get(r["intent"], 0) + 1
    labels = sorted(sc.index, key=lambda lab: (counts.get(lab, 0), lab))
    thirds = np.array_split(np.array(labels), 3)
    groups = {"rare": np.array([lab in set(thirds[0]) for lab in sorted(sc.index, key=sc.index.get)]),
              "frequent": np.array([lab in set(thirds[2]) for lab in sorted(sc.index, key=sc.index.get)])}
    out: dict = {"bootstrap_samples": B, "seeds": list(RUN_SEEDS),
                 "thirds": {n: [int(counts[str(t[0])]), int(counts[str(t[-1])]), len(t)] for n, t in zip(("rare", "mid", "frequent"), thirds)},
                 "settings": {}, "means": {}}

    def group_f1(encoded, rows):
        res = {}
        per = [per_class_f1(sc, e, rows) for e in encoded]
        for name, m in groups.items():
            vals = [(f[:, m] * pr[:, m]).sum(1) / pr[:, m].sum(1) for f, pr in per]
            res[name] = np.mean(vals, axis=0)
        return res
    for family in FAMILIES:
        for cond in CONDITIONS:
            pe = neural_preds("full", cond, EN, family)
            if pe is None:
                continue
            ee = encode_seeds(sc, pe)
            en_pt, en_bs = group_f1(ee, None), group_f1(ee, sc.samples)
            per_lang = []
            for loc in SOUTH_ASIAN:
                pl = neural_preds("full", cond, loc, family)
                if pl is None:
                    continue
                el = encode_seeds(sc, pl)
                xx_pt, xx_bs = group_f1(el, None), group_f1(el, sc.samples)
                gp = {n: en_pt[n][0] - xx_pt[n][0] for n in groups}
                gb = {n: en_bs[n] - xx_bs[n] for n in groups}
                out["settings"][f"{family}|{cond}|{loc}"] = {
                    "gap_rare": _stat(gp["rare"], gb["rare"]), "gap_frequent": _stat(gp["frequent"], gb["frequent"]),
                    "rare_minus_frequent": _stat(gp["rare"] - gp["frequent"], gb["rare"] - gb["frequent"])}
                per_lang.append((gp, gb))
            if len(per_lang) == len(SOUTH_ASIAN):
                mp = {n: np.mean([x[0][n] for x in per_lang]) for n in groups}
                mb = {n: np.mean([x[1][n] for x in per_lang], axis=0) for n in groups}
                out["means"][f"{family}|{cond}"] = {
                    "gap_rare": _stat(mp["rare"], mb["rare"]), "gap_frequent": _stat(mp["frequent"], mb["frequent"]),
                    "rare_minus_frequent": _stat(mp["rare"] - mp["frequent"], mb["rare"] - mb["frequent"])}
            print("frequency", family, cond, flush=True)
    return out


def _norm(text: str) -> str:
    import re
    import unicodedata
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def overlap_masks() -> dict[str, np.ndarray]:
    """Per target language: True for test IDs whose normalized utterance occurs verbatim in the training
    split, in English or in that language (exact-overlap items are removed in the sensitivity analysis)."""
    def train_test(loc: str) -> tuple[set, dict]:
        train, test = set(), {}
        for line in (ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            if r["partition"] == "train":
                train.add(_norm(r["utt"]))
            elif r["partition"] == "test":
                test[r["id"]] = _norm(r["utt"])
        return train, test
    en_train, en_test = train_test(EN)
    ids = sorted(en_test)
    en_hit = np.array([en_test[i] in en_train for i in ids])
    masks = {EN: en_hit}
    for loc in SOUTH_ASIAN:
        tr, te = train_test(loc)
        masks[loc] = en_hit | np.array([te[i] in tr for i in ids])
    return masks


def overlap() -> dict:
    """Full-data models: gap on all test items minus gap on the items without exact train overlap
    (in English or the target language), on the same resample."""
    rng = np.random.default_rng(SEED)
    ref = read(ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = Scorer(ids, [ref[i][0] for i in ids], rng)
    masks = overlap_masks()
    out: dict = {"bootstrap_samples": B, "seeds": list(RUN_SEEDS),
                 "overlap_share": {loc: round(100 * float(m.mean()), 2) for loc, m in masks.items()}, "settings": {}}
    for family in FAMILIES:
        for cond in ("A", "A_plus", "B_plus", "C_plus"):
            pe = neural_preds("full", cond, EN, family)
            for loc in SOUTH_ASIAN:
                pl = neural_preds("full", cond, loc, family)
                if pe is None or pl is None:
                    continue
                ee, el, keep = encode_seeds(sc, pe), encode_seeds(sc, pl), ~masks[loc]
                gfull = lambda r: seed_mean_f1(sc, ee, r) - seed_mean_f1(sc, el, r)
                gsub = lambda r: seed_mean_f1(sc, ee, r, keep) - seed_mean_f1(sc, el, r, keep)
                out["settings"][f"{family}|{cond}|{loc}"] = {"gap_no_overlap": sc.stat(gsub),
                                                           "change": sc.stat(lambda r: gfull(r) - gsub(r))}
        print("overlap", family, flush=True)
    return out


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "tfidf"
    if kind == "neural3":
        RUN_SEEDS = (42, 43, 44)
    if kind == "neural3s":  # seed-aware intervals
        RUN_SEEDS, SEED_BOOT, FAMILIES = (42, 43, 44), True, ("gemma", "qwen")
    if kind.endswith("f") and kind != "tfidf":  # "tfidf" is a kind of its own, not the fixed variant of "tfid"
        FIXED = True
        FAMILIES = (*FAMILIES, "muril")
        CONDITIONS = (*CONDITIONS, "A_lr1e4")
        CONTRASTS = (*CONTRASTS, ("A", "A_lr1e4"), ("A_lr1e4", "A_plus"))
        kind_base = kind[:-1]
    else:
        kind_base = kind
    if kind_base.endswith("3"):
        RUN_SEEDS = (42, 43, 44)
    result = {"tfidf": tfidf, "neural": neural, "neural3": neural, "neural3s": neural, "testside": testside, "testside3": testside, "frequency": frequency, "frequency3": frequency, "overlap": overlap, "overlap3": overlap}[kind_base]()
    target = ROOT / "results/cluster/stats" / f"{kind}_gaps.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("written", target)
