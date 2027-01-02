"""Values quoted in the appendix text that no other script stores (CPU only, reads stored results and the raw data).

type_token        type-token ratio of the eight training splits: full text, first 55,000 tokens, moving average over windows of
                  1,000 tokens (MATTR), and Spearman's rho of each with the full ratio over the seven targets; training items
tokenizer_sweep   per tokenizer: rho between the type-token ratio and the gap averaged over the four random-weight models, and
                  per model the Indo-Aryan and Dravidian scores and the difference between their gaps
short_schedule    checkpoint shift per language under the short schedule (A gap - B gap), decoders, seed-aware
end_token         mean gap with the end token minus mean gap without it (C+), decoders, seed-aware
lost_updates      share of the intended update magnitude lost in bfloat16 after warm-up: English and target mean
Output: results/cluster/stats/text_checks_cg.json (never overwritten)
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
from scipy.stats import spearmanr

from langgap.paper import fig_complexity as fc
from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

R, EN, SA, LOCS, FAMS, DEC = t3.R, t3.EN, t3.SA, t3.LOCS, t3.FAMS, t3.DEC
OUT = R / "stats/text_checks_cg.json"
ANALYSIS = fc.ROOT / "analysis/southasian_fp32"
IA = ("hi-IN", "bn-BD", "ur-PK")


def mattr(tokens: list[str], window: int = 1000) -> float:
    counts = Counter(tokens[:window])
    total, n = len(counts), 1
    for i in range(window, len(tokens)):
        counts[tokens[i]] += 1
        old = tokens[i - window]
        counts[old] -= 1
        if not counts[old]:
            del counts[old]
        total += len(counts)
        n += 1
    return total / n / window


def type_token() -> tuple[dict, dict]:
    full, out = {}, {"equal_55000": {}, "mattr_1000": {}, "training_items": {}}
    for l in LOCS:
        rows = [json.loads(x) for x in (fc.DATA / f"{l}.jsonl").open(encoding="utf-8")]
        rows = [r for r in rows if r.get("partition") == "train"]
        tok = [t for r in rows for t in fc.normalize(r["utt"]).split()]
        full[l] = len(set(tok)) / len(tok)
        out["equal_55000"][l] = len(set(tok[:55000])) / len(tok[:55000])
        out["mattr_1000"][l] = mattr(tok)
        out["training_items"][l] = len(rows)
    out["full"] = full
    for k in ("equal_55000", "mattr_1000"):
        out[f"rho_{k}"] = float(spearmanr([full[l] for l in SA], [out[k][l] for l in SA])[0])
    return out, full


def sweep(ttr: dict) -> dict:
    d = json.loads((ANALYSIS / "tokenizer_sweep_cg.json").read_text(encoding="utf-8"))
    out = {}
    for tok in ("released", "v1000", "v2000", "v4000", "vmax"):
        mean = [np.mean([d[f"{f}|{tok}"]["gaps"][l] for f in FAMS]) for l in SA]
        out[tok] = {"rho_mean_gap": round(float(spearmanr([ttr[l] for l in SA], mean)[0]), 3), "models": {}}
        for f in FAMS:
            x = d[f"{f}|{tok}"]
            out[tok]["models"][f] = {"ia_f1": round(x["en_f1"] - x["ia"], 2), "dr_f1": round(x["en_f1"] - x["dr"], 2),
                                     "dr_gap_minus_ia_gap": round(x["dr"] - x["ia"], 2)}
    return out


def lost_updates() -> dict:
    out = {}
    for f in DEC:
        for c in ("checkpoint", "random_released", "random_perlang", "random_perlang_ne"):
            d = {l: json.loads((ANALYSIS / f"cluster_final/lost_updates/{f}_{c}_2e-5_{l}.json").read_text(encoding="utf-8"))
                 for l in LOCS}
            out[f"{f}|{c}"] = {part: {"en": round(v[EN], 1), "targets": round(float(np.mean([v[l] for l in SA])), 1),
                                      "min": round(min(v.values()), 1), "max": round(max(v.values()), 1)}
                               for part in ("embedding", "other")
                               for v in [{l: next(iter(d[l].values()))[f"after_warmup|{part}"]["lost_magnitude_pct"] for l in LOCS}]}
    return out


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    out: dict = {}
    out["type_token"], ttr = type_token()
    out["tokenizer_sweep"] = sweep(ttr)
    out["lost_updates"] = lost_updates()

    bg.SEED_BOOT = True
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], np.random.default_rng(bg.SEED + 1431))
    n = len(ids)
    W = np.ones((len(sc.samples) + 1, n), np.float32)  # row 0: the point estimate
    for b, row in enumerate(sc.samples):
        W[b + 1] = np.bincount(row, minlength=n)
    G = np.eye(sc.k, dtype=np.float32)[sc.gold]
    gold_n = W @ G
    keep = []  # the seed weights are keyed by array ids, so the arrays must stay alive

    def score(d):
        """Point estimate, then the seed-aware replicates of the seed-averaged Macro-F1."""
        p = t3.preds(d)
        assert p is not None, d
        e = bg.encode_seeds(sc, p)
        keep.append(e)
        s = []
        for pred in e:
            P = np.zeros((n, sc.k), np.float32)
            ok = pred >= 0
            P[np.flatnonzero(ok), pred[ok]] = 1
            den = gold_n + W @ P
            f1 = np.where(den > 0, 2 * (W @ (G * P)) / np.maximum(den, 1), 0.0)
            pres = gold_n > 0
            s.append(100 * (f1 * pres).sum(1) / pres.sum(1))
        s = np.stack(s)
        w = bg._seed_weights(e, s.shape[1] - 1).T
        return np.concatenate([[s[:, 0].mean()], (w * s[:, 1:]).sum(0)])

    def stat(v):
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        return {"point": bg.R2(v[0]), "lo": bg.R2(lo), "hi": bg.R2(hi)}

    def gaps(rel, f):
        s = {l: score(R / rel / l / f) for l in LOCS}
        return {l: s[EN] - s[l] for l in SA}

    out["short_schedule"], out["end_token"] = {}, {}
    for f in DEC:
        a, b = gaps("fp32/A", f), gaps("fp32/B", f)
        out["short_schedule"][f] = {l: stat(a[l] - b[l]) for l in SA}
        eos, ne = gaps("fp32/C_plus", f), gaps("fp32/C_plus_ne", f)
        out["end_token"][f] = stat(np.mean([eos[l] - ne[l] for l in SA], axis=0))
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("short_schedule", "end_token", "tokenizer_sweep", "lost_updates")}))
    print({k: v for k, v in out["type_token"].items() if k.startswith("rho")}, out["type_token"]["training_items"])


if __name__ == "__main__":
    main()
