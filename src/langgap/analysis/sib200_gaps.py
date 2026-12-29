#!/usr/bin/env python
"""Second benchmark: TF-IDF English-minus-target gaps on SIB-200 topic classification (CPU only, existing predictions).

Reads the predictions of `langgap classical tfidf_sib200` and reports, with the definitions of the MASSIVE analyses:
  south_asian   gap of each of the seven South Asian languages and their mean, word and character features, with the
                paired, class-stratified bootstrap of `langgap stats bootstrap_gaps tfidf` (5,000 replicates)
  diversity     Spearman between the training type-token ratio and the gap across all SIB-200 languages written with
                spaces (as in tfidf45_robustness: 95% percentile interval over 10,000 resamples of languages), and
                the same on the 45 languages of the MASSIVE analysis where SIB-200 has them
  english_rank  where English stands among those languages (rank by test Macro-F1, number of languages it trails)
Every block is computed twice: on the official test split (204 sentences, key "official") and on the five-fold
cross-validated predictions for all 1,004 sentences (key "cv"), which gives narrower intervals, and on the same
cross-validation with lowercased, punctuation-free text (key "cv_normalized").
Output: analysis/southasian_fp32/sib200_gaps.json
"""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr

from langgap.paper import fig_complexity as fc
from langgap.stats import bootstrap_gaps as bg

ROOT = fc.ROOT
PREDS = {"official": ROOT / "results/cluster/tfidf/sib200", "cv": ROOT / "results/cluster/tfidf/sib200_cv",
         "cv_normalized": ROOT / "results/cluster/tfidf/sib200_cv_norm"}
DATA = ROOT / "data/processed/sib200"
OUT = ROOT / "analysis/southasian_fp32/sib200_gaps.json"
EN = "eng_Latn"
SOUTH_ASIAN = {"urd_Arab": "ur-PK", "kan_Knda": "kn-IN", "mal_Mlym": "ml-IN", "ben_Beng": "bn-BD", "tel_Telu": "te-IN",
               "hin_Deva": "hi-IN", "tam_Taml": "ta-IN"}
# written without spaces between words: whitespace tokens are not words (same rule as fig_complexity.NO_SPACES)
NO_SPACES = {"jpn_Jpan", "zho_Hans", "zho_Hant", "yue_Hant", "tha_Thai", "lao_Laoo", "khm_Khmr", "mya_Mymr",
             "bod_Tibt", "dzo_Tibt", "shn_Mymr"}
# SIB-200 codes of the 45 spaced-script MASSIVE languages (where SIB-200 has the language)
MASSIVE45 = {"afr_Latn", "amh_Ethi", "arb_Arab", "azj_Latn", "ben_Beng", "cat_Latn", "cym_Latn", "dan_Latn",
             "deu_Latn", "ell_Grek", "spa_Latn", "pes_Arab", "fin_Latn", "fra_Latn", "heb_Hebr", "hin_Deva",
             "hun_Latn", "hye_Armn", "ind_Latn", "isl_Latn", "ita_Latn", "jav_Latn", "kat_Geor", "kan_Knda",
             "kor_Hang", "lvs_Latn", "mal_Mlym", "khk_Cyrl", "zsm_Latn", "nob_Latn", "nld_Latn", "pol_Latn",
             "por_Latn", "ron_Latn", "rus_Cyrl", "slv_Latn", "als_Latn", "swe_Latn", "swh_Latn", "tam_Taml",
             "tel_Telu", "tgl_Latn", "tur_Latn", "urd_Arab", "vie_Latn"}


def train_ttr(lang: str) -> float:
    rows = map(json.loads, (DATA / f"{lang}.jsonl").open(encoding="utf-8"))
    tokens = " ".join(fc.normalize(r["utt"]) for r in rows if r["partition"] == "train").split()
    return len(set(tokens)) / len(tokens)


def south_asian(PRED) -> dict:
    rng = np.random.default_rng(bg.SEED)
    out = {}
    for feat in ("word", "char"):
        en = bg.read(PRED / f"{feat}_{EN}.jsonl")
        ids = sorted(en)
        sc = bg.Scorer(ids, [en[i][0] for i in ids], rng)
        pe = sc.encode(en)
        px = {lang: sc.encode(bg.read(PRED / f"{feat}_{lang}.jsonl")) for lang in SOUTH_ASIAN}
        for lang, loc in SOUTH_ASIAN.items():
            out[f"{feat}|{loc}"] = sc.stat(lambda r: sc.macro_f1(pe, r) - sc.macro_f1(px[lang], r))
        out[f"{feat}|mean7"] = sc.stat(lambda r: sc.macro_f1(pe, r) - sum(sc.macro_f1(p, r) for p in px.values()) / 7)
        out[f"{feat}|english_macro_f1"] = round(float(sc.macro_f1(pe)[0]), 2)
        out[f"{feat}|target_macro_f1"] = {loc: round(float(sc.macro_f1(px[lang])[0]), 2)
                                           for lang, loc in SOUTH_ASIAN.items()}
    return out


def correlation(langs: list[str], ttr: dict[str, float], gap: dict[str, float], rng: np.random.Generator) -> dict:
    x, y = np.array([ttr[l] for l in langs]), np.array([gap[l] for l in langs])
    boots = []
    for _ in range(10000):
        i = rng.integers(0, len(langs), len(langs))
        if len(set(i)) > 2:
            boots.append(spearmanr(x[i], y[i])[0])
    return {"n": len(langs), "rho": round(float(spearmanr(x, y)[0]), 3),
            "ci": [round(float(v), 3) for v in np.percentile(boots, [2.5, 97.5])]}


def main() -> None:
    langs = sorted(p.stem.split("_", 1)[1] for p in PREDS["official"].glob("word_*.jsonl"))
    spaced = [l for l in langs if l != EN and l not in NO_SPACES]
    ttr = {l: train_ttr(l) for l in [*spaced, EN]}
    rng = np.random.default_rng(20261228)
    out = {"dataset": "SIB-200", "bootstrap_samples": bg.B, "languages": len(langs), "spaced_non_english": len(spaced),
           "english_ttr": round(ttr[EN], 4), "south_asian_ttr": {loc: round(ttr[l], 4) for l, loc in SOUTH_ASIAN.items()}}
    for name, PRED in PREDS.items():
        block = {"south_asian": south_asian(PRED), "diversity": {}, "english_rank": {}}
        for feat in ("word", "char"):
            f1 = {l: fc.macro_f1(PRED / f"{feat}_{l}.jsonl") for l in [*spaced, EN]}
            gap = {l: f1[EN] - f1[l] for l in spaced}
            m45 = [l for l in spaced if l in MASSIVE45]
            block["diversity"][feat] = {"all_spaced": correlation(spaced, ttr, gap, rng),
                                        "massive45": correlation(m45, ttr, gap, rng),
                                        "seven_targets": round(float(spearmanr([ttr[l] for l in SOUTH_ASIAN],
                                                                               [gap[l] for l in SOUTH_ASIAN])[0]), 3)}
            above = sorted(l for l in spaced if f1[l] > f1[EN])
            block["english_rank"][feat] = {"english_macro_f1": round(f1[EN], 2), "languages_above_english": len(above),
                                           "of": len(spaced),
                                           "median_gap": round(float(np.median(list(gap.values()))), 2),
                                           "massive45_above_english": sorted(l for l in above if l in MASSIVE45)}
        out[name] = block
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
