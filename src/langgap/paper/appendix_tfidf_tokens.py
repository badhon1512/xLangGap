"""Appendix tables on TF-IDF gaps (app_tfidf.tex; the paper places it in its own table environment) and tokenizer/word statistics (app_tokens.tex).

Reads only:
  results/cluster/stats/tfidf_gaps.json      TF-IDF + linear SVM gaps (paired bootstrap; langgap stats bootstrap_gaps tfidf)
  analysis/southasian/tokens_words.json      tokens per word and word statistics (langgap analysis analyze_sa_tokens_words)
Outputs: paper/submission_v2/tables_sa/app_tfidf.tex and app_tokens.tex (OUT_DIR overrides the folder).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from langgap.paths import REPO_ROOT

OUT = Path(os.environ.get("OUT_DIR", REPO_ROOT / "paper/submission_v2/tables_sa"))
EN = "en-US"
LANGS = ["hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]  # Indo-Aryan, then Dravidian
SHORT = {"hi-IN": "HI", "bn-BD": "BN", "ur-PK": "UR", "ta-IN": "TA", "te-IN": "TE", "kn-IN": "KN", "ml-IN": "ML"}
TOKENIZERS = ["gemma", "qwen", "xlmr", "muril", "controlled"]
TOKNAME = {"gemma": "Gemma", "qwen": "Qwen3", "xlmr": "XLM-R", "muril": "MuRIL", "controlled": "Per-language (C)"}


def sig(s: dict) -> bool:
    return s["lo"] > 0 or s["hi"] < 0


def cell(s: dict) -> str:
    """Point estimate; bold if the 95% interval excludes zero."""
    v = f"{s['point']:.1f}".replace("-", "$-$")
    return f"\\textbf{{{v}}}" if sig(s) else v


def langs_head() -> str:
    return " & ".join(SHORT[l] for l in LANGS)


def tfidf_table() -> str:
    T = json.loads((REPO_ROOT / "results/cluster/stats/tfidf_gaps.json").read_text(encoding="utf-8"))
    rows = []
    for feat in ("word", "char"):
        rows.append(f"{feat.capitalize()} & full test & "
                    + " & ".join(f"{T['full'][f'{feat}|{l}']['point']:.1f}" for l in LANGS) + " \\\\")
    for feat in ("word", "char"):
        rows.append(f"{feat.capitalize()} & clean$-$ctrl. & "
                    + " & ".join(cell(T["quality"][f"{feat}|{l}"]["gap_change"]) for l in LANGS) + " \\\\")
    return "\n".join([
        "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{2.1pt}",
        "\\begin{tabular}{@{}ll" + "r" * 7 + "@{}}", "\\toprule",
        "Features & Quantity & " + langs_head() + " \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
        "\\caption{TF-IDF linear-SVM gaps (percentage points). First two rows: English-minus-target Macro-F1 gap on "
        "the full test split (all intervals exclude zero except character features for Hindi and Kannada). Last two rows: change of the gap from control to clean training "
        "on the clean test items; bold intervals exclude zero.}",
        "\\label{tab:tfidf}", ""])


def tokens_table() -> str:
    TW = json.loads((REPO_ROOT / "analysis/southasian/tokens_words.json").read_text(encoding="utf-8"))
    rows = []
    for tk in TOKENIZERS:
        fer = [f"{TW['fertility'][f'{tk}|{l}']['tokens_per_word']:.2f}" for l in [EN, *LANGS]]
        rows.append(f"{TOKNAME[tk]} & tokens/word & " + " & ".join(fer) + " \\\\")
        sub = [f"{TW['fertility'][f'{tk}|{l}']['words_with_subchar_or_unk_pct']:.1f}" for l in [EN, *LANGS]]
        rows.append(" & sub-char.\\,\\% & " + " & ".join(sub) + " \\\\")
    rows.append("\\midrule")
    W = TW["word_stats"]
    rows.append("Words & unseen in train\\,\\% & " + " & ".join(f"{W[l]['test_oov_token_rate']:.1f}" for l in [EN, *LANGS]) + " \\\\")
    rows.append(" & type/token & " + " & ".join(f"{W[l]['train_type_token_ratio']:.3f}" for l in [EN, *LANGS]) + " \\\\")
    rows.append(" & words/utt. & " + " & ".join(f"{W[l]['words_per_test_utterance']:.1f}" for l in [EN, *LANGS]) + " \\\\")
    return "\n".join([
        "\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{@{}ll" + "r" * 8 + "@{}}", "\\toprule",
        " & & EN & " + langs_head() + " \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
        "\\caption{Tokenizers and word statistics on the full test items. \\emph{tokens/word}: tokens per whitespace word; "
        "\\emph{sub-char.\\,\\%}: share of word tokens that receive an unknown or byte-fallback piece, or more pieces than "
        "characters. \\emph{Unseen in train}: share of test word tokens whose form does not occur in the training split; "
        "\\emph{type/token}: distinct word forms per word token in the training split.}",
        "\\label{tab:tokens}", "\\end{table*}", ""])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "app_tfidf.tex").write_text(tfidf_table(), encoding="utf-8")
    (OUT / "app_tokens.tex").write_text(tokens_table(), encoding="utf-8")
    print("wrote", OUT / "app_tfidf.tex", OUT / "app_tokens.tex")


if __name__ == "__main__":
    main()
