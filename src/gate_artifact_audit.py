from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from common import cli_parser, load_config, path_from_config, read_csv_with_comments, results_path, set_seed


TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")


def overlap_features(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for sentence in df["sentence"].astype(str):
        toks = TOKEN_RE.findall(sentence.lower())
        counts = Counter(toks)
        total = max(len(toks), 1)
        unique = len(counts)
        repeats = sum(v - 1 for v in counts.values() if v > 1)
        target_hits = int(any(tok in sentence.lower() for tok in df.get("target_noun", pd.Series([""])).astype(str)))
        rows.append([total, unique / total, repeats / total, target_hits])
    return np.asarray(rows, dtype=float)


def classifier_scores(df: pd.DataFrame, seed: int, cv_folds: int) -> dict[str, float]:
    binary = df[df["condition"].isin(["I", "C"])].copy()
    if binary["condition"].nunique() != 2:
        raise ValueError("Artifact audit requires both I and C items.")
    y = (binary["condition"] == "I").astype(int).to_numpy()
    n_min = int(np.bincount(y).min())
    folds = max(2, min(cv_folds, n_min))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    bow = make_pipeline(
        CountVectorizer(ngram_range=(1, 2), min_df=1),
        LogisticRegression(max_iter=2000, solver="liblinear", random_state=seed),
    )
    bow_acc = float(cross_val_score(bow, binary["sentence"].astype(str), y, cv=cv, scoring="accuracy").mean())

    X_overlap = overlap_features(binary)
    overlap = LogisticRegression(max_iter=2000, solver="liblinear", random_state=seed)
    overlap_acc = float(cross_val_score(overlap, X_overlap, y, cv=cv, scoring="accuracy").mean())
    return {"bow_sentence_only_acc": bow_acc, "lexical_overlap_acc": overlap_acc}


def audit_passes(scores: dict[str, float], chance: float, delta: float) -> bool:
    return all(abs(v - chance) <= delta for v in scores.values())


def write_failure(cfg: dict, scores: dict[str, float]) -> None:
    chance = float(cfg["artifact_audit"]["chance"])
    delta = float(cfg["artifact_audit"]["delta"])
    offenders = [f"{k}: {v:.3f}" for k, v in scores.items() if abs(v - chance) > delta]
    path = results_path(cfg, "artifact_audit_FAILED.md")
    path.write_text(
        "# Artifact Audit Failed\n\n"
        "Cheap I-vs-C classifiers exceeded the configured chance band before geometry.\n\n"
        f"Chance band: {chance - delta:.3f} to {chance + delta:.3f}\n\n"
        "Offending classifiers:\n\n"
        + "\n".join(f"- {item}" for item in offenders)
        + "\n\nFix requires rebuilding and re-auditing stimuli as a human task.\n",
        encoding="utf-8",
    )


def main() -> int:
    args = cli_parser("Halt unless I/C annotation artifacts are at chance.").parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    df = read_csv_with_comments(path_from_config(cfg, "curated_stimuli"))
    scores = classifier_scores(df, int(cfg["seed"]), int(cfg["artifact_audit"]["cv_folds"]))
    pd.DataFrame([scores]).to_csv(results_path(cfg, "artifact_audit.csv"), index=False)
    if not audit_passes(scores, float(cfg["artifact_audit"]["chance"]), float(cfg["artifact_audit"]["delta"])):
        write_failure(cfg, scores)
        print("ARTIFACT AUDIT GATE FAILED")
        print(scores)
        return 3
    print("ARTIFACT AUDIT GATE PASSED")
    print(scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
