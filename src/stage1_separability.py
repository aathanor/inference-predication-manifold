from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score

from common import cli_parser, load_config, model_key, path_from_config, read_csv_with_comments, results_path, set_seed


def online_codelength_bits(X: np.ndarray, y: np.ndarray, seed: int, blocks: list[float]) -> float:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    X = X[order]
    y = y[order]
    classes = np.unique(y)
    boundaries = sorted(set(max(1, min(len(y), int(round(len(y) * f)))) for f in blocks))
    if boundaries[-1] != len(y):
        boundaries.append(len(y))
    all_classes_at = next((i + 1 for i in range(len(y)) if len(np.unique(y[: i + 1])) == len(classes)), len(y))
    boundaries = sorted(set([b if b >= all_classes_at else all_classes_at for b in boundaries]))
    first = boundaries[0]
    total = first * math.log2(len(classes))
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        clf = LogisticRegression(max_iter=2000, solver="liblinear", random_state=seed)
        clf.fit(X[:start], y[:start])
        probs = clf.predict_proba(X[start:end])
        total += log_loss(y[start:end], probs, labels=classes, normalize=False) / math.log(2)
    return float(total)


def linear_probe_selectivity(X: np.ndarray, y: np.ndarray, seed: int, folds: int) -> tuple[float, float, float]:
    n_min = min(np.bincount(pd.Categorical(y).codes))
    cv = StratifiedKFold(n_splits=max(2, min(folds, int(n_min))), shuffle=True, random_state=seed)
    clf = LogisticRegression(max_iter=2000, solver="liblinear", random_state=seed)
    acc = float(cross_val_score(clf, X, y, cv=cv, scoring="accuracy").mean())
    rng = np.random.default_rng(seed)
    y_ctrl = rng.permutation(y)
    ctrl = float(cross_val_score(clf, X, y_ctrl, cv=cv, scoring="accuracy").mean())
    return acc, ctrl, acc - ctrl


def run_stage1(df: pd.DataFrame, X: np.ndarray, seed: int, blocks: list[float], folds: int, model: str) -> dict[str, float | str]:
    y = df["condition"].astype(str).to_numpy()
    code = online_codelength_bits(X, y, seed, blocks)
    rng = np.random.default_rng(seed)
    ctrl_code = online_codelength_bits(X, rng.permutation(y), seed + 1, blocks)
    acc, ctrl_acc, selectivity = linear_probe_selectivity(X, y, seed, folds)
    return {
        "model": model,
        "online_codelength_bits": code,
        "randomized_codelength_bits": ctrl_code,
        "compression_vs_control": ctrl_code / code if code else np.nan,
        "linear_probe_acc": acc,
        "control_probe_acc": ctrl_acc,
        "selectivity": selectivity,
    }


def main() -> int:
    args = cli_parser("Run Stage 1 separability support analyses.").parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    df = read_csv_with_comments(path_from_config(cfg, "curated_stimuli"))
    rows = []
    for spec in cfg["models"]:
        key = model_key(spec["name"])
        data = np.load(results_path(cfg, f"embeddings_{key}.npz"), allow_pickle=True)
        rows.append(run_stage1(df, data["embeddings"], int(cfg["seed"]), cfg["stage1"]["online_blocks"], int(cfg["stage1"]["cv_folds"]), spec["name"]))
    pd.DataFrame(rows).to_csv(results_path(cfg, "stage1_separability.csv"), index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
