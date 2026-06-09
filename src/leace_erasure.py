from __future__ import annotations

import numpy as np
import pandas as pd

from common import cli_parser, load_config, model_key, path_from_config, read_csv_with_comments, results_path, set_seed
from stage1_separability import run_stage1
from stage3_transmission import run_stage3


def estimate_direction(df: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    p = X[df["condition"].eq("P").to_numpy()]
    other = X[~df["condition"].eq("P").to_numpy()]
    direction = p.mean(axis=0) - other.mean(axis=0)
    norm = np.linalg.norm(direction)
    if norm == 0:
        return direction
    return direction / norm


def leace_like_linear_erasure(X: np.ndarray, direction: np.ndarray) -> np.ndarray:
    if np.linalg.norm(direction) == 0:
        return X.copy()
    u = direction.reshape(-1, 1)
    projection = np.eye(X.shape[1]) - u @ u.T
    return X @ projection


def main() -> int:
    args = cli_parser("Erase a linear is-a/subsumption direction and rerun confirmatory analyses.").parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    df = read_csv_with_comments(path_from_config(cfg, "curated_stimuli"))
    stage1_rows = []
    stage3_rows = []
    closure_rows = []
    notes = []
    for spec in cfg["models"]:
        key = model_key(spec["name"])
        X = np.load(results_path(cfg, f"embeddings_{key}.npz"), allow_pickle=True)["embeddings"]
        direction = estimate_direction(df, X)
        erased = leace_like_linear_erasure(X, direction)
        np.savez_compressed(results_path(cfg, f"embeddings_{key}_leace_erased.npz"), embeddings=erased)
        row = run_stage1(df, erased, int(cfg["seed"]), cfg["stage1"]["online_blocks"], int(cfg["stage1"]["cv_folds"]), spec["name"])
        row["erasure"] = "linear_subsumption_direction"
        stage1_rows.append(row)
        scores, curves = run_stage3(
            df,
            erased,
            int(cfg["seed"]),
            float(cfg["stage3"]["train_target_fraction"]),
            float(cfg["stage3"]["ridge_alpha"]),
            int(cfg["stage3"]["closure_steps"]),
            spec["name"],
        )
        scores["erasure"] = "linear_subsumption_direction"
        curves["erasure"] = "linear_subsumption_direction"
        stage3_rows.append(scores)
        closure_rows.append(curves)
        notes.append({"model": spec["name"], "direction_norm": float(np.linalg.norm(direction))})
    pd.DataFrame(stage1_rows).to_csv(results_path(cfg, "leace_stage1_erased.csv"), index=False)
    pd.concat(stage3_rows, ignore_index=True).to_csv(results_path(cfg, "leace_stage3_scores_erased.csv"), index=False)
    pd.concat(closure_rows, ignore_index=True).to_csv(results_path(cfg, "leace_stage3_closure_erased.csv"), index=False)
    pd.DataFrame(notes).to_csv(results_path(cfg, "leace_notes.csv"), index=False)
    results_path(cfg, "leace_caveat.md").write_text(
        "# LEACE Caveat\n\n"
        "This implementation removes a closed-form linear subsumption direction estimated from P-vs-other means. "
        "Linear erasure cannot remove nonlinear structure, so surviving I transmission-closure after erasure is suggestive, not conclusive.\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
