from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_distances

from common import cli_parser, load_config, model_key, path_from_config, read_csv_with_comments, results_path, set_seed


def mean_difference_operator(P_train: np.ndarray, C_train: np.ndarray):
    delta = (C_train - P_train).mean(axis=0)
    return lambda X: X + delta


def ridge_operator(P_train: np.ndarray, C_train: np.ndarray, alpha: float):
    reg = Ridge(alpha=alpha)
    reg.fit(P_train, C_train)
    return reg.predict


def transmission_metrics(premise: np.ndarray, true_conclusion: np.ndarray, candidates: np.ndarray, op) -> dict[str, float]:
    pred = op(premise)
    cos_true = np.diag(cosine_distances(pred, true_conclusion))
    eu_true = np.linalg.norm(pred - true_conclusion, axis=1)
    cos_cand = cosine_distances(pred, candidates)
    eu_cand = np.linalg.norm(candidates[None, :, :] - pred[:, None, :], axis=2)
    cos_ranks = []
    eu_ranks = []
    for i in range(pred.shape[0]):
        cos_ranks.append(1 + int(np.sum(cos_cand[i] < cos_true[i])))
        eu_ranks.append(1 + int(np.sum(eu_cand[i] < eu_true[i])))
    out = {
        "mean_cosine_rank": float(np.mean(cos_ranks)),
        "mean_euclidean_rank": float(np.mean(eu_ranks)),
        "mean_cosine_distance_true": float(np.mean(cos_true)),
        "mean_euclidean_distance_true": float(np.mean(eu_true)),
    }
    for k in (1, 5, 10):
        out[f"hit_at_{k}"] = float(np.mean(np.asarray(cos_ranks) <= k))
    return out


def closure_curve(start: np.ndarray, manifold: np.ndarray, op, steps: int) -> pd.DataFrame:
    current = start.copy()
    rows = []
    for step in range(steps + 1):
        cos = cosine_distances(current, manifold).min(axis=1)
        eu = np.min(np.linalg.norm(manifold[None, :, :] - current[:, None, :], axis=2), axis=1)
        rows.append({"step": step, "cosine_residual": float(cos.mean()), "euclidean_residual": float(eu.mean())})
        current = op(current)
    return pd.DataFrame(rows)


def build_i_pairs(df: pd.DataFrame, X: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    id_to_idx = {str(row.id): i for i, row in df.reset_index(drop=True).iterrows()}
    pair_rows = df[(df["condition"] == "I") & df["conclusion_id"].fillna("").astype(str).ne("")]
    premises = []
    conclusions = []
    kept = []
    for _, row in pair_rows.iterrows():
        premise_id = str(row["id"])
        conclusion_id = str(row["conclusion_id"])
        if premise_id in id_to_idx and conclusion_id in id_to_idx:
            premises.append(X[id_to_idx[premise_id]])
            conclusions.append(X[id_to_idx[conclusion_id]])
            kept.append(row)
    if not premises:
        raise ValueError("No linked I premise/conclusion pairs found.")
    return pd.DataFrame(kept), np.vstack(premises), np.vstack(conclusions)


def target_split(targets: np.ndarray, train_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.array(sorted(set(targets)))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_train = max(1, min(len(uniq) - 1, int(round(len(uniq) * train_fraction)))) if len(uniq) > 1 else 1
    train_targets = set(uniq[:n_train])
    train = np.array([t in train_targets for t in targets])
    return train, ~train


def run_stage3(df: pd.DataFrame, X: np.ndarray, seed: int, train_fraction: float = 0.7, ridge_alpha: float = 1.0, closure_steps: int = 5, model: str = "synthetic") -> tuple[pd.DataFrame, pd.DataFrame]:
    pair_df, P, C = build_i_pairs(df, X)
    train_mask, test_mask = target_split(pair_df["target_noun"].astype(str).to_numpy(), train_fraction, seed)
    if not test_mask.any():
        test_mask = ~train_mask
    candidates = X
    conclusion_manifold = C
    rows = []
    curves = []
    for op_name, op in {
        "mean_difference": mean_difference_operator(P[train_mask], C[train_mask]),
        "ridge": ridge_operator(P[train_mask], C[train_mask], ridge_alpha),
    }.items():
        metrics = transmission_metrics(P[test_mask], C[test_mask], candidates, op)
        rows.append({"model": model, "operator": op_name, "condition": "I", **metrics})
        curve = closure_curve(C[test_mask], conclusion_manifold, op, closure_steps)
        curve["model"] = model
        curve["operator"] = op_name
        curve["condition"] = "I"
        curves.append(curve)

        p_items = X[df["condition"].eq("P").to_numpy()]
        if len(p_items):
            p_curve = closure_curve(p_items, conclusion_manifold, op, closure_steps)
            p_curve["model"] = model
            p_curve["operator"] = op_name
            p_curve["condition"] = "P"
            curves.append(p_curve)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def main() -> int:
    args = cli_parser("Run Stage 3 transmission-closure.").parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    df = read_csv_with_comments(path_from_config(cfg, "curated_stimuli"))
    all_scores = []
    all_curves = []
    for spec in cfg["models"]:
        key = model_key(spec["name"])
        data = np.load(results_path(cfg, f"embeddings_{key}.npz"), allow_pickle=True)
        scores, curves = run_stage3(
            df,
            data["embeddings"],
            int(cfg["seed"]),
            float(cfg["stage3"]["train_target_fraction"]),
            float(cfg["stage3"]["ridge_alpha"]),
            int(cfg["stage3"]["closure_steps"]),
            spec["name"],
        )
        all_scores.append(scores)
        all_curves.append(curves)
    pd.concat(all_scores, ignore_index=True).to_csv(results_path(cfg, "stage3_transmission_scores.csv"), index=False)
    pd.concat(all_curves, ignore_index=True).to_csv(results_path(cfg, "stage3_closure_curves.csv"), index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
