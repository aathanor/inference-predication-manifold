from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances

from common import cli_parser, load_config, model_key, path_from_config, read_csv_with_comments, results_path, set_seed


def centered(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


def participation_ratio(X: np.ndarray) -> float:
    vals = np.linalg.svd(centered(X), compute_uv=False) ** 2
    denom = np.sum(vals**2)
    return float((np.sum(vals) ** 2) / denom) if denom > 0 else 0.0


def twonn_dimension(X: np.ndarray) -> float:
    D = pairwise_distances(X)
    np.fill_diagonal(D, np.inf)
    nearest = np.sort(D, axis=1)[:, :2]
    mu = nearest[:, 1] / np.maximum(nearest[:, 0], 1e-12)
    mu = np.sort(mu[np.isfinite(mu) & (mu > 1)])
    if len(mu) < 3:
        return np.nan
    F = (np.arange(1, len(mu) + 1) - 0.5) / len(mu)
    x = np.log(mu)
    y = -np.log(1 - F)
    slope = np.polyfit(x, y, 1)[0]
    return float(max(slope, 0.0))


def principal_angle_summary(I: np.ndarray, P: np.ndarray, k: int, m: int) -> dict[str, float]:
    k = min(k, I.shape[0] - 1, I.shape[1])
    m = min(m, P.shape[0] - 1, P.shape[1])
    if k < 1 or m < 1:
        return {"mean_principal_angle_deg": np.nan, "chordal_distance": np.nan, "projection_energy_ratio": np.nan}
    Ui = PCA(n_components=k).fit(centered(I)).components_.T
    Up = PCA(n_components=m).fit(centered(P)).components_.T
    s = np.linalg.svd(Ui.T @ Up, compute_uv=False)
    s = np.clip(s, 0, 1)
    angles = np.arccos(s)
    projected = centered(I) @ Up @ Up.T
    ratio = np.sum(projected**2) / max(np.sum(centered(I) ** 2), 1e-12)
    return {
        "mean_principal_angle_deg": float(np.degrees(np.mean(angles))),
        "chordal_distance": float(np.sqrt(np.sum(np.sin(angles) ** 2))),
        "projection_energy_ratio": float(ratio),
    }


def bootstrap_ci(values: list[float]) -> tuple[float, float]:
    if not values:
        return np.nan, np.nan
    return float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))


def run_stage2(df: pd.DataFrame, X: np.ndarray, seed: int, cfg_stage: dict, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    labels = ["P", "I", "C"]
    idx_by_label = {label: np.where(df["condition"].to_numpy() == label)[0] for label in labels}
    n = min(len(v) for v in idx_by_label.values())
    sampled = {label: rng.choice(idx, size=n, replace=False) for label, idx in idx_by_label.items()}
    rows = []
    plateau_rows = []
    for label, idx in sampled.items():
        Xi = X[idx]
        pr_boot = []
        two_boot = []
        for _ in range(int(cfg_stage["bootstrap"])):
            b = rng.choice(len(Xi), size=len(Xi), replace=True)
            pr_boot.append(participation_ratio(Xi[b]))
            two_boot.append(twonn_dimension(Xi[b]))
        pr_lo, pr_hi = bootstrap_ci(pr_boot)
        two_lo, two_hi = bootstrap_ci(two_boot)
        rows.append(
            {
                "model": model,
                "condition": label,
                "equalized_n": n,
                "participation_ratio": participation_ratio(Xi),
                "participation_ratio_ci_low": pr_lo,
                "participation_ratio_ci_high": pr_hi,
                "twonn_dimension": twonn_dimension(Xi),
                "twonn_ci_low": two_lo,
                "twonn_ci_high": two_hi,
            }
        )
        for frac in cfg_stage["subsample_fracs"]:
            size = max(3, int(round(len(Xi) * float(frac))))
            sub = rng.choice(len(Xi), size=size, replace=False)
            plateau_rows.append({"model": model, "condition": label, "subsample_n": size, "twonn_dimension": twonn_dimension(Xi[sub])})
    containment = principal_angle_summary(X[sampled["I"]], X[sampled["P"]], int(cfg_stage["pca_k"]), int(cfg_stage["pca_m"]))
    rows.append({"model": model, "condition": "I_in_P_containment", "equalized_n": n, **containment})
    return pd.DataFrame(rows), pd.DataFrame(plateau_rows)


def main() -> int:
    args = cli_parser("Run Stage 2 dimensionality and containment support analyses.").parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    df = read_csv_with_comments(path_from_config(cfg, "curated_stimuli"))
    rows = []
    plateaus = []
    for spec in cfg["models"]:
        key = model_key(spec["name"])
        data = np.load(results_path(cfg, f"embeddings_{key}.npz"), allow_pickle=True)
        r, p = run_stage2(df, data["embeddings"], int(cfg["seed"]), cfg["stage2"], spec["name"])
        rows.append(r)
        plateaus.append(p)
    pd.concat(rows, ignore_index=True).to_csv(results_path(cfg, "stage2_dimensionality.csv"), index=False)
    pd.concat(plateaus, ignore_index=True).to_csv(results_path(cfg, "stage2_twonn_plateau.csv"), index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
