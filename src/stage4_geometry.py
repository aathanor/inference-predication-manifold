from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import rbf_kernel

from common import cli_parser, load_config, model_key, results_path, set_seed


def center_kernel(K: np.ndarray) -> np.ndarray:
    H = np.eye(K.shape[0]) - np.ones_like(K) / K.shape[0]
    return H @ K @ H


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    K = center_kernel(X @ X.T)
    L = center_kernel(Y @ Y.T)
    denom = np.linalg.norm(K) * np.linalg.norm(L)
    return float((K * L).sum() / denom) if denom else np.nan


def rbf_cka(X: np.ndarray, Y: np.ndarray) -> float:
    def gamma(Z):
        D = pairwise_distances(Z)
        med = np.median(D[D > 0])
        return 1.0 / max(2 * med * med, 1e-12)

    K = center_kernel(rbf_kernel(X, gamma=gamma(X)))
    L = center_kernel(rbf_kernel(Y, gamma=gamma(Y)))
    denom = np.linalg.norm(K) * np.linalg.norm(L)
    return float((K * L).sum() / denom) if denom else np.nan


def rsa(X: np.ndarray, Y: np.ndarray) -> float:
    ix = np.triu_indices(X.shape[0], k=1)
    return float(spearmanr(pairwise_distances(X)[ix], pairwise_distances(Y)[ix]).correlation)


def main() -> int:
    args = cli_parser("Run Stage 4 cross-encoder CKA/RSA geometry consistency.").parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    embeddings = {}
    for spec in cfg["models"]:
        key = model_key(spec["name"])
        embeddings[spec["name"]] = np.load(results_path(cfg, f"embeddings_{key}.npz"), allow_pickle=True)["embeddings"]
    rows = []
    for a, b in itertools.combinations(embeddings, 2):
        rows.append({"model_a": a, "model_b": b, "linear_cka": linear_cka(embeddings[a], embeddings[b]), "rbf_cka": rbf_cka(embeddings[a], embeddings[b]), "rsa_spearman": rsa(embeddings[a], embeddings[b])})
    pd.DataFrame(rows).to_csv(results_path(cfg, "stage4_cross_encoder_geometry.csv"), index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
