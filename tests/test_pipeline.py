from __future__ import annotations

import numpy as np
import pandas as pd

from gate_artifact_audit import audit_passes, classifier_scores
from stage2_dimensionality import principal_angle_summary
from stage3_transmission import run_stage3


def synthetic_transmission_df(n_targets: int = 8, chain: int = 6) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(11)
    dim = 12
    delta = np.zeros(dim)
    delta[0] = 0.8
    rows = []
    X = []
    for t in range(n_targets):
        base = rng.normal(scale=0.05, size=dim)
        target = f"target{t}"
        for j in range(chain):
            premise_id = f"{target}_premise_{j}"
            conclusion_id = f"{target}_conclusion_{j}"
            premise = base + j * delta + rng.normal(scale=0.005, size=dim)
            conclusion = base + (j + 1) * delta + rng.normal(scale=0.005, size=dim)
            rows.append({"id": premise_id, "target_noun": target, "condition": "I", "subtype": "multipremise", "sentence": premise_id, "premise_ids": "", "conclusion_id": conclusion_id})
            X.append(premise)
            rows.append({"id": conclusion_id, "target_noun": target, "condition": "I", "subtype": "multipremise", "sentence": conclusion_id, "premise_ids": "", "conclusion_id": ""})
            X.append(conclusion)
        for j in range(3):
            rows.append({"id": f"{target}_P_{j}", "target_noun": target, "condition": "P", "subtype": "subsumption", "sentence": "P", "premise_ids": "", "conclusion_id": ""})
            X.append(rng.normal(loc=4.0, scale=0.2, size=dim))
            rows.append({"id": f"{target}_C_{j}", "target_noun": target, "condition": "C", "subtype": "declarative", "sentence": "C", "premise_ids": "", "conclusion_id": ""})
            X.append(rng.normal(loc=-4.0, scale=0.2, size=dim))
    return pd.DataFrame(rows), np.vstack(X)


def synthetic_no_operator_df() -> tuple[pd.DataFrame, np.ndarray]:
    df, X = synthetic_transmission_df()
    rng = np.random.default_rng(12)
    pair_conclusions = df[(df["condition"] == "I") & df["id"].str.contains("conclusion")].index.to_numpy()
    X[pair_conclusions] = rng.normal(scale=2.0, size=(len(pair_conclusions), X.shape[1]))
    return df, X


def test_stage3_detects_transmission_and_closure() -> None:
    df, X = synthetic_transmission_df()
    scores, curves = run_stage3(df, X, seed=7, train_fraction=0.75, closure_steps=3)
    mean_diff = scores[scores["operator"].eq("mean_difference")].iloc[0]
    assert mean_diff["hit_at_1"] >= 0.9
    i_curve = curves[(curves["operator"].eq("mean_difference")) & (curves["condition"].eq("I"))]
    p_curve = curves[(curves["operator"].eq("mean_difference")) & (curves["condition"].eq("P"))]
    assert i_curve["euclidean_residual"].max() < p_curve["euclidean_residual"].min()


def test_stage3_reports_failure_without_consistent_operator() -> None:
    df, X = synthetic_no_operator_df()
    scores, _ = run_stage3(df, X, seed=7, train_fraction=0.75, closure_steps=2)
    mean_diff = scores[scores["operator"].eq("mean_difference")].iloc[0]
    assert mean_diff["hit_at_1"] < 0.5


def test_stage2_containment_detects_low_d_interior() -> None:
    rng = np.random.default_rng(13)
    ambient = 20
    p_basis = np.eye(ambient)[:6]
    i_basis = p_basis[:2]
    P = rng.normal(size=(80, 6)) @ p_basis
    I = rng.normal(size=(80, 2)) @ i_basis
    summary = principal_angle_summary(I, P, k=2, m=6)
    assert summary["projection_energy_ratio"] > 0.98
    assert summary["chordal_distance"] < 0.2


def test_artifact_audit_fails_on_giveaway_token() -> None:
    rows = []
    for i in range(40):
        rows.append({"condition": "I", "sentence": f"therefore giveaway token {i}", "target_noun": "x"})
        rows.append({"condition": "C", "sentence": f"ordinary neutral sentence {i}", "target_noun": "x"})
    df = pd.DataFrame(rows)
    scores = classifier_scores(df, seed=3, cv_folds=5)
    assert not audit_passes(scores, chance=0.5, delta=0.07)
