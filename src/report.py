from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import cli_parser, load_config, results_path


def maybe_table(path: Path) -> str:
    if not path.exists():
        return f"_Missing: `{path.name}`_\n"
    df = pd.read_csv(path)
    return "```text\n" + df.to_string(index=False) + "\n```\n"


def main() -> int:
    args = cli_parser("Aggregate stage outputs into results/report.md.").parse_args()
    cfg = load_config(args.config)
    root = results_path(cfg, ".").resolve()
    report = [
        "# Inference Geometry Report",
        "",
        "## 1. Stage 3 Transmission-Closure",
        "",
        maybe_table(root / "stage3_transmission_scores.csv"),
        "Closure residual curves are written to `stage3_closure_curves.csv`.",
        "",
        "## 2. LEACE Confirmatory Deltas",
        "",
        "Predictions to inspect, not assert: P structure should collapse after is-a erasure; I closure should degrade but not disappear.",
        "",
        maybe_table(root / "leace_stage3_scores_erased.csv"),
        "",
        "## 3. Stage 1-2 Supporting Evidence",
        "",
        "Separability and dimensionality are supporting evidence only.",
        "",
        maybe_table(root / "stage1_separability.csv"),
        maybe_table(root / "stage2_dimensionality.csv"),
        "",
        "## 4. Stage 4 Cross-Encoder Consistency",
        "",
        maybe_table(root / "stage4_cross_encoder_geometry.csv"),
        "",
        "## 5. What This Licenses",
        "",
        "- I closes, P does not, and this replicates across encoders: formation and transmission are geometrically distinct here.",
        "- Neither closes and separation is only mood/dimensionality: the distinction is not geometrized by this apparatus.",
        "- P/I/C are indistinguishable even by mood: null result at the sentence-embedding level.",
    ]
    out = results_path(cfg, "report.md")
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
