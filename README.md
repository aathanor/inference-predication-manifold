# Inference Geometry Apparatus

This project builds a reproducible Python apparatus for testing whether inference as
commitment transmission is geometrically distinct from predication as subsumptive
sentence formation in off-the-shelf sentence embeddings.

The pipeline is intentionally human-gated in two places. Code must not fabricate,
mock, or auto-approve either gate.

## Run Order

1. Generate candidate stimuli:

   ```bash
   python -m stimuli_generate --config config.yaml
   ```

2. Human audit gate:

   ```bash
   python -m gate_human_audit --config config.yaml
   ```

   This requires `data/stimuli/human_signoff.yaml` with at least two auditors,
   recorded agreement, kappa at or above threshold, and a curated CSV path.

3. Artifact audit gate:

   ```bash
   python -m gate_artifact_audit --config config.yaml
   ```

   This must fail unless cheap I-vs-C classifiers are at chance. If they can
   exploit hypothesis-only text or overlap artifacts, geometry runs must stop.

4. Embed curated stimuli:

   ```bash
   python -m embed --config config.yaml
   ```

5. Run geometry stages:

   ```bash
   python -m stage1_separability --config config.yaml
   python -m stage2_dimensionality --config config.yaml
   python -m stage3_transmission --config config.yaml
   python -m leace_erasure --config config.yaml
   python -m stage4_geometry --config config.yaml
   python -m report --config config.yaml
   ```

## Gates

`gate_human_audit.py` halts unless a human sign-off exists and satisfies the
configured agreement threshold. `gate_artifact_audit.py` halts unless bag-of-words
and lexical-overlap I/C classifiers remain within the configured chance band.

These gates are part of the apparatus. They are not tests to be bypassed.

## Primary Result

The report leads with Stage 3 transmission-closure. Stages 1 and 2 are supporting
evidence only; separability alone is not interpreted as an inferential subspace.

## Cross-Lingual Scaffold

The `language` field flows through config and generated stimuli. Multilingual model
configuration is present as a TODO block, but non-English stimuli and cross-lingual
runs are intentionally not generated here.
