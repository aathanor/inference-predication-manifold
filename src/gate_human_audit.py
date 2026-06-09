from __future__ import annotations

from pathlib import Path

import yaml

from common import cli_parser, load_config, path_from_config


def validate_signoff(cfg: dict) -> tuple[bool, list[str]]:
    errors: list[str] = []
    signoff_path = path_from_config(cfg, "human_signoff")
    if not signoff_path.exists():
        return False, [f"Missing human sign-off file: {signoff_path}"]

    with signoff_path.open("r", encoding="utf-8") as f:
        signoff = yaml.safe_load(f) or {}

    auditors = signoff.get("auditors") or []
    if len(auditors) < 2:
        errors.append("Sign-off must list at least two auditors.")

    agreement = signoff.get("agreement") or {}
    if not agreement.get("per_item_recorded", False):
        errors.append("Sign-off must record per-item agreement.")

    threshold = float(cfg["human_audit"]["kappa_threshold"])
    value = agreement.get("value")
    if value is None or float(value) < threshold:
        errors.append(f"Kappa/agreement value must be >= {threshold}; got {value}.")

    curated = signoff.get("curated_stimuli_csv") or cfg["paths"].get("curated_stimuli")
    curated_path = Path(curated)
    if not curated_path.is_absolute():
        curated_path = Path(cfg["_root"]) / curated_path
    if not curated_path.exists():
        errors.append(f"Curated stimuli CSV is missing: {curated_path}")

    return not errors, errors


def main() -> int:
    args = cli_parser("Halt unless the human stimulus audit is complete.").parse_args()
    cfg = load_config(args.config)
    ok, errors = validate_signoff(cfg)
    if not ok:
        print("HUMAN AUDIT GATE FAILED")
        for error in errors:
            print(f"- {error}")
        return 2
    print("HUMAN AUDIT GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
