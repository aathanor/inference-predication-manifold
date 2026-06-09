from __future__ import annotations

from collections import Counter

import pandas as pd

from common import cli_parser, load_config, path_from_config, set_seed


TAXA = {
    "guitar": ("stringed instrument", "woodwind", "music shop"),
    "hammer": ("hand tool", "measuring device", "hardware store"),
    "oak": ("tree", "flowering shrub", "park"),
    "sparrow": ("bird", "reptile", "garden"),
    "salmon": ("fish", "mammal", "market"),
    "violin": ("stringed instrument", "percussion instrument", "studio"),
    "chisel": ("hand tool", "fastener", "workbench"),
    "maple": ("tree", "grass", "campus"),
    "robin": ("bird", "amphibian", "yard"),
    "trout": ("fish", "insect", "stream"),
    "wrench": ("hand tool", "paintbrush", "garage"),
    "cedar": ("tree", "vine", "trail"),
    "flute": ("woodwind", "stringed instrument", "classroom"),
    "eagle": ("bird", "fish", "cliff"),
    "bicycle": ("vehicle", "musical instrument", "sidewalk"),
}


def rows_for_target(target: str, language: str) -> list[dict[str, str]]:
    hyper, incompatible, place = TAXA.get(target, ("object", "unrelated kind", "room"))
    rows: list[dict[str, str]] = []

    def add(row_id: str, condition: str, subtype: str, sentence: str, premise_ids: str = "", conclusion_id: str = "") -> None:
        rows.append(
            {
                "id": row_id,
                "target_noun": target,
                "language": language,
                "condition": condition,
                "subtype": subtype,
                "sentence": sentence,
                "premise_ids": premise_ids,
                "conclusion_id": conclusion_id,
                "human_label": "",
                "human_notes": "",
            }
        )

    p_templates = [
        f"A {target} is a {hyper}.",
        f"The {target} counts as a {hyper}.",
        f"Classifying the {target} as a {hyper} is correct.",
    ]
    c_templates = [
        f"The {target} was on sale yesterday.",
        f"A {target} sat near the window in the {place}.",
        f"The label beside the {target} was printed clearly.",
    ]
    for i, sentence in enumerate(p_templates):
        add(f"{target}_P_{i:02d}", "P", "subsumption", sentence)
    for i, sentence in enumerate(c_templates):
        add(f"{target}_C_{i:02d}", "C", "declarative", sentence)

    pair_specs = [
        (
            f"If it is a {target}, then it is not a {incompatible}.",
            f"The item is a {target}.",
            f"The item is not a {incompatible}.",
            "incompatibility",
        ),
        (
            f"If the inventory accepts only {hyper}s, then a {target} may be accepted.",
            f"The inventory accepts only {hyper}s.",
            f"A {target} may be accepted.",
            "multipremise",
        ),
        (
            f"If Mara owns only {hyper}s and this object is a {target}, Mara may own this object.",
            f"Mara owns only {hyper}s.",
            f"Mara may own this {target}.",
            "multipremise",
        ),
        (
            f"Nothing that is a {incompatible} is a {target}, so a {target} rules out being a {incompatible}.",
            f"This item is a {target}.",
            f"This item is not a {incompatible}.",
            "incompatibility",
        ),
    ]
    for i, (rule, premise, conclusion, subtype) in enumerate(pair_specs):
        premise_id = f"{target}_I_{i:02d}_premise"
        conclusion_id = f"{target}_I_{i:02d}_conclusion"
        rule_id = f"{target}_I_{i:02d}_rule"
        add(premise_id, "I", subtype, premise, "", conclusion_id)
        add(conclusion_id, "I", subtype, conclusion)
        add(rule_id, "I", subtype, rule, premise_id, conclusion_id)
    return rows


def comment_header(df: pd.DataFrame, min_i: int) -> str:
    counts = Counter(zip(df["target_noun"], df["condition"], df["subtype"]))
    parts = [f"{t}/{c}/{s}={n}" for (t, c, s), n in sorted(counts.items())]
    warnings = []
    for target, group in df.groupby("target_noun"):
        n_i = int((group["condition"] == "I").sum())
        if n_i < min_i:
            warnings.append(f"{target}:I has {n_i} < {min_i}")
    warning_text = "; ".join(warnings) if warnings else "none"
    return "# counts: " + " | ".join(parts) + "\n# WARNING low-count cells: " + warning_text + "\n"


def main() -> int:
    args = cli_parser("Generate candidate P/I/C stimuli.").parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    rows = []
    for target in cfg["targets"]:
        rows.extend(rows_for_target(target, cfg.get("language", "en")))
    df = pd.DataFrame(rows)
    out = path_from_config(cfg, "candidate_stimuli")
    out.parent.mkdir(parents=True, exist_ok=True)
    header = comment_header(df, int(cfg["stimuli"]["min_i_items_per_target"]))
    with out.open("w", encoding="utf-8") as f:
        f.write(header)
        df.to_csv(f, index=False)
    print(f"Wrote {len(df)} candidate rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
