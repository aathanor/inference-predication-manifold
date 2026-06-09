from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = project_root() / path
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    cfg["_root"] = str(path.parent)
    return cfg


def path_from_config(cfg: dict[str, Any], key: str) -> Path:
    root = Path(cfg["_root"])
    path = Path(cfg["paths"][key])
    return path if path.is_absolute() else root / path


def results_path(cfg: dict[str, Any], name: str) -> Path:
    path = path_from_config(cfg, "results") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def read_csv_with_comments(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def sentence_hash(sentence: str) -> str:
    return hashlib.sha256(sentence.encode("utf-8")).hexdigest()[:24]


def model_key(model_name: str) -> str:
    return model_name.replace("/", "__").replace(":", "_")


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def cli_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="config.yaml")
    return parser
