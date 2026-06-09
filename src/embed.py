from __future__ import annotations

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from common import cli_parser, load_config, model_key, path_from_config, read_csv_with_comments, results_path, sentence_hash, set_seed, write_json


def cache_file(cfg: dict, model_name: str, sentence: str):
    root = path_from_config(cfg, "embedding_cache") / model_key(model_name)
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{sentence_hash(sentence)}.npy"


def embed_sentences(cfg: dict, model_spec: dict, sentences: list[str]) -> np.ndarray:
    model_name = model_spec["name"]
    model = SentenceTransformer(model_name)
    vectors = []
    missing = []
    missing_idx = []
    for i, sentence in enumerate(sentences):
        path = cache_file(cfg, model_name, sentence)
        if path.exists():
            vectors.append(np.load(path))
        else:
            vectors.append(None)
            missing.append(sentence)
            missing_idx.append(i)
    if missing:
        encoded = model.encode(
            missing,
            convert_to_numpy=True,
            normalize_embeddings=bool(model_spec.get("normalize", True)),
            show_progress_bar=True,
        )
        for sentence, vec, idx in zip(missing, encoded, missing_idx):
            np.save(cache_file(cfg, model_name, sentence), vec)
            vectors[idx] = vec
    return np.vstack(vectors)


def main() -> int:
    args = cli_parser("Embed curated stimuli with all configured encoders.").parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    df = read_csv_with_comments(path_from_config(cfg, "curated_stimuli"))
    manifest = {"seed": cfg["seed"], "models": []}
    for model_spec in tqdm(cfg["models"], desc="models"):
        X = embed_sentences(cfg, model_spec, df["sentence"].astype(str).tolist())
        key = model_key(model_spec["name"])
        out = results_path(cfg, f"embeddings_{key}.npz")
        np.savez_compressed(out, ids=df["id"].astype(str).to_numpy(), embeddings=X)
        manifest["models"].append(
            {
                "name": model_spec["name"],
                "dim": int(X.shape[1]),
                "pooling": model_spec.get("pooling"),
                "normalize": bool(model_spec.get("normalize", True)),
                "output": str(out),
            }
        )
    write_json(results_path(cfg, "embedding_manifest.json"), manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
