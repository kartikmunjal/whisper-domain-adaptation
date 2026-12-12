"""Manifest loading, validation, fingerprinting and slice assignment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .features import descriptors_from_file
from .wer import normalize_text

DEFAULT_CONFIG = {
    "id_column": "id",
    "audio_column": "path",
    "text_column": "sentence",
    "cluster_column": "call_id",       # falls back to one cluster per clip if absent
    "domain_vocab": None,              # path relative to the config file
    "bootstrap": {"resamples": 10_000, "seed": 20261208, "ci": 0.95},
    "min_clips_flag": 20,              # display flag only; never gates a result
    "min_clusters_flag": 8,
    "slices": [
        {"name": "silence_fraction", "feature": "silence_fraction",
         "bins": {"method": "quantile", "n": 3}},
        {"name": "speaking_rate", "feature": "speaking_rate_wps",
         "bins": {"method": "quantile", "n": 3}},
        {"name": "snr_band", "feature": "heuristic_snr_db",
         "bins": {"method": "quantile", "n": 3}},
    ],
}


def load_config(path: str | Path | None) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    base = Path(".")
    if path is not None:
        path = Path(path)
        base = path.parent
        user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key, value in user.items():
            if key == "bootstrap":
                cfg["bootstrap"].update(value)
            else:
                cfg[key] = value
    if cfg["domain_vocab"]:
        vocab_path = Path(cfg["domain_vocab"])
        cfg["domain_vocab_path"] = str(vocab_path if vocab_path.is_absolute() else base / vocab_path)
    else:
        cfg["domain_vocab_path"] = None
    return cfg


def load_vocab(path: str | None) -> list[str]:
    if not path:
        return []
    terms = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            terms.append(normalize_text(line))
    return sorted(set(terms))


def contains_term(text: str, vocab: list[str]) -> bool:
    padded = f" {normalize_text(text)} "
    return any(f" {term} " in padded for term in vocab)


def read_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix in (".jsonl", ".json"):
        return pd.read_json(path, lines=path.suffix == ".jsonl")
    raise ValueError(f"Unsupported manifest format: {path.suffix}")


def validate(df: pd.DataFrame, cfg: dict) -> None:
    for key in ("id_column", "audio_column", "text_column"):
        if cfg[key] not in df.columns:
            raise ValueError(f"manifest lacks column {cfg[key]!r} (config {key})")
    if df[cfg["id_column"]].astype(str).duplicated().any():
        raise ValueError("manifest ids are not unique")


def _canonical(value):
    if hasattr(value, "tolist"):          # numpy arrays from parquet list columns
        value = value.tolist()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, sort_keys=True, default=str)
    return None if pd.isna(value) else str(value)


def fingerprint(df: pd.DataFrame) -> str:
    """Content hash independent of row order, file format and index."""
    rows = sorted(
        json.dumps({str(k): _canonical(v) for k, v in row.items()}, sort_keys=True)
        for row in df.to_dict("records")
    )
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def resolve_audio(value: str, audio_root: str | Path | None) -> Path:
    path = Path(str(value).replace("\\", "/"))
    if path.is_absolute() or audio_root is None:
        return path
    return Path(audio_root) / path


def add_features(df: pd.DataFrame, cfg: dict, audio_root) -> pd.DataFrame:
    """Add any slice feature the manifest does not already carry."""
    df = df.copy()
    wanted = {s["feature"] for s in cfg["slices"]}
    if "speaking_rate_wps" in wanted and "speaking_rate_wps" not in df.columns:
        if "duration_seconds" not in df.columns:
            wanted.add("duration_seconds")
        else:
            df["speaking_rate_wps"] = (
                df[cfg["text_column"]].map(lambda t: len(normalize_text(t).split()))
                / df["duration_seconds"]
            )
    missing = [f for f in wanted if f not in df.columns]
    if missing:
        rows = [descriptors_from_file(resolve_audio(p, audio_root))
                for p in df[cfg["audio_column"]]]
        feats = pd.DataFrame(rows, index=df.index)
        for column in feats.columns:
            if column not in df.columns:
                df[column] = feats[column]
        if "speaking_rate_wps" in wanted and "speaking_rate_wps" not in df.columns:
            df["speaking_rate_wps"] = (
                df[cfg["text_column"]].map(lambda t: len(normalize_text(t).split()))
                / df["duration_seconds"]
            )
    still = [f for f in wanted if f not in df.columns]
    if still:
        raise ValueError(f"could not obtain slice features: {still}")
    return df


def assign_bins(values: pd.Series, spec: dict) -> tuple[pd.Series, list[float]]:
    """Return a categorical label per clip (NaN features get no band)."""
    method = spec["method"]
    clean = values.astype(float)
    if method == "quantile":
        n = int(spec["n"])
        edges = list(np.nanquantile(clean, np.linspace(0, 1, n + 1)))
    elif method == "edges":
        edges = [float(e) for e in spec["edges"]]
    else:
        raise ValueError(f"unknown bin method {method!r}")
    inner = edges[1:-1]
    index = np.digitize(clean.fillna(np.nan).to_numpy(), inner, right=False)
    names = []
    for i in range(len(inner) + 1):
        lo = "-inf" if i == 0 else f"{inner[i - 1]:.4g}"
        hi = "+inf" if i == len(inner) else f"{inner[i]:.4g}"
        names.append(f"[{lo}, {hi})")
    labels = pd.Series([names[i] if not np.isnan(v) else None
                        for i, v in zip(index, clean)], index=values.index)
    return labels, edges
