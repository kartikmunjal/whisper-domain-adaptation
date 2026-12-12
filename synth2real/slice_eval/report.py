"""Slice assembly and text rendering."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .manifest import assign_bins, contains_term
from .stats import encode_clusters, paired_interval


def build_slices(df: pd.DataFrame, cfg: dict, vocab: list[str]) -> tuple[list[tuple[str, str, np.ndarray]], dict]:
    """Return [(group, name, mask)] and the bin edges used."""
    n = len(df)
    slices = [("all", "overall", np.ones(n, dtype=bool))]
    edges_used = {}
    if vocab:
        dom = np.array([contains_term(t, vocab) for t in df[cfg["text_column"]]])
        slices.append(("domain", "domain_terms", dom))
        slices.append(("control", "common_speech", ~dom))
    for spec in cfg["slices"]:
        labels, edges = assign_bins(df[spec["feature"]], spec["bins"])
        edges_used[spec["name"]] = {"feature": spec["feature"], "edges": edges}
        ordered = sorted(labels.dropna().unique(),
                         key=lambda s: float(s.split(",")[0][1:]) if "-inf" not in s else -math.inf)
        for label in ordered:
            slices.append((spec["name"], f"{spec['name']} {label}", (labels == label).to_numpy()))
    return slices, edges_used


def compute_rows(df, cfg, vocab, model_err, ref_err, ref_words) -> tuple[list[dict], dict]:
    cluster_col = cfg["cluster_column"]
    labels = df[cluster_col].astype(str) if cluster_col in df.columns else df[cfg["id_column"]].astype(str)
    cluster_ids, n_clusters = encode_clusters(labels)
    boot = cfg["bootstrap"]
    slices, edges = build_slices(df, cfg, vocab)
    rows = []
    for group, name, mask in slices:
        kw = dict(n_resamples=boot["resamples"], seed=boot["seed"], ci=boot["ci"])
        row = {"group": group, "slice": name,
               "model": paired_interval(model_err, None, ref_words, cluster_ids, n_clusters, mask, **kw)}
        if ref_err is not None:
            row["reference"] = paired_interval(ref_err, None, ref_words, cluster_ids, n_clusters, mask, **kw)
            row["delta_model_minus_reference"] = paired_interval(
                model_err, ref_err, ref_words, cluster_ids, n_clusters, mask, **kw)
        info = row["model"]
        row["low_n"] = bool(info["n_clips"] < cfg["min_clips_flag"]
                            or info["n_clusters"] < cfg["min_clusters_flag"])
        rows.append(row)
    return rows, edges


def _pct(x):
    return "   n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:6.2f}"


def _ci(d):
    return f"{_pct(d['estimate'])} [{_pct(d['ci_low']).strip()}, {_pct(d['ci_high']).strip()}]"


def render(rows: list[dict], header: str, with_reference: bool) -> str:
    lines = [header, ""]
    cols = f"{'slice':<34}{'clips':>6}{'calls':>6}{'words':>7}  {'model WER %':<24}"
    if with_reference:
        cols += f"{'reference WER %':<24}{'model - reference, pp':<26}"
    lines.append(cols + " flag")
    lines.append("-" * len(cols + " flag"))
    last_group = None
    for row in rows:
        if row["group"] != last_group and last_group is not None:
            lines.append("")
        last_group = row["group"]
        m = row["model"]
        line = f"{row['slice']:<34}{m['n_clips']:>6}{m['n_clusters']:>6}{m['n_ref_words']:>7}  {_ci(m):<24}"
        if with_reference and "reference" in row:
            d = row["delta_model_minus_reference"]
            diff = f"{100 * d['estimate']:+6.2f} [{100 * d['ci_low']:+.2f}, {100 * d['ci_high']:+.2f}]" \
                if not math.isnan(d["estimate"]) else "   n/a"
            line += f"{_ci(row['reference']):<24}{diff:<26}"
        line += " low-n" if row["low_n"] else ""
        lines.append(line)
    return "\n".join(lines)
