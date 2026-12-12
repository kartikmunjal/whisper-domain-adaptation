"""Call-clustered (paired) bootstrap for corpus-level WER.

Clips from one call share speakers, audio channel and topic, so resampling
clips independently understates uncertainty. Calls (clusters) are resampled
with replacement and every clip in a drawn call comes along. Corpus WER is
sum(errors) / sum(reference words) inside each resample. In paired mode the
same resampled calls are used for both systems, so the interval is for the
difference in WER, not for two separate WERs.
"""

from __future__ import annotations

import numpy as np


def _cluster_sums(values: np.ndarray, cluster_ids: np.ndarray, n_clusters: int,
                  mask: np.ndarray) -> np.ndarray:
    out = np.zeros(n_clusters, dtype=np.float64)
    np.add.at(out, cluster_ids[mask], values[mask])
    return out


def _draw_counts(n_clusters: int, n_resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(
        n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=n_resamples
    ).astype(np.float64)


def encode_clusters(labels) -> tuple[np.ndarray, int]:
    _, ids = np.unique(np.asarray(labels).astype(str), return_inverse=True)
    return ids, int(ids.max()) + 1 if len(ids) else 0


def wer_interval(errors, ref_words, cluster_ids, n_clusters, mask, *,
                 n_resamples=10_000, seed=0, ci=0.95) -> dict:
    """Corpus WER with a cluster-bootstrap interval for the clips in ``mask``."""
    return paired_interval(errors, None, ref_words, cluster_ids, n_clusters, mask,
                           n_resamples=n_resamples, seed=seed, ci=ci)


def paired_interval(errors_a, errors_b, ref_words, cluster_ids, n_clusters, mask, *,
                    n_resamples=10_000, seed=0, ci=0.95) -> dict:
    """If ``errors_b`` is given, the interval is for WER(a) - WER(b)."""
    mask = np.asarray(mask, dtype=bool)
    words = _cluster_sums(np.asarray(ref_words, float), cluster_ids, n_clusters, mask)
    err_a = _cluster_sums(np.asarray(errors_a, float), cluster_ids, n_clusters, mask)
    err_b = (_cluster_sums(np.asarray(errors_b, float), cluster_ids, n_clusters, mask)
             if errors_b is not None else None)
    total_words = words.sum()
    nan = float("nan")
    if total_words == 0 or n_clusters == 0:
        return {"estimate": nan, "ci_low": nan, "ci_high": nan,
                "n_clips": 0, "n_clusters": 0, "n_ref_words": 0}
    numer = err_a - (err_b if err_b is not None else 0.0)
    estimate = numer.sum() / total_words
    counts = _draw_counts(n_clusters, n_resamples, seed)
    den = counts @ words
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = np.where(den > 0, (counts @ numer) / den, np.nan)
    alpha = (1.0 - ci) / 2.0
    low, high = np.nanquantile(boot, [alpha, 1.0 - alpha])
    present = np.unique(cluster_ids[mask])
    return {
        "estimate": float(estimate), "ci_low": float(low), "ci_high": float(high),
        "n_clips": int(mask.sum()), "n_clusters": int(len(present)),
        "n_ref_words": int(total_words),
    }
