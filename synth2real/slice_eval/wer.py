"""Per-clip word-error counts.

The normalisation (lower-case, strip punctuation, collapse whitespace) is the
same jiwer transform used by the parent repository's evaluators, so numbers are
comparable with the earlier Earnings-21 reports. It is reproduced here so this
folder can be read and run without the rest of the repository; a test asserts
the two agree.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import jiwer
import numpy as np

TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])


def normalize_text(text: str) -> str:
    """Canonical text form used for domain-term matching (not for WER)."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


@dataclass
class ClipErrors:
    errors: np.ndarray       # substitutions + deletions + insertions, per clip
    ref_words: np.ndarray    # reference word count, per clip
    substitutions: np.ndarray
    deletions: np.ndarray
    insertions: np.ndarray


def clip_errors(references: list[str], hypotheses: list[str]) -> ClipErrors:
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length")
    n = len(references)
    sub = np.zeros(n, dtype=np.int64)
    dele = np.zeros(n, dtype=np.int64)
    ins = np.zeros(n, dtype=np.int64)
    words = np.zeros(n, dtype=np.int64)
    for i, (ref, hyp) in enumerate(zip(references, hypotheses)):
        if not TRANSFORM(str(ref))[0]:
            raise ValueError(f"reference {i} has no words after normalisation")
        out = jiwer.process_words(
            str(ref), str(hyp), reference_transform=TRANSFORM,
            hypothesis_transform=TRANSFORM,
        )
        sub[i], dele[i], ins[i] = out.substitutions, out.deletions, out.insertions
        words[i] = out.hits + out.substitutions + out.deletions
    return ClipErrors(sub + dele + ins, words, sub, dele, ins)
