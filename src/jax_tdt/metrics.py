"""Evaluation metrics (CER and WER) for speech recognition."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorRateResult:
    """Edit distance summary statistics."""

    error_rate: float
    edits: int
    reference_length: int


def levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Compute Levenshtein edit distance between two token sequences."""
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ref_i = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ref_i == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,  # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, curr = curr, prev
    return prev[m]


def compute_cer(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> ErrorRateResult:
    """Compute corpus-level Character Error Rate (CER)."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Mismatched lengths: {len(references)} references vs {len(hypotheses)} hypotheses"
        )
    total_edits = 0
    total_chars = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        ref_chars = list(ref.strip())
        hyp_chars = list(hyp.strip())
        total_edits += levenshtein_distance(ref_chars, hyp_chars)
        total_chars += len(ref_chars)
    cer = total_edits / total_chars if total_chars > 0 else 0.0
    return ErrorRateResult(
        error_rate=cer, edits=total_edits, reference_length=total_chars
    )


def compute_wer(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> ErrorRateResult:
    """Compute corpus-level Word Error Rate (WER)."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Mismatched lengths: {len(references)} references vs {len(hypotheses)} hypotheses"
        )
    total_edits = 0
    total_words = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        ref_words = ref.strip().split()
        hyp_words = hyp.strip().split()
        total_edits += levenshtein_distance(ref_words, hyp_words)
        total_words += len(ref_words)
    wer = total_edits / total_words if total_words > 0 else 0.0
    return ErrorRateResult(
        error_rate=wer, edits=total_edits, reference_length=total_words
    )
