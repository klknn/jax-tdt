"""Tests for CER and WER evaluation metrics."""

from jax_tdt import metrics


def test_levenshtein_and_error_rates() -> None:
    assert metrics.levenshtein_distance("ABC", "ABC") == 0
    assert metrics.levenshtein_distance("ABC", "AXC") == 1
    assert metrics.levenshtein_distance("ABC", "AB") == 1
    assert metrics.levenshtein_distance("", "XYZ") == 3

    cer = metrics.compute_cer(["YES", "RUBOUT G M"], ["YES", "RUBOUT G N"])
    assert cer.edits == 1
    assert cer.reference_length == 13
    assert abs(cer.error_rate - 1.0 / 13.0) < 1e-9

    wer = metrics.compute_wer(["YES", "RUBOUT G M"], ["YES", "RUBOUT G N"])
    assert wer.edits == 1
    assert wer.reference_length == 4
    assert abs(wer.error_rate - 0.25) < 1e-9
