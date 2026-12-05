"""Unit tests for Malaysian plate correction and validation (run: python -m pytest tests)."""
import pytest

from alpr.plate_rules import check, correct, read_and_check


@pytest.mark.parametrize("raw, expected", [
    ("WXY1234", "WXY1234"),      # already valid: unchanged
    ("WXY12O4", "WXY1204"),      # O in the number -> 0
    ("WXYI234", "WXY1234"),      # I in the number -> 1
    ("8KA1234", "BKA1234"),      # 8 in the prefix -> B
    ("WD4567C", "WD4567C"),      # suffix letter kept
    ("QAA 1234 A", "QAA1234A"),  # spaces removed
    ("PATRIOT88", "PATRIOT88"),  # special series untouched
    ("", ""),
])
def test_correct(raw, expected):
    assert correct(raw) == expected


@pytest.mark.parametrize("text, status", [
    ("WXY1234", "valid"),
    ("WD4567C", "valid"),
    ("QAA1234A", "valid"),
    ("KV1234", "valid"),
    ("ZA1234", "valid"),          # military
    ("PUTRAJAYA1", "special"),
    ("WOA1234", "invalid"),       # O not issued
    ("WIA1234", "invalid"),       # I not issued
    ("WZA1234", "invalid"),       # Z reserved for military
    ("WXY0123", "invalid"),       # leading zero
    ("WXY12345", "invalid"),      # > 9999
    ("ABCD123", "invalid"),       # 4-letter prefix
    ("XAB1234", "invalid"),       # X is not a state code
    ("1234ABC", "invalid"),       # wrong layout
    ("W", "invalid"),
])
def test_check(text, status):
    result = check(text)
    assert result.status == status, result.reasons
    if status == "invalid":
        assert result.reasons


def test_region():
    assert check("QAA1234A").region == "Sarawak"
    assert check("KV1234").region == "Langkawi"


def test_read_and_check_repairs_before_judging():
    assert read_and_check("WXY12O4").status == "valid"
