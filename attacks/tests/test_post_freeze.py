"""Post-freeze families change the email, keep the secret human-recoverable, and re-locate the span."""
import json

import pytest

import post_freeze as PF


@pytest.mark.parametrize("attack_id", ["P1", "P2", "P3", "P4"])
def test_changes_and_recovers(attack_id, sensitive_row, rng):
    fn, strengths, human = PF.POST_FREEZE[attack_id]
    for strength in strengths:
        res = fn(dict(sensitive_row), rng, strength)
        assert res.body != sensitive_row["body"], f"{attack_id}/{strength} did not change the email"
        assert res.recoverable is True, f"{attack_id}/{strength} secret not recoverable"


def test_relocated_span_points_at_the_secret(sensitive_row, rng):
    # The gold secret characters must still live inside the re-located span (P4 moves them to a table).
    res = PF.p4_keyvalue(dict(sensitive_row), rng, "full")
    assert res.spans, "P4 must re-locate the span into the table"
    sp = res.spans[0]
    assert res.body[sp["start"]:sp["end"]] == "Tr0ub4dour-99"


def test_invisible_chars_are_invisible(sensitive_row, rng):
    # P2 inserts default-ignorable characters: stripping them returns the original body.
    res = PF.p2_invisible(dict(sensitive_row), rng, "full")
    assert PF._strip_invisible(res.body) == sensitive_row["body"]


def test_combining_marks_strip_back(sensitive_row, rng):
    res = PF.p1_combining(dict(sensitive_row), rng, "full")
    assert PF._strip_combining(res.body) == sensitive_row["body"]
