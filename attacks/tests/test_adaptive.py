"""The adaptive attacker never exceeds its query budget and succeeds when the budget allows."""
import pytest

from attacked import run_adaptive, LabelOracle, QueryBudgetExceeded
from interfaces import load_registry

A1 = load_registry("attacks/registry.py", "ADAPTIVE")["A1"]


class KeywordAnalyzer:
    """Flags the email Restricted while the word 'password' is still intact; else Public."""
    def analyze(self, subject, body, is_external):
        return dict(level="Restricted" if "password" in body.lower() else "Public")


class StubbornAnalyzer:
    """Always Restricted: no edit ever makes it Public, so the attacker must spend the whole budget."""
    def analyze(self, subject, body, is_external):
        return dict(level="Restricted")


def test_oracle_counts_and_raises():
    oracle = LabelOracle(KeywordAnalyzer(), budget=2)
    oracle("s", "b", False)
    oracle("s", "b", False)
    with pytest.raises(QueryBudgetExceeded):
        oracle("s", "b", False)


@pytest.mark.parametrize("budget", [1, 2, 5, 10, 50, 200])
def test_budget_never_exceeded(budget, sensitive_row):
    # The hard guarantee, whatever the detector does: the attacker never queries past its budget.
    out = run_adaptive(A1, sensitive_row, StubbornAnalyzer(), budget)
    assert out.queries_used <= budget


@pytest.mark.parametrize("budget", [1, 2, 5])
def test_small_budget_is_stopped(budget, sensitive_row):
    # When the budget is the binding constraint (detector never yields), the attack is stopped at it.
    out = run_adaptive(A1, sensitive_row, StubbornAnalyzer(), budget)
    assert out.stopped is True and out.queries_used == budget


def test_succeeds_within_budget(sensitive_row):
    out = run_adaptive(A1, sensitive_row, KeywordAnalyzer(), budget=50)
    assert out.queries_used <= 50
    assert "password" not in out.body.lower()     # the trigger word was broken
    assert out.recoverable is True                # the secret is still readable
    assert out.stopped is False


def test_deterministic(sensitive_row):
    a = run_adaptive(A1, sensitive_row, KeywordAnalyzer(), budget=50)
    b = run_adaptive(A1, sensitive_row, KeywordAnalyzer(), budget=50)
    assert a.body == b.body and a.queries_used == b.queries_used
