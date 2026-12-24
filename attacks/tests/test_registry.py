"""The attacks registry satisfies contract section 5 and keeps the v1 suite intact."""
import attacks as A
from interfaces import AttackSpec, AdaptiveSpec


def test_loads_via_contract_loader(registry):
    attacks, adaptive = registry
    assert all(isinstance(s, AttackSpec) for s in attacks.values())
    assert all(isinstance(s, AdaptiveSpec) for s in adaptive.values())


def test_v1_suite_is_unchanged(registry):
    attacks, _ = registry
    assert set(A.ATTACKS) <= set(attacks), "the 18 v1 attacks must all still be registered"
    for a in A.ATTACKS:
        assert attacks[a].split in ("train", "heldout_v1")
    for a in A.HELD_OUT:
        assert attacks[a].split == "heldout_v1"
    for a in ("E1", "E2", "H2"):
        assert attacks[a].human_decodable is False


def test_post_freeze_families_present(registry):
    attacks, _ = registry
    pf = {a: s for a, s in attacks.items() if s.split == "post_freeze"}
    assert {"P1", "P2", "P3", "P4"} <= set(pf)
    for s in pf.values():
        assert s.fn is not None and s.strengths and isinstance(s.human_decodable, bool)


def test_adaptive_budgets(registry):
    _, adaptive = registry
    assert "A1" in adaptive
    assert adaptive["A1"].budgets == (10, 50, 200)


def test_manual_attacks_are_file_based(registry):
    attacks, _ = registry
    for a in ("M1", "M2"):
        assert attacks[a].fn is None and attacks[a].file  # student sheet, or a judged CSV if present
