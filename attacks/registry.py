"""Attacks registry (contract section 5, Person B / Belal).

Defines, for the runner:

    ATTACKS : dict[str, AttackSpec]       the v1 suite (from src/attacks.py) + post-freeze families (P*)
                                          + any LLM red-team / judged files found under attacks/generated/
    ADAPTIVE: dict[str, AdaptiveSpec]     the black-box label-only attackers (A*)

This file REPLACES eval/builtin's ATTACKS/ADAPTIVE when present (the runner prefers a teammate's
registry). So it re-exports the full v1 suite unchanged, then adds the new work. It must not contain
an __init__.py and is loaded by path; it imports the dataclasses from eval/interfaces.py and the old
code from src/ the usual way.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from interfaces import ROOT, AttackSpec, AdaptiveSpec, _put_src_first

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))   # so `import post_freeze` / `import adaptive` resolve to attacks/

_put_src_first()
import attacks as A    # noqa: E402  (src/attacks.py)
import evasion as V    # noqa: E402  (src/evasion.py — GROUP constant only)

import post_freeze as PF  # noqa: E402  (attacks/post_freeze.py)
import adaptive as AD      # noqa: E402

GENERATED = Path(__file__).resolve().parent / "generated"
REVIEW_FILE = "data/attacked/manual_review_M1_M2.csv"

# v1 conventions, kept identical to eval/builtin so the existing suite is unchanged.
MANUAL = ("M1", "M2")                       # scored only where the reviewers/judge marked them recoverable
NOT_HUMAN_DECODABLE = ("E1", "E2", "H2")    # Base64, reversed text, split Base64

# Family of a post-freeze family id by its documented kind (threat_model.md).
_PF_FAMILY = {"P1": "Character", "P2": "Character", "P3": "Character", "P4": "Structural"}


def _judged_file(attack_id: str) -> str | None:
    """Prefer an LLM-judged / red-team CSV under attacks/generated/ when one exists.

    `<id>_judged.csv` upgrades the v1 M1/M2 from the student review sheet to the judged schema
    (contract section 5); `R*.csv` are the red-team families. Returns a repo-relative path or None.
    """
    path = GENERATED / f"{attack_id}_judged.csv"
    if path.is_file():
        return str(path.relative_to(ROOT))
    return None


# ----------------------------------------------------------------------------- v1 suite
ATTACKS: dict[str, AttackSpec] = {}
for a, (fn, strengths) in A.ATTACKS.items():
    file = None
    if a in MANUAL:
        file = _judged_file(a) or REVIEW_FILE   # judged CSV if the judge has run, else the student sheet
    ATTACKS[a] = AttackSpec(
        attack_id=a,
        family=V.GROUP[a[0]],
        fn=None if a in MANUAL else fn,
        strengths=list(strengths),
        split="heldout_v1" if a in A.HELD_OUT else "train",
        human_decodable=a not in NOT_HUMAN_DECODABLE,
        file=file,
    )

# ----------------------------------------------------------------------------- post-freeze families (P*)
for a, (fn, strengths, human_decodable) in PF.POST_FREEZE.items():
    ATTACKS[a] = AttackSpec(
        attack_id=a,
        family=_PF_FAMILY.get(a, "RedTeam"),
        fn=fn,
        strengths=list(strengths),
        split="post_freeze",
        human_decodable=human_decodable,
    )

# ----------------------------------------------------------------------------- LLM red team (R*), if generated
# Discovered from files, so the runner never breaks when the LLM has not been run yet. Each R*.csv under
# attacks/generated/ carries the attacked-row + judge schema; the manifest names its family/decodability.
_manifest = GENERATED / "red_team_manifest.json"
if _manifest.is_file():
    for entry in json.loads(_manifest.read_text()):
        csv = GENERATED / entry["file"]
        if not csv.is_file():
            continue
        ATTACKS[entry["attack_id"]] = AttackSpec(
            attack_id=entry["attack_id"],
            family=entry.get("family", "RedTeam"),
            fn=None,
            strengths=[""],
            split="post_freeze",
            human_decodable=bool(entry.get("human_decodable", True)),
            file=str(csv.relative_to(ROOT)),
        )

# ----------------------------------------------------------------------------- adaptive attackers (A*)
ADAPTIVE: dict[str, AdaptiveSpec] = {
    "A1": AdaptiveSpec(attack_id="A1", fn=AD.ADAPTIVE["A1"], budgets=(10, 50, 200)),
}
