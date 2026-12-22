"""Shared interfaces of the v2 evaluation: the dataclasses of eval/contract.md and the registry loader.

Sections 3-5 of the contract define what each registry exposes:

  detectors/registry.py   PIPELINES: dict[str, PipelineSpec]
  defences/registry.py    DEFENCES:  dict[str, DefenceSpec]
  attacks/registry.py     ATTACKS:   dict[str, AttackSpec]   and   ADAPTIVE: dict[str, AdaptiveSpec]

A registry gets the classes with `from interfaces import PipelineSpec` and the existing code with
`import attacks as A`, `import detectors as D`. Both work because load_registry() prepares the imports
before it runs the registry file.

Annotations are evaluated on purpose (no `from __future__ import annotations`): the tests compare the
fields, types and defaults below with the code blocks in the contract.
"""
import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, runtime_checkable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# New top-level folders that share their name with a module in src/.
_CLASHING_NAMES = ("attacks", "detectors")


# ----------------------------------------------------------------------------- analyzers (section 3)
@runtime_checkable
class Analyzer(Protocol):
    """What PipelineSpec.build and DefenceSpec.wrap return.

    `score` and `threshold` are optional in the contract, so they are not part of this protocol;
    an analyzer that has them also satisfies ScoringAnalyzer."""

    def analyze(self, subject: str, body: str, is_external: bool) -> dict:
        """Keys: categories (list[str]), level (str), action (str), detections (list[Detection] from
        src/detectors.py), masked (str), explanation (str)."""
        ...


@runtime_checkable
class ScoringAnalyzer(Analyzer, Protocol):
    """An Analyzer that can also be used for ROC curves and detection at a matched false-alarm rate."""

    threshold: float

    def score(self, subject: str, body: str) -> float:
        """Continuous, higher = more likely sensitive. The email is flagged at the deployed setting
        exactly when score >= threshold."""
        ...


# ----------------------------------------------------------------------------- pipelines (section 3)
@dataclass
class PipelineSpec:
    """build(train_df: pd.DataFrame, val_df: Optional[pd.DataFrame], seed: int, cfg: dict) -> Analyzer

    Untrainable pipelines ignore train_df and val_df. Must be deterministic given seed."""
    name: str
    build: Callable[..., "Analyzer"]
    trainable: bool
    needs_gpu: bool = False
    mapped_categories: tuple = ("CREDENTIAL", "FINANCIAL", "PERSONAL_ID", "BUSINESS_CONFIDENTIAL")


# ----------------------------------------------------------------------------- defences (section 4)
@dataclass
class DefenceSpec:
    """wrap(spec: PipelineSpec, train_df, val_df, seed: int, cfg: dict) -> Analyzer

    trainable_only is True for adv and norm+adv, which are skipped for untrainable pipelines."""
    name: str
    wrap: Callable[..., "Analyzer"]
    trainable_only: bool


# ----------------------------------------------------------------------------- attacks (section 5)
@dataclass
class AttackSpec:
    """fn(row: dict, rng: random.Random, strength: str) -> AttackResult (src/attacks.py), or None for a
    pre-generated attack, whose rows are read from `file` (a CSV under attacks/generated/).

    split is "train", "heldout_v1" or "post_freeze"."""
    attack_id: str
    family: str
    fn: Optional[Callable]
    strengths: list
    split: str
    human_decodable: bool
    file: Optional[str] = None


@dataclass
class AdaptiveSpec:
    """fn(row: dict, oracle: Callable[[str, str, bool], str], budget: int, rng) -> AttackResult

    oracle(subject, body, is_external) returns only the predicted level. The runner counts the queries
    and stops the attack at the budget."""
    attack_id: str
    fn: Callable
    budgets: tuple = (10, 50, 200)


# ----------------------------------------------------------------------------- registry loading
def _put_src_first() -> None:
    """Make src/ the first entry of sys.path, and refuse to go on if a clashing name is already taken."""
    src = str(SRC)
    sys.path[:] = [src] + [p for p in sys.path if p != src]
    importlib.invalidate_caches()
    for name in _CLASHING_NAMES:
        module = sys.modules.get(name)
        if module is None:
            continue
        origin = getattr(module, "__file__", None)
        if origin is None or Path(origin).resolve() != SRC / f"{name}.py":
            raise ImportError(f"'{name}' was already imported from {origin or 'a folder without __init__.py'}, "
                              f"not from {SRC / (name + '.py')}. Do not import the {name}/ folder as a package.")


def load_registry(path, attr: str) -> Any:
    """Run the registry.py at `path` and return its attribute `attr` (e.g. "PIPELINES").

    The file is imported by path under a unique module name, so it never takes the name of a module in
    src/. A relative path is resolved against the repository root. Each file runs once per process:
    asking for ATTACKS and then ADAPTIVE returns two attributes of the same module.

    Raises FileNotFoundError if there is no such file, ImportError if its folder is a package or a name
    from src/ is already taken, and AttributeError if the registry does not define `attr`. An exception
    raised by the registry itself is passed on unchanged."""
    path = Path(path)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"registry not found: {path}")
    if (path.parent / "__init__.py").exists():
        raise ImportError(f"{path.parent} must not contain an __init__.py (contract, section 1)")

    _put_src_first()
    # The same classes whether this file was imported as `interfaces` or as `eval.interfaces`.
    sys.modules.setdefault("interfaces", sys.modules[__name__])

    name = f"_dlp_registry_{path.parent.name}_{hashlib.sha256(str(path).encode()).hexdigest()[:12]}"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module      # before running it: @dataclass looks its module up here
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]       # a half-loaded registry must not be returned next time
            raise
    if not hasattr(module, attr):
        raise AttributeError(f"{path} does not define {attr}")
    return getattr(module, attr)
