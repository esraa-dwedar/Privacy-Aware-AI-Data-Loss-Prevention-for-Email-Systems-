"""Tests for eval/interfaces.py. Run from the repository root: python -m pytest eval/tests"""
import dataclasses
import random
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Callable, Optional

import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
import interfaces as I  # noqa: E402

SPECS = ["PipelineSpec", "DefenceSpec", "AttackSpec", "AdaptiveSpec"]


@pytest.fixture(autouse=True)
def clean_import_state():
    """Each test starts and ends with the same sys.path and without modules loaded by another test."""
    path, modules = list(sys.path), dict(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - set(modules):
        if name in ("attacks", "detectors", "normalize") or name.startswith("_dlp_registry_"):
            del sys.modules[name]


def write_registry(folder, code):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "registry.py"
    path.write_text(textwrap.dedent(code))
    return path


def contract_classes():
    """The dataclasses exactly as written in the python blocks of the contract."""
    blocks = re.findall(r"```python\n(.*?)```", (EVAL / "contract.md").read_text(encoding="utf-8"), re.S)
    ns = {"dataclass": dataclasses.dataclass, "Callable": Callable, "Optional": Optional}
    for block in blocks:
        if "@dataclass" in block:
            # pandas is only named in the contract's comments, so the import is not needed here
            exec(block.replace("import pandas as pd", ""), ns)
    return ns


# ------------------------------------------------------------------ the dataclasses match the contract
@pytest.mark.parametrize("name", SPECS)
def test_spec_matches_contract(name):
    describe = lambda cls: [(f.name, f.type, f.default, f.default_factory) for f in dataclasses.fields(cls)]
    assert describe(getattr(I, name)) == describe(contract_classes()[name])


def test_src_pipelines_satisfy_analyzer():
    sys.path.insert(0, str(I.SRC))
    import detectors as D
    pipe = D.DLPPipeline([D.RegexDetector()])
    assert isinstance(pipe, I.Analyzer)
    assert not isinstance(pipe, I.ScoringAnalyzer)       # no score/threshold today
    assert not isinstance(object(), I.Analyzer)
    out = pipe.analyze("Card", "card 4111 1111 1111 1111", False)
    assert set(out) == {"categories", "level", "action", "detections", "masked", "explanation"}
    pipe.score, pipe.threshold = (lambda subject, body: 1.0), 0.5
    assert isinstance(pipe, I.ScoringAnalyzer)


# ------------------------------------------------------------------ load_registry
def test_attack_registry_uses_src_attacks(tmp_path):
    path = write_registry(tmp_path / "attacks", """
        import attacks as A
        from interfaces import AttackSpec, AdaptiveSpec
        ATTACKS = {"C2": AttackSpec("C2", "Character", *A.ATTACKS["C2"], split="train", human_decodable=True)}
        ADAPTIVE = {"A1": AdaptiveSpec("A1", lambda row, oracle, budget, rng: None)}
    """)
    sys.path.insert(0, str(tmp_path))                    # the worst case: the attacks/ folder comes first
    attacks = I.load_registry(path, "ATTACKS")
    assert sys.path[0] == str(I.SRC)
    assert Path(sys.modules["attacks"].__file__).resolve() == I.SRC / "attacks.py"
    spec = attacks["C2"]
    assert isinstance(spec, I.AttackSpec) and spec.file is None
    row = dict(subject="s", body="card 4111", spans='[{"field":"body","start":5,"end":9,"category":"FINANCIAL"}]')
    result = spec.fn(row, random.Random(0), spec.strengths[0])
    assert re.fullmatch(r"card 4[._-]1[._-]1[._-]1", result.body)
    assert I.load_registry(path, "ADAPTIVE")["A1"].budgets == (10, 50, 200)


def test_detector_and_attack_registries_together(tmp_path):
    det = write_registry(tmp_path / "detectors", """
        import detectors as D
        from interfaces import PipelineSpec
        PIPELINES = {"regex": PipelineSpec("regex", lambda *a: D.DLPPipeline([D.RegexDetector()]), False)}
    """)
    att = write_registry(tmp_path / "attacks", "import attacks as A\nATTACKS = dict(A.ATTACKS)\n")
    pipelines, attacks = I.load_registry(det, "PIPELINES"), I.load_registry(att, "ATTACKS")
    assert len(attacks) == 18
    analyzer = pipelines["regex"].build(None, None, 42, {})
    assert isinstance(analyzer, I.Analyzer)
    assert analyzer.analyze("", "SSN 123-45-6789", True)["action"] == "Mask"


def test_same_file_name_gets_different_modules_and_runs_once(tmp_path):
    a = write_registry(tmp_path / "one" / "defences", "DEFENCES = {'none': object()}")
    b = write_registry(tmp_path / "two" / "defences", "DEFENCES = {'norm': object()}")
    first = I.load_registry(a, "DEFENCES")
    assert list(first) == ["none"] and list(I.load_registry(b, "DEFENCES")) == ["norm"]
    assert I.load_registry(a, "DEFENCES") is first
    assert "registry" not in sys.modules


def test_relative_path_is_from_repo_root(tmp_path, monkeypatch):
    path = write_registry(tmp_path / "defences", "DEFENCES = {}")
    monkeypatch.setattr(I, "ROOT", tmp_path)
    monkeypatch.chdir("/")
    assert I.load_registry(path.relative_to(tmp_path), "DEFENCES") == {}


def test_registry_may_define_its_own_dataclass(tmp_path):
    path = write_registry(tmp_path / "defences", """
        from __future__ import annotations
        from dataclasses import dataclass
        from typing import ClassVar
        @dataclass
        class Local:
            n: int = 1
            kind: ClassVar[str] = "x"
        DEFENCES = {"none": Local()}
    """)
    assert I.load_registry(path, "DEFENCES")["none"].n == 1


def test_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="registry not found"):
        I.load_registry(tmp_path / "attacks" / "registry.py", "ATTACKS")
    path = write_registry(tmp_path / "attacks", "ATTACKS = {}")
    with pytest.raises(AttributeError, match="does not define ADAPTIVE"):
        I.load_registry(path, "ADAPTIVE")
    (tmp_path / "attacks" / "__init__.py").touch()
    with pytest.raises(ImportError, match="must not contain an __init__.py"):
        I.load_registry(path, "ATTACKS")


def test_failed_registry_is_not_kept(tmp_path):
    path = write_registry(tmp_path / "defences", "DEFENCES = {}\nraise RuntimeError('broken')")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="broken"):
            I.load_registry(path, "DEFENCES")


def test_refuses_folder_already_imported_as_attacks(tmp_path):
    path = write_registry(tmp_path / "attacks", "ATTACKS = {}")
    # a fresh interpreter, where the folder is imported (as a namespace package) before src/ is on the path
    code = f"""
import sys
sys.path[:0] = [{str(tmp_path)!r}, {str(EVAL)!r}]
import attacks
import interfaces
try:
    interfaces.load_registry({str(path)!r}, "ATTACKS")
except ImportError as e:
    assert "already imported" in str(e), e
else:
    raise SystemExit("load_registry accepted the wrong attacks module")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr


def test_same_classes_when_imported_as_eval_interfaces(tmp_path):
    path = write_registry(tmp_path / "defences", """
        from interfaces import DefenceSpec
        DEFENCES = {"none": DefenceSpec("none", lambda *a: None, False)}
    """)
    code = f"""
import sys
sys.path.insert(0, {str(EVAL.parent)!r})
from eval.interfaces import DefenceSpec, load_registry
assert isinstance(load_registry({str(path)!r}, "DEFENCES")["none"], DefenceSpec)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
