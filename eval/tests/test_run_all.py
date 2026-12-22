"""The runner end to end on a small dataset with dummy pipelines, defences and attacks."""
import json

import pandas as pd
import pyarrow.parquet as pq
import pytest

import attacks as A
import builtin as B
import dataset as DS
import metrics
import predict as P
import run_all as R
from interfaces import AdaptiveSpec, DefenceSpec, PipelineSpec

CONTRACT_6_2 = """run_id, dataset, fold, seed, pipeline, defence, attack_id, strength, budget, queries_used, email_id,
parent_id, group_id, kind, source, family, attack_split, human_decodable, gold_level, gold_categories, pred_level,
pred_categories, pred_action, score, threshold, latency_ms, pred_spans""".replace("\n", " ").split(", ")


@pytest.fixture
def world(small, tmp_path, monkeypatch):
    """A dataset file, an empty cache, and registries that log every training call in `built`."""
    built = []

    def spec(name, trainable, needs_gpu=False):
        def build(train_df, val_df, seed, cfg):
            R.log.warning("%s chose a grid edge", name)
            built.append(dict(name=name, seed=seed, train=set(train_df["template_id"]), val=set(val_df["template_id"]), **cfg))
            return B.ScoredPipeline([B.ScoredRegex()], name)
        return PipelineSpec(name, build, trainable, needs_gpu)

    def shout(row, oracle, budget, rng):
        level = oracle(row["subject"], row["body"], row["is_external"])
        return A.AttackResult("A1", row["subject"], row["body"].upper() + level, [], True)

    regs = dict(PIPELINES={s.name: s for s in (spec("fixed", False), spec("learned", True), spec("big", True, True))},
                DEFENCES={"none": B.DEFENCES["none"],
                          "learned-only": DefenceSpec("learned-only", B.DEFENCES["norm"].wrap, True)},
                ATTACKS={a: B.ATTACKS[a] for a in ("C2", "C4", "E1", "M1")},
                ADAPTIVE={"A1": AdaptiveSpec("A1", shout, budgets=(1, 3))})
    monkeypatch.setattr(R, "load_registries", lambda: (regs, {"detectors": dict(registry="dummy")}))
    monkeypatch.setattr(R, "CACHE", tmp_path / "cache")
    small.drop(columns=["group_id", "kind"]).to_csv(tmp_path / "small.csv", index=False)

    def run(*extra, out="run1"):
        built.clear()
        args = ["--data", str(tmp_path / "small.csv"), "--out", str(tmp_path / out), "--seeds", "42,13", *extra]
        R.Run(R.parse_args(args)).main()
        return tmp_path / out
    run.built, run.regs, run.tmp = built, regs, tmp_path
    return run


def test_records_and_folders(world, small):
    out = world("--no-gpu")
    files = sorted(p.name for p in (out / "predictions").iterdir())
    assert len(files) == 5 * 2 * 3 and "learned__learned-only__s13__f4.parquet" in files
    for f in files:                                     # exactly the contract's columns and types
        assert pq.read_schema(out / "predictions" / f).equals(P.SCHEMA)
    assert P.RECORD_COLUMNS == CONTRACT_6_2

    pred, cfg = metrics.load_run(out)
    one = pred[(pred.pipeline == "learned") & (pred.defence == "none") & (pred.seed == 42)]
    clean = one[one.attack_id == "clean"]
    assert sorted(clean.email_id) == sorted(small.email_id)                             # each email once
    folds = pd.read_csv(out / "folds.csv").set_index("email_id")["fold"]
    assert (clean.fold.to_numpy() == clean.email_id.map(folds).to_numpy()).all()
    att = one[one.attack_id != "clean"]
    assert (att.fold.to_numpy() == att.parent_id.map(folds).to_numpy()).all()           # scored by the parent's fold
    assert set(att.parent_id) <= set(small.email_id[DS.is_sensitive(small)])
    assert clean[["budget", "queries_used", "human_decodable"]].isna().all().all()
    assert (one.run_id == "run1").all() and (one.dataset == "small").all()
    assert set(att.attack_id) == {"C2", "C4", "E1", "A1"} and set(att[att.attack_id == "C4"].strength) == {"keyword", "full"}
    assert not att[att.attack_id == "E1"].human_decodable.any() and att[att.attack_id == "C2"].human_decodable.all()

    adaptive = one[one.attack_id == "A1"]
    assert sorted(adaptive.budget.unique()) == [1, 3] and (adaptive.queries_used == 1).all()
    assert len(adaptive) == 2 * DS.is_sensitive(small).sum()
    assert cfg["data"]["sha256"] == DS.sha256_file(world.tmp / "small.csv") and cfg["end"]
    assert {"commit", "dirty"} <= set(cfg["git"]) and cfg["defences_frozen"]["status"] in ("no tag", "same", "differs")
    assert "M1" in (out / "log.txt").read_text()                                        # no reviewed row: said so


def test_training_never_sees_the_test_fold(world, small):
    out = world("--no-gpu", "--attacks", "none", "--adaptive", "none")
    folds = pd.read_csv(out / "folds.csv").merge(small[["email_id", "template_id"]], on="email_id")
    assert world.built
    for b in world.built:
        test = set(folds.template_id[folds.fold == b["fold"]])
        assert not test & (b["train"] | b["val"]) and not b["train"] & b["val"]
        assert test | b["train"] | b["val"] == set(small.template_id)


def test_untrainable_pipelines_run_once_and_report_every_seed(world):
    out = world("--no-gpu", "--folds", "0")
    assert [b["seed"] for b in world.built if b["name"] == "fixed"] == [42]
    assert sorted(b["seed"] for b in world.built if b["name"] == "learned") == [13, 13, 42, 42]
    pred, _ = metrics.load_run(out)
    fixed = pred[pred.pipeline == "fixed"]
    a, b = (fixed[fixed.seed == s].drop(columns="seed").reset_index(drop=True) for s in (42, 13))
    pd.testing.assert_frame_equal(a, b)
    assert set(fixed.defence) == {"none"}               # learned-only is trainable_only


def test_finished_work_is_not_repeated(world, monkeypatch):
    first, _ = metrics.load_run(world("--no-gpu", "--folds", "0,1"))
    second, _ = metrics.load_run(world("--no-gpu", "--folds", "0,1", out="run2"))
    assert world.built == []
    log = (world.tmp / "run2/log.txt").read_text()      # warnings from training are not lost
    assert log.count("WARNING (cached) learned chose a grid edge") == 2 * 2 * 2
    pd.testing.assert_frame_equal(first.drop(columns="run_id"), second.drop(columns="run_id"))
    world("--no-gpu", "--folds", "0,1,2", out="run2")
    assert {b["fold"] for b in world.built} == {2}
    # an interrupted run: one attack is missing from the cache, only that one is predicted again
    victim = next((world.tmp / "cache/predictions").glob("learned__none__f0__s42__E1__*"))
    victim.unlink()
    world("--no-gpu", "--folds", "0", out="run3")
    assert len(world.built) == 1 and victim.exists()
    monkeypatch.setattr(R, "code_hashes", lambda: dict(model="new", attacks="new"))
    world("--no-gpu", "--folds", "0", out="run4")
    assert len(world.built) == 5


def test_gpu_split_fills_one_folder(world):
    world("--no-gpu", "--folds", "0")
    assert {b["name"] for b in world.built} == {"fixed", "learned"}
    out = world("--only-gpu", "--folds", "0")
    assert {b["name"] for b in world.built} == {"big"}
    pred, cfg = metrics.load_run(out)
    assert set(pred.pipeline) == set(cfg["pipelines"]) == {"fixed", "learned", "big"}
    assert len(cfg["earlier_invocations"]) == 1


def test_a_folder_holds_one_dataset(world, small):
    world("--no-gpu", "--folds", "0")
    small.head(300).to_csv(world.tmp / "small.csv", index=False)
    with pytest.raises(SystemExit, match="other data"):
        world("--no-gpu", "--folds", "0")


def test_external_set(world, v1):
    ext = v1[~v1.email_id.isin(pd.read_csv(world.tmp / "small.csv").email_id)].groupby("kind").head(5)
    ext = ext.assign(email_id="X_" + ext.email_id, template_id="X_" + ext.email_id, kind="external", source="external_pii",
                     fold=-1)
    ext.assign(group_id=ext.template_id).to_csv(world.tmp / "ext.csv", index=False)
    out = world("--no-gpu", "--folds", "none", "--external", str(world.tmp / "ext.csv"))
    pred, _ = metrics.load_run(out)
    assert set(pred.dataset) == {"ext"} and set(pred.fold) == {-1} and set(pred.attack_id) == {"clean"}
    assert sorted(b["seed"] for b in world.built if b["name"] == "learned") == [13, 13, 42, 42]
    assert len(world.built[0]["train"] | world.built[0]["val"]) == pd.read_csv(world.tmp / "small.csv").template_id.nunique()


def test_unknown_names_are_refused(world):
    with pytest.raises(SystemExit, match="unknown pipeline"):
        world("--pipelines", "regexx")
    with pytest.raises(SystemExit, match="no fold"):
        world("--no-gpu", "--folds", "7")


def test_teammate_registry_wins(tmp_path, monkeypatch):
    for folder, attrs in {"detectors": "PIPELINES", "defences": "DEFENCES", "attacks": "ATTACKS = ADAPTIVE"}.items():
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "registry.py").write_text(f"{attrs} = {{'mine': 1}}\n")
    monkeypatch.setattr(R, "ROOT", tmp_path)
    regs, origin = R.load_registries()
    assert all(r == {"mine": 1} for r in regs.values())
    assert origin["attacks"]["registry"] == "attacks/registry.py" and not origin["attacks"]["builtin"]


def test_builtin_registries_by_default():
    if any((R.ROOT / f / "registry.py").exists() for f in ("detectors", "defences", "attacks")):
        pytest.skip("a teammate's registry is present")
    regs, origin = R.load_registries()
    assert regs["PIPELINES"] is B.PIPELINES and origin["detectors"] == dict(
        registry="eval/builtin.py", builtin=True, sha256=DS.sha256_file(B.__file__))
