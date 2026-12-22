"""The evaluation runner (contract section 6).

  python eval/run_all.py --data data/processed/dlp_dataset.csv \\
      --pipelines regex,tfidf --defences none,norm,adv,norm+adv --attacks all \\
      --folds 0,1,2,3,4 --seeds 42 --no-gpu --out results/v2/runs/<run_id>

For every fold, seed, defence and pipeline: train on the other folds, predict the fold's clean emails and
the attacked copies of its sensitive emails, and write the records to <out>/predictions/. Metrics are
computed from that folder by eval/metrics.py.

Every finished part (clean emails, or one attack) is cached under results/cache/predictions/ by the data,
the training and test rows, the pipeline, defence, fold and seed, and the code and package versions that
produce it, so an interrupted run continues where it stopped.
"""
import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attacked as T            # noqa: E402
import builtin                  # noqa: E402
import dataset as DS            # noqa: E402
import predict as P             # noqa: E402
from interfaces import ROOT, SRC, load_registry  # noqa: E402

log = logging.getLogger("eval")

CACHE = ROOT / "results/cache"
FREEZE_TAG = "defences-frozen"
FROZEN_PATHS = ["defences", "src/normalize.py", "src/harden.py"]
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "torch", "transformers", "tokenizers", "spacy",
            "presidio-analyzer", "en-core-web-sm", "en-core-web-lg", "pyarrow", "joblib"]
# a new version of one of these can change a prediction, so they are part of the cache key
MODEL_PACKAGES = ["numpy", "scikit-learn", "torch", "transformers", "tokenizers", "spacy", "presidio-analyzer",
                  "en-core-web-sm", "en-core-web-lg"]
# src/ files that cannot change a prediction
NOT_MODEL_CODE = {"dlp_data.py", "dlp_eval.py", "evasion.py"}
EXTERNAL_FOLD = -1


# ----------------------------------------------------------------------------- registries
def load_registries():
    """({kind: registry}, {kind: where it came from}). A teammate's file wins over the built-in one."""
    regs, origin = {}, {}
    for folder, attrs in {"detectors": ["PIPELINES"], "defences": ["DEFENCES"],
                          "attacks": ["ATTACKS", "ADAPTIVE"]}.items():
        path = ROOT / folder / "registry.py"
        for attr in attrs:
            regs[attr] = load_registry(path, attr) if path.exists() else getattr(builtin, attr)
        used = path if path.exists() else Path(builtin.__file__)
        origin[folder] = dict(registry=str(used.resolve().relative_to(ROOT)), builtin=not path.exists(),
                              sha256=DS.sha256_file(used))
    return regs, origin


def select(registry, wanted, what):
    names = list(registry) if wanted == "all" else [n for n in wanted.split(",") if n and n != "none"]
    if what == "defence" and wanted != "all":
        names = [n for n in wanted.split(",") if n]         # "none" is a defence, not "no defence chosen"
    unknown = [n for n in names if n not in registry]
    if unknown:
        raise SystemExit(f"unknown {what}(s) {unknown}; the registry has {list(registry)}")
    return [registry[n] for n in dict.fromkeys(names)]


# ----------------------------------------------------------------------------- hashes and provenance
def _hash(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _files_hash(paths):
    return _hash([(str(p.relative_to(ROOT)), DS.sha256_file(p)) for p in sorted(set(paths))])


def code_hashes():
    """`model`: all code that shapes a trained analyzer or a record. `attacks`: attack code, which changes
    attacked rows (hashed by content) and adaptive attacks."""
    here = Path(__file__).resolve().parent
    model = [p for p in SRC.glob("*.py") if p.name not in NOT_MODEL_CODE]
    model += [here / n for n in ("builtin.py", "dataset.py", "interfaces.py", "predict.py")]
    model += [builtin.SETTINGS_FILE]
    for folder in ("detectors", "defences"):
        model += (ROOT / folder).rglob("*.py")
    attacks = [SRC / "attacks.py", SRC / "normalize.py", SRC / "harden.py", here / "attacked.py"]
    attacks += (ROOT / "attacks").rglob("*.py")
    return dict(model=_files_hash(model), attacks=_files_hash(attacks))


def _git(*args):
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def git_state():
    changed = _git("status", "--porcelain", "--", "src", "eval", "attacks", "detectors", "defences", "data")
    return dict(commit=_git("rev-parse", "HEAD"), branch=_git("branch", "--show-current"),
                dirty=None if changed is None else bool(changed), dirty_files=(changed or "").splitlines())


def freeze_state():
    """Whether the defence code is still the code of the defences-frozen tag."""
    if _git("rev-parse", "--verify", "--quiet", f"refs/tags/{FREEZE_TAG}") is None:
        return dict(tag=FREEZE_TAG, status="no tag", differing_files=[])
    tracked = _git("diff", "--name-only", FREEZE_TAG, "--", *FROZEN_PATHS) or ""
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", *FROZEN_PATHS) or ""
    files = sorted(set(tracked.splitlines()) | set(untracked.splitlines()))
    return dict(tag=FREEZE_TAG, status="differs" if files else "same", differing_files=files)


def package_versions():
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


# ----------------------------------------------------------------------------- one model on one test set
class _Notes(logging.Handler):
    """Collects what is logged while a model is trained (chosen settings, grid-edge warnings)."""
    def __init__(self):
        super().__init__()
        self.notes = []

    def emit(self, record):
        self.notes.append([record.levelno, record.getMessage()])


class Unit:
    """One pipeline with one defence, trained on `train`/`val`, applied to the rows of one fold."""
    def __init__(self, run, pipeline, defence, fold, seed, train, val, clean, attacked):
        self.run, self.pipeline, self.defence = run, pipeline, defence
        self.fold, self.seed, self.train, self.val = fold, seed, train, val
        self.clean, self.attacked = clean, attacked
        self.sensitive = clean[DS.is_sensitive(clean)]
        # an untrainable pipeline gives the same result for every seed: compute once, report for each
        self.key_seed = seed if pipeline.trainable else None
        self.base = [run.data_sha, pipeline.name, defence.name, fold, self.key_seed, run.code["model"],
                     {p: run.packages[p] for p in MODEL_PACKAGES},
                     DS.frame_hash(train), DS.frame_hash(val)]
        self.notes_file = CACHE / "training_notes" / f"{_hash(self.base)[:20]}.json"
        self._analyzer = None

    def replay_notes(self):
        """A run whose predictions all come from the cache still logs how its models were trained."""
        if self._analyzer is None and self.notes_file.exists():
            for level, message in json.loads(self.notes_file.read_text()):
                log.log(level, "(cached) %s", message)

    def analyzer(self):
        if self._analyzer is None:
            t0 = time.time()
            cfg, notes = {"fold": self.fold}, _Notes()
            log.addHandler(notes)
            try:
                self._analyzer = self.defence.wrap(self.pipeline, self.train, self.val, self.seed, cfg)
            finally:
                log.removeHandler(notes)
            self.notes_file.parent.mkdir(parents=True, exist_ok=True)
            self.notes_file.write_text(json.dumps(notes.notes))
            log.info("  built %s [%s] in %.0f s", self.pipeline.name, self.defence.name, time.time() - t0)
        return self._analyzer

    def _cached(self, part, content, make):
        safe = re.sub(r"[^\w+.-]", "_", f"{self.pipeline.name}__{self.defence.name}__f{self.fold}__s{self.key_seed}__{part}")
        path = CACHE / "predictions" / f"{safe}__{_hash(self.base, part, content)[:20]}.parquet"
        if path.exists():
            self.hits += 1
            return P.read_records(path)
        df = make()
        self.made += 1
        P.write_records(df, path, [c for c in P.RECORD_COLUMNS if c not in P.RUN_COLUMNS])
        return P.read_records(path)

    def records(self):
        self.hits = self.made = 0
        clean, parents = self.clean, self.sensitive
        parts = [self._cached("clean", DS.frame_hash(clean), lambda: P.predict(self.analyzer(), clean))]
        for spec in self.run.attacks:
            rows = self.attacked[self.attacked["attack_id"] == spec.attack_id]
            if len(rows):
                meta = (spec.family, spec.split, spec.human_decodable)
                content = [DS.frame_hash(rows, T.COLUMNS), DS.frame_hash(parents), *meta]
                parts.append(self._cached(spec.attack_id, content,
                                          lambda: P.predict(self.analyzer(), rows, parents, *meta)))
        for spec in self.run.adaptive:
            for budget in spec.budgets if len(parents) and self.fold != EXTERNAL_FOLD else ():
                def make():
                    rows = T.adaptive_rows(spec, parents, self.analyzer(), budget)
                    return P.predict(self.analyzer(), rows, parents, "Adaptive", "adaptive")
                parts.append(self._cached(f"{spec.attack_id}@{budget}",
                                          [DS.frame_hash(parents), self.run.code["attacks"]], make))
        return pd.concat([p for p in parts if len(p)], ignore_index=True)


# ----------------------------------------------------------------------------- the run
class Run:
    def __init__(self, args):
        self.args, self.out = args, Path(args.out)
        self.run_id = self.out.name
        self.regs, self.registries = load_registries()
        self.code = code_hashes()
        self.data_sha = DS.sha256_file(args.data)
        self.pipelines = [s for s in select(self.regs["PIPELINES"], args.pipelines, "pipeline")
                          if not (args.no_gpu and s.needs_gpu) and not (args.only_gpu and not s.needs_gpu)]
        self.defences = select(self.regs["DEFENCES"], args.defences, "defence")
        self.attacks = select(self.regs["ATTACKS"], args.attacks, "attack")
        self.adaptive = select(self.regs["ADAPTIVE"], args.adaptive, "adaptive attack")
        self.seeds = [int(s) for s in args.seeds.split(",")]
        self.folds = [int(k) for k in args.folds.split(",") if k and k != "none"]

    # ---- config.json
    def write_config(self, **extra):
        path = self.out / "config.json"
        cfg = dict(run_id=self.run_id, args={k: v for k, v in vars(self.args).items()},
                   start=self.start, end=None, seeds=dict(models=self.seeds, folds=DS.FOLD_SEED, attacks=T.ATTACK_SEED),
                   data=dict(path=str(self.args.data), sha256=self.data_sha),
                   external=self.external_info, git=self.git, defences_frozen=self.freeze,
                   registries=self.registries, code_hash=self.code, packages=self.packages)
        cfg["pipelines"] = {**self.previous.get("pipelines", {}), **{
            s.name: dict(trainable=s.trainable, needs_gpu=s.needs_gpu, mapped_categories=list(s.mapped_categories))
            for s in self.pipelines}}
        cfg["units"] = self.units
        cfg["earlier_invocations"] = self.earlier
        cfg.update(extra)
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(cfg, indent=1, default=str) + "\n")
        os.replace(partial, path)

    def open_folder(self):
        """A run folder can be filled by several invocations (CPU and GPU parts), but only on the same data."""
        (self.out / "predictions").mkdir(parents=True, exist_ok=True)
        path = self.out / "config.json"
        self.previous = json.loads(path.read_text()) if path.exists() else {}
        if self.previous and self.previous["data"]["sha256"] != self.data_sha:
            raise SystemExit(f"{self.out} holds a run on other data; choose another --out")
        self.earlier = self.previous.get("earlier_invocations", [])
        if self.previous:
            self.earlier = self.earlier + [{k: self.previous[k] for k in ("args", "start", "end", "git", "code_hash")}]
        self.units = self.previous.get("units", {})
        handlers = [logging.FileHandler(self.out / "log.txt", encoding="utf-8"), logging.StreamHandler(sys.stdout)]
        for h in handlers:
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        log.handlers[:] = handlers
        log.setLevel(logging.INFO)
        log.propagate = False

    # ---- data
    def attacked_rows(self, sensitive):
        """All attacked emails, generated once per dataset, attack selection and attack code."""
        files = [DS.sha256_file(ROOT / s.file) for s in self.attacks if s.fn is None]
        key = _hash(self.data_sha, self.code["attacks"], [[s.attack_id, list(map(str, s.strengths))] for s in self.attacks], files)
        folder = CACHE / "attacked" / key[:20]
        if not (folder / "done").exists():
            folder.mkdir(parents=True, exist_ok=True)
            rows, counts = T.build_attacked(self.attacks, sensitive)
            rows.to_parquet(folder / "rows.parquet")
            counts.to_csv(folder / "counts.csv", index=False)
            (folder / "done").touch()
        counts = pd.read_csv(folder / "counts.csv", keep_default_na=False)
        counts.to_csv(self.out / "attack_counts.csv", index=False)
        for r in counts[counts["scored"] == 0].itertuples():
            log.warning("attack %s %s: no email to score (%d need judging)", r.attack_id, r.strength, r.needs_judging)
        return pd.read_parquet(folder / "rows.parquet")

    # ---- main loop
    def run_split(self, name, dataset, fold, train_all, test, attacked):
        train, val = DS.inner_split(train_all, seed=max(fold, 0))
        if set(test["template_id"]) & set(train_all["template_id"]):
            raise AssertionError(f"{name}: a cluster is in both the training and the test rows")
        log.info("%s: %d training, %d inner validation, %d test, %d attacked emails",
                 name, len(train), len(val), len(test), len(attacked))
        for seed in self.seeds:
            for defence in self.defences:
                for pipeline in self.pipelines:
                    if defence.trainable_only and not pipeline.trainable:
                        continue
                    t0 = time.time()
                    unit = Unit(self, pipeline, defence, fold, seed, train, val, test, attacked)
                    rec = unit.records()
                    unit.replay_notes()
                    rec = rec.assign(run_id=self.run_id, dataset=dataset, fold=fold, seed=seed,
                                     pipeline=pipeline.name, defence=defence.name)
                    where = "external" if fold == EXTERNAL_FOLD else f"f{fold}"
                    file = f"{pipeline.name}__{defence.name}__s{seed}__{where}.parquet"
                    P.write_records(rec, self.out / "predictions" / file)
                    flagged, above = rec["pred_level"] != "Public", rec["score"] >= rec["threshold"]
                    off = int((flagged != above)[rec["score"].notna()].sum())
                    if off:
                        log.warning("%s: score and level disagree on %d of %d emails", file, off, len(rec))
                    self.units[file] = dict(code_hash=self.code["model"][:20], commit=self.git["commit"], records=len(rec))
                    log.info("%s seed %d %s [%s]: %d records, %d parts computed, %d from cache, %.0f s", name, seed,
                             pipeline.name, defence.name, len(rec), unit.made, unit.hits, time.time() - t0)

    def main(self):
        self.start = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        self.git, self.freeze, self.packages = git_state(), freeze_state(), package_versions()
        self.external_info = None
        self.open_folder()
        data = DS.load_dataset(self.args.data)
        external = None
        if self.args.external:
            external = DS.load_dataset(self.args.external)
            self.external_info = dict(path=str(self.args.external), sha256=DS.sha256_file(self.args.external))
        self.write_config()
        log.info("run %s: %d emails, %d clusters | pipelines %s | defences %s | %d attacks, %d adaptive | seeds %s",
                 self.run_id, len(data), data["template_id"].nunique(), [s.name for s in self.pipelines],
                 [s.name for s in self.defences], len(self.attacks), len(self.adaptive), self.seeds)
        for folder, r in self.registries.items():
            log.info("%s: %s", folder, r["registry"])
        if self.freeze["status"] != "same" and any(s.split == "post_freeze" for s in self.attacks):
            log.warning("defence code vs tag %s: %s. Post-freeze attack results of this run cannot be used.",
                        FREEZE_TAG, self.freeze["status"])
        if not self.pipelines:
            log.warning("no pipeline left after --only-gpu/--no-gpu")

        data["fold"] = DS.assign_folds(data)
        data[["email_id", "group_id", "kind", "fold"]].to_csv(self.out / "folds.csv", index=False)
        missing = set(self.folds) - set(data["fold"])
        if missing:
            raise SystemExit(f"--folds: the data has no fold {sorted(missing)}")
        if self.folds:
            attacked = self.attacked_rows(data[DS.is_sensitive(data)])
            fold_of = data.set_index("email_id")["fold"]
            for k in self.folds:
                test = data[data["fold"] == k].reset_index(drop=True)
                train = data[data["fold"] != k].reset_index(drop=True)
                mine = attacked[attacked["parent_id"].map(fold_of) == k].reset_index(drop=True)
                self.run_split(f"fold {k}", Path(self.args.data).stem, k, train, test, mine)
                self.write_config()
        if external is not None:
            self.run_split("external", Path(self.args.external).stem, EXTERNAL_FOLD, data, external,
                           pd.DataFrame(columns=T.COLUMNS))
        codes = {u["code_hash"] for u in self.units.values()}
        if len(codes) > 1:
            log.warning("this folder mixes predictions of %d code versions; rerun the older parts", len(codes))
        self.write_config(end=dt.datetime.now().astimezone().isoformat(timespec="seconds"))
        log.info("done: python eval/metrics.py %s", self.args.out)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run pipelines, defences and attacks with grouped cross-validation.")
    p.add_argument("--data", required=True)
    p.add_argument("--pipelines", default="all", help="comma list or 'all'")
    p.add_argument("--defences", default="all", help="comma list or 'all'")
    p.add_argument("--attacks", default="all", help="comma list, 'all' or 'none'")
    p.add_argument("--adaptive", default="all", help="comma list, 'all' or 'none'")
    p.add_argument("--folds", default="0,1,2,3,4", help="comma list, or 'none' for only the external set")
    p.add_argument("--seeds", default="42,13,7")
    p.add_argument("--external", help="second test set; models are trained on all rows of --data")
    p.add_argument("--out", required=True, help="run folder; its name is the run id")
    gpu = p.add_mutually_exclusive_group()
    gpu.add_argument("--only-gpu", action="store_true", help="only pipelines that need a GPU")
    gpu.add_argument("--no-gpu", action="store_true", help="only pipelines that do not need a GPU")
    return p.parse_args(argv)


if __name__ == "__main__":
    Run(parse_args()).main()
