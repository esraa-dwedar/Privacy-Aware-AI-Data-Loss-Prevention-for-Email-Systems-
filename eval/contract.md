# Evaluation contract (v2.2)

Owner: Nouran (Person A, data and evaluation). Agreed by the team on 22 Dec 2026.
Applies to everything that produces a number in the revised report.

This file says what the dataset looks like, what each person's code must expose, how
`eval/run_all.py` calls it, and how every metric in the report is computed. If your code
follows it, you never have to wait for anyone else: build against the current dataset
(v1) now, and the new dataset (v2) drops in on Wed 23 Dec with no code change.

If something here doesn't fit what you need, say so in the team chat before you build
around it. Changes after Wed 23 Dec 18:00 go in the change log at the bottom.

---

## 1. Folders and branches

| Owner | Folder(s) | Branch | Registry file |
|---|---|---|---|
| Nouran (A) | `data/v2/`, `eval/` | `nouran/eval-v2` | none (A owns the runner) |
| Belal (B) | `attacks/` | `belal/attacks-v2` | `attacks/registry.py` |
| Esraa (C) | `detectors/`, `defences/`, `report/` | `esraa/defences-v2` | `detectors/registry.py`, `defences/registry.py` |

- Nobody edits another person's folder. `src/` stays as it is: registries wrap the
  existing code in `src/` rather than moving it. If `src/` itself has to change (a bug),
  say so first; Esraa owns `src/detectors.py`, `src/ml_detectors.py`, `src/normalize.py`
  and `src/harden.py`, Belal owns `src/attacks.py`, Nouran owns `src/dlp_data.py`,
  `src/dlp_eval.py` and `src/evasion.py`.
- **Name clash to avoid:** `src/` already has `attacks.py` and `detectors.py`, and the
  existing code imports them as `import attacks`, `import detectors`. So the new folders
  `attacks/` and `detectors/` must **not** contain an `__init__.py`, and nothing imports
  them as packages. The runner loads each `registry.py` by file path. Inside a registry,
  import the old code the usual way (`import attacks as A`, `import detectors as D`); the
  runner puts `src/` on `sys.path` before loading registries.
- **Shared dataclasses:** `PipelineSpec`, `DefenceSpec`, `AttackSpec` and `AdaptiveSpec` are
  defined once, in `eval/interfaces.py`. A registry imports them with
  `from interfaces import PipelineSpec` (and so on) and does not define its own copies. The
  runner loads registries with `load_registry` from the same file, which makes this import work.
- Commits carry only the author's name: no Co-Authored-By trailers and no
  "Generated with" lines, in commits or files.

## 2. Dataset

### 2.1 Files

| File | What it is |
|---|---|
| `data/processed/dlp_dataset.csv` | v1 (current, 1,524 emails, 68 templates). Kept unchanged for reference. |
| `data/v2/dlp_v2.csv` | v2 main dataset: real Enron emails as carriers with injected sensitive content, plus real negatives. Used for all CV results. |
| `data/v2/external_pii.csv` | v2 independent second test set from a public PII benchmark (see 2.4). Never used for training or tuning. |
| `data/v2/MANIFEST.json` | Row counts, SHA-256 of every file above, source URLs, build commit, seed. |
| `data/v2/hand_check/` | The hand-check sheets and their results (see 2.5). |

Both v2 files use exactly the v1 columns plus the new ones below, so code written for v1
runs on v2.

### 2.2 Columns

Existing v1 columns (unchanged meaning):

| Column | Type | Meaning |
|---|---|---|
| `email_id` | str | Unique id. v2 uses `V2_000001`; external set uses `X_000001`. |
| `template_id` | str | **Cluster id for all grouped statistics and splits.** In v2 it equals `group_id`, so existing code that groups by `template_id` keeps working. |
| `split` | str | v1 only (`train`/`val`/`test`). Empty in v2: v2 uses `fold`. |
| `source` | str | `synthetic` (v1), `phishing_legit` (v1's CEAS rows), `enron_injected`, `enron_clean`, `ceas_legit` (v2's CEAS rows), `external_pii`. |
| `subject`, `body` | str | Email text. Detectors see `email_text(subject, body)` = `subject + "\n" + body`. |
| `recipient_domain`, `is_external` | str, bool | Recipient; drives the policy column. |
| `categories` | str | `|`-joined gold categories from `CREDENTIAL`, `FINANCIAL`, `PERSONAL_ID`, `BUSINESS_CONFIDENTIAL`, or `NON_SENSITIVE`. |
| `sensitivity_level` | str | `Public` / `Internal` / `Confidential` / `Restricted`. Sensitive means not `Public`. |
| `expected_action` | str | From the policy table in `src/policy.py`. |
| `spans` | JSON str | Gold spans: list of `{"field": "subject"|"body", "start", "end", "category"}`, character offsets in that field. **In v2 every injected span is in the body** (`src/attacks.py` treats all spans as body offsets); subjects carry no gold spans. |
| `attack_id`, `parent_id`, `recoverable` | str | Empty for clean rows; filled for attacked rows (section 4). |
| `primary_category` | str | Main category (or `NON_SENSITIVE`). |

New v2 columns:

| Column | Type | Meaning |
|---|---|---|
| `group_id` | str | Cluster: `SCN_0001` for an injected scenario (all renderings of one scenario share it), `ENRON_<mailbox>` for clean Enron emails, `CEAS_<sender-domain>` for CEAS emails, `X_<n>` for external rows (each its own cluster). |
| `fold` | int | 0-4. Assigned at build time by group, stratified by `kind`. Carriers for a scenario are drawn only from mailboxes in the same fold, so neither a scenario nor a mailbox crosses folds. External rows have `-1`. |
| `kind` | str | `sensitive`, `partial` (Internal-level), `hard_negative` (public counterpart of a confidential topic), `lookalike` (benign text that looks like a secret), `real_negative` (clean Enron or CEAS), `external`; and, for v1 only, `normal` (its everyday synthetic `NON_` emails). |
| `scenario_id` | str | Scenario that produced the injected text, or empty. |
| `carrier_id` | str | Enron message id (or CEAS row id) of the carrier email, or empty. |
| `hand_checked` | bool | True if this row was in the human-validation sample. |
| `label_note` | str | Free text from hand checking (empty otherwise). |

### 2.3 What v2 contains (targets; the manifest records the actual counts)

- At least **320 sensitive scenarios** written independently of the v1 templates
  (about 80 per category, including indirect / context-only ones, partial matches that
  are only `Internal`, and at least 20 multi-category ones), at least **80 hard-negative
  scenarios** and **60 look-alike scenarios**. Each scenario is rendered into 3 different
  Enron carrier emails with fresh fictional values, so a scenario is a cluster of 3.
- At least **1,500 real negatives**: clean Enron emails from at least 100 mailboxes,
  plus up to 300 CEAS legitimate emails **without** the old "drop obvious sensitive
  patterns" filter. Emails a screen flags as possibly sensitive are hand-labelled instead
  of dropped.
- All injected values stay fictional (reserved test card numbers, unassigned IBAN bank
  code, invalid national ids, 555-01xx phones, `.test` domains), as in v1. Enron carriers
  are real public emails and keep their real text.
- Expected size: about 2,900 to 3,300 emails and 550+ clusters. v1 has 368 clusters, but
  300 of them are single CEAS emails; it has only 68 written templates.

### 2.4 Second test set (`external_pii.csv`)

A sample from a public PII benchmark (first choice: ai4privacy `pii-masking-400k`,
English rows, if its licence allows academic use; fallback: a permissively licensed
synthetic PII set). Its entity labels are mapped to our categories in
`data/v2/external_mapping.json`; rows whose entities are all unmapped (names, cities,
dates only) are `NON_SENSITIVE`. It has no `BUSINESS_CONFIDENTIAL` coverage, and the
report says so. Models used on it are trained on all of v2 (one model per seed).
A real-secrets benchmark (SecretBench) needs an access request and holds live secrets,
so it is out of scope; the report says why.

### 2.5 Human validation

- A random 10% of v2 rows, stratified by `kind`, goes into
  `data/v2/hand_check/sheet.csv`. A reviewer marks each row `label_ok` (True/False),
  `meaning_ok` (does the injected text read naturally in the carrier) and a note.
  A second reviewer checks a 60-row subset so agreement can be reported (Cohen's kappa).
- Every screen-flagged Enron negative is hand-labelled the same way.
- Wrong labels found in the sample are fixed in the build script (not by hand in the
  CSV), and the report gives the estimated label error rate with a Wilson 95% CI.

### 2.6 Rules for using the data

- Never tune anything on the test fold: thresholds, C, early stopping, normaliser
  rules, attack choices. Each training step gets the four other folds; the runner carves
  an inner validation set from them by group (about 15% of training groups).
- `group_id` (= `template_id`) is the unit for every split, resample and permutation.

## 3. Pipelines (Esraa, `detectors/registry.py`)

`detectors/registry.py` defines `PIPELINES: dict[str, PipelineSpec]`.

The dataclasses below live in `eval/interfaces.py` (section 1). The runner puts both `src/`
and `eval/` on `sys.path` before loading a registry.

```python
@dataclass
class PipelineSpec:
    name: str                       # e.g. "regex", "presidio", "tfidf", "tagger",
                                    # "regex+tagger", "regex+tagger+tfidf", "llm_zero_shot"
    build: Callable[..., "Analyzer"]
    # build(train_df: pd.DataFrame, val_df: Optional[pd.DataFrame], seed: int, cfg: dict) -> Analyzer
    # Untrainable pipelines ignore train_df/val_df. Must be deterministic given seed.
    trainable: bool
    needs_gpu: bool = False
    mapped_categories: tuple = ("CREDENTIAL", "FINANCIAL", "PERSONAL_ID", "BUSINESS_CONFIDENTIAL")
    # Presidio lists only what it can map; the runner also reports macro-F1 over these only.
```

An `Analyzer` is any object with:

```python
analyze(subject: str, body: str, is_external: bool) -> dict
# keys: categories (list[str]), level (str), action (str),
#       detections (list[Detection] from src/detectors.py), masked (str), explanation (str)
# This is exactly what DLPPipeline.analyze and NormPipeline.analyze return today.

score(subject: str, body: str) -> float   # OPTIONAL but needed for the curves
# Continuous, higher = more likely sensitive; flagged at the deployed setting must equal
# score >= the analyzer's attribute `threshold`. Use max detection score for Regex/Presidio,
# max category probability for TF-IDF, max span probability for the tagger, each rescaled
# as described below so that `threshold` is always 0.5.
```

- **Score scale.** A raw score `p` with deployed threshold `t` (0 < t < 1) is rescaled to
  `0.5 * p / t` if `p < t`, and to `0.5 + 0.5 * (p - t) / (1 - t)` otherwise. This keeps the
  order of the scores and puts the threshold at exactly 0.5, so every analyzer has
  `threshold = 0.5`.
  - Regex: 1.0 if anything is detected, otherwise 0.0.
  - Presidio: rescale the highest score among the mapped entities, including those below the
    deployed threshold (0.0 if there are none).
  - TF-IDF: rescale each category's probability with that category's own threshold, then take
    the maximum over categories.
  - Tagger: rescale the highest span probability with `min_score` as `t` (0.0 if there are no
    spans).
  - Combined pipelines: the maximum of the members' rescaled scores.
  - `norm` and `norm+adv`: normalise subject and body first, exactly as in `analyze`.
- Here "flagged" means predicted level not `Public`. The low-confidence rule that turns
  `Allow` into `Warn` does not change the score.

- Combined pipelines are separate entries (highest level wins, as today).
- The LLM classifier (if added) must cache its answers to `results/cache/llm/` keyed by
  a hash of the text, so reruns are free and reproducible.

## 4. Defences (Esraa, `defences/registry.py`)

`defences/registry.py` defines `DEFENCES: dict[str, DefenceSpec]` with at least `none`,
`norm`, `adv`, `norm+adv`.

```python
@dataclass
class DefenceSpec:
    name: str
    wrap: Callable[..., "Analyzer"]
    # wrap(spec: PipelineSpec, train_df, val_df, seed: int, cfg: dict) -> Analyzer
    # "norm": build normally, normalise input at analyze() time (NormPipeline).
    # "adv": add attacked copies of TRAIN-fold emails (harden.generate_attacked, using only
    #        attacks marked split="train") and build on the union.
    # "norm+adv": as today (train on normalised text, normalise at analyze() time).
    trainable_only: bool            # adv and norm+adv: True (skipped for regex/presidio)
```

- Defences only ever see the training folds. Attacked training copies come from
  attacks with `split="train"` only.
- `harden.generate_attacked` does not read `split`: it uses every attack in
  `src/attacks.py`'s `ATTACKS` except C5, E4, S3, M3, H1, M1 and M2. So that list stays as it
  is, and new attacks (P*, R*, A*) are added only under `attacks/`, never to `src/attacks.py`.
  Anything added there would leak into adversarial training.
- **Freeze:** on Wed 23 Dec Esraa tags the commit `defences-frozen`. After that, nothing
  under `defences/`, `src/normalize.py` or `src/harden.py` changes. The runner records in
  every run whether those files differ from the tag; a run that differs cannot be used for
  post-freeze attack results.

## 5. Attacks (Belal, `attacks/registry.py`)

`attacks/registry.py` defines `ATTACKS: dict[str, AttackSpec]` and
`ADAPTIVE: dict[str, AdaptiveSpec]`.

```python
@dataclass
class AttackSpec:
    attack_id: str                  # "C1".."H2" exist; new post-freeze families use P1, P2, ...;
                                    # LLM red-team uses R1, R2, ...
    family: str                     # Character, Encoding, Structural, Semantic, Hybrid, RedTeam
    fn: Optional[Callable]          # fn(row: dict, rng: random.Random, strength: str) -> AttackResult
                                    # (the existing src/attacks.py signature). None for file-based attacks.
    strengths: list
    split: str                      # "train" (adv training may use it), "heldout_v1"
                                    # (C5, E4, S3, M3, H1), "post_freeze" (written after the tag)
    human_decodable: bool           # False for Base64, reversed text, split Base64
    file: Optional[str] = None      # for pre-generated attacks (M1, M2, R*): a CSV under
                                    # attacks/generated/ with the attacked-row schema below

@dataclass
class AdaptiveSpec:
    attack_id: str                  # "A1", ...
    fn: Callable
    # fn(row: dict, oracle: Callable[[str, str, bool], str], budget: int, rng) -> AttackResult
    # oracle(subject, body, is_external) returns ONLY the predicted level (label-only black box).
    # The runner counts queries and stops the attack at the budget.
    budgets: tuple = (10, 50, 200)
```

- **Attacked-row schema** (function output and generated CSVs): the clean row's columns
  with `email_id = <parent>_<attack_id>[_<strength>]`, `parent_id`, `attack_id`, new
  `subject`/`body`, re-located `spans`, and `recoverable` = `True` (verified the secret
  can be read back), `False` (not recoverable: excluded) or empty (needs judging).
  Generated CSVs add `judge_meaning_ok`, `judge_secret_ok` (LLM judge) and, for the
  hand-checked sample, `human_meaning_ok`, `human_secret_ok`. A judged row is scored only
  if both judge columns are True.
- **Recoverability:** an automatically attacked email is scored if `normalize` or
  `normalize_v2` recovers its secret (in v1 this adds the 54 emails Phase 5 excluded).
  Known gap: `harden.verify` wrongly rejects some readable attacks (such as a Base64 PIN
  or "acount 0000…"), about 198 of 11,700 in v1; they are left out until it is fixed.
- Attacks run on **every sensitive row of v2** (and of v1 while building), so each
  attacked email is scored by the model of its parent's fold.

## 6. The runner (`eval/run_all.py`, Nouran)

```
python eval/run_all.py \
  --data data/v2/dlp_v2.csv \
  --pipelines regex,presidio,tfidf,tagger,regex+tagger,regex+tagger+tfidf \
  --defences none,norm,adv,norm+adv \
  --attacks all --adaptive all \
  --folds 0,1,2,3,4 --seeds 42,13,7 \
  --external data/v2/external_pii.csv \
  --out results/v2/runs/<run_id>
```

- With no registry present, the runner falls back to built-in wrappers of today's
  `src/` code (Regex, Presidio, TF-IDF, tagger; none/norm/adv/norm+adv; the 18 current
  attacks), so it runs on v1 from day one.
- v1 has no `fold` column; the runner then assigns 5 folds by `template_id`.
- Everything is cached under `results/cache/` by (data hash, pipeline, defence, fold,
  seed, code hash), so an interrupted run resumes and a rerun of finished work is free.
- `--only-gpu` / `--no-gpu` split the run so CPU parts can run locally and the tagger
  on Colab or a GPU machine, writing to the same run folder.
- Untrainable pipelines ignore seeds (run once, reported for every seed).

### 6.1 Run folder

| Path | Contents |
|---|---|
| `config.json` | CLI args, git commit, `defences-frozen` status, data SHA-256, registry file hashes, package versions, start/end time |
| `predictions/*.parquet` | One row per (pipeline, defence, seed, fold, email): see 6.2 |
| `metrics/*.csv` | Tables in section 8 |
| `figures/*.png` | Curves and heatmaps |
| `log.txt` | Full log |

### 6.2 Prediction record

`run_id, dataset, fold, seed, pipeline, defence, attack_id ("clean" for clean rows),
strength, budget (adaptive only), queries_used (adaptive only), email_id, parent_id,
group_id, kind, source, family, attack_split, human_decodable, gold_level,
gold_categories, pred_level, pred_categories, pred_action, score, threshold, latency_ms,
pred_spans (JSON)`.

All metrics are computed from these files only, by `eval/metrics.py`, so anyone can
recompute any number without rerunning models.

## 7. Metric definitions

Notation: S = sensitive emails (gold level not `Public`), N = normal emails. "Flagged"
= predicted level not `Public`. A false alarm = a normal email whose action is not
`Allow` (same as v1, so `Allow (logged)` counts as a false alarm; the level-based
version is reported beside it). The two can differ: TF-IDF's low-confidence rule can give
a `Public` email the action `Warn`. Curves and matched-FPR results use the level-based
FPR (the one `score` can reproduce); the headline FPR is action-based; the report says
which is which. Grouping uses the `kind` and `family` columns, not `template_id`
prefixes or attack-id letters, so v2 ids and new attack names are handled.

| Metric | Definition |
|---|---|
| Detection rate (TPR) | flagged S / all S |
| False-alarm rate (FPR) | normal emails with action ≠ Allow / all N. Reported overall **and split by kind/source**: `real_negative` Enron, `real_negative` CEAS, `hard_negative`, `lookalike`. |
| Macro-F1 | Mean of per-category email-level F1 over the four categories, and separately over each pipeline's `mapped_categories` (fair Presidio score). |
| Precision at prevalence π | π·TPR / (π·TPR + (1−π)·FPR) for π = 1%, 5%, 10%, with the CI from the same resamples. Also false alarms per 1,000 normal emails. |
| Detection at matched FPR | From `score`: on the out-of-fold predictions, the threshold that gives FPR = 1% and 5% on N, and the TPR there. Plus ROC curves and AUROC. Lets pipelines that flag more be compared fairly. |
| Conditional evasion (v1 metric) | Among attacked emails whose clean parent was flagged, the share whose attacked version is `Public`. Kept for continuity only. |
| **Attacked detection rate (end-to-end, primary)** | Flagged attacked emails / all scored attacked emails. Equals clean detection × (1 − conditional evasion) plus the small share of attacked emails caught although the clean parent was missed; both parts are reported. |
| Downgrade, weaker action | As in v1 (`src/evasion.py`), conditional on clean detection. |
| Adaptive success | Share of attacked emails the adaptive attacker turned `Public` within budget b, for b = 10, 50, 200, plus mean queries used. |
| Cost of hardening | Paired difference, defence minus `none`, in clean detection, FPR, macro-F1 and precision at 1%, per pipeline; and `norm+adv` minus `adv` directly. |

Every attack result is reported **per family and per attack split** (`train`,
`heldout_v1`, `post_freeze`), never as one pooled rate. Attacks marked
`human_decodable = False` are reported in their own block.

## 8. Statistics

- **Point estimates:** pooled over the out-of-fold predictions (each email is predicted
  once per seed by a model that never saw its cluster), then averaged over seeds.
- **Uncertainty:** two-stage cluster bootstrap, 5,000 resamples: resample `group_id`
  clusters with replacement, then emails within each chosen cluster. The same resamples
  are reused for every pipeline and defence, so differences are paired. Report the
  percentile 95% CI; with 550+ clusters this is reliable, unlike the 8-cluster v1 test.
- **Seeds:** also report mean ± SD across the 3 seeds for trained pipelines, and the
  per-fold SD.
- **Comparisons:** paired cluster-level sign-flip permutation test (10,000
  permutations) on per-cluster differences, two-sided, with Holm correction within each
  table. A difference is called significant only if Holm-adjusted p < 0.05.
- **Proportions in small cells** (e.g. one attack family on one kind): Wilson 95% CI.
- **TF-IDF tuning:** C over 2^-6 … 2^12 and per-category thresholds 0.02 … 0.98 (step
  0.02), chosen **together** by inner grouped CV on the training folds: for each C, tune
  the per-category thresholds on its out-of-fold probabilities, then pick the C whose
  tuned macro-F1 is best (choosing C at a fixed 0.5 cut-off first made fold 3 pick
  C = 1/32 and warn on 149 of 150 normal emails in the v1 smoke run). The run log flags
  any value chosen at a grid edge; if C still lands on the top edge, the report says so.
  The top of 2^12 = 4096 was set by looking at v1's inner-CV scores (adversarial fits
  plateau from 256 up; C up to 262,144 gained at most 0.0006 macro-F1), so the grid is
  **fixed for v2** and never re-chosen on v2 data.
- **TF-IDF and seeds:** TF-IDF training is deterministic, so its SD across seeds is 0;
  seed variation is reported for the tagger and for adversarial training, whose attacked
  copies depend on the seed.
- **v1 folds:** v1 has no stored folds, so its fold assignment depends on the
  scikit-learn version; only runs with the pinned version are comparable. v2 stores its
  folds and is not affected.
- Fixed seeds: 42, 13, 7 for models; 0 for folds and bootstrap; recorded in `config.json`.

## 9. Tables in the report (built by `eval/tables.py` from one run folder)

| Table | Contents | Review points |
|---|---|---|
| R1 | Clean CV results per pipeline: macro-F1 (all and mapped), TPR, FPR, AUROC, TPR at FPR 1% and 5%, precision at π = 1% | 1, 4, 5, 6 |
| R2 | False alarms by source and kind, per pipeline and defence | 6 |
| R3 | Attacked detection rate and conditional evasion per family × attack split × pipeline × defence | 2, 5 |
| R4 | Adaptive attacker success at budgets 10/50/200 | 3 |
| R5 | Cost of hardening: paired differences and Holm-adjusted p, incl. `norm+adv` vs `adv` | 5, 7 |
| R6 | External test set (`external_pii.csv`) per pipeline and defence | 1 |
| R7 | Dataset summary: counts by kind, category, source; clusters; hand-check error rate and kappa | 1 |

## 10. Dates

| When | What | Who |
|---|---|---|
| Tue 22 Dec | This contract and the runner on v1 | Nouran |
| Wed 23 Dec | `data/v2` built and hand-checked; `defences-frozen` tag by the evening | Nouran; Esraa |
| Thu 24 Dec | Metrics and statistics; post-freeze attacks start | Nouran; Belal |
| Fri 25 Dec | Full rerun on v2 | Nouran |
| Sat 26 Dec | Tables R1-R7 and figures to the report | Nouran |
| Sun 27 Dec | Hand-in | All |

Branches merge into `main` through pull requests the owner opens; the runner's final
rerun is done from a `main` that has all three merged.

## Change log

- 22 Dec: first version.
- 23 Dec (v2.1), from checking the contract against the code: scores are scaled so every
  detector's threshold sits at 0.5 (fixes TF-IDF's per-category thresholds and gives combos
  a rule); v2 gold spans are body-only; new attacks only in `attacks/`; registries import
  the dataclasses from `interfaces`; level- vs action-based FPR spelled out; grouping by
  `kind`/`family`; v1 cluster count and source name corrected.
- 23 Dec (v2.2), from the prompt 1 smoke run: TF-IDF C and thresholds tuned together, C
  grid widened to 2^12; TF-IDF seed SD is 0 by design; v1 folds tied to the pinned
  scikit-learn; v1 `normal` kind added; recoverability counts either normaliser; known
  `harden.verify` gap noted.
  The code for the joint tuning and the wider grid is commit 950d068.
