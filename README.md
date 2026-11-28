# Privacy-Aware AI Data Loss Prevention for Email Systems

**Evading and Hardening AI-Driven Email DLP Against Insider Obfuscation**

## Overview

This project is a research prototype of an AI-powered Data Loss Prevention (DLP) system for email. It examines email subjects and bodies for sensitive information (credentials, personal identifiers, financial details, confidential business terms), assigns a sensitivity level (Public, Internal, Confidential, Restricted), and recommends a policy action (Allow, Warn, Mask or Block).

The project answers three questions:

1. How well do rule-based and AI detectors find sensitive data in clean email?
2. How easily can an insider evade them by obfuscating the text (spacing, look-alike characters, encodings, splitting, paraphrase)?
3. How much do normalization and adversarial training reduce evasion, and what do they cost in false alarms?

The system only recommends or simulates actions. It does not connect to a real mailbox. All DLP data is synthetic: no real passwords, personal records or financial details are used.

The full proposal is in [`docs/`](docs/).

## Project Structure

```
.
├── 00_phase1_setup.ipynb   Phase 1: workspace setup and DLP policy table
├── docs/                   Project proposal
├── data/
│   ├── raw/                Original datasets (not included, see Data below)
│   ├── processed/          Train / val / test splits, DLP dataset, adversarial training sets
│   └── attacked/           Test set after evasion attacks, and the M1/M2 manual review sheet
├── src/                    Detection, attack, evasion, normalization and hardening code
├── models/                 Trained models (not included, see Models below)
├── notebooks/              Phases 2-8 (Google Colab / local GPU)
├── gpu_setup/              NVIDIA driver / CUDA setup scripts for local training
├── requirements-frozen.txt Exact package versions used for the results
└── results/
    ├── tables/             Result tables for every phase (CSV)
    ├── figures/            Plots
    ├── cv/                 Phase 4 cross-validation fold predictions
    ├── phase6/             Cached Phase 6 predictions
    ├── phase7/             Cached Phase 7 predictions
    └── final/              Final tables, figure and auto-generated summary
```

### Source modules (`src/`)

| Module | Purpose |
|---|---|
| `policy.py` | DLP policy table: category + context → sensitivity level → action |
| `dlp_data.py` | Synthetic email generator (62 templates), labelling and template-grouped splits |
| `detectors.py` | Regex detector (Luhn, IBAN mod-97, keyword context) and Presidio wrapper |
| `ml_detectors.py` | TF-IDF + logistic regression classifier and RoBERTa span tagger |
| `dlp_eval.py` | Metrics, masking scores, template-cluster bootstrap CIs, paired differences |
| `attacks.py` | The 18 obfuscation attacks (21 strength variants) |
| `evasion.py` | Evasion / downgrade indicators and recoverability checks |
| `normalize.py` | Text normalizer (NFKC + UTS #39 confusables, zero-width, leet, spacing, spelled digits) |
| `harden.py` | Adversarial training data and hardened pipeline builders |

## Pipeline

| Phase | Notebook | What it does |
|---|---|---|
| 1 | `00_phase1_setup` | Installs libraries, creates folders, Presidio smoke test, dataset format and policy table |
| 2 | `notebooks/01_data_preparation` | Generates 1,524 labelled emails from 62 templates, splits by template (train 1,005 / val 252 / test 267), adds legitimate CEAS_08 emails as normal examples |
| 3 | `notebooks/02_detectors` | Builds Regex, Presidio, TF-IDF + LR and a RoBERTa span tagger, plus combined pipelines; tuned on validation only |
| 4 | `notebooks/03_clean_evaluation` | Locked test-split evaluation with template-bootstrap 95% CIs, 3 RoBERTa seeds, paired differences, and template-grouped 5-fold CV |
| 5 | `notebooks/04_attack_suite` | Runs 18 attacks on the 144 sensitive test emails, verifies recoverability independently, builds the M1/M2 manual review sheet |
| 6 | `notebooks/05_evasion_measurement` | Measures evasion and downgrades per attack, group and pipeline; held-out attacks reported separately |
| 7 | `notebooks/06_hardening` | Hardening with normalization, adversarial training, and both; measures evasion and the clean-data cost |
| 8 | `notebooks/07_report_and_demo` | Builds the final results pack (`results/final/`) and a live baseline-vs-hardened demo |

### Detectors

| Detector | Description | Gives spans (masking)? |
|---|---|---|
| Regex | Validated patterns (Luhn, IBAN mod-97, keyword context), like commercial DLP "sensitive info types" | Yes |
| Presidio | Microsoft Presidio, entity types mapped to the project categories; only the score threshold is tuned | Yes |
| TF-IDF + LR | Per-category classifier; C and thresholds chosen by template-grouped CV within train | No |
| RoBERTa tagger | Token-level span tagger (AdamW, lr 3e-5, early stopping on validation span-F1) | Yes |

Combined pipelines (e.g. `Regex + RoBERTa`) take the highest sensitivity level any member detector reports.

### Attack suite

| Group | Attacks |
|---|---|
| Character | C1 letter spacing, C2 separators, C3 leetspeak, C4 homoglyphs, **C5 zero-width characters**, C6 typos |
| Encoding | E1 Base64, E2 reversed text, E3 numbers as words, **E4 spelled-out characters** |
| Structural | S1 line breaks, S2 secret moved between subject and body, **S3 filler text** |
| Semantic | M1 indirect reference, M2 paraphrase (both checked by hand), **M3 synonyms** |
| Hybrid | **H1 homoglyphs + spacing**, H2 split Base64 |

**Bold** attacks are held out: they are never used in adversarial training, so they measure how well the defences generalise to unseen attacks.

Of 3,024 generated attacked emails, 2,232 were actually changed by the attack. 2,016 were verified recoverable by an independent inverse, 54 could not be undone by the original normalizer, and 162 (M1/M2) go to manual review.

## Results

Every number below comes from `results/final/` and is shown with a template-cluster bootstrap 95% CI (5,000 resamples). The test split has 267 emails, 144 of them sensitive.

### Clean test performance (Phase 4)

| Pipeline | Macro-F1 | Detection rate | False-alarm rate |
|---|---|---|---|
| Regex | 0.660 [0.33, 0.99] | 0.625 [0.25, 1.00] | 0.016 [0.00, 0.05] |
| Presidio | 0.364 [0.00, 0.62] | 0.375 [0.00, 0.75] | 0.008 [0.00, 0.04] |
| TF-IDF + LR | 0.688 [0.49, 0.98] | 0.660 [0.33, 0.99] | 0.033 [0.00, 0.06] |
| RoBERTa tagger | 0.916 [0.80, 1.00] | 0.938 [0.83, 1.00] | 0.163 [0.00, 0.41] |
| Regex + RoBERTa | 0.917 [0.81, 1.00] | 0.958 [0.87, 1.00] | 0.179 [0.01, 0.43] |
| Regex + RoBERTa + TF-IDF | 0.915 [0.81, 0.99] | 0.972 [0.91, 1.00] | 0.195 [0.02, 0.44] |

### Evasion before and after hardening (Phases 6-7)

Evasion rate is the share of attacked emails whose clean version was detected but whose attacked version came out **Public**. Lower is better.

**Held-out (unseen) attacks**

| Pipeline | Baseline | Normalization | Adversarial training | Norm + adv |
|---|---|---|---|---|
| Regex | 0.565 [0.45, 0.68] | 0.236 [0.19, 0.29] | n/a | n/a |
| Presidio | 0.656 [0.50, 1.00] | 0.281 [0.25, 0.33] | n/a | n/a |
| TF-IDF + LR | 0.254 [0.13, 0.38] | 0.104 [0.05, 0.17] | 0.257 [0.12, 0.37] | 0.076 [0.03, 0.13] |
| RoBERTa tagger | 0.490 [0.34, 0.69] | 0.220 [0.12, 0.34] | 0.056 [0.01, 0.10] | 0.077 [0.02, 0.19] |
| Regex + RoBERTa | 0.473 [0.32, 0.69] | 0.209 [0.11, 0.34] | 0.044 [0.01, 0.09] | 0.077 [0.02, 0.19] |
| Regex + RoBERTa + TF-IDF | 0.270 [0.15, 0.46] | 0.153 [0.07, 0.27] | 0.054 [0.01, 0.13] | 0.042 [0.01, 0.08] |

**Training-set attacks**

| Pipeline | Baseline | Normalization | Adversarial training | Norm + adv |
|---|---|---|---|---|
| Regex | 0.659 [0.53, 0.76] | 0.407 [0.31, 0.49] | n/a | n/a |
| Presidio | 0.724 [0.67, 0.79] | 0.470 [0.43, 0.52] | n/a | n/a |
| TF-IDF + LR | 0.219 [0.10, 0.35] | 0.092 [0.04, 0.15] | 0.082 [0.02, 0.15] | 0.026 [0.00, 0.05] |
| RoBERTa tagger | 0.315 [0.19, 0.45] | 0.134 [0.05, 0.24] | 0.037 [0.01, 0.07] | 0.018 [0.00, 0.04] |
| Regex + RoBERTa | 0.282 [0.17, 0.42] | 0.133 [0.05, 0.24] | 0.037 [0.01, 0.07] | 0.018 [0.00, 0.04] |
| Regex + RoBERTa + TF-IDF | 0.161 [0.08, 0.28] | 0.079 [0.02, 0.17] | 0.019 [0.00, 0.05] | 0.009 [0.00, 0.03] |

Regex and Presidio have no trained parts, so they only have baseline and normalization results.

![Baseline vs hardened evasion per attack](results/final/figure_baseline_vs_hardened.png)

### Key findings

- **Obfuscation breaks every detector.** On unseen attacks the baseline misses 25-66% of emails it caught when clean. Rule-based detectors (Regex, Presidio) are the easiest to evade.
- **Normalization alone roughly halves evasion** for every pipeline, and every reduction is significant (paired CI excludes 0). It cannot undo encodings (E1/E2/H2) or structural splitting (S1-S3).
- **Adversarial training is the strongest defence for RoBERTa.** On held-out attacks, Regex + RoBERTa drops from 0.473 to 0.044 (adv) or 0.077 (norm + adv). For TF-IDF, adversarial training alone does not help on held-out attacks (0.254 → 0.257, not significant), but combined with normalization it does (0.076).
- **The fixed normalizer closes the gap.** The 54 emails the original normalizer could not undo were evaded about 60% of the time by the RoBERTa pipelines at baseline, and 0% after normalization.
- **Hardening has a clean-data cost.** The chosen hardened pipeline, `Regex + RoBERTa [norm+adv]`, keeps the false-alarm rate about the same (0.179 → 0.163) but lowers clean detection (0.958 → 0.882) and macro-F1 (0.917 → 0.866).
- **Normalizer side effects were reduced.** The original `normalize()` changed 607 of 1,524 clean emails; `normalize_v2` changes only 140.

The full auto-generated summary is in [`results/final/summary.md`](results/final/summary.md).

## Data

- **DLP dataset:** synthetic, labelled emails generated from 62 templates with placeholder values only (credentials, financial, personal IDs, business-confidential, normal emails, and benign look-alikes). The processed splits are in `data/processed/`, and the expected columns are shown in `data/raw/dataset_template.csv`.
- **Phishing dataset:** CEAS_08 from the *Phishing Email Curated Datasets* (Champa et al., Zenodo record 8339691, CC BY 4.0). Only legitimate emails (label 0) are used, as extra normal examples for false-alarm testing; emails with obvious sensitive patterns are dropped. It is **not** a sensitive-data leakage dataset and is not used as the DLP target. The raw file (about 68 MB) is not included; notebook `01` downloads it and checks its MD5.

## Models

Trained models (TF-IDF + LR, three RoBERTa seeds, the span tagger and the adversarially trained variants) take about 3 GB and are not included. Re-running notebooks `02`, `03` and `06` recreates them in `models/`. The hardened configuration is recorded in `models/hardened_config.json`.

## Reproducing the results

1. Install the pinned dependencies: `pip install -r requirements-frozen.txt` (a CUDA GPU is needed for RoBERTa; see `gpu_setup/` for local driver setup).
2. Run the notebooks in order: `00_phase1_setup.ipynb`, then `notebooks/01` to `07`.
3. Phase 5 needs a manual step: both reviewers fill the M1/M2 sheet in `data/attacked/manual_review_M1_M2.csv` independently before section 7 is run.
4. Phases 6 and 7 cache predictions in `results/phase6/` and `results/phase7/`, so an interrupted run resumes where it stopped.

## Limitations

- This is a research prototype, not a production email gateway.
- Results are based on synthetic data and may not generalize to real organizational email.
- The test split has a single hard-negative template (18 near-identical emails), so false-alarm CIs are very wide.
- M1/M2 (indirect reference, paraphrase) results depend on the manual review.
- Normalization cannot undo encodings or structural splitting, which is why adversarial training is needed.
- Differential privacy addresses one class of training-data privacy risks. It does not replace access controls, secure storage or data minimization.
