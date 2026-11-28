# Privacy-Aware AI Data Loss Prevention for Email Systems


## Overview

This project is a research prototype of an AI-powered Data Loss Prevention (DLP) system for email. It examines email subjects and bodies for sensitive information (credentials, personal identifiers, financial details, confidential business terms), assigns a sensitivity level (Public, Internal, Confidential, Restricted), and recommends a policy action (Allow, Warn, Mask or Block).

The repository covers the DLP pipeline, an evaluation of how evasion attacks bypass the detectors, and the hardening of the detectors against those attacks. The original proposal also plans a comparison between a conventional model and one trained with differential privacy (DP-SGD).

The system only recommends or simulates actions. It does not connect to a real mailbox. All DLP data is synthetic: no real passwords, personal records or financial details are used.

The full proposal is in [`docs/`](docs/).

## Project Structure

```
.
├── docs/            Project proposal
├── data/
│   ├── raw/         Original datasets (not included, see Data below)
│   ├── processed/   Train / validation / test splits and the DLP dataset
│   └── attacked/    Test set after evasion attacks, and manual review file
├── src/             Detection, attack, evasion and hardening code
├── models/          Trained models (not included, see Models below)
├── notebooks/       Experiments, numbered by phase (Google Colab)
└── results/
    ├── tables/      Result tables (CSV)
    ├── figures/     Plots
    ├── phase6/      Phase 6 outputs
    ├── phase7/      Phase 7 outputs
    └── final/       Final outputs
```

## Pipeline

| Step | Notebook | What it does |
|---|---|---|
| 0 | `00_phase1_setup` | Project setup |
| 1 | `01_data_preparation` | Prepares the datasets and splits |
| 2 | `02_detectors` | Pattern-based and ML detectors |
| 3 | `03_clean_evaluation` | Evaluation on clean (unattacked) data |
| 4 | `04_attack_suite` | Applies evasion attacks to the test set |
| 5 | `05_evasion_measurement` | Measures how much the attacks reduce detection |
| 6 | `06_hardening` | Hardens the detectors against the attacks |
| 7 | `07_report_and_demo` | Report and demonstration |


## Data

- **DLP dataset:** synthetic, labeled email examples using placeholder values only. The expected columns are shown in `data/raw/dataset_template.csv`.
- **Phishing dataset:** the existing phishing email dataset is used for email preprocessing and as a phishing-context signal. It is **not** a sensitive-data leakage dataset and is not used as the DLP target. It is not included in this repository because of its size (about 68 MB). It is available in the team's shared Google Drive folder.

## Models

Trained models (TF-IDF + Logistic Regression and the RoBERTa checkpoints) are too large for Git and are not included.


## Limitations

- This is a research prototype, not a production email gateway.
- Results are based on synthetic data and may not generalize to real organizational email.
- Differential privacy addresses one class of training-data privacy risks. It does not replace access controls, secure storage or data minimization.
