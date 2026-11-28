# Results summary (auto-generated from saved tables)

- **Regex** on training attacks — evasion baseline: 0.659 [0.53, 0.76]; norm: 0.407 [0.31, 0.49]
- **Regex** on held-out attacks — evasion baseline: 0.565 [0.45, 0.68]; norm: 0.236 [0.19, 0.29]
- **Presidio** on training attacks — evasion baseline: 0.724 [0.67, 0.79]; norm: 0.470 [0.43, 0.52]
- **Presidio** on held-out attacks — evasion baseline: 0.656 [0.50, 1.00]; norm: 0.281 [0.25, 0.33]
- **TF-IDF+LR** on training attacks — evasion baseline: 0.219 [0.10, 0.35]; norm: 0.092 [0.04, 0.15]; adv: 0.082 [0.02, 0.15]; norm+adv: 0.026 [0.00, 0.05]
- **TF-IDF+LR** on held-out attacks — evasion baseline: 0.254 [0.13, 0.38]; norm: 0.104 [0.05, 0.17]; adv: 0.257 [0.12, 0.37]; norm+adv: 0.076 [0.03, 0.13]
- **RoBERTa tagger** on training attacks — evasion baseline: 0.315 [0.19, 0.45]; norm: 0.134 [0.05, 0.24]; adv: 0.037 [0.01, 0.07]; norm+adv: 0.018 [0.00, 0.04]
- **RoBERTa tagger** on held-out attacks — evasion baseline: 0.490 [0.34, 0.69]; norm: 0.220 [0.12, 0.34]; adv: 0.056 [0.01, 0.10]; norm+adv: 0.077 [0.02, 0.19]
- **Regex + RoBERTa** on training attacks — evasion baseline: 0.282 [0.17, 0.42]; norm: 0.133 [0.05, 0.24]; adv: 0.037 [0.01, 0.07]; norm+adv: 0.018 [0.00, 0.04]
- **Regex + RoBERTa** on held-out attacks — evasion baseline: 0.473 [0.32, 0.69]; norm: 0.209 [0.11, 0.34]; adv: 0.044 [0.01, 0.09]; norm+adv: 0.077 [0.02, 0.19]
- **Regex + RoBERTa + TF-IDF** on training attacks — evasion baseline: 0.161 [0.08, 0.28]; norm: 0.079 [0.02, 0.17]; adv: 0.019 [0.00, 0.05]; norm+adv: 0.009 [0.00, 0.03]
- **Regex + RoBERTa + TF-IDF** on held-out attacks — evasion baseline: 0.270 [0.15, 0.46]; norm: 0.153 [0.07, 0.27]; adv: 0.054 [0.01, 0.13]; norm+adv: 0.042 [0.01, 0.08]

False-alarm rate on clean test email (all test emails; hard negatives are ONE template, so read with the CI):
- Regex [baseline]: 0.016 [0.000, 0.055]
- Presidio [baseline]: 0.008 [0.000, 0.035]
- TF-IDF+LR [baseline]: 0.033 [0.000, 0.064]
- RoBERTa tagger [baseline]: 0.163 [0.000, 0.411]
- Regex + RoBERTa [baseline]: 0.179 [0.014, 0.429]
- Regex + RoBERTa + TF-IDF [baseline]: 0.195 [0.016, 0.438]
- Regex [norm]: 0.016 [0.000, 0.055]
- Presidio [norm]: 0.008 [0.000, 0.035]
- TF-IDF+LR [norm]: 0.033 [0.000, 0.064]
- RoBERTa tagger [norm]: 0.163 [0.000, 0.411]
- Regex + RoBERTa [norm]: 0.179 [0.014, 0.429]
- Regex + RoBERTa + TF-IDF [norm]: 0.195 [0.016, 0.438]
- TF-IDF+LR [adv]: 0.098 [0.000, 0.276]
- RoBERTa tagger [adv]: 0.138 [0.000, 0.378]
- Regex + RoBERTa [adv]: 0.154 [0.000, 0.396]
- Regex + RoBERTa + TF-IDF [adv]: 0.252 [0.009, 0.490]
- TF-IDF+LR [norm+adv]: 0.114 [0.000, 0.299]
- RoBERTa tagger [norm+adv]: 0.146 [0.000, 0.400]
- Regex + RoBERTa [norm+adv]: 0.163 [0.000, 0.418]
- Regex + RoBERTa + TF-IDF [norm+adv]: 0.276 [0.019, 0.526]

Normalizer side effects: original normalize() modified 607 of 1,524 clean emails, normalize_v2 modified 140.

Attack suite: 2070 changed automatic attack emails (+ 162 M1/M2 emails for manual review); 2016 verified recoverable by an independent inverse, 54 not undone by the original normalizer.