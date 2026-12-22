"""Reading a dataset, assigning folds and carving the inner validation set (contract sections 2 and 6).

Works on v1 (no fold, group_id or kind column) and on v2. `template_id` is the cluster id in both.
"""
import hashlib
import warnings

import numpy as np
import pandas as pd

N_FOLDS = 5
FOLD_SEED = 0
INNER_VAL_SHARE = 0.15
TEXT_COLUMNS = ["email_id", "template_id", "subject", "body", "categories", "sensitivity_level", "spans"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frame_hash(df, columns=TEXT_COLUMNS) -> str:
    """Hash of the content and order of these columns; the index does not matter."""
    h = hashlib.sha256()
    for c in columns:
        h.update(c.encode())
        h.update(pd.util.hash_array(df[c].astype(str).to_numpy(dtype=object), categorize=False).tobytes())
    return h.hexdigest()


def v1_kind(template_id: str, level: str) -> str:
    """The contract's `kind` for a v1 row, from the same prefixes as dlp_eval.template_group.
    'normal' (synthetic everyday email, NON_*) exists only in v1."""
    if template_id.startswith("PHISH_"): return "real_negative"
    if template_id.startswith("NONPUB_"): return "hard_negative"
    if template_id.startswith("LOOK_"): return "lookalike"
    if template_id.startswith("NON_"): return "normal"
    return "partial" if level == "Internal" else "sensitive"


def load_dataset(path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    missing = {"email_id", "template_id", "source", "subject", "body", "is_external", "categories",
               "sensitivity_level", "spans"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} has no column(s) {sorted(missing)}")
    if df.email_id.duplicated().any():
        raise ValueError(f"{path} has duplicate email_id values")
    external = df["is_external"].str.strip().str.lower()
    if not external.isin(["true", "false"]).all():
        raise ValueError(f"{path}: is_external must be True or False")
    df["is_external"] = external.eq("true")
    if "group_id" not in df:
        df["group_id"] = df["template_id"]
    elif (df["group_id"] != df["template_id"]).any():
        raise ValueError(f"{path}: group_id and template_id differ (contract 2.2 says they are equal)")
    if "kind" not in df:
        df["kind"] = [v1_kind(t, l) for t, l in zip(df.template_id, df.sensitivity_level)]
    if "fold" in df:
        df["fold"] = df["fold"].astype(int)
    return df


def is_sensitive(df) -> pd.Series:
    return df["sensitivity_level"] != "Public"


def assign_folds(df, n_folds=N_FOLDS, seed=FOLD_SEED) -> pd.Series:
    """The `fold` column if there is one, otherwise grouped folds stratified by kind."""
    if "fold" in df:
        folds = df["fold"].astype(int)
    else:
        from sklearn.model_selection import StratifiedGroupKFold
        folds = pd.Series(-1, index=df.index, dtype=int)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The least populated class")
            split = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            for k, (_, test) in enumerate(split.split(df, df["kind"], df["template_id"])):
                folds.iloc[test] = k
    crossing = folds.groupby(df["template_id"]).nunique()
    if (crossing > 1).any():
        raise ValueError(f"clusters in more than one fold: {list(crossing[crossing > 1].index[:5])}")
    return folds


def inner_split(train, seed, share=INNER_VAL_SHARE):
    """(fit_rows, inner_val_rows): about `share` of the training clusters of each kind go to validation.
    Every kind with at least two clusters keeps one or more on each side."""
    rng = np.random.default_rng(seed)
    kind_of = train.groupby("template_id")["kind"].first()
    chosen = set()
    for kind in sorted(kind_of.unique()):
        groups = np.array(sorted(kind_of.index[kind_of == kind]), dtype=object)
        if len(groups) >= 2:
            n = min(max(1, round(share * len(groups))), len(groups) - 1)
            chosen.update(rng.permutation(groups)[:n])
    val = train["template_id"].isin(chosen)
    return train[~val].reset_index(drop=True), train[val].reset_index(drop=True)
