"""Step 2: real negatives from CEAS_08 (legitimate mail of 2008), screened but not filtered.

  python data/v2/build/ceas.py       raw/CEAS_08.csv -> raw/ceas_negatives.parquet
"""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from enron import MAX_WORDS, MIN_WORDS, body_hash, reject  # noqa: E402

RAW = HERE.parent / "raw"
FILE = RAW / "CEAS_08.csv"
URL = "https://zenodo.org/records/8339691/files/CEAS_08.csv?download=1"
MD5 = "1f0d59191eec892a709995d48cd8decb"
N, DOMAIN_CAP, SEED = 300, 10, 0


def load():
    """Legitimate emails with the same length, language and duplicate rules as Enron. No sensitive-pattern filter."""
    md5 = hashlib.md5(FILE.read_bytes()).hexdigest()
    if md5 != MD5:
        raise SystemExit(f"CEAS_08.csv has MD5 {md5}, expected {MD5}")
    df = pd.read_csv(FILE, keep_default_na=False, dtype=str)
    df["row"] = [f"CEAS08_{i}" for i in range(len(df))]
    df = df[df.label == "0"].copy()
    n = len(df)
    df["domain"] = df.sender.str.extract(r"@([A-Za-z0-9.-]+)", expand=False).fillna("").str.lower().str.strip(".")
    df["subject"] = df.subject.str.replace(r"\s+", " ", regex=True).str.strip()
    df["body"] = df.body.str.replace("\r\n", "\n").str.strip()
    df = df[(df.domain != "") & (df.body.map(reject) == "")]
    df = df[~df.body.map(body_hash).duplicated()]
    print(f"{n} legitimate emails, {len(df)} of {MIN_WORDS}-{MAX_WORDS} words after cleaning, {df.domain.nunique()} sender domains")
    return df


def main():
    from screen import screen
    df = load()
    df = df.iloc[np.random.default_rng(SEED).permutation(len(df))]
    df = df[df.groupby("domain").cumcount() < DOMAIN_CAP].iloc[:N].reset_index(drop=True)
    df["hits"] = screen(df.subject, df.body)
    df["flagged"] = df.hits != "[]"
    df[["row", "domain", "date", "subject", "body", "hits", "flagged"]].to_parquet(RAW / "ceas_negatives.parquet", index=False)
    print(f"kept {len(df)} from {df.domain.nunique()} domains, flagged {df.flagged.sum()}")


if __name__ == "__main__":
    main()
