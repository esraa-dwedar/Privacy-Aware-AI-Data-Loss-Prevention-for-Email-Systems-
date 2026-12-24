"""Step 1: real negatives and carrier emails from the CMU Enron corpus.

  python data/v2/build/enron.py parse     archive -> raw/enron_pool.parquet     (sent folders, cleaned, deduplicated)
  python data/v2/build/enron.py screen    pool    -> raw/enron_screened.parquet (every email screened)
  python data/v2/build/enron.py sample    -> raw/enron_negatives.parquet and raw/enron_carriers.parquet (disjoint)
"""
import argparse
import email
import hashlib
import re
import sys
import tarfile
from email.header import decode_header, make_header
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RAW = HERE.parent / "raw"
ARCHIVE = RAW / "enron_mail_20150507.tar.gz"
URL = "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz"
SENT = {"sent", "sent_items", "_sent_mail"}
MIN_WORDS, MAX_WORDS = 25, 350
SEED = 0
N_NEGATIVES, NEG_CAP = 1500, 40
N_CARRIERS, CARRIER_CAP = 2500, 40
N_WITH_GREETING = 800            # carriers that open with a greeting, for the after_greeting placement

# ---------------------------------------------------------------- cleaning
CUT = re.compile("|".join([
    r"^[ \t>]*-+\s*Original Message\s*-+",
    r"^.*\bForwarded by\b",
    r"^[ \t]*-+\s*Forwarded\b",
    r"^[ \t]*-*\s*Begin forwarded message",
    r"^[ \t]*(?:From|To|Sent|Cc|Subject|Date)[ \t]*:.*\n(?:[ \t]*\n)?(?:.*\n){0,3}?[ \t]*(?:From|To|Sent|Cc|cc|Subject|Date)[ \t]*:",
    r"^[ \t]*(?:To|From):[ \t]",
    r"^.*-Original Message-",
    r"^.*<[^>\n]+@[^>\n]+>[ \t]*\n[ \t]*\d{1,2}/\d{1,2}/\d{2,4}",
    r"^[ \t]*Please respond to\b",
    r"^.*\bwrote:[ \t]*$",
    r"^[ \t]*_{8,}",
]), re.M | re.I)
# Notes quotes start with '"Name" <address> on 01/02/2001 03:04:05 PM' or a name line above a date line
NOTES_LINE = re.compile(r"\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM)?\s*$", re.I)
ATTACHMENT = re.compile(r"<<[^>\n]*>>|\(See attached file:[^)]*\)|\[(?:IMAGE|image)\]|^[ \t]*-[ \t]*\S.*\.(?:doc|xls|ppt|pdf|txt|htm|html|jpg|gif|zip|vcf|url)[ \t]*$",
                        re.M | re.I)
PHONEISH = re.compile(r"\(?\d{3}\)?[\s./-]*\d{3}[\s.-]\d{4}|\b(?:phone|fax|tel|cell|pager|office|mobile)\b|@|\bEnron\b|\b(?:Suite|Street|Smith St)\b", re.I)
QP = re.compile(r"=(?:20|09|0D|0A|3D|\n)|=[0-9A-F]{2}=[0-9A-F]{2}")
STOP = set("the to of and a in is for on that this with be i you we it are have will at as if from or not can your me our was "
           "do please any would they has he she but by an all my so there what when up out about get us know let need".split())


def strip_quotes(text):
    """The owner's own text: everything above the first quoted or forwarded message."""
    m = CUT.search(text)
    if m:
        text = text[:m.start()]
        lines = text.rstrip().split("\n")
        # the name and date lines that Notes puts above the quoted header
        while lines and (NOTES_LINE.search(lines[-1]) or re.search(r"@\w+$|<[^>]+@[^>]+>|\bon \d{1,2}/\d{1,2}/", lines[-1])):
            lines.pop()
            if lines and lines[-1].strip() and len(lines[-1].split()) <= 4 and not re.search(r"[.?!,]$", lines[-1].strip()):
                if len(lines) > 1 and not lines[-2].strip():
                    lines.pop()
        text = "\n".join(lines)
    return "\n".join(l for l in text.split("\n") if not l.lstrip().startswith(">"))


def strip_signature(text, owner_names):
    """Cut a contact block after the owner's name near the end; the name itself stays."""
    text = re.split(r"^--[ \t]*$|^-*[ \t]*\n?Sent from my BlackBerry", text, maxsplit=1, flags=re.M)[0].rstrip()
    lines = text.split("\n")
    for i in range(len(lines) - 1, max(len(lines) - 12, 0), -1):
        words = re.findall(r"[a-z]+", lines[i].lower())
        if words and len(words) <= 5 and owner_names & set(words):
            rest = "\n".join(lines[i + 1:])
            if PHONEISH.search(rest) and len(rest.split()) <= 40:
                lines = lines[:i + 1]
                break
    return "\n".join(lines)


def clean_body(raw, owner_names=frozenset()):
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ").replace("\xa0", " ")
    text = strip_signature(ATTACHMENT.sub("", strip_quotes(text)), owner_names)
    text = "\n".join(l.rstrip() for l in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def reject(body):
    """Why this body is not kept, or ''."""
    words = body.split()
    if len(words) < MIN_WORDS: return "short"
    if len(words) > MAX_WORDS: return "long"
    if QP.search(body): return "encoding damage"
    if sum(c.isascii() for c in body) < 0.98 * len(body): return "not English"
    if sum(c.isalpha() or c.isspace() for c in body) < 0.85 * len(body): return "table or code"
    tokens = [w.lower().strip(".,!?;:()\"'") for w in words]
    if sum(t in STOP for t in tokens) < 0.2 * len(tokens): return "not English"
    return ""


def body_hash(body):
    return hashlib.sha256(" ".join(re.findall(r"[a-z0-9]+", body.lower())).encode()).hexdigest()


# ---------------------------------------------------------------- carriers
GREETING = re.compile(r"(?!(?:yes|no|ok|okay|thanks|sure|well|please|also|fyi|sorry|sir)\b)(?:(?:hi|hello|hey|dear|good (?:morning|afternoon|evening))\b[^\n.?!]{0,40}|"
                      r"[A-Z][a-z]+(?:(?:,| and| &|/) ?[A-Z][a-z]+){0,3} ?)(?:[,:!-]|--)[ ]*(?=\n)", re.I)

# A carrier must not hold something sensitive of its own that the screen cannot see, such as the sender's pay rise.
NOT_A_CARRIER = re.compile(r"\b(raise|bonus(?:es)?|severance|resign\w*|terminat\w*|laid off|lay-?offs?|merger|acquisition|settlement|"
                           r"lawsuit|litigation|compensation|bid|social|visa|passport|birthday|born|\$ ?\d[\d,.]* ?(?:million|mm|billion))\b", re.I)


def greeting_end(body):
    m = GREETING.match(body)
    return m.end() if m and len(m.group(0).split()) <= 6 else 0


# ---------------------------------------------------------------- stages
def _header(msg, name):
    value = msg.get(name) or ""
    try:
        value = str(make_header(decode_header(value)))
    except Exception:
        value = str(value)
    return re.sub(r"\s+", " ", value).strip()


def parse():
    from collections import Counter
    rows, seen, why = [], set(), Counter()
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for m in tar:
            parts = m.name.split("/")
            if not m.isfile() or len(parts) != 4 or parts[2] not in SENT:
                continue
            why["sent messages"] += 1
            msg = email.message_from_bytes(tar.extractfile(m).read())
            if msg.is_multipart() or msg.get_content_type() != "text/plain":
                why["not plain text"] += 1
                continue
            raw = msg.get_payload(decode=True).decode("latin-1")
            names = set(re.findall(r"[a-z]{3,}", _header(msg, "X-From").split("<")[0].lower())) | {parts[1].split("-")[0]}
            body = clean_body(raw, names - {"enron", "ect", "com", "hou"})
            r = reject(body)
            if r:
                why[r] += 1
                continue
            # the same text, or a form letter that opens with the same 15 words
            keys = {body_hash(body), body_hash(" ".join(re.findall(r"[a-z0-9]+", body.lower())[:15]))}
            if keys & seen:
                why["duplicate"] += 1
                continue
            seen |= keys
            rows.append(dict(mailbox=parts[1], message_id=_header(msg, "Message-ID").strip("<>"), path=m.name,
                             date=_header(msg, "Date"), subject=_header(msg, "Subject"), body=body))
    df = pd.DataFrame(rows)
    if df.message_id.duplicated().any():
        raise SystemExit("message ids are not unique")
    df.to_parquet(RAW / "enron_pool.parquet", index=False)
    print(dict(why))
    print(f"kept {len(df)} emails from {df.mailbox.nunique()} mailboxes")


def run_screen(jobs):
    from screen import screen
    df = pd.read_parquet(RAW / "enron_pool.parquet")
    df["hits"] = screen(df.subject, df.body, jobs=jobs)
    df["flagged"] = df.hits != "[]"
    df.to_parquet(RAW / "enron_screened.parquet", index=False)
    print(f"flagged {df.flagged.mean():.1%} of {len(df)}")


def capped_sample(df, n, cap, rng):
    """n rows in random order with at most `cap` per mailbox."""
    df = df.iloc[rng.permutation(len(df))]
    df = df[df.groupby("mailbox").cumcount() < cap]
    if len(df) < n:
        raise SystemExit(f"only {len(df)} rows available, {n} needed")
    return df.iloc[:n].reset_index(drop=True)


def sample():
    df = pd.read_parquet(RAW / "enron_screened.parquet").sort_values("message_id").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    neg = capped_sample(df, N_NEGATIVES, NEG_CAP, rng)
    rest = df[~df.flagged & ~df.message_id.isin(neg.message_id)]
    rest = rest[~(rest.subject + "\n" + rest.body).str.contains(NOT_A_CARRIER)]
    greets = rest.body.map(greeting_end) > 0
    car = pd.concat([capped_sample(rest[greets], N_WITH_GREETING, CARRIER_CAP // 2, rng),
                     capped_sample(rest[~greets], N_CARRIERS - N_WITH_GREETING, CARRIER_CAP // 2, rng)], ignore_index=True)
    if neg.mailbox.nunique() < 100:
        raise SystemExit("fewer than 100 mailboxes among the negatives")
    neg.to_parquet(RAW / "enron_negatives.parquet", index=False)
    car.to_parquet(RAW / "enron_carriers.parquet", index=False)
    print(f"negatives {len(neg)} from {neg.mailbox.nunique()} mailboxes, flagged {neg.flagged.sum()}; "
          f"carriers {len(car)} from {car.mailbox.nunique()} mailboxes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["parse", "screen", "sample"])
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    {"parse": parse, "screen": lambda: run_screen(a.jobs), "sample": sample}[a.stage]()
