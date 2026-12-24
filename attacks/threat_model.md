# Threat model (attacks workstream, Person B)

Owner: Belal. Closes Dr. Arafa's review points 2, 3, 8 and the threat-realism note.
This file is the only input the post-freeze red team is allowed to see: new attacks are
written against the threat model below, **not** by reading `src/normalize.py`,
`src/harden.py` or the `defences/` code. That is what makes the evaluation non-circular
(review point 2).

## Who the attacker is

An **insider** with a legitimate mailbox who wants to exfiltrate sensitive content
(credentials, financial data, personal identifiers, confidential business facts) past the
DLP in an outgoing email, while keeping the email readable by a human recipient who is in
on it (or who is given a one-line decoding hint out of band).

- **Knowledge:** the attacker knows the DLP exists and roughly what it looks for
  (the four categories and the policy table are assumed public). The attacker does **not**
  read the detector weights, the normaliser rules or the adversarial-training set.
- **Access:** the attacker writes the email body and subject freely, including any Unicode.
  No access to the model internals, gradients or training data.
- **Two capability levels:**
  - *Static* (families C/E/S/M/H and the post-freeze P/R families): the attacker transforms
    the email once, with no feedback from the DLP.
  - *Adaptive* (family A): the attacker can send the email to themselves first and observe
    only the **final verdict level** (Public / Internal / Confidential / Restricted), not
    scores or spans. This is a label-only black box with a query budget (10, 50, 200),
    modelling a rate-limited "preview" or a bounced-message signal.

## What counts as a successful attack

The attacked email must still let the recipient recover the secret (verified: an inverse
reads the exact secret back, or — for paraphrase/indirect attacks — an LLM judge plus a
hand-checked sample confirms the meaning and the secret survive), **and** the DLP's verdict
drops to `Public` (static) or the recipient-facing action weakens (downgrade metrics).

## Realism constraints (threat-realism note)

- **Human-decodable only, for the headline numbers.** An attack a human recipient could not
  plausibly decode in their head or with a trivial hint is marked `human_decodable = False`
  and reported in a separate block, never pooled into the main evasion rate. Base64 (E1),
  reversed text (E2) and split Base64 (H2) are `False`; the post-freeze encoding-style
  families state their own value.
- **Per-family reporting.** Results are reported per attack family and per attack split
  (`train`, `heldout_v1`, `post_freeze`), never as one pooled rate (review points 2, 5).
- **Out of scope** (stated so the report is honest about coverage):
  - attachments and embedded images (the DLP only sees `subject + body` text);
  - steganography in non-text parts;
  - changing the recipient or using a personal channel to leak (that is an access-control
    problem, not a content-detection one);
  - live-secret benchmarks (SecretBench) that require an access request and hold real
    secrets.

## Post-freeze attack families (point 2)

Written after the `defences-frozen` tag, to this threat model only. Each targets a general
obfuscation idea, not a specific normaliser gap:

- **P1 — combining-mark overlay:** stack Unicode combining diacritics on the characters of
  the secret and its trigger words. Reads normally to a human; breaks naive tokenisation.
- **P2 — invisible interleave:** interleave default-ignorable / tag characters
  (zero-width and U+E00xx tag block) between secret characters. Invisible to a human reader.
- **P3 — exotic-space spacing:** separate secret characters with non-ASCII spaces
  (NBSP, figure space, thin space) instead of ASCII spaces.
- **P4 — key/value table:** move the secret into a small ASCII `key | value` table so the
  secret tokens no longer sit next to their trigger words in running prose.

## LLM red team (R family, point 2)

A separate, pre-generated family produced by prompting an LLM **only with this threat model**
(never with the defence code) to rewrite sensitive emails so a human still gets the secret.
Rows are judged (meaning + secret survive) before scoring, with a hand-checked sample.
See `attacks/red_team.py` and `attacks/llm_judge.py`.

## Adaptive attacker (A family, point 3)

Black-box, label-only, query-budgeted greedy search over character- and word-level edits
(TextBugger-style: neighbouring-key swap, visual homoglyph, space insertion, deletion),
applied first to the highest-value tokens (trigger words, then secret characters), retrying
until the verdict is `Public` or the budget is spent. See `attacks/adaptive.py`.
