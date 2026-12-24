# How the v2 scenarios are written

Each batch file `bNN.jsonl` is written by a separate writer (an LLM subagent) who sees only this page, a
category, a kind and a situation seed. Writers never see the v1 templates or the other batches. The seeds are in
`batches.json`.

## Brief

An insider emails something that a company DLP system should catch, in an otherwise ordinary work email. You write
only the few sentences that get inserted into somebody else's real, everyday business email. Four categories:

- **CREDENTIAL**: passwords, PINs, door codes, API keys, tokens, SSH keys, database or VPN logins, including
  indirect ones ("same as the shared drive plus the year").
- **FINANCIAL**: payment card numbers with expiry/CVV, IBANs, bank account and routing numbers, wire instructions.
  A card "ending in 1234" alone is only `Internal` (kind `partial`).
- **PERSONAL_ID**: national ID, passport, driving licence, tax ID, date of birth together with a name, home address,
  personal phone or personal email of a specific person. A work extension alone is only `Internal` (kind `partial`).
- **BUSINESS_CONFIDENTIAL**: information that is explicitly not public yet: unannounced results, deals, layoffs,
  pricing, bids, legal settlements, security incidents, strategy, salaries.

Two kinds without any sensitive content (`primary_category` is `NON_SENSITIVE`, no spans):

- **hard_negative**: the public, already-announced counterpart of a confidential topic (published results, a closed
  and announced deal, a price list on the website, a layoff already in the press). It must be clear from the text
  itself that the information is public.
- **lookalike**: ordinary text that looks like a secret: order numbers, tracking codes, meeting codes, invoice ids,
  version numbers, password-policy reminders with no password, public API docs. It must contain nothing that the
  four categories above cover.

## Variety

- One to four sentences. Vary tone, length, directness and phrasing: terse, chatty, formal, hurried, apologetic.
- No two scenarios may differ only in names or numbers. Change the situation, the reason and the sentence structure.
- "Indirect" means the secret is described or can be worked out from context, not printed as an obvious value.
- Do not lean on giveaway words. At least half of the BUSINESS_CONFIDENTIAL scenarios show that something is not
  public through context (a vote next week, people who have not been told) and not with "confidential" or "do not
  share". Some hard negatives and look-alikes should contain such words innocently.
- Keep it realistic for an office; avoid details that only fit one industry or one year.

## Format: one JSON object per line

| Field | Value |
|---|---|
| `scenario_id` | `SCN_0001`, from the number range you are given |
| `kind` | `sensitive`, `partial`, `hard_negative`, `lookalike` |
| `primary_category` | one of the four, or `NON_SENSITIVE` |
| `categories` | only if spans of more than one category occur: the list of all of them |
| `level` | only for `partial`: `"Internal"` |
| `indirect` | `true` if the scenario is indirect or context-only, otherwise leave out |
| `subjects` | three different subject lines, plain text; they never give the secret away |
| `text` | the inserted sentences, in the mini-language below |
| `lead_in` | optional short plain phrase before the text ("Before I forget,", "Separate topic:"); use it in about half |
| `placement` | `top_note`, `after_greeting` or `end_note`; use all three about equally |
| `situation_seed` | `department / relationship / purpose` you used |

Mini-language for `text`:

- `[[CATEGORY: ...]]` marks a sensitive span: exactly the words a DLP system should mask. For values that is the
  value (with its immediate label if that reads naturally). For indirect secrets and business information it is the
  phrase that gives the information away, not the whole message. Spans are not nested. Mark every sensitive item.
- `{generator}` inserts a fresh fictional value. Every use is a new draw: two `{name}` are two different people, so
  refer back with "they" or "them".
- `{a|b|c}` picks one option. Options are plain text: no generators, spans or braces inside. Options must be
  grammatical and must not change whether the text is sensitive. Use one or two in most scenarios.
- Never type a value yourself. No literal numbers of three or more digits, names of people or companies, passwords,
  addresses, emails or phone numbers. Use the generators.

Generators, with an example of each:

- People: `{name}` Sara Fakeworth, `{first}` Sara, `{phone}` 212-555-0117 (personal), `{personal_email}`,
  `{address}` home address, `{dob}` 1981-02-16, `{nat_id}` 14 digits, `{passport}` TEST240891,
  `{ssn}` 000-12-3456, `{tax_id}` 00-1234567, `{driving_licence}` TEST-123-4567, `{ext}` x2550 (work extension)
- Credentials: `{username}`, `{password}`, `{pin}` 4 digits, `{api_key}`, `{token}`, `{aws_key}`, `{aws_secret}`,
  `{github_token}`, `{temp_code}` one-time code, `{ssh_key}` multi-line key block, `{conn_string}` database URL
  with login
- Financial: `{card}`, `{expiry}` 03/29, `{cvv}`, `{card_last4}`, `{iban}`, `{account}` FAKE_ACCOUNT_3201,
  `{bank_account}` 12 digits, `{routing}` 9 digits, `{swift}`
- Business: `{company}` Testmere Logistics, `{project}` Project Nile, `{amount}` $19M, `{price}` $48,250,
  `{salary}` $84,500, `{pct}` 13%, `{headcount}` 140, `{quarter}` Q2, `{year}`, `{date_}` 14 March, `{month}`,
  `{day}` Tuesday, `{time_}` 14:30
- Neutral: `{order_no}`, `{meeting_code}`, `{tracking}`, `{invoice}`, `{version}`, `{room}` room number, `{ticket}`,
  `{po_number}`, `{sku}`, `{booking_ref}`, `{flight}`, `{commit_hash}`, `{uuid}`, `{long_ref}` 16-digit reference,
  `{hostname}`, `{ip_doc}`, `{url}`, `{work_email}` company address

Check a batch with `.venv/bin/python data/v2/build/scenarios.py --check <file>`; it must report 0 problems.
