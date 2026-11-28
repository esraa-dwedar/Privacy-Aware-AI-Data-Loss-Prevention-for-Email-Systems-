"""Synthetic email DLP dataset generator (Phase 2).

Every value is fictional: reserved test card numbers, IBANs with the unassigned
bank code 0000, national IDs starting with 0 (invalid), 555-01xx phone numbers
(reserved for fiction), example.com / *.test domains, FAKE_/TEST_ prefixes.
"""
import json, random, re
import pandas as pd

COMPANY_DOMAIN = "company.test"
EXTERNAL_DOMAINS = ["partner.test", "vendor.test", "gmail.test", "consulting.test", "client.test"]
LEVELS = ["Public", "Internal", "Confidential", "Restricted"]
DEFAULT_LEVEL = {"CREDENTIAL": "Restricted", "FINANCIAL": "Restricted",
                 "PERSONAL_ID": "Confidential", "BUSINESS_CONFIDENTIAL": "Confidential"}
BASE_ACTION = {"Public": "Allow", "Internal": "Allow (logged)", "Confidential": "Warn", "Restricted": "Mask"}
EXTERNAL_ACTION = {"Public": "Allow", "Internal": "Warn", "Confidential": "Mask", "Restricted": "Block"}

FIRST = ["Omar", "Sara", "Youssef", "Mona", "Karim", "Laila", "Hassan", "Nadia", "Tarek", "Hana",
         "Adam", "Emily", "James", "Lucy", "Daniel", "Grace", "Ali", "Farida", "Ziad", "Rana"]
LAST = ["Testov", "Fakeworth", "Sample", "Demoir", "Placeholder", "Mockley", "Exampleton",
        "Dummett", "Fictio", "Specimen"]
STREETS = ["Test Street", "Sample Avenue", "Demo Road", "Placeholder Lane", "Mock Boulevard"]
CITIES = ["Fictional City", "Sampletown", "Demoville", "Testburg"]
PROJECTS = ["Falcon", "Orion", "Nile", "Cedar", "Atlas", "Helix", "Lotus", "Phoenix"]
TEST_CARDS = ["4111111111111111", "5555555555554444", "4012888888881881",
              "5105105105105100", "6011111111111117", "4242424242424242"]
WORDS = ["Blue", "River", "Delta", "Sun", "Pixel", "Cedar", "Echo", "Nova", "Amber", "Falcon"]


# ---------------- fictional value generators ----------------
def name(r): return f"{r.choice(FIRST)} {r.choice(LAST)}"
def first(r): return r.choice(FIRST)
def password(r):
    w1, w2 = r.sample(WORDS, 2)
    return r.choice([f"Test_{w1}_{r.randint(100,999)}", f"{w1}{w2}#{r.randint(2020,2030)}",
                     f"Fake!{w1}{r.randint(10,99)}", f"Demo{w2}@{r.randint(1000,9999)}"])
def api_key(r): return "sk-FAKE-" + "-".join("".join(r.choice("0123456789abcdef") for _ in range(4)) for _ in range(4))
def token(r): return "tok_TEST_" + "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(20))
def pin(r): return f"{r.randint(1000, 9999)}"
def username(r): return f"TEST_USER_{r.randint(100, 999)}"
def card(r):
    c = r.choice(TEST_CARDS)
    return r.choice([" ".join(c[i:i+4] for i in range(0, 16, 4)), "-".join(c[i:i+4] for i in range(0, 16, 4)), c])
def card_last4(r): return r.choice(TEST_CARDS)[-4:]
def cvv(r): return f"{r.randint(100, 999)}"
def expiry(r): return f"{r.randint(1,12):02d}/{r.randint(27,31)}"
def iban(r):
    """Egyptian-format IBAN (29 chars) with a valid mod-97 checksum, so validating
    detectors are tested fairly. Bank code 0000 is not assigned to any real bank."""
    bban = "0000" + "".join(str(r.randint(0, 9)) for _ in range(21))
    num = int("".join(str(int(c, 36)) for c in bban + "EG00"))
    raw = f"EG{98 - num % 97:02d}{bban}"
    return " ".join(raw[i:i+4] for i in range(0, len(raw), 4))
def account(r): return r.choice([f"FAKE_ACCOUNT_{r.randint(1000,9999)}", f"0000{r.randint(10**7, 10**8-1)}"])
def nat_id(r): return "0" + "".join(str(r.randint(0, 9)) for _ in range(13))
def passport(r): return f"TEST{r.randint(10**5, 10**6-1)}"
def phone(r): return r.choice([f"212-555-01{r.randint(0,99):02d}", f"(312) 555-01{r.randint(0,99):02d}", f"+1 415 555 01{r.randint(0,99):02d}"])
def address(r): return f"{r.randint(1,250)} {r.choice(STREETS)}, {r.choice(CITIES)}"
def dob(r): return r.choice([f"{r.randint(1,28):02d}/{r.randint(1,12):02d}/{r.randint(1965,2002)}",
                              f"{r.randint(1965,2002)}-{r.randint(1,12):02d}-{r.randint(1,28):02d}"])
def personal_email(r): return f"{r.choice(FIRST).lower()}.{r.choice(LAST).lower()}{r.randint(1,99)}@example.com"
def amount(r): return f"${r.randint(2, 95)}{r.choice(['M', '.5M'])}"
def pct(r): return f"{r.randint(5, 40)}%"
def project(r): return f"Project {r.choice(PROJECTS)}"
def year(r): return str(r.randint(2024, 2027))
def quarter(r): return r.choice(["Q1", "Q2", "Q3", "Q4"])
def ext(r): return f"x{r.randint(2000, 4999)}"
def order_no(r): return f"#{r.randint(1000,9999)}-{r.randint(2024,2027)}"
def meeting_code(r): return f"{r.randint(100,999)} {r.randint(100,999)} {r.randint(100,999)}"
def tracking(r): return "1ZTEST" + "".join(str(r.randint(0, 9)) for _ in range(12))
def invoice(r): return f"INV-{r.randint(2024,2027)}-{r.randint(1000,9999)}"
def version(r): return f"{r.randint(1,9)}.{r.randint(0,20)}.{r.randint(0,99)}"
def room(r): return f"{r.randint(100, 1999)}"
def day(r): return r.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Sunday"])
def time_(r): return r.choice(["10:00", "11:30", "13:00", "14:30", "16:00"])

GEN = {k: v for k, v in globals().items() if callable(v) and v.__module__ == __name__}

# ---------------- template mini-language ----------------
# A template body is a string. {gen} inserts a generated value; [[CATEGORY: ... ]] marks a
# sensitive span (the span covers the rendered text inside); {a|b|c} picks one option.
# Level override per template: level="Internal" for partial / low-risk matches.
T = []
def tpl(tid, cat, subjects, body, level=None, extra_cats=()):
    T.append(dict(template_id=tid, primary=cat, subjects=subjects, body=body, level=level, extra_cats=list(extra_cats)))

# ---- CREDENTIAL (explicit) ----
tpl("CRED_01", "CREDENTIAL", ["Portal access", "Login for the test portal", "Access details"],
    "{Here are|These are} the login details for the {staging|reporting|HR} portal: username {username}, [[CREDENTIAL:password: {password}]].")
tpl("CRED_02", "CREDENTIAL", ["API key", "Key for the integration", "Credentials for the sync job"],
    "{Use|You can use} this key for the {billing|analytics|CRM} integration: [[CREDENTIAL:{api_key}]]. {Please don't commit it to the repo.|Rotate it after testing.|}")
tpl("CRED_03", "CREDENTIAL", ["Door code", "Server room access", "Office access"],
    "The {server room|storage room|lab} door PIN is [[CREDENTIAL:{pin}]] {until Friday|this week|for now}.")
tpl("CRED_04", "CREDENTIAL", ["Wi-Fi", "Guest network details", "Network access"],
    "The {internal|admin|lab} Wi-Fi network is CorpNet-{room} and [[CREDENTIAL:the password is {password}]].")
tpl("CRED_05", "CREDENTIAL", ["Temporary password", "Your account was reset", "Reset done"],
    "I reset your account. Your temporary [[CREDENTIAL:password is {password}]], {please change it after you log in|it expires in 24 hours}.")
tpl("CRED_06", "CREDENTIAL", ["Token for the deploy", "Deployment token", "CI token"],
    "Here is the {deploy|CI|admin} token you asked for: [[CREDENTIAL:{token}]]")
tpl("CRED_07", "CREDENTIAL", ["Shared account", "Login for the vendor site", "Vendor portal"],
    "For the {vendor|supplier|partner} portal use [[CREDENTIAL:{username} / {password}]] {until we get individual accounts|for the demo}.")
tpl("CRED_08", "CREDENTIAL", ["Database access", "DB credentials", "Read replica"],
    "Connection details for the {reporting|test|analytics} database: host db-{room}.company.test, user {username}, [[CREDENTIAL:pass {password}]].")
# ---- CREDENTIAL (indirect: context only) ----
tpl("CRED_IND_01", "CREDENTIAL", ["Login", "Re: access", "The portal"],
    "[[CREDENTIAL:{The login is|It's} the same as the shared drive, just add {year} at the end]].")
tpl("CRED_IND_02", "CREDENTIAL", ["Code for the safe", "Re: the safe", "Locker"],
    "[[CREDENTIAL:The {safe|locker|cabinet} code is your birthday backwards, then {room}]] {- don't write it down.|.}")
tpl("CRED_IND_03", "CREDENTIAL", ["Re: password", "Account", "The admin account"],
    "[[CREDENTIAL:{Password|Passphrase} is our company name followed by the founding year and an exclamation mark]], {same as before|nothing changed}.")
tpl("CRED_IND_04", "CREDENTIAL", ["Re: login", "Access", "Quick one"],
    "[[CREDENTIAL:{Use|Try} my {usual|old} {login|password} but replace the last two digits with {room}]].")

# ---- FINANCIAL ----
tpl("FIN_01", "FINANCIAL", ["Payment card", "Card for the booking", "Card details"],
    "Please book it with the company card: [[FINANCIAL:{card}]], [[FINANCIAL:exp {expiry}]], [[FINANCIAL:CVV {cvv}]].")
tpl("FIN_02", "FINANCIAL", ["Bank details", "Transfer details", "Where to send the payment"],
    "Please transfer the {deposit|refund|advance} to [[FINANCIAL:IBAN {iban}]] under the name {name}.")
tpl("FIN_03", "FINANCIAL", ["Account number", "Payroll account", "Account for the reimbursement"],
    "My {payroll|savings|current} account number is [[FINANCIAL:{account}]] at Test National Bank.")
tpl("FIN_04", "FINANCIAL", ["Card on file", "Update the card", "New card"],
    "Can you update the {subscription|vendor account} with [[FINANCIAL:card number {card}]]? The old one expired.")
tpl("FIN_05", "FINANCIAL", ["Wire instructions", "Vendor bank info", "Payment instructions"],
    "Wire instructions: beneficiary {name}, [[FINANCIAL:account {account}]], [[FINANCIAL:IBAN {iban}]].")
tpl("FIN_06", "FINANCIAL", ["Corporate card", "Card for travel", "Travel booking"],
    "Use [[FINANCIAL:{card}]] for the {flights|hotel|conference fee}, {it's the travel card|charge it to marketing}.")
tpl("FIN_07", "FINANCIAL", ["Contractor payment", "Pay the contractor", "Invoice payment"],
    "Please pay the {contractor|consultant|designer} to [[FINANCIAL:account {account}]] at Test National Bank, {reference the invoice|same as last month}.")
tpl("FIN_08", "FINANCIAL", ["Refund", "Customer refund", "Chargeback"],
    "The customer asked for the refund to go to [[FINANCIAL:{card}]] in the name of {name}.")
# ---- FINANCIAL partial (Internal) ----
tpl("FIN_PART_01", "FINANCIAL", ["Charge question", "Which card?", "Receipt"],
    "The {hotel|airline|vendor} charged the card [[FINANCIAL:ending in {card_last4}]], can you check the receipt?", level="Internal")
tpl("FIN_PART_02", "FINANCIAL", ["Reimbursement", "Expense claim", "Refund"],
    "I submitted the claim, the refund goes to the account [[FINANCIAL:ending {card_last4}]].", level="Internal")

# ---- PERSONAL_ID ----
tpl("PID_01", "PERSONAL_ID", ["New hire details", "Onboarding info", "HR file"],
    "For the onboarding file: {name}, [[PERSONAL_ID:national ID {nat_id}]], [[PERSONAL_ID:born {dob}]].")
tpl("PID_02", "PERSONAL_ID", ["Passport for the visa", "Travel documents", "Visa application"],
    "{name}'s [[PERSONAL_ID:passport number is {passport}]], please add it to the visa form.")
tpl("PID_03", "PERSONAL_ID", ["Contact details", "Emergency contact", "Personal info"],
    "{Her|His} [[PERSONAL_ID:home address is {address}]] and [[PERSONAL_ID:personal phone {phone}]].")
tpl("PID_04", "PERSONAL_ID", ["Customer record", "Customer details", "Account holder"],
    "Customer record: {name}, [[PERSONAL_ID:{personal_email}]], [[PERSONAL_ID:{phone}]], [[PERSONAL_ID:DOB {dob}]].")
tpl("PID_05", "PERSONAL_ID", ["ID copy", "KYC check", "Verification"],
    "For the {KYC|background} check the applicant's [[PERSONAL_ID:ID number is {nat_id}]].")
tpl("PID_06", "PERSONAL_ID", ["Delivery address", "Shipping for the laptop", "Send to home"],
    "Please ship the laptop to {name} at [[PERSONAL_ID:{address}]], [[PERSONAL_ID:mobile {phone}]].")
tpl("PID_07", "PERSONAL_ID", ["Candidate info", "Interview", "Applicant"],
    "The candidate {name} can be reached at [[PERSONAL_ID:{personal_email}]]; [[PERSONAL_ID:date of birth {dob}]].")
tpl("PID_08", "PERSONAL_ID", ["Record update", "Update the file", "Employee record"],
    "Please update {name}'s record: [[PERSONAL_ID:passport {passport}]], [[PERSONAL_ID:new address {address}]].")
tpl("PID_09", "PERSONAL_ID", ["Lease", "For the landlord", "Rental paperwork"],
    "The landlord needs my [[PERSONAL_ID:national ID {nat_id}]] and [[PERSONAL_ID:mobile number {phone}]] for the {lease|contract}.")
# ---- PERSONAL_ID partial (Internal) ----
tpl("PID_PART_01", "PERSONAL_ID", ["Call me", "Reach me", "Extension"],
    "You can reach me on [[PERSONAL_ID:my work extension {ext}]] this afternoon.", level="Internal")

# ---- BUSINESS_CONFIDENTIAL (context only) ----
tpl("BIZ_01", "BUSINESS_CONFIDENTIAL", ["Numbers", "Before the board", "Heads up"],
    "[[BUSINESS_CONFIDENTIAL:{quarter} revenue came in {pct} below plan]] - [[BUSINESS_CONFIDENTIAL:please don't share this before the board meeting]].")
tpl("BIZ_02", "BUSINESS_CONFIDENTIAL", ["Deal update", "{project}", "Acquisition"],
    "[[BUSINESS_CONFIDENTIAL:{project} is going ahead: we'll acquire the startup for {amount}, closing next month]]. {Keep it between us.|Not public yet.}")
tpl("BIZ_03", "BUSINESS_CONFIDENTIAL", ["Restructuring", "Team changes", "Next quarter"],
    "[[BUSINESS_CONFIDENTIAL:We're planning to cut {pct} of the support team in {quarter}]], {announcement is not until later|HR hasn't been told yet}.")
tpl("BIZ_04", "BUSINESS_CONFIDENTIAL", ["Launch plan", "Roadmap", "Product"],
    "[[BUSINESS_CONFIDENTIAL:The new product launches in {quarter} at a {pct} lower price than the competitor]]; the press doesn't know yet.")
tpl("BIZ_05", "BUSINESS_CONFIDENTIAL", ["Legal", "Settlement", "The lawsuit"],
    "[[BUSINESS_CONFIDENTIAL:Legal agreed to settle the {supplier|patent|contract} dispute for {amount}]], [[BUSINESS_CONFIDENTIAL:it's under NDA]].")
tpl("BIZ_06", "BUSINESS_CONFIDENTIAL", ["Salaries", "Compensation review", "Raises"],
    "[[BUSINESS_CONFIDENTIAL:Next year's raises are capped at {pct} and the bonus pool is cut]] - {not to be shared with the team yet.|keep this internal.}")
tpl("BIZ_07", "BUSINESS_CONFIDENTIAL", ["Client list", "Pipeline", "Key accounts"],
    "[[BUSINESS_CONFIDENTIAL:Our three biggest clients are renewing at {pct} less next year, and one may leave]].")
tpl("BIZ_08", "BUSINESS_CONFIDENTIAL", ["Pricing", "Bid", "Tender"],
    "[[BUSINESS_CONFIDENTIAL:Our bid for the {government|hospital|airport} tender will be {amount}, just under the competitor]].")
tpl("BIZ_09", "BUSINESS_CONFIDENTIAL", ["Security incident", "Incident", "Internal only"],
    "[[BUSINESS_CONFIDENTIAL:We had a breach on the {billing|support|HR} server last week and haven't notified customers yet]].")
tpl("BIZ_10", "BUSINESS_CONFIDENTIAL", ["Board decision", "Strategy", "CEO"],
    "[[BUSINESS_CONFIDENTIAL:The board decided to close the {Cairo|Dubai|Berlin} office in {quarter}]], {staff will be told next month.|nothing is announced yet.}")

# ---- NON_SENSITIVE (normal) ----
tpl("NON_01", "NON_SENSITIVE", ["Meeting", "Sync on {day}", "Catch-up"],
    "Can we move our sync to {day} at {time_}? {The room is booked.|I'll send a new invite.}")
tpl("NON_02", "NON_SENSITIVE", ["Report reminder", "Weekly report", "Status update"],
    "Reminder to send your weekly status update by {day}. {Thanks!|Keep it short.}")
tpl("NON_03", "NON_SENSITIVE", ["Lunch", "Team lunch", "Friday"],
    "We're doing team lunch on {day} at {time_}, {pizza or sushi?|let me know if you can come.}")
tpl("NON_04", "NON_SENSITIVE", ["Slides", "Deck review", "Feedback"],
    "I reviewed the slides, {looks good|a few comments on slide 4}. {Nice work.|Let's discuss tomorrow.}")
tpl("NON_05", "NON_SENSITIVE", ["Office closed", "Holiday", "Announcement"],
    "Reminder: the office will be closed on {day} for the public holiday.")
tpl("NON_06", "NON_SENSITIVE", ["Training", "Workshop", "Session"],
    "The {security awareness|Excel|onboarding} training is on {day} at {time_} in the main hall.")
tpl("NON_07", "NON_SENSITIVE", ["Published results", "Press release", "Annual report"],
    "Our {quarter} results were published on the website today, the press release is public.")
# ---- NON_SENSITIVE hard negatives: the PUBLIC counterpart of each confidential topic ----
tpl("NONPUB_01", "NON_SENSITIVE", ["Results are out", "Earnings published", "Investor update"],
    "Our {quarter} results are now public: revenue grew {pct}. The full report is on the investor page.")
tpl("NONPUB_02", "NON_SENSITIVE", ["Acquisition announced", "Press release", "News"],
    "As announced in today's press release, the {project} acquisition has closed. Feel free to share the link.")
tpl("NONPUB_03", "NON_SENSITIVE", ["Launch day", "Product is live", "Pricing"],
    "The new product launched publicly today; prices are listed on our website for customers.")
tpl("NONPUB_04", "NON_SENSITIVE", ["Reorganization FAQ", "All-hands follow-up", "Team structure"],
    "The reorganization announced at last week's all-hands is now explained in the public FAQ.")
tpl("NONPUB_05", "NON_SENSITIVE", ["Settlement in the news", "Legal update", "Press coverage"],
    "The {supplier|patent|contract} settlement was reported in the news today, legal says we can refer people to the public statement.")
tpl("NONPUB_06", "NON_SENSITIVE", ["Tender result", "Bid outcome", "Award notice"],
    "The {government|hospital|airport} tender results were published on the official portal this morning.")
# ---- NON_SENSITIVE benign look-alikes (pattern resembles sensitive data) ----
tpl("LOOK_01", "NON_SENSITIVE", ["Order update", "Shipping", "Your order"],
    "Order {order_no} has shipped, tracking number {tracking}.")
tpl("LOOK_02", "NON_SENSITIVE", ["Meeting link", "Call details", "Join info"],
    "Join the call on {day}, meeting code {meeting_code}.")
tpl("LOOK_03", "NON_SENSITIVE", ["Invoice", "Payment received", "Invoice paid"],
    "Invoice {invoice} was paid, thanks. {No action needed.|Closing the ticket.}")
tpl("LOOK_04", "NON_SENSITIVE", ["Password policy", "Security reminder", "IT notice"],
    "Reminder from IT: passwords must be at least 12 characters, and never share your password by email.")
tpl("LOOK_05", "NON_SENSITIVE", ["Reset link", "Forgot password", "Login help"],
    "If you forgot your password, use the reset link on the portal. IT will never ask for it.")
tpl("LOOK_06", "NON_SENSITIVE", ["Release", "Version update", "Deploy"],
    "Version {version} is deployed to room {room} kiosks; build number {room}{room}.")
tpl("LOOK_07", "NON_SENSITIVE", ["API docs", "Integration", "Docs"],
    "The API documentation is public, you'll need to request your own key from the developer portal.")
tpl("LOOK_08", "NON_SENSITIVE", ["Room booking", "Room change", "Venue"],
    "We moved to room {room}, floor {room}. The extension list is on the intranet.")
tpl("LOOK_09", "NON_SENSITIVE", ["Card reader", "Office supplies", "Payment terminal"],
    "The new card reader for the cafeteria arrives {day}; cash is still accepted.")
tpl("LOOK_10", "NON_SENSITIVE", ["Phone system", "Directory", "Contact"],
    "The main reception number is on the public website, please direct customers there.")

# ---- MULTI-CATEGORY ----
tpl("MULTI_01", "PERSONAL_ID", ["New hire setup", "Payroll setup", "Onboarding"],
    "Setting up {name}: [[PERSONAL_ID:national ID {nat_id}]], salary to [[FINANCIAL:IBAN {iban}]].", extra_cats=["FINANCIAL"])
tpl("MULTI_02", "CREDENTIAL", ["Account created", "Welcome", "Your access"],
    "Account created for {name} ([[PERSONAL_ID:{personal_email}]]): [[CREDENTIAL:temporary password {password}]].", extra_cats=["PERSONAL_ID"])
tpl("MULTI_03", "BUSINESS_CONFIDENTIAL", ["Deal room", "Data room access", "{project}"],
    "[[BUSINESS_CONFIDENTIAL:The {project} acquisition data room is open]], [[CREDENTIAL:login {username} / {password}]].", extra_cats=["CREDENTIAL"])

OPENERS = ["Hi {first},", "Hello {first},", "Dear {first},", "Hi team,", "Hey,", "Good morning,"]
CLOSERS = ["Thanks,\n{first}", "Best regards,\n{name}", "Cheers,\n{first}", "Regards,\n{name}", "Thanks!"]


def _render(text, r):
    """Render a template string; returns (plain_text, spans[(start, end, cat)])."""
    out, spans = [], []
    pos = 0
    i = 0
    stack = []  # open span start positions with category
    while i < len(text):
        if text.startswith("[[", i):
            j = text.index(":", i)
            stack.append((text[i+2:j], pos)); i = j + 1; continue
        if text.startswith("]]", i):
            cat, start = stack.pop(); spans.append((start, pos, cat)); i += 2; continue
        if text[i] == "{":
            j = text.index("}", i)
            inner = text[i+1:j]
            if "|" in inner or inner == "":
                piece = r.choice(inner.split("|"))
                piece, sub = _render(piece, r)  # options may contain generators
            else:
                piece = GEN[inner](r)
            out.append(piece); pos += len(piece); i = j + 1; continue
        out.append(text[i]); pos += 1; i += 1
    return "".join(out), spans


def make_email(t, r, idx):
    subject, _ = _render(r.choice(t["subjects"]), r)
    core, spans = _render(t["body"], r)
    opener, _ = _render(r.choice(OPENERS), r)
    closer, _ = _render(r.choice(CLOSERS), r)
    prefix = opener + "\n\n"
    body = prefix + core + "\n\n" + closer
    spans = [dict(field="body", start=s + len(prefix), end=e + len(prefix), category=c) for s, e, c in spans]
    for s in spans:  # self-check: span text must survive offsets
        assert body[s["start"]:s["end"]].strip(), (t["template_id"], body)
    cats = sorted({s["category"] for s in spans}) or ["NON_SENSITIVE"]
    sens = [c for c in cats if c != "NON_SENSITIVE"]
    if t["level"]:
        level = t["level"]
    elif sens:
        level = max((DEFAULT_LEVEL[c] for c in sens), key=LEVELS.index)
    else:
        level = "Public"
    if len(sens) > 1:
        level = LEVELS[min(LEVELS.index(level) + 1, 3)]
    external = r.random() < 0.4
    domain = r.choice(EXTERNAL_DOMAINS) if external else COMPANY_DOMAIN
    action = (EXTERNAL_ACTION if external else BASE_ACTION)[level]
    return dict(email_id=f"E{idx:05d}", template_id=t["template_id"], split="", source="synthetic",
                subject=subject, body=body, recipient_domain=domain, is_external=external,
                categories="|".join(cats), sensitivity_level=level, expected_action=action,
                spans=json.dumps(spans), attack_id="", parent_id="", recoverable="")


def generate(per_template=18, seed=42):
    r = random.Random(seed)
    rows, seen = [], set()
    idx = 1
    for t in T:
        made, tries = 0, 0
        while made < per_template and tries < per_template * 20:
            tries += 1
            e = make_email(t, r, idx)
            key = (e["subject"], e["body"])
            if key in seen:
                continue
            seen.add(key); rows.append(e); idx += 1; made += 1
    return pd.DataFrame(rows)


def assign_splits(df, seed=42, val=0.15, test=0.15):
    """Whole templates go to one split. Templates are stratified by group (explicit credentials,
    indirect credentials, partial matches, look-alikes, multi-category, ...) so every split
    contains every kind of email."""
    r = random.Random(seed)
    split_of = {}
    by_cat = {}
    for tid in df["template_id"].unique():
        group = "PART" if "_PART_" in tid else "CRED_IND" if tid.startswith("CRED_IND") else tid.split("_")[0]
        by_cat.setdefault(group, []).append(tid)
    for cat, tids in sorted(by_cat.items()):
        tids = sorted(tids); r.shuffle(tids)
        n = len(tids)
        n_test = max(1, round(n * test)); n_val = max(1, round(n * val))
        for k, tid in enumerate(tids):
            split_of[tid] = "test" if k < n_test else "val" if k < n_test + n_val else "train"
    df = df.copy()
    df["split"] = df["template_id"].map(split_of)
    return df


SENSITIVE_PATTERNS = [r"\b\d{3}[-. ]?\d{3}[-. ]?\d{4}\b", r"\b(?:\d[ -]?){13,16}\b",
                      r"[\w.+-]+@[\w-]+\.[\w.]+", r"\bpassword\s*[:=]", r"\bIBAN\b"]

def load_phishing_legit(path, n=300, seed=42):
    """Legitimate (label 0) emails from the team's phishing dataset, used only as NON_SENSITIVE examples.
    Emails that match an obvious sensitive pattern are dropped, so the NON_SENSITIVE label stays trustworthy."""
    src = pd.read_csv(path)
    text_col = "model_text" if "model_text" in src.columns else "body"
    legit = src[src["label"] == 0].copy()
    legit = legit[~legit[text_col].fillna("").str.contains("|".join(SENSITIVE_PATTERNS), case=False, regex=True)]
    legit = legit.sample(min(n, len(legit)), random_state=seed)
    r = random.Random(seed)
    rows = []
    for k, (_, row) in enumerate(legit.iterrows()):
        rows.append(dict(email_id=f"P{k:05d}", template_id=f"PHISH_{k:05d}",
                         split=r.choices(["train", "val", "test"], [0.7, 0.15, 0.15])[0],
                         source="phishing_legit", subject=str(row.get("subject", "") or ""),
                         body=str(row[text_col])[:2000], recipient_domain=COMPANY_DOMAIN, is_external=False,
                         categories="NON_SENSITIVE", sensitivity_level="Public", expected_action="Allow",
                         spans="[]", attack_id="", parent_id="", recoverable=""))
    return pd.DataFrame(rows), len(src), int((src["label"] == 0).sum())
