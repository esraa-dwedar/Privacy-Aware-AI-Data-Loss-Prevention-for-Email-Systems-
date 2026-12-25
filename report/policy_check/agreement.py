"""Fill the your_action column of sheet.csv (Allow, Allow (logged), Warn, Mask or Block) WITHOUT looking
at the policy table, then run:  python report/policy_check/agreement.py"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sheet = pd.read_csv(HERE / "sheet.csv", keep_default_na=False)
data = pd.read_csv(HERE.parents[1] / "data/v2/dlp_v2.csv", keep_default_na=False)
m = sheet[sheet.your_action.str.strip() != ""].merge(data[["email_id", "expected_action"]], on="email_id")
if m.empty:
    raise SystemExit("no labels yet")
same = m.your_action.str.strip().str.lower() == m.expected_action.str.lower()
print(f"labelled {len(m)}, agree with the policy table {same.sum()} ({same.mean():.0%})")
print(m[~same][["email_id", "your_action", "expected_action"]].to_string(index=False))
