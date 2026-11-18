"""One-off: keep only hire_id and gender from the protected file, for the pay-gap check."""
import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
f = glob.glob(str(ROOT / "phase-1" / "csv" / "unlock_CX-15*"))[0]
p = pd.read_csv(f)
p = (p[p.record_type == "salary_hire"][["person_ref", "gender"]]
     .drop_duplicates("person_ref").rename(columns={"person_ref": "hire_id"}))
p.to_csv(Path(__file__).parent / "pay_groups.csv", index=False)
print(len(p), p.gender.value_counts().to_dict())