"""Diagnostic for the drift ALERT. Run from the repo root:  python phase-4/monitoring/investigate_drift.py"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from monitor import FEATURES, psi  # noqa: E402

CSV = ROOT / "phase-1" / "csv"
ref = pd.read_csv(CSV / "attrition_dataset.csv")
ref = ref[~ref.duplicated(subset=[c for c in ref.columns if c != "row_id"])]
cur = pd.read_csv(CSV / "attrition_scoring_2026.csv")
real = ref[ref.source == "master_employee_snapshot"]
ext = ref[ref.source == "historical_extension"]
f = "months_since_last_raise"
pd.set_option("display.width", 200)

print("1. months_since_last_raise: how the values are spread")
rows = []
for name, d in [("reference, all rows", ref), ("reference, real snapshot only", real),
                ("reference, extension rows only", ext), ("current (2026)", cur)]:
    s = d[f].dropna()
    rows.append({"group": name, "rows": len(d), "mean": round(s.mean(), 1), "median": s.median(),
                 "p10": s.quantile(.1), "p90": s.quantile(.9),
                 "share >= 12": round((s >= 12).mean(), 2), "share >= 18": round((s >= 18).mean(), 2)})
print(pd.DataFrame(rows).to_string(index=False))

print("\n2. PSI against three references")
print(pd.DataFrame({"feature": FEATURES,
                    "all reference rows": [round(psi(ref[x], cur[x]), 3) for x in FEATURES],
                    "real snapshot only": [round(psi(real[x], cur[x]), 3) for x in FEATURES],
                    "extension only": [round(psi(ext[x], cur[x]), 3) for x in FEATURES]}).to_string(index=False))

both = real.merge(cur, on="employee_id", suffixes=("_2025", "_2026"))
d = both[f + "_2026"] - both[f + "_2025"]
dr = both["raises_received_2026"] - both["raises_received_2025"]
print(f"\n3. The same {len(both)} employees, one year apart")
print("change in months since last raise: median", d.median(),
      "| about +12 (no raise all year):", int(d.between(11, 13).sum()), "| went down (a raise):", int((d < 0).sum()))
print("raises_received went up:", int((dr >= 1).sum()), "| same:", int((dr == 0).sum()), "| went down:", int((dr < 0).sum()))
print("months fell but no raise recorded:", int(((dr == 0) & (d < 0)).sum()),
      "| raise recorded but months did not fall:", int(((dr >= 1) & (d >= 0)).sum()))

rep = pd.read_csv(ROOT / "phase-4" / "release" / "data" / "task14_attrition_risk_v2.csv")
print("\n4. Average risk score of the 2026 employees:", round(rep.risk_score_12m.mean(), 3),
      "| leaver rate the model was trained on: 0.146")