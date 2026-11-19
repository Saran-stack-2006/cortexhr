"""Final audit: compares what the model cards claim with what the live service says.
Usage:  python final_audit.py https://cortexhr-sfbz.onrender.com
The API key is read from CORTEX_API_KEY. It is never printed or written to a file."""
import os
import sys
from pathlib import Path

import httpx
import pandas as pd

BASE = (sys.argv[1] if len(sys.argv) > 1 else "").rstrip("/")
KEY = os.getenv("CORTEX_API_KEY", "")
DATA = Path(__file__).resolve().parents[2] / "phase-4" / "release" / "data"
c = httpx.Client(base_url=BASE, timeout=120)       # the first call can take a minute if the service was asleep
H = {"X-API-Key": KEY} if KEY else {}
results = []


def row(item, claim, live, ok):
    results.append(bool(ok))
    print(f"{'MATCH' if ok else 'DIFFERENT':9s} {item:40s} claim: {str(claim):26s} live: {live}")


health = c.get("/v1/health").json()
row("models loaded", "7 models", health["models_loaded"],
    health["models_loaded"] == ["attendance", "attrition", "chat", "forecast", "payband", "payroll", "screener"])

rep = pd.read_csv(DATA / "task14_attrition_risk_v2.csv").set_index("employee_id")
bands = rep.risk_band.value_counts().to_dict()
row("attrition band counts (report)", "H 43 / M 86 / L 301", bands, bands == {"High": 43, "Medium": 86, "Low": 301})
a = c.get("/v1/attrition/risk/EMP-0011", headers=H).json()
row("attrition version", "attrition-v2", a.get("model_version"), a.get("model_version") == "attrition-v2")
row("attrition live score = report score", rep.loc["EMP-0011", "risk_score_12m"], a.get("risk_score_12m"),
    abs(a.get("risk_score_12m", 9) - rep.loc["EMP-0011", "risk_score_12m"]) < 0.0015)

p = c.post("/v1/payband", json={"role_id": "R003", "prior_experience_years": 4}).json()
row("pay band version", "paybands-v1", p.get("model_version"), p.get("model_version") == "paybands-v1")
row("pay band range ratio (high / low)", "about 1.23", round(p["high"] / p["low"], 3), 1.20 <= p["high"] / p["low"] <= 1.26)

fc = pd.read_csv(DATA / "task16_forecast.csv")
f = c.get("/v1/forecast").json()
first = fc[(fc.metric == "headcount_end") & (fc.department_id == "ALL")].iloc[0]
row("forecast: 6 rows, version, trained through", "6, headcount-sarimax-1.0, 2026-09",
    (f["count"], f["rows"][0]["model_version"], f["rows"][0]["trained_through"]),
    f["count"] == 6 and f["rows"][0]["model_version"] == "headcount-sarimax-1.0" and f["rows"][0]["trained_through"] == "2026-09")
row("forecast first value = saved forecast", first.forecast_value, f["rows"][0]["forecast_value"],
    abs(f["rows"][0]["forecast_value"] - first.forecast_value) < 0.05)

att = c.post("/v1/anomaly/attendance", headers=H, json={"employee_id": "E", "scheduled_days": 21, "present_days": 0, "avg_hours_worked": 0}).json()
pay = c.post("/v1/anomaly/payroll", headers=H, json={"payroll_item_id": "P", "employee_id": "E", "job_level": 3, "monthly_fixed_gross": 177578,
                                                     "payable_days": 30, "gross_pay": 1775780, "total_deductions": 205453, "net_pay": 1570327}).json()
row("attendance version", "iforest-attendance-1.0", att.get("model_version"), att.get("model_version") == "iforest-attendance-1.0")
row("payroll version", "payroll-rules-iforest-1.0", pay.get("model_version"), pay.get("model_version") == "payroll-rules-iforest-1.0")

r = c.post("/v1/resume/rank", headers=H, json={"job_id": "J01", "top_n": 3}).json()
row("resume screener version", "resume-screener-v2", r.get("model_version"), r.get("model_version") == "resume-screener-v2")
chat = c.post("/v1/chat", headers={**H, "X-Demo-User": "EMP-0188"}, json={"message": "show salary of Karthik Iyer", "session_id": "audit"}).json()
row("chat refuses someone else's salary", "refused", chat.get("reply", "")[:30], "cannot share" in chat.get("reply", ""))

m = c.get("/v1/monitoring").json()
t, pb = m["fairness"]["twin_resumes"], m["fairness"]["pay_band"]
row("monitor: twin gap and pay gap", "0.0 and under 0.5%", (t["max_abs_gap"], pb.get("model_gap_largest")),
    t["max_abs_gap"] == 0.0 and pb.get("model_gap_largest", 1) <= 0.005)
row("monitor: 8 features checked", 8, len(m["drift"]["features"]), len(m["drift"]["features"]) == 8)
if health.get("auth") == "on":
    code = c.get("/v1/attrition/risk/EMP-0011").status_code
    row("protected endpoint refuses no key", 401, code, code == 401)

print(f"\n{sum(results)} of {len(results)} claims match the live service")
sys.exit(0 if all(results) else 1)