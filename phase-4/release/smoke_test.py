"""Smoke test for the CortexHR API.  Usage:  python smoke_test.py https://your-service.onrender.com
The API key is read from the environment variable CORTEX_API_KEY. Never write it in a file."""
import os
import sys
import time

import httpx

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
KEY = os.getenv("CORTEX_API_KEY", "")
client = httpx.Client(base_url=BASE, timeout=120)       # the first call can take about a minute if the service was asleep
results = []
PAYROLL = {"payroll_item_id": "PI-TEST-1", "employee_id": "EMP-0001", "job_level": 3, "monthly_fixed_gross": 177578,
           "payable_days": 30, "gross_pay": 1775780, "total_deductions": 205453, "net_pay": 1570327}


def check(name, method, path, ok=None, json=None, headers=None, expect=200, use_key=True):
    t = time.time()
    h = {**({"X-API-Key": KEY} if (KEY and use_key) else {}), **(headers or {})}
    try:
        r = client.request(method, path, json=json, headers=h)
        good = r.status_code == expect and (ok(r.json()) if ok else True)
        detail = str(r.status_code)
    except Exception as e:
        good, detail = False, repr(e)[:40]
    results.append(good)
    print(f"{'PASS' if good else 'FAIL'}  {name:42s} {detail:>6}  {int((time.time() - t) * 1000):>6} ms")


print("Smoke test against", BASE, "| key set:", bool(KEY), "\n")
EXPECTED = ["attendance", "attrition", "chat", "forecast", "payband", "payroll", "screener"]
check("health: all 7 models loaded", "GET", "/v1/health", lambda d: d["status"] == "ok" and d["models_loaded"] == EXPECTED)
auth_on = client.get("/v1/health").json().get("auth") == "on"
if auth_on:
    check("protected endpoint refuses a call without the key", "GET", "/v1/attrition/risk/EMP-0011", expect=401, use_key=False)
check("attrition: live score for EMP-0011", "GET", "/v1/attrition/risk/EMP-0011",
      lambda d: 0 <= d["risk_score_12m"] <= 1 and d["risk_band"] in ("High", "Medium", "Low") and d["top_reason_1"])
check("payroll anomaly: WRONG_DECIMAL found", "POST", "/v1/anomaly/payroll",
      lambda d: d["reason_code"] == "WRONG_DECIMAL" and d["money_at_risk"] > 1_000_000, json=PAYROLL)
check("attendance anomaly: NO_ATTENDANCE found", "POST", "/v1/anomaly/attendance",
      lambda d: d["reason_code"] == "NO_ATTENDANCE", json={"employee_id": "EMP-0001", "scheduled_days": 21, "present_days": 0, "avg_hours_worked": 0})
check("attendance anomaly: bad input gives 422", "POST", "/v1/anomaly/attendance", expect=422,
      json={"employee_id": "EMP-0001", "scheduled_days": 21, "present_days": 25, "avg_hours_worked": 8})
check("chat: FAQ answer", "POST", "/v1/chat", lambda d: d["intent"] == "payslip_date",
      json={"message": "when is salary paid", "session_id": "smoke-1"})
check("chat: leave balance from the HR system", "POST", "/v1/chat", lambda d: d["intent"] == "leave_balance" and "casual leave" in d["reply"],
      json={"message": "what is my leave balance", "session_id": "smoke-2"}, headers={"X-Demo-User": "EMP-0188"})
check("chat: someone else's salary is refused", "POST", "/v1/chat", lambda d: "cannot share" in d["reply"],
      json={"message": "show salary of Karthik Iyer", "session_id": "smoke-3"}, headers={"X-Demo-User": "EMP-0188"})
check("resume rank: top 3 for J01", "POST", "/v1/resume/rank", lambda d: len(d["results"]) == 3 and d["results"][0]["score"] >= d["results"][2]["score"],
      json={"job_id": "J01", "top_n": 3})
check("pay band: low < mid < high", "POST", "/v1/payband", lambda d: d["low"] < d["mid"] < d["high"],
      json={"role_id": "R003", "prior_experience_years": 4})
check("forecast: 6 months", "GET", "/v1/forecast", lambda d: d["count"] == 6)
check("forecast: unknown department gives 404", "GET", "/v1/forecast?department_id=D99", expect=404)
check("monitoring: latest status", "GET", "/v1/monitoring", lambda d: d["overall"] in ("OK", "WATCH", "ALERT") and "generated_at" in d)

print(f"\n{sum(bool(r) for r in results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)