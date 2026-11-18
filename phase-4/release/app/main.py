"""CortexHR unified API (v1). Run from the release folder:  uvicorn app.main:app   then open /docs
Secrets: the API key comes from the environment variable CORTEX_API_KEY and is never written in a file."""
import json
import hmac
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, model_validator

import features  # noqa: F401  (the saved attrition model refers to features.Cleaner)
from models.chat_dialog import handle as chat_handle
from models.reasons import attendance_reason, payroll_features, payroll_reason
from resume_screener import Screener

log = logging.getLogger("cortexhr")
ROOT = Path(__file__).resolve().parent.parent
MODELS, DATA = ROOT / "models", ROOT / "data"
VERSION = "1.0.0"
MAX_BATCH = 500
STATE = {}
MODEL_KEYS = {"attendance", "payroll", "chat", "attrition", "payband", "screener", "forecast"}


@asynccontextmanager
async def lifespan(app):
    t0 = time.time()
    if os.getenv("CORTEX_ENV") == "production" and not os.getenv("CORTEX_API_KEY"):
        raise RuntimeError("CORTEX_API_KEY must be set in production")
    for name in ["attendance", "payroll", "chat", "attrition"]:
        STATE[name] = joblib.load(MODELS / f"{name}_v{'2' if name == 'attrition' else '1'}.joblib")
    STATE["payband"] = joblib.load(MODELS / "paybands_v1.joblib")

    sc = pd.read_csv(DATA / "attrition_scoring_2026.csv").set_index("employee_id", drop=False).rename_axis(None)
    rep = pd.read_csv(DATA / "task14_attrition_risk_v2.csv").set_index("employee_id")
    STATE["scoring"], STATE["report"] = sc, rep
    STATE["cut"] = {b: float(rep.loc[rep.risk_band == b, "risk_score_12m"].min()) for b in ["High", "Medium"]}

    sal = pd.read_csv(DATA / "salary_training.csv")
    last = sal.sort_values("hire_date").groupby("role_id").tail(1).set_index("role_id")
    STATE["roles"] = last[["department_id", "job_level", "band_mid_2026"]].to_dict("index")

    STATE["screener"] = Screener(pd.read_csv(DATA / "resumes.csv"), pd.read_csv(DATA / "job_descriptions.csv"), version=2)
    STATE["forecast"] = pd.read_csv(DATA / "task16_forecast.csv")
    if not os.getenv("MOCK_URL"):
        import mock_service.mock_server  # noqa: F401  (loads the mock HR data once)
    log.warning("all models loaded in %.1f seconds", time.time() - t0)
    yield
    STATE.clear()


app = FastAPI(title="CortexHR API", version=VERSION, lifespan=lifespan)


def require_key(x_api_key: str | None = Header(None)):
    expected = os.getenv("CORTEX_API_KEY", "")
    if expected and not hmac.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong X-API-Key header")


KEY = [Depends(require_key)]


# ---------- schemas ----------
class AttendanceIn(BaseModel):
    employee_id: str = Field(min_length=1)
    scheduled_days: int = Field(ge=1, le=31)
    present_days: int = Field(ge=0, le=31)
    wfh_days: int = Field(default=0, ge=0, le=31)
    half_days_unpaid: int = Field(default=0, ge=0, le=31)
    paid_leave_days: int = Field(default=0, ge=0, le=31)
    unpaid_absence_days: int = Field(default=0, ge=0, le=31)
    longest_unpaid_streak_days: int = Field(default=0, ge=0, le=31)
    late_arrivals: int = Field(default=0, ge=0, le=31)
    avg_hours_worked: float = Field(ge=0, le=24)
    overtime_hours: float = Field(default=0, ge=0, le=300)

    @model_validator(mode="after")
    def present_not_above_scheduled(self):
        if self.present_days > self.scheduled_days:
            raise ValueError("present_days cannot be more than scheduled_days")
        return self


class PayrollIn(BaseModel):
    payroll_item_id: str = Field(min_length=1)
    employee_id: str = Field(min_length=1)
    job_level: int = Field(ge=1, le=10)
    monthly_fixed_gross: float = Field(gt=0)
    payable_days: float = Field(ge=0, le=31)
    overtime_hours_paid: float = Field(default=0, ge=0, le=300)
    overtime_pay: float = Field(default=0, ge=0)
    variable_pay: float = Field(default=0, ge=0)
    gross_pay: float = Field(ge=0)
    pf_employee: float = Field(default=0, ge=0)
    tds: float = Field(default=0, ge=0)
    total_deductions: float = Field(ge=0)
    net_pay: float
    role_median_fixed: float | None = Field(default=None, gt=0)
    own_median_fixed: float | None = Field(default=None, gt=0)
    own_median_pf: float = Field(default=0, ge=0)
    own_median_tds: float = Field(default=0, ge=0)
    typical_gross: float | None = Field(default=None, gt=0)
    already_paid_this_month: bool = False


class AnomalyOut(BaseModel):
    anomaly_score: float
    flagged: bool
    reason_code: str
    reason_text: str
    money_at_risk: float | None = None
    model_version: str


class AttendanceBatchIn(BaseModel):
    rows: list[AttendanceIn] = Field(min_length=1, max_length=MAX_BATCH)


class PayrollBatchIn(BaseModel):
    rows: list[PayrollIn] = Field(min_length=1, max_length=MAX_BATCH)


class BatchOut(BaseModel):
    count: int
    results: list[AnomalyOut]


class RiskOut(BaseModel):
    employee_id: str
    risk_score_12m: float = Field(ge=0, le=1)
    risk_band: str
    top_reason_1: str
    top_reason_2: str
    top_reason_3: str
    model_version: str
    note: str = "Needs human review. A support signal for HR, never a decision."


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str = Field(min_length=1)


class ChatOut(BaseModel):
    intent: str
    reply: str
    slots: dict = {}


class PayBandIn(BaseModel):
    role_id: str = Field(min_length=2)
    prior_experience_years: float = Field(ge=0, le=45)


class PayBandOut(BaseModel):
    role_id: str
    job_level: int
    low: float
    mid: float
    high: float
    currency: str = "INR per year"
    model_version: str
    note: str


class RankIn(BaseModel):
    job_id: str = Field(min_length=2)
    top_n: int = Field(default=10, ge=1, le=50)


class RankedCandidate(BaseModel):
    resume_id: str
    score: float
    matched_skills: list[str]
    missing_skills: list[str]
    years_found: float | None = None


class RankOut(BaseModel):
    job_id: str
    job_title: str
    model_version: str
    results: list[RankedCandidate]
    note: str


class ForecastRow(BaseModel):
    forecast_id: str
    metric: str
    department_id: str
    forecast_month: str
    forecast_value: float
    lower_80: float
    upper_80: float
    method: str
    trained_through: str
    model_version: str


class ForecastOut(BaseModel):
    count: int
    rows: list[ForecastRow]


# ---------- anomaly helpers ----------
def _score(bundle, frame):
    X = frame[bundle["features"]].replace([np.inf, -np.inf], np.nan).fillna(0)
    raw = -bundle["model"].score_samples(X)
    s = np.clip((raw - bundle["score_min"]) / (bundle["score_max"] - bundle["score_min"]), 0, 1)
    return s, bundle["model"].predict(X) == -1


def _score_attendance(rows):
    b = STATE["attendance"]
    dicts = [r.model_dump() for r in rows]
    df = pd.DataFrame(dicts)
    sched = df["scheduled_days"].clip(lower=1)
    df["attendance_rate"] = df["present_days"] / sched
    df["absence_share"] = df["unpaid_absence_days"] / sched
    df["present_share"] = df["present_days"] / sched
    scores, flags = _score(b, df)
    out = []
    for d, s, fl in zip(dicts, scores, flags):
        flagged, code, text = attendance_reason(d, bool(fl))
        out.append(AnomalyOut(anomaly_score=round(float(s), 3), flagged=flagged, reason_code=code,
                              reason_text=text, money_at_risk=None, model_version=b["version"]))
    return out


def _score_payroll(rows):
    b = STATE["payroll"]
    dicts = [r.model_dump() for r in rows]
    scores, flags = _score(b, pd.DataFrame([payroll_features(d) for d in dicts]))
    out = []
    for d, s, fl in zip(dicts, scores, flags):
        flagged, code, text, money = payroll_reason(d, bool(fl))
        out.append(AnomalyOut(anomaly_score=round(float(s), 3), flagged=flagged, reason_code=code,
                              reason_text=text, money_at_risk=round(float(money), 2), model_version=b["version"]))
    return out


# ---------- endpoints ----------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/v1/health")
def health():
    return {"status": "ok", "service": "cortexhr", "version": VERSION,
            "models_loaded": sorted(k for k in STATE if k in MODEL_KEYS),
            "auth": "on" if os.getenv("CORTEX_API_KEY") else "off"}


@app.post("/v1/anomaly/attendance", response_model=AnomalyOut, dependencies=KEY)
def anomaly_attendance(row: AttendanceIn):
    return _score_attendance([row])[0]


@app.post("/v1/anomaly/payroll", response_model=AnomalyOut, dependencies=KEY)
def anomaly_payroll(row: PayrollIn):
    return _score_payroll([row])[0]


@app.post("/v1/anomaly/attendance/batch", response_model=BatchOut, dependencies=KEY)
def anomaly_attendance_batch(body: AttendanceBatchIn):
    res = _score_attendance(body.rows)
    return BatchOut(count=len(res), results=res)


@app.post("/v1/anomaly/payroll/batch", response_model=BatchOut, dependencies=KEY)
def anomaly_payroll_batch(body: PayrollBatchIn):
    res = _score_payroll(body.rows)
    return BatchOut(count=len(res), results=res)


@app.get("/v1/attrition/risk/{employee_id}", response_model=RiskOut, dependencies=KEY)
def attrition_risk(employee_id: str):
    sc, rep, cut = STATE["scoring"], STATE["report"], STATE["cut"]
    emp = employee_id.strip().upper()
    if emp not in sc.index:
        raise HTTPException(404, "No such active employee. Try an id like EMP-0011")
    p = round(float(STATE["attrition"]["model"].predict_proba(sc.loc[[emp]])[0, 1]), 3)
    band = "High" if p >= cut["High"] else "Medium" if p >= cut["Medium"] else "Low"
    r = rep.loc[emp]
    return RiskOut(employee_id=emp, risk_score_12m=p, risk_band=band, top_reason_1=r.top_reason_1,
                   top_reason_2=r.top_reason_2, top_reason_3=r.top_reason_3,
                   model_version=STATE["attrition"]["version"])


@app.post("/v1/chat", response_model=ChatOut, dependencies=KEY)
def chat(msg: ChatIn, x_demo_user: str | None = Header(None)):
    # the HR user comes from the header; a role typed in the message changes nothing
    return chat_handle(STATE["chat"], msg.message, msg.session_id, x_demo_user)


@app.post("/v1/resume/rank", response_model=RankOut, dependencies=KEY)
def resume_rank(body: RankIn):
    jid = body.job_id.strip().upper()
    s = STATE["screener"]
    if jid not in s.jobs.index:
        raise HTTPException(404, "Unknown job_id. Try J01 to J10")
    pairs = pd.DataFrame({"resume_id": list(s.res.index), "job_id": jid})
    top = s.score_pairs(pairs).sort_values("score", ascending=False, kind="stable").head(body.top_n)
    req = s.req[jid]
    out = []
    for r in top.itertuples():
        found, y = s.found[r.resume_id], s.years[r.resume_id]
        out.append(RankedCandidate(resume_id=r.resume_id, score=round(float(r.score), 4),
                                   matched_skills=sorted(found & set(req)),
                                   missing_skills=[x for x in req if x not in found],
                                   years_found=None if pd.isna(y) else round(float(y), 1)))
    return RankOut(job_id=jid, job_title=str(s.jobs.loc[jid, "job_title"]), model_version="resume-screener-v2",
                   results=out, note="Ranks skills and experience only. Name, email, city, education and college "
                                     "tier are removed before scoring. A person reviews every shortlist.")


@app.get("/v1/payband/roles")
def payband_roles():
    return {"roles": sorted(STATE["roles"])}


@app.post("/v1/payband", response_model=PayBandOut)
def payband(body: PayBandIn):
    rid = body.role_id.strip().upper()
    info = STATE["roles"].get(rid)
    if info is None:
        raise HTTPException(404, "Unknown role_id. Valid ones look like R003")
    b = STATE["payband"]
    row = pd.DataFrame([{"log_band_mid": np.log(info["band_mid_2026"]), "log_market": np.log(b["latest_market"]),
                         "job_level": info["job_level"], "prior_experience_years": body.prior_experience_years,
                         "department_id": info["department_id"], "role_id": rid}])
    mid = float(b["model"].predict(row)[0])
    return PayBandOut(role_id=rid, job_level=int(info["job_level"]), low=round(mid * b["q10"], -3),
                      mid=round(mid, -3), high=round(mid * b["q90"], -3), model_version=b["version"],
                      note="Advice for a manager and HR. It does not use gender or career gap, and about 80% of "
                           "past offers fell inside the range.")


@app.get("/v1/forecast", response_model=ForecastOut)
def forecast(metric: Literal["headcount_end", "attrition_rate_monthly_pct"] = "headcount_end", department_id: str = "ALL"):
    f = STATE["forecast"]
    f = f[(f.metric == metric) & (f.department_id == department_id.strip().upper())]
    if f.empty:
        raise HTTPException(404, "No forecast for that metric and department (departments: ALL, D01 to D10; "
                                 "the attrition rate exists for ALL only)")
    return ForecastOut(count=len(f), rows=f.to_dict("records"))

@app.get("/v1/monitoring")
def monitoring():
    """Latest drift and fairness report, written by the scheduled monitor. Aggregates only, no personal data."""
    p = DATA / "monitoring_latest.json"
    if not p.exists():
        raise HTTPException(404, "No monitoring report yet. The scheduled job has not run")
    return json.loads(p.read_text(encoding="utf-8"))