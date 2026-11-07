"""CortexHR API. Run from the api_skeleton folder:  uvicorn app.main:app --reload   then open /docs"""
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from typing import Literal
import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, model_validator

from models.reasons import attendance_reason, payroll_features, payroll_reason
from models.chat_dialog import handle as chat_handle

MODELS = Path(__file__).resolve().parent.parent / "models"
STATE = {}          # models are loaded ONCE at startup and kept here
MAX_BATCH = 500


@asynccontextmanager
async def lifespan(app):
    STATE["attendance"] = joblib.load(MODELS / "attendance_v1.joblib")
    STATE["payroll"] = joblib.load(MODELS / "payroll_v1.joblib")
    STATE["chat"] = joblib.load(MODELS / "chat_v1.joblib")
    yield
    STATE.clear()


app = FastAPI(title="CortexHR API", version="0.2.0", lifespan=lifespan)


# ---------- schemas ----------
class RiskOut(BaseModel):
    employee_id: str; risk_score_12m: float = Field(ge=0, le=1); risk_band: str; top_reason_1: str; top_reason_2: str; top_reason_3: str; model_version: str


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
    net_pay: float                                   # may be negative: that is an error we want to catch
    # optional history, so the "compare with own past" rules can run
    role_median_fixed: float | None = Field(default=None, gt=0)
    own_median_fixed: float | None = Field(default=None, gt=0)
    own_median_pf: float = Field(default=0, ge=0)
    own_median_tds: float = Field(default=0, ge=0)
    typical_gross: float | None = Field(default=None, gt=0)
    already_paid_this_month: bool = False


class AnomalyOut(BaseModel):
    anomaly_score: float; flagged: bool; reason_code: str; reason_text: str; money_at_risk: float | None = None; model_version: str


class AttendanceBatchIn(BaseModel):
    rows: list[AttendanceIn] = Field(min_length=1, max_length=MAX_BATCH)


class PayrollBatchIn(BaseModel):
    rows: list[PayrollIn] = Field(min_length=1, max_length=MAX_BATCH)


class BatchOut(BaseModel):
    count: int; results: list[AnomalyOut]


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str = Field(min_length=1)
    user_role: Literal["EMPLOYEE", "HR", "ADMIN"] = "EMPLOYEE"


class ChatOut(BaseModel):
    intent: str; reply: str; slots: dict = {}


# ---------- scoring helpers ----------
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
    frame = pd.DataFrame([payroll_features(d) for d in dicts])
    scores, flags = _score(b, frame)
    out = []
    for d, s, fl in zip(dicts, scores, flags):
        flagged, code, text, money = payroll_reason(d, bool(fl))
        out.append(AnomalyOut(anomaly_score=round(float(s), 3), flagged=flagged, reason_code=code,
                              reason_text=text, money_at_risk=round(float(money), 2), model_version=b["version"]))
    return out


# ---------- endpoints ----------
@app.get("/v1/health")
def health():
    return {"status": "ok", "service": "cortexhr", "models_loaded": sorted(STATE.keys())}


@app.post("/v1/anomaly/attendance", response_model=AnomalyOut)
def anomaly_attendance(row: AttendanceIn):
    return _score_attendance([row])[0]


@app.post("/v1/anomaly/payroll", response_model=AnomalyOut)
def anomaly_payroll(row: PayrollIn):
    return _score_payroll([row])[0]


@app.post("/v1/anomaly/attendance/batch", response_model=BatchOut)
def anomaly_attendance_batch(body: AttendanceBatchIn):
    res = _score_attendance(body.rows)
    return BatchOut(count=len(res), results=res)


@app.post("/v1/anomaly/payroll/batch", response_model=BatchOut)
def anomaly_payroll_batch(body: PayrollBatchIn):
    res = _score_payroll(body.rows)
    return BatchOut(count=len(res), results=res)


@app.get("/v1/attrition/risk/{employee_id}", response_model=RiskOut)
def attrition(employee_id: str):
    raise HTTPException(501, "CX-14: load your saved model and explain the score")


@app.post("/v1/chat", response_model=ChatOut)
def chat(msg: ChatIn, x_demo_user: str | None = Header(None)):
    # the user comes from the header; user_role in the body is ignored, so typing "I am HR" changes nothing
    return chat_handle(STATE["chat"], msg.message, msg.session_id, x_demo_user)