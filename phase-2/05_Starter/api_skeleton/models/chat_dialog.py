"""Multi-turn chat: slots, session memory, role checks and calls to the mock HR system."""

import re
from pathlib import Path

import pandas as pd
from fastapi import HTTPException

from models.chat_logic import clean, reply as simple_reply
from models.chat_slots import call_mock, extract_month

USERS = (
    pd.read_csv(
        Path(__file__).resolve().parents[2]
        / "mock_services"
        / "mock_data"
        / "demo_users.csv"
    )
    .set_index("employee_id")["role"]
    .to_dict()
)
SESSIONS = {}  # (user, session_id) -> memory of the conversation
NEEDS_MONTH = {"payslip_status", "attendance_summary"}
DATA_INTENTS = {
    "leave_balance",
    "payslip_status",
    "my_manager",
    "my_department",
    "team_members",
    "attendance_summary",
}
AI_INTENTS = {
    "unusual_attendance",
    "attrition_risk_query",
    "payroll_flags",
    "salary_band_query",
    "headcount_forecast",
}
TOPIC = DATA_INTENTS | AI_INTENTS
FOLLOW_UP = re.compile(r"^\s*(and|what about|how about|also|then)\b")
MIN_CONF_FOR_FOLLOW_UP = (
    0.12  # below this a message is treated as nonsense, not a follow-up
)


def _out(intent, text, **slots):
    return {
        "intent": intent,
        "reply": text,
        "slots": {k: v for k, v in slots.items() if v},
    }


def _failure(status, what, contact):
    if status == "not_found":
        return f"I could not find {what}. Please check the month, for example March or 2026-03."
    if status == "down":
        return "The HR system is not reachable right now. " + contact
    return "I could not get that from the HR system. " + contact


def _team_reply(message, user, st, contact):
    data, status = call_mock("/api/v1/employees/me/team", user)
    if status != "ok":
        return _out("team_members", _failure(status, "your team", contact))
    if not data:
        return _out("team_members", "No one reports to you.")

    cand = st.get("candidates")
    if cand:                                              # the user is answering "which one?"
        low = message.lower()
        if re.search(r"\b(cancel|never ?mind|forget it)\b", low):
            st["candidates"] = None
            return _out("team_members", "Okay, I have cancelled that.")
        pick = [m for m in cand if m["employee_id"].lower() in low or m["role_id"].lower() in low]
        if len(pick) == 1:
            st["candidates"] = None
            m = pick[0]
            return _out("team_members",
                        f"{m['full_name']} ({m['employee_id']}, role {m['role_id']}) is in your team.",
                        employee=m["employee_id"])
        opts = "; ".join(f"{m['employee_id']} (role {m['role_id']})" for m in cand)
        return _out("team_members",
                    f"I did not recognise that. Please reply with one of these employee ids or roles: "
                    f"{opts}. Or say cancel.")

    words = {w for w in re.findall(r"[a-z]+", message.lower()) if len(w) > 2}
    hits = [m for m in data if words & set(m["full_name"].lower().split())]
    if len(hits) == 1:
        m = hits[0]
        return _out("team_members",
                    f"{m['full_name']} ({m['employee_id']}, role {m['role_id']}) is in your team.",
                    employee=m["employee_id"])
    if len(hits) > 1:                                     # same name: never pick one silently
        st["candidates"] = hits
        opts = "; ".join(f"{m['employee_id']} (role {m['role_id']})" for m in hits)
        return _out("team_members",
                    f"{len(hits)} people in your team match that name: {opts}. Which one do you mean? "
                    "Reply with the employee id or the role.")
    st["candidates"] = None
    names = ", ".join(f"{m['full_name']} ({m['employee_id']})" for m in data)
    return _out("team_members", f"Your team has {len(data)} people: {names}.")

def handle(bundle, message, session_id, user):
    if user is not None and user not in USERS:
        raise HTTPException(401, "Unknown user in X-Demo-User")
    role = USERS.get(
        user, "ANONYMOUS"
    )  # role comes from the verified user, never from the message
    st = SESSIONS.setdefault((user, session_id), {})
    resp = {r["intent"]: r for r in bundle["responses"]}
    contact = resp["who_to_contact"]["response_template"]
    th = bundle["threshold"]
    if re.fullmatch(
        r"\s*(hi+|hello|hey+|namaste|good (morning|afternoon|evening))\s*[!.]*\s*",
        message.lower(),
    ):
        st["pending"] = None
        return _out("greet", resp["greet"]["response_template"])

    p = bundle["model"].predict_proba([clean(message)])[0]
    k = int(p.argmax())
    intent, conf = str(bundle["model"].classes_[k]), float(p[k])
    month = extract_month(message)
    prev = st.get("intent")
    follow = bool(FOLLOW_UP.match(message.lower()))
    short = len(message.split()) <= 6
    if re.fullmatch(
        r"\s*(hi|hello|hey|hii|good (morning|afternoon|evening))\s*[!.]*\s*",
        message.lower(),
    ):
        intent, conf = "greet", 1.0

    if st.get("candidates") and intent not in (
        "salary_of_other",
        "thanks",
        "goodbye",
        "greet",
    ):
        intent, conf = "team_members", 1.0  # answering "which one?"
    elif (
        prev
        and intent != "salary_of_other"
        and (
            (st.get("pending") == "month" and month)  # answering "which month?"
            or (
                follow and (conf < th or intent == prev or month)
            )  # "and last month?", "and sick leave?"
            or (short and MIN_CONF_FOR_FOLLOW_UP <= conf < th)
        )
    ):  # "show details", "why is it high"
        intent, conf = prev, 1.0

    if conf < th:
        st["pending"] = None
        return _out("unsure", "I am not sure I understood that. " + contact)

    if intent == "salary_of_other":  # always refused, for every role
        st["pending"] = None
        return _out(
            intent,
            "I cannot share another person's pay. Please contact HR if you have a valid reason.",
        )

    row = resp[intent]
    if str(row["requires_login"]) == "Y" and not user:
        raise HTTPException(401, "Send header X-Demo-User for this question")
    allowed = str(row["allowed_roles"])
    if allowed != "ALL" and role not in allowed.split(","):
        return _out(intent, "You do not have access to this information. " + contact)

    if intent in TOPIC:  # remember the topic and month for follow-ups
        st["intent"] = intent
        if month:
            st["month"] = month

    if intent not in TOPIC:  # greetings, FAQ, chit-chat: never a data call
        st["pending"] = None
        r = simple_reply(bundle, message, role)
        return {"intent": r["intent"], "reply": r["reply"], "slots": {}}

    if intent in AI_INTENTS:
        return _out(
            intent,
            "That answer comes from the AI analytics service, which this chatbot is not "
            "connected to yet. " + contact,
        )

    if intent == "leave_balance":
        d, s = call_mock("/api/v1/leave/balance", user)
        if s != "ok":
            return _out(intent, _failure(s, "your leave balance", contact))
        return _out(
            intent,
            f"As of {d['as_of_date']}: casual leave {d['cl_balance']:g} days, sick leave "
            f"{d['sl_balance']:g} days, earned leave {d['el_balance']:g} days.",
        )
    if intent == "my_manager":
        d, s = call_mock("/api/v1/employees/me", user)
        return _out(
            intent,
            f"Your manager is employee {d['manager_id']}."
            if s == "ok"
            else _failure(s, "your record", contact),
        )
    if intent == "my_department":
        d, s = call_mock("/api/v1/employees/me", user)
        return _out(
            intent,
            f"You are in department {d['department_id']}, role {d['role_id']}, based in "
            f"{d['work_location']}."
            if s == "ok"
            else _failure(s, "your record", contact),
        )
    if intent == "team_members":
        return _team_reply(message, user, st, contact)

    m = month or st.get("month")  # payslip_status and attendance_summary need a month
    if not m:
        st["pending"] = "month"
        return _out(
            intent, "Which month do you want? For example March, last month or 2026-03."
        )
    st["pending"] = None
    if intent == "payslip_status":
        d, s = call_mock(f"/api/v1/payslips/me/{m}", user)
        if s != "ok":
            return _out(intent, _failure(s, f"a payslip for {m}", contact), month=m)
        return _out(
            intent,
            f"Payslip for {m}: gross pay {d['gross_pay']:,.0f}, deductions "
            f"{d['total_deductions']:,.0f}, net pay {d['net_pay']:,.0f}.",
            month=m,
        )
    d, s = call_mock("/api/v1/attendance/summary", user, month=m)  # attendance_summary
    if s != "ok":
        return _out(intent, _failure(s, f"attendance for {m}", contact), month=m)
    parts = [
        f"{k.replace('_', ' ')} {v}"
        for k, v in d.items()
        if k != "employee_id" and v is not None
    ]
    return _out(intent, f"Attendance for {m}: " + ", ".join(parts[:8]) + ".", month=m)
