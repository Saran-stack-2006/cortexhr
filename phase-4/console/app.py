"""CortexHR Insights Console (Gradio). It calls the live CortexHR API and computes nothing itself.
Settings come from environment variables, never from a file:
  CORTEX_API_URL   address of the live API, for example https://cortexhr-sfbz.onrender.com
  CORTEX_API_KEY   the API key. It stays on this server and is never sent to the browser.
  PORT             set by the host"""
import os
import uuid
from urllib.parse import quote

import gradio as gr
import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

API = os.getenv("CORTEX_API_URL", "").rstrip("/")
KEY = os.getenv("CORTEX_API_KEY", "")
LABEL = "AI-generated, for human review."
FOOT = f"\n\n---\n**{LABEL}** It supports a person's decision and never replaces it. Fictional demo data."
WAKE = "The first request after a quiet period can take about a minute while the service wakes up."


def call(method, path, json=None, headers=None):
    """Returns (data, None) on success or (None, friendly message). Never shows the key or a traceback."""
    if not API:
        return None, "The console is not connected to the API yet. Please tell the administrator."
    h = {"X-API-Key": KEY} if KEY else {}
    h.update(headers or {})
    try:
        r = httpx.request(method, API + path, json=json, headers=h, timeout=90)
    except httpx.TimeoutException:
        return None, "The service is taking too long. " + WAKE + " Please try again."
    except httpx.HTTPError:
        return None, "Could not reach the service. Check your connection, wait a minute and try again."
    if r.status_code == 200:
        return r.json(), None
    try:
        detail = r.json().get("detail")
    except Exception:
        detail = None
    if r.status_code == 401:
        return None, "The console is not allowed to use this feature right now. Please tell the administrator."
    if r.status_code == 404 and isinstance(detail, str):
        return None, detail
    if r.status_code == 422:
        text = "Please check what you typed."
        if isinstance(detail, list) and detail:
            first = detail[0]
            field = " ".join(str(x).replace("_", " ") for x in first.get("loc", [])[1:])
            msg = str(first.get("msg", "")).replace("Value error, ", "")
            text += f" {field.capitalize()}: {msg}" if field else f" {msg}"
        return None, text
    return None, "The service had a problem. Please try again in a minute."


def warn(msg):
    return f"**Something to check:** {msg}"


def need(**vals):
    missing = [k.replace("_", " ") for k, v in vals.items() if v is None or v == ""]
    return f"Please fill in: {', '.join(missing)}." if missing else None


# ---------- tab 1: attrition risk ----------
def risk(emp):
    emp = (emp or "").strip()
    if not emp:
        return warn("Type an employee id first, for example EMP-0011.")
    d, err = call("GET", "/v1/attrition/risk/" + quote(emp, safe=""))
    if err:
        return warn(err)
    return (f"### {d['employee_id']}: {d['risk_band']} risk band\n"
            f"Score {d['risk_score_12m']:.2f} (0 to 1). In testing, about 4 in 10 people in the top band left, "
            f"so most people flagged High stay.\n\nFactors that raise this score most:\n"
            f"1. {d['top_reason_1']}\n2. {d['top_reason_2']}\n3. {d['top_reason_3']}\n\n"
            f"Next step: talk to the person before any action. Model {d['model_version']}.{FOOT}")


# ---------- tab 2: anomalies ----------
def show_anomaly(d):
    head = "Flagged for review" if d["flagged"] else "Nothing unusual found"
    out = (f"### {head}\nReason: **{d['reason_code']}**\n\n{d['reason_text']}\n\n"
           f"Score {d['anomaly_score']:.2f} (0 to 1; higher is more unusual).")
    if d.get("money_at_risk"):
        out += f"\n\nMoney at risk: INR {d['money_at_risk']:,.0f}"
    return out + f"\n\nModel {d['model_version']}.{FOOT}"


def attendance(emp, sched, present, hours, late):
    m = need(employee_id=(emp or "").strip(), scheduled_days=sched, days_present=present,
             average_hours=hours, late_arrivals=late)
    if m:
        return warn(m)
    d, err = call("POST", "/v1/anomaly/attendance",
                  {"employee_id": emp.strip(), "scheduled_days": int(sched), "present_days": int(present),
                   "avg_hours_worked": float(hours), "late_arrivals": int(late)})
    return warn(err) if err else show_anomaly(d)


def payroll(emp, level, fixed, days, gross, ded, net):
    m = need(employee_id=(emp or "").strip(), job_level=level, monthly_fixed_pay=fixed, payable_days=days,
             gross_pay=gross, total_deductions=ded, net_pay=net)
    if m:
        return warn(m)
    d, err = call("POST", "/v1/anomaly/payroll",
                  {"payroll_item_id": "CONSOLE", "employee_id": emp.strip(), "job_level": int(level),
                   "monthly_fixed_gross": float(fixed), "payable_days": float(days), "gross_pay": float(gross),
                   "total_deductions": float(ded), "net_pay": float(net)})
    if err:
        return warn(err)
    return show_anomaly(d) + "\n\nThis form does not use the person's pay history, so the rules that compare with it stay quiet."


# ---------- tab 3: assistant ----------
USERS = [("EMP-0188 (employee)", "EMP-0188"), ("EMP-0006 (employee with a team)", "EMP-0006"),
         ("EMP-0011 (HR)", "EMP-0011"), ("EMP-0099 (admin)", "EMP-0099")]


def render(history):
    if not history:
        return "*No messages yet.*"
    return "\n\n".join(f"**You:** {u}\n\n**Assistant:** {b}\n\n*{LABEL}*" for u, b in history)


def send(message, user, history, session):
    message = (message or "").strip()
    history = list(history or [])
    if not message:
        return render(history), history, ""
    d, err = call("POST", "/v1/chat", {"message": message, "session_id": session}, {"X-Demo-User": user})
    history.append((message, d["reply"] if d else "Console message: " + err))
    return render(history), history, ""


def fresh():
    return uuid.uuid4().hex, [], "*No messages yet.*"


# ---------- tab 4: resume screener ----------
JOBS = [f"J{i:02d}" for i in range(1, 11)]


def rank(job, n):
    d, err = call("POST", "/v1/resume/rank", {"job_id": job, "top_n": int(n)})
    if err:
        return warn(err), []
    rows = [[i + 1, r["resume_id"], round(r["score"], 3), ", ".join(r["matched_skills"]) or "none",
             ", ".join(r["missing_skills"]) or "none",
             r["years_found"] if r["years_found"] is not None else "not found"] for i, r in enumerate(d["results"])]
    return f"### {d['job_id']}: {d['job_title']}\n{d['note']}{FOOT}", rows


# ---------- tab 5: forecast ----------
def forecast(metric, dept):
    plt.close("all")
    d, err = call("GET", f"/v1/forecast?metric={quote(metric)}&department_id={quote(dept)}")
    if err:
        return warn(err), None, []
    rows = d["rows"]
    months = [r["forecast_month"][:7] for r in rows]
    vals, lo, hi = [r["forecast_value"] for r in rows], [r["lower_80"] for r in rows], [r["upper_80"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(months, vals, "o-", label="forecast")
    ax.fill_between(months, lo, hi, alpha=0.25, label="80% range")
    ax.set_title(f"{dept}: {metric}, next 6 months")
    ax.legend()
    fig.text(0.5, 0.01, LABEL, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    text = (f"### Forecast for {dept}\nTrained through {rows[0]['trained_through']}, model {rows[0]['model_version']}.\n\n"
            "In my backtests the 80% range held only about 6 in 10 real values, so the real uncertainty is "
            f"larger than the shaded band.{FOOT}")
    return text, fig, [[months[i], vals[i], lo[i], hi[i]] for i in range(len(rows))]


# ---------- tab 6: status ----------
def status():
    d, err = call("GET", "/v1/monitoring")
    if err:
        return warn(err)
    lines = [f"### Monitoring status: {d['overall']} ({d['generated_at']})", "",
             "| feature | PSI | status |", "|---|---|---|"]
    lines += [f"| {x['feature']} | {x['psi']} | {x['status']} |" for x in d["drift"]["features"]]
    t, p = d["fairness"]["twin_resumes"], d["fairness"]["pay_band"]
    lines += ["", f"Twin resumes: {t['status']}. Pay gap: {p['status']}.", "",
              "An ALERT means a person should look at a data change. It does not mean the models are broken."]
    return "\n".join(lines) + FOOT


def check_api():
    d, err = call("GET", "/v1/health")
    return f"**API connection:** {err}" if err else f"**API connection:** live, {len(d['models_loaded'])} models loaded."


with gr.Blocks(title="CortexHR Insights Console") as demo:
    gr.Markdown("# CortexHR Insights Console\n**Start with the Attrition risk tab:** it shows who HR should talk to first. "
                f"Every answer is **{LABEL}** The data is fictional (Zenith Nova Technologies).\n\n*{WAKE}*")
    conn = gr.Markdown("**API connection:** checking...")

    with gr.Tab("1. Attrition risk"):
        gr.Markdown("Type an employee id (try EMP-0011, EMP-0004 or EMP-0002) and press the button.")
        r_emp = gr.Textbox(label="Employee id", placeholder="EMP-0011")
        r_out = gr.Markdown()
        gr.Button("Show risk", variant="primary").click(risk, r_emp, r_out)

    with gr.Tab("2. Anomalies"):
        with gr.Tab("Attendance"):
            a_emp = gr.Textbox(label="Employee id", value="EMP-0001")
            a_sched = gr.Number(label="Scheduled days in the month", value=21, precision=0)
            a_pres = gr.Number(label="Days present", value=19, precision=0)
            a_hours = gr.Number(label="Average hours worked per day", value=8.5)
            a_late = gr.Number(label="Late arrivals", value=1, precision=0)
            a_out = gr.Markdown()
            gr.Button("Check attendance", variant="primary").click(attendance, [a_emp, a_sched, a_pres, a_hours, a_late], a_out)
            gr.Button("Load an example with a problem").click(
                lambda: ("EMP-0001", 21, 0, 0, 0), None, [a_emp, a_sched, a_pres, a_hours, a_late])
        with gr.Tab("Payroll"):
            p_emp = gr.Textbox(label="Employee id", value="EMP-0001")
            p_lvl = gr.Number(label="Job level", value=3, precision=0)
            p_fixed = gr.Number(label="Fixed monthly pay (INR)", value=100000)
            p_days = gr.Number(label="Payable days", value=30)
            p_gross = gr.Number(label="Gross pay paid (INR)", value=100000)
            p_ded = gr.Number(label="Total deductions (INR)", value=2000)
            p_net = gr.Number(label="Net pay (INR)", value=98000)
            p_out = gr.Markdown()
            gr.Button("Check payslip", variant="primary").click(
                payroll, [p_emp, p_lvl, p_fixed, p_days, p_gross, p_ded, p_net], p_out)
            gr.Button("Load an example with a problem").click(
                lambda: ("EMP-0001", 3, 177578, 30, 1775780, 205453, 1570327), None,
                [p_emp, p_lvl, p_fixed, p_days, p_gross, p_ded, p_net])

    with gr.Tab("3. Assistant"):
        gr.Markdown("Pick who you are (a demo login), then ask. Try: *what is my leave balance*, *show my payslip* then "
                    "*August* then *and last month?*, *when is salary paid*, or *show salary of Karthik Iyer*.")
        c_user = gr.Dropdown(USERS, value="EMP-0188", label="Demo user")
        c_session, c_hist = gr.State(""), gr.State([])
        c_text = gr.Markdown("*No messages yet.*")
        c_msg = gr.Textbox(label="Your message", placeholder="what is my leave balance")
        send_in, send_out = [c_msg, c_user, c_hist, c_session], [c_text, c_hist, c_msg]
        c_msg.submit(send, send_in, send_out)
        gr.Button("Send", variant="primary").click(send, send_in, send_out)
        gr.Button("New conversation").click(fresh, None, [c_session, c_hist, c_text])
        c_user.change(fresh, None, [c_session, c_hist, c_text])

    with gr.Tab("4. Resume screener"):
        gr.Markdown("Ranks resumes for a job by skills and experience only. Names, emails, cities, education and college "
                    "tier are removed before scoring.")
        s_job = gr.Dropdown(JOBS, value="J01", label="Job")
        s_n = gr.Slider(3, 10, value=5, step=1, label="How many candidates")
        s_text = gr.Markdown()
        s_table = gr.Dataframe(headers=["Rank", "Resume", "Score", "Skills matched", "Skills missing", "Years found"],
                               interactive=False, wrap=True)
        gr.Button("Rank candidates", variant="primary").click(rank, [s_job, s_n], [s_text, s_table])

    with gr.Tab("5. Forecast"):
        f_metric = gr.Dropdown(["headcount_end", "attrition_rate_monthly_pct"], value="headcount_end", label="What to forecast")
        f_dept = gr.Dropdown(["ALL"] + [f"D{i:02d}" for i in range(1, 11)], value="ALL",
                             label="Department (the attrition rate exists for ALL only)")
        f_text, f_plot = gr.Markdown(), gr.Plot()
        f_table = gr.Dataframe(headers=["Month", "Forecast", "Low (80%)", "High (80%)"], interactive=False)
        gr.Button("Show forecast", variant="primary").click(forecast, [f_metric, f_dept], [f_text, f_plot, f_table])

    with gr.Tab("6. Status"):
        st_out = gr.Markdown()
        gr.Button("Show the latest monitoring report").click(status, None, st_out)

    demo.load(check_api, None, conn)
    demo.load(fresh, None, [c_session, c_hist, c_text])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4)
    demo.launch(server_name="0.0.0.0" if os.getenv("PORT") else "127.0.0.1", server_port=int(os.getenv("PORT", "7860")))