"""HR Desk Lite: a small local app that shows two results from my Phase 3 work.
Tab 1: attrition risk lookup (reads the Task 14 report). Tab 2: pay-band range (uses paybands-v1).
Fictional data. Everything here is a support signal for a person, never a decision."""
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RISK = pd.read_csv(ROOT / "evidence" / "task14_attrition_risk_v2.csv").set_index("employee_id")
SAL = pd.read_csv(ROOT / "csv" / "salary_training.csv")
PAY = joblib.load(ROOT / "05_Starter" / "api_skeleton" / "models" / "paybands_v1.joblib")
ROLES = sorted(SAL.role_id.unique())
BANNER = "**Needs human review.** A support signal for HR, never a decision."


def risk_lookup(emp_id):
    emp_id = (emp_id or "").strip().upper()
    if emp_id not in RISK.index:
        return f"No record for '{emp_id}'. Try an id like EMP-0011."
    r = RISK.loc[emp_id]
    return (f"### {emp_id}: {r.risk_band} band, score {r.risk_score_12m:.2f}\n"
            f"1. {r.top_reason_1}\n2. {r.top_reason_2}\n3. {r.top_reason_3}\n\n"
            f"Model: {r.model_version}. {BANNER}")


def payband(role_id, years):
    last = SAL[SAL.role_id == role_id].sort_values("hire_date").iloc[-1]
    row = pd.DataFrame([{"log_band_mid": np.log(last.band_mid_2026), "log_market": np.log(PAY["latest_market"]),
                         "job_level": last.job_level, "prior_experience_years": float(years or 0),
                         "department_id": last.department_id, "role_id": role_id}])
    mid = float(PAY["model"].predict(row)[0])
    low, high = mid * PAY["q10"], mid * PAY["q90"]
    return (f"### {role_id} (level {int(last.job_level)}), {float(years or 0):g} years of experience\n"
            f"Recommended range: {low:,.0f} to {high:,.0f} INR a year (middle {mid:,.0f}).\n\n"
            f"It does not use gender or career gap. The range is advice for a manager and HR. {BANNER}")


with gr.Blocks(title="HR Desk Lite") as demo:
    gr.Markdown("# HR Desk Lite\nFictional data from Zenith Nova Technologies. " + BANNER)
    with gr.Tab("Attrition risk"):
        emp = gr.Textbox(label="Employee id", placeholder="EMP-0011")
        out1 = gr.Markdown()
        gr.Button("Look up").click(risk_lookup, emp, out1)
    with gr.Tab("Pay band"):
        role = gr.Dropdown(ROLES, value=ROLES[0], label="Role")
        yrs = gr.Number(value=3, label="Years of experience", minimum=0, maximum=40)
        out2 = gr.Markdown()
        gr.Button("Recommend a range").click(payband, [role, yrs], out2)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")        # local only; never use share=True with employee data