"""Reason-code logic for the anomaly service (same rules as Tasks 5 to 7)."""

def attendance_reason(d, model_flag):
    """d = one validated attendance row. Returns (flagged, code, text)."""
    if d["present_days"] == 0:
        return True, "NO_ATTENDANCE", "No presence recorded for the whole month"
    if d["avg_hours_worked"] > 14 or d["avg_hours_worked"] < 2:
        return True, "IMPOSSIBLE_HOURS", f"Average of {d['avg_hours_worked']:.1f} hours worked per day is not possible"
    if not model_flag:
        return False, "NORMAL", "No unusual attendance pattern found"
    if d["longest_unpaid_streak_days"] >= 5:
        return True, "LONG_UNPAID_ABSENCE", f"{d['longest_unpaid_streak_days']} consecutive unpaid absence days"
    if d["late_arrivals"] > 10:
        return True, "FREQUENT_LATE", f"{d['late_arrivals']} late arrivals in one month"
    if d["present_days"] / d["scheduled_days"] < 0.6:
        return True, "LOW_ATTENDANCE", f"Present on only {d['present_days']} of {d['scheduled_days']} scheduled days"
    return True, "STATISTICAL_OUTLIER", "Attendance pattern is unusual compared with all other employee-months"


def payroll_features(d):
    """The 8 ratios the payroll model was trained on (same formulas as Task 6)."""
    eps = 1.0
    fixed, gross = d["monthly_fixed_gross"], d["gross_pay"]
    expected_base = fixed * d["payable_days"] / 30
    role_med = d.get("role_median_fixed") or fixed      # missing history means ratio 1.0
    own_med = d.get("own_median_fixed") or fixed
    return {
        "gross_vs_fixed": gross / (fixed + eps),
        "base_vs_fixed": (gross - d["variable_pay"] - d["overtime_pay"]) / (expected_base + eps),
        "ded_ratio": d["total_deductions"] / (gross + eps),
        "net_ratio": d["net_pay"] / (gross + eps),
        "ot_ratio": d["overtime_pay"] / (fixed + eps),
        "var_ratio": d["variable_pay"] / (fixed + eps),
        "fixed_vs_role": fixed / role_med,
        "fixed_vs_self": fixed / own_med,
    }


def payroll_reason(d, model_flag):
    """Returns (flagged, code, text, money_at_risk). Biggest money wins; priority breaks ties."""
    fixed, gross, net = d["monthly_fixed_gross"], d["gross_pay"], d["net_pay"]
    base = fixed * d["payable_days"] / 30
    expected = base + d["variable_pay"] + d["overtime_pay"]
    f = payroll_features(d)
    role_med = d.get("role_median_fixed") or fixed
    own_med = d.get("own_median_fixed") or fixed
    c = []   # (money, priority, code, text)

    if net <= 0:
        c.append((abs(net), 1, "NEGATIVE_NET", f"Net pay is {net:,.0f}; deductions are larger than earnings"))
    if gross <= 0:
        c.append((base, 2, "ZERO_PAY", f"Gross pay is zero for the month; about {base:,.0f} was expected"))
    if d["already_paid_this_month"]:
        c.append((net, 3, "DOUBLE_PAYMENT", f"An identical payslip was already paid for this employee and month; {net:,.0f} may be paid twice"))
    if gross > 0 and (f["base_vs_fixed"] > 3 or f["base_vs_fixed"] < 0.3):
        c.append((abs(gross - expected), 4, "WRONG_DECIMAL", f"Pay is {gross:,.0f} but about {expected:,.0f} is expected; check the decimal point"))
    if d["pf_employee"] == 0 and d["own_median_pf"] > 0:
        c.append((d["own_median_pf"], 5, "MISSED_DEDUCTION", f"PF was not deducted this month but is normally {d['own_median_pf']:,.0f}"))
    if d["tds"] == 0 and d["own_median_tds"] > 0:
        c.append((d["own_median_tds"], 5, "MISSED_DEDUCTION", f"Tax (TDS) was not deducted this month but is normally {d['own_median_tds']:,.0f}"))
    if d["overtime_hours_paid"] > 40:
        c.append((d["overtime_pay"], 6, "OVERTIME_SPIKE", f"{d['overtime_hours_paid']:.0f} paid overtime hours is far above normal (over 40)"))
    if f["fixed_vs_role"] < 0.5 or f["fixed_vs_role"] > 2:
        c.append((abs(fixed - role_med), 7, "ROLE_MISMATCH", f"Fixed salary {fixed:,.0f} is far from the typical {role_med:,.0f} for this role and level"))
    if f["fixed_vs_self"] > 1.25:
        c.append((fixed - own_med, 8, "SALARY_JUMP", f"Fixed salary {fixed:,.0f} is more than 25% above this person's usual {own_med:,.0f}"))

    if c:
        c.sort(key=lambda x: (-x[0], x[1]))
        money, _, code, text = c[0]
        return True, code, text, money
    if model_flag:
        typical = d.get("typical_gross") or expected
        return True, "MODEL_UNUSUAL", f"Payslip looks unusual compared with similar payslips; gross {gross:,.0f} versus typical {typical:,.0f}", abs(gross - typical)
    return False, "NORMAL", "No unusual pattern found in this payslip", 0.0