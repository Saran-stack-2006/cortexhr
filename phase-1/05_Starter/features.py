import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LEAK = ["exit_date", "resignation_date", "exit_reason", "exit_interview_done",
        "fnf_settlement_amount", "voluntary_left_within_12m"]
IDS = ["row_id", "employee_id", "observation_date", "source"]
TARGET = "left_within_12m"

CITY_FIX = {"BENGALURU": "Bengaluru", "Bangalore": "Bengaluru", "bengaluru": "Bengaluru",
            "chennai": "Chennai", "Madras": "Chennai",
            "delhi ncr": "Delhi NCR", "Delhi-NCR": "Delhi NCR"}


class Cleaner(BaseEstimator, TransformerMixin):
    """Row-wise cleaning. Learns nothing, so it cannot leak."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        d = X.drop(columns=[c for c in LEAK + IDS + [TARGET] if c in X.columns]).copy()
        d["work_location"] = d["work_location"].replace(CITY_FIX)
        d.loc[d["tenure_months"] < 0, "tenure_months"] = np.nan
        d.loc[d["total_experience_years"] < 0, "total_experience_years"] = np.nan
        d["attendance_rate_3m"] = d["attendance_rate_3m"].clip(upper=1.0)
        d["wfh_share_3m"] = d["wfh_share_3m"].clip(0, 1)
        d["highest_education"] = d["highest_education"].fillna("Unknown")
        d["never_promoted"] = d["months_since_last_promotion"].isna().astype(int)
        d["eng_missing"] = d["last_engagement_score"].isna().astype(int)
        d["raise_gap_ratio"] = (d["months_since_last_raise"]
                                / d["tenure_months"].clip(lower=1)).clip(upper=3)

        # salary typo: pay about 10x too high compared with the job level
        med = d.groupby("job_level")["annual_fixed_pay"].transform("median")
        typo = d["annual_fixed_pay"] > 5 * med
        d.loc[typo, "annual_fixed_pay"] = d.loc[typo, "annual_fixed_pay"] / 10
        return d


def build_pipeline():
    num_cols = [
        "job_level", "tenure_months", "total_experience_years", "previous_employers_count",
        "commute_distance_km", "annual_fixed_pay", "comp_ratio", "raises_received",
        "last_raise_pct", "months_since_last_raise", "promotions_received",
        "months_since_last_promotion", "internal_transfers", "last_performance_rating",
        "last_engagement_score", "manager_changes_12m", "training_hours_12m",
        "attendance_rate_3m", "late_arrivals_3m", "avg_overtime_hours_per_month_3m",
        "avg_hours_worked_3m", "wfh_share_3m", "unpaid_leave_days_6m",
        "paid_leave_days_6m", "dept_attrition_rate_prior_12m",
        "never_promoted", "eng_missing", "raise_gap_ratio",
    ]
    cat_cols = ["department_id", "role_id", "work_location", "work_mode",
                "employment_type", "highest_education"]

    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    ct = ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])
    return Pipeline([("clean", Cleaner()), ("prep", ct)])


def summarise_att_pay(att, pay, start="2025-07-01", end="2025-09-01"):
    """One row per employee: attendance and payroll for the 3 months before the snapshot."""
    att = att.assign(month=pd.to_datetime(att["month"]))
    pay = pay.assign(month=pd.to_datetime(pay["month"]))
    a = att[(att.month >= start) & (att.month <= end)].groupby("employee_id").agg(
        att_rate_3m=("attendance_rate", "mean"),
        att_late_3m=("late_arrivals", "sum"),
        att_ot_3m=("overtime_hours", "mean"),
        att_unpaid_3m=("unpaid_absence_days", "sum"),
        att_streak_3m=("longest_unpaid_streak_days", "max")).reset_index()
    p = pay[(pay.month >= start) & (pay.month <= end)].groupby("employee_id").agg(
        pay_lop_3m=("lop_days", "sum"),
        pay_ot_paid_3m=("overtime_hours_paid", "mean"),
        pay_net_3m=("net_pay", "mean")).reset_index()
    return a.merge(p, on="employee_id", how="outer")


def add_att_pay(df, att, pay):
    """Join the 3-month summaries onto the attrition rows and flag who has data."""
    s = summarise_att_pay(att, pay)
    out = df.merge(s, on="employee_id", how="left")
    out["has_att_data"] = out["att_rate_3m"].notna().astype(int)
    return out