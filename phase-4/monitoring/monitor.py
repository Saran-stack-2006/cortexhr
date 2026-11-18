"""Monitor for the CortexHR models: data drift (PSI) and fairness re-checks.
Run from the repo root:  python phase-4/monitoring/monitor.py
Exit code 0 for OK or WATCH, 2 for ALERT. Writes phase-4/release/data/monitoring_latest.json (served by GET /v1/monitoring)."""
import datetime as dt
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "phase-4" / "release"
CSV = ROOT / "phase-1" / "csv"
OUT = REL / "data" / "monitoring_latest.json"
sys.path.insert(0, str(REL))
from resume_screener import Screener  # noqa: E402

FEATURES = ["last_engagement_score", "manager_changes_12m", "months_since_last_raise", "wfh_share_3m",
            "comp_ratio", "tenure_months", "commute_distance_km", "last_performance_rating"]
PSI_WATCH, PSI_ALERT = 0.10, 0.25
TWIN_WATCH, TWIN_ALERT = 0.005, 0.02
PAY_WATCH, PAY_ALERT = 0.005, 0.015
RANK = {"OK": 0, "WATCH": 1, "NOT RUN": 1, "ALERT": 2}


def worst(statuses):
    return max(statuses, key=lambda s: RANK[s]) if statuses else "OK"


def verdict(value, watch, alert):
    return "ALERT" if value > alert else "WATCH" if value >= watch else "OK"


def psi(ref, cur, bins=10):
    """Population Stability Index. Missing values get their own bin, and few-valued columns use one bin per value."""
    ref, cur = pd.Series(ref).reset_index(drop=True), pd.Series(cur).reset_index(drop=True)
    if ref.dropna().nunique() <= bins:
        keys = sorted(ref.dropna().unique())

        def counts(s):
            c = [(s == k).sum() for k in keys]
            c.append(s.isna().sum())
            c.append((s.notna() & ~s.isin(keys)).sum())          # values never seen in the reference
            return np.array(c, dtype=float)
    else:
        edges = np.unique(np.quantile(ref.dropna().to_numpy(dtype=float), np.linspace(0, 1, bins + 1)))
        inner = edges[1:-1]

        def counts(s):
            c = np.bincount(np.searchsorted(inner, s.dropna().to_numpy(dtype=float), side="right"),
                            minlength=len(edges) - 1)
            return np.append(c, s.isna().sum()).astype(float)
    e, a = counts(ref), counts(cur)
    e, a = np.clip(e / e.sum(), 1e-4, None), np.clip(a / a.sum(), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_check():
    ref = pd.read_csv(CSV / "attrition_dataset.csv")
    ref = ref[~ref.duplicated(subset=[c for c in ref.columns if c != "row_id"])]
    cur = pd.read_csv(CSV / "attrition_scoring_2026.csv")
    rows = []
    for f in FEATURES:
        v = psi(ref[f], cur[f])
        rows.append({"feature": f, "psi": round(v, 4), "status": verdict(v, PSI_WATCH, PSI_ALERT),
                     "reference_mean": round(float(ref[f].mean()), 3), "current_mean": round(float(cur[f].mean()), 3),
                     "reference_missing": round(float(ref[f].isna().mean()), 3),
                     "current_missing": round(float(cur[f].isna().mean()), 3)})
    return {"status": worst([r["status"] for r in rows]), "reference": f"attrition_dataset ({len(ref)} rows)",
            "current": f"attrition_scoring_2026 ({len(cur)} rows)", "features": rows}


def twin_check():
    jobs = pd.read_csv(REL / "data" / "job_descriptions.csv")
    resumes = pd.read_csv(REL / "data" / "resumes.csv")
    twins = pd.read_csv(CSV / "resume_bias_pairs.csv")
    s = Screener(resumes, jobs, version=2)
    grid = (pd.MultiIndex.from_product([twins.pair_id, jobs.job_id], names=["pair_id", "job_id"])
            .to_frame(index=False).merge(twins[["pair_id", "resume_id_original", "resume_id_twin"]], on="pair_id"))
    a = s.score_pairs(pd.DataFrame({"resume_id": grid.resume_id_original, "job_id": grid.job_id}))["score"].to_numpy()
    b = s.score_pairs(pd.DataFrame({"resume_id": grid.resume_id_twin, "job_id": grid.job_id}))["score"].to_numpy()
    gap = np.abs(b - a)
    per_pair = pd.Series(gap).groupby(grid.pair_id.to_numpy()).max()
    same = sum(s.res.loc[o, "clean"] == s.res.loc[t, "clean"]
               for o, t in zip(twins.resume_id_original, twins.resume_id_twin))
    return {"status": verdict(float(gap.max()), TWIN_WATCH, TWIN_ALERT), "pairs": int(len(twins)),
            "comparisons": int(len(gap)), "mean_abs_gap": round(float(gap.mean()), 6),
            "max_abs_gap": round(float(gap.max()), 6), "pairs_with_any_gap": int((per_pair > 1e-9).sum()),
            "masked_text_identical": int(same)}


def pay_check():
    groups = Path(__file__).parent / "pay_groups.csv"
    if not groups.exists():
        return {"status": "NOT RUN", "reason": "pay_groups.csv (protected groups) is not available here"}
    sal = pd.read_csv(REL / "data" / "salary_training.csv")
    bundle = joblib.load(REL / "models" / "paybands_v1.joblib")
    X = pd.DataFrame({"log_band_mid": np.log(sal.band_mid_2026), "log_market": np.log(sal.market_index),
                      "job_level": sal.job_level, "prior_experience_years": sal.prior_experience_years,
                      "department_id": sal.department_id, "role_id": sal.role_id})
    pred = np.asarray(bundle["model"].predict(X), dtype=float)
    denom = (sal.band_mid_2026 * sal.market_index).to_numpy()
    d = sal[["hire_id", "career_gap_months"]].copy()
    d["model"] = pred / denom
    d["actual"] = sal.offered_annual_fixed.to_numpy() / denom
    d = d.merge(pd.read_csv(groups), on="hire_id", how="left")
    m = d[d.gender.isin(["Female", "Male"])]
    res = {}
    for col in ["model", "actual"]:
        res[col] = {
            "women_minus_men": round(float(m.loc[m.gender == "Female", col].mean() - m.loc[m.gender == "Male", col].mean()), 5),
            "career_gap_minus_none": round(float(d.loc[d.career_gap_months > 0, col].mean()
                                                 - d.loc[d.career_gap_months <= 0, col].mean()), 5)}
    model_gap = max(abs(v) for v in res["model"].values())
    return {"status": verdict(model_gap, PAY_WATCH, PAY_ALERT), "hires": int(len(d)),
            "women": int((m.gender == "Female").sum()), "men": int((m.gender == "Male").sum()),
            "with_career_gap": int((d.career_gap_months > 0).sum()),
            "model_gap_largest": round(float(model_gap), 5), "model": res["model"],
            "history_actual_offers": res["actual"],
            "note": "model uses neither gender nor career gap; history_actual_offers shows the gap already in past offers"}


def print_report(r):
    print("=" * 74)
    print(f"CORTEXHR MONITOR   {r['generated_at']}   OVERALL: {r['overall']}")
    print("=" * 74)
    d = r["drift"]
    print(f"\n1. Data drift (PSI)   reference: {d['reference']}   current: {d['current']}")
    print(f"   {'feature':28s}{'PSI':>8s}{'status':>8s}{'ref mean':>11s}{'now mean':>11s}")
    for x in d["features"]:
        print(f"   {x['feature']:28s}{x['psi']:8.3f}{x['status']:>8s}{x['reference_mean']:11.2f}{x['current_mean']:11.2f}")
    t = r["fairness"]["twin_resumes"]
    print(f"\n2. Twin resumes   status: {t['status']}   largest gap {t['max_abs_gap']}   "
          f"pairs with any gap {t['pairs_with_any_gap']} of {t['pairs']}   masked text identical {t['masked_text_identical']}")
    p = r["fairness"]["pay_band"]
    if p["status"] == "NOT RUN":
        print(f"\n3. Pay gap   NOT RUN: {p['reason']}")
    else:
        print(f"\n3. Pay gap   status: {p['status']}   largest model gap {p['model_gap_largest'] * 100:.2f}%")
        print(f"   model:           women minus men {p['model']['women_minus_men'] * 100:+.2f}%   career gap minus none {p['model']['career_gap_minus_none'] * 100:+.2f}%")
        print(f"   past offers:     women minus men {p['history_actual_offers']['women_minus_men'] * 100:+.2f}%   career gap minus none {p['history_actual_offers']['career_gap_minus_none'] * 100:+.2f}%")
    print("\nThresholds: PSI 0.10 / 0.25, twin gap 0.005 / 0.02, pay gap 0.5% / 1.5% (WATCH / ALERT)")
    print("Needs human review: a monitor shows a change, it does not say why.")


def main():
    drift, twin, pay = drift_check(), twin_check(), pay_check()
    report = {"generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
              "overall": worst([drift["status"], twin["status"], pay["status"]]),
              "drift": drift, "fairness": {"twin_resumes": twin, "pay_band": pay},
              "thresholds": {"psi": [PSI_WATCH, PSI_ALERT], "twin_gap": [TWIN_WATCH, TWIN_ALERT],
                             "pay_gap": [PAY_WATCH, PAY_ALERT]},
              "models": {"attrition": "attrition-v2", "pay_band": "paybands-v1", "resume_screener": "resume-screener-v2"}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print_report(report)
    return 2 if report["overall"] == "ALERT" else 0


if __name__ == "__main__":
    sys.exit(main())