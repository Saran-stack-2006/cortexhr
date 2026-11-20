"""Final challenge: is attrition v2 fair across gender and age band, and is experience a stand-in for age?
Run from the repo root:  python phase-4/final_challenge/attrition_fairness.py
Gender and age are used ONLY to test the scores, never as model inputs. Only group-level summaries are written."""
import glob
import json
import sys
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "phase-1" / "05_Starter"))
from features import build_pipeline  # noqa: E402

# ---- decisions fixed before running (written in FINAL_CHALLENGE.md) ----
BEST = {"min_child_samples": 30, "n_estimators": 250, "num_leaves": 4}
N_BOOT = 1000
WATCH_PP, ALERT_PP = 3.0, 6.0
KEY = ["high_share", "recall_high", "false_alarm_high", "calib_gap"]
PRIMARY = ["recall_high", "false_alarm_high"]
MAX_AUC_COST = 0.01
LEAK_NUM = ["row_id", "left_within_12m", "voluntary_left_within_12m", "fnf_settlement_amount"]
LOG = []


def say(*a):
    text = " ".join(str(x) for x in a)
    print(text)
    LOG.append(text)


def lgbm(**kw):
    base = dict(n_estimators=200, learning_rate=0.05, num_leaves=8, min_child_samples=30, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=42, n_jobs=1, verbose=-1)
    base.update(kw)
    return lgb.LGBMClassifier(**base)


def zero_experience(d):
    d = d.copy()
    d["total_experience_years"] = 0.0          # a constant: the model can no longer learn from experience
    return d


def head_steps(without_experience):
    return [("no_experience", FunctionTransformer(zero_experience))] if without_experience else []


def make_model(without_experience=False):
    return Pipeline(head_steps(without_experience) + [
        ("features", build_pipeline()),
        ("model", CalibratedClassifierCV(lgbm(**BEST), method="sigmoid", cv=5))])


def group_metrics(s, t, mask, cuts):
    keys = ["n", "leavers", "real_rate", "avg_score", "high_share", "recall_high", "false_alarm_high",
            "precision_high", "calib_gap"]
    if mask.sum() == 0:
        return {k: np.nan for k in keys}
    s, t = s[mask], t[mask]
    high, pos, neg = s >= cuts["high"], t == 1, t == 0
    return {"n": int(len(s)), "leavers": int(pos.sum()), "real_rate": float(t.mean()), "avg_score": float(s.mean()),
            "high_share": float(high.mean()),
            "recall_high": float(high[pos].mean()) if pos.any() else np.nan,
            "false_alarm_high": float(high[neg].mean()) if neg.any() else np.nan,
            "precision_high": float(t[high].mean()) if high.any() else np.nan,
            "calib_gap": float(s.mean() - t.mean())}


def verdict(gap, lo, hi):
    if np.isnan(gap) or np.isnan(lo) or np.isnan(hi):
        return "NO DATA"
    a = abs(gap)
    if lo <= 0 <= hi:
        return "OK" if a <= WATCH_PP else "UNCLEAR"
    return "OK" if a <= WATCH_PP else ("WATCH" if a <= ALERT_PP else "ALERT")


def boot_gaps(S, Y, G, ref, labels, cuts):
    rng = np.random.default_rng(0)
    others = [g for g in labels if g != ref]
    store = {(g, k): [] for g in others for k in KEY}
    n = len(S)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        s, t, gr = S[idx], Y[idx], G[idx]
        mr = group_metrics(s, t, gr == ref, cuts)
        for g in others:
            mg = group_metrics(s, t, gr == g, cuts)
            for k in KEY:
                store[(g, k)].append(mg[k] - mr[k])
    out = {}
    for key, v in store.items():
        v = np.array(v, dtype=float)
        v = v[~np.isnan(v)]
        out[key] = (100 * np.percentile(v, 2.5), 100 * np.percentile(v, 97.5)) if len(v) > 50 else (np.nan, np.nan)
    return out


def analyse(S, Y, groups):
    cuts = {"high": float(np.quantile(S, 0.90))}
    rows, gaps = [], []
    for attr, G in groups.items():
        labels = sorted(set(G))
        ref = max(labels, key=lambda g: int((G == g).sum()))
        stats = {g: group_metrics(S, Y, G == g, cuts) for g in labels}
        ci = boot_gaps(S, Y, G, ref, labels, cuts)
        for g in labels:
            rows.append({"attribute": attr, "group": g, "reference": ref, **stats[g]})
            if g == ref:
                continue
            for k in KEY:
                d = 100 * (stats[g][k] - stats[ref][k])
                lo, hi = ci[(g, k)]
                gaps.append({"attribute": attr, "group": g, "reference": ref, "metric": k, "gap_pp": d,
                             "ci_low_pp": lo, "ci_high_pp": hi, "verdict": verdict(d, lo, hi)})
    return cuts, pd.DataFrame(rows), pd.DataFrame(gaps)


def overall(S, Y, cuts):
    high = S >= cuts["high"]
    return {"n": int(len(S)), "AUC": float(roc_auc_score(Y, S)), "PR_AUC": float(average_precision_score(Y, S)),
            "precision_top10": float(Y[high].mean()), "recall_top10": float(high[Y == 1].mean())}


def summarise(gaps):
    p = gaps[gaps.metric.isin(PRIMARY)]
    return {**{v: int((p.verdict == v).sum()) for v in ["ALERT", "WATCH", "UNCLEAR", "OK", "NO DATA"]},
            "largest_primary_gap_pp": round(float(p.gap_pp.abs().max()), 1)}


def show(stats, gaps, title):
    say("\n" + "=" * 80)
    say(title)
    say("=" * 80)
    d = stats.copy()
    for c in ["real_rate", "high_share", "recall_high", "false_alarm_high", "precision_high", "calib_gap"]:
        d[c] = (100 * d[c]).round(1)
    d["avg_score"] = d["avg_score"].round(3)
    say("Group results (percent; calib_gap = average score minus real rate, in points):")
    say(d[["attribute", "group", "n", "leavers", "real_rate", "avg_score", "high_share", "recall_high",
           "false_alarm_high", "precision_high", "calib_gap"]].to_string(index=False))
    g = gaps.copy()
    g[["gap_pp", "ci_low_pp", "ci_high_pp"]] = g[["gap_pp", "ci_low_pp", "ci_high_pp"]].round(1)
    say("\nGaps against the reference group (points; the interval is a 95% bootstrap):")
    say(g[["attribute", "group", "reference", "metric", "gap_pp", "ci_low_pp", "ci_high_pp", "verdict"]].to_string(index=False))


def chart(stats, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, attr in zip(axes, ["gender", "age_band"]):
        d = stats[stats.attribute == attr].set_index("group")
        x, w = np.arange(len(d)), 0.26
        ax.bar(x - w, 100 * d.high_share, w, label="flagged High (share of group)")
        ax.bar(x, 100 * d.recall_high, w, label="leavers caught by High")
        ax.bar(x + w, 100 * d.false_alarm_high, w, label="stayers flagged High (false alarms)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\n(n={int(n)})" for g, n in zip(d.index, d.n)])
        ax.set_ylabel("percent")
        ax.set_title(attr.replace("_", " "))
    axes[0].legend(fontsize=7)
    fig.suptitle("Attrition v2, out-of-fold: who gets flagged, by group (gender and age are used only for this test)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    raw = pd.read_csv(ROOT / "phase-1" / "csv" / "attrition_dataset.csv")
    raw = raw[~raw.duplicated(subset=[c for c in raw.columns if c != "row_id"])].reset_index(drop=True)
    y = raw["left_within_12m"].to_numpy()
    skf = StratifiedKFold(5, shuffle=True, random_state=42)

    files = glob.glob(str(ROOT / "phase-1" / "csv" / "unlock_CX-15*"))
    if not files:
        sys.exit("Protected file not found in phase-1/csv (unlock_CX-15...). It must stay out of Git.")
    prot = pd.read_csv(files[0])
    snap = (prot[prot.record_type == "attrition_snapshot"][["person_ref", "gender", "age_years", "age_band"]]
            .drop_duplicates("person_ref"))
    j = raw[["employee_id"]].merge(snap, left_on="employee_id", right_on="person_ref", how="left")
    assert len(j) == len(raw), "the join changed the number of rows"
    gender = pd.Series(j.gender.to_numpy(), index=raw.index)
    age_band = pd.Series(j.age_band.to_numpy(), index=raw.index)
    age = pd.Series(j.age_years.to_numpy(), index=raw.index)
    has = gender.notna() & age_band.notna() & age.notna()
    hn = has.to_numpy()
    say(f"Rows: {len(raw)} | leaver rate {y.mean():.3f} | with gender and age recorded: {int(has.sum())}")
    say("Gender counts:", gender[has].value_counts().to_dict())
    say("Age band counts:", age_band[has].value_counts().sort_index().to_dict())

    say("\nTraining out-of-fold scores (a minute or two each)...")
    s_base = cross_val_predict(make_model(False), raw, y, cv=skf, method="predict_proba")[:, 1]
    s_noexp = cross_val_predict(make_model(True), raw, y, cv=skf, method="predict_proba")[:, 1]
    say(f"Sanity check: ROC-AUC of the out-of-fold scores {roc_auc_score(y, s_base):.3f} "
        "(Task 13 calibrated model: about 0.72. A big difference means something differs from Task 13)")

    Y = y[hn]
    groups = {"gender": gender[has].to_numpy(dtype=str), "age_band": age_band[has].to_numpy(dtype=str)}
    results = {}
    for tag, s in [("baseline", s_base), ("no_experience", s_noexp)]:
        S = s[hn]
        cuts, stats, gaps = analyse(S, Y, groups)
        results[tag] = {"stats": stats, "gaps": gaps, "overall": overall(S, Y, cuts), "summary": summarise(gaps)}
        show(stats, gaps, "VERSION: " + ("attrition v2 as released" if tag == "baseline"
                                         else "attrition v2 refitted WITHOUT experience years"))
        stats.to_csv(HERE / f"group_stats_{tag}.csv", index=False)
        gaps.to_csv(HERE / f"group_gaps_{tag}.csv", index=False)
    chart(results["baseline"]["stats"], HERE / "attrition_fairness.png")

    say("\n" + "=" * 80)
    say("STAND-IN TEST: is total experience years a stand-in for age?")
    say("=" * 80)
    num = raw.select_dtypes("number").drop(columns=LEAK_NUM, errors="ignore")
    cor = num[has].corrwith(age[has], method="spearman").dropna()
    cor = cor.reindex(cor.abs().sort_values(ascending=False).index)
    say("Spearman correlation with age, top 6:", cor.head(6).round(2).to_dict())
    say("total_experience_years vs age: rho", round(float(cor["total_experience_years"]), 2),
        "| rank among", len(cor), "numeric columns:", list(cor.index).index("total_experience_years") + 1)

    kfc = StratifiedKFold(5, shuffle=True, random_state=42)
    kfr = KFold(5, shuffle=True, random_state=42)
    Xh, fm = raw[hn], (gender[has] != "Other").to_numpy()
    for label, w in [("with experience", False), ("without experience", True)]:
        steps = head_steps(w) + [("features", build_pipeline())]
        g_auc = cross_val_score(Pipeline(steps + [("m", LogisticRegression(max_iter=2000))]), Xh[fm],
                                (gender[has][fm] == "Female").astype(int).to_numpy(), cv=kfc, scoring="roc_auc").mean()
        a_r2 = cross_val_score(Pipeline(steps + [("m", Ridge(alpha=10))]), Xh, age[has].to_numpy(), cv=kfr,
                               scoring="r2").mean()
        say(f"Recovering from the model inputs, {label}: gender ROC-AUC {g_auc:.3f} (0.5 = cannot tell), age R2 {a_r2:.3f} (0 = cannot tell)")

    b, n = results["baseline"], results["no_experience"]
    bad = lambda r: r["summary"]["ALERT"] + r["summary"]["WATCH"]  # noqa: E731
    cost = b["overall"]["AUC"] - n["overall"]["AUC"]
    say("\nOVERALL ACCURACY (rows with gender and age):")
    say(f"  as released:        AUC {b['overall']['AUC']:.3f}  top-10% precision {b['overall']['precision_top10']:.3f}  recall {b['overall']['recall_top10']:.3f}")
    say(f"  without experience: AUC {n['overall']['AUC']:.3f}  top-10% precision {n['overall']['precision_top10']:.3f}  recall {n['overall']['recall_top10']:.3f}")
    say(f"  AUC cost of dropping experience: {cost:+.3f}")
    say(f"PRIMARY MEASURES (recall and false alarms): as released {b['summary']}  |  without experience {n['summary']}")
    drop = bad(n) < bad(b) and cost <= MAX_AUC_COST
    say("DECISION RULE (fewer WATCH/ALERT and AUC cost of at most 0.01):",
        "-> recommend dropping experience years" if drop else "-> keep experience years")

    try:
        sc = pd.read_csv(ROOT / "phase-1" / "csv" / "attrition_scoring_2026.csv")
        m2 = sc[["employee_id"]].merge(snap, left_on="employee_id", right_on="person_ref", how="left")
        ok = m2.gender.notna().to_numpy()
        say(f"\nThe {len(sc)} current employees: {int(ok.sum())} are in the protected file")
        if ok.sum() >= 50:
            p = joblib.load(ROOT / "phase-3" / "models" / "attrition_v2.joblib")["model"].predict_proba(sc)[:, 1]
            hi = pd.Series(p >= np.quantile(p, 0.90))[ok]
            say("Share flagged High, by gender (no outcomes exist yet, so this is not an error-rate test):",
                hi.groupby(m2.gender[ok].to_numpy()).agg(["mean", "size"]).round(3).to_dict("index"))
            say("Share flagged High, by age band:", hi.groupby(m2.age_band[ok].to_numpy()).agg(["mean", "size"]).round(3).to_dict("index"))
    except Exception as e:
        say("Current-employee check skipped:", repr(e)[:120])

    (HERE / "attrition_fairness_report.txt").write_text("\n".join(LOG), encoding="utf-8")
    (HERE / "attrition_fairness_summary.json").write_text(json.dumps(
        {"as_released": {"overall": b["overall"], "primary": b["summary"]},
         "without_experience": {"overall": n["overall"], "primary": n["summary"]},
         "auc_cost": round(cost, 4), "decision_rule_says_drop": bool(drop)}, indent=2), encoding="utf-8")
    print("\nSaved the report, the group tables, the chart and the summary in", HERE)


if __name__ == "__main__":
    main()