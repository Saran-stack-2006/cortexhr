"""Resume screener for Tasks 11 and 12.
version 0 = raw text, no masking
version 1 = name, email and city removed (my first Task 11 version)
version 2 = also email patterns, college tier and education removed (the fixed version)"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

W_SKILLS, W_TEXT, W_EXP = 0.55, 0.30, 0.15        # fixed in Task 11, never tuned on the labels


def _split(s):
    return [x.strip() for x in str(s).split(";") if x.strip()]


def _text(v):
    return v.strip() if isinstance(v, str) and v.strip() else None


def _remove(t, s):
    """Remove a whole word or phrase, any case, without cutting it out of the middle of other words."""
    return re.sub(r"(?<![A-Za-z0-9])" + re.escape(s) + r"(?![A-Za-z0-9])", " ", t, flags=re.I)


def anonymise(r, version):
    t = str(r["resume_text"])
    if version == 0:
        return t
    if version == 1:
        for s in [r["candidate_name"], r["email"], r["city"]]:
            t = t.replace(str(s), " ")
        for part in str(r["candidate_name"]).split():
            t = re.sub(re.escape(part), " ", t, flags=re.I)
        return re.sub(r"\s+", " ", t)
    # version 2: emails go first, so a name cut out of an email cannot leave the domain behind
    if _text(r["email"]):
        t = re.sub(re.escape(_text(r["email"])), " ", t, flags=re.I)
    t = re.sub(r"[\w.+-]*@mail-demo\.example", " ", t, flags=re.I)
    for s in [r["candidate_name"], r["city"], r["highest_education"]]:
        if _text(s):
            t = _remove(t, _text(s))
    for part in str(r["candidate_name"]).split():
        if len(part) > 1:
            t = _remove(t, part)
    t = re.sub(r"(?i)\btier\s*[-:]?\s*\d\b(\s+institutions?)?", " ", t)
    t = t.replace("@", " ")
    return re.sub(r"\s+", " ", t)


def _years(text):
    m = re.search(r"(\d+(?:\.\d+)?)\s+years of experience", text, flags=re.I)
    if m:
        return float(m.group(1))
    parts = re.findall(r"\((\d+(?:\.\d+)?)\s*yrs\)", text, flags=re.I)
    return sum(map(float, parts)) if parts else np.nan


class Screener:
    def __init__(self, resumes, jobs, version=2):
        self.version = version
        self.jobs = jobs.set_index("job_id")
        self.req = {j: _split(s) for j, s in zip(jobs["job_id"], jobs["required_skills"])}
        self.nice = {j: _split(s) for j, s in zip(jobs["job_id"], jobs["nice_to_have_skills"])}
        self.vocab = sorted({s for d in (self.req, self.nice) for L in d.values() for s in L}, key=len, reverse=True)

        res = resumes.copy()
        res["clean"] = res.apply(lambda r: anonymise(r, version), axis=1)
        self.res = res.set_index("resume_id")
        self.found = self.res["clean"].map(self._find)
        self.years = self.res["clean"].map(_years)

        job_text = (jobs["description_text"] + " " + jobs["required_skills"].str.replace(";", " ")).tolist()
        tf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        tf.fit(self.res["clean"].tolist() + job_text)
        s = cosine_similarity(tf.transform(self.res["clean"]), tf.transform(job_text))
        self.sim = pd.DataFrame(s / s.max(), index=self.res.index, columns=list(jobs["job_id"]))

    def _find(self, text):
        low = text.lower()
        return {s for s in self.vocab
                if re.search(r"(?<![a-z0-9])" + re.escape(s.lower()) + r"(?![a-z0-9])", low)}

    def score_pairs(self, pairs):
        """pairs needs the columns resume_id and job_id. Returns a copy with the score and its parts."""
        rows = []
        for r_id, j_id in zip(pairs["resume_id"], pairs["job_id"]):
            found, req, nice = self.found[r_id], self.req[j_id], self.nice[j_id]
            req_cov = len(found & set(req)) / len(req) if req else 0.0
            nice_cov = len(found & set(nice)) / len(nice) if nice else 0.0
            yrs = self.years[r_id]
            min_exp = max(float(self.jobs.loc[j_id, "min_experience_years"]), 1.0)
            exp = 0.0 if pd.isna(yrs) else min(yrs / min_exp, 1.0)
            sim = float(self.sim.loc[r_id, j_id])
            skill = 0.8 * req_cov + 0.2 * nice_cov
            rows.append((req_cov, nice_cov, sim, exp, W_SKILLS * skill + W_TEXT * sim + W_EXP * exp))
        cols = ["req_cov", "nice_cov", "sim", "exp_score", "score"]
        out = pairs.copy().reset_index(drop=True)
        out[cols] = pd.DataFrame(rows, columns=cols)
        return out


def quality(scored):
    """Top-5 precision against the human shortlist, and Spearman against the human score."""
    hits = n = 0
    for _, g in scored.groupby("job_id"):
        top = g.sort_values("score", ascending=False, kind="stable").head(5)
        hits += int((top["shortlist"] == "Y").sum())
        n += len(top)
    rho = scored[["score", "human_suitability_score"]].corr(method="spearman").iloc[0, 1]
    return round(hits / n, 3), round(float(rho), 3)