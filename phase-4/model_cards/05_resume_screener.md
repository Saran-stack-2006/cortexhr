05_resume_screener.md

# Model card: Resume screener (resume-screener-v2)
Where it runs: live API, POST /v1/resume/rank (job id in, ranked resumes out).
Purpose: put resumes that match a job's skills and experience first, so a recruiter reads them first. A person reviews every shortlist.
Data: 185 resumes (160 originals and 25 twin resumes), 10 jobs, 555 human-labelled resume-job pairs.
Method: score = 55% skills (80% required, 20% nice-to-have), 30% text similarity (TF-IDF), 15% years of experience capped at the job's minimum. Name, email, city, education and college tier are removed from the text before scoring. Weights were fixed before I compared with the human labels.
Metrics: top-5 precision 0.94 against 0.169 for random; Spearman 0.84 with the human score. Skills alone 0.92, text alone 0.88, experience alone 0.28 (so I do not rank on years). Agreement with humans by layout: clean 0.87, tables 0.87, two-column 0.83, all-caps 0.76, missing sections 0.70.
Fairness: 25 twin pairs scored against all 10 jobs. Gap 0 in 25 of 25 pairs after masking, and quality did not change (0.94 and 0.84). The raw-text version had gaps in 25 of 25 pairs (largest 0.0037). A zero gap is true by construction and covers only name and college tier. The group comparison with the protected file is in phase-3/evidence.
Limits: the human labels depend only on skills and experience, so 0.94 is optimistic; a school name, a career break or gendered wording can still reach the text; years of experience can disadvantage people with career breaks (15% of the score); resumes with missing sections lose skills.