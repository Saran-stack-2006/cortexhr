Date: 19 Oct 2026

Done today: Completed Task 1. Set up my workspace (Python 3.12, Git, VS Code, virtual environment, private GitHub repository cortexhr). Audited the attrition dataset and found 25 problems, including 5 leakage columns (exit_date, exit_reason, exit_interview_done, fnf_settlement_amount, resignation_date) and a second label, voluntary_left_within_12m. Proved the leakage with AUC 1.0. Showed that an "always stay" model gets 0.854 accuracy but 0.0 recall. Compared my audit with the answer key and found I had missed 13 inconsistent city spellings and one salary typo.

Doing next: Task 2, the reusable feature pipeline.

Blocked by: Git was not recognised in Command Prompt. I fixed it by adding Git to PATH.

One thing I learned: A column that holds information from after the outcome gives a perfect score that means nothing, so I must check for leakage before modelling.


Date: 20 Oct 2026

Done today: Completed Tasks 2, 3, 4 and 5. Task 2: built features.py with a Cleaner and build_pipeline() (drops leaks, fixes audit problems, adds the raise_gap_ratio feature, imputes, scales and one-hot encodes). The 3-row test gave shape (3, 127) with 0 NaNs and the target never used as input. Task 3: trained Dummy, Logistic and Decision Tree baselines with stratified 5-fold cross-validation (Dummy ROC-AUC 0.499, Logistic 0.706 against a benchmark of 0.713, Tree depth 4 0.640 against 0.650). The unlimited tree scored 1.0 on training data but 0.559 in cross-validation, which is overfitting. Task 4: evaluated the model with PR-AUC, a calibration chart, a lift chart and High/Medium/Low risk bands (High band holds 21% of leavers, lift 2.07x) and wrote the manager note. Task 5: built an attendance anomaly detector with IsolationForest plus rules (precision 0.482, recall 0.820, above the 0.403 / 0.593 baseline). LATE_SPIKE was the hardest type (recall 0.10). I also finished the Phase 1 mini challenge in 2 min 21 s.

Doing next: Write and submit the Phase 1 report, then start Task 6 (payroll outlier detector).

Blocked by: None

One thing I learned: Cross-validation and pipelines prevent data leakage because imputers and scalers are fitted on training rows only, inside each fold. Anomaly detectors are never trained on labels, which are used only to measure precision and recall.

Date: 27 Oct 2026

Done today: Completed Task 6. Built a payroll error detector with 9 rules (duplicates, zero or negative pay, wrong decimal, missed PF or TDS, overtime spike, role mismatch, one-off salary jump) plus an IsolationForest on 8 ratio features. I committed everything before opening the labels. Combined result: precision 0.305, recall 0.84 against the baseline 0.217 and 0.400. Rules alone gave precision 0.622. The model caught no error that the rules missed. STALE_SALARY was not caught (0 of 12).

Doing next: Task 7, explaining each flag in plain words with reason codes and money at risk.

Blocked by: None

One thing I learned: Finance teams trust rules they can read. A rule that compares a payslip with the same person's own history caught what a model on single rows missed.

Date: 28 Oct 2026

Done today: Completed Task 7. Gave all 275 payroll flags a reason code, a plain sentence and money at risk, in the same 12 columns as the official sample, ranked by money at risk. Fixed a bug where ZERO_PAY rows were labelled WRONG_DECIMAL (ZERO_PAY is now 5 and WRONG_DECIMAL 15). Tested the top 20 rows with a friend and saved their feedback.

Doing next: Task 8, packaging the detectors as a service other systems can call.

Blocked by: None

One thing I learned: A flag with no reason gets ignored. 140 of the 275 flags have no readable rule (MODEL_UNUSUAL), so their money at risk is only an upper estimate, which is a real limitation.

Date: 28 Oct 2026

Done today: Completed Tasks 7 and 8. Task 7: gave all 275 payroll flags a reason code, a plain sentence and money at risk in the 12 columns of the official sample, ranked by money. Fixed a bug where ZERO_PAY rows were labelled WRONG_DECIMAL. Task 8: saved both detectors with joblib and built a FastAPI service with attendance and payroll endpoints and batch endpoints limited to 500 rows. Models load once at startup. 8 tests pass, including 422 checks. Tested with curl.

Doing next: Task 9, the HR chatbot (language skill for the same project).

Blocked by: None

One thing I learned: Validation at the door matters. Pydantic rejects bad input with a clear 422, so the model never sees nonsense like more days present than scheduled.

Date: 30 Oct 2026

Done today: Completed Task 9. Built an intent chatbot: cleaned the text, TF-IDF (words plus character pieces) with logistic regression on 33 intents. Test accuracy is 0.826 (cross-validation on training data said 0.992, which is too optimistic because training messages share templates). Chose the confidence limit of 0.5 from training data, not the test set. FAQ questions are answered from hr_faq, questions about another person's pay are refused, and low-confidence messages get a polite "I am not sure" with the HR contact. Added POST /v1/chat to the API. 14 tests pass.

Doing next: Task 10, names, dates, memory and permissions for the chatbot.

Blocked by: None

One thing I learned: A model can look excellent on training data and weaker on new phrasing. Most wrong answers had low confidence, so the fallback caught them, but a few were wrong and confident, which a fallback cannot catch.

Date: 4 to 5 Nov 2026

Done today: Completed Tasks 11, 12 and 13. Task 11: built a resume ranker (skills, text similarity and capped experience) with top-5 precision 0.94 against human shortlists, and explained 5 misranks. Task 12: tested it with 25 twin resume pairs. Masking the name, email and college tier made the gap exactly 0 in all 25 pairs and ranking quality did not change. Task 13: built a LightGBM attrition model v2. The nested score is 0.716 against 0.706 for my baseline, which is within the noise, but the top 10% is better (precision 0.382 against 0.307) and the probabilities are better calibrated. Saved as attrition-v2.

Doing next: Task 14, explaining each attrition prediction.

Blocked by: None

One thing I learned: A small gain needs a second look. The best score in my tuning log (0.736) was optimistic, and the honest nested score was 0.716.

Date: 6 Nov 2026

Done today: Completed Tasks 14 and 15 and wrote the Phase 3 report. Task 14: scored all 430 employees with the attrition v2 model and gave each one a risk band and 3 plain-English reasons using SHAP. I read 10 rows aloud and fixed 6 wording problems, for example "Lower attendance (96%)" contradicted itself. Every row says it needs human review. Task 15: built a pay-band recommender that gives a range, not one number. The linear model has MAE 54,008 against 115,413 for the average-by-role baseline, and 80% of real offers fall inside the range. Like with like, past offers to women were 1.4% lower than to men, and my model's recommendations differed by only 0.05%, because it uses neither gender nor career gap. Pushed all code, notebooks and evidence to GitHub.

Doing next: Phase 4, workforce forecasting and putting the models behind one API.

Blocked by: None

One thing I learned: History carries gaps. Offers to women were lower in the data, and a model that matched the history would repeat it, so I tested the gap and left out the inputs that act as stand-ins for gender.

Date: 16 Nov 2026

Done today: Completed Task 16. Built a 6-month forecast of headcount and exits with an 80% range, for the company total and 10 departments. The model is a statsmodels SARIMAX with yearly seasonality and event columns (the COVID hiring freeze, hiring drives, appraisal cycle). I compared it with a same-month-last-year baseline by hiding the last 6 months: on company headcount the model's average error was 3.1 against 10.7. Over four 6-month windows it beat the baseline in 11 of 12 series. The 80% range held only 61% of actual values, so my range is too narrow, and I wrote that down instead of hiding it. The output has the same columns as the sample forecast file.

Doing next: Task 17, putting all the models behind one live API.

Blocked by: None

One thing I learned: a forecast range can look reassuring and still be wrong. I only found that mine was too narrow because I counted how often the real values fell inside it.

Date: 18 Nov 2026

Done today: Completed Task 17. Put the attrition, anomaly, chatbot, resume, pay-band and forecast models behind one versioned API and deployed it from my GitHub repository to Render at https://cortexhr-sfbz.onrender.com. All 7 models load once at startup, and the API key comes from an environment variable, not from a file. The smoke test passes 13 of 13 checks on my laptop and on the live address, and the demo page passed from my phone. A test with 100 callers at once finished in 1.0 s on my laptop and 5.2 s on the free live instance, with no errors. The limit is CPU, not memory. Wrote down the hosting choice and why.

Doing next: Task 18, a monitor for data drift and fairness.

Blocked by: None

One thing I learned: going live shows things a laptop hides. The service ran fine on my machine and was about five times slower on the free host, and a key I typed into a command was visible in a screenshot, so I treated it as leaked and replaced it.

Date: 19 Nov 2026 – Day 19

Task 18 – Drift and Fairness Monitor
- Built the drift and fairness monitoring system.
- Implemented PSI checks for 8 features.
- Added twin-resume gap and pay-gap tests.
- Configured GitHub Actions for daily execution at 02:30 UTC.
- Integrated the monitoring report with GET /v1/monitoring.
- Results: 1 ALERT, 5 WATCH, 2 OK.
- Twin-resume gap: 0.0 across 25 pairs.
- Model pay gap: 0.08%.

Task 19 – Insights Console
- Started working on the Insights Console.
- Planned the dashboard structure for displaying important HR and AI/ML insights.
- Prepared to integrate model metrics, drift alerts, fairness results, and monitoring reports.
- Next, complete the implementation and test the dashboard.

Doing next:
- Investigate the months_since_last_raise drift alert.
- Confirm the first scheduled monitoring run.
- Complete and test Task 19 – Insights Console.

Blocked by: None.

One thing I learned: A red workflow run can indicate either a technical failure or a monitoring alert. Separating these statuses makes monitoring results easier to understand.

Date: 20 Nov 2026

Done today: Completed Task 20. Wrote a model card for each of the 7 models (purpose, data, method, metrics, fairness, limits), drew the architecture diagram, and wrote a final audit script that checks the claims in the model cards against the live service. Wrote RELEASE_NOTES.md and tagged v1.0.0. Started the final challenge on its own branch: a fairness check of the attrition scores by gender and age band. Wrote the Phase 4 report, the consolidated report and recorded the demo video.

Doing next: finish the final challenge, submit the reports and the Google Form.

Blocked by: None

One thing I learned: writing the limits first made the model cards more honest than my notebooks. The attrition model's gain was within the noise, and I would not release it until the drift ALERT is explained.



