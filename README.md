# CortexHR: HR attrition, anomaly, chatbot, resume and pay models (AI/ML Developers track)

## Repository layout
- phase-1/  Data audit, feature pipeline, attrition baselines, evaluation, attendance anomaly detector. Holds the shared helpers (05_Starter/cortexhr_helpers.py, features.py) and the data (csv/).
- phase-2/  Payroll error detector, reason codes and money at risk, anomaly API (FastAPI), HR chatbot with a mock HR service (05_Starter/api_skeleton, mock_services).
- phase-3/  Resume ranking, fairness audit, attrition model v2, risk report with SHAP reasons, pay-band recommender, and a small demo app (mini_project).
- phase-4/  To be added after completion.
Each phase folder has its notebooks (05_Starter/notebooks), evidence (screenshots and tables) and reports (the phase PDF).

## How the phases connect
Phase 1 builds the data, the helpers and the leak-free feature pipeline. Phase 2 reuses them for anomaly detection and the chatbot, and serves the models through one API. Phase 3 reuses the pipeline for attrition v2 and applies fairness checks to the resume screener and the pay model. Later phases import the helpers from phase-1/05_Starter, so notebooks outside Phase 1 add that folder to their path in the first cell.

## Reports
phase-1/reports/AIML_Saran_Phase1_Report.pdf, phase-2/reports/AIML_Saran_Phase2_Report.pdf, phase-3/reports/AIML_Saran_Phase3_Report.pdf

## Run it
1. python -m venv .venv, then .venv\Scripts\activate
2. pip install -r phase-1\05_Starter\requirements.txt
3. Notebooks: open them in VS Code and click Run All.
4. API: cd phase-2\05_Starter\mock_services, uvicorn mock_server:app --port 8100; then cd ..\api_skeleton, uvicorn app.main:app --reload; tests: python -m pytest tests -v
5. Demo app: python phase-3\mini_project\app.py

Notes: all data is fictional. Answer-key files from the validation vault are not committed. No passwords or keys are used.
# CortexHR: HR attrition and anomaly models

CortexHR is a set of machine learning tools for HR at Zenith Nova Technologies (part of Aura Workforce, fictional data). It audits HR data for leakage, predicts which employees may leave in the next 12 months, and flags unusual attendance. Scores support human decisions and never replace them.

## Live demo
Not available yet. An API and dashboard are planned for later phases.

## Features
- Data audit with 25 problems found, including leakage columns
- Reusable feature pipeline ("features.py") with no leakage
- Baseline attrition models (Dummy, Logistic, Decision Tree) with stratified 5-fold cross-validation
- Honest evaluation: ROC-AUC, PR-AUC, calibration chart, lift chart, High/Medium/Low risk bands
- Attendance anomaly detector (IsolationForest plus rules): precision 0.482, recall 0.820

## Tech stack
Python 3.12, pandas, NumPy, scikit-learn, matplotlib, Jupyter, Git and GitHub

## Run it locally
1. Clone the repository: "git clone https://github.com/Saran-stack-2006/cortexhr.git"
2. Go into the folder: "cd cortexhr"
3. Create an environment: "python -m venv .venv"
4. Activate it: ".venv\Scripts\activate"
5. Install packages: "pip install -r 05_Starter/requirements.txt"
6. Open the notebooks in "05_Starter/notebooks" and click "Run All"

## Architecture (diagram)
raw CSV data -> "Cleaner" (drop leaks, fix errors) -> imputer, scaler, one-hot encoder -> model -> scores -> risk bands

## How I verified it works
- Leakage proof: AUC 1.0 for exit columns, honest columns 0.39 to 0.60
- 3-row pipeline test: shape (3, 127), 0 NaNs, target never an input
- Logistic ROC-AUC 0.706 against a benchmark of 0.713
- Anomaly detector measured against hidden labels that were never used for training
- Evidence screenshots are in the "evidence" folder

## Limitations and what I would do next
- The risk score is not a probability (the calibration curve sits below the perfect line)
- The attendance detector misses LATE_SPIKE (recall 0.10), so a per-employee comparison is planned
- Next: payroll outlier detector, reason codes, money at risk, and an API


## Run the API
1. cd 05_Starter\api_skeleton
2. uvicorn app.main:app --reload
3. Open http://127.0.0.1:8000/docs, or call it with curl:

curl.exe -s http://127.0.0.1:8000/v1/health
curl.exe -s -X POST http://127.0.0.1:8000/v1/anomaly/attendance -H "Content-Type: application/json" -d @examples/attendance.json
curl.exe -s -X POST http://127.0.0.1:8000/v1/anomaly/payroll -H "Content-Type: application/json" -d @examples/payroll.json
curl.exe -s -i -X POST http://127.0.0.1:8000/v1/anomaly/attendance -H "Content-Type: application/json" -d @examples/bad.json

Run the tests: python -m pytest tests -v   (8 pass)

Models are loaded once at startup (see models_loaded in /v1/health) and versioned, for example payroll-rules-iforest-1.0.
Batch endpoints accept at most 500 rows per call (more returns 422), so one huge request cannot block other users.
Limit: payroll rules that compare with a person's own history (missed PF or tax, salary jump, role mismatch, double payment) only run if the caller sends the history fields. Without them those rules stay quiet.
Difference from the notebook: MODEL_UNUSUAL uses the typical gross if the caller sends it, otherwise the expected pay.

Batch endpoint: I set a limit of 500 rows per call. A larger request would use a lot of memory and delay other callers, so for bigger jobs the caller sends several batches. Every row is validated with the same rules as a single call, and one bad row makes the whole call return 422 with the row position, so a caller does not get partly wrong results.

## Chatbot
POST /v1/chat takes {"message": "...", "session_id": "...", "user_role": "EMPLOYEE"} and returns the intent and a reply.
Model: TF-IDF (words plus character pieces) with logistic regression, 33 intents, test accuracy 0.826.
Below a confidence of 0.5 the bot says it is not sure and gives the HR contact. Questions about another person's pay are always refused.
Questions that need live records (leave balance, payslip) are answered with a polite "cannot reach the HR system yet" until Task 10.
curl: curl.exe -s -X POST http://127.0.0.1:8000/v1/chat -H "Content-Type: application/json" -d "{\"message\": \"when is salary paid\", \"session_id\": \"s1\"}"


## Chatbot with memory and permissions (Task 10)
Start the mock HR system first: cd 05_Starter\mock_services, then uvicorn mock_server:app --port 8100
(ports 9000 and 9001 were unavailable on my machine; the address is the MOCK_URL setting, default http://127.0.0.1:8100)
Then start the API as before. Send the user in a header; the role is looked up from the user, not taken from the message:
curl.exe -s -X POST http://127.0.0.1:8000/v1/chat -H "X-Demo-User: EMP-0188" -H "Content-Type: application/json" -d "{\"message\": \"show my payslip\", \"session_id\": \"s1\"}"
Run all tests (the mock must be running): python -m pytest tests -v   (34 pass)
Limits: attrition, payroll-flag, salary-band and headcount questions return the right intent but a polite "not connected yet" reply, because the mock has no such calls.

## HR Desk Lite (mini project)
A small local app that shows an attrition risk lookup (from the Task 14 report) and a pay-band range (from paybands-v1).
Run: python 05_Starter\mini_project\app.py, then open http://127.0.0.1:7860
Limits: fictional data, runs only on this computer (never use share=True with employee data), and every answer says it needs human review.
The pay range uses the role's latest pay band and the latest market index in the training data, and does not use gender or career gap.

## Live API (Task 17)
Live address: https://cortexhr-sfbz.onrender.com  (docs at /docs, demo page at /)
Endpoints (all under /v1): health; attrition/risk/{employee_id}; anomaly/attendance and anomaly/payroll (plus /batch); chat; resume/rank; payband and payband/roles; forecast.
Key: the endpoints that touch employee or candidate data need an X-API-Key header. The key is the environment variable CORTEX_API_KEY on the host and is not in the repository. Health, pay band and forecast are public.
Hosting: Render (free plan, 512 MB, 0.1 CPU, sleeps after 15 minutes). Reason: ### Hosting Decision – Render Free

I selected Render Free for deploying the CortexHR application because it is an academic demonstration project that uses fictional HR data.

The plan provides 512 MB RAM, 0.1 CPU and 500 build minutes per month in the free workspace, with no monthly hosting charge.

The main limitations are automatic sleeping after 15 minutes of inactivity and limited computing resources. Since this project is intended for demonstration and evaluation, these limitations are acceptable.

I will monitor memory usage and API performance after deployment. If the application exceeds the available resources, I will consider upgrading to a suitable paid plan.
Smoke test: set CORTEX_API_KEY, then python phase-4/release/smoke_test.py https://cortexhr-sfbz.onrender.com
Limits: the first call after a sleep takes about a minute; the forecast is served from the saved CSV (re-run the Task 16 notebook to refresh it); chat sessions are kept in memory and are lost on a restart.

What breaks first under 100 simultaneous callers? My guess was:CPU capacity would become the bottleneck first, causing response times to increase under 100 simultaneous callers. The test showed that nothing failed: all 100 calls returned 200. What changed was speed. On my laptop the 100 calls finished in 1.0 s (median 0.58 s). On the live free instance they finished in 5.2 s, and the median (5.15 s) was almost the same as the slowest (5.24 s), so every call waited in one queue and was answered at about the same time. The limit is CPU (the free plan gives 0.1 CPU), not memory (about 150 MB used of 512 MB). I tested only the cheap pay-band endpoint. Attrition scoring took 1.3 s for one call, so 100 simultaneous calls to it would queue far longer. Chat sessions are kept in memory and are lost when the service restarts or sleeps.
## Hosting
Hosting: Render, free plan (512 MB RAM, 0.1 CPU, sleeps after 15 idle minutes).
Why: the whole service used about 150 MB (Task Manager; Render metrics: 150 MB), so it fits in 512 MB. It deploys straight from the GitHub repository, needs no disk, and costs nothing for a demo on fictional data. All 13 smoke checks pass on the live address.
What it costs me: the first call after a sleep takes about a minute, and 100 simultaneous calls took 5.2 s against 1.0 s on my laptop, so CPU is the limit.
If real users depended on it: I would move to the Starter plan (about $7 a month, check the price on the day). It removes the sleep and gives 0.5 CPU, which should cut the queueing. It has the same 512 MB, so it would not help if memory were the problem. It is not a cure for 100 simultaneous heavy calls either.   what i fill

## Live API (Task 17)
## Live URL:  https://cortexhr-sfbz.onrender.com
### Hosting decision
Hosting: Render Free Plan (512 MB RAM, 0.1 CPU, sleeps after 15 minutes of inactivity).
Why: The service uses approximately 150 MB of memory, fitting within the 512 MB limit. Render deploys directly from GitHub, requires no persistent disk for this demo, and costs nothing.
All 13 smoke checks pass on the live address.
### Performance and limitations
Under 100 simultaneous callers, all 100 requests returned HTTP 200.
- Laptop: 1.0 second total, median 0.58 seconds.
- Live Render: 5.2 seconds total, median 5.15 seconds.
- Main bottleneck: CPU capacity (0.1 CPU), not memory.
- The first request after sleeping takes approximately one minute.
- Heavy endpoints such as attrition scoring may take longer under concurrency.
- Chat sessions are stored in memory and are lost when the service restarts or sleeps.
For real users, I would consider the Render Starter plan (approximately $7/month; verify current pricing). Its 0.5 CPU and removal of sleep should improve response times, but it does not eliminate the limits of concurrent heavy requests.
### Smoke test
Run from the project root:
### bash
python phase-4/release/smoke_test.py https://cortexhr-sfbz.onrender.com

List all deployed "/v1/health" and model endpoints here, using their exact paths and HTTP methods.

## Monitoring (Task 18)
First run (18 Nov 2026): 1 ALERT, 5 WATCH, 2 OK. The ALERT is months_since_last_raise (PSI 2.79; mean 11.0 to 5.0). Tenure's WATCH (PSI 0.21) is expected, since a year passed. Twin gap 0.0 (25 of 25 pairs) and the model's pay gap 0.08% are OK.

Investigation: against the real snapshot only, the PSI for months_since_last_raise is 0.011. Of the 333 employees in both files, 329 show a raise in raises_received and 0 show months falling with no raise recorded. The average 2026 risk score is 0.115 against 0.146 in training. Conclusion: a reference problem.

Why the run is red: the workflow fails when the monitor reports an ALERT, so GitHub emails me. A red scheduled run means "look at the report", not "the job crashed".

Limits: PSI shows that a distribution changed, not why. The reference mixes 383 real rows with 2,000 synthetic ones, and I looked at the real-only reference only after seeing the ALERT.

**New finding – Performance Rating Missing Values**

The last_performance_rating missing rate increased from 7.6% in the reference data to 22.56% in the current 2026 dataset (430 employees).

I investigated whether missing ratings are related to employee tenure using "tenure_months".

- Employees who joined within the last 12 months: 100
- Recent joiners with missing ratings: 97 (97%)
- Employees with more than 12 months of tenure: 330
- Older employees with missing ratings: 0 (0%)

Conclusion: Missing performance ratings are strongly concentrated among recent joiners. This suggests that employees who joined within the last year may not yet have received a formal performance review. This is a likely explanation for the increased missing values and contributes to the "last_performance_rating" PSI WATCH (0.204). Further validation with HR review-cycle records is needed to confirm the reason.

## Console (Task 19)#
Which tab would a real HR manager use first? The Attrition risk tab, because the manager's first question is "who should I talk to?". It is the first tab, the page title says "Start with the Attrition risk tab", and the example ids are shown. The Forecast tab is the second choice, for planning. In the stranger test, I found it without help.

**Architecture**

``mermaid
flowchart LR
    DATA["Fictional HR data (CSV)"] --> AUDIT["Phase 1: audit and leak-free feature pipeline"]
    AUDIT --> ATT["Attrition v2 (LightGBM)"]
    AUDIT --> ANOM["Attendance and payroll detectors"]
    DATA --> CHAT["Chatbot (TF-IDF and dialogue logic)"]
    DATA --> RES["Resume screener"]
    DATA --> PAY["Pay-band recommender"]
    DATA --> FC["Headcount forecast"]
    ATT & ANOM & CHAT & RES & PAY & FC --> API["One live API on Render (/v1, API key)"]
    MOCK["Mock HR system (inside the API)"] --> API
    API --> CON["Insights Console (Gradio)"]
    API --> MON["Monitor: drift and fairness (GitHub Actions, daily)"]
    MON -->|"report JSON"| API
    CON --> HR["HR person reviews every output"]
``