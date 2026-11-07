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