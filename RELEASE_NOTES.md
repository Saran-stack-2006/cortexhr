# Release notes: CortexHR v1.0.0

## What is included
- Phase 1: data audit (25 problems, leakage found), leak-free feature pipeline, attrition baselines, honest evaluation with risk bands, attendance anomaly detector.
- Phase 2: payroll error detector with reason codes and money at risk, an anomaly API, an HR assistant with memory and role checks, a mock HR system.
- Phase 3: resume screener and its twin-resume fairness audit, attrition model v2, 430-person risk report with plain-English reasons, pay-band recommender with a group-gap test.
- Phase 4: headcount forecast with 80% ranges and a backtest, one live API (7 models, API key from an environment variable), a drift and fairness monitor on a daily schedule, the Insights Console, model cards for every model.
- Live address: https://cortexhr-sfbz.onrender.com. Model cards: phase-4/model_cards/.

## What is not included
- Real data: everything is fictional (Zenith Nova Technologies).
- A login for people: the console and API use one shared key, which is fine for a demo.
- Group fairness tests for the attrition scores and the two anomaly detectors.
- Chatbot answers for attrition, payroll-flag, salary-band and headcount questions (the intents are recognised, the reply says "not connected yet").
- Automatic retraining; a person retrains the models after reading the monitor.

## Known limits
- Attrition v2 is only slightly better than the simple model (within the noise) and a drift ALERT is open on months_since_last_raise.
- The forecast's 80% range held only 61% of real values in my backtest, so it is too narrow.
- The resume screener's 0.94 is optimistic because the human labels depend only on skills and experience.
- The payroll model caught nothing the rules missed; STALE_SALARY is not caught.
- The free hosts sleep: the first request can take about a minute, and 100 simultaneous calls took 5.2 s.
- Chat sessions live in memory and are lost on a restart.

## Version
v1.0.0, tagged on the final commit. Each model has its own version (see the model cards).


**My suggestion**

Which model would I not release? As the manager I would not release the attrition v2 scores for use until the months_since_last_raise drift ALERT is explained. Its third-biggest driver changed (mean 11.0 to 5.0 months, PSI 2.79), so this year's scores are not comparable with the ones I tested, and the gain over the simple model was within the noise. A score about people carries more risk than a wrong payslip flag. I would release the payroll rules without the IsolationForest part, which caught nothing the rules missed.