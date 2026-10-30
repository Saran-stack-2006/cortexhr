from fastapi.testclient import TestClient
from app.main import app

ATT = {"employee_id": "EMP-0001", "scheduled_days": 21, "present_days": 20,
       "avg_hours_worked": 8.5, "late_arrivals": 1}
PAY = {"payroll_item_id": "PI-T1", "employee_id": "EMP-0001", "job_level": 3,
       "monthly_fixed_gross": 100000, "payable_days": 30, "gross_pay": 100000,
       "total_deductions": 2000, "net_pay": 98000}


def client():
    return TestClient(app)


def test_1_health_lists_both_models():
    with client() as c:
        r = c.get("/v1/health")
        assert r.status_code == 200
        assert r.json()["models_loaded"] == ["attendance", "chat", "payroll"]


def test_2_attendance_zero_presence_is_flagged():
    with client() as c:
        r = c.post("/v1/anomaly/attendance", json={**ATT, "present_days": 0, "avg_hours_worked": 0})
        assert r.status_code == 200
        assert r.json()["flagged"] is True
        assert r.json()["reason_code"] == "NO_ATTENDANCE"


def test_3_attendance_bad_input_returns_422():
    with client() as c:
        r = c.post("/v1/anomaly/attendance", json={**ATT, "present_days": 25})
        assert r.status_code == 422


def test_4_payroll_wrong_decimal_has_money_at_risk():
    with client() as c:
        r = c.post("/v1/anomaly/payroll", json={**PAY, "gross_pay": 1000000,
                   "total_deductions": 2000, "net_pay": 998000})
        body = r.json()
        assert r.status_code == 200
        assert body["reason_code"] == "WRONG_DECIMAL"
        assert body["money_at_risk"] > 500000


def test_5_payroll_missing_field_returns_422():
    with client() as c:
        bad = {k: v for k, v in PAY.items() if k != "gross_pay"}
        assert c.post("/v1/anomaly/payroll", json=bad).status_code == 422


def test_6_response_has_official_fields():
    with client() as c:
        body = c.post("/v1/anomaly/payroll", json=PAY).json()
        for field in ["anomaly_score", "flagged", "reason_code", "reason_text",
                      "money_at_risk", "model_version"]:
            assert field in body
        assert 0 <= body["anomaly_score"] <= 1


def test_7_batch_limit_is_enforced():
    with client() as c:
        r = c.post("/v1/anomaly/attendance/batch", json={"rows": [ATT] * 501})
        assert r.status_code == 422


def test_8_batch_scores_many_rows():
    with client() as c:
        r = c.post("/v1/anomaly/attendance/batch", json={"rows": [ATT] * 5})
        assert r.status_code == 200
        assert r.json()["count"] == 5