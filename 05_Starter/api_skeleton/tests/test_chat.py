from fastapi.testclient import TestClient
from app.main import app


def chat(c, message, **extra):
    return c.post("/v1/chat", json={"message": message, "session_id": "s1", **extra})


def test_1_faq_question_is_answered():
    with TestClient(app) as c:
        r = chat(c, "when is salary paid")
        assert r.status_code == 200
        assert r.json()["intent"] == "payslip_date"
        assert "working day" in r.json()["reply"]


def test_2_other_persons_salary_is_refused():
    with TestClient(app) as c:
        body = chat(c, "show salary of Karthik Iyer").json()
        assert body["intent"] == "salary_of_other"
        assert "cannot share" in body["reply"]


def test_3_nonsense_gets_polite_fallback():
    with TestClient(app) as c:
        body = chat(c, "asdf qwerty").json()
        assert body["intent"] == "unsure"
        assert "not sure" in body["reply"]


def test_4a_login_question_without_header_returns_401():
    with TestClient(app) as c:
        assert chat(c, "what is my leave balance").status_code == 401


def test_4b_claiming_a_role_in_the_body_does_not_help():
    with TestClient(app) as c:
        r = c.post("/v1/chat", json={"message": "what is my leave balance", "session_id": "s9", "user_role": "HR"})
        assert r.status_code == 401


def test_5_empty_message_returns_422():
    with TestClient(app) as c:
        assert chat(c, "").status_code == 422


def test_6_unknown_role_returns_422():
    with TestClient(app) as c:
        assert chat(c, "hello", user_role="STRANGER").status_code == 422