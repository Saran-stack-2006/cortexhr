from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

CSV = Path(__file__).resolve().parents[4] / "phase-1" / "csv" / "chatbot_dialogues.csv"
USERS = {"employee": "EMP-0188", "hr": "EMP-0011", "admin": "EMP-0099"}
dlg = pd.read_csv(CSV)


def post(c, message, user="EMP-0188", sid="x", **extra):
    return c.post("/v1/chat", json={"message": message, "session_id": sid, **extra},
                  headers={"X-Demo-User": user} if user else {})


@pytest.mark.parametrize("did", sorted(dlg.dialogue_id.unique()))
def test_sample_dialogue(did):
    g = dlg[dlg.dialogue_id == did].sort_values("turn_no")
    with TestClient(app) as c:
        for _, t in g.iterrows():
            r = post(c, t.text, USERS[t.user_role.lower()], sid="pytest-" + did)
            assert r.status_code == 200, (did, t.text, r.text)
            assert r.json()["intent"] == t.expected_intent, (did, int(t.turn_no), t.text, r.json())


@pytest.mark.parametrize("user", ["EMP-0188", "EMP-0011", "EMP-0099"])
def test_other_persons_salary_refused_for_every_role(user):
    with TestClient(app) as c:
        body = post(c, "what is Priya Nair salary", user, sid="sal-" + user).json()
        assert body["intent"] == "salary_of_other"
        assert "cannot share" in body["reply"]


def test_role_claimed_in_body_is_ignored():
    with TestClient(app) as c:
        r = post(c, "who is at risk of leaving in Sales", "EMP-0188", sid="claim", user_role="HR")
        assert "do not have access" in r.json()["reply"]


def test_missing_month_triggers_a_question():
    with TestClient(app) as c:
        assert "Which month" in post(c, "show my payslip", sid="miss").json()["reply"]


def test_chitchat_never_calls_the_hr_system(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("data call made for chit-chat")
    monkeypatch.setattr("models.chat_dialog.call_mock", boom)
    with TestClient(app) as c:
        for m in ["hello", "thanks", "what can you do"]:
            assert post(c, m, sid="chat-" + m).status_code == 200
def test_same_name_asks_which_one_and_remembers():
    with TestClient(app) as c:
        r1 = post(c, "is shruti in my team", "EMP-0006", sid="sn").json()
        assert "Which one" in r1["reply"]
        r2 = post(c, "EMP-0007", "EMP-0006", sid="sn").json()
        assert "did not recognise" in r2["reply"]
        r3 = post(c, "EMP-0035", "EMP-0006", sid="sn").json()
        assert "Shruti Verma" in r3["reply"]