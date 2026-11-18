import re
from sklearn.metrics.pairwise import cosine_similarity

TYPOS = {"laeve": "leave", "slaary": "salary", "thnaks": "thanks", "urgenlty": "urgently"}


def clean(t):
    t = str(t).lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return " ".join(TYPOS.get(w, w) for w in t.split())


def _faq_answer(bundle, message, min_sim=0.25):
    s = cosine_similarity(bundle["faq_vec"].transform([clean(message)]), bundle["faq_mat"])[0]
    i = int(s.argmax())
    return bundle["faq"][i]["answer"] if s[i] >= min_sim else None


def reply(bundle, message, role="EMPLOYEE"):
    resp = {r["intent"]: r for r in bundle["responses"]}
    contact = resp["who_to_contact"]["response_template"]
    model = bundle["model"]

    p = model.predict_proba([clean(message)])[0]
    k = int(p.argmax())
    intent, conf = str(model.classes_[k]), float(p[k])

    def out(i, text):
        return {"intent": i, "reply": text, "slots": {}}

    if conf < bundle["threshold"]:
        return out("unsure", "I am not sure I understood that. " + contact)

    row = resp[intent]
    if intent == "salary_of_other":
        return out(intent, "I cannot share another person's pay. Please contact HR if you have a valid reason.")

    allowed = str(row["allowed_roles"])
    if allowed != "ALL" and role not in allowed.split(","):
        return out(intent, "You do not have access to this information. " + contact)

    call = row["backend_or_service_call"]
    if isinstance(call, str) and call.startswith("faq:"):
        return out(intent, _faq_answer(bundle, message) or row["response_template"])
    if isinstance(call, str):
        return out(intent, "That needs your records from the HR system, which I cannot reach yet. " + contact)
    return out(intent, row["response_template"])