"""Run against a local Nemotron 3.5 Decision server on port 1234."""

import json
from urllib.request import Request, urlopen

URL = "http://127.0.0.1:1234/v1/systemone"
QUESTIONS = {
    "intent": {
        "type": "choice",
        "instructions": "Classify the customer request.",
        "criteria": {
            "refund": "Return a payment",
            "billing": "Explain an invoice",
            "other": None,
        },
    },
    "cancel": {
        "type": "noul",
        "instructions": "Does the customer want to cancel their subscription?",
    },
    "urgency": {
        "type": "score",
        "instructions": "Rate the urgency.",
        "criteria": ["low", "medium", "high"],
    },
}


def decide(questions, set_size):
    payload = {
        "model": "default",
        "state": {"message": "Please refund my last payment."},
        "questions": questions,
        "set_size": set_size,
    }
    request = Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request) as response:
        return json.load(response)


if __name__ == "__main__":
    for size in (1, len(QUESTIONS)):
        print(json.dumps(decide(QUESTIONS, size), indent=2))
