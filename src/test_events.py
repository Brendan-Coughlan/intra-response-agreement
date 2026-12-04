
from confidence import ConfidenceCalculator

events = [
    {
        "event_type": "discovery",
        "method_id": "method_1",
        "candidate_answer": "42"
    },
    {
        "event_type": "confirmation",
        "method_id": "method_2",
        "candidate_answer": "42"
    },
    {
        "event_type": "contradiction",
        "method_id": "method_3",
        "candidate_answer": "36"
    },
    {
        "event_type": "repetition",
        "method_id": "method_1",
        "candidate_answer": "42"
    },
    {
        "event_type": "retraction",
        "invalidated_method_id": "method_3"
    },
    {
        "event_type": "confirmation",
        "method_id": "method_4",
        "candidate_answer": "42"
    }
]

expected = [
    2 / 3,
    3 / 4,
    3 / 5,
    3 / 5,
    3 / 4,
    4 / 5
]

calculator = ConfidenceCalculator()

history = calculator.process_events(events)

for snapshot, expected_score in zip(history, expected):
    actual = snapshot["confidence"]

    print(
        f"{snapshot['event_type']:15s} "
        f"Answer: {snapshot['best_supported_answer']} "
        f"Confidence: {actual:.4f}"
    )

    assert abs(actual - expected_score) < 1e-9

print("\nAll confidence tests passed.")