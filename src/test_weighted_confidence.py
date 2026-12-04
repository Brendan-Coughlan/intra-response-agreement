from confidence import ConfidenceCalculator

events = [
    {
        "event_type": "discovery",
        "method_id": "method_1",
        "candidate_answer": "42"
    },
    {
        "event_type": "verification",
        "method_id": "method_2",
        "parent_method_id": "method_1",
        "candidate_answer": "42"
    },
    {
        "event_type": "confirmation",
        "method_id": "method_3",
        "candidate_answer": "42"
    },
    {
        "event_type": "contradiction",
        "method_id": "method_4",
        "candidate_answer": "36"
    },
    {
        "event_type": "repetition",
        "candidate_answer": "42"
    },
    {
        "event_type": "retraction",
        "invalidated_method_id": "method_4"
    },
    {
        "event_type": "retraction",
        "invalidated_method_id": "method_1"
    }
]

expected = [
    (1.0, 2/3, 2/3),
    (1.0, 2/3, 2.5/3.5),
    (1.0, 3/4, 3.5/4.5),
    (2/3, 3/5, 3.5/5.5),
    (2/3, 3/5, 3.5/5.5),
    (1.0, 3/4, 3.5/4.5),
    (1.0, 2/3, 2/3)
]

calculator = ConfidenceCalculator()

for index, event in enumerate(events):
    calculator.process_event(event)

    scores = calculator.get_scores("42")

    actual = (
        scores["raw_agreement"],
        scores["strict_agreement"],
        scores["weighted_agreement"]
    )

    for value, target in zip(actual, expected[index]):
        assert abs(value - target) < 1e-9

    print(
        f"{event['event_type']:15} | "
        f"Raw: {actual[0]:.4f} | "
        f"Strict: {actual[1]:.4f} | "
        f"Weighted: {actual[2]:.4f}"
    )

assert "method_1" not in calculator.active_methods
assert "method_2" not in calculator.active_methods

print("\nAll confidence tests passed.")