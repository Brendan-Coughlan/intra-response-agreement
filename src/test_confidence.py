import json
from pathlib import Path

from confidence import ConfidenceCalculator

ROOT = Path(__file__).resolve().parent.parent

input_path = ROOT / "experiments/test_result.json"

result = json.loads(
    input_path.read_text(encoding="utf-8")
)

events = result["extraction"]["events"]

if events is None:
    raise ValueError("Event extraction failed")

calculator = ConfidenceCalculator(
    alpha=1.0,
    beta=1.0
)

history = calculator.process_events(events)
summary = calculator.get_summary()

print("===== CONFIDENCE HISTORY =====")

for snapshot in history:
    print(json.dumps(snapshot, indent=2))

print("\n===== FINAL SUMMARY =====")

print(json.dumps(summary, indent=2))

result["confidence_history"] = history
result["confidence_summary"] = summary

output_path = (
    ROOT / "experiments/test_confidence_result.json"
)

output_path.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print(f"\nSaved results to {output_path}")