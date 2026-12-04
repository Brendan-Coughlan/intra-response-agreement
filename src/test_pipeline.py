import json
from pathlib import Path

from generate import generate_response
from extract import extract_events

ROOT = Path(__file__).resolve().parent.parent

question = (
    "Find the remainder when "
    "2^10 is divided by 7."
)

print("Generating response...")

generation = generate_response(question)

print("\n===== REASONING =====")
print(generation["reasoning"])

print("\n===== FINAL RESPONSE =====")
print(generation["final_response"])

print("\nExtracting reasoning events...")

extraction = extract_events(
    question,
    generation["reasoning"]
)

print("\n===== EXTRACTED EVENTS =====")
print(json.dumps(
    extraction["events"],
    indent=2
))

if extraction["parse_error"]:
    print("\n===== PARSE ERROR =====")
    print(extraction["parse_error"])

    print("\n===== RAW OUTPUT =====")
    print(extraction["raw_output"])

result = {
    "question_id": "test_001",
    "question": question,
    "gold_answer": "2",
    "generation": generation,
    "extraction": extraction
}

output = ROOT / "experiments/test_result.json"
output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print(f"\nResult saved to {output}")
