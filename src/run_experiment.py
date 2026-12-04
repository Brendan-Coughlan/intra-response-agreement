import argparse
import json
import time
from pathlib import Path

from tqdm import tqdm

from generate import generate_response
from extract import extract_events
from confidence import ConfidenceCalculator
from answer_parser import extract_final_answer, normalize_answer
from event_positions import add_event_positions

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/aime_final_questions.jsonl"
OUTPUT = ROOT / "experiments/aime_medium_final_results.jsonl"


def load_questions():
    with INPUT.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_completed_ids():
    if not OUTPUT.exists():
        return set()

    completed = set()

    with OUTPUT.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("status") == "success":
                completed.add(record["question_id"])

    return completed


def save_result(record):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_question(item):
    question = item["question"]

    gold_answer = normalize_answer(item["gold_answer"])

    record = {
        "question_id": item["question_id"],
        "question": question,
        "gold_answer": gold_answer,
        "status": "started",
    }

    try:
        # 1. Generate reasoning
        generation = generate_response(question)

        record["generation"] = generation

        record["generation_truncated"] = generation["finish_reason"] == "length"

        record["generation_completed"] = generation["finish_reason"] == "stop" and bool(
            generation["final_response"]
        )

        record["methodology_version"] = "segment_weighted_v1"

        reasoning = generation["reasoning"]

        if not reasoning:
            raise ValueError("Missing reasoning trace")

        # 2. Parse final answer
        final_answer = extract_final_answer(generation["final_response"])

        record["final_answer"] = final_answer

        record["final_correct"] = (
            final_answer == gold_answer
            if final_answer is not None and gold_answer is not None
            else None
        )

        # 3. Extract reasoning events
        extraction = extract_events(question, reasoning)

        record["extraction"] = extraction

        if extraction["events"] is None:
            raise ValueError(extraction["parse_error"] or "Extraction failed")

        # 4. Locate reasoning events
        events = add_event_positions(
            extraction["events"],
            reasoning,
            generation.get("reasoning_tokens"),
            segments=extraction["segments"],
        )

        record["positioned_events"] = events

        # 5. Calculate confidence
        calculator = ConfidenceCalculator(
            alpha=1.0, beta=1.0, verification_weight=0.5, require_matched_quotes=True
        )

        history = calculator.process_events(events)

        for snapshot, event in zip(history, events):
            snapshot["estimated_token_position"] = event["estimated_token_position"]

            snapshot["reasoning_fraction"] = event["reasoning_fraction"]

        summary = calculator.get_summary()

        record["confidence_history"] = history
        record["confidence_summary"] = summary

        # 6. Confidence of the actual final answer
        record["final_answer_confidence"] = calculator.get_confidence(final_answer)

        record["final_answer_scores"] = calculator.get_scores(final_answer)

        record["weighted_best_supported_answer"] = calculator.get_best_supported_answer(
            weighted=True
        )

        record["segment_match_rate"] = (
            sum(event["segment_matched"] for event in events) / len(events)
            if events
            else None
        )

        # 7. Evaluate best-supported answer
        best_answer = summary["best_supported_answer"]

        record["best_supported_answer"] = best_answer

        record["best_supported_correct"] = (
            best_answer == gold_answer
            if best_answer is not None and gold_answer is not None
            else None
        )

        record["answers_agree"] = (
            best_answer == final_answer
            if best_answer is not None and final_answer is not None
            else None
        )

        record["accepted_evidence_count"] = sum(
            snapshot["applied"]
            and snapshot["event_type"]
            in {"discovery", "confirmation", "contradiction", "verification"}
            for snapshot in history
        )

        record["rejected_event_count"] = sum(
            snapshot["warning"] is not None for snapshot in history
        )

        record["status"] = "success"

    except Exception as error:
        record["status"] = "error"
        record["error"] = str(error)

    return record


def main(limit):
    questions = load_questions()

    if limit is not None:
        questions = questions[:limit]

    completed = load_completed_ids()

    pending = [item for item in questions if item["question_id"] not in completed]

    print(f"Selected questions: {len(questions)}")
    print(f"Remaining questions: {len(pending)}")

    for item in tqdm(pending):
        record = run_question(item)

        save_result(record)

        if record["status"] == "success":
            tqdm.write(
                f"{record['question_id']} | "
                f"Gold: {record['gold_answer']} | "
                f"Final: {record['final_answer']} | "
                f"Correct: {record['final_correct']} | "
                f"Confidence: "
                f"{record['final_answer_confidence']}"
            )
        else:
            tqdm.write(f"{record['question_id']} | " f"ERROR: {record['error']}")

        time.sleep(0.5)

    print(f"\nResults saved to {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    main(args.limit)
