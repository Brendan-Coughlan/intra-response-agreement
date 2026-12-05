import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "experiments/aime_medium_final_results.jsonl"
OUTPUT = ROOT / "experiments/evaluation"

METRICS = [
    "raw_agreement",
    "strict_agreement",
    "weighted_agreement"
]

def load_results(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        raise ValueError("No experimental records found.")

    question_ids = [record["question_id"] for record in records]

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate question IDs found in records.")

    return records

def build_response_dataframe(records):
    rows = []

    for record in records:
        generation = record.get("generation") or {}
        extraction = record.get("extraction") or {}
        extraction_usage = extraction.get("usage") or {}
        scores = record.get("final_answer_scores") or {}
        confidence = record.get("confidence_summary") or {}
        history = record.get("confidence_history") or []

        discovery_positions = [
            event["reasoning_fraction"]
            for event in history
            if event.get("event_type") == "discovery"
            and event.get("applied")
            and event.get("reasoning_fraction") is not None
        ]

        reasoning = generation.get("reasoning") or ""
        reasoning_tokens = generation.get("reasoning_tokens")

        if reasoning_tokens is not None and reasoning_tokens <= 0:
            reasoning_tokens = None

        row = {
            "question_id": record["question_id"],
            "gold_answer": record.get("gold_answer"),
            "final_answer": record.get("final_answer"),
            "final_correct": record.get("final_correct"),

            "status": record.get("status"),
            "generation_completed": record.get(
                "generation_completed", False
            ),
            "generation_truncated": record.get(
                "generation_truncated", False
            ),
            "generation_finish_reason": generation.get(
                "finish_reason"
            ),

            "solver_model": generation.get("model"),
            "extractor_model": extraction.get("model"),

            "raw_agreement": scores.get("raw_agreement"),
            "strict_agreement": scores.get("strict_agreement"),
            "weighted_agreement": scores.get("weighted_agreement"),

            "total_evidence": confidence.get("total_evidence"),
            "total_weight": confidence.get("total_weight"),
            "total_events": len(history),

            "accepted_evidence_count": record.get(
                "accepted_evidence_count", 0
            ),
            "rejected_event_count": record.get(
                "rejected_event_count", 0
            ),
            "segment_match_rate": record.get(
                "segment_match_rate"
            ),

            "best_supported_answer": record.get(
                "best_supported_answer"
            ),
            "best_supported_correct": record.get(
                "best_supported_correct"
            ),
            "answers_agree": record.get("answers_agree"),

            "first_discovery_fraction": (
                min(discovery_positions)
                if discovery_positions else None
            ),

            "reasoning_characters": len(reasoning),
            "reasoning_tokens": reasoning_tokens,

            "solver_prompt_tokens": generation.get(
                "prompt_tokens"
            ),
            "solver_completion_tokens": generation.get(
                "completion_tokens"
            ),
            "solver_total_tokens": generation.get(
                "total_tokens"
            ),
            "solver_latency": generation.get(
                "latency_seconds"
            ),
            "solver_cost": generation.get("cost"),

            "extractor_prompt_tokens": extraction_usage.get(
                "prompt_tokens"
            ),
            "extractor_completion_tokens": extraction_usage.get(
                "completion_tokens"
            ),
            "extractor_total_tokens": extraction_usage.get(
                "total_tokens"
            ),
            "extractor_latency": extraction.get(
                "latency_seconds"
            ),
            "extractor_cost": extraction_usage.get("cost")
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    df["answer_parsed"] = df["final_answer"].notna()

    df["score_available"] = (
        df[METRICS].notna().all(axis=1)
    )

    df["outcome"] = np.select(
        [
            df["final_correct"].eq(True),
            df["final_correct"].eq(False)
        ],
        [
            "correct",
            "incorrect"
        ],
        default="unanswered"
    )

    return df

def build_event_dataframe(records):
    rows = []

    for record in records:
        events = record.get("positioned_events") or []
        history = record.get("confidence_history") or []
        final_answer = record.get("final_answer")

        if len(events) != len(history):
            raise ValueError(
                f"Event/history mismatch: {record['question_id']}"
            )

        for event, snapshot in zip(events, history):
            counts = snapshot.get("answer_counts") or {}
            weights = snapshot.get("answer_weights") or {}

            total_evidence = sum(counts.values())
            total_weight = sum(weights.values())

            raw = None
            strict = None
            weighted = None

            if final_answer is not None and total_evidence > 0:
                answer_count = counts.get(str(final_answer), 0)

                raw = answer_count / total_evidence

                strict = (
                    (answer_count + 1.0)
                    / (total_evidence + 2.0)
                )

            if final_answer is not None and total_weight > 0:
                answer_weight = weights.get(
                    str(final_answer), 0
                )

                weighted = (
                    (answer_weight + 1.0)
                    / (total_weight + 2.0)
                )

            rows.append({
                "question_id": record["question_id"],
                "final_answer": final_answer,
                "final_correct": record.get("final_correct"),

                "event_index": snapshot.get("event_index"),
                "event_type": event.get("event_type"),
                "method_id": event.get("method_id"),
                "parent_method_id": event.get(
                    "parent_method_id"
                ),
                "method_description": event.get(
                    "method_description"
                ),
                "candidate_answer": event.get(
                    "candidate_answer"
                ),
                "invalidated_method_id": event.get(
                    "invalidated_method_id"
                ),

                "segment_id": event.get("segment_id"),
                "segment_matched": event.get(
                    "segment_matched", False
                ),
                "supporting_quote": event.get(
                    "supporting_quote"
                ),

                "reasoning_fraction": event.get(
                    "reasoning_fraction"
                ),
                "estimated_token_position": event.get(
                    "estimated_token_position"
                ),

                "applied": snapshot.get("applied"),
                "warning": snapshot.get("warning"),

                "total_evidence": total_evidence,
                "total_weight": total_weight,

                "raw_agreement": raw,
                "strict_agreement": strict,
                "weighted_agreement": weighted
            })

    return pd.DataFrame(rows)

def evaluate_solver(df):
    total = len(df)

    completed = df["generation_completed"].eq(True)
    parsed = df["answer_parsed"]
    correct = df["final_correct"].eq(True)
    incorrect = df["final_correct"].eq(False)

    completed_count = int(completed.sum())
    correct_count = int(correct.sum())

    return {
        "total_questions": total,
        "correct_answers": correct_count,
        "incorrect_answers": int(incorrect.sum()),
        "unanswered_questions": int(
            df["final_correct"].isna().sum()
        ),

        "completed_generations": completed_count,
        "truncated_generations": int(
            df["generation_truncated"].sum()
        ),
        "generation_errors": int(
            df["generation_finish_reason"].eq("error").sum()
        ),

        "overall_accuracy": correct_count / total,

        "completed_accuracy": (
            int((correct & completed).sum()) / completed_count
            if completed_count else None
        ),

        "completion_rate": completed_count / total,

        "answer_parsing_rate": int(parsed.sum()) / total,

        "completed_answer_parsing_rate": (
            int((parsed & completed).sum()) / completed_count
            if completed_count else None
        ),

        "finish_reason_counts": {
            str(key): int(value)
            for key, value in
            df["generation_finish_reason"].value_counts().items()
        }
    }

def evaluate_extraction(responses, events):
    total_events = len(events)

    event_counts = (
        events["event_type"].value_counts().to_dict()
    )

    accepted = events["applied"].eq(True)
    rejected = events["warning"].notna()

    applied_counts = (
        events.loc[accepted, "event_type"]
        .value_counts()
        .to_dict()
    )

    rejection_reasons = (
        events.loc[rejected, "warning"]
        .value_counts()
        .to_dict()
    )

    return {
        "total_events": total_events,

        "event_counts": event_counts,
        "applied_event_counts": applied_counts,

        "applied_events": int(accepted.sum()),
        "rejected_events": int(rejected.sum()),

        "rejection_reasons": rejection_reasons,

        "segment_match_rate": (
            float(events["segment_matched"].mean())
            if total_events else None
        ),

        "structural_validation_rate": (
            1.0 - int(rejected.sum()) / total_events
            if total_events else None
        ),

        "average_events_per_response": (
            total_events / len(responses)
        ),

        "accepted_evidence_events": int(
            responses["accepted_evidence_count"].sum()
        ),

        "score_coverage": float(
            responses["score_available"].mean()
        ),

        "scored_responses": int(
            responses["score_available"].sum()
        ),

        "average_active_derivations": float(
            responses.loc[
                responses["score_available"],
                "total_evidence"
            ].mean()
        )
    }

def evaluate_agreement(df):
    results = {}

    eligible = df.loc[
        df["score_available"]
        & df["final_correct"].notna()
        & df["generation_completed"].eq(True)
    ].copy()

    for metric in METRICS:
        valid = eligible.dropna(subset=[metric])

        correct = valid.loc[
            valid["final_correct"].eq(True),
            metric
        ]

        incorrect = valid.loc[
            valid["final_correct"].eq(False),
            metric
        ]

        y_true = valid["final_correct"].astype(int)
        y_score = valid[metric].astype(float)

        auc = None
        correlation = None
        p_value = None

        if y_true.nunique() == 2:
            auc = float(
                roc_auc_score(y_true, y_score)
            )

            if y_score.nunique() > 1:
                result = spearmanr(y_true, y_score)

                correlation = float(result.statistic)
                p_value = float(result.pvalue)

        results[metric] = {
            "sample_size": len(valid),
            "correct_count": len(correct),
            "incorrect_count": len(incorrect),

            "mean": (
                float(y_score.mean())
                if len(valid) else None
            ),

            "mean_correct": (
                float(correct.mean())
                if len(correct) else None
            ),

            "mean_incorrect": (
                float(incorrect.mean())
                if len(incorrect) else None
            ),

            "median_correct": (
                float(correct.median())
                if len(correct) else None
            ),

            "median_incorrect": (
                float(incorrect.median())
                if len(incorrect) else None
            ),

            "std_correct": (
                float(correct.std(ddof=1))
                if len(correct) > 1 else None
            ),

            "std_incorrect": (
                float(incorrect.std(ddof=1))
                if len(incorrect) > 1 else None
            ),

            "unique_scores": int(y_score.nunique()),

            "roc_auc": auc,
            "spearman_correlation": correlation,
            "spearman_p_value": p_value
        }

    return results

def evaluate_computation(df):
    results = {}

    for component in ["solver", "extractor"]:
        tokens = df[f"{component}_total_tokens"]
        latency = df[f"{component}_latency"]
        cost = df[f"{component}_cost"]

        results[component] = {
            "total_tokens": int(tokens.sum()),
            "mean_tokens": float(tokens.mean()),
            "mean_latency_seconds": float(latency.mean()),
            "total_latency_seconds": float(latency.sum()),
            "total_cost": float(cost.sum()),
            "mean_cost": float(cost.mean())
        }

    results["combined_cost"] = (
        results["solver"]["total_cost"]
        + results["extractor"]["total_cost"]
    )

    results["reasoning"] = {
        "mean_characters": float(
            df["reasoning_characters"].mean()
        ),

        "mean_reasoning_tokens": float(
            df["reasoning_tokens"].mean()
        ),

        "reasoning_token_metadata_coverage": float(
            df["reasoning_tokens"].notna().mean()
        ),

        "median_first_discovery_fraction": float(
            df["first_discovery_fraction"].median()
        )
    }

    return results

def print_summary(summary):
    solver = summary["solver"]
    extraction = summary["extraction"]
    computation = summary["computation"]

    print("\n" + "=" * 60)
    print("INTRA-RESPONSE REASONING AGREEMENT")
    print("EXPERIMENTAL EVALUATION")
    print("=" * 60)

    print("\nSOLVER PERFORMANCE")
    print("-" * 60)

    print(f"Questions: {solver['total_questions']}")
    print(f"Correct: {solver['correct_answers']}")
    print(f"Incorrect: {solver['incorrect_answers']}")
    print(f"Unanswered: {solver['unanswered_questions']}")
    print(f"Accuracy: {solver['overall_accuracy']:.2%}")
    print(f"Completion rate: {solver['completion_rate']:.2%}")

    print("\nEXTRACTION PERFORMANCE")
    print("-" * 60)

    print(f"Total events: {extraction['total_events']}")
    print(f"Applied events: {extraction['applied_events']}")
    print(f"Rejected events: {extraction['rejected_events']}")
    print(f"Score coverage: {extraction['score_coverage']:.2%}")

    print("\nEVENT DISTRIBUTION")
    print("-" * 60)

    for event_type, count in extraction["event_counts"].items():
        print(f"{event_type:<20} {count}")

    print("\nAGREEMENT PERFORMANCE")
    print("-" * 60)

    table = pd.DataFrame(summary["agreement"]).T

    columns = [
        "sample_size",
        "mean_correct",
        "mean_incorrect",
        "roc_auc",
        "spearman_correlation",
        "spearman_p_value"
    ]

    print(table[columns].round(4).to_string())

    print("\nCOMPUTATIONAL PERFORMANCE")
    print("-" * 60)

    for component in ["solver", "extractor"]:
        stats = computation[component]

        print(f"\n{component.upper()}")
        print(f"Total tokens: {stats['total_tokens']:,}")
        print(f"Mean latency: {stats['mean_latency_seconds']:.2f}s")
        print(f"Total cost: ${stats['total_cost']:.5f}")

    print(f"\nCombined cost: ${computation['combined_cost']:.5f}")

def main(input_path, output_path):
    records = load_results(input_path)

    responses = build_response_dataframe(records)
    events = build_event_dataframe(records)

    summary = {
        "solver": evaluate_solver(responses),
        "extraction": evaluate_extraction(responses, events),
        "agreement": evaluate_agreement(responses),
        "computation": evaluate_computation(responses)
    }

    output_path.mkdir(parents=True, exist_ok=True)

    responses.to_csv(
        output_path / "responses.csv",
        index=False
    )

    events.to_csv(
        output_path / "events.csv",
        index=False
    )

    # Convert NumPy values and missing values into valid JSON.
    def clean(value):
        if isinstance(value, dict):
            return {
                key: clean(item)
                for key, item in value.items()
            }

        if isinstance(value, np.generic):
            return clean(value.item())

        if isinstance(value, float) and not np.isfinite(value):
            return None

        return value

    summary = clean(summary)

    with (output_path / "summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print_summary(summary)

    print(f"\nResults exported to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT
    )

    args = parser.parse_args()

    main(args.input, args.output)