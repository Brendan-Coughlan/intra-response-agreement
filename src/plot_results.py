import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "experiments/evaluation"
OUTPUT = INPUT / "figures"

METRICS = [
    "raw_agreement",
    "strict_agreement",
    "weighted_agreement"
]

LABELS = {
    "raw_agreement": "Raw",
    "strict_agreement": "Strict",
    "weighted_agreement": "Weighted"
}

COLORS = {
    "correct": "#2E8B57",
    "incorrect": "#C44E52",
    "unanswered": "#9CA3AF",
    "raw_agreement": "#4C72B0",
    "strict_agreement": "#DD8452",
    "weighted_agreement": "#8172B3"
}

plt.rcParams.update({
    "figure.figsize": (8, 5),
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "legend.frameon": False
})

def load_data(input_path):
    with (input_path / "summary.json").open(
        "r", encoding="utf-8"
    ) as file:
        summary = json.load(file)

    responses = pd.read_csv(
        input_path / "responses.csv",
        dtype={
            "question_id": str,
            "final_answer": str,
            "gold_answer": str
        }
    )

    events = pd.read_csv(
        input_path / "events.csv",
        dtype={
            "question_id": str,
            "final_answer": str,
            "candidate_answer": str
        }
    )

    return summary, responses, events


def get_eligible_responses(responses):
    return responses.loc[
        responses["score_available"].eq(True)
        & responses["generation_completed"].eq(True)
        & responses["final_correct"].notna()
    ].copy()


def save_figure(fig, output_path, filename):
    output_path.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    fig.savefig(
        output_path / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        output_path / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")

def plot_solver_performance(summary, output_path):
    solver = summary["solver"]

    labels = ["Correct", "Incorrect", "Unanswered"]

    counts = [
        solver["correct_answers"],
        solver["incorrect_answers"],
        solver["unanswered_questions"]
    ]

    colors = [
        COLORS["correct"],
        COLORS["incorrect"],
        COLORS["unanswered"]
    ]

    total = solver["total_questions"]

    fig, ax = plt.subplots()

    bars = ax.bar(labels, counts, color=colors, width=0.6)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count + 0.5,
            f"{count} ({count / total:.0%})",
            ha="center"
        )

    ax.set_title("Solver Performance on AIME")
    ax.set_ylabel("Number of Responses")
    ax.set_ylim(0, max(counts) * 1.2)

    save_figure(fig, output_path, "01_solver_performance")

def plot_mean_agreement(summary, output_path):
    agreement = summary["agreement"]

    correct = [
        agreement[metric]["mean_correct"]
        for metric in METRICS
    ]

    incorrect = [
        agreement[metric]["mean_incorrect"]
        for metric in METRICS
    ]

    x = np.arange(len(METRICS))
    width = 0.35

    fig, ax = plt.subplots()

    bars_correct = ax.bar(
        x - width / 2,
        correct,
        width,
        label="Correct",
        color=COLORS["correct"]
    )

    bars_incorrect = ax.bar(
        x + width / 2,
        incorrect,
        width,
        label="Incorrect",
        color=COLORS["incorrect"]
    )

    ax.bar_label(bars_correct, fmt="%.3f", padding=3)
    ax.bar_label(bars_incorrect, fmt="%.3f", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in METRICS])

    ax.set_title("Mean Agreement by Answer Correctness")
    ax.set_ylabel("Mean Agreement Score")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="lower right")

    save_figure(fig, output_path, "02_mean_agreement")

def plot_score_distribution(responses, output_path):
    eligible = get_eligible_responses(responses)

    fig, ax = plt.subplots(figsize=(9, 5))

    rng = np.random.default_rng(42)

    for i, metric in enumerate(METRICS):
        for offset, correct, color in [
            (-0.18, True, COLORS["correct"]),
            (0.18, False, COLORS["incorrect"])
        ]:
            values = eligible.loc[
                eligible["final_correct"].eq(correct),
                metric
            ].dropna().to_numpy()

            if len(values) == 0:
                continue

            position = i + offset

            ax.boxplot(
                values,
                positions=[position],
                widths=0.28,
                patch_artist=True,
                showfliers=False,
                boxprops={
                    "facecolor": color,
                    "alpha": 0.2
                },
                medianprops={
                    "color": color,
                    "linewidth": 2
                }
            )

            jitter = rng.uniform(
                -0.09, 0.09, size=len(values)
            )

            ax.scatter(
                position + jitter,
                values,
                color=color,
                alpha=0.65,
                s=25,
                zorder=3
            )

    ax.scatter(
        [], [], color=COLORS["correct"],
        label="Correct"
    )

    ax.scatter(
        [], [], color=COLORS["incorrect"],
        label="Incorrect"
    )

    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels([LABELS[m] for m in METRICS])

    ax.set_title("Distribution of Agreement Scores")
    ax.set_ylabel("Agreement Score")
    ax.set_ylim(-0.02, 1.08)
    ax.legend()

    save_figure(fig, output_path, "03_score_distribution")

def plot_roc_curves(responses, output_path):
    eligible = get_eligible_responses(responses)

    y_true = eligible["final_correct"].astype(int)

    if y_true.nunique() < 2:
        print("Skipping ROC curves: only one outcome class.")
        return

    fig, ax = plt.subplots(figsize=(7, 6))

    line_styles = {
        "raw_agreement": "-",
        "strict_agreement": "--",
        "weighted_agreement": "-"
    }

    for metric in METRICS:
        y_score = eligible[metric].astype(float)

        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)

        ax.plot(
            fpr,
            tpr,
            label=f"{LABELS[metric]} (AUC = {auc:.3f})",
            color=COLORS[metric],
            linestyle=line_styles[metric],
            linewidth=2
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle=":",
        color="gray",
        label="Chance baseline"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves for Answer Correctness")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.legend(loc="lower right")

    save_figure(fig, output_path, "04_roc_curves")

def plot_auc_comparison(summary, output_path):
    values = [
        summary["agreement"][metric]["roc_auc"]
        for metric in METRICS
    ]

    if any(value is None for value in values):
        print("Skipping AUC comparison: missing AUC.")
        return

    fig, ax = plt.subplots()

    bars = ax.bar(
        [LABELS[m] for m in METRICS],
        values,
        color=[COLORS[m] for m in METRICS],
        width=0.6
    )

    ax.bar_label(bars, fmt="%.3f", padding=4)

    ax.axhline(
        0.5,
        linestyle="--",
        color="gray",
        label="Chance baseline"
    )

    ax.set_title("Predictive Performance of Agreement Metrics")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0, 1)
    ax.legend()

    save_figure(fig, output_path, "05_auc_comparison")

def plot_event_frequency(summary, output_path):
    extraction = summary["extraction"]

    event_types = [
        "discovery",
        "confirmation",
        "verification",
        "contradiction",
        "retraction",
        "repetition"
    ]

    extracted = [
        extraction["event_counts"].get(event, 0)
        for event in event_types
    ]

    applied = [
        extraction["applied_event_counts"].get(event, 0)
        for event in event_types
    ]

    y = np.arange(len(event_types))
    height = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    bars_extracted = ax.barh(
        y - height / 2,
        extracted,
        height,
        label="Extracted",
        color="#4C72B0"
    )

    bars_applied = ax.barh(
        y + height / 2,
        applied,
        height,
        label="Applied",
        color="#55A868"
    )

    ax.bar_label(bars_extracted, padding=3)
    ax.bar_label(bars_applied, padding=3)

    ax.set_yticks(y)
    ax.set_yticklabels([e.title() for e in event_types])
    ax.invert_yaxis()

    ax.set_title("Frequency of Reasoning Events")
    ax.set_xlabel("Number of Events")
    ax.set_xlim(0, max(extracted) * 1.2)
    ax.legend()

    save_figure(fig, output_path, "06_event_frequency")

def plot_agreement_trajectory(
    responses, events, question_id, output_path
):
    response = responses.loc[
        responses["question_id"].eq(question_id)
    ]

    trace = events.loc[
        events["question_id"].eq(question_id)
        & events["reasoning_fraction"].notna()
        & events["segment_matched"].eq(True)
    ].sort_values("event_index")

    if response.empty or trace.empty:
        print(f"Skipping trajectory: {question_id}")
        return

    row = response.iloc[0]

    fig, ax = plt.subplots(figsize=(10, 5))

    for metric in METRICS:
        x = trace["reasoning_fraction"].to_numpy(dtype=float)
        y = trace[metric].to_numpy(dtype=float)

        # Extend the final evidence state to the trace end.
        if len(x) and x[-1] < 1.0:
            x = np.append(x, 1.0)
            y = np.append(y, y[-1])

        ax.step(
            x,
            y,
            where="post",
            label=LABELS[metric],
            color=COLORS[metric],
            linewidth=2
        )

    applied = trace.loc[trace["applied"].eq(True)]

    for i, (_, event) in enumerate(applied.iterrows()):
        position = event["reasoning_fraction"]

        ax.axvline(
            position,
            color="gray",
            linestyle=":",
            alpha=0.4
        )

        ax.annotate(
            event["event_type"].title(),
            xy=(position, 0.03 + 0.07 * (i % 3)),
            xycoords=("data", "axes fraction"),
            rotation=90,
            fontsize=8
        )

    ax.set_title(
        f"Agreement Trajectory: {question_id}\n"
        f"Gold: {row['gold_answer']} | "
        f"Predicted: {row['final_answer']} | "
        f"Outcome: {row['outcome']}"
    )

    ax.set_xlabel("Normalized Reasoning Progress")
    ax.set_ylabel("Final-Answer Agreement")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper left")

    save_figure(
        fig,
        output_path,
        f"07_trajectory_{question_id}"
    )

def select_case_studies(responses):
    eligible = get_eligible_responses(responses)

    selected = []

    for correctness in [True, False]:
        group = eligible.loc[
            eligible["final_correct"].eq(correctness)
        ]

        if group.empty:
            continue

        highest = group["weighted_agreement"].idxmax()
        lowest = group["weighted_agreement"].idxmin()

        selected.append(
            group.loc[highest, "question_id"]
        )

        selected.append(
            group.loc[lowest, "question_id"]
        )

    return list(dict.fromkeys(selected))

def plot_discovery_positions(responses, output_path):
    positions = (
        responses["first_discovery_fraction"]
        .dropna()
    )

    if positions.empty:
        return

    median = positions.median()

    fig, ax = plt.subplots()

    ax.hist(
        positions,
        bins=np.linspace(0, 1, 11),
        color="#4C72B0",
        edgecolor="white"
    )

    ax.axvline(
        median,
        color="#C44E52",
        linestyle="--",
        linewidth=2,
        label=f"Median = {median:.2%}"
    )

    ax.set_title(
        "Position of First Accepted Answer Discovery"
    )

    ax.set_xlabel("Normalized Reasoning Progress")
    ax.set_ylabel("Number of Responses")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, 1)
    ax.legend()

    save_figure(
        fig,
        output_path,
        "08_discovery_positions"
    )

def plot_reasoning_length(responses, output_path):
    eligible = get_eligible_responses(responses)

    fig, ax = plt.subplots()

    for correct, label, color in [
        (True, "Correct", COLORS["correct"]),
        (False, "Incorrect", COLORS["incorrect"])
    ]:
        group = eligible.loc[
            eligible["final_correct"].eq(correct)
        ]

        ax.scatter(
            group["reasoning_characters"],
            group["weighted_agreement"],
            color=color,
            label=label,
            alpha=0.75,
            s=50
        )

    ax.set_title("Reasoning Length vs. Weighted Agreement")
    ax.set_xlabel("Reasoning Length (Characters)")
    ax.set_ylabel("Weighted Agreement")
    ax.set_ylim(0, 1.05)
    ax.legend()

    save_figure(fig, output_path, "09_reasoning_length")

def main(input_path, output_path, question_ids=None):
    summary, responses, events = load_data(input_path)

    print("\n" + "=" * 60)
    print("INTRA-RESPONSE REASONING AGREEMENT")
    print("EXPERIMENTAL VISUALIZATION")
    print("=" * 60 + "\n")

    plot_solver_performance(summary, output_path)

    plot_mean_agreement(summary, output_path)

    plot_score_distribution(responses, output_path)

    plot_roc_curves(responses, output_path)

    plot_auc_comparison(summary, output_path)

    plot_event_frequency(summary, output_path)

    if not question_ids:
        question_ids = select_case_studies(responses)

    print(f"\nSelected case studies: {question_ids}\n")

    for question_id in question_ids:
        plot_agreement_trajectory(
            responses,
            events,
            question_id,
            output_path
        )

    plot_discovery_positions(responses, output_path)

    plot_reasoning_length(responses, output_path)

    print(f"\nFigures exported to: {output_path}")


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

    parser.add_argument(
        "--questions",
        nargs="+",
        default=None
    )

    args = parser.parse_args()

    main(
        args.input,
        args.output,
        args.questions
    )