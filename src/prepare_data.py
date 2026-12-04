import random
import json
from datasets import load_dataset
from pathlib import Path

PILOT_IDS = {
    81, 14, 3, 35, 31,
    28, 17, 13, 69, 11
}

SEED = 42
SAMPLE_SIZE = 50

OUTPUT = Path("data/aime_questions.jsonl")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

print("Loading AIME dataset...")

dataset = load_dataset("project-numina/aimo-validation-aime", split="train")

print(f"Available questions: {len(dataset)}")
print(f"Dataset columns: {dataset.column_names}")

eligible_indices = [
    i for i, item in enumerate(dataset)
    if int(item["id"]) not in PILOT_IDS
]

random.seed(SEED)
indices = random.sample(eligible_indices, SAMPLE_SIZE)

with OUTPUT.open("w", encoding="utf-8") as f:
    for index in indices:
        item = dataset[index]

        record = {
            "question_id": f"aime_{item['id']:03d}",
            "source_id": item["id"],
            "question": item["problem"],
            "gold_answer": str(item["answer"]).strip()
        }

        f.write(json.dumps(record) + "\n")

print(f"Saved {SAMPLE_SIZE} random AIME questions to {OUTPUT}")