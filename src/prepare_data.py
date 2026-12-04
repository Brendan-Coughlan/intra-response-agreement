import random
import json
from datasets import load_dataset
from pathlib import Path

SEED = 42
SAMPLE_SIZE = 30

OUTPUT = Path("data/aime_questions.jsonl")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

print("Loading AIME dataset...")

dataset = load_dataset("project-numina/aimo-validation-aime", split="train")

print(f"Available questions: {len(dataset)}")
print(f"Dataset columns: {dataset.column_names}")

random.seed(SEED)
indices = random.sample(range(len(dataset)), SAMPLE_SIZE)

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