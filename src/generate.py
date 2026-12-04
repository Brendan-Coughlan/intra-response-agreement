import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

MODEL = "openai/gpt-oss-120b"
REASONING_EFFORT = "medium"
TEMPERATURE = 0
MAX_TOKENS = 16384

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    timeout=300
)

SYSTEM_PROMPT = (ROOT / "prompts/generation.txt").read_text(encoding="utf-8")

def generate_response(question):
    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        extra_body={
            "reasoning": {
                "effort": REASONING_EFFORT
            }
        }
    )

    latency = time.perf_counter() - start_time

    choice = response.choices[0]
    message = choice.message

    usage = response.usage.model_dump() if response.usage else {}
    details = usage.get("completion_tokens_details") or {}

    return {
        "model": response.model,
        "reasoning_effort": REASONING_EFFORT,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "reasoning": getattr(
            message, "reasoning", None
        ),
        "final_response": message.content,
        "finish_reason": choice.finish_reason,
        "latency_seconds": latency,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get(
            "completion_tokens"
        ),
        "reasoning_tokens": details.get(
            "reasoning_tokens"
        ),
        "total_tokens": usage.get("total_tokens"),
        "cost": usage.get("cost"),
        "usage": usage
    }

if __name__ == "__main__":
    question = (
        "Find the remainder when "
        "2^10 is divided by 7."
    )

    result = generate_response(question)

    print(json.dumps(result, indent=2))