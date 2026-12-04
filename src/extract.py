import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from reasoning_segments import segment_reasoning, format_segments

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

MODEL = "openai/gpt-oss-120b"
REASONING_EFFORT = "medium"
MAX_TOKENS = 8192
TEMPERATURE = 0

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    timeout=300,
)

SYSTEM_PROMPT = (ROOT / "prompts/extraction.txt").read_text(encoding="utf-8")

VALID_EVENTS = {
    "discovery",
    "confirmation",
    "verification",
    "contradiction",
    "repetition",
    "retraction",
    "none",
}


def parse_events(content):
    content = content.strip()

    if content.startswith("```"):
        lines = content.splitlines()
        content = "\n".join(lines[1:-1])

    events = json.loads(content)

    if not isinstance(events, list):
        raise ValueError("Expected a JSON array")

    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Invalid event object")

        event_type = event.get("event_type")

        if event_type not in VALID_EVENTS:
            raise ValueError(f"Invalid event type: {event_type}")

        event.setdefault("method_id", None)
        event.setdefault("parent_method_id", None)
        event.setdefault("method_description", None)
        event.setdefault("candidate_answer", None)
        event.setdefault("invalidated_method_id", None)
        event.setdefault("segment_id", None)

    events.sort(
        key=lambda event: (
            event["segment_id"]
            if type(event.get("segment_id")) is int
            else float("inf")
        )
    )

    return events


def extract_events(question, reasoning):
    if not reasoning or not reasoning.strip():
        raise ValueError("Missing reasoning trace")

    segments = segment_reasoning(reasoning)

    numbered_reasoning = format_segments(segments)

    user_prompt = f"""
        ORIGINAL MATHEMATICAL QUESTION:

        {question}

        NUMBERED REASONING TRACE:

        {numbered_reasoning}

        Extract reasoning events in chronological order.

        Reference the segment_id where each event is established.

        Return only a valid JSON array.
    """

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        extra_body={"reasoning": {"effort": REASONING_EFFORT}},
    )

    latency = time.perf_counter() - start_time

    choice = response.choices[0]
    raw_output = choice.message.content

    result = {
        "model": response.model,
        "reasoning_effort": REASONING_EFFORT,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "segmentation_version": "paragraph_800_v1",
        "segments": segments,
        "segment_count": len(segments),
        "events": None,
        "raw_output": raw_output,
        "latency_seconds": latency,
        "finish_reason": choice.finish_reason,
        "usage": (response.usage.model_dump() if response.usage else {}),
        "parse_error": None,
    }

    try:
        if choice.finish_reason == "length":
            raise ValueError("Extraction was truncated")

        result["events"] = parse_events(raw_output or "")

    except (ValueError, TypeError) as error:
        result["parse_error"] = str(error)

    return result
