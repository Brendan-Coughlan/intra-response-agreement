import re

def segment_reasoning(reasoning, max_chars=800):
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")

    if not reasoning or not reasoning.strip():
        return []

    segments = []

    for match in re.finditer(
        r"\S.*?(?=\n\s*\n|\Z)",
        reasoning,
        flags=re.DOTALL
    ):
        start = match.start()
        end = match.end()

        while start < end:
            chunk_end = min(start + max_chars, end)

            if chunk_end < end:
                boundary = reasoning.rfind(
                    " ",
                    start,
                    chunk_end
                )

                if boundary > start:
                    chunk_end = boundary

            text = reasoning[start:chunk_end]

            if text.strip():
                segments.append({
                    "segment_id": len(segments) + 1,
                    "text": text,
                    "start_char": start,
                    "end_char": chunk_end
                })

            start = chunk_end

            while start < end and reasoning[start].isspace():
                start += 1

    return segments

def format_segments(segments):
    return "\n\n".join(
        f"[SEGMENT {segment['segment_id']}]\n"
        f"{segment['text']}"
        for segment in segments
    )

if __name__ == "__main__":
    reasoning = (
        "We calculate 2^10 = 1024.\n\n"
        "Dividing by 7 gives remainder 2.\n\n"
        "Using modular arithmetic, "
        "2^3 = 1 mod 7, so 2^10 = 2 mod 7."
    )

    segments = segment_reasoning(reasoning)

    print(format_segments(segments))

    for segment in segments:
        assert reasoning[
            segment["start_char"]:segment["end_char"]
        ] == segment["text"]

    print("\nAll segment tests passed.")