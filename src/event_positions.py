from reasoning_segments import segment_reasoning

def add_event_positions(
    events,
    reasoning,
    reasoning_tokens=None,
    segments=None
):
    if segments is None:
        segments = segment_reasoning(reasoning)

    segment_lookup = {
        segment["segment_id"]: segment
        for segment in segments
    }

    positioned_events = []
    previous_segment_id = 0

    for original_event in events:
        event = original_event.copy()

        segment_id = event.get("segment_id")

        event["supporting_quote"] = None
        event["character_position"] = None
        event["start_character_position"] = None
        event["reasoning_fraction"] = None
        event["estimated_token_position"] = None
        event["segment_matched"] = False
        event["quote_matched"] = False
        event["position_warning"] = None

        # Validate the segment ID.
        if (
            type(segment_id) is not int
            or segment_id not in segment_lookup
        ):
            event["position_warning"] = (
                "Invalid or missing segment ID"
            )

        # Multiple events may share a segment.
        elif segment_id < previous_segment_id:
            event["position_warning"] = (
                "Segment is out of chronological order"
            )

        else:
            segment = segment_lookup[segment_id]

            start = segment["start_char"]
            end = segment["end_char"]

            # Confirm that the saved segment matches
            # the original reasoning trace.
            if reasoning[start:end] != segment["text"]:
                event["position_warning"] = (
                    "Segment text does not match source"
                )

            else:
                fraction = end / len(reasoning)

                event["supporting_quote"] = (
                    segment["text"]
                )

                event["start_character_position"] = start
                event["character_position"] = end
                event["reasoning_fraction"] = fraction

                event["segment_matched"] = True

                # Backward compatibility.
                event["quote_matched"] = True

                if reasoning_tokens is not None and reasoning_tokens > 0:
                    event["estimated_token_position"] = round(
                        fraction * reasoning_tokens
                    )
                else:
                    event["estimated_token_position"] = None

                previous_segment_id = segment_id

        positioned_events.append(event)

    return positioned_events
