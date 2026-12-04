from collections import Counter

from answer_parser import normalize_answer


class ConfidenceCalculator:
    DERIVATION_EVENTS = {"discovery", "confirmation", "contradiction"}

    def __init__(
        self, alpha=1.0, beta=1.0, verification_weight=0.5, require_matched_quotes=False
    ):
        self.alpha = alpha
        self.beta = beta
        self.verification_weight = verification_weight
        self.require_matched_quotes = require_matched_quotes

        self.reset()

    def reset(self):
        self.active_methods = {}
        self.seen_methods = set()
        self.seen_evidence = set()
        self.history = []

    def get_counts(self):
        counts = Counter()

        for evidence in self.active_methods.values():
            if evidence["event_type"] in self.DERIVATION_EVENTS:
                counts[evidence["answer"]] += 1

        return counts

    def get_weights(self):
        weights = Counter()

        for evidence in self.active_methods.values():
            weights[evidence["answer"]] += evidence["weight"]

        return weights

    def get_raw_agreement(self, answer):
        answer = normalize_answer(answer)
        counts = self.get_counts()
        total = sum(counts.values())

        if answer is None or total == 0:
            return None

        return counts.get(answer, 0) / total

    def get_strict_confidence(self, answer):
        answer = normalize_answer(answer)
        counts = self.get_counts()
        total = sum(counts.values())

        if answer is None or total == 0:
            return None

        return (counts.get(answer, 0) + self.alpha) / (total + self.alpha + self.beta)

    def get_weighted_confidence(self, answer):
        answer = normalize_answer(answer)
        weights = self.get_weights()
        total = sum(weights.values())

        if answer is None or total == 0:
            return None

        return (weights.get(answer, 0) + self.alpha) / (total + self.alpha + self.beta)

    def get_confidence(self, answer):
        # Backward compatibility with existing scripts.
        return self.get_strict_confidence(answer)

    def get_scores(self, answer):
        return {
            "raw_agreement": self.get_raw_agreement(answer),
            "strict_agreement": self.get_strict_confidence(answer),
            "weighted_agreement": self.get_weighted_confidence(answer),
        }

    def get_all_confidences(self):
        return {
            answer: self.get_strict_confidence(answer) for answer in self.get_counts()
        }

    def get_best_supported_answer(self, weighted=False):
        evidence = self.get_weights() if weighted else self.get_counts()

        if not evidence:
            return None

        highest = max(evidence.values())

        best = [
            answer for answer, value in evidence.items() if abs(value - highest) < 1e-9
        ]

        return best[0] if len(best) == 1 else None

    def retract_method(self, method_id):
        if method_id not in self.active_methods:
            return False

        dependents = [
            evidence_id
            for evidence_id, evidence in self.active_methods.items()
            if evidence["parent_method_id"] == method_id
        ]

        for dependent_id in dependents:
            self.retract_method(dependent_id)

        del self.active_methods[method_id]

        return True

    def add_evidence(self, event):
        event_type = event.get("event_type")
        method_id = event.get("method_id")
        parent_id = event.get("parent_method_id")
        answer = normalize_answer(event.get("candidate_answer"))
        quote = event.get("supporting_quote")

        if not method_id:
            return False, "Missing method ID"

        if method_id in self.seen_methods:
            return False, "Duplicate method ID"

        if answer is None:
            return False, "Invalid candidate answer"

        evidence_key = (
            event.get("segment_id"),
            event_type,
            answer,
            parent_id,
            " ".join((event.get("method_description") or "").lower().split()),
        )

        if evidence_key in self.seen_evidence:
            return False, "Duplicate evidence"

        counts = self.get_counts()

        if event_type == "discovery" and counts:
            return False, "Discovery with existing candidates"

        if event_type == "confirmation":
            if answer not in counts:
                return False, "No candidate to confirm"

        if event_type == "contradiction":
            if not counts or answer in counts:
                return False, "No new competing candidate"

        if event_type == "verification":

            if parent_id not in self.active_methods:
                return False, "Missing active parent method"

            parent = self.active_methods[parent_id]

            if parent["event_type"] not in self.DERIVATION_EVENTS:
                return False, "Parent must be a derivation"

            if parent["answer"] != answer:
                return False, "Verification answer mismatch"

            weight = self.verification_weight

        else:
            weight = 1.0
            parent_id = None

        self.active_methods[method_id] = {
            "answer": answer,
            "event_type": event_type,
            "weight": weight,
            "parent_method_id": parent_id,
            "supporting_quote": quote,
            "segment_id": event.get("segment_id"),
            "method_description": event.get("method_description"),
        }

        self.seen_methods.add(method_id)

        self.seen_evidence.add(evidence_key)

        return True, None

    def process_event(self, event):
        event_type = event.get("event_type")

        applied = False
        warning = None

        evidence_event = event_type in self.DERIVATION_EVENTS or event_type in {
            "verification",
            "retraction",
        }

        if (
            evidence_event
            and self.require_matched_quotes
            and not event.get("quote_matched", False)
        ):
            warning = "Unmatched supporting quote"
        elif event_type in self.DERIVATION_EVENTS or event_type == "verification":
            applied, warning = self.add_evidence(event)
        elif event_type == "retraction":
            applied = self.retract_method(event.get("invalidated_method_id"))

            if not applied:
                warning = "Unknown or inactive method"
        elif event_type in {"repetition", "none"}:
            pass
        else:
            warning = "Unknown event type"

        best_answer = self.get_best_supported_answer()

        weighted_best = self.get_best_supported_answer(weighted=True)

        snapshot = {
            "event_index": len(self.history) + 1,
            "event_type": event_type,
            "method_id": event.get("method_id"),
            "candidate_answer": normalize_answer(event.get("candidate_answer")),
            "best_supported_answer": best_answer,
            "weighted_best_supported_answer": weighted_best,
            "confidence": self.get_confidence(best_answer),
            "scores": self.get_scores(best_answer),
            "answer_confidences": self.get_all_confidences(),
            "answer_counts": dict(self.get_counts()),
            "answer_weights": dict(self.get_weights()),
            "total_evidence": sum(self.get_counts().values()),
            "total_weight": sum(self.get_weights().values()),
            "active_methods": {
                key: value.copy() for key, value in self.active_methods.items()
            },
            "reasoning_fraction": event.get("reasoning_fraction"),
            "estimated_token_position": event.get("estimated_token_position"),
            "applied": applied,
            "warning": warning,
        }

        self.history.append(snapshot)

        return snapshot

    def process_events(self, events):
        self.reset()

        for event in events:
            self.process_event(event)

        return self.history.copy()

    def get_summary(self):
        best_answer = self.get_best_supported_answer()

        return {
            "best_supported_answer": best_answer,
            "weighted_best_supported_answer": self.get_best_supported_answer(
                weighted=True
            ),
            "confidence": self.get_confidence(best_answer),
            "scores": self.get_scores(best_answer),
            "total_evidence": sum(self.get_counts().values()),
            "total_weight": sum(self.get_weights().values()),
            "answer_counts": dict(self.get_counts()),
            "answer_weights": dict(self.get_weights()),
            "answer_confidences": self.get_all_confidences(),
            "active_methods": {
                key: value.copy() for key, value in self.active_methods.items()
            },
            "total_events": len(self.history),
        }
