"""LLM-as-a-Judge evaluation for Darija-to-French translations."""

import json
import math
from pathlib import Path
from typing import Any

from .llm_client import send_messages


_JUDGE_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "judge_prompt.txt"
)
_SCORED_CRITERIA = (
    "semantic_fidelity",
    "french_fluency",
    "contextual_accuracy",
    "tone_emotion_preservation",
)
_EXPECTED_TOP_LEVEL_KEYS = frozenset(
    (*_SCORED_CRITERIA, "overall_average", "final_evaluation_summary")
)
_NO_CONTEXT_EXPLANATION = (
    "Not applicable: no conversation context was provided."
)
_EVALUATION_RESPONSE_FORMAT = {
    "type": "text",
    "mime_type": "application/json",
    "schema": {
        "type": "object",
        "properties": {
            "semantic_fidelity": {
                "type": "object",
                "properties": {
                    "score": {"type": "number", "minimum": 0, "maximum": 10},
                    "explanation": {"type": "string", "minLength": 1},
                },
                "required": ["score", "explanation"],
                "additionalProperties": False,
            },
            "french_fluency": {
                "type": "object",
                "properties": {
                    "score": {"type": "number", "minimum": 0, "maximum": 10},
                    "explanation": {"type": "string", "minLength": 1},
                },
                "required": ["score", "explanation"],
                "additionalProperties": False,
            },
            "contextual_accuracy": {
                "type": "object",
                "properties": {
                    "score": {
                        "anyOf": [
                            {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 10,
                            },
                            {"type": "null"},
                        ]
                    },
                    "explanation": {"type": "string", "minLength": 1},
                },
                "required": ["score", "explanation"],
                "additionalProperties": False,
            },
            "tone_emotion_preservation": {
                "type": "object",
                "properties": {
                    "score": {"type": "number", "minimum": 0, "maximum": 10},
                    "explanation": {"type": "string", "minLength": 1},
                },
                "required": ["score", "explanation"],
                "additionalProperties": False,
            },
            "overall_average": {
                "type": "number",
                "minimum": 0,
                "maximum": 10,
            },
            "final_evaluation_summary": {"type": "string", "minLength": 1},
        },
        "required": [
            "semantic_fidelity",
            "french_fluency",
            "contextual_accuracy",
            "tone_emotion_preservation",
            "overall_average",
            "final_evaluation_summary",
        ],
        "additionalProperties": False,
    },
}


class EvaluationError(RuntimeError):
    """Raised when an evaluation request or response cannot be processed."""


def _load_judge_prompt() -> str:
    """Load the judge instructions from the prompts directory."""
    try:
        prompt = _JUDGE_PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise EvaluationError("Could not read the translation judge prompt.") from exc
    if not prompt:
        raise EvaluationError("The translation judge prompt is empty.")
    return prompt


def _parse_json_response(response_text: str) -> dict[str, Any]:
    """Parse a raw JSON object, allowing a surrounding Markdown code fence."""
    if not isinstance(response_text, str):
        raise EvaluationError("The judge response was not text.")
    candidate = response_text.strip()
    if candidate.startswith("```") and candidate.endswith("```"):
        candidate = candidate[3:-3].strip()
        if candidate[:4].lower() == "json":
            candidate = candidate[4:].strip()

    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, TypeError) as exc:
        raise EvaluationError("The judge returned invalid JSON.") from exc
    if not isinstance(parsed, dict):
        raise EvaluationError("The judge response must be a JSON object.")
    return parsed


def _validated_explanation(value: Any, criterion: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError(
            f"The judge response has no valid explanation for {criterion}."
        )
    return value.strip()


def _validated_score(value: Any, criterion: str) -> int | float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
        or value < 0
        or value > 10
    ):
        raise EvaluationError(
            f"The judge response has an invalid 0-10 score for {criterion}."
        )
    return value


def _normalize_evaluation(
    result: dict[str, Any],
    has_context: bool,
) -> dict[str, Any]:
    """Validate the judge schema and compute the average from valid scores."""
    actual_keys = set(result)
    missing_keys = _EXPECTED_TOP_LEVEL_KEYS - actual_keys
    unexpected_keys = actual_keys - _EXPECTED_TOP_LEVEL_KEYS
    if missing_keys or unexpected_keys:
        details = []
        if missing_keys:
            details.append(f"missing keys: {', '.join(sorted(missing_keys))}")
        if unexpected_keys:
            details.append(f"unexpected keys: {', '.join(sorted(unexpected_keys))}")
        detail_text = "; ".join(details)
        raise EvaluationError(
            f"The judge response has an invalid schema ({detail_text})."
        )

    normalized: dict[str, Any] = {}
    applicable_scores: list[int | float] = []

    for criterion in _SCORED_CRITERIA:
        item = result.get(criterion)
        if not isinstance(item, dict):
            raise EvaluationError(
                f"The judge response is missing the {criterion} evaluation."
            )

        if criterion == "contextual_accuracy" and not has_context:
            if item.get("score") is not None:
                raise EvaluationError(
                    "contextual_accuracy.score must be null when context is empty."
                )
            _validated_explanation(item.get("explanation"), criterion)
            normalized[criterion] = {
                "score": None,
                "explanation": _NO_CONTEXT_EXPLANATION,
            }
            continue

        score = _validated_score(item.get("score"), criterion)
        explanation = _validated_explanation(item.get("explanation"), criterion)
        normalized[criterion] = {"score": score, "explanation": explanation}
        applicable_scores.append(score)

    summary = _validated_explanation(
        result.get("final_evaluation_summary"), "final_evaluation_summary"
    )
    normalized["overall_average"] = round(
        sum(applicable_scores) / len(applicable_scores), 2
    )
    normalized["final_evaluation_summary"] = summary
    return normalized


def evaluate_translation(
    darija_text: str,
    context: str = "",
    translation: str = "",
) -> dict[str, Any]:
    """Evaluate a French translation against Darija and optional context.

    The returned dictionary is JSON-serializable. With no context, contextual
    accuracy is ``None`` and the overall average uses the other three scores.
    Invalid input raises ``ValueError`` or ``TypeError``; request and response
    failures raise ``EvaluationError``.
    """
    if not isinstance(darija_text, str):
        raise TypeError("darija_text must be a string.")
    if not darija_text.strip():
        raise ValueError("darija_text must be a non-empty string.")
    if not isinstance(context, str):
        raise TypeError("context must be a string.")
    if not isinstance(translation, str):
        raise TypeError("translation must be a string.")
    if not translation.strip():
        raise ValueError("translation must be a non-empty string.")

    has_context = bool(context.strip())
    comparison = {
        "darija_text": darija_text.strip(),
        "context": context.strip(),
        "french_translation": translation.strip(),
    }
    messages = [
        {"role": "system", "content": _load_judge_prompt()},
        {
            "role": "user",
            "content": json.dumps(comparison, ensure_ascii=False, indent=2),
        },
    ]

    try:
        response_text = send_messages(
            messages,
            response_format=_EVALUATION_RESPONSE_FORMAT,
        )
    except RuntimeError as exc:
        # The Gemini wrapper provides safe messages without raw provider details.
        raise EvaluationError(str(exc)) from exc

    return _normalize_evaluation(_parse_json_response(response_text), has_context)
