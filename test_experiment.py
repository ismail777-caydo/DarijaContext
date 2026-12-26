"""Run the five-example baseline vs context-aware pilot experiment."""

import csv
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from src.evaluator import EvaluationError, evaluate_translation
from src.translator import TranslationError, translate


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "darija_dataset.csv"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "pilot_results.csv"
PILOT_SIZE = 5

RESULT_FIELDS = [
    "id",
    "darija_text",
    "baseline_translation",
    "context_aware_translation",
    "baseline_semantic_fidelity",
    "context_aware_semantic_fidelity",
    "baseline_french_fluency",
    "context_aware_french_fluency",
    "baseline_contextual_accuracy",
    "context_aware_contextual_accuracy",
    "baseline_tone_emotion_preservation",
    "context_aware_tone_emotion_preservation",
    "baseline_overall_average",
    "context_aware_overall_average",
]

CRITERIA = (
    "semantic_fidelity",
    "french_fluency",
    "contextual_accuracy",
    "tone_emotion_preservation",
)


class PilotExperimentError(RuntimeError):
    """Raised when the pilot cannot complete without losing evaluation data."""


def load_pilot_examples() -> list[dict[str, str]]:
    """Load the first five examples from the project dataset."""
    try:
        with DATASET_PATH.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            required_fields = {"id", "darija_text", "context"}
            if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
                raise PilotExperimentError(
                    "Dataset must include id, darija_text, and context columns."
                )
            examples = list(reader)[:PILOT_SIZE]
    except (OSError, csv.Error) as exc:
        raise PilotExperimentError(f"Could not read the dataset: {exc}") from exc

    if len(examples) != PILOT_SIZE:
        raise PilotExperimentError(
            f"Expected at least {PILOT_SIZE} dataset examples; found {len(examples)}."
        )
    for index, example in enumerate(examples, start=1):
        for field in ("id", "darija_text", "context"):
            if not example.get(field, "").strip():
                raise PilotExperimentError(
                    f"Dataset example {index} has an empty {field} field."
                )
    return examples


def _call(label: str, function: Callable[..., Any], *args: Any) -> Any:
    """Run one translation or evaluation step with a useful safe error."""
    try:
        return function(*args)
    except (TranslationError, EvaluationError, ValueError, TypeError) as exc:
        raise PilotExperimentError(f"{label} failed: {exc}") from exc
    except Exception as exc:
        # Avoid displaying arbitrary provider exception text that could include
        # request details; the known client/evaluator errors above are sanitized.
        raise PilotExperimentError(
            f"{label} failed with {type(exc).__name__}."
        ) from exc


def _score(evaluation: dict[str, Any], criterion: str, label: str) -> int | float:
    """Return one required numeric score, rejecting missing or N/A values."""
    try:
        score = evaluation[criterion]["score"]
    except (KeyError, TypeError) as exc:
        raise PilotExperimentError(
            f"{label} did not return a score for {criterion}."
        ) from exc
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise PilotExperimentError(
            f"{label} returned a non-numeric score for {criterion}."
        )
    if (
        (isinstance(score, float) and not math.isfinite(score))
        or score < 0
        or score > 10
    ):
        raise PilotExperimentError(
            f"{label} returned an invalid score for {criterion}; expected a finite value from 0 to 10."
        )
    return score


def _overall_average(evaluation: dict[str, Any], label: str) -> int | float:
    """Return a validated overall average without substituting invalid values."""
    try:
        average = evaluation["overall_average"]
    except (KeyError, TypeError) as exc:
        raise PilotExperimentError(
            f"{label} did not return an overall average."
        ) from exc

    if isinstance(average, bool) or not isinstance(average, (int, float)):
        raise PilotExperimentError(
            f"{label} returned a non-numeric overall average."
        )
    if (
        (isinstance(average, float) and not math.isfinite(average))
        or average < 0
        or average > 10
    ):
        raise PilotExperimentError(
            f"{label} returned an invalid overall average; expected a finite value from 0 to 10."
        )
    return average


def run_pilot() -> list[dict[str, Any]]:
    """Generate and judge both variants for the first five dataset examples."""
    examples = load_pilot_examples()
    results: list[dict[str, Any]] = []

    for example in examples:
        example_id = example["id"]
        darija_text = example["darija_text"]
        context = example["context"]

        # The baseline translator receives no context. The judge later receives
        # the same original context for both candidate translations.
        baseline_translation = _call(
            f"Example {example_id} baseline translation", translate, darija_text, ""
        )
        context_aware_translation = _call(
            f"Example {example_id} context-aware translation",
            translate,
            darija_text,
            context,
        )
        baseline_evaluation = _call(
            f"Example {example_id} baseline evaluation",
            evaluate_translation,
            darija_text,
            context,
            baseline_translation,
        )
        context_aware_evaluation = _call(
            f"Example {example_id} context-aware evaluation",
            evaluate_translation,
            darija_text,
            context,
            context_aware_translation,
        )

        row: dict[str, Any] = {
            "id": example_id,
            "darija_text": darija_text,
            "baseline_translation": baseline_translation,
            "context_aware_translation": context_aware_translation,
        }
        for criterion in CRITERIA:
            row[f"baseline_{criterion}"] = _score(
                baseline_evaluation, criterion, f"Example {example_id} baseline evaluation"
            )
            row[f"context_aware_{criterion}"] = _score(
                context_aware_evaluation,
                criterion,
                f"Example {example_id} context-aware evaluation",
            )
        row["baseline_overall_average"] = _overall_average(
            baseline_evaluation, f"Example {example_id} baseline evaluation"
        )
        row["context_aware_overall_average"] = _overall_average(
            context_aware_evaluation,
            f"Example {example_id} context-aware evaluation",
        )
        results.append(row)

    return results


def save_results(results: list[dict[str, Any]]) -> None:
    """Write to a temporary CSV and replace the results file after success."""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=RESULTS_PATH.parent,
            prefix=f".{RESULTS_PATH.name}.",
            suffix=".tmp",
            delete=False,
        ) as csv_file:
            temporary_path = Path(csv_file.name)
            writer = csv.DictWriter(csv_file, fieldnames=RESULT_FIELDS)
            writer.writeheader()
            writer.writerows(results)
        os.replace(temporary_path, RESULTS_PATH)
        temporary_path = None
    except Exception as exc:
        raise PilotExperimentError(f"Could not save pilot results: {exc}") from exc
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def main() -> int:
    print(
        "WARNING: This is a 5-example pilot and is not a statistically conclusive evaluation.",
        file=sys.stderr,
    )
    try:
        results = run_pilot()
        save_results(results)
    except PilotExperimentError as exc:
        print(f"Pilot experiment stopped: {exc}", file=sys.stderr)
        print("No new results file was written.", file=sys.stderr)
        return 1

    print(f"Pilot complete: saved {len(results)} examples to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
