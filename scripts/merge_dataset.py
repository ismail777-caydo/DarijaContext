"""Validate and safely merge the DarijaContext dataset and first batch."""

from __future__ import annotations

import csv
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


ORIGINAL_PATH = Path("data/darija_dataset.csv")
BATCH_PATH = Path("data/darija_batch_001.csv")
OUTPUT_PATH = Path("data/darija_dataset_merged.csv")
EXPECTED_COLUMNS = (
    "id",
    "darija_text",
    "context",
    "reference_french",
    "category",
    "ambiguity_notes",
    "validated_by_human",
)


def _normalise_text(value: Any) -> str:
    """Normalise whitespace and case for duplicate detection only."""
    return " ".join(str(value or "").split()).casefold()


def _read_csv(path: Path) -> tuple[list[str] | None, list[dict[str, str | None]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        return reader.fieldnames, list(reader)


def _report_duplicates(
    label: str, occurrences: dict[Any, list[tuple[str, int, str]]]
) -> list[str]:
    messages: list[str] = []
    for locations in occurrences.values():
        if len(locations) < 2:
            continue
        description = ", ".join(
            f"{source} ligne {line_number} (id={row_id!r})"
            for source, line_number, row_id in locations
        )
        messages.append(f"{label} : {description}.")
    return messages


def _validate_sources(
    original_rows: list[dict[str, str | None]],
    batch_rows: list[dict[str, str | None]],
) -> tuple[list[str], int, int]:
    errors: list[str] = []
    id_occurrences: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    expression_occurrences: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    pair_occurrences: dict[
        tuple[str, str], list[tuple[str, int, str]]
    ] = defaultdict(list)
    validated_count = 0
    unvalidated_count = 0

    for source_name, rows in ((ORIGINAL_PATH, original_rows), (BATCH_PATH, batch_rows)):
        source_label = str(source_name)
        for line_number, row in enumerate(rows, start=2):
            row_id = str(row.get("id") or "").strip()
            if None in row:
                errors.append(
                    f"{source_label} ligne {line_number} (id={row_id!r}) : nombre de champs supérieur au nombre de colonnes."
                )

            for column in EXPECTED_COLUMNS:
                value = row.get(column)
                if value is None or not value.strip():
                    errors.append(
                        f"{source_label} ligne {line_number} (id={row_id!r}) : champ requis vide ou manquant ({column})."
                    )

            if row_id:
                id_occurrences[row_id].append((source_label, line_number, row_id))

            expression = _normalise_text(row.get("darija_text"))
            context = _normalise_text(row.get("context"))
            if expression:
                expression_occurrences[expression].append(
                    (source_label, line_number, row_id)
                )
                pair_occurrences[(expression, context)].append(
                    (source_label, line_number, row_id)
                )

            validation_value = str(row.get("validated_by_human") or "").strip().casefold()
            if validation_value == "true":
                validated_count += 1
            elif validation_value == "false":
                unvalidated_count += 1
            else:
                errors.append(
                    f"{source_label} ligne {line_number} (id={row_id!r}) : validated_by_human doit valoir true ou false."
                )

    errors.extend(_report_duplicates("ID dupliqué", id_occurrences))
    errors.extend(
        _report_duplicates("Expression Darija dupliquée", expression_occurrences)
    )
    errors.extend(
        _report_duplicates("Paire Darija-contexte dupliquée", pair_occurrences)
    )
    return errors, validated_count, unvalidated_count


def _write_output(rows: list[dict[str, str | None]]) -> None:
    """Write to a sibling temporary file and replace output after success."""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=OUTPUT_PATH.parent,
            prefix=f".{OUTPUT_PATH.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            writer = csv.DictWriter(
                temporary_file,
                fieldnames=EXPECTED_COLUMNS,
                extrasaction="raise",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, OUTPUT_PATH)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def main() -> int:
    try:
        original_columns, original_rows = _read_csv(ORIGINAL_PATH)
        batch_columns, batch_rows = _read_csv(BATCH_PATH)
    except (OSError, csv.Error, UnicodeError) as exc:
        print(f"Erreur de lecture des fichiers CSV : {exc}")
        print("Fusion annulée; le fichier de sortie n’a pas été créé ni remplacé.")
        return 2

    errors: list[str] = []
    if original_columns != batch_columns:
        errors.append(
            "Les colonnes des deux fichiers ne sont pas identiques ou dans le même ordre."
        )
    if original_columns != list(EXPECTED_COLUMNS):
        errors.append(
            "Le schéma CSV ne correspond pas aux sept colonnes attendues dans l’ordre prévu."
        )

    if errors:
        for message in errors:
            print(f"- {message}")
        print("Fusion annulée; le fichier de sortie n’a pas été créé ni remplacé.")
        return 1

    errors, validated_count, unvalidated_count = _validate_sources(
        original_rows, batch_rows
    )
    total_count = len(original_rows) + len(batch_rows)
    print("Résumé de validation de la fusion")
    print(f"Exemples au total : {total_count}")
    print(f"Exemples validés par un humain : {validated_count}")
    print(f"Exemples non validés par un humain : {unvalidated_count}")
    print(f"Anomalies bloquantes : {len(errors)}")

    if errors:
        print("\nFusion annulée :")
        for message in errors:
            print(f"- {message}")
        print("Le fichier de sortie n’a pas été créé ni remplacé.")
        return 1

    try:
        _write_output(original_rows + batch_rows)
    except (OSError, csv.Error, UnicodeError, ValueError) as exc:
        print(f"Erreur lors de l’écriture du fichier fusionné : {exc}")
        print("Les fichiers source restent inchangés.")
        return 2

    print(f"Fusion réussie : {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
