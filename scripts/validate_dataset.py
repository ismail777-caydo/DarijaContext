"""Read-only validation checks for the DarijaContext translation dataset."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = (
    "id",
    "darija_text",
    "context",
    "reference_french",
    "category",
    "ambiguity_notes",
    "validated_by_human",
)
TEXT_COLUMNS = (
    "darija_text",
    "context",
    "reference_french",
    "category",
    "ambiguity_notes",
)
TRANSLATION_COLUMNS = ("darija_text", "reference_french")
MIN_TRANSLATION_CHARACTERS = 3
MAX_TRANSLATION_CHARACTERS = 500


def _normalise_text(value: Any) -> str:
    """Trim and collapse whitespace for duplicate comparisons."""
    return " ".join(str(value or "").split()).casefold()


def _describe_duplicates(
    title: str, occurrences: dict[Any, list[tuple[int, str]]]
) -> list[str]:
    lines: list[str] = []
    for matches in occurrences.values():
        if len(matches) < 2:
            continue
        locations = ", ".join(
            f"ligne {line_number} (id={row_id!r})" for line_number, row_id in matches
        )
        lines.append(f"{title} : {locations}")
    return lines


def validate_dataset(csv_path: Path) -> int:
    """Validate a CSV without changing it; return a process exit code."""
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            columns = reader.fieldnames
            if columns is None:
                print(f"Erreur : le fichier CSV est vide ou sans en-tête : {csv_path}")
                return 2

            missing_columns = [column for column in REQUIRED_COLUMNS if column not in columns]
            if missing_columns:
                print("Erreur : colonnes requises manquantes : " + ", ".join(missing_columns))
                print("Colonnes trouvées : " + ", ".join(columns))
                return 2

            rows = list(reader)
    except OSError as exc:
        print(f"Erreur de lecture du fichier {csv_path} : {exc}")
        return 2
    except (csv.Error, UnicodeError) as exc:
        print(f"Erreur de format ou d’encodage CSV : {exc}")
        return 2

    errors: list[str] = []
    warnings: list[str] = []
    id_occurrences: dict[str, list[tuple[int, str]]] = defaultdict(list)
    expression_occurrences: dict[str, list[tuple[int, str]]] = defaultdict(list)
    pair_occurrences: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    validated_count = 0
    unvalidated_count = 0

    for line_number, row in enumerate(rows, start=2):
        row_id = str(row.get("id") or "").strip()

        for column in REQUIRED_COLUMNS:
            value = row.get(column)
            if value is None or value == "":
                errors.append(f"Ligne {line_number} (id={row_id!r}) : valeur manquante pour {column}.")

        for column in TEXT_COLUMNS:
            value = row.get(column)
            if value is not None and not value.strip():
                errors.append(
                    f"Ligne {line_number} (id={row_id!r}) : valeur vide ou composée d’espaces pour {column}."
                )

        if row_id:
            id_occurrences[row_id].append((line_number, row_id))

        expression = _normalise_text(row.get("darija_text"))
        context = _normalise_text(row.get("context"))
        if expression:
            expression_occurrences[expression].append((line_number, row_id))
            pair_occurrences[(expression, context)].append((line_number, row_id))

        validation_value = str(row.get("validated_by_human") or "").strip().casefold()
        if validation_value == "true":
            validated_count += 1
        elif validation_value == "false":
            unvalidated_count += 1
        else:
            errors.append(
                f"Ligne {line_number} (id={row_id!r}) : validated_by_human invalide ({row.get('validated_by_human')!r}); valeurs permises : true ou false."
            )

        for column in TRANSLATION_COLUMNS:
            value = row.get(column)
            if not isinstance(value, str) or not value.strip():
                continue
            length = len(value.strip())
            if length < MIN_TRANSLATION_CHARACTERS:
                warnings.append(
                    f"Ligne {line_number} (id={row_id!r}) : {column} très court ({length} caractère(s))."
                )
            elif length > MAX_TRANSLATION_CHARACTERS:
                warnings.append(
                    f"Ligne {line_number} (id={row_id!r}) : {column} très long ({length} caractères)."
                )

    errors.extend(_describe_duplicates("ID dupliqué", id_occurrences))
    errors.extend(_describe_duplicates("Expression Darija dupliquée", expression_occurrences))
    errors.extend(
        _describe_duplicates("Paire Darija-contexte dupliquée", pair_occurrences)
    )

    print(f"Validation du dataset : {csv_path}")
    print(f"Nombre d’exemples : {len(rows)}")
    print(f"Exemples validés par un humain : {validated_count}")
    print(f"Exemples non validés par un humain : {unvalidated_count}")
    print(f"Anomalies bloquantes : {len(errors)}")
    print(f"Alertes de longueur : {len(warnings)}")

    if errors:
        print("\nAnomalies :")
        for message in errors:
            print(f"- {message}")
    if warnings:
        print("\nAlertes :")
        for message in warnings:
            print(f"- {message}")

    if errors:
        print("\nRésultat : validation échouée.")
        return 1
    print("\nRésultat : aucune anomalie bloquante détectée.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Valide la structure et le contenu du dataset DarijaContext sans le modifier."
    )
    parser.add_argument(
        "--csv-path",
        "-c",
        type=Path,
        default=Path("data/darija_dataset.csv"),
        help="chemin du CSV à valider (défaut : data/darija_dataset.csv)",
    )
    args = parser.parse_args()
    return validate_dataset(args.csv_path)


if __name__ == "__main__":
    raise SystemExit(main())
