"""Minimal manual connection check for the Gemini API."""

import sys

from src.llm_client import send_messages


def main() -> int:
    messages = [
        {
            "role": "user",
            "content": "Réponds uniquement par: Connexion Gemini réussie.",
        }
    ]

    try:
        response = send_messages(messages)
    except RuntimeError as exc:
        # llm_client provides safe, user-facing messages for known failures.
        print(f"Échec de la connexion Gemini : {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Avoid printing raw provider exception details, which may contain
        # request metadata that should stay private.
        print(
            f"Échec de la connexion Gemini ({type(exc).__name__}).",
            file=sys.stderr,
        )
        return 1

    print(response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
