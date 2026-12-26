"""Build chat messages for context-aware Moroccan Darija translation."""

from pathlib import Path


_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "translation_prompt.txt"


def _load_system_prompt() -> str:
    """Read the translation instructions stored in the prompts directory."""
    try:
        prompt = _PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(
            f"Could not read translation prompt file: {_PROMPT_PATH}"
        ) from exc

    if not prompt:
        raise RuntimeError(f"Translation prompt file is empty: {_PROMPT_PATH}")
    return prompt


def build_translation_messages(
    darija_text: str,
    context: str = "",
) -> list[dict[str, str]]:
    """Build chat messages for a baseline or context-aware translation.

    When context is omitted or blank, the user message explicitly says that no
    conversation context was provided. The system prompt remains identical in
    both experiment conditions.
    """
    if not isinstance(darija_text, str) or not darija_text.strip():
        raise ValueError("darija_text must be a non-empty string.")
    if not isinstance(context, str):
        raise TypeError("context must be a string.")

    if context.strip():
        context_section = f"Conversation context:\n{context.strip()}"
    else:
        context_section = "Conversation context: No conversation context was provided."

    user_content = (
        f"{context_section}\n\n"
        "Moroccan Darija expression to translate:\n"
        f"{darija_text.strip()}"
    )

    return [
        {"role": "system", "content": _load_system_prompt()},
        {"role": "user", "content": user_content},
    ]
