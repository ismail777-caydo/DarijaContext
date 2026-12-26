"""Reusable Google Gemini client wrapper for chat-style application messages."""

import math
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai._interactions import APITimeoutError


load_dotenv()

DEFAULT_MODEL = "gemini-3.8-flash"
REQUEST_TIMEOUT_SECONDS = 60


def _get_client() -> genai.Client:
    """Create a Gemini Developer API client from GEMINI_API_KEY."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your environment or local .env file."
        )
    return genai.Client(api_key=api_key)


def _status_code(exc: Exception) -> int | None:
    """Read a numeric HTTP status from a Google SDK error, if available."""
    for attribute in ("code", "status_code", "statusCode"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _safe_retry_after_seconds(exc: Exception) -> int | None:
    """Parse a Retry-After duration without returning raw header contents."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    try:
        value = headers.get("retry-after") if headers is not None else None
    except (AttributeError, TypeError):
        return None

    if not isinstance(value, str):
        return None
    value = value.strip()

    if value.isascii() and value.isdecimal():
        if len(value) > 9:
            return None
        return int(value)

    try:
        retry_at = parsedate_to_datetime(value)
        if not isinstance(retry_at, datetime):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(
            0,
            math.ceil((retry_at - datetime.now(timezone.utc)).total_seconds()),
        )
    except (OverflowError, TypeError, ValueError):
        return None


def _provider_error_message(exc: Exception) -> str:
    """Return a useful provider error without exposing raw exception details."""
    code = _status_code(exc)
    error_name = type(exc).__name__

    if code == 429 or error_name == "RateLimitError":
        message = "Gemini rate limit reached. Please wait before trying again."
        retry_after = _safe_retry_after_seconds(exc)
        if retry_after is not None:
            unit = "second" if retry_after == 1 else "seconds"
            message += f" Suggested wait: about {retry_after} {unit}."
        return message
    if code == 401 or error_name == "AuthenticationError":
        return "Gemini authentication failed. Check that GEMINI_API_KEY is valid."
    if code == 403 or error_name == "PermissionDeniedError":
        return (
            "Gemini access was denied. Check API key permissions and model access."
        )
    if code is not None:
        return f"Gemini API request failed (HTTP {code}). Check the model and API configuration."
    return f"Gemini request failed ({error_name}). Check the API configuration and try again."


def send_messages(
    messages: Sequence[Mapping[str, str]],
    model: str | None = None,
    **generation_options: Any,
) -> str:
    """Send system/user messages with Gemini Interactions and return text.

    System messages become ``system_instruction``. User messages are joined in
    order as the interaction input. Gemini generation options, including
    ``response_format`` for structured output, are passed to the interaction.
    Set ``GEMINI_MODEL`` to configure the default model.
    """
    selected_model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
    system_instructions: list[str] = []
    user_inputs: list[str] = []

    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            raise TypeError("Each message content must be a string.")
        if role == "system":
            system_instructions.append(content)
        elif role == "user":
            user_inputs.append(content)
        else:
            raise ValueError(
                f"Unsupported message role {role!r}; expected 'system' or 'user'."
            )

    if not user_inputs:
        raise ValueError("At least one user message is required.")

    interaction_options = dict(generation_options)
    if system_instructions:
        interaction_options["system_instruction"] = "\n\n".join(system_instructions)

    client = _get_client()
    try:
        with client:
            interaction = client.interactions.create(
                model=selected_model,
                input="\n\n".join(user_inputs),
                timeout=REQUEST_TIMEOUT_SECONDS,
                **interaction_options,
            )
    except (APITimeoutError, TimeoutError, httpx.TimeoutException) as exc:
        raise RuntimeError(
            f"Gemini request timed out after {REQUEST_TIMEOUT_SECONDS} seconds. "
            "Please check your internet connection and try again."
        ) from exc
    except Exception as exc:
        raise RuntimeError(_provider_error_message(exc)) from exc

    if not interaction.output_text:
        raise RuntimeError("Gemini returned no text in its response.")
    return interaction.output_text
