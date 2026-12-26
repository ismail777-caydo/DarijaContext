"""Run local Darija-to-French inference with the fine-tuned mT5 model."""

from __future__ import annotations

import re
from typing import Any

import streamlit as st


MODEL_REPOSITORY = "ismailelmajdi/DarijaContext-mT5"


class TranslationError(RuntimeError):
    """Raised when the local translation model cannot load or generate text."""


class EmptyTranslationError(TranslationError):
    """Raised when the model output contains no usable translation text."""


@st.cache_resource(show_spinner=False)
def _load_translation_resources() -> tuple[Any, Any, Any]:
    """Load and cache tokenizer and model, selecting CUDA when available."""
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except Exception as exc:
        raise TranslationError(
            "Les dépendances du modèle sont absentes. Installez torch, "
            "transformers et sentencepiece depuis requirements.txt."
        ) from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_REPOSITORY,
            use_fast=True,
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_REPOSITORY)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        return tokenizer, model, device
    except Exception as exc:
        raise TranslationError(
            "Impossible de charger le modèle mT5 depuis Hugging Face. "
            "Vérifiez la connexion, l’accès au dépôt et les fichiers du modèle."
        ) from exc


def translate(darija_text: str, context: str = "") -> str:
    """Translate a Darija expression locally, optionally using its context.

    The input format matches the one used during training:
    ``Traduire en français: {darija_text} Contexte: {context}``.

    Raises:
        ValueError: If ``darija_text`` is empty or whitespace only.
        TypeError: If either input is not a string.
        TranslationError: If model loading or generation fails.
    """
    if not isinstance(darija_text, str):
        raise TypeError("darija_text doit être une chaîne de caractères.")
    if not darija_text.strip():
        raise ValueError("Veuillez saisir une expression en Darija.")
    if not isinstance(context, str):
        raise TypeError("context doit être une chaîne de caractères.")

    source_text = (
        f"Traduire en français: {darija_text.strip()} "
        f"Contexte: {context.strip()}"
    )

    tokenizer, model, device = _load_translation_resources()
    try:
        encoded_input = tokenizer(
            source_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(device)

        import torch

        with torch.inference_mode():
            generated_tokens = model.generate(
                **encoded_input,
                max_new_tokens=128,
                num_beams=4,
                early_stopping=True,
            )

        decoded_outputs = tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
        )
        decoded_text = decoded_outputs[0] if decoded_outputs else ""
        translation = re.sub(
            r"<(?:extra_id_\d+|pad|/s|s|unk)>",
            " ",
            decoded_text,
            flags=re.IGNORECASE,
        )
        translation = re.sub(r"\s+", " ", translation).strip()
    except Exception as exc:
        raise TranslationError(
            "La génération de la traduction a échoué. Réessayez avec une "
            "expression plus courte ou vérifiez les ressources disponibles."
        ) from exc

    if not translation or not any(character.isalnum() for character in translation):
        raise EmptyTranslationError(
            "Le modèle n’a pas généré de texte de traduction exploitable. "
            "Essayez une autre formulation."
        )
    return translation
