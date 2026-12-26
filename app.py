import streamlit as st
from src.translator import EmptyTranslationError, TranslationError, translate

# Configuration de la page
st.set_page_config(
    page_title="DarijaContext",
    page_icon="🌍",
    layout="centered"
)

# Titre
st.title("🌍 DarijaContext")
st.subheader("Traducteur contextuel Darija – Français")

st.write(
    "Traduisez des expressions marocaines en français "
    "en tenant compte de leur contexte."
)

st.divider()

# Zone de saisie
st.header("Traduction")

darija_text = st.text_area(
    "Expression en Darija",
    placeholder="Exemple : واخا زعما أنا مقلق منك...",
    height=120
)

context = st.text_area(
    "Contexte de la conversation",
    placeholder="Exemple : Discussion entre deux amis après un désaccord...",
    height=100
)

# Bouton
if st.button("Traduire", use_container_width=True):
    st.session_state["translation_result"] = None
    st.session_state["translation_error"] = None
    st.session_state["translation_warning"] = None

    if darija_text.strip() == "":
        st.warning("Veuillez saisir une expression en Darija.")

    else:
        try:
            with st.spinner("Chargement du modèle et traduction en cours..."):
                st.session_state["translation_result"] = translate(
                    darija_text,
                    context.strip(),
                )
        except EmptyTranslationError as exc:
            st.session_state["translation_warning"] = str(exc)
        except TranslationError as exc:
            st.session_state["translation_error"] = str(exc)

st.divider()

# Résultat
st.header("Résultat de la traduction")

if st.session_state.get("translation_error"):
    st.error(st.session_state["translation_error"])
elif st.session_state.get("translation_warning"):
    st.warning(st.session_state["translation_warning"])
elif st.session_state.get("translation_result"):
    st.info(st.session_state["translation_result"])
else:
    st.info("La traduction apparaîtra ici.")

# Evaluation
st.header("Évaluation de la traduction")

st.caption(
    "Les critères d'évaluation seront : fidélité, fluidité, "
    "respect du contexte et exactitude."
)
