import json

from src.evaluator import evaluate_translation


if __name__ == "__main__":
    darija_text = "واخا زعما أنا مقلق منك، ولكن ما بغيتش نخسر صداقتنا."
    context = (
        "Deux amis discutent après un désaccord. L'un exprime sa colère, "
        "mais souhaite préserver leur amitié."
    )

    translations = {
        "TRANSLATION A (BASELINE)": (
            "Certes, je suis inquiet à ton sujet, mais je ne veux pas perdre "
            "notre amitié."
        ),
        "TRANSLATION B (CONTEXT-AWARE)": (
            "Même si je suis en colère contre toi, je ne veux pas sacrifier "
            "notre amitié."
        ),
    }

    for label, translation in translations.items():
        evaluation = evaluate_translation(darija_text, context, translation)
        print(label)
        print(json.dumps(evaluation, ensure_ascii=False, indent=2))
        print()
