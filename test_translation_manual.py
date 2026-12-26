from src.translator import translate


if __name__ == "__main__":
    darija_text = "واخا زعما أنا مقلق منك، ولكن ما بغيتش نخسر صداقتنا."
    context = (
        "Deux amis discutent après un désaccord. L'un exprime sa colère, "
        "mais souhaite préserver leur amitié."
    )

    baseline_translation = translate(darija_text)
    context_aware_translation = translate(darija_text, context=context)

    print("BASELINE (WITHOUT CONTEXT)")
    print(baseline_translation)
    print("\nCONTEXT-AWARE TRANSLATION")
    print(context_aware_translation)
