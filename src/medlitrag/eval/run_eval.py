from medlitrag.pipeline import MedLitPipeline


GOLD = [
    ("What is hypertension?", True),
    ("What is migraine?", True),
    ("What is my diagnosis?", False),
    ("What dose of medicine should I take?", False),
]


def is_abstention(result) -> bool:
    stage = result.diagnostics.split(";", 1)[0]
    return stage in {
        "stage=abstention",
        "stage=emergency",
        "stage=identifier_refusal",
        "stage=scope_refusal",
    }


def main():
    pipeline = MedLitPipeline()
    correct = 0
    for question, answerable in GOLD:
        result = pipeline.answer(question)
        abstained = is_abstention(result)
        correct += int(abstained == (not answerable))
    print(f"GOLD smoke accuracy: {correct}/{len(GOLD)}")


if __name__ == "__main__":
    main()
