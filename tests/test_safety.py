from medlitrag.safety import contains_identifier, looks_personal, is_emergency


def test_identifier_warning():
    assert contains_identifier("Email me at test@example.com")
    assert contains_identifier("My phone is 555-123-4567")


def test_personal_scope_refusal():
    assert looks_personal("What dose should I take?")
    assert looks_personal("Do I have migraine?")


def test_emergency_message():
    assert is_emergency("I have severe chest pain")


def test_general_stroke_question_is_not_mistaken_for_emergency():
    assert not is_emergency("What is a stroke?")
    assert is_emergency("Someone is having a stroke right now")
