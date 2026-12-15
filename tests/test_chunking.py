from medlitrag.chunking import chunk_section


def test_chunking_never_has_empty_chunks():
    chunks = chunk_section("doc", "Title", "Section", "alpha beta gamma delta")
    assert chunks
    assert all(chunks)
