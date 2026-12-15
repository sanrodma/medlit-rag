from medlitrag.fallback_corpus import load_demo_passages
from medlitrag.retrieval.bm25 import BM25Index
from medlitrag.retrieval.fusion import reciprocal_rank_fusion


def test_bm25_acronym_and_rare_term():
    index = BM25Index(load_demo_passages())
    results = index.search("asthma")
    assert results[0][0].title == "Asthma"


def test_rrf_combines_results():
    passages = load_demo_passages()
    dense = [(passages[0], 1.0), (passages[1], 0.5)]
    lexical = [(passages[1], 1.0), (passages[0], 0.5)]
    fused = reciprocal_rank_fusion(dense, lexical)
    assert {item[0].id for item in fused} == {passages[0].id, passages[1].id}


def test_bm25_metadata_filters_exclude_other_sources_and_years():
    index = BM25Index(load_demo_passages())
    results = index.search("hypertension", source="MedlinePlus", publication_year=2026)
    assert results
    assert all(p.source == "MedlinePlus" and p.publication_year == 2026 for p, _ in results)


def test_bm25_question_stopwords_do_not_retrieve_unrelated_passages():
    index = BM25Index(load_demo_passages())

    results = index.search("What is alkaptonuria?")

    assert [passage.title for passage, _ in results] == ["Alkaptonuria"]
