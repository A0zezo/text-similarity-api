import pytest

import similarity as sim


def test_identical_texts_score_one():
    assert sim.cosine("refund my order", "refund my order") == pytest.approx(1.0)
    assert sim.jaccard("refund my order", "refund my order") == 1.0
    assert sim.edit_ratio("abc", "abc") == 1.0


def test_unrelated_texts_score_low():
    assert sim.cosine("refund my order", "server disk failure") == pytest.approx(0.0)
    assert sim.jaccard("refund my order", "server disk failure") == 0.0


def test_typo_is_caught_by_edit_ratio():
    assert sim.edit_ratio("password", "passwrod") > 0.7
    assert sim.cosine("reset my password", "reset my passwrod") < 1.0


def test_stopwords_ignored():
    assert sim.jaccard("the app crashes", "app crashes") == 1.0


def test_levenshtein_known_values():
    assert sim.levenshtein("kitten", "sitting") == 3
    assert sim.levenshtein("", "abc") == 3
    assert sim.levenshtein("abc", "") == 3


def test_hybrid_is_bounded():
    for a, b in [("a", "b"), ("same text", "same text"), ("", "x")]:
        assert 0.0 <= sim.hybrid(a, b) <= 1.0


def test_index_search_ranks_relevant_first():
    idx = sim.VectorIndex()
    idx.add("1", "how to reset your password")
    idx.add("2", "refund for a duplicate charge")
    idx.add("3", "app crashes on upload")
    hits = idx.search("password reset", k=1)
    assert hits[0].doc_id == "1"
    assert len(idx) == 3


def test_index_remove_and_empty_search():
    idx = sim.VectorIndex()
    assert idx.search("anything") == []
    idx.add("1", "hello world")
    idx.remove("1")
    assert len(idx) == 0
