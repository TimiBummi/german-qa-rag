from evaluate.metrics import (
    exact_match,
    max_over_refs,
    normalize,
    reciprocal_rank,
    recall_at_k,
    token_f1,
    token_recall,
)


def test_normalize_strips_case_punctuation_whitespace():
    assert normalize("  Die  Berliner Mauer!  ") == "die berliner mauer"


def test_normalize_keeps_umlauts():
    assert normalize("Größe, Übermaß.") == "größe übermaß"


def test_exact_match():
    assert exact_match("RWTH Aachen.", "rwth aachen") == 1.0
    assert exact_match("an der RWTH Aachen", "RWTH Aachen") == 0.0


def test_token_f1_partial_overlap():
    # pred 4 tokens, gold 2 tokens, 2 in common → P=0.5, R=1 → F1=2/3
    assert abs(token_f1("an der RWTH Aachen", "RWTH Aachen") - 2 / 3) < 1e-9


def test_token_f1_edge_cases():
    assert token_f1("", "") == 1.0
    assert token_f1("", "x") == 0.0
    assert token_f1("a b", "c d") == 0.0


def test_max_over_refs_takes_best_reference():
    assert max_over_refs(exact_match, "1961", ["August 1961", "1961"]) == 1.0


def test_retrieval_metrics():
    ids = ["a", "b", "c"]
    assert recall_at_k(ids, "b", 1) == 0.0
    assert recall_at_k(ids, "b", 3) == 1.0
    assert reciprocal_rank(ids, "c") == 1 / 3
    assert reciprocal_rank(ids, "z") == 0.0


def test_token_recall_ignores_extra_words():
    assert token_recall("Der Aufzug wird in Rottweil getestet.", "Rottweil") == 1.0
    assert token_recall("RWTH Aachen", "An der RWTH Aachen") == 0.5
    assert token_recall("Köln", "Rottweil") == 0.0
