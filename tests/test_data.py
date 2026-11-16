from qa.data import passage_id, title_of, unique_passages


def test_unique_passages_dedups_on_stripped_text_and_keeps_order():
    rows = [
        {"context": "Köln\n\nDer Dom ..."},
        {"context": "Berlin\n\nDie Mauer ..."},
        {"context": "  Köln\n\nDer Dom ...  "},  # same passage, extra whitespace
    ]
    passages = unique_passages(rows)
    assert [p.title for p in passages] == ["Köln", "Berlin"]
    assert passages[0].id == passage_id("Köln\n\nDer Dom ...")


def test_title_is_first_line():
    assert title_of("Aufzugsanlage\n\n=== Seilloser Aufzug ===\nText") == "Aufzugsanlage"
