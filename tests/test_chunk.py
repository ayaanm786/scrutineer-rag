from scrutineer.chunk import MAX_WORDS, make_chunks, words
from scrutineer.parse import Article, Paragraph


def article(*paragraphs: str, **changes) -> Article:
    fields = {
        "section": "D",
        "number": "D5.1.1",
        "title": "",
        "chapter": "Article D5: Excluded costs",
        "parent": "Exclusions",
        "box": [3, 100, 114],
    }
    found = [Paragraph(text, [[3 + i, 100, 200]]) for i, text in enumerate(paragraphs)]
    return Article(**(fields | changes), paragraphs=found)


def test_short_article_is_one_chunk_with_its_place_in_the_header():
    (chunk,) = make_chunks([article("Marketing costs are excluded.")])
    assert chunk.label == "Article D5.1.1"
    assert chunk.header == (
        "Section D (Financial - F1 Teams) > Article D5: Excluded costs > Exclusions > D5.1.1"
    )
    assert chunk.search_text.endswith("Marketing costs are excluded.")


def test_long_article_is_split_and_repeats_its_opening_line():
    items = [f"{n}. " + "cost " * 90 for n in range(6)]
    chunks = make_chunks([article("These costs must be excluded:", *items)])
    assert len(chunks) > 1
    assert all(c.text.startswith("These costs must be excluded:") for c in chunks)
    assert sum(c.text.count("cost ") for c in chunks) >= 6 * 89  # nothing is lost


def test_text_without_sentences_is_still_split():
    chunks = make_chunks([article("cell " * 700)])
    assert len(chunks) == 3
    assert all(words(c.text) <= MAX_WORDS for c in chunks)


def test_long_table_is_split_between_its_rows():
    row = "part | " + "value " * 40
    chunks = make_chunks([article("\n".join([row.strip()] * 12))])
    assert len(chunks) > 1
    assert all(line.startswith("part | ") for c in chunks for line in c.text.split("\n"))


def test_highlight_has_one_area_per_page():
    (chunk,) = make_chunks([article("First page.", "Second page.")])
    assert chunk.boxes == [[3, 100, 200], [4, 100, 200]]
    assert chunk.page == 3


def test_future_rules_say_so_in_label_and_header():
    (chunk,) = make_chunks([article("A new rule.", year=2027)])
    assert chunk.label == "Article D5.1.1 (2027)"
    assert chunk.header.startswith("Approved change for 2027, not in force in 2026.")


def test_reranker_sees_only_the_closest_headings():
    now, later = make_chunks([article("Text."), article("Text.", year=2027)])
    assert "Section" not in now.rerank_text
    assert now.rerank_text.count(" > ") == 1
    assert "(2027)" in later.rerank_text
