import pytest

from scrutineer.index import tokenize
from scrutineer.retrieve import MODES, add_official_terms, fuse, season_of


def test_tokenizer_keeps_article_numbers_and_splits_units():
    assert tokenize("What does Article C3.10.1 say?") == ["article", "c3.10.1", "say"]
    assert tokenize("80km/h") == tokenize("80 km/h") == ["80", "km", "h"]
    assert tokenize("Tyres") == tokenize("tyre")


def test_fusion_prefers_items_that_both_lists_like():
    fused = fuse([[1, 2, 3], [3, 4, 5]], k=60)
    assert fused[0] == (3, pytest.approx(1 / 63 + 1 / 61))
    assert [item for item, _ in fused[1:3]] == [1, 2]


def test_fusion_keeps_items_found_by_only_one_list():
    assert {item for item, _ in fuse([[1], [2]])} == {1, 2}


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_the_rule(retriever, mode):
    hits = retriever.search("speed limit in the pit lane", mode=mode, top_k=3)
    assert hits[0].chunk.article == "B1.6.3"


def test_exact_article_number_is_found(retriever):
    assert retriever.search("C9.6.1", mode="bm25")[0].chunk.article == "C9.6.1"


def test_named_article_comes_first_whatever_its_score(retriever):
    hits = retriever.search("Is the speed limit in the Pit Lane in article c9.6.1?")
    assert [h.chunk.article for h in hits[:2]] == ["C9.6.1", "B1.6.3"]
    assert hits[0].named
    assert hits[0].score < hits[1].score


def test_rules_for_later_seasons_only_when_asked(retriever):
    now = retriever.search("What is the Race distance?")
    assert all(hit.chunk.year == 2026 for hit in now)
    later = retriever.search("What is the Race distance in 2027?")
    versions = [hit.chunk.year for hit in later if hit.chunk.article == "B2.5.2"]
    assert versions == [2027]  # not the 2026 rule that it replaces, and not the 2028 one


def test_season_comes_from_the_question():
    assert season_of("race distance in 2028") == 2028
    assert season_of("race distance") == 2026
    assert season_of("who won in 2021") == 2026


def test_hits_explain_where_they_came_from(retriever):
    hit = retriever.search("speed limit in the pit lane")[0]
    assert hit.bm25_rank == 1
    assert hit.dense_rank == 1
    assert hit.fused_rank == 1


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How strong is the halo?", "How strong is the halo? (Secondary Roll Structure)"),
        ("Is DRS allowed?", "Is DRS allowed? (Driver Adjustable Bodywork)"),
        ("What is the MGU-K limit?", "What is the MGU-K limit? (ERS-K)"),
        ("How long is the race?", "How long is the race?"),
    ],
)
def test_everyday_words_get_their_official_name(question, expected):
    assert add_official_terms(question) == expected
