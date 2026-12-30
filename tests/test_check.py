from scrutineer.check import check_answer, cited_numbers, numbers_in

PIT_LANE = "A speed limit of 80km/h. Fined €100 for each km/h, up to a maximum of €1,000."
ENGINE = "All engines must have six cylinders. Capacity must be 1600cc. A 0.70 litre sample."


def test_correct_answer_passes():
    result = check_answer("The limit is 80 km/h [1].", "How fast?", [PIT_LANE, ENGINE])
    assert result["passed"]
    assert result["cited"] == [1]


def test_wrong_number_is_caught():
    result = check_answer("The limit is 60 km/h [1].", "How fast?", [PIT_LANE])
    assert not result["passed"]
    assert result["unsupported_numbers"] == ["60"]


def test_number_from_a_passage_that_is_not_cited_is_caught():
    result = check_answer("The limit is 80 km/h [2].", "How fast?", [PIT_LANE, ENGINE])
    assert result["unsupported_numbers"] == ["80"]


def test_citation_to_a_missing_passage_is_caught():
    result = check_answer("The limit is 80 km/h [1][7].", "How fast?", [PIT_LANE])
    assert result["invalid_citations"] == [7]
    assert not result["passed"]


def test_answer_without_citation_fails():
    assert not check_answer("It is limited.", "How fast?", [PIT_LANE])["passed"]


def test_number_repeated_from_the_question_is_fine():
    answer = "No, 100 km/h is too fast: the limit is 80 km/h [1]."
    assert check_answer(answer, "Can I drive 100 km/h?", [PIT_LANE])["passed"]


def test_the_same_number_can_be_written_in_different_ways():
    assert numbers_in("€1,000") == numbers_in("1 000") == numbers_in("1000") == {"1000"}
    assert numbers_in("215’000") == numbers_in("215'000") == {"215000"}
    assert numbers_in("six cylinders") == {"6"}
    assert numbers_in("0.70 litre") == {"0.7"}


def test_large_numbers_are_compared_exactly():
    assert numbers_in("USD 215,000,000") == {"215000000"}
    assert numbers_in("215,000,001") != numbers_in("215,000,000")


def test_table_in_thousands():
    table = "US Dollars (‘000) | Euros (‘000)\n215’000 | 198’663"
    assert check_answer("The cap is $215,000,000 [1].", "How much?", [table])["passed"]
    assert not check_answer("The cap is $216,000,000 [1].", "How much?", [table])["passed"]


def test_article_numbers_and_citations_are_not_values():
    assert numbers_in("Article B1.6.3 and C5 say 80 [2]") == {"80"}


def test_grouped_citations():
    assert cited_numbers("Both apply [1, 3]. Also [2][3].") == [1, 2, 3]
