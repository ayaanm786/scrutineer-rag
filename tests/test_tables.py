"""The rows of a table are given as cells: (x0, y0, x1, y1) and their text."""

from scrutineer.tables import _to_lines


def lines(*rows: list[tuple]) -> list[str]:
    texts = {cell: text for row in rows for cell, text in row}
    return [line for _, line in _to_lines([[cell for cell, _ in row] for row in rows], texts)]


def test_head_over_several_rows():
    result = lines(
        [((0, 0, 50, 60), "Position"), ((50, 0, 150, 20), "Points")],
        [((50, 20, 100, 40), "Col. 1"), ((100, 20, 150, 40), "Col. 2")],
        [((50, 40, 100, 60), "<50%"), ((100, 40, 150, 60), ">50%")],
        [((0, 60, 50, 80), "1st"), ((50, 60, 100, 80), "6"), ((100, 60, 150, 80), "25")],
    )
    assert result == ["Position", "1st | Points Col. 1 <50%: 6 | Points Col. 2 >50%: 25"]


def test_money_in_thousands_is_written_in_full():
    result = lines(
        [((0, 0, 50, 20), "US Dollars (‘000)"), ((50, 0, 100, 20), "Euros (‘000)")],
        [((0, 20, 50, 40), "215’000"), ((50, 20, 100, 40), "198’663")],
    )
    assert result == ["US Dollars: 215,000,000 | Euros: 198,663,000"]


def test_table_without_a_head_stays_as_it_is():
    result = lines(
        [((0, 0, 50, 20), "Hard tyres"), ((50, 0, 100, 20), "2")],
        [((0, 20, 50, 40), "Soft tyres"), ((50, 20, 100, 40), "8")],
    )
    assert result == ["Hard tyres | 2", "Soft tyres | 8"]
