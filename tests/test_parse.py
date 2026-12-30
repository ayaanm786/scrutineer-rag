"""Parse a small PDF drawn with the same layout as the real regulations."""

import pymupdf
import pytest

from scrutineer.parse import parse_pdf

BLACK, RED = (0, 0, 0), (0xC0 / 255, 0, 0)


@pytest.fixture
def parse(tmp_path):
    def run(rows: list[tuple], grid: tuple = ((), ())) -> dict[str, object]:
        """Each row is (x, y, text) plus optionally "bold", "red" or "struck".

        A grid is the x and y positions of the lines of a table.
        """
        doc = pymupdf.open()
        page = doc.new_page()  # A4
        for x, y, text, *style in rows:
            font = "hebo" if "bold" in style else "helv"
            size = 12 if text.startswith(("ARTICLE", "APPENDIX")) else 11
            colour = RED if "red" in style else BLACK
            page.insert_text((x, y), text, fontname=font, fontsize=size, color=colour)
            if "struck" in style:
                width = pymupdf.get_text_length(text, fontname=font, fontsize=size)
                page.draw_line((x, y - 3.5), (x + width, y - 3.5), width=0.7)
        xs, ys = grid
        for x in xs:
            page.draw_line((x, ys[0]), (x, ys[-1]))
        for y in ys:
            page.draw_line((xs[0], y), (xs[-1], y))
        doc.save(tmp_path / "rules.pdf")
        doc.close()
        return {a.number: a for a in parse_pdf(str(tmp_path / "rules.pdf"), "B")}

    return run


HEADING = (42, 90, "ARTICLE B1: PIT LANE", "bold")


def test_number_title_and_paragraphs(parse):
    articles = parse(
        [
            (42, 70, "This line is before the first article and is ignored"),
            HEADING,
            (42, 120, "B1.6"),
            (92, 120, "Driving in the Pit Lane", "bold"),
            (42, 150, "B1.6.3"),
            (92, 150, "Speed limit"),
            (92, 180, "A speed limit of 80km/h will be"),
            (92, 195, "imposed in the Pit Lane."),
            (92, 220, "The Race Director may change it."),
        ]
    )
    rule = articles["B1.6.3"]
    assert rule.title == "Speed limit"
    assert rule.chapter == "Article B1: PIT LANE"
    assert rule.parent == "Driving in the Pit Lane"
    assert [p.text for p in rule.paragraphs] == [
        "A speed limit of 80km/h will be imposed in the Pit Lane.",
        "The Race Director may change it.",
    ]


def test_red_and_struck_out_text_is_not_a_rule(parse):
    articles = parse(
        [
            HEADING,
            (42, 120, "B1.1"),
            (92, 120, "The limit is now eighty for all cars."),
            (92, 150, "Governance: F1 Commission", "red"),
            (92, 180, "The limit is sixty.", "struck"),
        ]
    )
    assert articles["B1.1"].text == "The limit is now eighty for all cars."


def test_rules_for_later_seasons_are_marked(parse):
    articles = parse(
        [
            HEADING,
            (42, 120, "B1.1"),
            (92, 120, "The rule that is in force today."),
            (42, 160, "Changes for 2027", "bold"),
            (42, 200, "B1.2"),
            (92, 200, "The rule that comes next year."),
        ]
    )
    assert articles["B1.1"].year == 2026
    assert articles["B1.2"].year == 2027


def test_centred_number_belongs_to_the_whole_paragraph(parse):
    articles = parse(
        [
            (42, 90, "APPENDIX B2: PERMITTED WORK", "bold"),
            (48, 120, "2.6 Cable ties may be replaced by the team."),
            (85, 150, "Any bodywork may be repaired where"),
            (48, 157, "2.7"),
            (85, 164, "the damage is patched or bonded."),
        ]
    )
    assert articles["Appendix B2, 2.6"].text == "Cable ties may be replaced by the team."
    assert articles["Appendix B2, 2.7"].text == (
        "Any bodywork may be repaired where the damage is patched or bonded."
    )


def test_one_line_rule_is_not_taken_for_a_title(parse):
    articles = parse(
        [
            HEADING,
            (42, 120, "B1.1.1"),
            (92, 120, "Below 10500rpm the flow must not exceed 0.27*N + 165"),
            (42, 160, "B1.1.2"),
            (92, 160, "Another rule that ends with a full stop."),
        ]
    )
    assert articles["B1.1.1"].text.startswith("Below 10500rpm")
    assert articles["B1.1.1"].title == ""


def test_table_values_keep_their_row_and_column_name(parse):
    table = [
        [(110, "Position"), (210, "Col. 1"), (310, "Col. 2")],
        [(110, "1st"), (210, "6"), (310, "25")],
        [(110, "10th"), (210, " "), (310, "1")],
    ]
    cells = [(x, 195 + 20 * n, text) for n, row in enumerate(table) for x, text in row]
    articles = parse(
        [
            HEADING,
            (42, 120, "B1.1"),
            (92, 120, "Points are awarded in accordance with this table:"),
            *cells,
            (92, 270, "A dead heat is decided by the stewards."),
        ],
        grid=((100, 200, 300, 400), (180, 200, 220, 240)),
    )
    rule = articles["B1.1"]
    assert [p.text for p in rule.paragraphs] == [
        "Points are awarded in accordance with this table:",
        "Position\n1st | Col. 1: 6 | Col. 2: 25\n10th | Col. 2: 1",
        "A dead heat is decided by the stewards.",
    ]
