"""Fund-facts feed: parsing, units, riskometer labels, observed manager tenure."""
from datetime import date

import pytest

from ingest.scheme_meta import parse_record, riskometer_level, team_turned_over, to_row
from store import db

REC = {"aum": 1467845, "expense_ratio": 0.69, "expense_ratio_date": "2026-10-31",
       "crisil_rating": "Very High Risk",
       "fund_manager": "Raj Mehta; Rajeev Thakkar; Raunak Onkar"}


def test_parse_units_and_labels():
    f = parse_record(REC)
    assert f["aum_cr"] == 146784.5                     # Rs million -> crore
    assert f["ter"] == pytest.approx(0.0069) and f["ter_date"] == date(2026, 10, 31)
    assert f["riskometer"] == 6 and f["managers"] == ["Raj Mehta", "Rajeev Thakkar", "Raunak Onkar"]
    assert parse_record({})["aum_cr"] is None and parse_record({})["managers"] == []


@pytest.mark.parametrize("label,level", [("Low Risk", 1), ("Low to Moderate Risk", 2), ("Moderate Risk", 3),
                                         ("Moderately High Risk", 4), ("High Risk", 5), ("Very High Risk", 6),
                                         (None, None), ("Unknown", None)])
def test_riskometer_levels(label, level):
    assert riskometer_level(label) == level


def test_turnover_needs_most_of_the_team_gone():
    assert not team_turned_over([], ["A"])
    assert not team_turned_over(["A", "B"], ["A", "B", "C"])        # co-manager added
    assert not team_turned_over(["A", "B"], ["A", "C"])             # half gone: not a new team
    assert team_turned_over(["A", "B", "C"], ["A", "D", "E"])
    assert team_turned_over(["A"], ["B"])


def test_manager_since_is_unknown_then_carried_then_reset():
    con = db.connect(":memory:")

    def ingest(d, team):
        row = to_row(con, 1, {**parse_record(REC), "managers": team}, d)
        db.upsert(con, "scheme_meta", [row])
        return row["manager_since"]
    assert ingest(date(2026, 1, 4), ["A", "B"]) is None             # first sighting: unknown
    assert ingest(date(2026, 1, 11), ["A", "B", "C"]) is None       # still unknown, not reset
    assert ingest(date(2026, 1, 18), ["D"]) == date(2026, 1, 18)    # turnover observed
    assert ingest(date(2026, 1, 25), ["D"]) == date(2026, 1, 18)    # carried forward
