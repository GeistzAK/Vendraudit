from datetime import datetime, timedelta, timezone

import pytest

from vendraudit.scoring.review_log import COLUMNS, DISMISS_REASONS, load_log, save_decision

DECISION = {"record_id": "INV_0000001", "entity_type": "invoice", "decision": "investigate", "reviewer": "A. Reviewer",
            "score": 0.97, "top_reason": "Invoice amount is R 840.00", "run_id": "c1-all"}


@pytest.fixture
def path(tmp_path):
    return tmp_path / "outputs" / "review_log.csv"


def test_empty_log(path):
    log = load_log(path)
    assert log.empty and list(log.columns) == COLUMNS


def test_saves_every_field(path):
    note = 'Checked, "looks odd"\nsecond line, é'
    save_decision(path, **DECISION, note=note)
    log = load_log(path)
    assert list(log.columns) == COLUMNS
    row = log.iloc[0]
    assert {k: row[k] for k in DECISION} == DECISION
    assert row["note"] == note and row["dismiss_reason"] == ""
    assert row["timestamp"].utcoffset() == timedelta(0)
    assert abs(datetime.now(timezone.utc) - row["timestamp"]) < timedelta(minutes=1)


def test_a_changed_decision_is_a_new_row(path):
    save_decision(path, **DECISION)
    before = path.read_bytes()
    save_decision(path, **DECISION | {"decision": "dismiss", "dismiss_reason": "data_error"})
    assert path.read_bytes().startswith(before)         # nothing earlier was touched
    assert load_log(path)["decision"].tolist() == ["investigate", "dismiss"]


@pytest.mark.parametrize("reason", DISMISS_REASONS)
def test_dismissing_takes_a_listed_reason(path, reason):
    save_decision(path, **DECISION | {"decision": "dismiss", "dismiss_reason": reason})
    assert load_log(path)["dismiss_reason"].tolist() == [reason]


@pytest.mark.parametrize("change, message", [
    ({"decision": "dismiss"}, "dismiss_reason"),
    ({"decision": "dismiss", "dismiss_reason": "bored"}, "dismiss_reason"),
    ({"dismiss_reason": "other"}, "only for dismissed"),
    ({"decision": "approve"}, "decision must be"),
    ({"entity_type": "employee"}, "entity_type"),
    ({"reviewer": " "}, "reviewer is required"),
    ({"score": 1.2}, "between 0 and 1"),
    ({"score": None}, "must be a number"),
])
def test_bad_decisions_are_not_saved(path, change, message):
    with pytest.raises(ValueError, match=message):
        save_decision(path, **DECISION | change)
    assert not path.exists()


def test_a_file_with_other_columns_is_left_alone(path):
    path.parent.mkdir()
    path.write_text("something,else\n1,2\n")
    with pytest.raises(ValueError, match="different columns"):
        save_decision(path, **DECISION)
    assert path.read_text() == "something,else\n1,2\n"
