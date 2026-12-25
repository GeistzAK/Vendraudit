import io

import pandas as pd
import pytest

from vendraudit.data.adapters.kaggle_invoice import LABEL_RULE_COLUMNS, read_file, read_folder, save, to_canonical
from vendraudit.data.schema import TABLES, DataError, make_table
from vendraudit.data.validate import find_problems


@pytest.fixture
def raw():
    return {
        "invoices": pd.DataFrame({
            "invoice_id": ["INV_1", "INV_2", "INV_3"], "supplier_id": ["S1", "S1", "S2"],
            "department_id": ["D1", "D2", "D1"],
            "invoice_date": pd.to_datetime(["2023-01-01", "2023-01-03", "2023-02-01"]),
            "invoice_amount": [100.0, 250.5, 90.0], "currency": ["ZAR"] * 3, "payment_terms": ["NET30"] * 3,
            "invoice_type": ["GOODS"] * 3, "submission_hour": [9, 23, 14],
        }),
        "suppliers": pd.DataFrame({
            "supplier_id": ["S1", "S2"], "supplier_country": ["NA", "ZA"], "supplier_age_days": [400, 12],
            "supplier_risk_score": [0.1, 0.9], "blacklisted_flag": [0, 1], "avg_invoice_amount": [150.0, 90.0],
        }),
        "labels": pd.DataFrame({
            "invoice_id": ["INV_3", "INV_1", "INV_2"], "is_fraud": [1, 0, 1],
            "fraud_type": ["GHOST_SUPPLIER", "NONE", "NONE"],
            "explanations": ['{"rules": ["GHOST_SUPPLIER"]}', '{"reason": "NONE"}', '{"reason": "NONE"}'],
        }),
        "splits": pd.DataFrame({"invoice_id": ["INV_2", "INV_1", "INV_3"], "split": ["val", "train", "test"]}),
    }


def test_maps_to_the_canonical_schema(raw):
    tables = to_canonical(raw)
    for name, spec in TABLES.items():
        assert list(tables[name].columns) == list(spec)
    assert tables["invoice"]["vendor_id"].tolist() == ["S1", "S1", "S2"]
    assert tables["invoice"]["amount"].tolist() == [100.0, 250.5, 90.0]
    assert tables["invoice"]["po_number"].isna().all()
    assert len(tables["employee"]) == 0


def test_labels_and_splits_stay_with_their_invoice(raw):
    tables = to_canonical(raw)
    label = tables["label"].set_index("record_id")
    assert label["is_fraud"].to_dict() == {"INV_1": False, "INV_2": True, "INV_3": True}
    assert label.loc["INV_3", "fraud_type"] == "GHOST_SUPPLIER"
    assert pd.isna(label.loc["INV_2", "fraud_type"])
    split = tables["source_invoice"].set_index("invoice_id")["split"]
    assert split.to_dict() == {"INV_1": "train", "INV_2": "val", "INV_3": "test"}


def test_possible_label_rule_columns_stay_out_of_canonical_tables():
    canonical = {col for spec in TABLES.values() for col in spec}
    assert not canonical & set(LABEL_RULE_COLUMNS)


def test_works_without_labels(raw):
    tables = to_canonical({k: raw[k] for k in ["invoices", "suppliers"]})
    assert len(tables["label"]) == 0


def test_rejects_missing_file(raw):
    del raw["suppliers"]
    with pytest.raises(DataError, match="suppliers file is missing"):
        to_canonical(raw)


def test_rejects_misnamed_column_and_says_what_was_found(raw):
    raw["invoices"] = raw["invoices"].rename(columns={"invoice_amount": "amount_total"})
    with pytest.raises(DataError, match="missing column.*invoice_amount.*amount_total"):
        to_canonical(raw)


@pytest.mark.parametrize("table, column, value, message", [
    ("invoices", "invoice_amount", "abc", "not a valid number"),
    ("invoices", "invoice_date", "someday", "not a valid date"),
    ("invoices", "invoice_date", "03/04/2023", "use YYYY-MM-DD"),
    ("invoices", "invoice_amount", -5, "negative"),
    ("invoices", "invoice_amount", None, "amount is empty on 1 rows"),
    ("invoices", "invoice_id", "INV_2", "repeat an existing invoice_id"),
    ("invoices", "supplier_id", "S9", "point to a vendor"),
    ("labels", "is_fraud", 2, "must be 0 or 1"),
    ("labels", "invoice_id", "INV_9", "no matching invoice"),
    ("splits", "invoice_id", "INV_9", "no matching invoice"),
])
def test_rejects_bad_values(raw, table, column, value, message):
    raw[table][column] = raw[table][column].astype("object")
    raw[table].loc[0, column] = value
    with pytest.raises(DataError, match=message):
        to_canonical(raw)


def test_csv_and_parquet_give_the_same_tables(raw, tmp_path):
    for kind in ["csv", "parquet"]:
        (tmp_path / kind / "v1").mkdir(parents=True)
        for name, df in raw.items():
            path = tmp_path / kind / "v1" / f"{name}.{kind}"
            df.to_csv(path, index=False) if kind == "csv" else df.to_parquet(path)
    from_csv = to_canonical(read_folder(tmp_path / "csv"))
    from_parquet = to_canonical(read_folder(tmp_path / "parquet"))
    for name in from_csv:
        pd.testing.assert_frame_equal(from_csv[name], from_parquet[name])
    assert from_csv["source_vendor"]["supplier_country"].tolist() == ["NA", "ZA"]


def test_unreadable_upload_gives_a_clear_message():
    with pytest.raises(DataError, match="couldn't be read"):
        read_file(io.BytesIO(b"not parquet"), "invoices.parquet")
    with pytest.raises(DataError, match="use a .csv or .parquet"):
        read_file(io.BytesIO(b""), "invoices.xlsx")


def test_saved_tables_still_pass_validation(raw, tmp_path):
    save(to_canonical(raw), tmp_path)
    assert find_problems({name: pd.read_parquet(tmp_path / f"{name}.parquet") for name in TABLES}) == []


def test_flags_payment_before_invoice(raw):
    tables = to_canonical(raw)
    tables["payment"] = make_table("payment", {
        "payment_id": ["P1"], "invoice_id": ["INV_1"], "date": ["2022-12-31"], "amount": [100.0],
    })
    assert find_problems(tables) == ["payment: 1 payments are dated before their invoice."]
