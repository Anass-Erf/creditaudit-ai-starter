import pytest

from creditaudit.data import (
    EXCLUDED_FROM_SCORING,
    SCORING_FEATURES,
    TARGET_COLUMN,
    load_german_credit,
)


def test_load_and_map_target(synthetic_data_file):
    df = load_german_credit(synthetic_data_file)
    assert df.shape == (100, 21)
    assert set(df[TARGET_COLUMN]) == {0, 1}
    assert df[TARGET_COLUMN].iloc[0] == 1  # original 2 = bad
    assert df[TARGET_COLUMN].iloc[1] == 0  # original 1 = good


def test_sensitive_fields_excluded_from_scoring():
    assert EXCLUDED_FROM_SCORING.isdisjoint(SCORING_FEATURES)


def test_bad_schema_raises(tmp_path):
    path = tmp_path / "bad.data"
    path.write_text("a b c\n")
    with pytest.raises(ValueError, match="Expected 21 columns"):
        load_german_credit(path)


def test_numeric_categories_rejected(synthetic_data_file):
    contents = synthetic_data_file.read_text().replace("A11", "1").replace("A14", "4")
    synthetic_data_file.write_text(contents)
    with pytest.raises(ValueError, match="original symbolic category codes in checking_status"):
        load_german_credit(synthetic_data_file)


def test_invalid_source_labels_rejected(synthetic_data_file):
    rows = synthetic_data_file.read_text().splitlines()
    rows[0] = rows[0].rsplit(" ", 1)[0] + " 0"
    synthetic_data_file.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="Expected both original classes"):
        load_german_credit(synthetic_data_file)
