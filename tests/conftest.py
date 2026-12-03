"""Tiny artificial fixture to test data plumbing; NOT an evaluation dataset."""
import pytest

from creditaudit.data import FEATURE_COLUMNS


@pytest.fixture
def synthetic_data_file(tmp_path):
    # Original symbolic German Credit feature order, plus 1=good / 2=bad.
    base = [
        "A11", "12", "A32", "A43", "1000", "A61", "A73", "2", "A93",
        "A101", "2", "A121", "32", "A143", "A152", "1", "A173", "1", "A192", "A201",
    ]
    assert len(base) == len(FEATURE_COLUMNS)
    rows = []
    for i in range(100):
        row = base.copy()
        row[0] = "A11" if i % 3 == 0 else "A14"
        row[1] = str(12 + i % 24)
        row[4] = str(1000 + (i * 61))
        row[12] = str(22 + i % 38)
        row[8] = "A93" if i % 2 == 0 else "A92"
        rows.append(" ".join([*row, "1" if i % 3 else "2"]))
    file = tmp_path / "german.data"
    file.write_text("\n".join(rows), encoding="utf-8")
    return file
