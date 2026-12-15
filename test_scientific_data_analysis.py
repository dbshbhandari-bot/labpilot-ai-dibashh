
from io import StringIO, BytesIO

import pandas as pd
import pytest

from app.services.scientific_data_analysis import (
    load_scientific_dataset,
    MAX_ROWS,
    MAX_COLUMNS,
)


def test_valid_csv_dataset():
    data = StringIO(
        "Time,Temperature,Absorbance\n"
        "0,37,0.10\n"
        "2,37,0.25\n"
        "4,37,0.48\n"
        "6,37,0.72\n"
        "8,37,0.95\n"
    )

    result = load_scientific_dataset(data, "experiment.csv")

    assert result.shape == (5, 3)
    assert list(result.columns) == [
        "Time", "Temperature", "Absorbance"
    ]
    assert result["Absorbance"].tolist() == pytest.approx(
        [0.10, 0.25, 0.48, 0.72, 0.95]
    )


def test_valid_excel_dataset():
    expected = pd.DataFrame({
        "Time": [0, 2, 4],
        "Absorbance": [0.10, 0.25, 0.48]
    })

    data = BytesIO()

    expected.to_excel(
        data,
        index=False,
        engine="openpyxl"
    )

    data.seek(0)

    result = load_scientific_dataset(
        data, "experiment.xlsx"
    )

    pd.testing.assert_frame_equal(result, expected)


def test_unsupported_file_format():
    data = StringIO("Sample data")

    with pytest.raises(
        ValueError, match="Unsupported file format"
    ):
        load_scientific_dataset(data, "experiment.pdf")


def test_empty_dataset():
    data = StringIO("Time,Temperature,Absorbance")

    with pytest.raises(
        ValueError, match="The uploaded dataset is empty"
    ):
        load_scientific_dataset(data, "empty.csv")


def test_corrupted_excel_file():
    data = BytesIO(b"This is not a valid Excel file")

    with pytest.raises(
        ValueError, match="Unable to read the dataset"
    ):
        load_scientific_dataset(data, "corrupted.xlsx")


def test_maximum_row_limit():
    data = StringIO(
        "Measurement\n" + "1\n" * (MAX_ROWS + 1)
    )

    with pytest.raises(
        ValueError, match="maximum limit of 10000 rows"
    ):
        load_scientific_dataset(data, "large.csv")


def test_maximum_column_limit():
    headers = ",".join(
        f"Column{i}" for i in range(MAX_COLUMNS + 1)
    )

    values = ",".join(["1"] * (MAX_COLUMNS + 1))

    data = StringIO(headers + "\n" + values)

    with pytest.raises(
        ValueError, match="maximum limit of 100 columns"
    ):
        load_scientific_dataset(data, "wide.csv")
