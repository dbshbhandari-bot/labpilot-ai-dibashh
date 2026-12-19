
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



from app.services.scientific_data_analysis import assess_data_quality
import numpy as np


def test_quality_mixed_dataset():
    dataset = pd.DataFrame({
        "Sample": ["A", "B", "C", "D", "D"],
        "Temperature": [37, 37, 37, 37, 37],
        "Absorbance": [0.10, 0.25, None, 0.72, 0.72]
    })

    result = assess_data_quality(dataset)

    assert result["total_rows"] == 5
    assert result["total_columns"] == 3
    assert result["total_cells"] == 15
    assert result["missing_values"] == 1
    assert result["duplicate_rows"] == 1
    assert result["infinite_values"] == 0
    assert result["constant_columns"] == ["Temperature"]
    assert result["numeric_columns"] == [
        "Temperature", "Absorbance"
    ]
    assert result["non_numeric_columns"] == ["Sample"]
    assert result["completeness_percentage"] == 93.33
    assert len(result["warnings"]) == 3


def test_quality_infinite_values():
    dataset = pd.DataFrame({
        "Absorbance": [0.10, np.inf, -np.inf, 0.72, 0.95]
    })

    result = assess_data_quality(dataset)

    assert result["infinite_values"] == 2
    assert result["missing_values"] == 0
    assert result["completeness_percentage"] == 100.0
    assert result["constant_columns"] == []
    assert len(result["warnings"]) == 1
    assert "infinite" in result["warnings"][0]


def test_quality_non_numeric_dataset():
    dataset = pd.DataFrame({
        "Sample": ["A", "B", "C"],
        "Observation": ["Clear", "Cloudy", "Yellow"]
    })

    result = assess_data_quality(dataset)

    assert result["numeric_columns"] == []
    assert result["non_numeric_columns"] == [
        "Sample", "Observation"
    ]
    assert result["missing_values"] == 0
    assert len(result["warnings"]) == 1
    assert "No numeric columns" in result["warnings"][0]


def test_quality_clean_dataset():
    dataset = pd.DataFrame({
        "Time": [0, 2, 4, 6, 8],
        "Absorbance": [0.10, 0.25, 0.48, 0.72, 0.95]
    })

    result = assess_data_quality(dataset)

    assert result["missing_values"] == 0
    assert result["duplicate_rows"] == 0
    assert result["infinite_values"] == 0
    assert result["constant_columns"] == []
    assert result["completeness_percentage"] == 100.0
    assert result["warnings"] == []


def test_quality_preserves_original_dataset():
    dataset = pd.DataFrame({
        "Sample": ["A", "B", "C", "C"],
        "Absorbance": [0.10, np.inf, None, None]
    })

    original = dataset.copy(deep=True)

    assess_data_quality(dataset)

    pd.testing.assert_frame_equal(dataset, original)


from app.services.scientific_data_analysis import (
    calculate_descriptive_statistics
)


def test_statistics_mathematical_accuracy():
    dataset = pd.DataFrame({
        "Temperature": [20, 22, 24, 26, 28]
    })

    result = calculate_descriptive_statistics(dataset)
    stats = result["statistics"][0]

    assert stats["count"] == 5
    assert stats["mean"] == pytest.approx(24)
    assert stats["median"] == pytest.approx(24)
    assert stats["variance"] == pytest.approx(10)
    assert stats["standard_deviation"] == pytest.approx(
        3.1622776601683795
    )
    assert stats["minimum"] == 20
    assert stats["maximum"] == 28
    assert stats["range"] == 8
    assert stats["q1"] == 22
    assert stats["q3"] == 26
    assert stats["interquartile_range"] == 4
    assert stats["standard_error"] == pytest.approx(
        1.4142135623730951
    )
    assert result["warnings"] == []


def test_statistics_invalid_measurements():
    dataset = pd.DataFrame({
        "Temperature": [
            20, 22, np.nan, 24,
            np.inf, 26, -np.inf, 28
        ]
    })

    result = calculate_descriptive_statistics(dataset)
    stats = result["statistics"][0]

    assert stats["count"] == 5
    assert stats["missing_values"] == 1
    assert stats["infinite_values"] == 2
    assert stats["mean"] == pytest.approx(24)
    assert stats["variance"] == pytest.approx(10)
    assert len(result["warnings"]) == 1


def test_statistics_single_measurement():
    dataset = pd.DataFrame({
        "Temperature": [24]
    })

    result = calculate_descriptive_statistics(dataset)
    stats = result["statistics"][0]

    assert stats["count"] == 1
    assert stats["mean"] == 24
    assert stats["range"] == 0
    assert stats["standard_deviation"] is None
    assert stats["variance"] is None
    assert stats["standard_error"] is None
    assert len(result["warnings"]) == 1


def test_statistics_completely_invalid_data():
    dataset = pd.DataFrame({
        "Absorbance": [np.nan, np.inf, -np.inf]
    })

    result = calculate_descriptive_statistics(dataset)

    assert result["statistics"] == []
    assert len(result["warnings"]) == 1
    assert "No valid numerical measurements" in (
        result["warnings"][0]
    )


def test_statistics_non_numeric_data():
    dataset = pd.DataFrame({
        "Sample": ["A", "B", "C"],
        "Observation": ["Clear", "Cloudy", "Yellow"]
    })

    result = calculate_descriptive_statistics(dataset)

    assert result["numeric_columns"] == []
    assert result["statistics"] == []
    assert len(result["warnings"]) == 1


def test_statistics_preserves_original_data():
    dataset = pd.DataFrame({
        "Absorbance": [
            0.25, np.nan, 0.48, np.inf, 0.72
        ]
    })

    original = dataset.copy(deep=True)

    calculate_descriptive_statistics(dataset)

    pd.testing.assert_frame_equal(dataset, original)


def test_statistics_constant_measurements():
    dataset = pd.DataFrame({
        "Temperature": [37, 37, 37, 37, 37]
    })

    result = calculate_descriptive_statistics(dataset)
    stats = result["statistics"][0]

    assert stats["count"] == 5
    assert stats["mean"] == 37
    assert stats["variance"] == 0
    assert stats["standard_deviation"] == 0
    assert stats["standard_error"] == 0
    assert stats["range"] == 0
    assert stats["interquartile_range"] == 0


def test_statistics_multiple_numeric_columns():
    dataset = pd.DataFrame({
        "Sample": ["A", "B", "C"],
        "Temperature": [20, 25, 30],
        "Absorbance": [0.2, 0.4, 0.6]
    })

    result = calculate_descriptive_statistics(dataset)

    assert result["numeric_columns"] == [
        "Temperature", "Absorbance"
    ]

    assert len(result["statistics"]) == 2

    temperature = result["statistics"][0]
    absorbance = result["statistics"][1]

    assert temperature["mean"] == pytest.approx(25)
    assert absorbance["mean"] == pytest.approx(0.4)

def test_statistics_numerical_overflow():
    dataset = pd.DataFrame({
        "Measurement": [1e308, -1e308, 1e308]
    })

    result = calculate_descriptive_statistics(dataset)
    stats = result["statistics"][0]

    assert stats["count"] == 3
    assert stats["infinite_values"] == 0
    assert stats["variance"] is None
    assert stats["range"] is None

    assert len(result["warnings"]) == 1
    assert "overflow" in result["warnings"][0]

    assert stats["mean"] == pytest.approx(
        3.333333333333333e307
    )