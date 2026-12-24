
from io import StringIO, BytesIO
import json

import numpy as np
import pandas as pd
import pytest

from app.services.scientific_data_analysis import (
    MAX_ROWS,
    MAX_COLUMNS,
    load_scientific_dataset,
    assess_data_quality,
    calculate_descriptive_statistics,
    calculate_correlation_analysis,
    detect_iqr_outliers,
    detect_zscore_outliers,
)


# ============================================================
# SECTION 1: SCIENTIFIC DATASET INGESTION
# ============================================================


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


# ============================================================
# SECTION 2: SCIENTIFIC DATA QUALITY ASSESSMENT
# ============================================================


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


# ============================================================
# SECTION 3: DESCRIPTIVE STATISTICAL ANALYSIS
# ============================================================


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


# ============================================================
# SECTION 4: PEARSON CORRELATION ANALYSIS
# ============================================================


def test_correlation_positive():
    dataset = pd.DataFrame({
        "Concentration": [1, 2, 3, 4, 5],
        "Absorbance": [0.1, 0.2, 0.3, 0.4, 0.5]
    })

    result = calculate_correlation_analysis(dataset)
    pair = result["correlations"][0]

    assert pair["correlation"] == pytest.approx(1.0)
    assert pair["direction"] == "Positive"
    assert pair["strength"] == "Very strong"
    assert pair["paired_measurements"] == 5
    assert pair["excluded_measurements"] == 0
    assert result["warnings"] == []


def test_correlation_negative():
    dataset = pd.DataFrame({
        "Drug_Concentration": [0, 2, 4, 6, 8, 10],
        "Cell_Viability": [100, 80, 60, 40, 20, 0]
    })

    result = calculate_correlation_analysis(dataset)
    pair = result["correlations"][0]

    assert pair["correlation"] == pytest.approx(-1.0)
    assert pair["direction"] == "Negative"
    assert pair["strength"] == "Very strong"
    assert pair["paired_measurements"] == 6
    assert result["warnings"] == []


def test_correlation_zero():
    dataset = pd.DataFrame({
        "Variable_X": [1, 2, 3, 4, 5],
        "Variable_Y": [4, 1, 0, 1, 4]
    })

    result = calculate_correlation_analysis(dataset)
    pair = result["correlations"][0]

    assert pair["correlation"] == pytest.approx(0.0)
    assert pair["direction"] == "No linear correlation"
    assert pair["strength"] == "Very weak"


def test_correlation_invalid_measurements():
    dataset = pd.DataFrame({
        "Concentration": [1, 2, 3, 4, 5, 6, 7],
        "Absorbance": [
            0.1, 0.2, np.nan, 0.4,
            np.inf, 0.6, -np.inf
        ]
    })

    result = calculate_correlation_analysis(dataset)
    pair = result["correlations"][0]

    assert pair["correlation"] == pytest.approx(1.0)
    assert pair["paired_measurements"] == 4
    assert pair["excluded_measurements"] == 3


def test_correlation_exclusion_warning():
    dataset = pd.DataFrame({
        "X": [1, 2, 3, 4],
        "Y": [2, np.nan, 6, 8]
    })

    result = calculate_correlation_analysis(dataset)

    assert len(result["warnings"]) == 1
    assert "excluded" in result["warnings"][0]
    assert "bias" in result["warnings"][0]


def test_correlation_constant_variable():
    dataset = pd.DataFrame({
        "Temperature": [37, 37, 37, 37, 37],
        "Absorbance": [0.10, 0.25, 0.48, 0.72, 0.95]
    })

    result = calculate_correlation_analysis(dataset)
    pair = result["correlations"][0]

    assert pair["correlation"] is None
    assert pair["direction"] is None
    assert pair["strength"] is None
    assert "constant" in result["warnings"][0]


def test_correlation_insufficient_measurements():
    dataset = pd.DataFrame({
        "Concentration": [2, 4],
        "Absorbance": [0.20, 0.40]
    })

    result = calculate_correlation_analysis(dataset)
    pair = result["correlations"][0]

    assert pair["correlation"] is None
    assert pair["paired_measurements"] == 2
    assert "three valid paired" in result["warnings"][0]


def test_correlation_non_numeric_dataset():
    dataset = pd.DataFrame({
        "Sample": ["A", "B", "C"],
        "Observation": ["Clear", "Cloudy", "Yellow"]
    })

    result = calculate_correlation_analysis(dataset)

    assert result["numeric_columns"] == []
    assert result["correlations"] == []
    assert "two numeric columns" in result["warnings"][0]


def test_correlation_multiple_variables():
    dataset = pd.DataFrame({
        "Sample": ["A", "B", "C", "D", "E"],
        "Time": [0, 2, 4, 6, 8],
        "Biomass": [10, 20, 30, 40, 50],
        "Nutrient_Concentration": [100, 80, 60, 40, 20]
    })

    result = calculate_correlation_analysis(dataset)

    assert result["numeric_columns"] == [
        "Time", "Biomass", "Nutrient_Concentration"
    ]

    assert len(result["correlations"]) == 3

    pairs = {
        (pair["variable_x"], pair["variable_y"]):
        pair["correlation"]
        for pair in result["correlations"]
    }

    assert pairs[("Time", "Biomass")] == pytest.approx(1.0)

    assert pairs[
        ("Time", "Nutrient_Concentration")
    ] == pytest.approx(-1.0)

    assert pairs[
        ("Biomass", "Nutrient_Concentration")
    ] == pytest.approx(-1.0)

    assert result["warnings"] == []


def test_correlation_extreme_numerical_values():
    dataset = pd.DataFrame({
        "Variable_X": [
            -1e308, -5e307, 0, 5e307, 1e308
        ],
        "Variable_Y": [-1, -0.5, 0, 0.5, 1]
    })

    result = calculate_correlation_analysis(dataset)
    pair = result["correlations"][0]

    assert pair["correlation"] == pytest.approx(1.0)
    assert pair["paired_measurements"] == 5
    assert result["warnings"] == []


def test_correlation_preserves_original_dataset():
    dataset = pd.DataFrame({
        "Concentration": [1, 2, 3, 4, 5],
        "Absorbance": [0.1, np.nan, 0.3, np.inf, 0.5]
    })

    original = dataset.copy(deep=True)

    calculate_correlation_analysis(dataset)

    pd.testing.assert_frame_equal(dataset, original)


def test_correlation_large_integer_precision():
    dataset = pd.DataFrame({
        "Variable_X": [
            10000000000000000,
            10000000000000001,
            10000000000000002,
            10000000000000003,
            10000000000000004
        ],
        "Variable_Y": [1, 2, 3, 4, 5]
    })

    result = calculate_correlation_analysis(dataset)
    pair = result["correlations"][0]

    assert pair["correlation"] == pytest.approx(1.0)
    assert pair["paired_measurements"] == 5
    assert result["warnings"] == []


def test_correlation_imperfect_relationship():
    dataset = pd.DataFrame({
        "Variable_X": [1, 2, 3, 4, 5],
        "Variable_Y": [1, 3, 2, 5, 4]
    })

    result = calculate_correlation_analysis(dataset)
    pair = result["correlations"][0]

    assert pair["correlation"] == pytest.approx(0.8)
    assert pair["direction"] == "Positive"
    assert pair["paired_measurements"] == 5
    assert result["warnings"] == []


# ============================================================
# SECTION 5: INTERQUARTILE RANGE (IQR) OUTLIER DETECTION
# ============================================================


def test_iqr_upper_outlier():
    dataset = pd.DataFrame({
        "Absorbance": [
            0.42, 0.45, 0.47, 0.48, 0.49,
            0.51, 0.53, 0.55, 2.50
        ]
    })

    result = detect_iqr_outliers(dataset)["results"][0]

    assert result["outlier_count"] == 1
    assert result["outliers"][0]["row_number"] == 9
    assert result["outliers"][0]["value"] == 2.50
    assert result["q1"] == pytest.approx(0.47)
    assert result["q3"] == pytest.approx(0.53)
    assert result["iqr"] == pytest.approx(0.06)


def test_iqr_upper_and_lower_outliers():
    dataset = pd.DataFrame({
        "Temperature": [
            10, 34, 35, 36, 37, 38, 39, 40, 80
        ]
    })

    result = detect_iqr_outliers(dataset)["results"][0]

    assert result["outlier_count"] == 2
    assert result["outliers"][0]["value"] == 10
    assert result["outliers"][1]["value"] == 80


def test_iqr_clean_dataset():
    dataset = pd.DataFrame({
        "Temperature": [34, 35, 36, 37, 38, 39, 40]
    })

    result = detect_iqr_outliers(dataset)["results"][0]

    assert result["outlier_count"] == 0
    assert result["outliers"] == []
    assert result["status"] == "Completed"


def test_iqr_invalid_measurements():
    dataset = pd.DataFrame({
        "Absorbance": [
            np.nan, np.inf, -np.inf,
            0.42, 0.45, 0.47, 0.48, 0.49,
            0.51, 0.53, 0.55, 2.50
        ]
    })

    analysis = detect_iqr_outliers(dataset)
    result = analysis["results"][0]

    assert result["valid_measurements"] == 9
    assert result["excluded_measurements"] == 3
    assert result["outlier_count"] == 1
    assert result["outliers"][0]["row_number"] == 12
    assert analysis["warnings"]


def test_iqr_insufficient_measurements():
    dataset = pd.DataFrame({
        "Measurement": [1, 2, 100]
    })

    result = detect_iqr_outliers(dataset)["results"][0]

    assert result["status"] == "Unavailable"
    assert result["outlier_count"] is None


def test_iqr_zero_interquartile_range():
    dataset = pd.DataFrame({
        "Temperature": [37] * 8 + [60]
    })

    result = detect_iqr_outliers(dataset)["results"][0]

    assert float(result["iqr"]) == 0
    assert result["status"] == "Unavailable"
    assert result["outlier_count"] is None


def test_iqr_numerical_overflow():
    dataset = pd.DataFrame({
        "Measurement": [
            -1e308, -1e308, 0.0, 1e308, 1e308
        ]
    })

    analysis = detect_iqr_outliers(dataset)
    result = analysis["results"][0]

    assert result["status"] == "Unavailable"
    assert result["outlier_count"] is None
    assert analysis["warnings"]


def test_iqr_large_integer_precision():
    base = 10**16

    dataset = pd.DataFrame({
        "Measurement": [
            base + x
            for x in [0, 1, 1, 2, 2, 3, 3, 4, 7]
        ]
    })

    result = detect_iqr_outliers(dataset)["results"][0]

    assert result["q1"] == str(base + 1)
    assert result["q3"] == str(base + 3)
    assert result["iqr"] == "2"
    assert result["outlier_count"] == 1
    assert result["outliers"][0]["value"] == str(base + 7)


def test_iqr_preserves_original_dataset():
    dataset = pd.DataFrame({
        "Measurement": [
            np.nan, np.inf, 1.0, 2.0,
            3.0, 4.0, 5.0, 100.0
        ]
    })

    original = dataset.copy(deep=True)

    detect_iqr_outliers(dataset)

    pd.testing.assert_frame_equal(dataset, original)


# ============================================================
# SECTION 6: Z-SCORE OUTLIER DETECTION
# ============================================================


def test_zscore_positive_outlier():
    dataset = pd.DataFrame({
        "Temperature": [36, 37, 38] * 5 + [60]
    })

    result = detect_zscore_outliers(dataset)["results"][0]

    assert result["mean"] == pytest.approx(38.4375)

    assert result["standard_deviation"] == pytest.approx(
        5.807681694675308
    )

    assert result["outlier_count"] == 1
    assert result["outlier_percentage"] == 6.25
    assert result["outliers"][0]["row_number"] == 16
    assert result["outliers"][0]["value"] == 60

    assert result["outliers"][0]["z_score"] == pytest.approx(
        3.712755129085204
    )

    assert result["outliers"][0]["direction"] == "Above mean"


def test_zscore_negative_outlier():
    dataset = pd.DataFrame({
        "Temperature": [36, 37, 38] * 5 + [14]
    })

    result = detect_zscore_outliers(dataset)["results"][0]

    assert result["outlier_count"] == 1
    assert result["outliers"][0]["value"] == 14

    assert result["outliers"][0]["z_score"] == pytest.approx(
        -3.712755129085204
    )

    assert result["outliers"][0]["direction"] == "Below mean"


def test_zscore_clean_dataset():
    dataset = pd.DataFrame({
        "Temperature": [36, 37, 38] * 5
    })

    result = detect_zscore_outliers(dataset)["results"][0]

    assert result["mean"] == pytest.approx(37)

    assert result["standard_deviation"] == pytest.approx(
        0.8451542547285166
    )

    assert result["outlier_count"] == 0
    assert result["outlier_percentage"] == 0
    assert result["status"] == "Completed"


def test_zscore_invalid_measurements():
    dataset = pd.DataFrame({
        "Temperature": (
            [np.nan, np.inf, -np.inf]
            + [36, 37, 38] * 5
            + [60]
        )
    })

    analysis = detect_zscore_outliers(dataset)
    result = analysis["results"][0]

    assert result["valid_measurements"] == 16
    assert result["excluded_measurements"] == 3
    assert result["outlier_count"] == 1
    assert result["outliers"][0]["row_number"] == 19
    assert analysis["warnings"]


def test_zscore_insufficient_measurements():
    dataset = pd.DataFrame({
        "Temperature": [36, 37, 38, 37, 60]
    })

    result = detect_zscore_outliers(dataset)["results"][0]

    assert result["status"] == "Unavailable"
    assert result["outlier_count"] is None
    assert result["mean"] is None


def test_zscore_zero_standard_deviation():
    dataset = pd.DataFrame({
        "Temperature": [37] * 15
    })

    result = detect_zscore_outliers(dataset)["results"][0]

    assert result["mean"] == 37
    assert result["standard_deviation"] == 0
    assert result["outlier_count"] is None
    assert result["status"] == "Unavailable"


def test_zscore_extreme_numerical_values():
    dataset = pd.DataFrame({
        "Measurement": [-1e308, 0.0, 1e308] * 5
    })

    result = detect_zscore_outliers(dataset)["results"][0]

    assert result["mean"] == pytest.approx(0)

    assert result["standard_deviation"] == pytest.approx(
        8.451542547285166e307
    )

    assert result["outlier_count"] == 0
    assert result["status"] == "Completed"


def test_zscore_large_integer_precision():
    base = 10**16

    dataset = pd.DataFrame({
        "Measurement": [
            base + x
            for x in ([0, 1, 2] * 5 + [24])
        ]
    })

    result = detect_zscore_outliers(dataset)["results"][0]

    assert result["mean"] == "10000000000000002.4375"
    assert result["outlier_count"] == 1
    assert result["outliers"][0]["value"] == str(base + 24)

    assert result["outliers"][0]["z_score"] == pytest.approx(
        3.712755129085204
    )


def test_zscore_large_integer_constant_dataset():
    dataset = pd.DataFrame({
        "Measurement": [10000000000000001] * 15
    })

    result = detect_zscore_outliers(dataset)["results"][0]

    assert result["mean"] == "10000000000000001"
    assert result["standard_deviation"] == 0
    assert result["outlier_count"] is None
    assert result["status"] == "Unavailable"


def test_zscore_json_compatibility():
    dataset = pd.DataFrame({
        "Measurement": [
            10**16 + x
            for x in ([0, 1, 2] * 5 + [24])
        ]
    })

    analysis = detect_zscore_outliers(dataset)

    serialized = json.dumps(
        analysis,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored == analysis


def test_zscore_preserves_original_dataset():
    dataset = pd.DataFrame({
        "Temperature": (
            [np.nan, np.inf, -np.inf]
            + [36, 37, 38] * 5
            + [60]
        )
    })

    original = dataset.copy(deep=True)

    detect_zscore_outliers(dataset)

    pd.testing.assert_frame_equal(dataset, original)


def test_zscore_non_numeric_dataset():
    dataset = pd.DataFrame({
        "Sample": ["A", "B", "C"]
    })

    analysis = detect_zscore_outliers(dataset)

    assert analysis["numeric_columns"] == []
    assert analysis["results"] == []
    assert analysis["warnings"]


# ============================================================
# END OF SCIENTIFIC DATA ANALYSIS TEST SUITE
# ============================================================
