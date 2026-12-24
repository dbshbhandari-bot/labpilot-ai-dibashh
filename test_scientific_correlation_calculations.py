import json

import numpy as np
import pandas as pd
import pytest

from app.services.scientific_correlation_calculations import (
    build_pearson_calculation
)

from app.services.scientific_data_analysis import (
    calculate_correlation_analysis
)


def test_perfect_positive_correlation():

    dataset = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [2, 4, 6, 8, 10]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["status"] == "Completed"

    assert result["correlation"] == pytest.approx(1.0)

    assert result["calculated_correlation"] == pytest.approx(1.0)

    assert result["direction"] == "Positive"

    assert result["strength"] == "Very strong"


def test_perfect_negative_correlation():

    dataset = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [10, 8, 6, 4, 2]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["status"] == "Completed"

    assert result["correlation"] == pytest.approx(-1.0)

    assert result["calculated_correlation"] == pytest.approx(-1.0)

    assert result["direction"] == "Negative"


def test_zero_correlation():

    dataset = pd.DataFrame({
        "X": [-2, -1, 0, 1, 2],
        "Y": [4, 1, 0, 1, 4]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["status"] == "Completed"

    assert result["correlation"] == pytest.approx(0.0)

    assert result["direction"] == "No linear correlation"


def test_original_measurements():

    dataset = pd.DataFrame({
        "X": [10, 20, 30],
        "Y": [5, 10, 15]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["valid_count"] == 3

    assert result["excluded_count"] == 0

    assert result["valid_measurements"][0] == {
        "row_number": 1,
        "x": 10,
        "y": 5
    }


def test_missing_measurements():

    dataset = pd.DataFrame({
        "X": [1, np.nan, 3, 4, 5],
        "Y": [2, 4, 6, np.nan, 10]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["status"] == "Completed"

    assert result["valid_count"] == 3

    assert result["excluded_count"] == 2

    assert result["correlation"] == pytest.approx(1.0)

    assert result["excluded_measurements"][0]["row_number"] == 2

    assert result["excluded_measurements"][1]["row_number"] == 4

    assert "Missing X" in (
        result["excluded_measurements"][0]["reason"]
    )

    assert "Missing Y" in (
        result["excluded_measurements"][1]["reason"]
    )


def test_infinite_measurements():

    dataset = pd.DataFrame({
        "X": [1, np.inf, 3, 4, 5],
        "Y": [2, 4, 6, -np.inf, 10]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["status"] == "Completed"

    assert result["valid_count"] == 3

    assert result["excluded_count"] == 2

    assert result["correlation"] == pytest.approx(1.0)

    assert "Infinite X" in (
        result["excluded_measurements"][0]["reason"]
    )

    assert "Infinite Y" in (
        result["excluded_measurements"][1]["reason"]
    )


def test_insufficient_measurements():

    dataset = pd.DataFrame({
        "X": [1, 2],
        "Y": [2, 4]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["status"] == "Unavailable"

    assert result["correlation"] is None

    assert result["warnings"]


def test_constant_variable():

    dataset = pd.DataFrame({
        "X": [37, 37, 37, 37, 37],
        "Y": [1, 2, 3, 4, 5]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["status"] == "Unavailable"

    assert result["correlation"] is None

    assert result["warnings"]


def test_empty_dataset():

    dataset = pd.DataFrame({
        "X": pd.Series(dtype=float),
        "Y": pd.Series(dtype=float)
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["status"] == "Unavailable"

    assert result["valid_count"] == 0

    assert result["correlation"] is None


def test_numerical_transformations():

    dataset = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [2, 4, 6, 8, 10]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["reference_x"] == 1

    assert result["reference_y"] == 2

    assert result["scale_x"] == pytest.approx(4)

    assert result["scale_y"] == pytest.approx(8)

    assert result["mean_x"] == pytest.approx(3)

    assert result["mean_y"] == pytest.approx(6)

    assert result["transformed_mean_x"] == pytest.approx(0.5)

    assert result["transformed_mean_y"] == pytest.approx(0.5)


def test_mathematical_intermediate_results():

    dataset = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [2, 4, 6, 8, 10]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert len(result["deviation_rows"]) == 5

    assert result["sum_cross_products"] == pytest.approx(0.625)

    assert result["sum_squared_x"] == pytest.approx(0.625)

    assert result["sum_squared_y"] == pytest.approx(0.625)

    assert result["denominator"] == pytest.approx(0.625)

    assert result["deviation_rows"][0]["deviation_x"] == pytest.approx(-0.5)

    assert result["deviation_rows"][0]["cross_product"] == pytest.approx(0.25)


def test_large_integer_precision():

    base = 10 ** 16

    dataset = pd.DataFrame({
        "X": [base + i for i in range(5)],
        "Y": [base + 2 * i for i in range(5)]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["status"] == "Completed"

    assert result["correlation"] == pytest.approx(1.0)

    assert result["calculated_correlation"] == pytest.approx(1.0)

    assert result["valid_measurements"][1]["x"] == base + 1


def test_extreme_floating_point_values():

    dataset = pd.DataFrame({
        "X": [-1e308, 0.0, 1e308],
        "Y": [-1e307, 0.0, 1e307]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    assert result["status"] == "Completed"

    assert result["correlation"] == pytest.approx(1.0)

    assert result["calculated_correlation"] == pytest.approx(1.0)


def test_existing_engine_consistency():

    dataset = pd.DataFrame({
        "X": [1, 3, 5, 7, 9],
        "Y": [2, 8, 4, 10, 6]
    })

    detailed = build_pearson_calculation(
        dataset, "X", "Y"
    )

    existing = calculate_correlation_analysis(
        dataset
    )["correlations"][0]

    assert detailed["status"] == "Completed"

    assert detailed["calculated_correlation"] == pytest.approx(
        existing["correlation"],
        rel=1e-9,
        abs=1e-12
    )


def test_original_dataset_unchanged():

    dataset = pd.DataFrame({
        "X": [1, np.nan, 3, 4],
        "Y": [2, 4, 6, 8]
    })

    original = dataset.copy(deep=True)

    build_pearson_calculation(
        dataset, "X", "Y"
    )

    pd.testing.assert_frame_equal(
        dataset, original
    )


def test_invalid_variable():

    dataset = pd.DataFrame({
        "X": [1, 2, 3],
        "Y": [2, 4, 6]
    })

    with pytest.raises(ValueError):

        build_pearson_calculation(
            dataset, "Unknown", "Y"
        )


def test_identical_variables():

    dataset = pd.DataFrame({
        "X": [1, 2, 3]
    })

    with pytest.raises(ValueError):

        build_pearson_calculation(
            dataset, "X", "X"
        )


def test_non_numeric_variable():

    dataset = pd.DataFrame({
        "X": ["A", "B", "C"],
        "Y": [1, 2, 3]
    })

    with pytest.raises(ValueError):

        build_pearson_calculation(
            dataset, "X", "Y"
        )


def test_duplicate_column_names():

    dataset = pd.DataFrame(
        [[1, 2], [3, 4], [5, 6]],
        columns=["X", "X"]
    )

    with pytest.raises(ValueError):

        build_pearson_calculation(
            dataset, "X", "Y"
        )


def test_json_compatibility():

    dataset = pd.DataFrame({
        "X": [1, np.nan, 3, 4, np.inf],
        "Y": [2, 4, 6, 8, 10]
    })

    result = build_pearson_calculation(
        dataset, "X", "Y"
    )

    serialized = json.dumps(
        result,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored["status"] == "Completed"

    assert restored["valid_count"] == 3

    assert restored["excluded_count"] == 2