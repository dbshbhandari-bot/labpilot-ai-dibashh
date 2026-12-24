import math

import pandas as pd
import pytest

from app.services.scientific_calculations import (
    extract_calculation_measurements,
    build_mean_calculation,
    build_median_calculation,
    build_variance_calculation,
    build_range_calculation,
    build_quartile_calculation,
    build_standard_error_calculation,
)


@pytest.fixture
def sample_dataset():
    return pd.DataFrame({
        "Measurement": [10, 20, 30, 40, 50]
    })


def test_measurement_extraction(sample_dataset):

    result = extract_calculation_measurements(
        sample_dataset, "Measurement"
    )

    assert result["total_measurements"] == 5
    assert result["valid_count"] == 5
    assert result["excluded_count"] == 0


def test_arithmetic_mean(sample_dataset):

    result = build_mean_calculation(
        sample_dataset, "Measurement"
    )

    assert result["status"] == "Completed"
    assert result["sum_of_measurements"] == 150
    assert result["mean"] == pytest.approx(30)


def test_median_odd_sample(sample_dataset):

    result = build_median_calculation(
        sample_dataset, "Measurement"
    )

    assert result["status"] == "Completed"
    assert result["median"] == pytest.approx(30)
    assert result["middle_positions"] == [3]


def test_median_even_sample():

    dataset = pd.DataFrame({
        "Measurement": [10, 20, 30, 40]
    })

    result = build_median_calculation(
        dataset, "Measurement"
    )

    assert result["status"] == "Completed"
    assert result["median"] == pytest.approx(25)
    assert result["middle_positions"] == [2, 3]


def test_sample_variance(sample_dataset):

    result = build_variance_calculation(
        sample_dataset, "Measurement"
    )

    assert result["status"] == "Completed"
    assert result["degrees_of_freedom"] == 4
    assert result["sum_squared_deviations"] == pytest.approx(1000)
    assert result["variance"] == pytest.approx(250)


def test_standard_deviation(sample_dataset):

    result = build_variance_calculation(
        sample_dataset, "Measurement"
    )

    assert result["standard_deviation"] == pytest.approx(
        math.sqrt(250)
    )


def test_range_calculation(sample_dataset):

    result = build_range_calculation(
        sample_dataset, "Measurement"
    )

    assert result["status"] == "Completed"
    assert result["minimum"] == 10
    assert result["maximum"] == 50
    assert result["range"] == 40
    assert result["minimum_rows"] == [1]
    assert result["maximum_rows"] == [5]


def test_quartile_calculation(sample_dataset):

    result = build_quartile_calculation(
        sample_dataset, "Measurement"
    )

    assert result["status"] == "Completed"
    assert result["q1"] == pytest.approx(20)
    assert result["q2"] == pytest.approx(30)
    assert result["q3"] == pytest.approx(40)
    assert result["interquartile_range"] == pytest.approx(20)


def test_standard_error(sample_dataset):

    result = build_standard_error_calculation(
        sample_dataset, "Measurement"
    )

    expected_sem = math.sqrt(250) / math.sqrt(5)

    assert result["status"] == "Completed"
    assert result["standard_error"] == pytest.approx(
        expected_sem
    )


def test_original_dataset_is_not_modified(sample_dataset):

    original_dataset = sample_dataset.copy(deep=True)

    functions = [
        extract_calculation_measurements,
        build_mean_calculation,
        build_median_calculation,
        build_variance_calculation,
        build_range_calculation,
        build_quartile_calculation,
        build_standard_error_calculation
    ]

    for function in functions:
        function(sample_dataset, "Measurement")

    pd.testing.assert_frame_equal(
        sample_dataset,
        original_dataset
    )

def test_extraction_with_missing_measurements():

    dataset = pd.DataFrame({
        "Measurement": [10.0, float("nan"), 30.0]
    })

    result = extract_calculation_measurements(
        dataset, "Measurement"
    )

    assert result["total_measurements"] == 3
    assert result["valid_count"] == 2
    assert result["missing_count"] == 1
    assert result["excluded_count"] == 1
    assert result["excluded_measurements"][0]["row_number"] == 2


def test_extraction_with_infinite_measurements():

    dataset = pd.DataFrame({
        "Measurement": [
            10.0,
            float("inf"),
            float("-inf"),
            30.0
        ]
    })

    result = extract_calculation_measurements(
        dataset, "Measurement"
    )

    assert result["valid_count"] == 2
    assert result["infinite_count"] == 2
    assert result["excluded_count"] == 2


def test_mean_with_missing_and_infinite_values():

    dataset = pd.DataFrame({
        "Measurement": [
            10.0,
            float("nan"),
            20.0,
            float("inf"),
            30.0
        ]
    })

    result = build_mean_calculation(
        dataset, "Measurement"
    )

    assert result["status"] == "Completed"
    assert result["valid_count"] == 3
    assert result["excluded_count"] == 2
    assert result["mean"] == pytest.approx(20)
    assert len(result["warnings"]) > 0


def test_invalid_column():

    dataset = pd.DataFrame({
        "Measurement": [10, 20, 30]
    })

    with pytest.raises(ValueError):
        extract_calculation_measurements(
            dataset, "InvalidColumn"
        )


def test_non_numeric_column():

    dataset = pd.DataFrame({
        "Sample": ["A", "B", "C"]
    })

    with pytest.raises(ValueError):
        extract_calculation_measurements(
            dataset, "Sample"
        )


def test_duplicate_column_names():

    dataset = pd.DataFrame(
        [[10, 20], [30, 40]],
        columns=["Measurement", "Measurement"]
    )

    with pytest.raises(ValueError):
        extract_calculation_measurements(
            dataset, "Measurement"
        )


@pytest.mark.parametrize(
    "function",
    [
        build_mean_calculation,
        build_median_calculation,
        build_variance_calculation,
        build_range_calculation,
        build_quartile_calculation,
        build_standard_error_calculation
    ]
)
def test_empty_dataset(function):

    dataset = pd.DataFrame({
        "Measurement": pd.Series(dtype="float64")
    })

    result = function(dataset, "Measurement")

    assert result["valid_count"] == 0
    assert result["status"] == "Unavailable"
    assert len(result["warnings"]) > 0


def test_all_measurements_missing():

    dataset = pd.DataFrame({
        "Measurement": [
            float("nan"),
            float("nan"),
            float("nan")
        ]
    })

    result = build_mean_calculation(
        dataset, "Measurement"
    )

    assert result["status"] == "Unavailable"
    assert result["valid_count"] == 0
    assert result["excluded_count"] == 3
    assert result["mean"] is None


def test_variance_single_measurement():

    dataset = pd.DataFrame({
        "Measurement": [25]
    })

    result = build_variance_calculation(
        dataset, "Measurement"
    )

    assert result["status"] == "Unavailable"
    assert result["variance"] is None
    assert result["standard_deviation"] is None


def test_standard_error_single_measurement():

    dataset = pd.DataFrame({
        "Measurement": [25]
    })

    result = build_standard_error_calculation(
        dataset, "Measurement"
    )

    assert result["status"] == "Unavailable"
    assert result["standard_error"] is None


def test_constant_measurements():

    dataset = pd.DataFrame({
        "Measurement": [37, 37, 37, 37, 37]
    })

    variance = build_variance_calculation(
        dataset, "Measurement"
    )

    quartiles = build_quartile_calculation(
        dataset, "Measurement"
    )

    measurement_range = build_range_calculation(
        dataset, "Measurement"
    )

    standard_error = build_standard_error_calculation(
        dataset, "Measurement"
    )

    assert variance["variance"] == 0
    assert variance["standard_deviation"] == 0
    assert quartiles["interquartile_range"] == 0
    assert measurement_range["range"] == 0
    assert standard_error["standard_error"] == 0


def test_repeated_extreme_measurements():

    dataset = pd.DataFrame({
        "Measurement": [10, 50, 10, 30, 50]
    })

    result = build_range_calculation(
        dataset, "Measurement"
    )

    assert result["minimum_rows"] == [1, 3]
    assert result["maximum_rows"] == [2, 5]
    assert result["range"] == 40


def test_median_preserves_original_row_numbers():

    dataset = pd.DataFrame({
        "Measurement": [50, 10, 30, 20, 40]
    })

    result = build_median_calculation(
        dataset, "Measurement"
    )

    sorted_rows = [
        measurement["row_number"]
        for measurement in result["sorted_measurements"]
    ]

    assert sorted_rows == [2, 4, 3, 5, 1]
    assert result["median"] == 30


def test_outliers_are_not_silently_removed():

    dataset = pd.DataFrame({
        "Measurement": [10, 11, 12, 13, 1000]
    })

    result = build_mean_calculation(
        dataset, "Measurement"
    )

    assert result["valid_count"] == 5
    assert result["excluded_count"] == 0
    assert result["mean"] == pytest.approx(209.2)


def test_duplicate_measurements_are_retained():

    dataset = pd.DataFrame({
        "Measurement": [10, 20, 20, 30]
    })

    result = build_mean_calculation(
        dataset, "Measurement"
    )

    assert result["valid_count"] == 4
    assert result["excluded_count"] == 0
    assert result["mean"] == pytest.approx(20)


def test_mean_overflow_handling():

    dataset = pd.DataFrame({
        "Measurement": [1e308, 1e308]
    })

    result = build_mean_calculation(
        dataset, "Measurement"
    )

    assert result["status"] == "Unavailable"
    assert result["mean"] is None
    assert len(result["warnings"]) > 0


def test_variance_overflow_handling():

    dataset = pd.DataFrame({
        "Measurement": [-1e200, 1e200]
    })

    result = build_variance_calculation(
        dataset, "Measurement"
    )

    assert result["status"] == "Unavailable"
    assert result["variance"] is None
    assert len(result["warnings"]) > 0


def test_range_overflow_handling():

    dataset = pd.DataFrame({
        "Measurement": [-1e308, 1e308]
    })

    result = build_range_calculation(
        dataset, "Measurement"
    )

    assert result["status"] == "Unavailable"
    assert result["range"] is None
    assert len(result["warnings"]) > 0


def test_quartile_linear_interpolation():

    dataset = pd.DataFrame({
        "Measurement": [10, 20, 30, 40]
    })

    result = build_quartile_calculation(
        dataset, "Measurement"
    )

    assert result["q1"] == pytest.approx(17.5)
    assert result["q2"] == pytest.approx(25.0)
    assert result["q3"] == pytest.approx(32.5)
    assert result["interquartile_range"] == pytest.approx(15)


def test_quartile_small_sample_warning():

    dataset = pd.DataFrame({
        "Measurement": [10, 20]
    })

    result = build_quartile_calculation(
        dataset, "Measurement"
    )

    assert result["status"] == "Completed"
    assert len(result["warnings"]) > 0