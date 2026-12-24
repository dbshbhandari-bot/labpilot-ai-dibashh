import json
import math

import pandas as pd
import pytest

from app.services.scientific_data_analysis import (
    calculate_descriptive_statistics
)


@pytest.fixture
def large_integer_dataset():

    return pd.DataFrame({
        "Measurement": [
            10**16,
            10**16 + 1,
            10**16 + 2,
            10**16 + 3
        ]
    })


@pytest.fixture
def large_integer_statistics(large_integer_dataset):

    result = calculate_descriptive_statistics(
        large_integer_dataset
    )

    return result["statistics"][0]


def test_large_integer_minimum(large_integer_statistics):

    assert large_integer_statistics["minimum"] == 10**16


def test_large_integer_maximum(large_integer_statistics):

    assert large_integer_statistics["maximum"] == 10**16 + 3


def test_large_integer_range(large_integer_statistics):

    assert large_integer_statistics["range"] == 3


def test_large_integer_variance(large_integer_statistics):

    assert large_integer_statistics["variance"] == pytest.approx(
        5 / 3
    )


def test_large_integer_standard_deviation(
    large_integer_statistics
):

    assert large_integer_statistics[
        "standard_deviation"
    ] == pytest.approx(math.sqrt(5 / 3))


def test_large_integer_standard_error(
    large_integer_statistics
):

    assert large_integer_statistics[
        "standard_error"
    ] == pytest.approx(math.sqrt(5 / 3) / 2)


def test_large_integer_exact_mean(large_integer_statistics):

    assert large_integer_statistics[
        "exact_mean"
    ] == "20000000000000003/2"


def test_large_integer_exact_median(large_integer_statistics):

    assert large_integer_statistics[
        "exact_median"
    ] == "20000000000000003/2"


def test_large_integer_exact_q1(large_integer_statistics):

    assert large_integer_statistics[
        "exact_q1"
    ] == "40000000000000003/4"


def test_large_integer_exact_q3(large_integer_statistics):

    assert large_integer_statistics[
        "exact_q3"
    ] == "40000000000000009/4"


def test_large_integer_iqr(large_integer_statistics):

    assert large_integer_statistics[
        "interquartile_range"
    ] == pytest.approx(1.5)


def test_all_missing_measurements():

    dataset = pd.DataFrame({
        "Measurement": [float("nan")] * 4
    })

    result = calculate_descriptive_statistics(dataset)

    assert result["statistics"] == []
    assert result["warnings"]


def test_precision_strict_json_compatibility(
    large_integer_dataset
):

    result = calculate_descriptive_statistics(
        large_integer_dataset
    )

    serialized = json.dumps(result, allow_nan=False)

    assert isinstance(serialized, str)


def test_missing_dataset_strict_json_compatibility():

    dataset = pd.DataFrame({
        "Measurement": [float("nan")] * 4
    })

    result = calculate_descriptive_statistics(dataset)

    json.dumps(result, allow_nan=False)


def test_precision_analysis_preserves_original_dataset(
    large_integer_dataset
):

    original = large_integer_dataset.copy(deep=True)

    calculate_descriptive_statistics(
        large_integer_dataset
    )

    pd.testing.assert_frame_equal(
        large_integer_dataset,
        original
    )