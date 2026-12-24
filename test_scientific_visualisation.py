
import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from app.services.scientific_visualisation import (
    generate_histogram,
    generate_box_plot
)


# ==========================================
# HISTOGRAM TESTS
# ==========================================


def test_histogram_mathematical_accuracy():
    dataset = pd.DataFrame({
        "Temperature": [
            20, 21, 22, 23, 24,
            25, 26, 27, 28, 29
        ]
    })

    result = generate_histogram(
        dataset, "Temperature", bins=3
    )

    assert result["valid_measurements"] == 10
    assert result["excluded_measurements"] == 0
    assert result["minimum"] == 20
    assert result["maximum"] == 29
    assert result["range"] == 9
    assert result["bin_width"] == 3
    assert result["actual_bins"] == 3

    assert result["bin_boundaries"] == [
        20, 23, 26, 29
    ]

    assert result["frequencies"] == [3, 3, 4]
    assert result["warnings"] == []


def test_histogram_invalid_measurements():
    dataset = pd.DataFrame({
        "Temperature": [
            20, 21, np.nan, 22, 23,
            np.inf, 24, 25, -np.inf,
            26, 27, 28, 29
        ]
    })

    result = generate_histogram(
        dataset, "Temperature", bins=3
    )

    assert result["valid_measurements"] == 10
    assert result["excluded_measurements"] == 3
    assert result["frequencies"] == [3, 3, 4]

    assert any(
        "3 missing or infinite" in warning
        for warning in result["warnings"]
    )


def test_histogram_constant_measurements():
    dataset = pd.DataFrame({
        "Temperature": [37] * 10
    })

    result = generate_histogram(
        dataset, "Temperature", bins=5
    )

    assert result["requested_bins"] == 5
    assert result["actual_bins"] == 1
    assert result["range"] == 0
    assert result["bin_width"] is None
    assert result["frequencies"] == [10]
    assert result["bin_boundaries"] == []

    assert any(
        "identical" in warning
        for warning in result["warnings"]
    )


def test_histogram_all_invalid_measurements():
    dataset = pd.DataFrame({
        "Temperature": [
            np.nan, np.inf, -np.inf
        ]
    })

    with pytest.raises(
        ValueError,
        match="No valid numerical measurements"
    ):
        generate_histogram(
            dataset, "Temperature"
        )


def test_histogram_non_numeric_data():
    dataset = pd.DataFrame({
        "Observation": [
            "Clear", "Cloudy", "Yellow"
        ]
    })

    with pytest.raises(
        ValueError,
        match="requires numerical data"
    ):
        generate_histogram(
            dataset, "Observation"
        )


def test_histogram_invalid_column():
    dataset = pd.DataFrame({
        "Temperature": [20, 25, 30]
    })

    with pytest.raises(
        ValueError,
        match="selected column does not exist"
    ):
        generate_histogram(
            dataset, "Pressure"
        )


@pytest.mark.parametrize(
    "bins",
    [0, -5, 101, 2.5, True]
)
def test_histogram_invalid_bins(bins):
    dataset = pd.DataFrame({
        "Temperature": [20, 21, 22, 23, 24]
    })

    with pytest.raises(
        ValueError,
        match="number of bins must be an integer"
    ):
        generate_histogram(
            dataset, "Temperature", bins=bins
        )


def test_histogram_numerical_overflow():
    dataset = pd.DataFrame({
        "Measurement": [-1e308, 1e308]
    })

    with pytest.raises(
        ValueError,
        match="numerical overflow"
    ):
        generate_histogram(
            dataset, "Measurement"
        )


def test_histogram_large_integer_precision():
    dataset = pd.DataFrame({
        "Measurement": [
            10000000000000000,
            10000000000000001,
            10000000000000002,
            10000000000000003
        ]
    })

    with pytest.raises(
        ValueError,
        match="safe floating-point integer precision"
    ):
        generate_histogram(
            dataset, "Measurement"
        )


def test_histogram_preserves_original_dataset():
    dataset = pd.DataFrame({
        "Temperature": [
            20, 21, np.nan, 22,
            np.inf, 23, 24
        ]
    })

    original = dataset.copy(deep=True)

    result = generate_histogram(
        dataset, "Temperature", bins=4
    )

    pd.testing.assert_frame_equal(
        dataset, original
    )

    assert result["valid_measurements"] == 5
    assert result["excluded_measurements"] == 2


def test_histogram_figure_generation():
    dataset = pd.DataFrame({
        "Temperature": [
            20, 21, 22, 23, 24,
            25, 26, 27, 28, 29
        ]
    })

    result = generate_histogram(
        dataset, "Temperature", bins=3
    )

    figure = result["figure"]

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 1
    assert figure.data[0].type == "bar"

    assert list(figure.data[0].y) == [3, 3, 4]

    assert list(figure.data[0].x) == (
        result["bin_labels"]
    )


def test_histogram_frequency_conservation():
    dataset = pd.DataFrame({
        "Measurement": list(range(100))
    })

    result = generate_histogram(
        dataset, "Measurement", bins=10
    )

    assert sum(result["frequencies"]) == (
        result["valid_measurements"]
    )

    assert result["actual_bins"] == 10
    assert len(result["bin_boundaries"]) == 11


# ==========================================
# BOX PLOT TESTS
# ==========================================


def test_box_plot_mathematical_accuracy():
    dataset = pd.DataFrame({
        "Temperature": [
            10, 34, 35, 36, 37,
            38, 39, 40, 80
        ]
    })

    result = generate_box_plot(
        dataset, "Temperature"
    )

    assert result["valid_measurements"] == 9
    assert result["excluded_measurements"] == 0
    assert result["minimum"] == 10
    assert result["maximum"] == 80
    assert result["q1"] == 35
    assert result["median"] == 37
    assert result["q3"] == 39
    assert result["iqr"] == 4
    assert result["lower_bound"] == 29
    assert result["upper_bound"] == 45
    assert result["lower_whisker"] == 34
    assert result["upper_whisker"] == 40
    assert result["outlier_count"] == 2

    assert [
        item["value"]
        for item in result["outliers"]
    ] == [10, 80]

    assert [
        item["row_number"]
        for item in result["outliers"]
    ] == [1, 9]


def test_box_plot_clean_measurements():
    dataset = pd.DataFrame({
        "Temperature": [
            34, 35, 36, 37, 38, 39, 40
        ]
    })

    result = generate_box_plot(
        dataset, "Temperature"
    )

    assert result["q1"] == 35.5
    assert result["median"] == 37
    assert result["q3"] == 38.5
    assert result["iqr"] == 3
    assert result["lower_bound"] == 31
    assert result["upper_bound"] == 43
    assert result["lower_whisker"] == 34
    assert result["upper_whisker"] == 40
    assert result["outlier_count"] == 0
    assert result["outliers"] == []
    assert result["warnings"] == []
    assert len(result["figure"].data) == 1


def test_box_plot_invalid_measurements():
    dataset = pd.DataFrame({
        "Temperature": [
            np.nan, 10, 34, 35, np.inf,
            36, 37, 38, 39, 40, 80, -np.inf
        ]
    })

    result = generate_box_plot(
        dataset, "Temperature"
    )

    assert result["valid_measurements"] == 9
    assert result["excluded_measurements"] == 3
    assert result["q1"] == 35
    assert result["median"] == 37
    assert result["q3"] == 39
    assert result["outlier_count"] == 2

    assert [
        item["row_number"]
        for item in result["outliers"]
    ] == [2, 11]

    assert any(
        "3 missing or infinite" in warning
        for warning in result["warnings"]
    )


def test_box_plot_insufficient_measurements():
    dataset = pd.DataFrame({
        "Measurement": [20, 21, 22]
    })

    with pytest.raises(
        ValueError,
        match="At least four valid measurements"
    ):
        generate_box_plot(
            dataset, "Measurement"
        )


def test_box_plot_non_numeric_data():
    dataset = pd.DataFrame({
        "Observation": [
            "Clear", "Cloudy",
            "Yellow", "Clear"
        ]
    })

    with pytest.raises(
        ValueError,
        match="requires numerical data"
    ):
        generate_box_plot(
            dataset, "Observation"
        )


def test_box_plot_invalid_column():
    dataset = pd.DataFrame({
        "Temperature": [20, 21, 22, 23]
    })

    with pytest.raises(
        ValueError,
        match="selected column does not exist"
    ):
        generate_box_plot(
            dataset, "Pressure"
        )


def test_box_plot_zero_iqr():
    dataset = pd.DataFrame({
        "Temperature": [37] * 8 + [60]
    })

    with pytest.raises(
        ValueError,
        match="reliable IQR outlier classification"
    ):
        generate_box_plot(
            dataset, "Temperature"
        )


def test_box_plot_numerical_overflow():
    dataset = pd.DataFrame({
        "Measurement": [
            -1e308, -1e308,
            0.0, 1e308, 1e308
        ]
    })

    with pytest.raises(
        ValueError,
        match="statistics could not be calculated reliably"
    ):
        generate_box_plot(
            dataset, "Measurement"
        )


def test_box_plot_large_integer_precision():
    dataset = pd.DataFrame({
        "Measurement": [
            10**16 + i for i in range(5)
        ]
    })

    with pytest.raises(
        ValueError,
        match="safe floating-point integer precision"
    ):
        generate_box_plot(
            dataset, "Measurement"
        )


def test_box_plot_preserves_original_dataset():
    dataset = pd.DataFrame({
        "Temperature": [
            np.nan, 10, 34, 35, np.inf,
            36, 37, 38, 39, 40, 80, -np.inf
        ]
    })

    original = dataset.copy(deep=True)

    generate_box_plot(
        dataset, "Temperature"
    )

    pd.testing.assert_frame_equal(
        dataset, original
    )


def test_box_plot_figure_generation():
    dataset = pd.DataFrame({
        "Temperature": [
            10, 34, 35, 36, 37,
            38, 39, 40, 80
        ]
    })

    result = generate_box_plot(
        dataset, "Temperature"
    )

    figure = result["figure"]

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 2

    box_trace = figure.data[0]
    outlier_trace = figure.data[1]

    assert box_trace.type == "box"
    assert outlier_trace.type == "scatter"

    assert list(box_trace.q1) == [35]
    assert list(box_trace.median) == [37]
    assert list(box_trace.q3) == [39]
    assert list(box_trace.lowerfence) == [34]
    assert list(box_trace.upperfence) == [40]

    assert list(outlier_trace.y) == [10, 80]
    assert list(outlier_trace.customdata) == [1, 9]


def test_box_plot_category_alignment():
    dataset = pd.DataFrame({
        "Temperature": [
            10, 34, 35, 36, 37,
            38, 39, 40, 80
        ]
    })

    result = generate_box_plot(
        dataset, "Temperature"
    )

    figure = result["figure"]

    assert list(figure.data[0].x) == [
        "Temperature"
    ]

    assert list(figure.data[1].x) == [
        "Temperature", "Temperature"
    ]

# ==========================================
# SCATTER PLOT TESTS
# ==========================================

from app.services.scientific_visualisation import (
    generate_scatter_plot
)


def test_scatter_plot_positive_correlation():
    dataset = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [2, 4, 6, 8, 10]
    })

    result = generate_scatter_plot(dataset, "X", "Y")

    assert result["valid_measurements"] == 5
    assert result["excluded_measurements"] == 0
    assert result["correlation"] == pytest.approx(1.0)
    assert result["direction"] == "Positive"
    assert result["strength"] == "Very strong"
    assert result["warnings"] == []


def test_scatter_plot_negative_correlation():
    dataset = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [10, 8, 6, 4, 2]
    })

    result = generate_scatter_plot(dataset, "X", "Y")

    assert result["correlation"] == pytest.approx(-1.0)
    assert result["direction"] == "Negative"
    assert result["strength"] == "Very strong"


def test_scatter_plot_nonlinear_relationship():
    dataset = pd.DataFrame({
        "X": [-2, -1, 0, 1, 2],
        "Y": [4, 1, 0, 1, 4]
    })

    result = generate_scatter_plot(dataset, "X", "Y")

    assert result["correlation"] == pytest.approx(0.0)
    assert result["direction"] == "No linear correlation"
    assert result["valid_measurements"] == 5


def test_scatter_plot_invalid_measurements():
    dataset = pd.DataFrame({
        "X": [1, 2, np.nan, 4, 5, 6],
        "Y": [2, 4, 6, np.inf, 10, 12]
    })

    result = generate_scatter_plot(dataset, "X", "Y")

    assert result["valid_measurements"] == 4
    assert result["excluded_measurements"] == 2
    assert result["x_values"] == [1, 2, 5, 6]
    assert result["y_values"] == [2, 4, 10, 12]
    assert result["row_numbers"] == [1, 2, 5, 6]
    assert result["correlation"] == pytest.approx(1.0)

    assert any(
        "excluded" in warning
        for warning in result["warnings"]
    )


def test_scatter_plot_missing_column():
    dataset = pd.DataFrame({
        "X": [1, 2, 3],
        "Y": [2, 4, 6]
    })

    with pytest.raises(
        ValueError,
        match="selected columns do not exist"
    ):
        generate_scatter_plot(dataset, "X", "Z")


def test_scatter_plot_same_column():
    dataset = pd.DataFrame({
        "X": [1, 2, 3]
    })

    with pytest.raises(
        ValueError,
        match="Select two different numerical columns"
    ):
        generate_scatter_plot(dataset, "X", "X")


def test_scatter_plot_non_numeric_data():
    dataset = pd.DataFrame({
        "X": [1, 2, 3],
        "Y": ["Red", "Blue", "Green"]
    })

    with pytest.raises(
        ValueError,
        match="requires two numerical columns"
    ):
        generate_scatter_plot(dataset, "X", "Y")


def test_scatter_plot_insufficient_measurements():
    dataset = pd.DataFrame({
        "X": [1, np.nan, 3],
        "Y": [2, 4, np.inf]
    })

    with pytest.raises(
        ValueError,
        match="At least two valid paired measurements"
    ):
        generate_scatter_plot(dataset, "X", "Y")


def test_scatter_plot_completely_invalid_data():
    dataset = pd.DataFrame({
        "X": [np.nan, np.inf],
        "Y": [2, 4]
    })

    with pytest.raises(
        ValueError,
        match="At least two valid paired measurements"
    ):
        generate_scatter_plot(dataset, "X", "Y")


def test_scatter_plot_numerical_overflow():
    dataset = pd.DataFrame({
        "X": [-1e308, 0, 1e308],
        "Y": [1, 2, 3]
    })

    with pytest.raises(
        ValueError,
        match="numerical overflow"
    ):
        generate_scatter_plot(dataset, "X", "Y")


def test_scatter_plot_large_integer_precision():
    dataset = pd.DataFrame({
        "X": [10**16 + i for i in range(5)],
        "Y": [1, 2, 3, 4, 5]
    })

    with pytest.raises(
        ValueError,
        match="safe floating-point integer precision"
    ):
        generate_scatter_plot(dataset, "X", "Y")


def test_scatter_plot_two_valid_measurements():
    dataset = pd.DataFrame({
        "X": [1, 2],
        "Y": [2, 4]
    })

    result = generate_scatter_plot(dataset, "X", "Y")

    assert result["valid_measurements"] == 2
    assert result["correlation"] is None
    assert len(result["figure"].data[0].x) == 2

    assert any(
        "At least three valid paired measurements" in warning
        for warning in result["warnings"]
    )


def test_scatter_plot_constant_variable():
    dataset = pd.DataFrame({
        "X": [37, 37, 37, 37, 37],
        "Y": [1, 2, 3, 4, 5]
    })

    result = generate_scatter_plot(dataset, "X", "Y")

    assert result["valid_measurements"] == 5
    assert result["correlation"] is None

    assert any(
        "constant" in warning
        for warning in result["warnings"]
    )


def test_scatter_plot_preserves_original_dataset():
    dataset = pd.DataFrame({
        "X": [1, 2, np.nan, 4, 5, 6],
        "Y": [2, 4, 6, np.inf, 10, 12]
    })

    original = dataset.copy(deep=True)

    generate_scatter_plot(dataset, "X", "Y")

    pd.testing.assert_frame_equal(dataset, original)


def test_scatter_plot_figure_generation():
    dataset = pd.DataFrame({
        "X": [1, 2, np.nan, 4, 5, 6],
        "Y": [2, 4, 6, np.inf, 10, 12]
    })

    result = generate_scatter_plot(dataset, "X", "Y")

    figure = result["figure"]

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 1

    trace = figure.data[0]

    assert trace.type == "scatter"
    assert trace.mode == "markers"

    assert list(trace.x) == [1, 2, 5, 6]
    assert list(trace.y) == [2, 4, 10, 12]
    assert list(trace.customdata) == [1, 2, 5, 6]

    assert figure.layout.xaxis.title.text == "X"
    assert figure.layout.yaxis.title.text == "Y"


# ==========================================
# LINE GRAPH TESTS
# ==========================================

from app.services.scientific_visualisation import (
    generate_line_graph
)


def test_line_graph_normal_measurements():
    dataset = pd.DataFrame({
        "X": [0, 2, 4, 6, 8],
        "Y": [0.05, 0.08, 0.15, 0.35, 0.65]
    })

    result = generate_line_graph(dataset, "X", "Y")

    assert result["valid_measurements"] == 5
    assert result["excluded_measurements"] == 0
    assert result["missing_x_count"] == 0
    assert result["missing_y_count"] == 0
    assert result["duplicate_x_count"] == 0
    assert result["reordered"] is False
    assert result["x_values"] == [0, 2, 4, 6, 8]
    assert result["y_values"] == [
        0.05, 0.08, 0.15, 0.35, 0.65
    ]
    assert result["row_numbers"] == [1, 2, 3, 4, 5]
    assert result["warnings"] == []


def test_line_graph_unordered_measurements():
    dataset = pd.DataFrame({
        "X": [6, 0, 8, 2, 4],
        "Y": [0.35, 0.05, 0.65, 0.08, 0.15]
    })

    result = generate_line_graph(dataset, "X", "Y")

    assert result["reordered"] is True
    assert result["x_values"] == [0, 2, 4, 6, 8]
    assert result["y_values"] == [
        0.05, 0.08, 0.15, 0.35, 0.65
    ]
    assert result["row_numbers"] == [2, 4, 5, 1, 3]

    assert any(
        "sorted" in warning
        for warning in result["warnings"]
    )


def test_line_graph_duplicate_x_values():
    dataset = pd.DataFrame({
        "X": [0, 2, 2, 4, 6],
        "Y": [0.05, 0.08, 0.09, 0.15, 0.35]
    })

    result = generate_line_graph(dataset, "X", "Y")

    assert result["duplicate_x_count"] == 1
    assert result["valid_measurements"] == 5
    assert result["x_values"] == [0, 2, 2, 4, 6]
    assert result["y_values"] == [
        0.05, 0.08, 0.09, 0.15, 0.35
    ]
    assert result["row_numbers"] == [1, 2, 3, 4, 5]

    assert any(
        "repeated X values" in warning
        for warning in result["warnings"]
    )


def test_line_graph_missing_y_measurements():
    dataset = pd.DataFrame({
        "X": [0, 2, 4, 6, 8],
        "Y": [0.05, 0.08, np.nan, 0.35, 0.65]
    })

    result = generate_line_graph(dataset, "X", "Y")

    assert result["valid_measurements"] == 4
    assert result["excluded_measurements"] == 1
    assert result["missing_y_count"] == 1
    assert result["x_values"] == [0, 2, 4, 6, 8]
    assert result["y_values"] == [
        0.05, 0.08, None, 0.35, 0.65
    ]

    assert result["figure"].data[0].connectgaps is False

    assert any(
        "represented as gaps" in warning
        for warning in result["warnings"]
    )


def test_line_graph_invalid_x_measurements():
    dataset = pd.DataFrame({
        "X": [0, np.nan, 4, np.inf, 8],
        "Y": [0.05, 0.08, 0.15, 0.35, 0.65]
    })

    result = generate_line_graph(dataset, "X", "Y")

    assert result["valid_measurements"] == 3
    assert result["excluded_measurements"] == 2
    assert result["missing_x_count"] == 2
    assert result["missing_y_count"] == 0
    assert result["x_values"] == [0, 4, 8]
    assert result["y_values"] == [0.05, 0.15, 0.65]
    assert result["row_numbers"] == [1, 3, 5]

    assert any(
        "positions on the X axis cannot be determined"
        in warning
        for warning in result["warnings"]
    )


def test_line_graph_missing_column():
    dataset = pd.DataFrame({
        "X": [1, 2, 3],
        "Y": [2, 4, 6]
    })

    with pytest.raises(
        ValueError,
        match="selected columns do not exist"
    ):
        generate_line_graph(dataset, "X", "Z")


def test_line_graph_same_column():
    dataset = pd.DataFrame({
        "X": [1, 2, 3]
    })

    with pytest.raises(
        ValueError,
        match="Select two different numerical columns"
    ):
        generate_line_graph(dataset, "X", "X")


def test_line_graph_non_numeric_data():
    dataset = pd.DataFrame({
        "X": [1, 2, 3],
        "Y": ["Red", "Blue", "Green"]
    })

    with pytest.raises(
        ValueError,
        match="requires two numerical columns"
    ):
        generate_line_graph(dataset, "X", "Y")


def test_line_graph_insufficient_measurements():
    dataset = pd.DataFrame({
        "X": [1, np.nan, 3],
        "Y": [2, 4, np.inf]
    })

    with pytest.raises(
        ValueError,
        match="At least two valid paired measurements"
    ):
        generate_line_graph(dataset, "X", "Y")


def test_line_graph_completely_invalid_data():
    dataset = pd.DataFrame({
        "X": [np.nan, np.inf],
        "Y": [2, 4]
    })

    with pytest.raises(
        ValueError,
        match="At least two valid paired measurements"
    ):
        generate_line_graph(dataset, "X", "Y")


def test_line_graph_constant_x_variable():
    dataset = pd.DataFrame({
        "X": [37, 37, 37],
        "Y": [1, 2, 3]
    })

    with pytest.raises(
        ValueError,
        match="At least two distinct X values"
    ):
        generate_line_graph(dataset, "X", "Y")


def test_line_graph_constant_y_variable():
    dataset = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [37, 37, 37, 37, 37]
    })

    result = generate_line_graph(dataset, "X", "Y")

    assert result["valid_measurements"] == 5
    assert result["y_values"] == [37] * 5
    assert result["warnings"] == []


def test_line_graph_numerical_overflow():
    dataset = pd.DataFrame({
        "X": [-1e308, 0, 1e308],
        "Y": [1, 2, 3]
    })

    with pytest.raises(
        ValueError,
        match="numerical overflow"
    ):
        generate_line_graph(dataset, "X", "Y")


def test_line_graph_large_integer_precision():
    dataset = pd.DataFrame({
        "X": [10**16 + i for i in range(5)],
        "Y": [1, 2, 3, 4, 5]
    })

    with pytest.raises(
        ValueError,
        match="safe floating-point integer precision"
    ):
        generate_line_graph(dataset, "X", "Y")


def test_line_graph_infinite_y_measurement():
    dataset = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [10, 20, np.inf, 40, 50]
    })

    result = generate_line_graph(dataset, "X", "Y")

    assert result["valid_measurements"] == 4
    assert result["missing_y_count"] == 1
    assert result["y_values"] == [
        10, 20, None, 40, 50
    ]
    assert result["figure"].data[0].connectgaps is False


def test_line_graph_preserves_original_dataset():
    dataset = pd.DataFrame({
        "X": [6, 0, np.nan, 2, 4],
        "Y": [0.35, 0.05, 0.65, np.inf, 0.15]
    })

    original = dataset.copy(deep=True)

    generate_line_graph(dataset, "X", "Y")

    pd.testing.assert_frame_equal(dataset, original)


def test_line_graph_figure_generation():
    dataset = pd.DataFrame({
        "X": [0, 2, 4, 6, 8],
        "Y": [0.05, 0.08, np.nan, 0.35, 0.65]
    })

    result = generate_line_graph(dataset, "X", "Y")

    figure = result["figure"]

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 1

    trace = figure.data[0]

    assert trace.type == "scatter"
    assert trace.mode == "lines+markers"
    assert trace.connectgaps is False
    assert trace.line.shape == "linear"

    assert list(trace.x) == [0, 2, 4, 6, 8]
    assert list(trace.y) == [
        0.05, 0.08, None, 0.35, 0.65
    ]
    assert list(trace.customdata) == [1, 2, 3, 4, 5]

    assert figure.layout.xaxis.title.text == "X"
    assert figure.layout.yaxis.title.text == "Y"

# ==========================================
# CORRELATION HEATMAP TESTS
# ==========================================

from app.services.scientific_visualisation import (
    generate_correlation_heatmap
)


def test_heatmap_mathematical_accuracy():
    dataset = pd.DataFrame({
        "Temperature": [1, 2, 3, 4, 5],
        "Growth": [2, 4, 6, 8, 10],
        "Oxygen": [10, 8, 6, 4, 2]
    })

    result = generate_correlation_heatmap(dataset)

    assert result["column_count"] == 3
    assert result["total_pairs"] == 3
    assert result["available_pairs"] == 3
    assert result["unavailable_pairs"] == 0

    expected = [
        [1, 1, -1],
        [1, 1, -1],
        [-1, -1, 1]
    ]

    np.testing.assert_allclose(
        result["correlation_matrix"],
        expected
    )

    assert result["warnings"] == []


def test_heatmap_nonlinear_relationship():
    dataset = pd.DataFrame({
        "X": [-2, -1, 0, 1, 2],
        "Y": [4, 1, 0, 1, 4]
    })

    result = generate_correlation_heatmap(dataset)

    assert result["correlation_matrix"] == [
        [1.0, 0.0],
        [0.0, 1.0]
    ]

    assert result["available_pairs"] == 1


def test_heatmap_missing_measurements():
    dataset = pd.DataFrame({
        "X": [1, 2, np.nan, 4, 5, 6],
        "Y": [2, 4, 6, np.inf, 10, 12]
    })

    result = generate_correlation_heatmap(dataset)

    assert result["paired_measurement_matrix"] == [
        [5, 4],
        [4, 5]
    ]

    assert result["correlation_matrix"][0][1] == (
        pytest.approx(1.0)
    )

    assert any(
        "excluded" in warning
        for warning in result["warnings"]
    )


def test_heatmap_constant_variable():
    dataset = pd.DataFrame({
        "Temperature": [37] * 5,
        "Growth": [1, 2, 3, 4, 5]
    })

    result = generate_correlation_heatmap(dataset)

    assert result["correlation_matrix"] == [
        [None, None],
        [None, 1.0]
    ]

    assert result["available_pairs"] == 0
    assert result["unavailable_pairs"] == 1

    assert result["display_matrix"] == [
        ["N/A", "N/A"],
        ["N/A", "1.00"]
    ]


def test_heatmap_mixed_dataset():
    dataset = pd.DataFrame({
        "Temperature": [1, 2, 3, 4, 5],
        "Growth": [2, 4, 6, 8, 10],
        "Observation": ["A", "B", "C", "D", "E"]
    })

    result = generate_correlation_heatmap(dataset)

    assert result["numeric_columns"] == [
        "Temperature", "Growth"
    ]

    assert result["column_count"] == 2
    assert result["total_pairs"] == 1


def test_heatmap_no_numeric_columns():
    dataset = pd.DataFrame({
        "Observation": ["A", "B", "C"]
    })

    with pytest.raises(
        ValueError,
        match="At least two numerical columns"
    ):
        generate_correlation_heatmap(dataset)


def test_heatmap_one_numeric_column():
    dataset = pd.DataFrame({
        "X": [1, 2, 3],
        "Observation": ["A", "B", "C"]
    })

    with pytest.raises(
        ValueError,
        match="At least two numerical columns"
    ):
        generate_correlation_heatmap(dataset)


def test_heatmap_excessive_columns():
    dataset = pd.DataFrame({
        f"Column_{i}": [1, 2, 3]
        for i in range(31)
    })

    with pytest.raises(
        ValueError,
        match="maximum of 30 numerical columns"
    ):
        generate_correlation_heatmap(dataset)


def test_heatmap_duplicate_column_names():
    dataset = pd.DataFrame(
        [[1, 2], [3, 4], [5, 6]],
        columns=["X", "X"]
    )

    with pytest.raises(
        ValueError,
        match="column names must be unique"
    ):
        generate_correlation_heatmap(dataset)


def test_heatmap_duplicate_display_names():
    dataset = pd.DataFrame(
        [[1, 2], [3, 4], [5, 6]],
        columns=[1, "1"]
    )

    with pytest.raises(
        ValueError,
        match="display names must be unique"
    ):
        generate_correlation_heatmap(dataset)


def test_heatmap_insufficient_measurements():
    dataset = pd.DataFrame({
        "X": [1, 2],
        "Y": [2, 4]
    })

    result = generate_correlation_heatmap(dataset)

    assert result["correlation_matrix"] == [
        [None, None],
        [None, None]
    ]

    assert result["available_pairs"] == 0
    assert result["unavailable_pairs"] == 1


def test_heatmap_completely_invalid_measurements():
    dataset = pd.DataFrame({
        "X": [np.nan, np.inf, -np.inf],
        "Y": [1, 2, 3]
    })

    result = generate_correlation_heatmap(dataset)

    assert result["correlation_matrix"] == [
        [None, None],
        [None, 1.0]
    ]

    assert result["paired_measurement_matrix"] == [
        [0, 0],
        [0, 3]
    ]


def test_heatmap_all_constant_variables():
    dataset = pd.DataFrame({
        "X": [37, 37, 37],
        "Y": [20, 20, 20]
    })

    result = generate_correlation_heatmap(dataset)

    assert result["available_pairs"] == 0
    assert result["unavailable_pairs"] == 1

    assert result["display_matrix"] == [
        ["N/A", "N/A"],
        ["N/A", "N/A"]
    ]


def test_heatmap_maximum_supported_columns():
    dataset = pd.DataFrame({
        f"Column_{i}": [1, 2, 3, 4, 5]
        for i in range(30)
    })

    result = generate_correlation_heatmap(dataset)

    assert result["column_count"] == 30
    assert result["total_pairs"] == 435
    assert result["available_pairs"] == 435
    assert result["unavailable_pairs"] == 0

    assert len(result["correlation_matrix"]) == 30

    assert all(
        len(row) == 30
        for row in result["correlation_matrix"]
    )


def test_heatmap_matrix_symmetry():
    dataset = pd.DataFrame({
        "X": [1, 2, np.nan, 4, 5],
        "Y": [2, 4, 6, 8, 10],
        "Z": [10, 8, 6, 4, 2]
    })

    result = generate_correlation_heatmap(dataset)

    matrix = result["correlation_matrix"]
    counts = result["paired_measurement_matrix"]

    for i in range(result["column_count"]):
        for j in range(result["column_count"]):

            assert matrix[i][j] == matrix[j][i]
            assert counts[i][j] == counts[j][i]

    assert (
        result["available_pairs"]
        + result["unavailable_pairs"]
        == result["total_pairs"]
    )


def test_heatmap_preserves_original_dataset():
    dataset = pd.DataFrame({
        "X": [1, 2, np.nan, 4, 5],
        "Y": [2, 4, 6, np.inf, 10]
    })

    original = dataset.copy(deep=True)

    generate_correlation_heatmap(dataset)

    pd.testing.assert_frame_equal(
        dataset, original
    )


def test_heatmap_figure_generation():
    dataset = pd.DataFrame({
        "X": [1, 2, 3, 4, 5],
        "Y": [2, 4, 6, 8, 10]
    })

    result = generate_correlation_heatmap(dataset)

    figure = result["figure"]

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 1

    trace = figure.data[0]

    assert trace.type == "heatmap"
    assert trace.zmin == -1
    assert trace.zmax == 1
    assert trace.zmid == 0

    assert list(trace.x) == ["X", "Y"]
    assert list(trace.y) == ["X", "Y"]

    np.testing.assert_allclose(
        trace.z,
        result["correlation_matrix"]
    )

    np.testing.assert_array_equal(
        trace.customdata,
        result["paired_measurement_matrix"]
    )


def test_heatmap_unavailable_annotations():
    dataset = pd.DataFrame({
        "X": [37, 37, 37],
        "Y": [1, 2, 3]
    })

    result = generate_correlation_heatmap(dataset)

    annotations = result["figure"].layout.annotations

    assert len(annotations) == 3

    assert all(
        annotation.text == "N/A"
        for annotation in annotations
    )


def test_heatmap_layout_configuration():
    dataset = pd.DataFrame({
        "Temperature": [1, 2, 3, 4, 5],
        "Growth": [2, 4, 6, 8, 10]
    })

    result = generate_correlation_heatmap(dataset)

    layout = result["figure"].layout

    assert layout.title.x == 0.5
    assert layout.title.y == 0.97
    assert layout.margin.t >= 170

    assert layout.xaxis.side == "top"
    assert layout.yaxis.autorange == "reversed"
