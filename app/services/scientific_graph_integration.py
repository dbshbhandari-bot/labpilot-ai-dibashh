import json

import pandas as pd
import plotly.io as pio

from app.services.scientific_visualisation import (
    generate_histogram,
    generate_box_plot,
    generate_scatter_plot,
    generate_line_graph,
    generate_correlation_heatmap
)


MAX_GRAPH_COLUMNS = 20


def prepare_scientific_graphs(
    dataset,
    column_x=None,
    column_y=None,
    histogram_bins=10
):

    if not dataset.columns.is_unique:

        raise ValueError(
            "Scientific dataset column names must be unique."
        )

    if (
        column_x is not None
        and column_y is not None
        and column_x == column_y
    ):

        raise ValueError(
            "Select two distinct numerical variables."
        )

    if (
        isinstance(histogram_bins, bool)
        or not isinstance(histogram_bins, int)
        or not 1 <= histogram_bins <= 100
    ):

        raise ValueError(
            "Histogram bins must be a whole "
            "number between 1 and 100."
        )

    numeric_columns = [
        column
        for column in dataset.columns
        if (
            pd.api.types.is_integer_dtype(
                dataset[column].dtype
            )
            or pd.api.types.is_float_dtype(
                dataset[column].dtype
            )
        )
    ]

    results = {
        "numeric_columns": numeric_columns,
        "column_x": None,
        "column_y": None,
        "graphs": [],
        "warnings": []
    }

    if not numeric_columns:

        results["warnings"].append(
            "No numerical variables are available "
            "for scientific visualisation."
        )

        return results

    # Validate explicitly selected variables

    if column_x is not None and column_x not in numeric_columns:

        raise ValueError(
            "The selected X variable must be numerical."
        )

    if column_y is not None and column_y not in numeric_columns:

        raise ValueError(
            "The selected Y variable must be numerical."
        )

    # Prefer non-constant finite numerical variables

    varying_columns = [
        column
        for column in numeric_columns
        if dataset[column].replace(
            [float("inf"), float("-inf")],
            float("nan")
        ).nunique(dropna=True) > 1
    ]

    preferred_columns = (
        varying_columns
        if varying_columns
        else numeric_columns
    )

    # Automatically select X

    if column_x is None:

        candidates = [
            column
            for column in preferred_columns
            if column != column_y
        ]

        if not candidates:

            candidates = [
                column
                for column in numeric_columns
                if column != column_y
            ]

        if candidates:

            column_x = candidates[0]

        else:

            column_x = numeric_columns[0]

            column_y = None

    # Automatically select Y

    if column_y is None:

        candidates = [
            column
            for column in preferred_columns
            if column != column_x
        ]

        if not candidates:

            candidates = [
                column
                for column in numeric_columns
                if column != column_x
            ]

        if candidates:

            column_y = candidates[0]

    results["column_x"] = column_x
    results["column_y"] = column_y

    # Prepare each graph independently

    def add_graph(graph_id, graph_name, generator, *args):

        try:

            graph_result = generator(*args)

            figure = graph_result["figure"]

            figure_json = json.loads(
                pio.to_json(
                    figure,
                    validate=True,
                    pretty=False
                )
            )

            # Preserve mathematical metadata returned
            # by the original scientific graph engine.

            mathematical_metadata = {
                key: value
                for key, value in graph_result.items()
                if key != "figure"
            }

            results["graphs"].append({

                "id": graph_id,

                "name": graph_name,

                "status": "Completed",

                "figure": figure_json,

                "column": graph_result.get("column"),

                "column_x": graph_result.get("column_x"),

                "column_y": graph_result.get("column_y"),

                "valid_measurements": graph_result.get(
                    "valid_measurements"
                ),

                "excluded_measurements": graph_result.get(
                    "excluded_measurements"
                ),

                "warnings": graph_result.get(
                    "warnings", []
                ),

                "scientific_limitation": graph_result.get(
                    "scientific_limitation"
                ),

                "mathematical_metadata": mathematical_metadata,

                "error": None

            })

        except ValueError as error:

            results["graphs"].append({

                "id": graph_id,

                "name": graph_name,

                "status": "Unavailable",

                "figure": None,

                "mathematical_metadata": {},

                "error": str(error)

            })

    # Histogram

    add_graph(
        "histogram",
        "Histogram",
        generate_histogram,
        dataset,
        column_x,
        histogram_bins
    )

    # Box plot

    add_graph(
        "box_plot",
        "Box Plot",
        generate_box_plot,
        dataset,
        column_x
    )

    # Graphs requiring two distinct variables

    if column_y is not None and column_x != column_y:

        add_graph(
            "scatter_plot",
            "Scatter Plot",
            generate_scatter_plot,
            dataset,
            column_x,
            column_y
        )

        add_graph(
            "line_graph",
            "Line Graph",
            generate_line_graph,
            dataset,
            column_x,
            column_y
        )

    else:

        results["warnings"].append(
            "Scatter plots and line graphs require "
            "two distinct numerical variables."
        )

    # Correlation heatmap

    if 2 <= len(numeric_columns) <= MAX_GRAPH_COLUMNS:

        add_graph(
            "correlation_heatmap",
            "Correlation Heatmap",
            generate_correlation_heatmap,
            dataset[numeric_columns]
        )

    elif len(numeric_columns) > MAX_GRAPH_COLUMNS:

        results["warnings"].append(
            "Automatic correlation heatmaps support "
            "up to 20 numerical variables."
        )

    else:

        results["warnings"].append(
            "A correlation heatmap requires "
            "at least two numerical variables."
        )

    return results