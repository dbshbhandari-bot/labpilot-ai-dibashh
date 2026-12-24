
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def generate_histogram(dataset, column, bins=10):
    """
    Generate an interactive scientific histogram
    without modifying the original dataset.
    """

    if column not in dataset.columns:
        raise ValueError(
            "The selected column does not exist."
        )

    if not (
        pd.api.types.is_integer_dtype(dataset[column])
        or pd.api.types.is_float_dtype(dataset[column])
    ):
        raise ValueError(
            "Histogram generation requires numerical data."
        )

    if (
        isinstance(bins, bool)
        or not isinstance(bins, int)
        or not 1 <= bins <= 100
    ):
        raise ValueError(
            "The number of bins must be an integer "
            "between 1 and 100."
        )

    original_values = dataset[column]

    valid_values = original_values.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    valid_count = len(valid_values)

    excluded_count = (
        len(original_values) - valid_count
    )

    if valid_count == 0:
        raise ValueError(
            "No valid numerical measurements are available."
        )

    if pd.api.types.is_integer_dtype(valid_values.dtype):
        if any(
            abs(int(value)) > (2**53 - 1)
            for value in valid_values
        ):
            raise ValueError(
                "Histogram generation is unavailable "
                "because the measurements exceed safe "
                "floating-point integer precision."
            )

    values = valid_values.to_numpy(dtype=float)

    warnings = []

    if excluded_count > 0:
        warnings.append(
            f"{excluded_count} missing or infinite "
            "measurements were excluded."
        )

    minimum = float(np.min(values))
    maximum = float(np.max(values))

    data_range = maximum - minimum

    if not math.isfinite(data_range):
        raise ValueError(
            "Histogram generation is unavailable "
            "due to numerical overflow."
        )

    if minimum == maximum:
        warnings.append(
            "All valid measurements are identical."
        )

        frequencies = [valid_count]
        boundaries = []
        labels = [repr(minimum)]
        actual_bins = 1
        bin_width = None

    else:
        with np.errstate(
            over="ignore",
            invalid="ignore",
            divide="ignore"
        ):
            counts, edges = np.histogram(
                values,
                bins=bins
            )

        if (
            not np.all(np.isfinite(edges))
            or not np.all(np.diff(edges) > 0)
            or int(counts.sum()) != valid_count
        ):
            raise ValueError(
                "Reliable histogram boundaries could "
                "not be calculated."
            )

        frequencies = counts.tolist()
        boundaries = edges.tolist()
        actual_bins = len(frequencies)

        bin_width = data_range / actual_bins

        labels = []

        for index in range(actual_bins):
            lower = repr(boundaries[index])
            upper = repr(boundaries[index + 1])

            closing = (
                "]" if index == actual_bins - 1 else ")"
            )

            labels.append(
                f"[{lower}, {upper}{closing}"
            )

    figure = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=frequencies,
                marker_color="#3978B8",
                hovertemplate=(
                    "Interval: %{x}<br>"
                    "Frequency: %{y}"
                    "<extra></extra>"
                )
            )
        ]
    )
    figure.update_layout(
        title=f"Distribution of {column}",
        xaxis_title=str(column),
        yaxis_title="Frequency",
        template="plotly_white",
        width=800,
        height=450,
        bargap=0.02,
        showlegend=False,
        margin=dict(l=60, r=40, t=60, b=60)
    )

    figure.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=labels
    )

    return {
        "graph_type": "Histogram",
        "column": column,
        "valid_measurements": valid_count,
        "excluded_measurements": excluded_count,
        "requested_bins": bins,
        "actual_bins": actual_bins,
        "minimum": minimum,
        "maximum": maximum,
        "range": data_range,
        "bin_width": bin_width,
        "bin_boundaries": boundaries,
        "bin_labels": labels,
        "frequencies": frequencies,
        "figure": figure,
        "warnings": warnings,
        "scientific_limitation": (
            "Histogram appearance depends on the "
            "number and width of bins. A histogram "
            "alone cannot establish normality or "
            "identify experimental errors."
        )
    }


def generate_box_plot(dataset, column):
    """
    Generate a scientific box plot using the
    existing IQR outlier detection engine.
    """

    from app.services.scientific_data_analysis import (
        detect_iqr_outliers
    )

    if column not in dataset.columns:
        raise ValueError(
            "The selected column does not exist."
        )

    if not (
        pd.api.types.is_integer_dtype(dataset[column])
        or pd.api.types.is_float_dtype(dataset[column])
    ):
        raise ValueError(
            "Box plot generation requires numerical data."
        )

    original_values = dataset[column]

    valid_values = original_values.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    valid_count = len(valid_values)
    excluded_count = len(original_values) - valid_count

    if valid_count < 4:
        raise ValueError(
            "At least four valid measurements are "
            "required for box plot generation."
        )

    if pd.api.types.is_integer_dtype(valid_values.dtype):
        if any(
            abs(int(value)) > (2**53 - 1)
            for value in valid_values
        ):
            raise ValueError(
                "Box plot generation is unavailable "
                "because the measurements exceed safe "
                "floating-point integer precision."
            )

    analysis = detect_iqr_outliers(
        dataset[[column]]
    )

    statistics = analysis["results"][0]
    warnings = list(analysis["warnings"])

    if statistics["q1"] is None:
        raise ValueError(
            "Box plot statistics could not be "
            "calculated reliably."
        )

    values = valid_values.to_numpy(dtype=float)

    minimum = float(np.min(values))
    maximum = float(np.max(values))

    q1 = float(statistics["q1"])
    q3 = float(statistics["q3"])
    iqr = float(statistics["iqr"])

    lower_bound = float(
        statistics["lower_bound"]
    )

    upper_bound = float(
        statistics["upper_bound"]
    )

    with np.errstate(
        over="ignore",
        invalid="ignore"
    ):
        median = float(np.median(values))

    if not all(
        math.isfinite(value)
        for value in [
            minimum,
            maximum,
            q1,
            q3,
            iqr,
            median,
            lower_bound,
            upper_bound
        ]
    ):
        raise ValueError(
            "Box plot generation is unavailable "
            "due to numerical limitations."
        )

    if statistics["status"] != "Completed":
        raise ValueError(
            "Box plot generation is unavailable "
            "because reliable IQR outlier "
            "classification could not be completed."
        )

    within_boundaries = values[
        (values >= lower_bound)
        & (values <= upper_bound)
    ]

    if len(within_boundaries) == 0:
        raise ValueError(
            "Reliable box plot whiskers "
            "could not be calculated."
        )

    lower_whisker = float(
        np.min(within_boundaries)
    )

    upper_whisker = float(
        np.max(within_boundaries)
    )

    outliers = statistics["outliers"]

    figure = go.Figure()

    figure.add_trace(
        go.Box(
            name=str(column),
            x=[str(column)],
            q1=[q1],
            median=[median],
            q3=[q3],
            lowerfence=[lower_whisker],
            upperfence=[upper_whisker],
            boxpoints=False,
            marker_color="#3978B8",
            showlegend=False
        )
    )

    if outliers:
        figure.add_trace(
            go.Scatter(
                x=[str(column)] * len(outliers),
                y=[
                    float(item["value"])
                    for item in outliers
                ],
                mode="markers",
                name="Potential outliers",
                marker=dict(
                    color="#DC2626",
                    size=9
                ),
                customdata=[
                    item["row_number"]
                    for item in outliers
                ],
                hovertemplate=(
                    "Data row: %{customdata}<br>"
                    "Measurement: %{y}"
                    "<extra>Potential outlier</extra>"
                )
            )
        )

    figure.update_layout(
        title=f"Box Plot of {column}",
        yaxis_title=str(column),
        template="plotly_white",
        width=800,
        height=450,
        margin=dict(
            l=60,
            r=40,
            t=60,
            b=60
        )
    )

    return {
        "graph_type": "Box Plot",
        "column": column,
        "valid_measurements": valid_count,
        "excluded_measurements": excluded_count,
        "minimum": minimum,
        "maximum": maximum,
        "q1": q1,
        "median": median,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "lower_whisker": lower_whisker,
        "upper_whisker": upper_whisker,
        "outlier_count": statistics["outlier_count"],
        "outliers": outliers,
        "figure": figure,
        "warnings": warnings,
        "scientific_limitation": (
            "Box plots summarise distributions but "
            "do not establish normality. Statistical "
            "outliers are not necessarily experimental "
            "errors and require scientific interpretation."
        )
    }

def generate_scatter_plot(dataset, column_x, column_y):
    """
    Generate an interactive scientific scatter plot
    while preserving paired measurements and
    original data row numbers.
    """

    from app.services.scientific_data_analysis import (
        calculate_correlation_analysis
    )

    if (
        column_x not in dataset.columns
        or column_y not in dataset.columns
    ):
        raise ValueError(
            "One or both selected columns do not exist."
        )

    if column_x == column_y:
        raise ValueError(
            "Select two different numerical columns."
        )

    for column in [column_x, column_y]:

        if not (
            pd.api.types.is_integer_dtype(dataset[column])
            or pd.api.types.is_float_dtype(dataset[column])
        ):
            raise ValueError(
                "Scatter plot generation requires "
                "two numerical columns."
            )

    selected_data = dataset[
        [column_x, column_y]
    ].copy()

    cleaned_data = selected_data.replace(
        [np.inf, -np.inf], np.nan
    )

    valid_mask = cleaned_data.notna().all(axis=1)

    paired_data = cleaned_data.loc[valid_mask]

    row_numbers = (
        np.flatnonzero(
            valid_mask.to_numpy(dtype=bool)
        ) + 1
    ).tolist()

    valid_count = len(paired_data)

    excluded_count = (
        len(dataset) - valid_count
    )

    if valid_count < 2:
        raise ValueError(
            "At least two valid paired measurements "
            "are required for scatter plot generation."
        )

    for column in [column_x, column_y]:

        if pd.api.types.is_integer_dtype(
            paired_data[column].dtype
        ):
            if any(
                abs(int(value)) > (2**53 - 1)
                for value in paired_data[column]
            ):
                raise ValueError(
                    "Scatter plot generation is unavailable "
                    "because the measurements exceed safe "
                    "floating-point integer precision."
                )

    x_values = paired_data[
        column_x
    ].to_numpy(dtype=float)

    y_values = paired_data[
        column_y
    ].to_numpy(dtype=float)

    for values in [x_values, y_values]:

        minimum = float(np.min(values))
        maximum = float(np.max(values))

        if not math.isfinite(maximum - minimum):
            raise ValueError(
                "Scatter plot generation is unavailable "
                "due to numerical overflow."
            )

    correlation_analysis = (
        calculate_correlation_analysis(
            selected_data
        )
    )

    correlation_result = (
        correlation_analysis["correlations"][0]
    )

    warnings = list(
        correlation_analysis["warnings"]
    )

    if excluded_count > 0:
        warnings.append(
            f"{excluded_count} rows were excluded "
            "because one or both measurements "
            "were missing or infinite."
        )

    figure = go.Figure(
        data=[
            go.Scatter(
                x=x_values.tolist(),
                y=y_values.tolist(),
                mode="markers",
                marker=dict(
                    color="#3978B8",
                    size=8,
                    opacity=0.8
                ),
                customdata=row_numbers,
                hovertemplate=(
                    "Data row: %{customdata}<br>"
                    "X: %{x}<br>"
                    "Y: %{y}"
                    "<extra></extra>"
                )
            )
        ]
    )

    figure.update_layout(
        title=f"{column_y} vs {column_x}",
        xaxis_title=str(column_x),
        yaxis_title=str(column_y),
        template="plotly_white",
        width=800,
        height=450,
        showlegend=False,
        margin=dict(
            l=60,
            r=40,
            t=60,
            b=60
        )
    )

    return {
        "graph_type": "Scatter Plot",
        "column_x": column_x,
        "column_y": column_y,
        "valid_measurements": valid_count,
        "excluded_measurements": excluded_count,
        "x_values": x_values.tolist(),
        "y_values": y_values.tolist(),
        "row_numbers": row_numbers,
        "correlation": correlation_result["correlation"],
        "direction": correlation_result["direction"],
        "strength": correlation_result["strength"],
        "figure": figure,
        "warnings": warnings,
        "scientific_limitation": (
            "Scatter plots display associations "
            "between paired measurements. "
            "Correlation does not establish causation. "
            "Pearson correlation may not capture "
            "nonlinear relationships."
        )
    }

def generate_line_graph(dataset, column_x, column_y):
    """
    Generate a scientific line graph using ordered
    numerical measurements while preserving data
    integrity and original row positions.
    """

    if (
        column_x not in dataset.columns
        or column_y not in dataset.columns
    ):
        raise ValueError(
            "One or both selected columns do not exist."
        )

    if column_x == column_y:
        raise ValueError(
            "Select two different numerical columns."
        )

    for column in [column_x, column_y]:

        if not (
            pd.api.types.is_integer_dtype(dataset[column])
            or pd.api.types.is_float_dtype(dataset[column])
        ):
            raise ValueError(
                "Line graph generation requires "
                "two numerical columns."
            )

    selected_data = dataset[
        [column_x, column_y]
    ].copy()

    cleaned_data = selected_data.replace(
        [np.inf, -np.inf], np.nan
    )

    x_valid = cleaned_data[column_x].notna()
    y_valid = cleaned_data[column_y].notna()

    valid_mask = x_valid & y_valid

    valid_count = int(valid_mask.sum())
    excluded_count = len(dataset) - valid_count

    if valid_count < 2:
        raise ValueError(
            "At least two valid paired measurements "
            "are required for line graph generation."
        )

    for column in [column_x, column_y]:

        values = cleaned_data[column].dropna()

        if pd.api.types.is_integer_dtype(values.dtype):

            if any(
                abs(int(value)) > (2**53 - 1)
                for value in values
            ):
                raise ValueError(
                    "Line graph generation is unavailable "
                    "because the measurements exceed safe "
                    "floating-point integer precision."
                )

    working_data = pd.DataFrame({
        "x": cleaned_data[column_x].to_numpy(
            dtype=float,
            na_value=np.nan
        ),
        "y": cleaned_data[column_y].to_numpy(
            dtype=float,
            na_value=np.nan
        ),
        "row_number": np.arange(
            1, len(dataset) + 1
        )
    })

    warnings = []

    missing_x_count = int((~x_valid).sum())

    missing_y_count = int(
        (x_valid & ~y_valid).sum()
    )

    working_data = working_data.dropna(
        subset=["x"]
    )

    original_order = (
        working_data["row_number"].tolist()
    )

    working_data = working_data.sort_values(
        by="x",
        kind="stable"
    )

    sorted_order = (
        working_data["row_number"].tolist()
    )

    reordered = original_order != sorted_order

    if reordered:
        warnings.append(
            "Measurements were sorted by the "
            "selected X variable for visualisation."
        )

    duplicate_x_count = int(
        working_data["x"].duplicated().sum()
    )

    if duplicate_x_count > 0:
        warnings.append(
            f"{duplicate_x_count} repeated X values "
            "were detected. These may represent "
            "replicate measurements. Review their "
            "scientific meaning before interpreting "
            "the connected line."
        )

    if missing_x_count > 0:
        warnings.append(
            f"{missing_x_count} rows were excluded "
            "because their X measurements were "
            "missing or infinite. Their positions "
            "on the X axis cannot be determined."
        )

    if missing_y_count > 0:
        warnings.append(
            f"{missing_y_count} missing or infinite "
            "Y measurements are represented as gaps "
            "in the line graph."
        )

    x_values = working_data["x"].tolist()

    y_values = [
        None if pd.isna(value) else float(value)
        for value in working_data["y"]
    ]

    row_numbers = working_data[
        "row_number"
    ].tolist()

    for values in [
        x_values,
        [value for value in y_values
         if value is not None]
    ]:

        minimum = min(values)
        maximum = max(values)

        if not math.isfinite(maximum - minimum):
            raise ValueError(
                "Line graph generation is unavailable "
                "due to numerical overflow."
            )

    if len(set(x_values)) < 2:
        raise ValueError(
            "At least two distinct X values "
            "are required for line graph generation."
        )

    figure = go.Figure(
        data=[
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines+markers",
                connectgaps=False,
                line=dict(
                    color="#3978B8",
                    width=2,
                    shape="linear"
                ),
                marker=dict(
                    color="#3978B8",
                    size=7
                ),
                customdata=row_numbers,
                hovertemplate=(
                    "Data row: %{customdata}<br>"
                    "X: %{x}<br>"
                    "Y: %{y}"
                    "<extra></extra>"
                )
            )
        ]
    )

    figure.update_layout(
        title=f"{column_y} vs {column_x}",
        xaxis_title=str(column_x),
        yaxis_title=str(column_y),
        template="plotly_white",
        width=800,
        height=450,
        showlegend=False,
        margin=dict(
            l=60,
            r=40,
            t=60,
            b=60
        )
    )

    return {
        "graph_type": "Line Graph",
        "column_x": column_x,
        "column_y": column_y,
        "valid_measurements": valid_count,
        "excluded_measurements": excluded_count,
        "missing_x_count": missing_x_count,
        "missing_y_count": missing_y_count,
        "duplicate_x_count": duplicate_x_count,
        "reordered": reordered,
        "x_values": x_values,
        "y_values": y_values,
        "row_numbers": row_numbers,
        "figure": figure,
        "warnings": warnings,
        "scientific_limitation": (
            "Connected lines represent visual "
            "connections between recorded measurements, "
            "not verified behaviour between observations. "
            "Missing X measurements may conceal gaps. "
            "Repeated X values require scientific "
            "interpretation. Line graphs alone cannot "
            "establish causation or predict future results."
        )
    }

def generate_correlation_heatmap(dataset):
    """
    Generate an interactive Pearson correlation
    heatmap using the existing scientific
    correlation analysis engine.
    """

    from app.services.scientific_data_analysis import (
        calculate_correlation_analysis
    )

    if not dataset.columns.is_unique:
        raise ValueError(
            "Dataset column names must be unique."
        )

    numeric_columns = [
        column for column in dataset.columns
        if (
            pd.api.types.is_integer_dtype(dataset[column])
            or pd.api.types.is_float_dtype(dataset[column])
        )
    ]

    column_count = len(numeric_columns)

    if column_count < 2:
        raise ValueError(
            "At least two numerical columns are "
            "required for correlation heatmap generation."
        )

    if column_count > 30:
        raise ValueError(
            "Correlation heatmap generation supports "
            "a maximum of 30 numerical columns."
        )

    labels = [
        str(column) for column in numeric_columns
    ]

    if len(set(labels)) != column_count:
        raise ValueError(
            "Numerical column display names must be unique."
        )

    analysis = calculate_correlation_analysis(
        dataset[numeric_columns]
    )

    warnings = list(analysis["warnings"])

    correlation_matrix = [
        [None for _ in range(column_count)]
        for _ in range(column_count)
    ]

    paired_measurement_matrix = [
        [0 for _ in range(column_count)]
        for _ in range(column_count)
    ]

    column_positions = {
        column: index
        for index, column in enumerate(numeric_columns)
    }

    # Calculate diagonal values.

    for index, column in enumerate(numeric_columns):

        valid_values = dataset[column].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        valid_count = len(valid_values)

        paired_measurement_matrix[index][index] = (
            valid_count
        )

        if (
            valid_count >= 3
            and valid_values.nunique() > 1
        ):
            correlation_matrix[index][index] = 1.0

        else:
            warnings.append(
                f"{column}: Self-correlation is "
                "unavailable because the variable "
                "is constant or has insufficient "
                "valid measurements."
            )

    available_pairs = 0
    unavailable_pairs = 0

    # Populate both sides of the symmetric matrix.

    for result in analysis["correlations"]:

        row = column_positions[
            result["variable_x"]
        ]

        column = column_positions[
            result["variable_y"]
        ]

        coefficient = result["correlation"]

        paired_count = result[
            "paired_measurements"
        ]

        correlation_matrix[row][column] = coefficient
        correlation_matrix[column][row] = coefficient

        paired_measurement_matrix[row][column] = (
            paired_count
        )

        paired_measurement_matrix[column][row] = (
            paired_count
        )

        if coefficient is None:
            unavailable_pairs += 1
        else:
            available_pairs += 1

    total_pairs = (
        column_count * (column_count - 1) // 2
    )

    if available_pairs == 0:
        warnings.append(
            "No valid correlations between different "
            "variables could be calculated."
        )

    # Create human-readable cell labels.

    display_matrix = [
        [
            "N/A" if value is None
            else f"{value:.2f}"
            for value in row
        ]
        for row in correlation_matrix
    ]

    figure = go.Figure(
        data=[
            go.Heatmap(
                z=correlation_matrix,
                x=labels,
                y=labels,
                zmin=-1,
                zmax=1,
                zmid=0,
                colorscale=[
                    [0.0, "#DC2626"],
                    [0.5, "#F7F7F7"],
                    [1.0, "#2778B4"]
                ],
                text=display_matrix,
                texttemplate="%{text}",
                customdata=paired_measurement_matrix,
                hoverongaps=False,
                hovertemplate=(
                    "Variable X: %{x}<br>"
                    "Variable Y: %{y}<br>"
                    "Pearson correlation: %{z:.6f}<br>"
                    "Paired measurements: %{customdata}"
                    "<extra></extra>"
                ),
                colorbar=dict(
                    title="Pearson r",
                    tickvals=[-1, -0.5, 0, 0.5, 1]
                ),
                xgap=2,
                ygap=2
            )
        ]
    )

    # Explicitly label unavailable correlations.

    for row in range(column_count):

        for column in range(column_count):

            if correlation_matrix[row][column] is None:

                figure.add_annotation(
                    x=labels[column],
                    y=labels[row],
                    text="N/A",
                    showarrow=False,
                    font=dict(
                        color="#6B7280",
                        size=10
                    )
                )

    graph_size = max(
        450,
        min(1000, column_count * 45 + 180)
    )

    figure.update_layout(
        title=dict(
            text="Scientific Pearson Correlation Heatmap",
            x=0.5,
            y=0.97,
            xanchor="center",
            yanchor="top",
            font=dict(size=18)
        ),
        template="plotly_white",
        width=graph_size + 150,
        height=graph_size + 80,
        plot_bgcolor="#E5E7EB",
        margin=dict(
            l=130,
            r=80,
            t=170,
            b=60
        )
    )


    figure.update_xaxes(
        side="top",
        tickangle=-45,
        type="category"
    )

    figure.update_yaxes(
        autorange="reversed",
        type="category"
    )

    return {
        "graph_type": "Correlation Heatmap",
        "method": "Pearson",
        "numeric_columns": numeric_columns,
        "column_count": column_count,
        "total_pairs": total_pairs,
        "available_pairs": available_pairs,
        "unavailable_pairs": unavailable_pairs,
        "correlation_matrix": correlation_matrix,
        "paired_measurement_matrix": (
            paired_measurement_matrix
        ),
        "display_matrix": display_matrix,
        "figure": figure,
        "warnings": warnings,
        "scientific_limitation": (
            "Correlation does not establish causation. "
            "Pearson correlation measures linear "
            "relationships and may not capture nonlinear "
            "associations. Different variable pairs may "
            "use different numbers of valid observations. "
            "Missing measurements may introduce bias. "
            "Unavailable correlations must not be "
            "interpreted as zero correlation."
        )
    }
