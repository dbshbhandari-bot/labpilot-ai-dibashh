import math

import numpy as np
import pandas as pd

from app.services.scientific_data_analysis import (
    calculate_correlation_analysis
)


def build_pearson_calculation(dataset, column_x, column_y):
    """
    Generate a transparent Pearson correlation calculation.

    Preserve original measurements, identify excluded pairs,
    explain numerical transformations and provide intermediate
    mathematical calculations.

    The original dataset is not modified.
    """

    # Validate selected scientific variables

    if not dataset.columns.is_unique:

        raise ValueError(
            "Dataset column names must be unique."
        )

    if column_x not in dataset.columns:

        raise ValueError(
            "The selected X variable does not exist."
        )

    if column_y not in dataset.columns:

        raise ValueError(
            "The selected Y variable does not exist."
        )

    if column_x == column_y:

        raise ValueError(
            "Pearson correlation requires two distinct variables."
        )

    for column in [column_x, column_y]:

        dtype = dataset[column].dtype

        if not (
            pd.api.types.is_integer_dtype(dtype)
            or pd.api.types.is_float_dtype(dtype)
        ):

            raise ValueError(
                f"{column} must contain numerical measurements."
            )

    # Prepare calculation result

    result = {

        "calculation": "Pearson Correlation",

        "variable_x": column_x,
        "variable_y": column_y,

        "formula": (
            "r = Sum(dx * dy) / "
            "Square root of (Sum(dx^2) * Sum(dy^2))"
        ),

        "total_measurements": len(dataset),

        "valid_count": 0,
        "excluded_count": 0,

        "valid_measurements": [],
        "excluded_measurements": [],

        "reference_x": None,
        "reference_y": None,

        "scale_x": None,
        "scale_y": None,

        "mean_x": None,
        "mean_y": None,

        "transformed_mean_x": None,
        "transformed_mean_y": None,

        "deviation_rows": [],

        "sum_cross_products": None,
        "sum_squared_x": None,
        "sum_squared_y": None,

        "denominator": None,

        "calculated_correlation": None,
        "correlation": None,

        "direction": None,
        "strength": None,

        "status": "Unavailable",

        "warnings": [],

        "scientific_limitation": (
            "Pearson correlation measures linear association "
            "and does not establish causation. "
            "Missing measurements, outliers, sample size "
            "and experimental design may influence results."
        )

    }

    # Convert individual measurements into displayable values

    def display_measurement(value):

        if pd.isna(value):

            return None

        if isinstance(value, np.generic):

            value = value.item()

        if isinstance(value, float) and not math.isfinite(value):

            return str(value)

        return value

    # Identify original paired measurements

    for row_number, (raw_x, raw_y) in enumerate(
        zip(dataset[column_x], dataset[column_y]),
        start=1
    ):

        reasons = []

        if pd.isna(raw_x):

            reasons.append("Missing X measurement")

        elif not math.isfinite(raw_x):

            reasons.append("Infinite X measurement")

        if pd.isna(raw_y):

            reasons.append("Missing Y measurement")

        elif not math.isfinite(raw_y):

            reasons.append("Infinite Y measurement")

        measurement = {

            "row_number": row_number,

            "x": display_measurement(raw_x),
            "y": display_measurement(raw_y)

        }

        if reasons:

            measurement["reason"] = "; ".join(reasons)

            result["excluded_measurements"].append(
                measurement
            )

        else:

            result["valid_measurements"].append(
                measurement
            )

    valid = result["valid_measurements"]

    count = len(valid)

    result["valid_count"] = count

    result["excluded_count"] = len(
        result["excluded_measurements"]
    )

    # Obtain the authoritative correlation result

    existing_analysis = calculate_correlation_analysis(
        dataset[[column_x, column_y]]
    )

    existing_result = existing_analysis["correlations"][0]

    result["warnings"].extend(
        existing_analysis["warnings"]
    )

    result["correlation"] = existing_result["correlation"]

    result["direction"] = existing_result["direction"]

    result["strength"] = existing_result["strength"]

    # Check measurement availability

    if count < 3:

        return result

    if existing_result["correlation"] is None:

        return result

    original_x = [
        measurement["x"]
        for measurement in valid
    ]

    original_y = [
        measurement["y"]
        for measurement in valid
    ]

    # Apply the same numerical transformations
    # used by the existing correlation engine.

    def prepare_values(values, dtype):

        if pd.api.types.is_integer_dtype(dtype):

            reference = int(values[0])

            shifted = np.array(
                [
                    int(value) - reference
                    for value in values
                ],
                dtype=float
            )

        else:

            reference = 0

            shifted = np.array(
                values,
                dtype=float
            )

        scale = float(
            np.max(np.abs(shifted))
        )

        if scale == 0 or not math.isfinite(scale):

            raise ValueError(
                "A valid numerical scale could not be calculated."
            )

        transformed = shifted / scale

        return reference, scale, transformed

    try:

        reference_x, scale_x, x = prepare_values(
            original_x,
            dataset[column_x].dtype
        )

        reference_y, scale_y, y = prepare_values(
            original_y,
            dataset[column_y].dtype
        )

        # Calculate means of transformed measurements

        transformed_mean_x = math.fsum(x) / count

        transformed_mean_y = math.fsum(y) / count

        # Reconstruct approximate original means

        mean_x = (
            reference_x
            + transformed_mean_x * scale_x
        )

        mean_y = (
            reference_y
            + transformed_mean_y * scale_y
        )

        # Calculate individual deviations

        deviation_rows = []

        for measurement, x_value, y_value in zip(
            valid,
            x,
            y
        ):

            x_value = float(x_value)

            y_value = float(y_value)

            deviation_x = (
                x_value - transformed_mean_x
            )

            deviation_y = (
                y_value - transformed_mean_y
            )

            cross_product = (
                deviation_x * deviation_y
            )

            squared_x = deviation_x ** 2

            squared_y = deviation_y ** 2

            deviation_rows.append({

                "row_number": measurement["row_number"],

                "original_x": measurement["x"],
                "original_y": measurement["y"],

                "transformed_x": x_value,
                "transformed_y": y_value,

                "deviation_x": deviation_x,
                "deviation_y": deviation_y,

                "cross_product": cross_product,

                "squared_x": squared_x,
                "squared_y": squared_y

            })

        # Calculate mathematical totals

        sum_cross_products = math.fsum(
            row["cross_product"]
            for row in deviation_rows
        )

        sum_squared_x = math.fsum(
            row["squared_x"]
            for row in deviation_rows
        )

        sum_squared_y = math.fsum(
            row["squared_y"]
            for row in deviation_rows
        )

        denominator = (
            math.sqrt(sum_squared_x)
            * math.sqrt(sum_squared_y)
        )

        if denominator == 0:

            result["warnings"].append(
                "The Pearson denominator is zero."
            )

            return result

        coefficient = (
            sum_cross_products / denominator
        )

        if not math.isfinite(coefficient):

            result["warnings"].append(
                "The mathematical correlation exceeds "
                "supported numerical limits."
            )

            return result

        coefficient = max(
            -1.0,
            min(1.0, coefficient)
        )

        if abs(coefficient) < 1e-12:

            coefficient = 0.0

        # Confirm consistency with existing analysis

        if not math.isclose(
            coefficient,
            existing_result["correlation"],
            rel_tol=1e-9,
            abs_tol=1e-12
        ):

            result["warnings"].append(
                "The mathematical breakdown does not agree "
                "with the existing correlation result within "
                "the supported numerical tolerance."
            )

            return result

    except (OverflowError, ValueError, ZeroDivisionError):

        result["warnings"].append(
            "The mathematical breakdown could not be "
            "completed due to numerical limitations."
        )

        return result

    # Store completed mathematical calculations

    result["reference_x"] = reference_x

    result["reference_y"] = reference_y

    result["scale_x"] = scale_x

    result["scale_y"] = scale_y

    result["mean_x"] = (
        mean_x if math.isfinite(mean_x) else None
    )

    result["mean_y"] = (
        mean_y if math.isfinite(mean_y) else None
    )

    result["transformed_mean_x"] = transformed_mean_x

    result["transformed_mean_y"] = transformed_mean_y

    result["deviation_rows"] = deviation_rows

    result["sum_cross_products"] = sum_cross_products

    result["sum_squared_x"] = sum_squared_x

    result["sum_squared_y"] = sum_squared_y

    result["denominator"] = denominator

    result["calculated_correlation"] = coefficient

    result["status"] = "Completed"

    return result