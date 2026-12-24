
import math
from fractions import Fraction

import pandas as pd


def extract_calculation_measurements(dataset, column):
    """
    Extract original numerical measurements and identify
    exclusions for transparent scientific calculations.

    The original dataset is not modified.
    """

    if column not in dataset.columns:
        raise ValueError(
            "The selected scientific variable does not exist."
        )

    if not dataset.columns.is_unique:
        raise ValueError(
            "Dataset column names must be unique."
        )

    series = dataset[column]

    if not (
        pd.api.types.is_integer_dtype(series.dtype)
        or pd.api.types.is_float_dtype(series.dtype)
    ):
        raise ValueError(
            "Mathematical calculations require a numerical variable."
        )

    valid_measurements = []
    excluded_measurements = []

    missing_count = 0
    infinite_count = 0

    for row_number, value in enumerate(series, start=1):

        if pd.isna(value):

            missing_count += 1

            excluded_measurements.append({
                "row_number": row_number,
                "value": None,
                "reason": "Missing measurement"
            })

            continue

        if not math.isfinite(value):

            infinite_count += 1

            excluded_measurements.append({
                "row_number": row_number,
                "value": str(value),
                "reason": "Infinite measurement"
            })

            continue

        if hasattr(value, "item"):
            value = value.item()

        valid_measurements.append({
            "row_number": row_number,
            "value": value
        })

    return {
        "column": column,
        "total_measurements": len(series),
        "valid_count": len(valid_measurements),
        "excluded_count": len(excluded_measurements),
        "missing_count": missing_count,
        "infinite_count": infinite_count,
        "valid_measurements": valid_measurements,
        "excluded_measurements": excluded_measurements
    }
def build_mean_calculation(dataset, column):
    """
    Generate a transparent arithmetic mean calculation
    using valid scientific measurements.
    """

    extraction = extract_calculation_measurements(dataset, column)

    measurements = extraction["valid_measurements"]
    values = [measurement["value"] for measurement in measurements]
    count = len(values)

    result = {
        **extraction,
        "calculation": "Arithmetic Mean",
        "formula": "Mean = Sum of valid measurements / n",
        "sum_of_measurements": None,
        "mean": None,
        "status": "Unavailable",
        "warnings": []
    }

    if count == 0:
        result["warnings"].append(
            "No valid numerical measurements are available."
        )
        return result

    try:
        if all(isinstance(value, int) for value in values):
            total = sum(values)
        else:
            total = math.fsum(values)

        if all(isinstance(value, int) for value in values):

            exact_mean = Fraction(total, count)

            if exact_mean.denominator == 1:
                mean = exact_mean.numerator
            else:
                mean = float(exact_mean)

            result["exact_mean"] = str(exact_mean)

            if Fraction(mean) != exact_mean:
                result["warnings"].append(
                    "The displayed mean is approximate. "
                    "The exact arithmetic mean is "
                    f"{exact_mean}."
                )

        else:
            mean = total / count

        if not math.isfinite(mean):
            result["warnings"].append(
                "The mean exceeds supported numerical limits."
            )
            return result

    except (OverflowError, ValueError):
        result["warnings"].append(
            "The calculation breakdown exceeds supported numerical limits."
        )
        return result

    result["sum_of_measurements"] = total
    result["mean"] = mean
    result["status"] = "Completed"

    if extraction["excluded_count"] > 0:
        result["warnings"].append(
            f'{extraction["excluded_count"]} invalid '
            "measurements were excluded from the calculation."
        )

    return result

def build_median_calculation(dataset, column):
    """
    Generate a transparent median calculation
    using valid scientific measurements.
    """

    extraction = extract_calculation_measurements(
        dataset, column
    )

    sorted_measurements = sorted(
        extraction["valid_measurements"],
        key=lambda measurement: measurement["value"]
    )

    values = [
        measurement["value"]
        for measurement in sorted_measurements
    ]

    count = len(values)

    result = {
        **extraction,
        "calculation": "Median",
        "formula": None,
        "sorted_measurements": sorted_measurements,
        "middle_positions": [],
        "middle_values": [],
        "median": None,
        "status": "Unavailable",
        "warnings": []
    }

    if count == 0:
        result["warnings"].append(
            "No valid numerical measurements are available."
        )
        return result

    middle = count // 2

    try:
        if count % 2 == 1:
            result["formula"] = (
                "Median = Middle value of sorted measurements"
            )

            result["middle_positions"] = [middle + 1]
            result["middle_values"] = [values[middle]]

            median = values[middle]

        else:
            lower = values[middle - 1]
            upper = values[middle]

            result["formula"] = (
                "Median = (Lower middle value + "
                "Upper middle value) / 2"
            )

            result["middle_positions"] = [
                middle,
                middle + 1
            ]

            result["middle_values"] = [lower, upper]

            if isinstance(lower, int) and isinstance(upper, int):

                exact_median = Fraction(lower + upper, 2)

                if exact_median.denominator == 1:
                    median = exact_median.numerator
                else:
                    median = float(exact_median)

                result["exact_median"] = str(exact_median)

                if Fraction(median) != exact_median:
                    result["warnings"].append(
                        "The displayed median is approximate. "
                        "The exact median is "
                        f"{exact_median}."
                    )
            else:
                total = lower + upper

                if math.isfinite(total):
                    median = total / 2
                else:
                    median = lower / 2 + upper / 2

        if not math.isfinite(median):
            result["warnings"].append(
                "The median exceeds supported numerical limits."
            )
            return result

    except (OverflowError, ValueError):
        result["warnings"].append(
            "The median calculation exceeds supported "
            "numerical limits."
        )
        return result

    result["median"] = median
    result["status"] = "Completed"

    if extraction["excluded_count"] > 0:
        result["warnings"].append(
            f'{extraction["excluded_count"]} invalid '
            "measurements were excluded from the calculation."
        )

    return result
def build_variance_calculation(dataset, column):
    """
    Generate transparent sample variance and standard
    deviation calculations using valid measurements.

    Preserve integer precision when calculating
    deviations from the arithmetic mean.
    """

    extraction = extract_calculation_measurements(
        dataset, column
    )

    measurements = extraction["valid_measurements"]
    count = len(measurements)

    result = {
        **extraction,
        "calculation": "Sample Variance and Standard Deviation",
        "variance_formula": "s² = Sum of (x - mean)² / (n - 1)",
        "standard_deviation_formula": "s = Square root of s²",
        "mean": None,
        "exact_mean": None,
        "precision_method": None,
        "deviation_rows": [],
        "sum_squared_deviations": None,
        "degrees_of_freedom": None,
        "variance": None,
        "standard_deviation": None,
        "status": "Unavailable",
        "warnings": []
    }

    if extraction["excluded_count"] > 0:

        result["warnings"].append(
            f'{extraction["excluded_count"]} invalid '
            "measurements were excluded from the calculation."
        )

    if count < 2:

        result["warnings"].append(
            "At least two valid measurements are required "
            "to calculate sample variance."
        )

        return result

    values = [
        measurement["value"]
        for measurement in measurements
    ]

    integer_measurements = all(
        isinstance(value, int)
        for value in values
    )

    deviation_rows = []

    try:

        if integer_measurements:

            # Calculate the arithmetic mean exactly.

            exact_mean = Fraction(
                sum(values),
                count
            )

            mean = float(exact_mean)

            result["exact_mean"] = str(exact_mean)

            result["precision_method"] = (
                "Exact rational arithmetic for integer measurements"
            )

            if Fraction(mean) != exact_mean:

                result["warnings"].append(
                    "The displayed arithmetic mean is approximate. "
                    "Deviations and variance are calculated using "
                    "the exact arithmetic mean."
                )

            exact_sum_squared = Fraction(0)

            for measurement in measurements:

                value = measurement["value"]

                exact_deviation = (
                    Fraction(value) - exact_mean
                )

                exact_squared = exact_deviation ** 2

                exact_sum_squared += exact_squared

                deviation_rows.append({
                    "row_number": measurement["row_number"],
                    "value": value,
                    "deviation": float(exact_deviation),
                    "squared_deviation": float(exact_squared)
                })

            degrees_of_freedom = count - 1

            sum_squared = float(exact_sum_squared)

            variance = float(
                exact_sum_squared / degrees_of_freedom
            )

        else:

            # Floating-point scientific measurements.

            mean_result = build_mean_calculation(
                dataset, column
            )

            if mean_result["status"] != "Completed":

                result["warnings"].append(
                    "A valid arithmetic mean could not "
                    "be calculated."
                )

                return result

            mean = mean_result["mean"]

            result["precision_method"] = (
                "Floating-point arithmetic with compensated summation"
            )

            for measurement in measurements:

                value = measurement["value"]

                deviation = value - mean

                squared_deviation = deviation ** 2

                if not math.isfinite(squared_deviation):

                    raise OverflowError(
                        "Squared deviation exceeds numerical limits."
                    )

                deviation_rows.append({
                    "row_number": measurement["row_number"],
                    "value": value,
                    "deviation": deviation,
                    "squared_deviation": squared_deviation
                })

            sum_squared = math.fsum(
                row["squared_deviation"]
                for row in deviation_rows
            )

            degrees_of_freedom = count - 1

            variance = (
                sum_squared / degrees_of_freedom
            )

        standard_deviation = math.sqrt(variance)

        if not all(
            math.isfinite(value)
            for value in [
                mean,
                sum_squared,
                variance,
                standard_deviation
            ]
        ):

            raise OverflowError(
                "Calculation exceeds numerical limits."
            )

    except (OverflowError, ValueError):

        result["warnings"].append(
            "The calculation breakdown exceeds "
            "supported numerical limits."
        )

        return result

    result["mean"] = mean

    result["deviation_rows"] = deviation_rows

    result["sum_squared_deviations"] = sum_squared

    result["degrees_of_freedom"] = degrees_of_freedom

    result["variance"] = variance

    result["standard_deviation"] = standard_deviation

    result["status"] = "Completed"

    return result
def build_range_calculation(dataset, column):
    """
    Generate transparent minimum, maximum and range
    calculations using valid scientific measurements.
    """

    extraction = extract_calculation_measurements(
        dataset, column
    )

    measurements = extraction["valid_measurements"]
    count = len(measurements)

    result = {
        **extraction,
        "calculation": "Minimum, Maximum and Range",
        "formula": "Range = Maximum - Minimum",
        "minimum": None,
        "maximum": None,
        "minimum_rows": [],
        "maximum_rows": [],
        "range": None,
        "status": "Unavailable",
        "warnings": []
    }

    if extraction["excluded_count"] > 0:
        result["warnings"].append(
            f'{extraction["excluded_count"]} invalid '
            "measurements were excluded from the calculation."
        )

    if count == 0:
        result["warnings"].append(
            "No valid numerical measurements are available."
        )
        return result

    values = [
        measurement["value"]
        for measurement in measurements
    ]

    minimum = min(values)
    maximum = max(values)

    result["minimum"] = minimum
    result["maximum"] = maximum

    result["minimum_rows"] = [
        measurement["row_number"]
        for measurement in measurements
        if measurement["value"] == minimum
    ]

    result["maximum_rows"] = [
        measurement["row_number"]
        for measurement in measurements
        if measurement["value"] == maximum
    ]

    try:
        measurement_range = maximum - minimum

        if not math.isfinite(measurement_range):
            raise OverflowError(
                "Range exceeds numerical limits."
            )

    except (OverflowError, ValueError):
        result["warnings"].append(
            "The range exceeds supported numerical limits."
        )
        return result

    result["range"] = measurement_range
    result["status"] = "Completed"

    return result

def build_quartile_calculation(dataset, column):
    """
    Generate transparent quartile and interquartile
    range calculations using linear interpolation.
    """

    extraction = extract_calculation_measurements(
        dataset, column
    )

    sorted_measurements = sorted(
        extraction["valid_measurements"],
        key=lambda measurement: measurement["value"]
    )

    values = [
        measurement["value"]
        for measurement in sorted_measurements
    ]

    count = len(values)

    result = {
        **extraction,
        "calculation": "Quartiles and Interquartile Range",
        "method": "Linear interpolation",
        "position_formula": "h = (n - 1) × p",
        "interpolation_formula": "Q = lower + fraction × (upper - lower)",
        "iqr_formula": "IQR = Q3 - Q1",
        "sorted_measurements": sorted_measurements,
        "quartile_steps": {},
        "q1": None,
        "q2": None,
        "q3": None,
        "interquartile_range": None,
        "status": "Unavailable",
        "warnings": []
    }

    if extraction["excluded_count"] > 0:
        result["warnings"].append(
            f'{extraction["excluded_count"]} invalid '
            "measurements were excluded from the calculation."
        )

    if count == 0:
        result["warnings"].append(
            "No valid numerical measurements are available."
        )
        return result

    def calculate_quantile(probability):

        position = (count - 1) * probability

        lower_index = math.floor(position)
        upper_index = math.ceil(position)

        fraction = position - lower_index

        lower_value = values[lower_index]
        upper_value = values[upper_index]

        if isinstance(lower_value, int) and isinstance(upper_value, int):

            quantile = (
                    Fraction(lower_value)
                    + Fraction(fraction) * (upper_value - lower_value)
            )

        elif lower_index == upper_index:
            quantile = lower_value
        else:
            difference = upper_value - lower_value

            if math.isfinite(difference):
                quantile = (
                    lower_value + fraction * difference
                )
            else:
                quantile = (
                    (1 - fraction) * lower_value
                    + fraction * upper_value
                )

        if not math.isfinite(quantile):
            raise OverflowError(
                "Quartile exceeds numerical limits."
            )

        return {
            "probability": probability,
            "position": position,
            "lower_position": lower_index + 1,
            "upper_position": upper_index + 1,
            "lower_row_number": sorted_measurements[
                lower_index
            ]["row_number"],
            "upper_row_number": sorted_measurements[
                upper_index
            ]["row_number"],
            "lower_value": lower_value,
            "upper_value": upper_value,
            "fraction": fraction,
            "value": quantile
        }

    try:
        q1_steps = calculate_quantile(0.25)
        q2_steps = calculate_quantile(0.50)
        q3_steps = calculate_quantile(0.75)

        q1 = q1_steps["value"]
        q2 = q2_steps["value"]
        q3 = q3_steps["value"]

        iqr = q3 - q1

        def serializable_quantile(value):

            if isinstance(value, Fraction):

                if value.denominator == 1:
                    return value.numerator

                return float(value)

            return value

        for steps in [q1_steps, q2_steps, q3_steps]:

            exact_value = steps["value"]

            displayed_value = serializable_quantile(exact_value)

            if isinstance(exact_value, Fraction):

                steps["exact_value"] = str(exact_value)

                if Fraction(displayed_value) != exact_value:
                    result["warnings"].append(
                        "A displayed quartile is approximate. "
                        "The interquartile range uses exact "
                        "quartile values."
                    )

            steps["value"] = displayed_value

        q1 = serializable_quantile(q1)
        q2 = serializable_quantile(q2)
        q3 = serializable_quantile(q3)
        iqr = serializable_quantile(iqr)

        if not math.isfinite(iqr):
            raise OverflowError(
                "Interquartile range exceeds numerical limits."
            )

    except (OverflowError, ValueError):
        result["warnings"].append(
            "The quartile calculation exceeds "
            "supported numerical limits."
        )
        return result

    result["quartile_steps"] = {
        "q1": q1_steps,
        "q2": q2_steps,
        "q3": q3_steps
    }

    result["q1"] = q1
    result["q2"] = q2
    result["q3"] = q3
    result["interquartile_range"] = iqr
    result["status"] = "Completed"

    if count < 4:
        result["warnings"].append(
            "Quartiles calculated from fewer than four "
            "measurements should be interpreted cautiously."
        )

    return result

def build_standard_error_calculation(dataset, column):
    """
    Generate a transparent standard error of the mean
    calculation using valid scientific measurements.
    """

    variance_result = build_variance_calculation(
        dataset, column
    )

    count = variance_result["valid_count"]

    result = {
        **variance_result,
        "calculation": "Standard Error of the Mean",
        "formula": "SEM = s / Square root of n",
        "square_root_n": None,
        "standard_error": None,
        "status": "Unavailable",
        "warnings": list(variance_result["warnings"]),
        "assumptions": [
            "Measurements should be independent.",
            "The sample should be representative of "
            "the population of interest.",
            "Standard error measures uncertainty in "
            "the estimated mean, not measurement spread."
        ]
    }

    if count < 2:
        result["warnings"].append(
            "At least two valid measurements are required "
            "to calculate standard error."
        )
        return result

    if variance_result["status"] != "Completed":
        result["warnings"].append(
            "A valid sample standard deviation "
            "could not be calculated."
        )
        return result

    standard_deviation = variance_result[
        "standard_deviation"
    ]

    try:
        square_root_n = math.sqrt(count)

        standard_error = (
            standard_deviation / square_root_n
        )

        if not math.isfinite(standard_error):
            raise OverflowError(
                "Standard error exceeds numerical limits."
            )

    except (OverflowError, ValueError):
        result["warnings"].append(
            "The standard error calculation exceeds "
            "supported numerical limits."
        )
        return result

    result["square_root_n"] = square_root_n
    result["standard_error"] = standard_error
    result["status"] = "Completed"

    return result