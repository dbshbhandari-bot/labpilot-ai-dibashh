from pathlib import Path
from zipfile import ZipFile, BadZipFile

import numpy as np
import pandas as pd


SUPPORTED_FILE_TYPES = {".csv", ".xlsx"}

MAX_ROWS = 10000
MAX_COLUMNS = 100

MAX_FILE_SIZE = 5 * 1024 * 1024

MAX_EXCEL_ENTRIES = 1000
MAX_EXCEL_UNCOMPRESSED_SIZE = 50 * 1024 * 1024
MAX_EXCEL_ENTRY_SIZE = 20 * 1024 * 1024


def validate_dataset_file_size(file):
    """
    Validate the size of an uploaded scientific dataset
    before allowing the scientific parser to process it.
    """

    try:

        file.seek(0, 2)
        file_size = file.tell()
        file.seek(0)

    except (AttributeError, OSError, ValueError) as error:

        raise ValueError(
            "Unable to inspect the uploaded dataset."
        ) from error

    if file_size == 0:

        raise ValueError(
            "The uploaded dataset is empty."
        )

    if file_size > MAX_FILE_SIZE:

        raise ValueError(
            "The dataset exceeds the maximum file size of 5 MiB."
        )

    return file_size


def validate_excel_archive(file):
    """
    Inspect XLSX archive metadata before allowing
    openpyxl to process the workbook.

    Reject oversized, encrypted and malformed archives.
    """

    try:

        file.seek(0)

        with ZipFile(file, mode="r") as archive:

            entries = archive.infolist()

            if len(entries) > MAX_EXCEL_ENTRIES:

                raise ValueError(
                    "The Excel workbook contains too many "
                    "internal archive entries."
                )

            total_uncompressed_size = 0

            entry_names = set()

            for entry in entries:

                if entry.filename in entry_names:

                    raise ValueError(
                        "The Excel workbook contains duplicate "
                        "internal archive entries."
                    )

                entry_names.add(entry.filename)

                if entry.flag_bits & 0x1:

                    raise ValueError(
                        "Encrypted Excel workbooks are not supported."
                    )

                if entry.file_size > MAX_EXCEL_ENTRY_SIZE:

                    raise ValueError(
                        "An internal Excel workbook component "
                        "exceeds the permitted size."
                    )

                total_uncompressed_size += entry.file_size

                if (
                    total_uncompressed_size
                    > MAX_EXCEL_UNCOMPRESSED_SIZE
                ):

                    raise ValueError(
                        "The Excel workbook exceeds the permitted "
                        "uncompressed size."
                    )

            required_entries = {
                "[Content_Types].xml",
                "xl/workbook.xml"
            }

            if not required_entries.issubset(entry_names):

                raise ValueError(
                    "The uploaded file is not a supported "
                    "XLSX workbook."
                )

    except BadZipFile as error:

        raise ValueError(
            "Unable to read the dataset. The Excel workbook is invalid or corrupted."
        ) from error

    finally:

        file.seek(0)


def load_scientific_dataset(file, filename):
    """
    Load a validated CSV or Excel dataset for
    scientific analysis.

    Returns a pandas DataFrame containing the uploaded data.

    The original uploaded dataset is not modified.
    """

    if not filename:

        raise ValueError(
            "No filename was provided."
        )

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_FILE_TYPES:

        raise ValueError(
            "Unsupported file format. "
            "Please upload a CSV or XLSX file."
        )

    validate_dataset_file_size(file)

    if extension == ".xlsx":

        validate_excel_archive(file)

    try:

        file.seek(0)

        if extension == ".csv":

            dataset = pd.read_csv(
                file,
                nrows=MAX_ROWS + 1
            )

        else:

            dataset = pd.read_excel(
                file,
                engine="openpyxl",
                sheet_name=0,
                nrows=MAX_ROWS + 1
            )

    except Exception as error:

        raise ValueError(
            "Unable to read the dataset. "
            "Please check the file format."
        ) from error

    if dataset.empty:

        raise ValueError(
            "The uploaded dataset is empty."
        )

    if len(dataset) > MAX_ROWS:

        raise ValueError(
            f"The dataset exceeds the maximum "
            f"limit of {MAX_ROWS} rows."
        )

    if len(dataset.columns) > MAX_COLUMNS:

        raise ValueError(
            f"The dataset exceeds the maximum "
            f"limit of {MAX_COLUMNS} columns."
        )

    return dataset
def assess_data_quality(dataset):
    """
    Assess dataset quality without modifying
    the original scientific measurements.
    """

    import numpy as np

    total_rows = len(dataset)
    total_columns = len(dataset.columns)
    total_cells = total_rows * total_columns

    missing_values = int(dataset.isna().sum().sum())

    duplicate_rows = int(dataset.duplicated().sum())

    numeric_columns = dataset.select_dtypes(
        include="number"
    ).columns.tolist()

    non_numeric_columns = [
        column for column in dataset.columns
        if column not in numeric_columns
    ]

    infinite_values = 0
    constant_columns = []
    column_details = []

    for column in dataset.columns:

        series = dataset[column]

        missing_count = int(series.isna().sum())
        infinite_count = 0

        if column in numeric_columns:

            infinite_count = int(
                np.isinf(series).sum()
            )

            infinite_values += infinite_count

            valid_values = series.replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            if (
                len(valid_values) >= 2
                and valid_values.nunique() == 1
            ):
                constant_columns.append(column)

        column_details.append({
            "column": column,
            "data_type": str(series.dtype),
            "missing_values": missing_count,
            "infinite_values": infinite_count,
            "unique_values": int(series.nunique()),
        })

    completeness = (
        ((total_cells - missing_values) / total_cells)
        * 100
        if total_cells > 0 else 0.0
    )

    warnings = []

    if missing_values > 0:
        warnings.append(
            f"{missing_values} missing values detected. "
            "Review missing measurements before analysis."
        )

    if duplicate_rows > 0:
        warnings.append(
            f"{duplicate_rows} duplicate rows detected. "
            "These may represent legitimate replicates "
            "or repeated data entries."
        )

    if infinite_values > 0:
        warnings.append(
            f"{infinite_values} infinite numerical values "
            "detected. Review these before statistical analysis."
        )

    if constant_columns:
        warnings.append(
            "Constant numeric columns detected: "
            + ", ".join(map(str, constant_columns))
            + ". These columns have no observed variation "
              "among their finite measurements."
        )

    if not numeric_columns:
        warnings.append(
            "No numeric columns detected. "
            "Numerical statistical analysis may not be possible."
        )

    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "total_cells": total_cells,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "infinite_values": infinite_values,
        "numeric_columns": numeric_columns,
        "non_numeric_columns": non_numeric_columns,
        "constant_columns": constant_columns,
        "completeness_percentage": round(completeness, 2),
        "column_details": column_details,
        "warnings": warnings,
    }

def calculate_descriptive_statistics(dataset):
    """
    Calculate descriptive statistics using the shared
    scientific mathematical calculation engines.

    Preserve numerical precision and ensure consistency
    between statistical results and mathematical explanations.

    The original dataset is not modified.
    """

    import pandas as pd

    from app.services.scientific_calculations import (
        build_mean_calculation,
        build_median_calculation,
        build_variance_calculation,
        build_range_calculation,
        build_quartile_calculation
    )

    results = []
    warnings = []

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

    if not numeric_columns:

        warnings.append(
            "No numeric columns available for statistical analysis."
        )

    for column in numeric_columns:

        mean = build_mean_calculation(
            dataset, column
        )

        count = mean["valid_count"]

        missing_count = mean["missing_count"]
        infinite_count = mean["infinite_count"]

        if count == 0:

            warnings.append(
                f"{column}: No valid numerical measurements available."
            )

            continue

        median = build_median_calculation(
            dataset, column
        )

        variance = build_variance_calculation(
            dataset, column
        )

        value_range = build_range_calculation(
            dataset, column
        )

        quartiles = build_quartile_calculation(
            dataset, column
        )

        standard_deviation = variance["standard_deviation"]

        standard_error = None

        if standard_deviation is not None:

            import math

            standard_error = (
                standard_deviation / math.sqrt(count)
            )

        if count < 2:

            warnings.append(
                f"{column}: At least two valid measurements "
                "are required to calculate sample standard "
                "deviation, variance and standard error."
            )

        if missing_count > 0 or infinite_count > 0:

            warnings.append(
                f"{column}: {missing_count} missing and "
                f"{infinite_count} infinite measurements "
                "excluded from statistical calculations."
            )

        calculations = [
            mean,
            median,
            variance,
            value_range,
            quartiles
        ]

        if any(
            calculation["status"] == "Unavailable"
            for calculation in calculations
        ) and count >= 2:

            warnings.append(
                f"{column}: One or more statistical calculations "
                "are unavailable due to numerical limitations "
                "or overflow."
            )

        for calculation in calculations:

            for warning in calculation["warnings"]:

                # Exclusion, insufficient sample size and overflow
                # warnings are already handled by the primary engine.
                # Preserve additional precision warnings.

                if (
                        "approximate" in warning.lower()
                        or "exact arithmetic" in warning.lower()
                ):

                    message = f"{column}: {warning}"

                    if message not in warnings:
                        warnings.append(message)
        results.append({
            "column": column,
            "count": count,
            "missing_values": missing_count,
            "infinite_values": infinite_count,
            "mean": mean["mean"],
            "median": median["median"],
            "standard_deviation": standard_deviation,
            "variance": variance["variance"],
            "minimum": value_range["minimum"],
            "maximum": value_range["maximum"],
            "range": value_range["range"],
            "q1": quartiles["q1"],
            "q3": quartiles["q3"],
            "interquartile_range": quartiles[
                "interquartile_range"
            ],
            "standard_error": standard_error,
            "exact_mean": mean.get("exact_mean"),
            "exact_median": median.get("exact_median"),
            "exact_q1": quartiles[
                "quartile_steps"
            ].get("q1", {}).get("exact_value"),
            "exact_q3": quartiles[
                "quartile_steps"
            ].get("q3", {}).get("exact_value")
        })

    return {
        "numeric_columns": numeric_columns,
        "statistics": results,
        "warnings": warnings
    }
def calculate_correlation_analysis(dataset):
    """
    Calculate Pearson correlations between numerical variables
    without modifying the original scientific dataset.
    """
    import numpy as np
    import math
    from itertools import combinations

    numeric_columns = dataset.select_dtypes(
        include=["integer", "floating"]
    ).columns.tolist()

    correlations = []
    warnings = []

    if len(numeric_columns) < 2:
        warnings.append(
            "At least two numeric columns are required "
            "for correlation analysis."
        )

    for column_x, column_y in combinations(numeric_columns, 2):

        paired_data = dataset[[column_x, column_y]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        count = len(paired_data)
        excluded_count = len(dataset) - count

        if excluded_count > 0:
            warnings.append(
                f"{column_x} and {column_y}: "
                f"{excluded_count} measurement pairs were "
                "excluded because of missing or infinite values. "
                "Missing measurements may introduce statistical "
                "bias. Review the original dataset before "
                "interpreting the correlation."
            )

        result = {
            "variable_x": column_x,
            "variable_y": column_y,
            "paired_measurements": count,
            "excluded_measurements": excluded_count,
            "correlation": None,
            "direction": None,
            "strength": None
        }

        if count < 3:
            warnings.append(
                f"{column_x} and {column_y}: "
                "At least three valid paired measurements "
                "are required."
            )
            correlations.append(result)
            continue

        def prepare_numeric_values(series):
            if pd.api.types.is_integer_dtype(series.dtype):
                reference = int(series.iloc[0])

                return np.array(
                    [int(value) - reference for value in series],
                    dtype=float
                )

            return series.to_numpy(dtype=float)

        x = prepare_numeric_values(paired_data[column_x])
        y = prepare_numeric_values(paired_data[column_y])

        if np.all(x == x[0]) or np.all(y == y[0]):
            warnings.append(
                f"{column_x} and {column_y}: "
                "Correlation is undefined because at least "
                "one variable is constant."
            )
            correlations.append(result)
            continue

        # Scale measurements to reduce overflow risk.
        x = x / np.max(np.abs(x))
        y = y / np.max(np.abs(y))

        with np.errstate(over="ignore", invalid="ignore",
                         divide="ignore"):
            coefficient = float(np.corrcoef(x, y)[0, 1])

        if not math.isfinite(coefficient):
            warnings.append(
                f"{column_x} and {column_y}: "
                "Correlation could not be calculated "
                "due to numerical limitations."
            )
            correlations.append(result)
            continue

        coefficient = max(-1.0, min(1.0, coefficient))

        if abs(coefficient) < 1e-12:
            coefficient = 0.0

        if coefficient > 0:
            direction = "Positive"
        elif coefficient < 0:
            direction = "Negative"
        else:
            direction = "No linear correlation"

        magnitude = abs(coefficient)

        if magnitude >= 0.8:
            strength = "Very strong"
        elif magnitude >= 0.6:
            strength = "Strong"
        elif magnitude >= 0.4:
            strength = "Moderate"
        elif magnitude >= 0.2:
            strength = "Weak"
        else:
            strength = "Very weak"

        result["correlation"] = coefficient
        result["direction"] = direction
        result["strength"] = strength

        correlations.append(result)

    return {
        "method": "Pearson",
        "numeric_columns": numeric_columns,
        "correlations": correlations,
        "warnings": warnings,
        "scientific_limitation": (
            "Correlation measures linear association "
            "and does not establish causation. "
            "Interpret results alongside sample size, "
            "experimental design and scientific context."
        )
    }
def detect_iqr_outliers(dataset):
    """
    Identify potential statistical outliers using the
    interquartile range method without modifying the
    original scientific dataset.
    """
    import numpy as np
    import math

    multiplier = 1.5
    minimum_measurements = 4

    numeric_columns = dataset.select_dtypes(
        include=["integer", "floating"]
    ).columns.tolist()

    results = []
    warnings = []

    if not numeric_columns:
        warnings.append(
            "No numeric columns are available "
            "for outlier detection."
        )

    for column in numeric_columns:

        original_values = dataset[column]

        valid_values = original_values.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        count = len(valid_values)
        excluded_count = len(original_values) - count

        result = {
            "column": column,
            "valid_measurements": count,
            "excluded_measurements": excluded_count,
            "q1": None,
            "q3": None,
            "iqr": None,
            "lower_bound": None,
            "upper_bound": None,
            "outlier_count": None,
            "outlier_percentage": None,
            "outliers": [],
            "status": "Unavailable"
        }

        if excluded_count > 0:
            warnings.append(
                f"{column}: {excluded_count} missing or "
                "infinite measurements were excluded "
                "from outlier detection."
            )

        if count < minimum_measurements:
            warnings.append(
                f"{column}: At least four valid measurements "
                "are required for IQR outlier detection."
            )
            results.append(result)
            continue

        if pd.api.types.is_integer_dtype(valid_values.dtype):

            from fractions import Fraction

            sorted_values = sorted(
                int(value) for value in valid_values
            )

            def exact_quantile(probability):

                position = (
                    len(sorted_values) - 1
                ) * probability

                lower_index = (
                    position.numerator
                    // position.denominator
                )

                upper_index = min(
                    lower_index + 1,
                    len(sorted_values) - 1
                )

                weight = position - lower_index

                return (
                    sorted_values[lower_index]
                    + weight * (
                        sorted_values[upper_index]
                        - sorted_values[lower_index]
                    )
                )

            q1 = exact_quantile(Fraction(1, 4))
            q3 = exact_quantile(Fraction(3, 4))

            iqr = q3 - q1

            lower_bound = q1 - Fraction(3, 2) * iqr
            upper_bound = q3 + Fraction(3, 2) * iqr

        else:

            with np.errstate(
                over="ignore",
                invalid="ignore"
            ):
                q1 = float(valid_values.quantile(0.25))
                q3 = float(valid_values.quantile(0.75))

                iqr = q3 - q1

                lower_bound = q1 - multiplier * iqr
                upper_bound = q3 + multiplier * iqr

        calculated_values = [
            q1, q3, iqr, lower_bound, upper_bound
        ]

        if not all(
            math.isfinite(value)
            for value in calculated_values
        ):
            warnings.append(
                f"{column}: Outlier detection is unavailable "
                "due to numerical limitations or overflow."
            )
            results.append(result)
            continue

        from fractions import Fraction
        from decimal import Decimal, localcontext

        def format_statistical_value(value):

            if isinstance(value, Fraction):

                with localcontext() as context:
                    context.prec = 80

                    exact_value = (
                        Decimal(value.numerator)
                        / Decimal(value.denominator)
                    )

                    return format(exact_value, "f")

            return value

        result["q1"] = format_statistical_value(q1)
        result["q3"] = format_statistical_value(q3)
        result["iqr"] = format_statistical_value(iqr)

        result["lower_bound"] = format_statistical_value(
            lower_bound
        )

        result["upper_bound"] = format_statistical_value(
            upper_bound
        )

        if iqr == 0:
            warnings.append(
                f"{column}: The interquartile range is zero. "
                "IQR outlier classification has been withheld "
                "because the statistical boundaries collapse. "
                "Review the measurements manually."
            )
            results.append(result)
            continue

        outliers = []

        for position, value in enumerate(original_values):

            if pd.isna(value) or not np.isfinite(value):
                continue

            if value < lower_bound:
                direction = "Below lower boundary"

            elif value > upper_bound:
                direction = "Above upper boundary"

            else:
                continue

            reported_value = (
                value.item()
                if hasattr(value, "item")
                else value
            )

            if isinstance(reported_value, int):
                if abs(reported_value) > (2**53 - 1):
                    reported_value = str(reported_value)

            outliers.append({
                "row_number": position + 1,
                "value": reported_value,
                "direction": direction
            })

        outlier_count = len(outliers)

        outlier_percentage = (
            outlier_count / count
        ) * 100

        result["outlier_count"] = outlier_count

        result["outlier_percentage"] = round(
            outlier_percentage, 2
        )

        result["outliers"] = outliers
        result["status"] = "Completed"

        results.append(result)

    return {
        "method": "Interquartile Range (IQR)",
        "multiplier": multiplier,
        "minimum_measurements": minimum_measurements,
        "numeric_columns": numeric_columns,
        "results": results,
        "warnings": warnings,
        "scientific_limitation": (
            "Statistical outliers are not necessarily "
            "experimental errors. Unusual measurements "
            "may represent genuine scientific observations. "
            "Review experimental context before excluding "
            "or modifying any measurement."
        )
    }

def detect_zscore_outliers(dataset):
    """
    Identify potential statistical outliers using
    Z-scores without modifying the original dataset.
    """
    import numpy as np
    import math

    threshold = 3.0
    minimum_measurements = 12

    numeric_columns = dataset.select_dtypes(
        include=["integer", "floating"]
    ).columns.tolist()

    results = []
    warnings = []

    if not numeric_columns:
        warnings.append(
            "No numeric columns are available "
            "for Z-score outlier detection."
        )

    for column in numeric_columns:

        original_values = dataset[column]

        valid_values = original_values.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        count = len(valid_values)
        excluded_count = len(original_values) - count

        result = {
            "column": column,
            "valid_measurements": count,
            "excluded_measurements": excluded_count,
            "mean": None,
            "standard_deviation": None,
            "outlier_count": None,
            "outlier_percentage": None,
            "outliers": [],
            "status": "Unavailable"
        }

        if excluded_count > 0:
            warnings.append(
                f"{column}: {excluded_count} missing or "
                "infinite measurements were excluded "
                "from Z-score analysis."
            )

        if count < minimum_measurements:
            warnings.append(
                f"{column}: At least "
                f"{minimum_measurements} valid measurements "
                "are required for Z-score outlier detection."
            )

            results.append(result)
            continue

        integer_column = pd.api.types.is_integer_dtype(
            valid_values.dtype
        )

        reference = 0

        if integer_column:

            reference = int(valid_values.iloc[0])

            values = np.array(
                [
                    int(value) - reference
                    for value in valid_values
                ],
                dtype=float
            )

        else:

            values = valid_values.to_numpy(dtype=float)

        scale = float(np.max(np.abs(values)))

        if scale == 0:

            if integer_column and abs(reference) > (2**53 - 1):

                result["mean"] = str(reference)

            else:

                result["mean"] = reference

            result["standard_deviation"] = 0.0

            warnings.append(
                f"{column}: Standard deviation is zero. "
                "Z-score calculation is unavailable."
            )

            results.append(result)
            continue

        scaled_values = values / scale

        with np.errstate(
            over="ignore",
            invalid="ignore",
            divide="ignore"
        ):

            scaled_mean = float(np.mean(scaled_values))

            scaled_sd = float(
                np.std(scaled_values, ddof=1)
            )

            mean = scaled_mean * scale + reference

            standard_deviation = scaled_sd * scale

        if not all(
            math.isfinite(value)
            for value in [
                mean,
                standard_deviation,
                scaled_mean,
                scaled_sd
            ]
        ):

            warnings.append(
                f"{column}: Z-score analysis is unavailable "
                "due to numerical limitations or overflow."
            )

            results.append(result)
            continue

        if integer_column:

            from decimal import Decimal, localcontext

            integer_total = sum(
                int(value) for value in valid_values
            )

            with localcontext() as context:

                context.prec = 80

                precise_mean = (
                    Decimal(integer_total)
                    / Decimal(count)
                )

            if any(
                abs(int(value)) > (2**53 - 1)
                for value in valid_values
            ):

                result["mean"] = format(
                    precise_mean, "f"
                )

            else:

                result["mean"] = float(precise_mean)

        else:

            result["mean"] = mean

        result["standard_deviation"] = standard_deviation

        if scaled_sd == 0 or standard_deviation == 0:

            warnings.append(
                f"{column}: Standard deviation is zero "
                "or too small to represent reliably. "
                "Z-score calculation is unavailable."
            )

            results.append(result)
            continue

        with np.errstate(
            over="ignore",
            invalid="ignore",
            divide="ignore"
        ):

            z_scores = (
                scaled_values - scaled_mean
            ) / scaled_sd

        if not np.all(np.isfinite(z_scores)):

            warnings.append(
                f"{column}: Non-finite Z-scores were "
                "produced due to numerical limitations."
            )

            results.append(result)
            continue

        outliers = []
        valid_position = 0

        for position, value in enumerate(original_values):

            if pd.isna(value) or not np.isfinite(value):
                continue

            z_score = float(z_scores[valid_position])

            valid_position += 1

            if abs(z_score) <= threshold:
                continue

            reported_value = (
                value.item()
                if hasattr(value, "item")
                else value
            )

            if isinstance(reported_value, int):

                if abs(reported_value) > (2**53 - 1):
                    reported_value = str(reported_value)

            direction = (
                "Above mean"
                if z_score > 0
                else "Below mean"
            )

            outliers.append({
                "row_number": position + 1,
                "value": reported_value,
                "z_score": z_score,
                "direction": direction
            })

        outlier_count = len(outliers)

        result["outlier_count"] = outlier_count

        result["outlier_percentage"] = round(
            (outlier_count / count) * 100,
            2
        )

        result["outliers"] = outliers
        result["status"] = "Completed"

        results.append(result)

    return {
        "method": "Z-score",
        "threshold": threshold,
        "minimum_measurements": minimum_measurements,
        "numeric_columns": numeric_columns,
        "results": results,
        "warnings": warnings,
        "scientific_limitation": (
            "Z-score outlier detection is sensitive to "
            "extreme measurements and is most informative "
            "for approximately normally distributed data. "
            "Statistical outliers are not necessarily "
            "experimental errors. Scientific context "
            "must be considered before modifying or "
            "excluding any measurement."
        )
    }
