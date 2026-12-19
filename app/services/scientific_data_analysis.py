
from pathlib import Path

import pandas as pd


SUPPORTED_FILE_TYPES = {".csv", ".xlsx"}
MAX_ROWS = 10000
MAX_COLUMNS = 100


def load_scientific_dataset(file, filename):
    """
    Load a CSV or Excel dataset for scientific analysis.

    Returns a pandas DataFrame containing the uploaded data.
    """

    if not filename:
        raise ValueError("No filename was provided.")

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_FILE_TYPES:
        raise ValueError(
            "Unsupported file format. Please upload a CSV or XLSX file."
        )

    try:
        if extension == ".csv":
            dataset = pd.read_csv(
                file,
                nrows=MAX_ROWS + 1
            )

        else:
            dataset = pd.read_excel(
                file,
                engine="openpyxl",
                nrows=MAX_ROWS + 1
            )

    except Exception as error:
        raise ValueError(
            "Unable to read the dataset. Please check the file format."
        ) from error

    if dataset.empty:
        raise ValueError("The uploaded dataset is empty.")

    if len(dataset) > MAX_ROWS:
        raise ValueError(
            f"The dataset exceeds the maximum limit of {MAX_ROWS} rows."
        )

    if len(dataset.columns) > MAX_COLUMNS:
        raise ValueError(
            f"The dataset exceeds the maximum limit of {MAX_COLUMNS} columns."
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
    Calculate descriptive statistics for numeric columns
    without modifying the original scientific dataset.
    """
    import numpy as np
    import math

    results = []
    warnings = []

    numeric_columns = dataset.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:
        warnings.append(
            "No numeric columns available for statistical analysis."
        )
    def safe_number(value):
        value = float(value)

        if not math.isfinite(value):
            warning = (
                f"{column}: One or more statistical calculations "
                "produced non-finite results due to numerical "
                "limitations or overflow. Affected results "
                "are unavailable."
            )

            if warning not in warnings:
                warnings.append(warning)

            return None

        return value


    for column in numeric_columns:
        series = dataset[column]

        missing_count = int(series.isna().sum())
        infinite_count = int(np.isinf(series).sum())

        valid_values = series.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        count = len(valid_values)

        if count == 0:
            warnings.append(
                f"{column}: No valid numerical measurements available."
            )
            continue

        mean = safe_number(valid_values.mean())
        median = safe_number(valid_values.median())

        minimum = safe_number(valid_values.min())
        maximum = safe_number(valid_values.max())

        q1 = safe_number(valid_values.quantile(0.25))
        q3 = safe_number(valid_values.quantile(0.75))

        standard_deviation = None
        variance = None
        standard_error = None

        if count >= 2:
            standard_deviation = safe_number(
                valid_values.std(ddof=1)
            )

            variance = safe_number(
                valid_values.var(ddof=1)
            )

            if standard_deviation is not None:
                standard_error = safe_number(
                    standard_deviation / math.sqrt(count)
                )

        else:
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

        results.append({
            "column": column,
            "count": count,
            "missing_values": missing_count,
            "infinite_values": infinite_count,
            "mean": mean,
            "median": median,
            "standard_deviation": standard_deviation,
            "variance": variance,
            "minimum": minimum,
            "maximum": maximum,
            "range": safe_number(maximum - minimum),
            "q1": q1,
            "q3": q3,
            "interquartile_range": (
                safe_number(q3 - q1)
                if q1 is not None and q3 is not None
                else None
            ),
            "standard_error": standard_error
        })

    return {
        "numeric_columns": numeric_columns,
        "statistics": results,
        "warnings": warnings
    }