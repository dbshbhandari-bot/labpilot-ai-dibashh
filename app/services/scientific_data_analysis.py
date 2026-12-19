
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


