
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
