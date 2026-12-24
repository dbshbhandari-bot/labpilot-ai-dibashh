from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
import pytest

from app.services import scientific_data_analysis as analysis


def create_test_archive(entries):
    """Create an in-memory ZIP archive for security testing."""

    buffer = BytesIO()

    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:

        for name, content in entries.items():
            archive.writestr(name, content)

    buffer.seek(0)

    return buffer


def test_empty_dataset_rejected():

    dataset = BytesIO(b"")

    with pytest.raises(ValueError, match="empty"):

        analysis.load_scientific_dataset(
            dataset, "empty.csv"
        )


def test_oversized_csv_rejected():

    dataset = BytesIO(
        b"A" * (analysis.MAX_FILE_SIZE + 1)
    )

    with pytest.raises(ValueError, match="maximum file size"):

        analysis.load_scientific_dataset(
            dataset, "oversized.csv"
        )


def test_oversized_excel_rejected():

    dataset = BytesIO(
        b"A" * (analysis.MAX_FILE_SIZE + 1)
    )

    with pytest.raises(ValueError, match="maximum file size"):

        analysis.load_scientific_dataset(
            dataset, "oversized.xlsx"
        )


def test_valid_csv_accepted():

    dataset = BytesIO(
        b"Measurement\n10\n20\n30\n"
    )

    result = analysis.load_scientific_dataset(
        dataset, "valid.csv"
    )

    assert len(result) == 3
    assert result["Measurement"].tolist() == [10, 20, 30]


def test_valid_excel_accepted():

    dataset = BytesIO()

    original = pd.DataFrame({
        "Measurement": [10, 20, 30]
    })

    original.to_excel(
        dataset,
        index=False,
        engine="openpyxl"
    )

    dataset.seek(0)

    result = analysis.load_scientific_dataset(
        dataset, "valid.xlsx"
    )

    pd.testing.assert_frame_equal(
        original, result
    )


def test_invalid_excel_archive_rejected():

    dataset = BytesIO(
        b"This is not an Excel workbook."
    )

    with pytest.raises(
        ValueError,
        match="Unable to read the dataset"
    ):

        analysis.load_scientific_dataset(
            dataset, "invalid.xlsx"
        )


def test_ordinary_zip_disguised_as_excel_rejected():

    dataset = create_test_archive({
        "example.txt": "Not an Excel workbook."
    })

    with pytest.raises(
        ValueError,
        match="not a supported XLSX workbook"
    ):

        analysis.load_scientific_dataset(
            dataset, "disguised.xlsx"
        )


def test_excessive_archive_entries_rejected(monkeypatch):

    monkeypatch.setattr(
        analysis, "MAX_EXCEL_ENTRIES", 3
    )

    dataset = create_test_archive({
        "[Content_Types].xml": "test",
        "xl/workbook.xml": "test",
        "extra1.xml": "test",
        "extra2.xml": "test"
    })

    with pytest.raises(
        ValueError,
        match="too many"
    ):

        analysis.load_scientific_dataset(
            dataset, "excessive_entries.xlsx"
        )


def test_oversized_archive_component_rejected(monkeypatch):

    monkeypatch.setattr(
        analysis, "MAX_EXCEL_ENTRY_SIZE", 100
    )

    dataset = create_test_archive({
        "[Content_Types].xml": "test",
        "xl/workbook.xml": "test",
        "xl/worksheets/sheet1.xml": "A" * 101
    })

    with pytest.raises(
        ValueError,
        match="component"
    ):

        analysis.load_scientific_dataset(
            dataset, "oversized_component.xlsx"
        )


def test_excessive_uncompressed_size_rejected(monkeypatch):

    monkeypatch.setattr(
        analysis,
        "MAX_EXCEL_UNCOMPRESSED_SIZE",
        150
    )

    monkeypatch.setattr(
        analysis,
        "MAX_EXCEL_ENTRY_SIZE",
        100
    )

    dataset = create_test_archive({
        "[Content_Types].xml": "A" * 60,
        "xl/workbook.xml": "B" * 60,
        "xl/worksheets/sheet1.xml": "C" * 60
    })

    with pytest.raises(
        ValueError,
        match="uncompressed size"
    ):

        analysis.load_scientific_dataset(
            dataset, "oversized_archive.xlsx"
        )


def test_duplicate_archive_entries_rejected():

    dataset = BytesIO()

    with ZipFile(
        dataset, "w", compression=ZIP_DEFLATED
    ) as archive:

        archive.writestr(
            "[Content_Types].xml", "test"
        )

        archive.writestr(
            "xl/workbook.xml", "test"
        )

        with pytest.warns(
            UserWarning, match="Duplicate name"
        ):

            archive.writestr(
                "xl/workbook.xml", "duplicate"
            )

    dataset.seek(0)

    with pytest.raises(
        ValueError,
        match="duplicate"
    ):

        analysis.load_scientific_dataset(
            dataset, "duplicate_entries.xlsx"
        )


def test_file_size_validation_preserves_stream():

    original = b"Measurement\n10\n20\n30\n"

    dataset = BytesIO(original)

    dataset.seek(5)

    file_size = analysis.validate_dataset_file_size(
        dataset
    )

    assert file_size == len(original)
    assert dataset.tell() == 0
    assert dataset.getvalue() == original


def test_unsupported_file_extension_rejected():

    dataset = BytesIO(
        b"Measurement\n10\n20\n30\n"
    )

    with pytest.raises(
        ValueError,
        match="Unsupported file format"
    ):

        analysis.load_scientific_dataset(
            dataset, "dataset.exe"
        )