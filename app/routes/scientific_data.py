import pandas as pd

from flask import Blueprint, render_template, request

from app.services.scientific_data_analysis import (
    load_scientific_dataset,
    assess_data_quality,
    calculate_descriptive_statistics,
    calculate_correlation_analysis,
    detect_iqr_outliers,
    detect_zscore_outliers
)

from app.services.scientific_graph_integration import (
    prepare_scientific_graphs
)

from app.services.scientific_calculations import (
    build_mean_calculation,
    build_median_calculation,
    build_variance_calculation,
    build_range_calculation,
    build_quartile_calculation,
    build_standard_error_calculation
)

from app.services.scientific_correlation_calculations import (
    build_pearson_calculation
)


scientific_data_bp = Blueprint(
    "scientific_data",
    __name__,
    url_prefix="/scientific-data"
)


MAX_FILE_SIZE = 5 * 1024 * 1024
MAX_CORRELATION_COLUMNS = 20


@scientific_data_bp.route("/", methods=["GET"])
def workspace():

    return render_template(
        "scientific_data_workspace.html"
    )


@scientific_data_bp.route("/upload", methods=["POST"])
def upload_dataset():

    uploaded_file = request.files.get("dataset")

    if uploaded_file is None or not uploaded_file.filename:

        return render_template(
            "scientific_data_workspace.html",
            error="Please select a scientific dataset."
        ), 400

    try:

        # Validate uploaded file size

        uploaded_file.stream.seek(0, 2)
        file_size = uploaded_file.stream.tell()
        uploaded_file.stream.seek(0)

        if file_size == 0:

            raise ValueError(
                "The uploaded file is empty."
            )

        if file_size > MAX_FILE_SIZE:

            raise ValueError(
                "The uploaded file exceeds the 5 MB limit."
            )

        # Load scientific dataset

        dataset = load_scientific_dataset(
            uploaded_file.stream,
            uploaded_file.filename
        )

        # Scientific data quality assessment

        quality_results = assess_data_quality(dataset)

        # Descriptive statistical analysis

        statistics_results = (
            calculate_descriptive_statistics(dataset)
        )

        # Identify numerical variables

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

        analysis_warnings = []

        correlation_results = None

        # Pearson correlation analysis

        if len(numeric_columns) < 2:

            analysis_warnings.append(
                "Correlation analysis requires at least "
                "two numerical variables."
            )

        elif len(numeric_columns) > MAX_CORRELATION_COLUMNS:

            analysis_warnings.append(
                "Automatic correlation analysis supports "
                "up to 20 numerical variables. "
                "Correlation analysis was not performed "
                "for this dataset."
            )

        else:

            correlation_results = (
                calculate_correlation_analysis(
                    dataset[numeric_columns]
                )
            )

        # Statistical outlier detection

        iqr_results = detect_iqr_outliers(dataset)

        zscore_results = detect_zscore_outliers(dataset)

        # Scientific graph configuration

        selected_column_x = (
            request.form.get("column_x") or None
        )

        selected_column_y = (
            request.form.get("column_y") or None
        )

        raw_histogram_bins = request.form.get(
            "histogram_bins",
            "10"
        )

        try:

            histogram_bins = int(raw_histogram_bins)

        except (ValueError, TypeError):

            raise ValueError(
                "Histogram bins must be a whole number."
            )

        # Scientific graph preparation

        graph_results = prepare_scientific_graphs(
            dataset,
            column_x=selected_column_x,
            column_y=selected_column_y,
            histogram_bins=histogram_bins
        )

        graph_results["histogram_bins"] = histogram_bins

        # Mathematical transparency calculations

        calculation_results = []

        calculation_column = graph_results["column_x"]

        if calculation_column is not None:

            calculation_results.append({

                "column": calculation_column,

                "mean": build_mean_calculation(
                    dataset,
                    calculation_column
                ),

                "median": build_median_calculation(
                    dataset,
                    calculation_column
                ),

                "variance": build_variance_calculation(
                    dataset,
                    calculation_column
                ),

                "range": build_range_calculation(
                    dataset,
                    calculation_column
                ),

                "quartiles": build_quartile_calculation(
                    dataset,
                    calculation_column
                ),

                "standard_error": build_standard_error_calculation(
                    dataset,
                    calculation_column
                )

            })

        # Pearson mathematical transparency

        pearson_calculation = None

        pearson_column_x = graph_results["column_x"]

        pearson_column_y = graph_results["column_y"]

        if (
            pearson_column_x is not None
            and pearson_column_y is not None
            and pearson_column_x != pearson_column_y
        ):

            pearson_calculation = build_pearson_calculation(
                dataset,
                pearson_column_x,
                pearson_column_y
            )

        # Original dataset preview

        preview = dataset.head(10).astype(object)

        preview = preview.where(
            preview.notna(),
            None
        )

        # Render scientific analysis workspace

        return render_template(
            "scientific_data_workspace.html",

            filename=uploaded_file.filename,
            file_size=file_size,
            dataset_loaded=True,

            total_rows=len(dataset),
            total_columns=len(dataset.columns),

            column_names=dataset.columns.tolist(),
            preview_rows=preview.values.tolist(),

            quality_results=quality_results,
            statistics_results=statistics_results,

            numeric_columns=numeric_columns,

            correlation_results=correlation_results,
            iqr_results=iqr_results,
            zscore_results=zscore_results,

            graph_results=graph_results,
            calculation_results=calculation_results,

            pearson_calculation=pearson_calculation,

            analysis_warnings=analysis_warnings
        )

    except ValueError as error:

        return render_template(
            "scientific_data_workspace.html",
            error=str(error)
        ), 400