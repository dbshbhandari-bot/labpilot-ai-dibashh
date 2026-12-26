
import math
from fractions import Fraction

import numpy as np

from app.services.scientific_image_analysis import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_DIMENSION,
)


def validate_pixel_data(pixel_data):
    """Validate scientific pixel data before mathematical analysis."""

    if not isinstance(pixel_data, np.ndarray):
        raise ValueError("Pixel data must be a NumPy array.")

    if pixel_data.size == 0:
        raise ValueError("Pixel data cannot be empty.")

    if pixel_data.dtype.kind != "u":
        raise ValueError("Pixel data must contain unsigned integers.")

    if pixel_data.dtype.itemsize not in (1, 2):
        raise ValueError("Only 8-bit and 16-bit pixel data are supported.")

    if pixel_data.ndim == 2:
        channels = 1

    elif pixel_data.ndim == 3 and pixel_data.shape[2] == 3:
        channels = 3

    else:
        raise ValueError("Only grayscale and RGB images are supported.")

    height, width = pixel_data.shape[:2]

    if (
        height > MAX_IMAGE_DIMENSION
        or width > MAX_IMAGE_DIMENSION
        or height * width > MAX_IMAGE_PIXELS
    ):
        raise ValueError("Pixel data exceeds supported image limits.")

    bit_depth = pixel_data.dtype.itemsize * 8

    if channels == 3 and bit_depth == 16:
        raise ValueError("16-bit RGB images are not currently supported.")

    return {
        "width": width,
        "height": height,
        "channels": channels,
        "bit_depth": bit_depth,
        "total_pixels": height * width,
    }


def format_exact_value(value):
    """Return an exact integer or fractional representation."""

    value = Fraction(value)

    if value.denominator == 1:
        return str(value.numerator)

    return f"{value.numerator}/{value.denominator}"


def calculate_channel_statistics(channel_data, bit_depth, channel_name):
    """Calculate intensity statistics using exact histogram counts."""

    maximum_possible = (2 ** bit_depth) - 1

    histogram = np.bincount(
        channel_data.ravel().astype(np.int64),
        minlength=maximum_possible + 1,
    )

    occupied_levels = np.flatnonzero(histogram)

    pixel_count = int(channel_data.size)

    minimum = int(occupied_levels[0])
    maximum = int(occupied_levels[-1])

    intensity_sum = 0
    squared_intensity_sum = 0

    for level in occupied_levels:
        intensity = int(level)
        frequency = int(histogram[level])

        intensity_sum += intensity * frequency

        squared_intensity_sum += (
            intensity ** 2 * frequency
        )

    exact_mean = Fraction(
        intensity_sum,
        pixel_count,
    )

    variance_numerator = (
        pixel_count * squared_intensity_sum
        - intensity_sum ** 2
    )

    exact_variance = Fraction(
        variance_numerator,
        pixel_count ** 2,
    )

    cumulative_histogram = np.cumsum(
        histogram,
        dtype=np.int64,
    )

    lower_position = (pixel_count - 1) // 2
    upper_position = pixel_count // 2

    lower_median = int(
        np.searchsorted(
            cumulative_histogram,
            lower_position + 1,
            side="left",
        )
    )

    upper_median = int(
        np.searchsorted(
            cumulative_histogram,
            upper_position + 1,
            side="left",
        )
    )

    exact_median = Fraction(
        lower_median + upper_median,
        2,
    )

    mean = float(exact_mean)
    median = float(exact_median)
    variance = float(exact_variance)

    standard_deviation = math.sqrt(variance)

    intensity_range = maximum - minimum

    zero_pixels = int(histogram[0])
    maximum_value_pixels = int(histogram[maximum_possible])

    histogram_results = [
        {
            "intensity": int(level),
            "frequency": int(histogram[level]),
        }
        for level in occupied_levels
    ]

    return {
        "channel": channel_name,
        "pixel_count": pixel_count,
        "bit_depth": bit_depth,

        "minimum_intensity": minimum,
        "maximum_intensity": maximum,
        "mean_intensity": mean,
        "median_intensity": median,

        "population_variance": variance,
        "population_standard_deviation": standard_deviation,

        "intensity_range": intensity_range,
        "rms_contrast": standard_deviation,

        "zero_value_pixels": zero_pixels,
        "maximum_value_pixels": maximum_value_pixels,

        "zero_value_percentage": (
            zero_pixels / pixel_count * 100
        ),

        "maximum_value_percentage": (
            maximum_value_pixels / pixel_count * 100
        ),

        "histogram": histogram_results,

        "mathematical_calculations": {
            "pixel_count": pixel_count,

            "intensity_sum": intensity_sum,

            "squared_intensity_sum": squared_intensity_sum,

            "mean": {
                "formula": "Mean = Sum of intensities / N",
                "numerator": intensity_sum,
                "denominator": pixel_count,
                "exact_result": format_exact_value(exact_mean),
                "result": mean,
            },

            "median": {
                "formula": "Median = (Lower middle + Upper middle) / 2",
                "lower_middle_intensity": lower_median,
                "upper_middle_intensity": upper_median,
                "exact_result": format_exact_value(exact_median),
                "result": median,
            },

            "population_variance": {
                "formula": (
                    "Variance = "
                    "(N * Sum(I^2) - Sum(I)^2) / N^2"
                ),
                "numerator": variance_numerator,
                "denominator": pixel_count ** 2,
                "exact_result": format_exact_value(exact_variance),
                "result": variance,
            },

            "standard_deviation": {
                "formula": "SD = Square root of population variance",
                "variance": variance,
                "result": standard_deviation,
            },

            "intensity_range": {
                "formula": "Range = Maximum - Minimum",
                "maximum": maximum,
                "minimum": minimum,
                "result": intensity_range,
            },

            "rms_contrast": {
                "formula": "RMS contrast = Population standard deviation",
                "result": standard_deviation,
            },

            "zero_value_percentage": {
                "formula": "Percentage = Zero-value pixels / N * 100",
                "numerator": zero_pixels,
                "denominator": pixel_count,
                "result": zero_pixels / pixel_count * 100,
            },

            "maximum_value_percentage": {
                "formula": "Percentage = Maximum-value pixels / N * 100",
                "numerator": maximum_value_pixels,
                "denominator": pixel_count,
                "result": maximum_value_pixels / pixel_count * 100,
            },
        },
    }


def calculate_image_statistics(pixel_data):
    """Perform quantitative scientific image intensity analysis."""

    metadata = validate_pixel_data(pixel_data)

    bit_depth = metadata["bit_depth"]

    if metadata["channels"] == 1:
        channel_results = [
            calculate_channel_statistics(
                pixel_data,
                bit_depth,
                "Grayscale",
            )
        ]

    else:
        channel_results = []

        for index, channel_name in enumerate(
            ("Red", "Green", "Blue")
        ):
            channel_results.append(
                calculate_channel_statistics(
                    pixel_data[:, :, index],
                    bit_depth,
                    channel_name,
                )
            )

    return {
        "metadata": metadata,

        "channel_statistics": channel_results,

        "analysis_method": (
            "Exact integer histogram-based intensity analysis"
        ),

        "warnings": [
            (
                "Pixel intensity represents recorded digital values, "
                "not automatically calibrated physical light intensity "
                "or biological concentration."
            ),
            (
                "Population statistics describe the analysed pixels "
                "and do not establish biological replicate variability."
            ),
            (
                "Pixels at the maximum digital value may indicate "
                "saturation but do not independently prove saturation."
            ),
            (
                "Zero-value pixels do not necessarily indicate "
                "missing data or experimental errors."
            ),
            (
                "RGB channels are analysed independently without "
                "automatic grayscale conversion."
            ),
            (
                "Decimal results may be approximate. Exact fractional "
                "representations are provided for mean, median and variance."
            ),
            (
                "RMS contrast is expressed in raw digital intensity "
                "units and is not normalised across different bit depths."
            ),
        ],
    }
