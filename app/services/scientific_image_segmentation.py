
import numpy as np

from app.services.scientific_image_statistics import (
    validate_pixel_data,
)


SUPPORTED_METHODS = {"manual", "otsu"}

SUPPORTED_POLARITIES = {"bright", "dark"}

RGB_CHANNELS = {
    "red": 0,
    "green": 1,
    "blue": 2,
}


def select_analysis_channel(pixel_data, channel=None):
    """Select an intensity channel without reducing bit depth."""

    metadata = validate_pixel_data(pixel_data)

    if metadata["channels"] == 1:

        if channel not in (None, "grayscale"):
            raise ValueError(
                "Grayscale images require the grayscale channel."
            )

        return pixel_data, "grayscale"

    if not isinstance(channel, str) or channel not in RGB_CHANNELS:
        raise ValueError(
            "RGB images require an explicit red, green or blue channel."
        )

    channel_index = RGB_CHANNELS[channel]

    return pixel_data[:, :, channel_index], channel


def calculate_otsu_threshold(channel_data):
    """Calculate Otsu's threshold using exact integer comparisons."""

    bit_depth = channel_data.dtype.itemsize * 8
    maximum_possible = (2 ** bit_depth) - 1

    histogram = np.bincount(
        channel_data.ravel().astype(np.int64),
        minlength=maximum_possible + 1,
    )

    occupied_levels = np.flatnonzero(histogram)

    if len(occupied_levels) < 2:
        raise ValueError(
            "Automatic thresholding requires at least "
            "two distinct intensity levels."
        )

    total_pixels = int(channel_data.size)

    total_intensity = sum(
        int(level) * int(histogram[level])
        for level in occupied_levels
    )

    lower_count = 0
    lower_sum = 0

    best_threshold = None
    best_numerator = -1
    best_denominator = 1

    best_lower_count = 0
    best_upper_count = 0
    best_lower_sum = 0
    best_upper_sum = 0

    candidate_count = 0

    for level in occupied_levels[:-1]:

        threshold = int(level)
        frequency = int(histogram[level])

        lower_count += frequency
        lower_sum += threshold * frequency

        upper_count = total_pixels - lower_count
        upper_sum = total_intensity - lower_sum

        if lower_count == 0 or upper_count == 0:
            continue

        candidate_count += 1

        difference = (
            total_pixels * lower_sum
            - lower_count * total_intensity
        )

        numerator = difference ** 2

        denominator = (
            lower_count * upper_count
        )

        if (
            best_threshold is None
            or numerator * best_denominator
            > best_numerator * denominator
        ):
            best_threshold = threshold

            best_numerator = numerator
            best_denominator = denominator

            best_lower_count = lower_count
            best_upper_count = upper_count

            best_lower_sum = lower_sum
            best_upper_sum = upper_sum

    if best_threshold is None:
        raise ValueError(
            "Unable to calculate an automatic threshold."
        )

    variance_denominator = (
        total_pixels ** 2 * best_denominator
    )

    return {
        "threshold": best_threshold,

        "candidate_thresholds_evaluated": candidate_count,

        "lower_class_count": best_lower_count,
        "upper_class_count": best_upper_count,

        "lower_class_intensity_sum": best_lower_sum,
        "upper_class_intensity_sum": best_upper_sum,

        "lower_class_mean": (
            best_lower_sum / best_lower_count
        ),

        "upper_class_mean": (
            best_upper_sum / best_upper_count
        ),

        "lower_class_weight": (
            best_lower_count / total_pixels
        ),

        "upper_class_weight": (
            best_upper_count / total_pixels
        ),

        "between_class_variance": (
            best_numerator / variance_denominator
        ),

        "exact_variance_numerator": str(best_numerator),

        "exact_variance_denominator": str(
            variance_denominator
        ),

        "tie_breaking_rule": (
            "The lowest threshold is selected when "
            "multiple thresholds produce the same maximum score."
        ),
    }


def segment_scientific_image(
    pixel_data,
    method="otsu",
    threshold=None,
    polarity="bright",
    channel=None,
):
    """Generate a scientific binary segmentation mask."""

    metadata = validate_pixel_data(pixel_data)

    if not isinstance(method, str) or method not in SUPPORTED_METHODS:
        raise ValueError(
            "Segmentation method must be manual or otsu."
        )

    if (
        not isinstance(polarity, str)
        or polarity not in SUPPORTED_POLARITIES
    ):
        raise ValueError(
            "Object polarity must be bright or dark."
        )

    channel_data, selected_channel = select_analysis_channel(
        pixel_data,
        channel,
    )

    bit_depth = metadata["bit_depth"]

    maximum_possible = (2 ** bit_depth) - 1

    otsu_calculations = None

    if method == "manual":

        if (
            isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, (int, np.integer))
        ):
            raise ValueError(
                "Manual threshold must be a whole number."
            )

        threshold = int(threshold)

        if not 0 <= threshold <= maximum_possible:
            raise ValueError(
                f"Threshold must be between 0 "
                f"and {maximum_possible}."
            )

        selected_threshold = threshold

    else:

        if threshold is not None:
            raise ValueError(
                "Do not provide a manual threshold "
                "when using Otsu segmentation."
            )

        otsu_calculations = calculate_otsu_threshold(
            channel_data
        )

        selected_threshold = otsu_calculations["threshold"]

    if polarity == "bright":

        binary_mask = channel_data > selected_threshold

        comparison_rule = (
            "Foreground = pixel intensity > threshold"
        )

    else:

        binary_mask = channel_data <= selected_threshold

        comparison_rule = (
            "Foreground = pixel intensity <= threshold"
        )

    total_pixels = metadata["total_pixels"]

    foreground_pixels = int(
        np.count_nonzero(binary_mask)
    )

    background_pixels = (
        total_pixels - foreground_pixels
    )

    foreground_percentage = (
        foreground_pixels / total_pixels * 100
    )

    background_percentage = (
        background_pixels / total_pixels * 100
    )

    warnings = [
        (
            "Segmentation identifies intensity-based foreground "
            "regions, not independently verified biological objects."
        ),
        (
            "Uneven illumination, shadows, noise and complex "
            "backgrounds may reduce segmentation accuracy."
        ),
        (
            "Touching or overlapping objects may be merged "
            "into a single foreground region."
        ),
        (
            "Foreground coverage represents a proportion of "
            "image pixels, not a calibrated physical area."
        ),
        (
            "The segmentation result must be reviewed "
            "before scientific interpretation."
        ),
    ]

    if metadata["channels"] == 3:
        warnings.append(
            "Only the selected RGB channel was used. "
            "Other channels were not included in segmentation."
        )

    if foreground_pixels == 0:
        warnings.append(
            "No foreground pixels were detected. "
            "Review the threshold and object polarity."
        )

    if foreground_pixels == total_pixels:
        warnings.append(
            "The entire image was classified as foreground. "
            "Review the threshold and object polarity."
        )

    return {
        "metadata": metadata,

        "method": method,
        "polarity": polarity,
        "selected_channel": selected_channel,

        "threshold": selected_threshold,

        "binary_mask": binary_mask,

        "total_pixels": total_pixels,

        "foreground_pixels": foreground_pixels,
        "background_pixels": background_pixels,

        "foreground_percentage": foreground_percentage,
        "background_percentage": background_percentage,

        "mathematical_calculations": {

            "threshold_selection": {
                "method": method,
                "selected_threshold": selected_threshold,
                "minimum_possible_threshold": 0,
                "maximum_possible_threshold": maximum_possible,
                "otsu_calculations": otsu_calculations,
            },

            "pixel_classification": {
                "formula": comparison_rule,
                "threshold": selected_threshold,
                "foreground_value": 1,
                "background_value": 0,
            },

            "foreground_coverage": {
                "formula": (
                    "Foreground percentage = "
                    "Foreground pixels / Total pixels * 100"
                ),
                "numerator": foreground_pixels,
                "denominator": total_pixels,
                "result": foreground_percentage,
            },

            "background_coverage": {
                "formula": (
                    "Background percentage = "
                    "Background pixels / Total pixels * 100"
                ),
                "numerator": background_pixels,
                "denominator": total_pixels,
                "result": background_percentage,
            },
        },

        "warnings": warnings,
    }
