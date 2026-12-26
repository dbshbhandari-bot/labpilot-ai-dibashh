
import math

from decimal import Decimal, InvalidOperation
from fractions import Fraction

import numpy as np


SUPPORTED_UNITS = {
    "nm": Fraction(1, 1_000_000_000),
    "um": Fraction(1, 1_000_000),
    "mm": Fraction(1, 1_000),
    "cm": Fraction(1, 100),
}

UNIT_DISPLAY_NAMES = {
    "nm": "nm",
    "um": "µm",
    "mm": "mm",
    "cm": "cm",
}


def validate_measurement(
    value,
    name,
    allow_zero=False,
):
    """Validate a finite scientific measurement."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"{name} must be a valid number."
        )

    if not isinstance(
        value,
        (
            int,
            float,
            str,
            Decimal,
            np.integer,
            np.floating,
        ),
    ):
        raise ValueError(
            f"{name} must be a valid number."
        )

    try:
        decimal_value = Decimal(str(value))

    except (InvalidOperation, ValueError):
        raise ValueError(
            f"{name} must be a valid number."
        ) from None

    if not decimal_value.is_finite():
        raise ValueError(
            f"{name} must be finite."
        )

    if decimal_value < 0:
        raise ValueError(
            f"{name} cannot be negative."
        )

    if not allow_zero and decimal_value == 0:
        raise ValueError(
            f"{name} must be greater than zero."
        )

    if decimal_value != 0:

        if (
            decimal_value.adjusted() < -100
            or decimal_value.adjusted() > 100
            or len(decimal_value.as_tuple().digits) > 100
        ):
            raise ValueError(
                f"{name} exceeds supported numerical limits."
            )

    return Fraction(decimal_value)


def normalise_unit(unit):
    """Normalise supported scientific length units."""

    if not isinstance(unit, str):
        raise ValueError(
            "Measurement unit must be nm, µm, mm or cm."
        )

    unit = unit.strip().lower()

    unit = unit.replace("µ", "u")
    unit = unit.replace("μ", "u")

    if unit not in SUPPORTED_UNITS:
        raise ValueError(
            "Measurement unit must be nm, µm, mm or cm."
        )

    return unit


def format_exact_value(value):
    """Represent an exact fraction without rounding."""

    if value.denominator == 1:
        return str(value.numerator)

    return (
        f"{value.numerator}/"
        f"{value.denominator}"
    )


def safe_float(value):
    """Convert an exact result to a finite display value."""

    try:
        result = float(value)

    except OverflowError:
        raise ValueError(
            "Calculated measurement exceeds numerical limits."
        ) from None

    if not math.isfinite(result):
        raise ValueError(
            "Calculated measurement exceeds numerical limits."
        )

    if value != 0 and result == 0:
        raise ValueError(
            "Calculated measurement is too small to represent."
        )

    return result


def calculate_scale_calibration(
    reference_pixels,
    reference_length,
    unit,
):
    """Calculate physical distance represented by one pixel."""

    pixels = validate_measurement(
        reference_pixels,
        "Reference pixel length",
    )

    physical_length = validate_measurement(
        reference_length,
        "Reference physical length",
    )

    unit = normalise_unit(unit)

    display_unit = UNIT_DISPLAY_NAMES[unit]

    scale = physical_length / pixels

    area_scale = scale ** 2

    return {
        "calibrated": True,

        "calibration_method": (
            "Researcher-supplied reference length"
        ),

        "reference_pixels": safe_float(pixels),

        "reference_length": safe_float(
            physical_length
        ),

        "unit": unit,

        "display_unit": display_unit,

        "physical_units_per_pixel": safe_float(
            scale
        ),

        "pixels_per_physical_unit": safe_float(
            1 / scale
        ),

        "physical_area_per_square_pixel": safe_float(
            area_scale
        ),

        "exact_scale_numerator": str(
            scale.numerator
        ),

        "exact_scale_denominator": str(
            scale.denominator
        ),

        "mathematical_calculations": {

            "scale_factor": {
                "formula": (
                    "Scale = Reference physical length "
                    "/ Reference pixel length"
                ),

                "numerator": safe_float(
                    physical_length
                ),

                "denominator": safe_float(pixels),

                "exact_numerator": format_exact_value(
                    physical_length
                ),

                "exact_denominator": format_exact_value(
                    pixels
                ),

                "exact_result": format_exact_value(
                    scale
                ),

                "result": safe_float(scale),

                "unit": f"{display_unit}/px",
            },

            "inverse_scale": {
                "formula": (
                    "Pixels per physical unit = 1 / Scale"
                ),

                "exact_result": format_exact_value(
                    1 / scale
                ),

                "result": safe_float(1 / scale),

                "unit": f"px/{display_unit}",
            },

            "area_scale": {
                "formula": (
                    "Area scale = Linear scale squared"
                ),

                "linear_scale": safe_float(scale),

                "exact_result": format_exact_value(
                    area_scale
                ),

                "result": safe_float(area_scale),

                "unit": f"{display_unit}²/px²",
            },
        },

        "warnings": [
            (
                "Calibration depends on the accuracy of "
                "the researcher-supplied reference measurement."
            ),
            (
                "Uniform physical scale and square pixels "
                "are assumed in both image dimensions."
            ),
            (
                "The reference must correspond to the "
                "same image and imaging conditions."
            ),
            (
                "Perspective distortion, optical distortion "
                "and unequal axis scaling are not corrected."
            ),
            (
                "Calibration uncertainty is not estimated."
            ),
            (
                "Exact fractions represent arithmetic on "
                "the supplied values, not guaranteed "
                "physical measurement accuracy."
            ),
        ],
    }


def extract_calibration_scale(calibration):
    """Recover the exact scale from a calibration record."""

    if (
        not isinstance(calibration, dict)
        or calibration.get("calibrated") is not True
    ):
        raise ValueError(
            "A valid scientific calibration is required."
        )

    try:
        numerator = calibration[
            "exact_scale_numerator"
        ]

        denominator = calibration[
            "exact_scale_denominator"
        ]

        for part in (numerator, denominator):

            if (
                not isinstance(part, str)
                or not part.isascii()
                or not part.isdigit()
                or len(part) > 300
            ):
                raise ValueError(
                    "Invalid exact calibration scale."
                )

        scale = Fraction(
            int(numerator),
            int(denominator),
        )

        unit = normalise_unit(
            calibration["unit"]
        )

    except (
        KeyError,
        ValueError,
        TypeError,
        ZeroDivisionError,
    ):
        raise ValueError(
            "Invalid scientific calibration record."
        ) from None

    if scale <= 0:
        raise ValueError(
            "Calibration scale must be positive."
        )

    return scale, unit


def convert_pixel_length(
    pixel_length,
    calibration,
    output_unit=None,
):
    """Convert a pixel distance into physical length."""

    pixels = validate_measurement(
        pixel_length,
        "Pixel length",
        allow_zero=True,
    )

    scale, source_unit = extract_calibration_scale(
        calibration
    )

    target_unit = (
        source_unit
        if output_unit is None
        else normalise_unit(output_unit)
    )

    unit_factor = (
        SUPPORTED_UNITS[source_unit]
        / SUPPORTED_UNITS[target_unit]
    )

    effective_scale = scale * unit_factor

    physical_length = pixels * effective_scale

    display_unit = UNIT_DISPLAY_NAMES[target_unit]

    return {
        "pixel_length": safe_float(pixels),

        "physical_length": safe_float(
            physical_length
        ),

        "unit": display_unit,

        "exact_result": format_exact_value(
            physical_length
        ),

        "mathematical_calculations": {

            "formula": (
                "Physical length = Pixel length "
                "* Calibration scale * Unit conversion factor"
            ),

            "pixel_length": safe_float(pixels),

            "calibration_scale": safe_float(scale),

            "unit_conversion_factor": safe_float(
                unit_factor
            ),

            "effective_scale": safe_float(
                effective_scale
            ),

            "exact_pixel_length": format_exact_value(
                pixels
            ),

            "exact_effective_scale": format_exact_value(
                effective_scale
            ),

            "exact_result": format_exact_value(
                physical_length
            ),

            "result": safe_float(physical_length),

            "unit": display_unit,
        },
    }


def convert_pixel_area(
    pixel_area,
    calibration,
    output_unit=None,
):
    """Convert square pixels into physical area."""

    area = validate_measurement(
        pixel_area,
        "Pixel area",
        allow_zero=True,
    )

    scale, source_unit = extract_calibration_scale(
        calibration
    )

    target_unit = (
        source_unit
        if output_unit is None
        else normalise_unit(output_unit)
    )

    unit_factor = (
        SUPPORTED_UNITS[source_unit]
        / SUPPORTED_UNITS[target_unit]
    )

    effective_scale = scale * unit_factor

    area_scale = effective_scale ** 2

    physical_area = area * area_scale

    display_unit = (
        f"{UNIT_DISPLAY_NAMES[target_unit]}²"
    )

    return {
        "pixel_area": safe_float(area),

        "physical_area": safe_float(
            physical_area
        ),

        "unit": display_unit,

        "exact_result": format_exact_value(
            physical_area
        ),

        "mathematical_calculations": {

            "formula": (
                "Physical area = Pixel area "
                "* (Calibration scale "
                "* Unit conversion factor)^2"
            ),

            "pixel_area": safe_float(area),

            "calibration_scale": safe_float(scale),

            "unit_conversion_factor": safe_float(
                unit_factor
            ),

            "effective_linear_scale": safe_float(
                effective_scale
            ),

            "effective_area_scale": safe_float(
                area_scale
            ),

            "exact_pixel_area": format_exact_value(
                area
            ),

            "exact_area_scale": format_exact_value(
                area_scale
            ),

            "exact_result": format_exact_value(
                physical_area
            ),

            "result": safe_float(physical_area),

            "unit": display_unit,
        },
    }
