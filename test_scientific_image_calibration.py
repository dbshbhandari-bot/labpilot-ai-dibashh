
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from app.services import scientific_image_calibration as service


@pytest.fixture
def calibration():
    return service.calculate_scale_calibration(
        200, 100, "um"
    )


def test_scale_calibration(calibration):
    assert calibration["calibrated"] is True
    assert calibration["physical_units_per_pixel"] == 0.5


def test_inverse_scale(calibration):
    assert calibration["pixels_per_physical_unit"] == 2


def test_area_scale(calibration):
    assert calibration["physical_area_per_square_pixel"] == 0.25


def test_physical_length(calibration):
    result = service.convert_pixel_length(80, calibration)

    assert result["physical_length"] == 40
    assert result["unit"] == "\u00b5m"
    assert result["exact_result"] == "40"


def test_physical_area(calibration):
    result = service.convert_pixel_area(400, calibration)

    assert result["physical_area"] == 100
    assert result["unit"] == "\u00b5m\u00b2"
    assert result["exact_result"] == "100"


@pytest.mark.parametrize(
    "unit,expected",
    [
        ("nm", 40000),
        ("um", 40),
        ("mm", 0.04),
        ("cm", 0.004),
    ],
)
def test_length_unit_conversion(calibration, unit, expected):
    result = service.convert_pixel_length(
        80, calibration, output_unit=unit
    )

    assert result["physical_length"] == pytest.approx(
        expected, rel=1e-12, abs=0
    )


@pytest.mark.parametrize(
    "unit,expected",
    [
        ("nm", 100000000),
        ("um", 100),
        ("mm", 0.0001),
        ("cm", 0.000001),
    ],
)
def test_area_unit_conversion(calibration, unit, expected):
    result = service.convert_pixel_area(
        400, calibration, output_unit=unit
    )

    assert result["physical_area"] == pytest.approx(
        expected, rel=1e-12, abs=0
    )


@pytest.mark.parametrize(
    "unit",
    ["um", "\u00b5m", "\u03bcm", " UM "],
)
def test_micrometre_unit_normalisation(unit):
    result = service.calculate_scale_calibration(
        200, 100, unit
    )

    assert result["unit"] == "um"
    assert result["display_unit"] == "\u00b5m"


def test_centimetre_calibration():
    result = service.calculate_scale_calibration(
        100, 2, "cm"
    )

    length = service.convert_pixel_length(
        50, result, output_unit="mm"
    )

    assert length["physical_length"] == 10


def test_exact_fractional_scale():
    result = service.calculate_scale_calibration(
        3, 1, "mm"
    )

    assert result["exact_scale_numerator"] == "1"
    assert result["exact_scale_denominator"] == "3"


def test_exact_fractional_length():
    result = service.calculate_scale_calibration(
        3, 1, "mm"
    )

    length = service.convert_pixel_length(9, result)

    assert length["exact_result"] == "3"
    assert length["physical_length"] == 3


def test_exact_fractional_area():
    result = service.calculate_scale_calibration(
        3, 1, "mm"
    )

    area = service.convert_pixel_area(9, result)

    assert area["exact_result"] == "1"
    assert area["physical_area"] == 1


def test_exact_squared_unit_conversion(calibration):
    result = service.convert_pixel_area(
        400, calibration, output_unit="mm"
    )

    assert result["exact_result"] == "1/10000"


def test_decimal_input_precision():
    result = service.calculate_scale_calibration(
        Decimal("0.3"),
        Decimal("0.1"),
        "mm",
    )

    assert result["exact_scale_numerator"] == "1"
    assert result["exact_scale_denominator"] == "3"


def test_string_input_precision():
    result = service.calculate_scale_calibration(
        "0.3", "0.1", "mm"
    )

    assert result["exact_scale_numerator"] == "1"
    assert result["exact_scale_denominator"] == "3"


def test_numpy_numeric_inputs():
    result = service.calculate_scale_calibration(
        np.int64(200),
        np.float64(100),
        "um",
    )

    assert result["physical_units_per_pixel"] == 0.5


def test_fractional_pixel_measurement(calibration):
    result = service.convert_pixel_length(
        2.5, calibration
    )

    assert result["physical_length"] == 1.25
    assert result["exact_result"] == "5/4"


def test_zero_length(calibration):
    result = service.convert_pixel_length(
        0, calibration
    )

    assert result["physical_length"] == 0
    assert result["exact_result"] == "0"


def test_zero_area(calibration):
    result = service.convert_pixel_area(
        0, calibration
    )

    assert result["physical_area"] == 0
    assert result["exact_result"] == "0"


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        np.bool_(True),
        "invalid",
        None,
        [],
    ],
)
def test_invalid_reference_pixel_length(value):
    with pytest.raises(ValueError):
        service.calculate_scale_calibration(
            value, 100, "um"
        )


@pytest.mark.parametrize(
    "value",
    [0, -1, float("nan"), float("inf"), False],
)
def test_invalid_reference_physical_length(value):
    with pytest.raises(ValueError):
        service.calculate_scale_calibration(
            200, value, "um"
        )


@pytest.mark.parametrize(
    "unit",
    ["m", "kg", "pixels", "", None],
)
def test_unsupported_calibration_unit(unit):
    with pytest.raises(ValueError, match="Measurement unit"):
        service.calculate_scale_calibration(
            200, 100, unit
        )


@pytest.mark.parametrize(
    "value",
    [-1, float("nan"), float("inf"), True],
)
def test_invalid_pixel_length(calibration, value):
    with pytest.raises(ValueError):
        service.convert_pixel_length(
            value, calibration
        )


@pytest.mark.parametrize(
    "value",
    [-1, float("nan"), float("inf"), True],
)
def test_invalid_pixel_area(calibration, value):
    with pytest.raises(ValueError):
        service.convert_pixel_area(
            value, calibration
        )


def test_invalid_output_unit(calibration):
    with pytest.raises(ValueError):
        service.convert_pixel_length(
            80, calibration, output_unit="kg"
        )


@pytest.mark.parametrize(
    "record",
    [None, {}, {"calibrated": False}],
)
def test_missing_calibration_record(record):
    with pytest.raises(ValueError):
        service.convert_pixel_length(80, record)


@pytest.mark.parametrize(
    "field,value",
    [
        ("exact_scale_numerator", "0"),
        ("exact_scale_numerator", "-1"),
        ("exact_scale_numerator", "invalid"),
        ("exact_scale_denominator", "0"),
        ("exact_scale_denominator", "invalid"),
        ("unit", "kg"),
    ],
)
def test_invalid_calibration_record(
    calibration, field, value
):
    calibration[field] = value

    with pytest.raises(ValueError):
        service.convert_pixel_length(
            80, calibration
        )


@pytest.mark.parametrize(
    "value",
    ["1e101", "1e-101", "1." + "2" * 101],
)
def test_numerical_input_limits(value):
    with pytest.raises(ValueError, match="numerical limits"):
        service.calculate_scale_calibration(
            value, 100, "um"
        )


def test_overflow_protection():
    with pytest.raises(ValueError):
        service.safe_float(
            Fraction(10 ** 400)
        )


def test_underflow_protection():
    with pytest.raises(ValueError):
        service.safe_float(
            Fraction(1, 10 ** 400)
        )


def test_scale_mathematical_record(calibration):
    record = calibration[
        "mathematical_calculations"
    ]["scale_factor"]

    assert record["numerator"] == 100
    assert record["denominator"] == 200
    assert record["exact_result"] == "1/2"
    assert record["result"] == 0.5


def test_length_mathematical_record(calibration):
    result = service.convert_pixel_length(
        80, calibration
    )

    record = result["mathematical_calculations"]

    assert record["pixel_length"] == 80
    assert record["calibration_scale"] == 0.5
    assert record["unit_conversion_factor"] == 1
    assert record["result"] == 40


def test_area_mathematical_record(calibration):
    result = service.convert_pixel_area(
        400, calibration
    )

    record = result["mathematical_calculations"]

    assert record["pixel_area"] == 400
    assert record["effective_linear_scale"] == 0.5
    assert record["effective_area_scale"] == 0.25
    assert record["result"] == 100


def test_calibration_preservation(calibration):
    original = deepcopy(calibration)

    service.convert_pixel_length(80, calibration)
    service.convert_pixel_area(400, calibration)

    assert calibration == original


def test_scientific_calibration_limitations(calibration):
    warnings = " ".join(
        calibration["warnings"]
    ).lower()

    assert "square pixels" in warnings
    assert "distortion" in warnings
    assert "uncertainty" in warnings
    assert "researcher-supplied" in warnings
    assert "physical measurement accuracy" in warnings


def test_independent_fraction_calculation():
    calibration = service.calculate_scale_calibration(
        "7.5", "2.3", "mm"
    )

    expected_scale = Fraction("2.3") / Fraction("7.5")

    expected_area = (
        Fraction(123)
        * expected_scale ** 2
    )

    result = service.convert_pixel_area(
        123, calibration
    )

    assert Fraction(
        result["exact_result"]
    ) == expected_area
