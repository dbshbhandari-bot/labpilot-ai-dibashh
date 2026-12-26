
from fractions import Fraction

import numpy as np
import pytest

from app.services import scientific_image_statistics as service


def get_statistics(image):
    result = service.calculate_image_statistics(image)
    return result["channel_statistics"][0]


def test_grayscale_intensity_statistics():
    image = np.array(
        [[10, 20], [30, 40]],
        dtype=np.uint8,
    )

    stats = get_statistics(image)

    assert stats["pixel_count"] == 4
    assert stats["minimum_intensity"] == 10
    assert stats["maximum_intensity"] == 40
    assert stats["mean_intensity"] == 25
    assert stats["median_intensity"] == 25
    assert stats["population_variance"] == 125
    assert stats["population_standard_deviation"] == pytest.approx(
        np.sqrt(125)
    )
    assert stats["intensity_range"] == 30
    assert stats["rms_contrast"] == pytest.approx(
        np.sqrt(125)
    )


def test_16bit_scientific_precision():
    image = np.array(
        [[0, 1024], [32768, 65535]],
        dtype=np.uint16,
    )

    stats = get_statistics(image)

    assert stats["bit_depth"] == 16
    assert stats["minimum_intensity"] == 0
    assert stats["maximum_intensity"] == 65535
    assert stats["mean_intensity"] == 24831.75
    assert stats["median_intensity"] == 16896
    assert stats["intensity_range"] == 65535


def test_rgb_channel_statistics():
    image = np.array(
        [
            [[10, 20, 30], [20, 40, 60]],
            [[30, 60, 90], [40, 80, 120]],
        ],
        dtype=np.uint8,
    )

    result = service.calculate_image_statistics(image)

    red, green, blue = result["channel_statistics"]

    assert red["channel"] == "Red"
    assert green["channel"] == "Green"
    assert blue["channel"] == "Blue"

    assert red["mean_intensity"] == 25
    assert green["mean_intensity"] == 50
    assert blue["mean_intensity"] == 75

    assert red["population_variance"] == 125
    assert green["population_variance"] == 500
    assert blue["population_variance"] == 1125


def test_constant_intensity_image():
    image = np.full(
        (10, 10),
        150,
        dtype=np.uint8,
    )

    stats = get_statistics(image)

    assert stats["mean_intensity"] == 150
    assert stats["median_intensity"] == 150
    assert stats["population_variance"] == 0
    assert stats["population_standard_deviation"] == 0
    assert stats["intensity_range"] == 0
    assert stats["rms_contrast"] == 0


def test_single_pixel_image():
    image = np.array([[42]], dtype=np.uint8)

    stats = get_statistics(image)

    assert stats["pixel_count"] == 1
    assert stats["mean_intensity"] == 42
    assert stats["median_intensity"] == 42
    assert stats["population_variance"] == 0


def test_odd_number_of_pixels_median():
    image = np.array(
        [[100, 10, 50]],
        dtype=np.uint8,
    )

    stats = get_statistics(image)

    assert stats["median_intensity"] == 50


def test_fractional_median():
    image = np.array(
        [[10, 11]],
        dtype=np.uint8,
    )

    stats = get_statistics(image)

    assert stats["median_intensity"] == 10.5

    assert (
        stats["mathematical_calculations"]
        ["median"]["exact_result"]
        == "21/2"
    )


def test_exact_fractional_mean_and_variance():
    image = np.array(
        [[0, 0, 1]],
        dtype=np.uint8,
    )

    stats = get_statistics(image)
    calculations = stats["mathematical_calculations"]

    assert calculations["mean"]["exact_result"] == "1/3"

    assert (
        calculations["population_variance"]["exact_result"]
        == "2/9"
    )

    assert stats["mean_intensity"] == pytest.approx(1 / 3)

    assert stats["population_variance"] == pytest.approx(2 / 9)


def test_histogram_frequencies():
    image = np.array(
        [[0, 10, 10], [20, 20, 20]],
        dtype=np.uint8,
    )

    stats = get_statistics(image)

    assert stats["histogram"] == [
        {"intensity": 0, "frequency": 1},
        {"intensity": 10, "frequency": 2},
        {"intensity": 20, "frequency": 3},
    ]

    assert sum(
        item["frequency"]
        for item in stats["histogram"]
    ) == stats["pixel_count"]


@pytest.mark.parametrize(
    "dtype, maximum",
    [
        (np.uint8, 255),
        (np.uint16, 65535),
    ],
)
def test_intensity_boundary_percentages(dtype, maximum):
    image = np.array(
        [[0, 0], [maximum, maximum]],
        dtype=dtype,
    )

    stats = get_statistics(image)

    assert stats["zero_value_pixels"] == 2
    assert stats["maximum_value_pixels"] == 2
    assert stats["zero_value_percentage"] == 50
    assert stats["maximum_value_percentage"] == 50


def test_original_image_is_not_modified():
    image = np.array(
        [[0, 1024], [32768, 65535]],
        dtype=np.uint16,
    )

    original = image.copy()

    service.calculate_image_statistics(image)

    assert np.array_equal(image, original)
    assert image.dtype == original.dtype


def test_large_integer_accumulation():
    image = np.full(
        (1000, 1000),
        65535,
        dtype=np.uint16,
    )

    stats = get_statistics(image)
    calculations = stats["mathematical_calculations"]

    assert calculations["intensity_sum"] == (
        65535 * 1_000_000
    )

    assert calculations["squared_intensity_sum"] == (
        65535 ** 2 * 1_000_000
    )

    assert stats["mean_intensity"] == 65535
    assert stats["population_variance"] == 0


def test_high_intensity_small_variation():
    image = np.array(
        [[65534, 65535]],
        dtype=np.uint16,
    )

    stats = get_statistics(image)

    assert stats["mean_intensity"] == 65534.5
    assert stats["population_variance"] == 0.25
    assert stats["population_standard_deviation"] == 0.5


def test_big_endian_16bit_image():
    image = np.array(
        [[0, 1024], [32768, 65535]],
        dtype=">u2",
    )

    stats = get_statistics(image)

    assert stats["mean_intensity"] == 24831.75
    assert stats["maximum_intensity"] == 65535


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16],
)
def test_statistics_agree_with_numpy(dtype):
    rng = np.random.default_rng(42)

    maximum = np.iinfo(dtype).max

    image = rng.integers(
        0,
        int(maximum) + 1,
        size=(50, 50),
        dtype=dtype,
    )

    stats = get_statistics(image)

    assert stats["mean_intensity"] == pytest.approx(
        np.mean(image)
    )

    assert stats["median_intensity"] == pytest.approx(
        np.median(image)
    )

    assert stats["population_variance"] == pytest.approx(
        np.var(image, ddof=0)
    )

    assert stats["population_standard_deviation"] == pytest.approx(
        np.std(image, ddof=0)
    )


def test_exact_mathematical_record():
    image = np.array(
        [[10, 20], [30, 40]],
        dtype=np.uint8,
    )

    stats = get_statistics(image)
    calculations = stats["mathematical_calculations"]

    assert calculations["intensity_sum"] == 100
    assert calculations["squared_intensity_sum"] == 3000

    variance = calculations["population_variance"]

    assert variance["numerator"] == 2000
    assert variance["denominator"] == 16

    assert Fraction(
        variance["numerator"],
        variance["denominator"],
    ) == Fraction(125)


def test_non_numpy_input_rejected():
    with pytest.raises(ValueError, match="NumPy array"):
        service.calculate_image_statistics([[10, 20]])


def test_empty_image_rejected():
    image = np.empty((0, 0), dtype=np.uint8)

    with pytest.raises(ValueError, match="empty"):
        service.calculate_image_statistics(image)


@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float64, np.int16, np.bool_],
)
def test_unsupported_data_type_rejected(dtype):
    image = np.ones((2, 2), dtype=dtype)

    with pytest.raises(ValueError, match="unsigned integers"):
        service.calculate_image_statistics(image)


def test_unsupported_bit_depth_rejected():
    image = np.ones((2, 2), dtype=np.uint32)

    with pytest.raises(ValueError, match="8-bit and 16-bit"):
        service.calculate_image_statistics(image)


@pytest.mark.parametrize(
    "shape",
    [(10,), (2, 2, 1), (2, 2, 4), (2, 2, 3, 1)],
)
def test_unsupported_image_shape_rejected(shape):
    image = np.zeros(shape, dtype=np.uint8)

    with pytest.raises(ValueError, match="grayscale and RGB"):
        service.calculate_image_statistics(image)


def test_16bit_rgb_rejected():
    image = np.zeros(
        (2, 2, 3),
        dtype=np.uint16,
    )

    with pytest.raises(ValueError, match="16-bit RGB"):
        service.calculate_image_statistics(image)


def test_pixel_limit_enforced(monkeypatch):
    monkeypatch.setattr(
        service,
        "MAX_IMAGE_PIXELS",
        100,
    )

    image = np.zeros(
        (11, 10),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError, match="image limits"):
        service.calculate_image_statistics(image)


def test_dimension_limit_enforced(monkeypatch):
    monkeypatch.setattr(
        service,
        "MAX_IMAGE_DIMENSION",
        20,
    )

    image = np.zeros(
        (21, 2),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError, match="image limits"):
        service.calculate_image_statistics(image)


def test_scientific_limitations_provided():
    image = np.zeros((2, 2), dtype=np.uint8)

    result = service.calculate_image_statistics(image)

    warnings = " ".join(result["warnings"]).lower()

    assert "concentration" in warnings
    assert "saturation" in warnings
    assert "biological replicate" in warnings
    assert "approximate" in warnings
