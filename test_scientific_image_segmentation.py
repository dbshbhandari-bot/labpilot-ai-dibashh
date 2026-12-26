
import numpy as np
import pytest

from fractions import Fraction
from skimage.filters import threshold_otsu

from app.services.scientific_image_segmentation import (
    segment_scientific_image,
)


@pytest.fixture
def sample_image():
    return np.array(
        [
            [10, 20, 20, 10],
            [20, 200, 220, 20],
            [20, 210, 230, 20],
            [10, 20, 20, 10],
        ],
        dtype=np.uint8,
    )


def test_manual_bright_segmentation(sample_image):
    result = segment_scientific_image(
        sample_image,
        method="manual",
        threshold=100,
    )

    expected = np.array(
        [
            [0, 0, 0, 0],
            [0, 1, 1, 0],
            [0, 1, 1, 0],
            [0, 0, 0, 0],
        ],
        dtype=bool,
    )

    assert np.array_equal(result["binary_mask"], expected)
    assert result["foreground_pixels"] == 4
    assert result["background_pixels"] == 12
    assert result["foreground_percentage"] == 25
    assert result["background_percentage"] == 75


def test_automatic_otsu_segmentation(sample_image):
    result = segment_scientific_image(sample_image)

    assert result["threshold"] == 20
    assert result["foreground_pixels"] == 4
    assert result["foreground_percentage"] == 25


def test_dark_object_segmentation(sample_image):
    result = segment_scientific_image(
        sample_image,
        method="manual",
        threshold=100,
        polarity="dark",
    )

    assert result["foreground_pixels"] == 12
    assert result["foreground_percentage"] == 75


def test_threshold_boundary_classification():
    image = np.array(
        [[99, 100, 101]],
        dtype=np.uint8,
    )

    bright = segment_scientific_image(
        image,
        method="manual",
        threshold=100,
        polarity="bright",
    )

    dark = segment_scientific_image(
        image,
        method="manual",
        threshold=100,
        polarity="dark",
    )

    assert bright["binary_mask"].tolist() == [
        [False, False, True]
    ]

    assert dark["binary_mask"].tolist() == [
        [True, True, False]
    ]


def test_16bit_automatic_segmentation():
    image = np.array(
        [[1000, 2000], [50000, 60000]],
        dtype=np.uint16,
    )

    result = segment_scientific_image(image)

    assert result["threshold"] == 2000
    assert result["foreground_pixels"] == 2
    assert result["metadata"]["bit_depth"] == 16


def test_16bit_manual_segmentation():
    image = np.array(
        [[0, 1000], [50000, 65535]],
        dtype=np.uint16,
    )

    result = segment_scientific_image(
        image,
        method="manual",
        threshold=30000,
    )

    assert result["foreground_pixels"] == 2
    assert result["foreground_percentage"] == 50


@pytest.mark.parametrize(
    "channel,index",
    [
        ("red", 0),
        ("green", 1),
        ("blue", 2),
    ],
)
def test_rgb_channel_selection(channel, index):
    image = np.array(
        [
            [[200, 10, 30], [220, 20, 140]],
            [[10, 200, 50], [20, 220, 160]],
        ],
        dtype=np.uint8,
    )

    result = segment_scientific_image(
        image,
        method="manual",
        threshold=100,
        channel=channel,
    )

    assert result["selected_channel"] == channel

    assert np.array_equal(
        result["binary_mask"],
        image[:, :, index] > 100,
    )


def test_original_image_preservation(sample_image):
    original = sample_image.copy()

    segment_scientific_image(sample_image)

    assert np.array_equal(sample_image, original)
    assert sample_image.dtype == original.dtype


def test_binary_mask_properties(sample_image):
    result = segment_scientific_image(sample_image)

    mask = result["binary_mask"]

    assert mask.dtype == np.bool_
    assert mask.shape == sample_image.shape
    assert not np.shares_memory(mask, sample_image)


def test_constant_image_otsu_rejected():
    image = np.full(
        (10, 10),
        100,
        dtype=np.uint8,
    )

    with pytest.raises(
        ValueError,
        match="two distinct intensity levels",
    ):
        segment_scientific_image(image)


def test_empty_foreground_warning(sample_image):
    result = segment_scientific_image(
        sample_image,
        method="manual",
        threshold=255,
    )

    assert result["foreground_pixels"] == 0

    assert any(
        "No foreground pixels" in warning
        for warning in result["warnings"]
    )


def test_full_foreground_warning(sample_image):
    result = segment_scientific_image(
        sample_image,
        method="manual",
        threshold=0,
    )

    assert result["foreground_percentage"] == 100

    assert any(
        "entire image" in warning
        for warning in result["warnings"]
    )


@pytest.mark.parametrize(
    "threshold",
    [-1, 256],
)
def test_invalid_threshold_range(sample_image, threshold):
    with pytest.raises(
        ValueError,
        match="Threshold must be between",
    ):
        segment_scientific_image(
            sample_image,
            method="manual",
            threshold=threshold,
        )


@pytest.mark.parametrize(
    "threshold",
    [None, 10.5, "100", True],
)
def test_invalid_threshold_type(sample_image, threshold):
    with pytest.raises(
        ValueError,
        match="whole number",
    ):
        segment_scientific_image(
            sample_image,
            method="manual",
            threshold=threshold,
        )


def test_invalid_segmentation_method(sample_image):
    with pytest.raises(
        ValueError,
        match="method must be manual or otsu",
    ):
        segment_scientific_image(
            sample_image,
            method="unknown",
        )


def test_invalid_object_polarity(sample_image):
    with pytest.raises(
        ValueError,
        match="polarity must be bright or dark",
    ):
        segment_scientific_image(
            sample_image,
            polarity="unknown",
        )


def test_otsu_manual_threshold_conflict(sample_image):
    with pytest.raises(
        ValueError,
        match="Do not provide a manual threshold",
    ):
        segment_scientific_image(
            sample_image,
            method="otsu",
            threshold=100,
        )


def test_rgb_requires_explicit_channel():
    image = np.zeros(
        (2, 2, 3),
        dtype=np.uint8,
    )

    with pytest.raises(
        ValueError,
        match="explicit red, green or blue channel",
    ):
        segment_scientific_image(image)


def test_invalid_grayscale_channel(sample_image):
    with pytest.raises(
        ValueError,
        match="require the grayscale channel",
    ):
        segment_scientific_image(
            sample_image,
            channel="red",
        )


def test_empty_image_rejected():
    image = np.empty(
        (0, 0),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError, match="empty"):
        segment_scientific_image(image)


def test_floating_point_image_rejected():
    image = np.ones(
        (2, 2),
        dtype=np.float32,
    )

    with pytest.raises(
        ValueError,
        match="unsigned integers",
    ):
        segment_scientific_image(image)


def test_otsu_lowest_threshold_tie_breaking():
    image = np.array(
        [[0, 1, 2]],
        dtype=np.uint8,
    )

    result = segment_scientific_image(image)

    assert result["threshold"] == 0


def test_otsu_exact_mathematical_record():
    image = np.array(
        [[0, 0], [100, 100]],
        dtype=np.uint8,
    )

    result = segment_scientific_image(image)

    calculations = (
        result["mathematical_calculations"]
        ["threshold_selection"]
        ["otsu_calculations"]
    )

    assert calculations["lower_class_count"] == 2
    assert calculations["upper_class_count"] == 2

    assert calculations["lower_class_mean"] == 0
    assert calculations["upper_class_mean"] == 100

    assert calculations["lower_class_weight"] == 0.5
    assert calculations["upper_class_weight"] == 0.5

    assert calculations["between_class_variance"] == 2500

    exact_variance = Fraction(
        int(calculations["exact_variance_numerator"]),
        int(calculations["exact_variance_denominator"]),
    )

    assert exact_variance == Fraction(2500)


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16],
)
def test_otsu_agrees_with_scikit_image(dtype):
    rng = np.random.default_rng(42)

    maximum = int(np.iinfo(dtype).max)

    image = rng.integers(
        0,
        maximum + 1,
        size=(100, 100),
        dtype=dtype,
    )

    result = segment_scientific_image(image)

    reference_threshold = threshold_otsu(image)

    assert np.array_equal(
        result["binary_mask"],
        image > reference_threshold,
    )


def test_big_endian_16bit_segmentation():
    image = np.array(
        [[1000, 2000], [50000, 60000]],
        dtype=">u2",
    )

    result = segment_scientific_image(image)

    assert result["threshold"] == 2000
    assert result["foreground_pixels"] == 2


def test_foreground_mathematical_record(sample_image):
    result = segment_scientific_image(sample_image)

    calculations = (
        result["mathematical_calculations"]
        ["foreground_coverage"]
    )

    assert calculations["numerator"] == 4
    assert calculations["denominator"] == 16
    assert calculations["result"] == 25


def test_scientific_limitations(sample_image):
    result = segment_scientific_image(sample_image)

    warnings = " ".join(result["warnings"]).lower()

    assert "biological objects" in warnings
    assert "uneven illumination" in warnings
    assert "overlapping" in warnings
    assert "physical area" in warnings
    assert "reviewed" in warnings
