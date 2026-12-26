
import math
from copy import deepcopy

import numpy as np
import pytest

from app.services.scientific_image_morphology import (
    analyse_scientific_morphology,
    calculate_object_perimeter,
)

from app.services.scientific_image_calibration import (
    calculate_scale_calibration,
)


@pytest.fixture
def rectangle_mask():
    mask = np.zeros((12, 12), dtype=bool)
    mask[2:4, 2:5] = True
    return mask


@pytest.fixture
def rectangle_result(rectangle_mask):
    return analyse_scientific_morphology(
        rectangle_mask
    )


@pytest.fixture
def rectangle_object(rectangle_result):
    return rectangle_result["objects"][0]


@pytest.fixture
def calibration():
    return calculate_scale_calibration(
        200, 100, "um"
    )


def test_object_count(rectangle_result):
    assert rectangle_result["morphology_object_count"] == 1
    assert rectangle_result["accepted_object_count"] == 1


def test_object_area(rectangle_object):
    assert rectangle_object["area_pixels"] == 6


def test_object_perimeter(rectangle_object):
    assert rectangle_object["perimeter_pixels"] == 10


def test_equivalent_diameter(rectangle_object):
    expected = 2 * math.sqrt(6 / math.pi)

    assert rectangle_object[
        "equivalent_diameter_pixels"
    ] == pytest.approx(expected)


def test_circularity(rectangle_object):
    expected = 24 * math.pi / 100

    assert rectangle_object[
        "circularity"
    ] == pytest.approx(expected)


def test_aspect_ratio(rectangle_object):
    assert rectangle_object["aspect_ratio"] == 1.5


def test_extent(rectangle_object):
    assert rectangle_object["extent"] == 1.0


@pytest.mark.parametrize(
    "height,width",
    [
        (1, 1),
        (1, 5),
        (2, 3),
        (4, 4),
        (5, 10),
        (10, 5),
        (20, 20),
    ],
)
def test_rectangular_geometry(height, width):
    mask = np.zeros(
        (height + 4, width + 4),
        dtype=bool,
    )

    mask[
        2:height + 2,
        2:width + 2,
    ] = True

    result = analyse_scientific_morphology(mask)
    obj = result["objects"][0]

    assert obj["area_pixels"] == height * width

    assert obj["perimeter_pixels"] == (
        2 * (height + width)
    )

    assert obj["aspect_ratio"] == pytest.approx(
        width / height
    )

    assert obj["extent"] == 1.0


def test_calibrated_area(
    rectangle_mask, calibration
):
    result = analyse_scientific_morphology(
        rectangle_mask,
        calibration=calibration,
    )

    measurements = result["objects"][0][
        "calibrated_measurements"
    ]

    assert measurements["area"]["physical_area"] == 1.5

    assert measurements["area"]["unit"] == (
        "\u00b5m\u00b2"
    )


def test_calibrated_perimeter(
    rectangle_mask, calibration
):
    result = analyse_scientific_morphology(
        rectangle_mask,
        calibration=calibration,
    )

    measurements = result["objects"][0][
        "calibrated_measurements"
    ]

    assert measurements["perimeter"][
        "physical_length"
    ] == 5

    assert measurements["perimeter"][
        "unit"
    ] == "\u00b5m"


def test_calibrated_equivalent_diameter(
    rectangle_mask, calibration
):
    result = analyse_scientific_morphology(
        rectangle_mask,
        calibration=calibration,
    )

    measurements = result["objects"][0][
        "calibrated_measurements"
    ]

    expected = math.sqrt(6 / math.pi)

    assert measurements["equivalent_diameter"][
        "physical_length"
    ] == pytest.approx(expected)


def test_calibrated_bounding_box(
    rectangle_mask, calibration
):
    result = analyse_scientific_morphology(
        rectangle_mask,
        calibration=calibration,
    )

    measurements = result["objects"][0][
        "calibrated_measurements"
    ]

    assert measurements["bounding_box_width"][
        "physical_length"
    ] == 1.5

    assert measurements["bounding_box_height"][
        "physical_length"
    ] == 1.0


def test_uncalibrated_measurements(
    rectangle_result, rectangle_object
):
    assert rectangle_result["scale_calibrated"] is False

    assert rectangle_object[
        "calibrated_measurements"
    ] is None


def test_single_pixel():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True

    result = analyse_scientific_morphology(mask)
    obj = result["objects"][0]

    assert obj["area_pixels"] == 1
    assert obj["perimeter_pixels"] == 4
    assert obj["aspect_ratio"] == 1
    assert obj["extent"] == 1

    assert obj["circularity"] == pytest.approx(
        math.pi / 4
    )


def test_internal_hole():
    mask = np.zeros((7, 7), dtype=bool)

    mask[2:5, 2:5] = True
    mask[3, 3] = False

    result = analyse_scientific_morphology(mask)
    obj = result["objects"][0]

    assert obj["area_pixels"] == 8
    assert obj["perimeter_pixels"] == 16

    assert obj["extent"] == pytest.approx(
        8 / 9
    )


def test_irregular_l_shape():
    mask = np.zeros((6, 6), dtype=bool)

    mask[1:4, 1] = True
    mask[3, 1:4] = True

    result = analyse_scientific_morphology(mask)
    obj = result["objects"][0]

    assert obj["area_pixels"] == 5
    assert obj["perimeter_pixels"] == 12
    assert obj["aspect_ratio"] == 1

    assert obj["extent"] == pytest.approx(
        5 / 9
    )


def test_diagonal_eight_connectivity():
    mask = np.zeros((5, 5), dtype=bool)

    mask[1, 1] = True
    mask[2, 2] = True

    result = analyse_scientific_morphology(
        mask,
        connectivity=8,
    )

    assert result["morphology_object_count"] == 1

    obj = result["objects"][0]

    assert obj["area_pixels"] == 2
    assert obj["perimeter_pixels"] == 8


def test_diagonal_four_connectivity():
    mask = np.zeros((5, 5), dtype=bool)

    mask[1, 1] = True
    mask[2, 2] = True

    result = analyse_scientific_morphology(
        mask,
        connectivity=4,
    )

    assert result["morphology_object_count"] == 2

    for obj in result["objects"]:
        assert obj["area_pixels"] == 1
        assert obj["perimeter_pixels"] == 4


def test_minimum_area_filter():
    mask = np.zeros((12, 12), dtype=bool)

    mask[1, 1] = True
    mask[5:8, 5:8] = True

    result = analyse_scientific_morphology(
        mask,
        minimum_area=2,
    )

    assert result["detected_object_count"] == 2
    assert result["accepted_object_count"] == 1
    assert result["excluded_object_count"] == 1

    assert result["objects"][0]["area_pixels"] == 9


def test_maximum_area_filter():
    mask = np.zeros((12, 12), dtype=bool)

    mask[1:3, 1:3] = True
    mask[5:8, 5:8] = True

    result = analyse_scientific_morphology(
        mask,
        maximum_area=4,
    )

    assert result["accepted_object_count"] == 1
    assert result["excluded_object_count"] == 1

    assert result["objects"][0]["area_pixels"] == 4


def test_border_exclusion():
    mask = np.zeros((8, 8), dtype=bool)

    mask[0:2, 0:2] = True
    mask[4:6, 4:6] = True

    result = analyse_scientific_morphology(
        mask,
        exclude_border_objects=True,
    )

    assert result["accepted_object_count"] == 1
    assert result["excluded_object_count"] == 1

    assert result["objects"][0][
        "touches_border"
    ] is False


def test_border_warning():
    mask = np.zeros((5, 5), dtype=bool)
    mask[0:2, 0:2] = True

    result = analyse_scientific_morphology(mask)
    obj = result["objects"][0]

    assert obj["touches_border"] is True

    assert any(
        "image boundary" in warning
        for warning in obj["warnings"]
    )


def test_small_object_warning():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True

    result = analyse_scientific_morphology(mask)

    assert any(
        "fewer than 10 pixels" in warning
        for warning in result["objects"][0]["warnings"]
    )


def test_empty_foreground():
    mask = np.zeros((5, 5), dtype=bool)

    result = analyse_scientific_morphology(mask)

    assert result["morphology_object_count"] == 0
    assert result["objects"] == []


def test_full_foreground():
    mask = np.ones((5, 5), dtype=bool)

    result = analyse_scientific_morphology(mask)
    obj = result["objects"][0]

    assert obj["area_pixels"] == 25
    assert obj["perimeter_pixels"] == 20
    assert obj["touches_border"] is True


def test_all_objects_excluded():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True

    result = analyse_scientific_morphology(
        mask,
        minimum_area=2,
    )

    assert result["accepted_object_count"] == 0
    assert result["excluded_object_count"] == 1
    assert result["objects"] == []


@pytest.mark.parametrize(
    "mask",
    [
        [],
        np.zeros((0, 0), dtype=bool),
        np.zeros((5, 5), dtype=np.uint8),
        np.zeros((5, 5, 3), dtype=bool),
    ],
)
def test_invalid_binary_mask(mask):
    with pytest.raises(ValueError):
        analyse_scientific_morphology(mask)


@pytest.mark.parametrize(
    "connectivity",
    [0, 3, 6, 9, True],
)
def test_invalid_connectivity(
    rectangle_mask, connectivity
):
    with pytest.raises(ValueError):
        analyse_scientific_morphology(
            rectangle_mask,
            connectivity=connectivity,
        )


@pytest.mark.parametrize(
    "calibration",
    [{}, {"calibrated": False}],
)
def test_invalid_calibration(
    rectangle_mask, calibration
):
    with pytest.raises(ValueError):
        analyse_scientific_morphology(
            rectangle_mask,
            calibration=calibration,
        )


def test_perimeter_calculation_record(
    rectangle_object
):
    record = rectangle_object[
        "mathematical_calculations"
    ]["perimeter"]

    assert record["top_edges"] == 3
    assert record["bottom_edges"] == 3
    assert record["left_edges"] == 2
    assert record["right_edges"] == 2
    assert record["result"] == 10


def test_diameter_calculation_record(
    rectangle_object
):
    record = rectangle_object[
        "mathematical_calculations"
    ]["equivalent_diameter"]

    assert record["area"] == 6

    assert record[
        "area_divided_by_pi"
    ] == pytest.approx(6 / math.pi)

    assert record["result"] == pytest.approx(
        2 * math.sqrt(6 / math.pi)
    )


def test_circularity_calculation_record(
    rectangle_object
):
    record = rectangle_object[
        "mathematical_calculations"
    ]["circularity"]

    assert record["area"] == 6
    assert record["perimeter"] == 10

    assert record["numerator"] == pytest.approx(
        24 * math.pi
    )

    assert record["denominator"] == 100


def test_extent_calculation_record(
    rectangle_object
):
    record = rectangle_object[
        "mathematical_calculations"
    ]["extent"]

    assert record["object_area"] == 6
    assert record["bounding_box_area"] == 6
    assert record["result"] == 1


def test_original_mask_preservation(
    rectangle_mask
):
    original = rectangle_mask.copy()

    analyse_scientific_morphology(
        rectangle_mask
    )

    assert np.array_equal(
        rectangle_mask, original
    )


def test_calibration_preservation(
    rectangle_mask, calibration
):
    original = deepcopy(calibration)

    analyse_scientific_morphology(
        rectangle_mask,
        calibration=calibration,
    )

    assert calibration == original


def test_researcher_review_required(
    rectangle_result
):
    assert rectangle_result[
        "review_required"
    ] is True


def test_scientific_limitations(
    rectangle_result
):
    warnings = " ".join(
        rectangle_result["warnings"]
    ).lower()

    assert "orientation-dependent" in warnings
    assert "image resolution" in warnings
    assert "researcher review" in warnings
    assert "hypothetical" in warnings
    assert "internal holes" in warnings


def test_independent_perimeter_verification():
    rng = np.random.default_rng(42)

    for _ in range(20):

        mask = rng.random((10, 10)) > 0.5

        expected = 0

        height, width = mask.shape

        for y in range(height):
            for x in range(width):

                if not mask[y, x]:
                    continue

                for dy, dx in [
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                ]:

                    ny = y + dy
                    nx = x + dx

                    if not (
                        0 <= ny < height
                        and 0 <= nx < width
                    ):
                        expected += 1

                    elif not mask[ny, nx]:
                        expected += 1

        result = calculate_object_perimeter(
            mask
        )

        assert result[
            "perimeter_pixels"
        ] == expected


def test_calibration_preserves_shape_ratios(
    rectangle_mask, calibration
):
    uncalibrated = analyse_scientific_morphology(
        rectangle_mask
    )["objects"][0]

    calibrated = analyse_scientific_morphology(
        rectangle_mask,
        calibration=calibration,
    )["objects"][0]

    for measurement in [
        "circularity",
        "aspect_ratio",
        "extent",
    ]:

        assert calibrated[measurement] == (
            uncalibrated[measurement]
        )
