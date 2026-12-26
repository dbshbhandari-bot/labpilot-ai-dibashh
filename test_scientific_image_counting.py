
import numpy as np
import pytest

from skimage.measure import label, regionprops

from app.services import scientific_image_counting as service


@pytest.fixture
def sample_mask():
    mask = np.zeros((12, 12), dtype=bool)

    mask[1:3, 1:3] = True
    mask[5:8, 5:8] = True
    mask[9, 9] = True

    return mask


def test_automatic_object_counting(sample_mask):
    result = service.count_scientific_objects(sample_mask)

    assert result["detected_object_count"] == 3
    assert result["accepted_object_count"] == 3
    assert result["excluded_object_count"] == 0
    assert result["foreground_pixels"] == 14


def test_minimum_area_filtering(sample_mask):
    result = service.count_scientific_objects(
        sample_mask,
        minimum_area=2,
    )

    assert result["accepted_object_count"] == 2
    assert result["excluded_object_count"] == 1
    assert result["accepted_area_pixels"] == 13
    assert result["excluded_area_pixels"] == 1

    assert (
        "Below minimum object area"
        in result["excluded_objects"][0]["exclusion_reasons"]
    )


def test_maximum_area_filtering(sample_mask):
    result = service.count_scientific_objects(
        sample_mask,
        maximum_area=5,
    )

    assert result["accepted_object_count"] == 2
    assert result["excluded_object_count"] == 1
    assert result["accepted_area_pixels"] == 5
    assert result["excluded_area_pixels"] == 9


def test_combined_area_filtering(sample_mask):
    result = service.count_scientific_objects(
        sample_mask,
        minimum_area=2,
        maximum_area=5,
    )

    assert result["accepted_object_count"] == 1
    assert result["excluded_object_count"] == 2
    assert result["accepted_area_pixels"] == 4


def test_inclusive_area_boundaries(sample_mask):
    result = service.count_scientific_objects(
        sample_mask,
        minimum_area=4,
        maximum_area=4,
    )

    assert result["accepted_object_count"] == 1
    assert result["accepted_objects"][0]["area_pixels"] == 4


def test_centroid_calculation(sample_mask):
    result = service.count_scientific_objects(sample_mask)

    first = result["accepted_objects"][0]

    assert first["centroid"]["x"] == 1.5
    assert first["centroid"]["y"] == 1.5


def test_asymmetric_centroid_coordinates():
    mask = np.zeros((10, 10), dtype=bool)

    mask[2, 5] = True
    mask[2, 6] = True
    mask[3, 5] = True

    result = service.count_scientific_objects(mask)

    centroid = result["accepted_objects"][0]["centroid"]

    assert centroid["x"] == pytest.approx(16 / 3)
    assert centroid["y"] == pytest.approx(7 / 3)


def test_bounding_box_calculation(sample_mask):
    result = service.count_scientific_objects(sample_mask)

    box = result["accepted_objects"][0]["bounding_box"]

    assert box["x_min"] == 1
    assert box["y_min"] == 1
    assert box["x_max_exclusive"] == 3
    assert box["y_max_exclusive"] == 3
    assert box["width_pixels"] == 2
    assert box["height_pixels"] == 2


@pytest.mark.parametrize(
    "connectivity,expected_count",
    [(4, 2), (8, 1)],
)
def test_connectivity(connectivity, expected_count):
    mask = np.array(
        [[1, 0], [0, 1]],
        dtype=bool,
    )

    result = service.count_scientific_objects(
        mask,
        connectivity=connectivity,
    )

    assert result["accepted_object_count"] == expected_count


def test_border_object_detection():
    mask = np.zeros((10, 10), dtype=bool)

    mask[0:2, 0:2] = True
    mask[4:6, 4:6] = True

    result = service.count_scientific_objects(mask)

    assert result["border_object_count"] == 1
    assert result["accepted_object_count"] == 2
    assert result["accepted_objects"][0]["touches_border"]


def test_border_object_exclusion():
    mask = np.zeros((10, 10), dtype=bool)

    mask[0:2, 0:2] = True
    mask[4:6, 4:6] = True

    result = service.count_scientific_objects(
        mask,
        exclude_border_objects=True,
    )

    assert result["accepted_object_count"] == 1
    assert result["excluded_object_count"] == 1

    assert (
        "Touches image boundary"
        in result["excluded_objects"][0]["exclusion_reasons"]
    )


def test_multiple_exclusion_reasons():
    mask = np.zeros((10, 10), dtype=bool)
    mask[0, 0] = True

    result = service.count_scientific_objects(
        mask,
        minimum_area=2,
        exclude_border_objects=True,
    )

    assert result["excluded_object_count"] == 1

    reasons = result["excluded_objects"][0]["exclusion_reasons"]

    assert len(reasons) == 2
    assert "Below minimum object area" in reasons
    assert "Touches image boundary" in reasons


def test_empty_foreground():
    mask = np.zeros((10, 10), dtype=bool)

    result = service.count_scientific_objects(mask)

    assert result["detected_object_count"] == 0
    assert result["accepted_object_count"] == 0
    assert result["foreground_pixels"] == 0
    assert result["accepted_objects"] == []


def test_full_foreground():
    mask = np.ones((10, 10), dtype=bool)

    result = service.count_scientific_objects(mask)

    assert result["accepted_object_count"] == 1
    assert result["accepted_area_pixels"] == 100
    assert result["accepted_area_percentage"] == 100

    assert any(
        "entire image is foreground" in warning
        for warning in result["warnings"]
    )


def test_all_objects_excluded(sample_mask):
    result = service.count_scientific_objects(
        sample_mask,
        minimum_area=10,
    )

    assert result["accepted_object_count"] == 0
    assert result["excluded_object_count"] == 3

    assert any(
        "All detected objects were excluded" in warning
        for warning in result["warnings"]
    )


def test_original_mask_preserved(sample_mask):
    original = sample_mask.copy()

    service.count_scientific_objects(sample_mask)

    assert np.array_equal(sample_mask, original)


def test_labelled_image_consistency(sample_mask):
    result = service.count_scientific_objects(sample_mask)

    labels = result["labelled_image"]

    assert labels.shape == sample_mask.shape

    assert np.array_equal(
        labels > 0,
        sample_mask,
    )

    assert set(np.unique(labels)) == {0, 1, 2, 3}


def test_unique_object_identifiers(sample_mask):
    result = service.count_scientific_objects(
        sample_mask,
        minimum_area=2,
    )

    objects = (
        result["accepted_objects"]
        + result["excluded_objects"]
    )

    identifiers = [
        item["object_id"]
        for item in objects
    ]

    assert len(identifiers) == len(set(identifiers))


def test_count_mathematical_record(sample_mask):
    result = service.count_scientific_objects(
        sample_mask,
        minimum_area=2,
    )

    record = (
        result["mathematical_calculations"]["object_count"]
    )

    assert record["detected_count"] == 3
    assert record["excluded_count"] == 1
    assert record["result"] == 2


def test_area_mathematical_consistency(sample_mask):
    result = service.count_scientific_objects(
        sample_mask,
        minimum_area=2,
    )

    record = (
        result["mathematical_calculations"]["area_consistency"]
    )

    assert record["accepted_area"] == 13
    assert record["excluded_area"] == 1
    assert record["result"] == 14

    assert result["accepted_area_percentage"] == pytest.approx(
        13 / 144 * 100
    )


def test_centroid_mathematical_record(sample_mask):
    result = service.count_scientific_objects(sample_mask)

    calculations = (
        result["accepted_objects"][0]
        ["mathematical_calculations"]
    )

    assert calculations["centroid_x"]["numerator"] == 6
    assert calculations["centroid_x"]["denominator"] == 4
    assert calculations["centroid_x"]["result"] == 1.5

    assert calculations["centroid_y"]["numerator"] == 6
    assert calculations["centroid_y"]["denominator"] == 4


@pytest.mark.parametrize(
    "connectivity,reference_connectivity",
    [(4, 1), (8, 2)],
)
def test_agreement_with_scikit_image(
    connectivity,
    reference_connectivity,
):
    rng = np.random.default_rng(42)

    mask = rng.random((50, 50)) > 0.8

    result = service.count_scientific_objects(
        mask,
        connectivity=connectivity,
    )

    reference_labels = label(
        mask,
        connectivity=reference_connectivity,
    )

    reference_objects = regionprops(reference_labels)

    assert result["accepted_object_count"] == len(
        reference_objects
    )

    reference_by_pixels = {
        frozenset(map(tuple, obj.coords)): obj
        for obj in reference_objects
    }

    for obj in result["accepted_objects"]:

        coordinates = np.argwhere(
            result["labelled_image"] == obj["object_id"]
        )

        reference = reference_by_pixels[
            frozenset(map(tuple, coordinates))
        ]

        assert obj["area_pixels"] == reference.area

        assert obj["centroid"]["x"] == pytest.approx(
            reference.centroid[1]
        )

        assert obj["centroid"]["y"] == pytest.approx(
            reference.centroid[0]
        )


def test_non_numpy_mask_rejected():
    with pytest.raises(ValueError, match="NumPy array"):
        service.count_scientific_objects([[True]])


def test_invalid_mask_dimensions():
    mask = np.zeros((2, 2, 3), dtype=bool)

    with pytest.raises(ValueError, match="two-dimensional"):
        service.count_scientific_objects(mask)


def test_empty_mask_rejected():
    mask = np.empty((0, 0), dtype=bool)

    with pytest.raises(ValueError, match="empty"):
        service.count_scientific_objects(mask)


def test_non_boolean_mask_rejected():
    mask = np.ones((2, 2), dtype=np.uint8)

    with pytest.raises(ValueError, match="Boolean"):
        service.count_scientific_objects(mask)


@pytest.mark.parametrize(
    "minimum_area",
    [0, -1, 1.5, True, "2"],
)
def test_invalid_minimum_area(sample_mask, minimum_area):
    with pytest.raises(ValueError):
        service.count_scientific_objects(
            sample_mask,
            minimum_area=minimum_area,
        )


def test_invalid_maximum_area(sample_mask):
    with pytest.raises(ValueError, match="Maximum object area"):
        service.count_scientific_objects(
            sample_mask,
            minimum_area=5,
            maximum_area=2,
        )


def test_minimum_area_exceeds_image(sample_mask):
    with pytest.raises(ValueError, match="exceeds the image area"):
        service.count_scientific_objects(
            sample_mask,
            minimum_area=145,
        )


@pytest.mark.parametrize(
    "connectivity",
    [0, 6, 16, True],
)
def test_invalid_connectivity(sample_mask, connectivity):
    with pytest.raises(ValueError):
        service.count_scientific_objects(
            sample_mask,
            connectivity=connectivity,
        )


def test_invalid_border_parameter(sample_mask):
    with pytest.raises(ValueError, match="Boolean"):
        service.count_scientific_objects(
            sample_mask,
            exclude_border_objects="yes",
        )


def test_component_limit_enforced(sample_mask, monkeypatch):
    monkeypatch.setattr(
        service,
        "MAX_DETECTED_COMPONENTS",
        2,
    )

    with pytest.raises(ValueError, match="Too many"):
        service.count_scientific_objects(sample_mask)


def test_pixel_limit_enforced(sample_mask, monkeypatch):
    monkeypatch.setattr(
        service,
        "MAX_IMAGE_PIXELS",
        100,
    )

    with pytest.raises(ValueError, match="image limits"):
        service.count_scientific_objects(sample_mask)


def test_dimension_limit_enforced(sample_mask, monkeypatch):
    monkeypatch.setattr(
        service,
        "MAX_IMAGE_DIMENSION",
        10,
    )

    with pytest.raises(ValueError, match="image limits"):
        service.count_scientific_objects(sample_mask)


def test_scientific_limitations(sample_mask):
    result = service.count_scientific_objects(sample_mask)

    warnings = " ".join(result["warnings"]).lower()

    assert "biological colonies" in warnings
    assert "overlapping" in warnings
    assert "calibration" in warnings
    assert "researcher review" in warnings

    assert result["review_required"] is True
