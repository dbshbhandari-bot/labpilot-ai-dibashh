
import numpy as np

from scipy import ndimage

from app.services.scientific_image_analysis import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_DIMENSION,
)


MAX_DETECTED_COMPONENTS = 50_000


def validate_binary_mask(binary_mask):
    """Validate a scientific segmentation mask."""

    if not isinstance(binary_mask, np.ndarray):
        raise ValueError("Binary mask must be a NumPy array.")

    if binary_mask.ndim != 2:
        raise ValueError("Binary mask must be two-dimensional.")

    if binary_mask.size == 0:
        raise ValueError("Binary mask cannot be empty.")

    if binary_mask.dtype != np.bool_:
        raise ValueError("Binary mask must contain Boolean values.")

    height, width = binary_mask.shape

    if (
        height > MAX_IMAGE_DIMENSION
        or width > MAX_IMAGE_DIMENSION
        or binary_mask.size > MAX_IMAGE_PIXELS
    ):
        raise ValueError("Binary mask exceeds supported image limits.")

    return height, width


def validate_integer_parameter(value, name, minimum):
    """Validate an integer scientific analysis parameter."""

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
    ):
        raise ValueError(f"{name} must be a whole number.")

    value = int(value)

    if value < minimum:
        raise ValueError(
            f"{name} must be at least {minimum}."
        )

    return value


def count_scientific_objects(
    binary_mask,
    minimum_area=1,
    maximum_area=None,
    connectivity=8,
    exclude_border_objects=False,
):
    """Identify and measure connected scientific foreground objects."""

    height, width = validate_binary_mask(binary_mask)

    total_pixels = int(binary_mask.size)

    minimum_area = validate_integer_parameter(
        minimum_area,
        "Minimum object area",
        1,
    )

    if maximum_area is not None:

        maximum_area = validate_integer_parameter(
            maximum_area,
            "Maximum object area",
            1,
        )

        if maximum_area < minimum_area:
            raise ValueError(
                "Maximum object area cannot be smaller "
                "than minimum object area."
            )

    if minimum_area > total_pixels:
        raise ValueError(
            "Minimum object area exceeds the image area."
        )

    connectivity = validate_integer_parameter(
        connectivity,
        "Connectivity",
        1,
    )

    if connectivity not in (4, 8):
        raise ValueError(
            "Connectivity must be either 4 or 8."
        )

    if not isinstance(
        exclude_border_objects,
        (bool, np.bool_),
    ):
        raise ValueError(
            "Border exclusion must be Boolean."
        )

    exclude_border_objects = bool(
        exclude_border_objects
    )

    if connectivity == 4:

        structure = ndimage.generate_binary_structure(
            2,
            1,
        )

    else:

        structure = ndimage.generate_binary_structure(
            2,
            2,
        )

    labelled_image, detected_count = ndimage.label(
        binary_mask,
        structure=structure,
    )

    detected_count = int(detected_count)

    if detected_count > MAX_DETECTED_COMPONENTS:
        raise ValueError(
            "Too many connected components were detected. "
            "Review the segmentation threshold and image noise."
        )

    component_areas = np.bincount(
        labelled_image.ravel(),
        minlength=detected_count + 1,
    )

    bounding_slices = ndimage.find_objects(
        labelled_image,
        max_label=detected_count,
    )

    accepted_objects = []
    excluded_objects = []

    accepted_area = 0
    excluded_area = 0

    border_object_count = 0

    for component_id in range(1, detected_count + 1):

        area = int(component_areas[component_id])

        component_slice = bounding_slices[
            component_id - 1
        ]

        y_slice, x_slice = component_slice

        x_min = int(x_slice.start)
        x_max = int(x_slice.stop)

        y_min = int(y_slice.start)
        y_max = int(y_slice.stop)

        touches_border = (
            x_min == 0
            or y_min == 0
            or x_max == width
            or y_max == height
        )

        if touches_border:
            border_object_count += 1

        exclusion_reasons = []

        if area < minimum_area:
            exclusion_reasons.append(
                "Below minimum object area"
            )

        if (
            maximum_area is not None
            and area > maximum_area
        ):
            exclusion_reasons.append(
                "Above maximum object area"
            )

        if exclude_border_objects and touches_border:
            exclusion_reasons.append(
                "Touches image boundary"
            )

        object_record = {
            "object_id": component_id,

            "area_pixels": area,

            "touches_border": touches_border,

            "bounding_box": {
                "x_min": x_min,
                "y_min": y_min,
                "x_max_exclusive": x_max,
                "y_max_exclusive": y_max,
                "width_pixels": x_max - x_min,
                "height_pixels": y_max - y_min,
            },
        }

        if exclusion_reasons:

            object_record["exclusion_reasons"] = (
                exclusion_reasons
            )

            excluded_objects.append(object_record)

            excluded_area += area

            continue

        local_component = (
            labelled_image[component_slice]
            == component_id
        )

        local_y, local_x = np.nonzero(
            local_component
        )

        sum_x = (
            int(local_x.sum(dtype=np.int64))
            + x_min * area
        )

        sum_y = (
            int(local_y.sum(dtype=np.int64))
            + y_min * area
        )

        centroid_x = sum_x / area
        centroid_y = sum_y / area

        object_record["centroid"] = {
            "x": centroid_x,
            "y": centroid_y,
        }

        object_record["mathematical_calculations"] = {

            "area": {
                "formula": (
                    "Area = Number of pixels "
                    "belonging to the component"
                ),
                "result": area,
                "unit": "px^2",
            },

            "centroid_x": {
                "formula": (
                    "Centroid X = Sum of X coordinates / N"
                ),
                "numerator": sum_x,
                "denominator": area,
                "result": centroid_x,
            },

            "centroid_y": {
                "formula": (
                    "Centroid Y = Sum of Y coordinates / N"
                ),
                "numerator": sum_y,
                "denominator": area,
                "result": centroid_y,
            },
        }

        accepted_objects.append(object_record)

        accepted_area += area

    accepted_count = len(accepted_objects)
    excluded_count = len(excluded_objects)

    foreground_pixels = int(
        np.count_nonzero(binary_mask)
    )

    if accepted_count + excluded_count != detected_count:
        raise RuntimeError(
            "Connected component count consistency check failed."
        )

    if accepted_area + excluded_area != foreground_pixels:
        raise RuntimeError(
            "Connected component area consistency check failed."
        )

    accepted_percentage = (
        accepted_area / total_pixels * 100
    )

    warnings = [
        (
            "Detected objects are connected foreground regions, "
            "not independently confirmed biological colonies."
        ),
        (
            "Touching or overlapping objects may be counted "
            "as a single connected component."
        ),
        (
            "Noise, debris and segmentation artefacts "
            "may be incorrectly counted as objects."
        ),
        (
            "Area measurements are expressed in square pixels "
            "until physical scale calibration is performed."
        ),
        (
            "All automated counts require researcher review "
            "before scientific interpretation."
        ),
        (
            "Border detection refers to the rectangular image "
            "boundary, not the physical edge of a Petri dish."
        ),
    ]

    if detected_count == 0:
        warnings.append(
            "No connected foreground objects were detected."
        )

    if foreground_pixels == total_pixels:
        warnings.append(
            "The entire image is foreground. "
            "Review segmentation before interpreting the count."
        )

    if border_object_count > 0:
        warnings.append(
            f"{border_object_count} detected objects "
            "touch the image boundary."
        )

    if excluded_count > 0:
        warnings.append(
            f"{excluded_count} objects were excluded "
            "by the selected filtering criteria."
        )

    if detected_count > 0 and accepted_count == 0:
        warnings.append(
            "All detected objects were excluded."
        )

    return {
        "analysis_method": (
            "Connected-component scientific object analysis"
        ),

        "image_width": width,
        "image_height": height,
        "total_pixels": total_pixels,

        "connectivity": connectivity,

        "minimum_area_pixels": minimum_area,
        "maximum_area_pixels": maximum_area,

        "exclude_border_objects": exclude_border_objects,

        "detected_object_count": detected_count,
        "accepted_object_count": accepted_count,
        "excluded_object_count": excluded_count,

        "border_object_count": border_object_count,

        "foreground_pixels": foreground_pixels,

        "accepted_area_pixels": accepted_area,
        "excluded_area_pixels": excluded_area,

        "accepted_area_percentage": accepted_percentage,

        "accepted_objects": accepted_objects,
        "excluded_objects": excluded_objects,

        "labelled_image": labelled_image,

        "review_required": True,

        "mathematical_calculations": {

            "object_count": {
                "formula": (
                    "Accepted count = Detected count "
                    "- Excluded count"
                ),
                "detected_count": detected_count,
                "excluded_count": excluded_count,
                "result": accepted_count,
            },

            "area_consistency": {
                "formula": (
                    "Foreground area = Accepted area "
                    "+ Excluded area"
                ),
                "accepted_area": accepted_area,
                "excluded_area": excluded_area,
                "result": foreground_pixels,
            },

            "accepted_area_coverage": {
                "formula": (
                    "Accepted area percentage = "
                    "Accepted area / Total image pixels * 100"
                ),
                "numerator": accepted_area,
                "denominator": total_pixels,
                "result": accepted_percentage,
            },
        },

        "warnings": warnings,
    }
