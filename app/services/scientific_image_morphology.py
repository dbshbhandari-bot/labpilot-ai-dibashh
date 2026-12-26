
import math

import numpy as np

from app.services.scientific_image_counting import (
    count_scientific_objects,
)

from app.services.scientific_image_calibration import (
    extract_calibration_scale,
    convert_pixel_length,
    convert_pixel_area,
)


def calculate_object_perimeter(component_mask):
    """
    Calculate perimeter using exposed pixel edges.

    Each foreground pixel contributes one unit
    for every edge exposed to the background.
    """

    padded = np.pad(
        component_mask,
        pad_width=1,
        mode="constant",
        constant_values=False,
    )

    centre = padded[1:-1, 1:-1]

    top = int(np.count_nonzero(
        centre & ~padded[:-2, 1:-1]
    ))

    bottom = int(np.count_nonzero(
        centre & ~padded[2:, 1:-1]
    ))

    left = int(np.count_nonzero(
        centre & ~padded[1:-1, :-2]
    ))

    right = int(np.count_nonzero(
        centre & ~padded[1:-1, 2:]
    ))

    perimeter = top + bottom + left + right

    return {
        "perimeter_pixels": perimeter,
        "top_edges": top,
        "bottom_edges": bottom,
        "left_edges": left,
        "right_edges": right,
    }


def analyse_scientific_morphology(
    binary_mask,
    minimum_area=1,
    maximum_area=None,
    connectivity=8,
    exclude_border_objects=False,
    calibration=None,
):
    """
    Analyse the two-dimensional morphology of
    accepted connected foreground objects.
    """

    if calibration is not None:
        extract_calibration_scale(calibration)

    counting_results = count_scientific_objects(
        binary_mask=binary_mask,
        minimum_area=minimum_area,
        maximum_area=maximum_area,
        connectivity=connectivity,
        exclude_border_objects=exclude_border_objects,
    )

    labelled_image = counting_results["labelled_image"]

    morphology_results = []

    for object_record in counting_results["accepted_objects"]:

        object_id = object_record["object_id"]

        area = object_record["area_pixels"]

        bounding_box = object_record["bounding_box"]

        x_min = bounding_box["x_min"]
        y_min = bounding_box["y_min"]

        x_max = bounding_box["x_max_exclusive"]
        y_max = bounding_box["y_max_exclusive"]

        width = bounding_box["width_pixels"]
        height = bounding_box["height_pixels"]

        component_mask = (
            labelled_image[y_min:y_max, x_min:x_max]
            == object_id
        )

        if int(np.count_nonzero(component_mask)) != area:
            raise RuntimeError(
                "Morphological object area consistency check failed."
            )

        perimeter_details = calculate_object_perimeter(
            component_mask
        )

        perimeter = perimeter_details["perimeter_pixels"]

        if perimeter <= 0:
            raise RuntimeError(
                "A non-empty object must have a positive perimeter."
            )

        equivalent_diameter = 2 * math.sqrt(
            area / math.pi
        )

        circularity_numerator = 4 * math.pi * area

        circularity_denominator = perimeter ** 2

        circularity = (
            circularity_numerator
            / circularity_denominator
        )

        aspect_ratio = width / height

        bounding_box_area = width * height

        extent = area / bounding_box_area

        object_warnings = []

        if object_record["touches_border"]:
            object_warnings.append(
                "This object touches the image boundary. "
                "Its complete physical shape may not be visible."
            )

        if area < 10:
            object_warnings.append(
                "This object contains fewer than 10 pixels. "
                "Shape measurements may be strongly affected "
                "by image resolution."
            )

        calibrated_measurements = None

        if calibration is not None:

            calibrated_measurements = {
                "area": convert_pixel_area(
                    area,
                    calibration,
                ),

                "perimeter": convert_pixel_length(
                    perimeter,
                    calibration,
                ),

                "equivalent_diameter": convert_pixel_length(
                    equivalent_diameter,
                    calibration,
                ),

                "bounding_box_width": convert_pixel_length(
                    width,
                    calibration,
                ),

                "bounding_box_height": convert_pixel_length(
                    height,
                    calibration,
                ),
            }

        morphology_record = {
            "object_id": object_id,

            "area_pixels": area,

            "perimeter_pixels": perimeter,

            "equivalent_diameter_pixels": equivalent_diameter,

            "circularity": circularity,

            "aspect_ratio": aspect_ratio,

            "extent": extent,

            "bounding_box": bounding_box.copy(),

            "centroid": object_record["centroid"].copy(),

            "touches_border": object_record["touches_border"],

            "calibrated_measurements": calibrated_measurements,

            "mathematical_calculations": {

                "area": {
                    "formula": (
                        "Area = Number of foreground pixels "
                        "belonging to the object"
                    ),
                    "result": area,
                    "unit": "px^2",
                },

                "perimeter": {
                    "formula": (
                        "Perimeter = Top exposed edges "
                        "+ Bottom exposed edges "
                        "+ Left exposed edges "
                        "+ Right exposed edges"
                    ),

                    "top_edges": perimeter_details["top_edges"],

                    "bottom_edges": perimeter_details[
                        "bottom_edges"
                    ],

                    "left_edges": perimeter_details["left_edges"],

                    "right_edges": perimeter_details[
                        "right_edges"
                    ],

                    "result": perimeter,

                    "unit": "px",
                },

                "equivalent_diameter": {
                    "formula": "D = 2 * sqrt(A / pi)",

                    "area": area,

                    "pi": math.pi,

                    "area_divided_by_pi": area / math.pi,

                    "square_root": math.sqrt(
                        area / math.pi
                    ),

                    "result": equivalent_diameter,

                    "unit": "px",
                },

                "circularity": {
                    "formula": "C = (4 * pi * A) / P^2",

                    "area": area,

                    "perimeter": perimeter,

                    "pi": math.pi,

                    "numerator": circularity_numerator,

                    "denominator": circularity_denominator,

                    "result": circularity,

                    "unit": "dimensionless",
                },

                "aspect_ratio": {
                    "formula": "Aspect ratio = Width / Height",

                    "width": width,

                    "height": height,

                    "result": aspect_ratio,

                    "unit": "dimensionless",
                },

                "extent": {
                    "formula": (
                        "Extent = Object area / Bounding box area"
                    ),

                    "object_area": area,

                    "bounding_box_width": width,

                    "bounding_box_height": height,

                    "bounding_box_area": bounding_box_area,

                    "result": extent,

                    "unit": "dimensionless",
                },
            },

            "warnings": object_warnings,
        }

        morphology_results.append(morphology_record)

    if len(morphology_results) != counting_results[
        "accepted_object_count"
    ]:
        raise RuntimeError(
            "Morphological object count consistency check failed."
        )

    warnings = [
        (
            "Morphological measurements describe segmented "
            "two-dimensional foreground regions, not "
            "independently confirmed biological objects."
        ),
        (
            "Perimeter is calculated from exposed horizontal "
            "and vertical pixel edges. This method is "
            "orientation-dependent and may overestimate "
            "smooth or diagonal physical boundaries."
        ),
        (
            "Circularity depends on the selected perimeter "
            "estimation method and image resolution."
        ),
        (
            "Equivalent diameter describes a hypothetical "
            "circle with the same area, not necessarily "
            "the actual object diameter."
        ),
        (
            "Aspect ratio uses an axis-aligned bounding box "
            "and is affected by object orientation."
        ),
        (
            "Extent measures bounding-box occupancy and "
            "does not represent biological classification."
        ),
        (
            "Touching or overlapping objects may be measured "
            "as one connected foreground region."
        ),
        (
            "The perimeter includes exposed edges around "
            "internal holes and at the image boundary."
        ),
        (
            "Calculated shape measurements require researcher "
            "review before scientific interpretation."
        ),
    ]

    if calibration is None:

        warnings.append(
            "Physical scale calibration has not been supplied. "
            "Lengths and areas remain in pixel-based units."
        )

    else:

        warnings.append(
            "Physical measurements assume uniform calibration "
            "and square pixels. Calibration uncertainty and "
            "optical distortion are not corrected."
        )

    if not morphology_results:

        warnings.append(
            "No accepted objects are available "
            "for morphological analysis."
        )

    return {
        "analysis_method": (
            "Connected-component two-dimensional morphology"
        ),

        "perimeter_method": (
            "Exposed horizontal and vertical pixel edges"
        ),

        "image_width": counting_results["image_width"],

        "image_height": counting_results["image_height"],

        "connectivity": connectivity,

        "detected_object_count": counting_results[
            "detected_object_count"
        ],

        "accepted_object_count": counting_results[
            "accepted_object_count"
        ],

        "excluded_object_count": counting_results[
            "excluded_object_count"
        ],

        "morphology_object_count": len(morphology_results),

        "scale_calibrated": calibration is not None,

        "objects": morphology_results,

        "review_required": True,

        "warnings": warnings,
    }
