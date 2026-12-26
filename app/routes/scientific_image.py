
import base64
from io import BytesIO

import numpy as np

from flask import Blueprint, render_template, request
from PIL import Image

from app.services.scientific_image_analysis import (
    load_scientific_image,
)

from app.services.scientific_image_statistics import (
    calculate_image_statistics,
)

from app.services.scientific_image_segmentation import (
    segment_scientific_image,
)

from app.services.scientific_image_counting import (
    count_scientific_objects,
)

from app.services.scientific_image_calibration import (
    calculate_scale_calibration,
)

from app.services.scientific_image_morphology import (
    analyse_scientific_morphology,
)


scientific_image_bp = Blueprint(
    "scientific_image",
    __name__,
    url_prefix="/scientific-image",
)


MAX_WORKSPACE_PIXELS = 4_000_000
MAX_WORKSPACE_OBJECTS = 1000
MAX_PREVIEW_DIMENSION = 1000


def parse_integer(value, name, default=None):
    """
    Safely parse integer form inputs.
    """

    if value is None or not value.strip():
        return default

    value = value.strip()

    if len(value) > 12:
        raise ValueError(
            f"{name} exceeds supported numerical limits."
        )

    try:
        return int(value)

    except ValueError:
        raise ValueError(
            f"{name} must be a whole number."
        ) from None


def create_image_preview(pixel_data):
    """
    Create a display-only PNG preview.

    Original scientific pixel values are not modified.
    """

    if pixel_data.dtype.itemsize == 2:

        display_data = (
            pixel_data.astype(np.uint32) * 255 // 65535
        ).astype(np.uint8)

    else:

        display_data = pixel_data.astype(
            np.uint8,
            copy=True,
        )

    image = Image.fromarray(display_data)

    image.thumbnail(
        (
            MAX_PREVIEW_DIMENSION,
            MAX_PREVIEW_DIMENSION,
        ),
        Image.Resampling.LANCZOS,
    )

    buffer = BytesIO()

    image.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return f"data:image/png;base64,{encoded}"


def create_mask_preview(binary_mask):
    """
    Generate a display-only segmentation preview.
    """

    display_mask = (
        binary_mask.astype(np.uint8) * 255
    )

    image = Image.fromarray(display_mask)

    image.thumbnail(
        (
            MAX_PREVIEW_DIMENSION,
            MAX_PREVIEW_DIMENSION,
        ),
        Image.Resampling.NEAREST,
    )

    buffer = BytesIO()

    image.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return f"data:image/png;base64,{encoded}"


@scientific_image_bp.get("/")
def image_workspace():

    return render_template(
        "scientific_image_workspace.html"
    )


@scientific_image_bp.post("/analyse")
def analyse_image():

    try:

        uploaded_file = request.files.get("image")

        if (
            uploaded_file is None
            or not uploaded_file.filename
        ):
            raise ValueError(
                "Please select a scientific image."
            )

        method = request.form.get(
            "method", "otsu"
        )

        polarity = request.form.get(
            "polarity", "dark"
        )

        channel = request.form.get(
            "channel", ""
        ).strip() or None

        threshold = parse_integer(
            request.form.get("threshold"),
            "Manual threshold",
        )

        minimum_area = parse_integer(
            request.form.get("minimum_area"),
            "Minimum object area",
            default=1,
        )

        maximum_area = parse_integer(
            request.form.get("maximum_area"),
            "Maximum object area",
        )

        connectivity = parse_integer(
            request.form.get("connectivity"),
            "Connectivity",
            default=8,
        )

        exclude_border_objects = (
            request.form.get(
                "exclude_border_objects"
            ) == "yes"
        )

        # Stage 1: Scientific image ingestion.

        image_result = load_scientific_image(
            uploaded_file.stream,
            uploaded_file.filename,
        )

        metadata = image_result["metadata"]

        pixel_data = image_result["pixel_data"]

        if metadata["total_pixels"] > MAX_WORKSPACE_PIXELS:

            raise ValueError(
                "This image exceeds the current workspace "
                "limit of 4 million pixels."
            )

        # Grayscale images do not require an RGB channel.

        if metadata["channels"] == 1:

            if channel not in (None, "grayscale"):
                raise ValueError(
                    "Select the grayscale channel "
                    "for a grayscale image."
                )

            channel = "grayscale"

        # RGB images require an explicit analysis channel.

        elif channel not in ("red", "green", "blue"):

            raise ValueError(
                "Please select a red, green or blue "
                "analysis channel for an RGB image."
            )

        # Stage 2: Scientific intensity statistics.

        statistics = calculate_image_statistics(
            pixel_data
        )

        # Stage 3: Scientific image segmentation.

        segmentation = segment_scientific_image(
            pixel_data=pixel_data,
            method=method,
            threshold=threshold,
            polarity=polarity,
            channel=channel,
        )

        binary_mask = segmentation["binary_mask"]

        # Stage 4: Scientific object counting.

        counting = count_scientific_objects(
            binary_mask=binary_mask,
            minimum_area=minimum_area,
            maximum_area=maximum_area,
            connectivity=connectivity,
            exclude_border_objects=exclude_border_objects,
        )

        if (
            counting["detected_object_count"]
            > MAX_WORKSPACE_OBJECTS
        ):

            raise ValueError(
                "More than 1,000 connected objects were "
                "detected. Review the segmentation settings "
                "before continuing."
            )

        # Stage 5: Optional physical scale calibration.

        calibration = None

        reference_pixels = request.form.get(
            "reference_pixels", ""
        ).strip()

        reference_length = request.form.get(
            "reference_length", ""
        ).strip()

        calibration_unit = request.form.get(
            "calibration_unit", "um"
        )

        if reference_pixels or reference_length:

            if not (
                reference_pixels and reference_length
            ):

                raise ValueError(
                    "Both reference pixel length and "
                    "reference physical length are required "
                    "for scale calibration."
                )

            if (
                len(reference_pixels) > 128
                or len(reference_length) > 128
            ):

                raise ValueError(
                    "Calibration inputs exceed "
                    "supported numerical limits."
                )

            calibration = calculate_scale_calibration(
                reference_pixels=reference_pixels,
                reference_length=reference_length,
                unit=calibration_unit,
            )

        # Stage 6: Scientific morphological measurements.

        morphology = analyse_scientific_morphology(
            binary_mask=binary_mask,
            minimum_area=minimum_area,
            maximum_area=maximum_area,
            connectivity=connectivity,
            exclude_border_objects=exclude_border_objects,
            calibration=calibration,
        )

        # Cross-engine consistency verification.

        if (
            counting["accepted_object_count"]
            != morphology["morphology_object_count"]
        ):

            raise RuntimeError(
                "Scientific image analysis consistency "
                "verification failed."
            )

        if (
            counting["foreground_pixels"]
            != segmentation["foreground_pixels"]
        ):

            raise RuntimeError(
                "Scientific foreground pixel consistency "
                "verification failed."
            )

        # Generate display-only previews.

        original_preview = create_image_preview(
            pixel_data
        )

        mask_preview = create_mask_preview(
            binary_mask
        )

        # Remove large NumPy arrays from template results.

        segmentation_results = {
            key: value
            for key, value in segmentation.items()
            if key != "binary_mask"
        }

        counting_results = {
            key: value
            for key, value in counting.items()
            if key != "labelled_image"
        }

        # Preserve scientific warnings without duplication.

        warnings = list(dict.fromkeys(
            metadata.get("warnings", [])
            + statistics.get("warnings", [])
            + segmentation.get("warnings", [])
            + counting.get("warnings", [])
            + morphology.get("warnings", [])
            + (
                calibration.get("warnings", [])
                if calibration is not None
                else []
            )
        ))

        results = {
            "metadata": metadata,

            "statistics": statistics,

            "segmentation": segmentation_results,

            "counting": counting_results,

            "calibration": calibration,

            "morphology": morphology,

            "original_preview": original_preview,

            "mask_preview": mask_preview,

            "warnings": warnings,

            "review_required": True,

            "preview_notice": (
                "Image previews are resized for display. "
                "16-bit images are converted to 8-bit "
                "for visualisation only. Scientific "
                "calculations use the original pixel data."
            ),
        }

        return render_template(
            "scientific_image_workspace.html",
            results=results,
        )

    except ValueError as error:

        return render_template(
            "scientific_image_workspace.html",
            error=str(error),
        ), 400
