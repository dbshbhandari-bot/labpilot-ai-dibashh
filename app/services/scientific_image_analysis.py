from io import BytesIO
from pathlib import Path
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError


# Scientific image safety limits
MAX_IMAGE_FILE_SIZE = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_DIMENSION = 8192

SUPPORTED_IMAGE_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}

SUPPORTED_IMAGE_MODES = {
    "L",
    "RGB",
    "I;16",
    "I;16L",
    "I;16B",
    "I;16N",
}


def validate_image_file(file, filename):
    """
    Validate the filename, file extension and uploaded file size.
    """

    if not filename:
        raise ValueError("No image filename was provided.")

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_IMAGE_FORMATS:
        raise ValueError(
            "Unsupported image format. "
            "Please upload a JPEG, PNG or TIFF image."
        )

    try:
        file.seek(0, 2)
        file_size = file.tell()
        file.seek(0)

    except (AttributeError, OSError, ValueError) as error:
        raise ValueError(
            "Unable to inspect the uploaded image."
        ) from error

    if file_size == 0:
        raise ValueError("The uploaded image is empty.")

    if file_size > MAX_IMAGE_FILE_SIZE:
        raise ValueError(
            "The image exceeds the maximum file size of 5 MiB."
        )

    return {
        "extension": extension,
        "expected_format": SUPPORTED_IMAGE_FORMATS[extension],
        "file_size_bytes": file_size,
    }


def validate_image_properties(image, expected_format):
    """
    Validate decoded image properties before pixel extraction.
    """

    if image.format != expected_format:
        raise ValueError(
            "The actual image format does not match "
            "the uploaded file extension."
        )

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError("The image has invalid dimensions.")

    if (
        width > MAX_IMAGE_DIMENSION
        or height > MAX_IMAGE_DIMENSION
    ):
        raise ValueError(
            "The image exceeds the maximum permitted dimension "
            "of 8192 pixels."
        )

    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(
            "The image exceeds the maximum permitted size "
            "of 16 million pixels."
        )

    if (
        getattr(image, "is_animated", False)
        or getattr(image, "n_frames", 1) != 1
        or (
            image.format == "PNG"
            and image.get_format_mimetype() == "image/apng"
        )
    ):
        raise ValueError(
            "Animated and multi-page images are not supported."
        )

    if image.mode not in SUPPORTED_IMAGE_MODES:
        raise ValueError(
            f"Unsupported scientific image colour mode: "
            f"{image.mode}. Please use an 8-bit grayscale, "
            "8-bit RGB or supported 16-bit grayscale image."
        )

    if "transparency" in image.info:
        raise ValueError(
            "Images containing transparency are not "
            "currently supported."
        )


def normalise_tiff_tag(value):
    """
    Convert a TIFF metadata value into a tuple.
    """

    if value is None:
        return ()

    if isinstance(value, (tuple, list)):
        return tuple(value)

    return (value,)


def inspect_source_precision(image, image_bytes):
    """
    Inspect source image precision before decoding.

    Prevent unsupported source bit depths from being
    silently converted into lower-precision pixel data.
    """

    image_format = image.format

    if image_format == "PNG":

        png_signature = b"\x89PNG\r\n\x1a\n"

        if (
            len(image_bytes) < 33
            or image_bytes[:8] != png_signature
            or image_bytes[12:16] != b"IHDR"
            or int.from_bytes(image_bytes[8:12], "big") != 13
        ):
            raise ValueError(
                "Unable to verify the PNG source metadata."
            )

        source_bit_depth = image_bytes[24]
        colour_type = image_bytes[25]

        if colour_type == 0:
            source_channels = 1

        elif colour_type == 2:
            source_channels = 3

        else:
            raise ValueError(
                "Unsupported PNG source colour structure."
            )

    elif image_format == "TIFF":

        tags = image.tag_v2

        bits_per_sample = normalise_tiff_tag(
            tags.get(258)
        )

        source_channels = tags.get(277, 1)

        sample_format = normalise_tiff_tag(
            tags.get(339, 1)
        )

        photometric = tags.get(262)

        extra_samples = normalise_tiff_tag(
            tags.get(338)
        )

        compression = tags.get(259, 1)

        if not bits_per_sample:
            raise ValueError(
                "Unable to verify the TIFF source bit depth."
            )

        if source_channels not in (1, 3):
            raise ValueError(
                "Unsupported TIFF source channel structure."
            )

        if (
            len(bits_per_sample) != source_channels
            or len(set(bits_per_sample)) != 1
        ):
            raise ValueError(
                "TIFF images with inconsistent channel "
                "bit depths are not supported."
            )

        if (
            not sample_format
            or len(sample_format) not in (1, source_channels)
            or any(value != 1 for value in sample_format)
        ):
            raise ValueError(
                "Only unsigned integer TIFF samples "
                "are currently supported."
            )

        if extra_samples:
            raise ValueError(
                "TIFF images containing extra samples "
                "are not supported."
            )

        if source_channels == 1 and photometric != 1:
            raise ValueError(
                "Only BlackIsZero grayscale TIFF images "
                "are currently supported."
            )

        if source_channels == 3 and photometric != 2:
            raise ValueError(
                "Only standard RGB colour TIFF images "
                "are currently supported."
            )

        # Restrict TIFF support to selected lossless
        # compression methods.
        supported_compression = {
            1,       # Uncompressed
            5,       # LZW
            8,       # Deflate
            32946,   # Adobe Deflate
            32773,   # PackBits
        }

        if compression not in supported_compression:
            raise ValueError(
                "Unsupported TIFF compression method. "
                "Please use a supported lossless TIFF image."
            )

        source_bit_depth = bits_per_sample[0]

    elif image_format == "JPEG":

        source_bit_depth = getattr(
            image,
            "bits",
            None,
        )

        source_channels = getattr(
            image,
            "layers",
            None,
        )

        if (
            source_bit_depth is None
            or source_channels is None
        ):
            raise ValueError(
                "Unable to verify the JPEG source precision."
            )

        if source_bit_depth != 8:
            raise ValueError(
                "Only 8-bit JPEG source images "
                "are currently supported."
            )

    else:
        raise ValueError(
            "Unable to verify the image source precision."
        )

    if source_channels not in (1, 3):
        raise ValueError(
            "Unsupported image source channel structure."
        )

    if source_bit_depth not in (8, 16):
        raise ValueError(
            f"Unsupported source bit depth: "
            f"{source_bit_depth}-bit. "
            "Please use an 8-bit or supported "
            "16-bit grayscale image."
        )

    if source_bit_depth == 16 and source_channels == 3:
        raise ValueError(
            "16-bit colour images are not currently supported. "
            "The image was rejected to prevent silent "
            "scientific precision loss."
        )

    return {
        "source_bit_depth": int(source_bit_depth),
        "source_channels": int(source_channels),
    }


def load_scientific_image(file, filename):
    """
    Load and validate a scientific image.

    Returns decoded pixel values and scientific metadata
    without resizing, normalising or reducing supported
    source bit depth.
    """

    file_information = validate_image_file(file, filename)

    try:
        image_bytes = file.read(MAX_IMAGE_FILE_SIZE + 1)

    except (AttributeError, OSError, ValueError) as error:
        raise ValueError(
            "Unable to read the uploaded image."
        ) from error

    finally:
        file.seek(0)

    if len(image_bytes) != file_information["file_size_bytes"]:
        raise ValueError(
            "The uploaded image could not be read completely."
        )

    if len(image_bytes) > MAX_IMAGE_FILE_SIZE:
        raise ValueError(
            "The image exceeds the maximum file size of 5 MiB."
        )

    try:
        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning,
            )

            # First pass: inspect source metadata
            # and verify the image.
            with Image.open(
                BytesIO(image_bytes),
                formats=["JPEG", "PNG", "TIFF"],
            ) as image:

                validate_image_properties(
                    image,
                    file_information["expected_format"],
                )

                source_information = inspect_source_precision(
                    image,
                    image_bytes,
                )

                image.verify()

            # Second pass: decode the verified image.
            with Image.open(
                BytesIO(image_bytes),
                formats=["JPEG", "PNG", "TIFF"],
            ) as image:

                validate_image_properties(
                    image,
                    file_information["expected_format"],
                )

                decoded_source_information = (
                    inspect_source_precision(
                        image,
                        image_bytes,
                    )
                )

                if (
                    decoded_source_information
                    != source_information
                ):
                    raise ValueError(
                        "Image source metadata changed "
                        "during verification."
                    )

                image.load()

                pixel_data = np.array(image, copy=True)

                width, height = image.size
                image_format = image.format
                colour_mode = image.mode

    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:

        raise ValueError(
            "The image exceeds safe decoding limits."
        ) from error

    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        EOFError,
    ) as error:

        raise ValueError(
            "Unable to read the image. "
            "The file may be invalid or corrupted."
        ) from error

    if pixel_data.dtype.kind != "u":
        raise ValueError(
            "The image contains an unsupported pixel data type."
        )

    if pixel_data.dtype.itemsize not in (1, 2):
        raise ValueError(
            "The image contains an unsupported pixel bit depth."
        )

    if pixel_data.ndim == 2:
        channels = 1

    elif (
        pixel_data.ndim == 3
        and pixel_data.shape[2] == 3
    ):
        channels = 3

    else:
        raise ValueError(
            "The image contains an unsupported channel structure."
        )

    if pixel_data.shape[:2] != (height, width):
        raise ValueError(
            "The decoded pixel dimensions do not match "
            "the image metadata."
        )

    bit_depth = pixel_data.dtype.itemsize * 8

    source_bit_depth = source_information[
        "source_bit_depth"
    ]

    source_channels = source_information[
        "source_channels"
    ]

    # Final scientific precision protection.
    if bit_depth != source_bit_depth:
        raise ValueError(
            "Scientific precision mismatch detected. "
            f"The source image is {source_bit_depth}-bit "
            f"but the decoded image is {bit_depth}-bit. "
            "Analysis has been prevented to avoid "
            "scientific data loss."
        )

    if channels != source_channels:
        raise ValueError(
            "The decoded channel structure does not "
            "match the source image."
        )

    scientific_warnings = [
        "Pixel measurements do not represent physical dimensions "
        "until a valid scientific scale calibration is provided."
    ]

    if image_format == "JPEG":
        scientific_warnings.append(
            "JPEG uses lossy compression, which may alter "
            "pixel intensity values and object boundaries."
        )

    metadata = {
        "filename": Path(filename).name,
        "format": image_format,
        "file_size_bytes": file_information["file_size_bytes"],
        "width": width,
        "height": height,
        "total_pixels": width * height,
        "colour_mode": colour_mode,
        "channels": channels,
        "source_channels": source_channels,
        "bit_depth": bit_depth,
        "source_bit_depth": source_bit_depth,
        "bit_depth_preserved": True,
        "data_type": str(pixel_data.dtype),
        "minimum_possible_intensity": 0,
        "maximum_possible_intensity": (2 ** bit_depth) - 1,
        "scale_calibrated": False,
        "warnings": scientific_warnings,
    }

    return {
        "metadata": metadata,
        "pixel_data": pixel_data,
    }