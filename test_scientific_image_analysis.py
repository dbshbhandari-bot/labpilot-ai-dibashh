from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app.services import scientific_image_analysis as service


def create_image_buffer(array, image_format="PNG"):
    buffer = BytesIO()

    Image.fromarray(array).save(
        buffer,
        format=image_format,
    )

    buffer.seek(0)

    return buffer


def test_grayscale_pixel_preservation():
    original = np.array(
        [[0, 64], [128, 255]],
        dtype=np.uint8,
    )

    buffer = create_image_buffer(original)

    result = service.load_scientific_image(
        buffer,
        "grayscale.png",
    )

    assert np.array_equal(
        result["pixel_data"],
        original,
    )

    assert result["metadata"]["channels"] == 1
    assert result["metadata"]["bit_depth"] == 8


def test_rgb_pixel_preservation():
    original = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 255]],
        ],
        dtype=np.uint8,
    )

    buffer = create_image_buffer(original)

    result = service.load_scientific_image(
        buffer,
        "colour.png",
    )

    assert np.array_equal(
        result["pixel_data"],
        original,
    )

    assert result["metadata"]["channels"] == 3
    assert result["metadata"]["bit_depth"] == 8


@pytest.mark.parametrize(
    "image_format, filename",
    [
        ("TIFF", "scientific.tiff"),
        ("PNG", "scientific.png"),
    ],
)
def test_16bit_pixel_preservation(
    image_format,
    filename,
):
    original = np.array(
        [[0, 1024], [32768, 65535]],
        dtype=np.uint16,
    )

    buffer = create_image_buffer(
        original,
        image_format,
    )

    result = service.load_scientific_image(
        buffer,
        filename,
    )

    assert np.array_equal(
        result["pixel_data"],
        original,
    )

    assert result["metadata"]["bit_depth"] == 16

    assert (
        result["metadata"]["maximum_possible_intensity"]
        == 65535
    )


def test_image_dimensions():
    original = np.zeros(
        (20, 30),
        dtype=np.uint8,
    )

    buffer = create_image_buffer(original)

    result = service.load_scientific_image(
        buffer,
        "dimensions.png",
    )

    metadata = result["metadata"]

    assert metadata["width"] == 30
    assert metadata["height"] == 20
    assert metadata["total_pixels"] == 600


def test_jpeg_compression_warning():
    original = np.zeros(
        (10, 10, 3),
        dtype=np.uint8,
    )

    buffer = create_image_buffer(
        original,
        "JPEG",
    )

    result = service.load_scientific_image(
        buffer,
        "image.jpg",
    )

    assert result["metadata"]["format"] == "JPEG"

    assert any(
        "lossy compression" in warning
        for warning in result["metadata"]["warnings"]
    )


def test_empty_image_rejected():
    with pytest.raises(
        ValueError,
        match="empty",
    ):
        service.load_scientific_image(
            BytesIO(),
            "empty.png",
        )


def test_missing_filename_rejected():
    with pytest.raises(
        ValueError,
        match="No image filename",
    ):
        service.load_scientific_image(
            BytesIO(b"example"),
            "",
        )


def test_unsupported_extension_rejected():
    with pytest.raises(
        ValueError,
        match="Unsupported image format",
    ):
        service.load_scientific_image(
            BytesIO(b"example"),
            "image.pdf",
        )


def test_corrupted_image_rejected():
    with pytest.raises(
        ValueError,
        match="invalid or corrupted",
    ):
        service.load_scientific_image(
            BytesIO(b"not a real image"),
            "corrupted.png",
        )


def test_incorrect_extension_rejected():
    original = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    buffer = create_image_buffer(
        original,
        "PNG",
    )

    with pytest.raises(
        ValueError,
        match="does not match",
    ):
        service.load_scientific_image(
            buffer,
            "incorrect.jpg",
        )


def test_oversized_file_rejected(monkeypatch):
    monkeypatch.setattr(
        service,
        "MAX_IMAGE_FILE_SIZE",
        100,
    )

    buffer = BytesIO(b"A" * 101)

    with pytest.raises(
        ValueError,
        match="maximum file size",
    ):
        service.load_scientific_image(
            buffer,
            "oversized.png",
        )


def test_excessive_pixel_count_rejected(monkeypatch):
    monkeypatch.setattr(
        service,
        "MAX_IMAGE_PIXELS",
        100,
    )

    original = np.zeros(
        (11, 10),
        dtype=np.uint8,
    )

    buffer = create_image_buffer(original)

    with pytest.raises(
        ValueError,
        match="maximum permitted size",
    ):
        service.load_scientific_image(
            buffer,
            "large.png",
        )


def test_excessive_dimension_rejected(monkeypatch):
    monkeypatch.setattr(
        service,
        "MAX_IMAGE_DIMENSION",
        20,
    )

    original = np.zeros(
        (10, 21),
        dtype=np.uint8,
    )

    buffer = create_image_buffer(original)

    with pytest.raises(
        ValueError,
        match="maximum permitted dimension",
    ):
        service.load_scientific_image(
            buffer,
            "wide.png",
        )


def test_transparent_image_rejected():
    original = np.zeros(
        (10, 10, 4),
        dtype=np.uint8,
    )

    buffer = create_image_buffer(original)

    with pytest.raises(
        ValueError,
        match="Unsupported scientific image colour mode",
    ):
        service.load_scientific_image(
            buffer,
            "transparent.png",
        )


def test_multipage_tiff_rejected():
    first = Image.new("L", (10, 10), 50)
    second = Image.new("L", (10, 10), 100)

    buffer = BytesIO()

    first.save(
        buffer,
        format="TIFF",
        save_all=True,
        append_images=[second],
    )

    with pytest.raises(
        ValueError,
        match="multi-page",
    ):
        service.load_scientific_image(
            buffer,
            "multipage.tiff",
        )


def test_uncalibrated_image_warning():
    original = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    buffer = create_image_buffer(original)

    result = service.load_scientific_image(
        buffer,
        "uncalibrated.png",
    )

    assert result["metadata"]["scale_calibrated"] is False

    assert any(
        "physical dimensions" in warning
        for warning in result["metadata"]["warnings"]
    )


def test_file_stream_reset():
    original = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    buffer = create_image_buffer(original)

    service.load_scientific_image(
        buffer,
        "image.png",
    )

    assert buffer.tell() == 0

    def test_16bit_colour_png_rejected():
        import cv2

        original = np.array(
            [
                [[0, 1024, 65535], [32768, 2048, 4096]],
                [[65535, 0, 1024], [12345, 23456, 34567]],
            ],
            dtype=np.uint16,
        )

        success, encoded = cv2.imencode(".png", original)

        assert success

        image_bytes = encoded.tobytes()

        # Confirm that the original PNG is genuinely 16-bit.
        assert image_bytes[24] == 16

        with pytest.raises(
                ValueError,
                match="16-bit colour images",
        ):
            service.load_scientific_image(
                BytesIO(image_bytes),
                "16bit_colour.png",
            )

    def test_16bit_colour_tiff_rejected():
        import tifffile

        original = np.array(
            [
                [[0, 1024, 65535], [32768, 2048, 4096]],
                [[65535, 0, 1024], [12345, 23456, 34567]],
            ],
            dtype=np.uint16,
        )

        buffer = BytesIO()

        tifffile.imwrite(
            buffer,
            original,
            photometric="rgb",
        )

        buffer.seek(0)

        with pytest.raises(
                ValueError,
                match="16-bit colour images",
        ):
            service.load_scientific_image(
                buffer,
                "16bit_colour.tiff",
            )

    @pytest.mark.parametrize(
        "dtype, expected_bit_depth",
        [
            (np.uint8, 8),
            (np.uint16, 16),
        ],
    )
    def test_source_precision_metadata(
            dtype,
            expected_bit_depth,
    ):
        original = np.array(
            [[0, 10], [20, 100]],
            dtype=dtype,
        )

        buffer = create_image_buffer(original)

        result = service.load_scientific_image(
            buffer,
            "precision.png",
        )

        metadata = result["metadata"]

        assert metadata["source_bit_depth"] == expected_bit_depth
        assert metadata["bit_depth"] == expected_bit_depth
        assert metadata["bit_depth_preserved"] is True
        assert metadata["source_channels"] == 1
        assert metadata["channels"] == 1

        assert np.array_equal(
            result["pixel_data"],
            original,
        )

    def test_rgb_source_channel_metadata():
        original = np.zeros(
            (10, 10, 3),
            dtype=np.uint8,
        )

        buffer = create_image_buffer(original)

        result = service.load_scientific_image(
            buffer,
            "colour.png",
        )

        metadata = result["metadata"]

        assert metadata["source_channels"] == 3
        assert metadata["channels"] == 3
        assert metadata["source_bit_depth"] == 8
        assert metadata["bit_depth_preserved"] is True

    def test_animated_png_rejected():
        first = Image.new("RGB", (10, 10), "red")
        second = Image.new("RGB", (10, 10), "blue")

        buffer = BytesIO()

        first.save(
            buffer,
            format="PNG",
            save_all=True,
            append_images=[second],
            duration=100,
            loop=0,
        )

        with pytest.raises(
                ValueError,
                match="Animated and multi-page",
        ):
            service.load_scientific_image(
                buffer,
                "animated.png",
            )

    def test_decoder_decompression_limit(monkeypatch):
        original = np.zeros(
            (10, 10),
            dtype=np.uint8,
        )

        buffer = create_image_buffer(original)

        monkeypatch.setattr(
            Image,
            "MAX_IMAGE_PIXELS",
            75,
        )

        with pytest.raises(
                ValueError,
                match="safe decoding limits",
        ):
            service.load_scientific_image(
                buffer,
                "decompression.png",
            )

    def test_decoded_precision_mismatch_rejected(monkeypatch):
        original = np.array(
            [[0, 1024], [32768, 65535]],
            dtype=np.uint16,
        )

        buffer = create_image_buffer(original)

        original_array_function = np.array

        def simulated_precision_loss(*args, **kwargs):
            decoded = original_array_function(
                *args,
                **kwargs,
            )

            return decoded.astype(np.uint8)

        monkeypatch.setattr(
            service.np,
            "array",
            simulated_precision_loss,
        )

        with pytest.raises(
                ValueError,
                match="Scientific precision mismatch",
        ):
            service.load_scientific_image(
                buffer,
                "precision_loss.png",
            )

def test_16bit_colour_png_rejected():
    import cv2

    original = np.array(
        [[[0, 1024, 65535], [32768, 2048, 4096]],
         [[65535, 0, 1024], [12345, 23456, 34567]]],
        dtype=np.uint16,
    )

    success, encoded = cv2.imencode(".png", original)

    assert success

    image_bytes = encoded.tobytes()

    assert image_bytes[24] == 16

    with pytest.raises(ValueError, match="16-bit colour images"):
        service.load_scientific_image(
            BytesIO(image_bytes),
            "16bit_colour.png",
        )


def test_16bit_colour_tiff_rejected():
    import tifffile

    original = np.array(
        [[[0, 1024, 65535], [32768, 2048, 4096]],
         [[65535, 0, 1024], [12345, 23456, 34567]]],
        dtype=np.uint16,
    )

    buffer = BytesIO()

    tifffile.imwrite(
        buffer,
        original,
        photometric="rgb",
    )

    buffer.seek(0)

    with pytest.raises(ValueError, match="16-bit colour images"):
        service.load_scientific_image(
            buffer,
            "16bit_colour.tiff",
        )


@pytest.mark.parametrize(
    "dtype, expected_bit_depth",
    [(np.uint8, 8), (np.uint16, 16)],
)
def test_source_precision_metadata(dtype, expected_bit_depth):
    original = np.array(
        [[0, 10], [20, 100]],
        dtype=dtype,
    )

    buffer = create_image_buffer(original)

    result = service.load_scientific_image(
        buffer,
        "precision.png",
    )

    metadata = result["metadata"]

    assert metadata["source_bit_depth"] == expected_bit_depth
    assert metadata["bit_depth"] == expected_bit_depth
    assert metadata["bit_depth_preserved"] is True
    assert metadata["source_channels"] == 1
    assert metadata["channels"] == 1
    assert np.array_equal(result["pixel_data"], original)


def test_rgb_source_channel_metadata():
    original = np.zeros((10, 10, 3), dtype=np.uint8)

    buffer = create_image_buffer(original)

    result = service.load_scientific_image(
        buffer,
        "colour.png",
    )

    metadata = result["metadata"]

    assert metadata["source_channels"] == 3
    assert metadata["channels"] == 3
    assert metadata["source_bit_depth"] == 8
    assert metadata["bit_depth_preserved"] is True


def test_animated_png_rejected():
    first = Image.new("RGB", (10, 10), "red")
    second = Image.new("RGB", (10, 10), "blue")

    buffer = BytesIO()

    first.save(
        buffer,
        format="PNG",
        save_all=True,
        append_images=[second],
        duration=100,
        loop=0,
    )

    with pytest.raises(ValueError, match="Animated and multi-page"):
        service.load_scientific_image(
            buffer,
            "animated.png",
        )


def test_decoder_decompression_limit(monkeypatch):
    original = np.zeros((10, 10), dtype=np.uint8)

    buffer = create_image_buffer(original)

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 75)

    with pytest.raises(ValueError, match="safe decoding limits"):
        service.load_scientific_image(
            buffer,
            "decompression.png",
        )


def test_decoded_precision_mismatch_rejected(monkeypatch):
    original = np.array(
        [[0, 1024], [32768, 65535]],
        dtype=np.uint16,
    )

    buffer = create_image_buffer(original)

    original_array_function = np.array

    def simulated_precision_loss(*args, **kwargs):
        decoded = original_array_function(*args, **kwargs)
        return decoded.astype(np.uint8)

    monkeypatch.setattr(
        service.np,
        "array",
        simulated_precision_loss,
    )

    with pytest.raises(ValueError, match="Scientific precision mismatch"):
        service.load_scientific_image(
            buffer,
            "precision_loss.png",
        )
