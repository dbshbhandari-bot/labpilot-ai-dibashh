
import os
import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def isolated_environment(tmp_path_factory):

    database_folder = tmp_path_factory.mktemp(
        "scientific_image_integration"
    )

    environment = os.environ.copy()

    environment["LABPILOT_DATABASE"] = str(
        database_folder / "image_test.db"
    )

    environment["LABPILOT_SECRET_KEY"] = (
        "scientific-image-integration-test-secret"
    )

    return environment


COMMON_SCRIPT = """
from io import BytesIO

import numpy as np

from PIL import Image

from flask import session
from flask_wtf.csrf import generate_csrf

from app import create_app


app = create_app()
app.config["TESTING"] = True

client = app.test_client()


def csrf_token():

    with app.test_request_context():

        token = generate_csrf()
        session_value = session["csrf_token"]

    with client.session_transaction() as client_session:

        client_session["csrf_token"] = session_value

    return token


def make_image(mode="grayscale"):

    if mode == "grayscale":

        pixels = np.full(
            (100, 100), 255, dtype=np.uint8
        )

        pixels[10:20, 10:20] = 0
        pixels[40:50, 40:60] = 0

    elif mode == "rgb":

        pixels = np.full(
            (100, 100, 3), 255, dtype=np.uint8
        )

        pixels[10:20, 10:20, 0] = 0
        pixels[40:50, 40:60, 0] = 0

    elif mode == "16bit":

        pixels = np.full(
            (100, 100), 50000, dtype=np.uint16
        )

        pixels[10:20, 10:20] = 1000
        pixels[40:50, 40:60] = 1000

    else:

        raise ValueError("Unknown test image mode.")

    buffer = BytesIO()

    Image.fromarray(pixels).save(
        buffer, format="PNG"
    )

    buffer.seek(0)

    return buffer


def analyse(image=None, filename="test.png", **settings):

    data = {
        "csrf_token": csrf_token(),
        "method": "otsu",
        "polarity": "dark",
        "channel": "",
        "minimum_area": "1",
        "connectivity": "8",
    }

    data.update(settings)

    if image is not None:

        data["image"] = (image, filename)

    return client.post(
        "/scientific-image/analyse",
        data=data,
        content_type="multipart/form-data",
    )


def check_status(response, expected):

    assert response.status_code == expected, (
        response.status_code,
        response.get_data(as_text=True)[:2000]
    )


def check_text(response, expected):

    body = response.get_data(as_text=True)

    assert expected in body, (
        "Expected text not found:",
        expected,
        body[:2000]
    )
"""


TEST_CASES = {

    "workspace_loads": """
response = client.get("/scientific-image/")

check_status(response, 200)
check_text(response, "Scientific Image Analysis")
""",

    "sidebar_navigation": """
response = client.get("/scientific-image/")

check_status(response, 200)
check_text(response, 'href="/scientific-image/"')
""",

    "valid_grayscale_upload": """
response = analyse(make_image())

check_status(response, 200)
check_text(response, "Scientific analysis overview")
check_text(response, "test.png")
""",

    "object_counting": """
response = analyse(make_image())

check_status(response, 200)
check_text(response, "Accepted objects")
check_text(response, "Detected objects")
check_text(response, 'data-original-count="2"')
""",

    "scientific_intensity": """
response = analyse(make_image())

check_status(response, 200)
check_text(response, "247.35")
check_text(response, "Grayscale")
""",

    "segmentation_coverage": """
response = analyse(make_image())

check_status(response, 200)
check_text(response, "3.0000")
check_text(response, "Foreground pixels")
""",

    "morphology_results": """
response = analyse(make_image())

check_status(response, 200)
check_text(response, "Scientific morphological analysis")
check_text(response, "Equivalent diameter")
""",

    "mathematical_transparency": """
response = analyse(make_image())

check_status(response, 200)
check_text(response, "Mathematical transparency")
check_text(response, "View Mathematical Calculations")
check_text(response, "Exact result")
""",

    "image_previews": """
response = analyse(make_image())

check_status(response, 200)

body = response.get_data(as_text=True)

assert body.count("data:image/png;base64,") >= 2
""",

    "manual_threshold": """
response = analyse(
    make_image(),
    method="manual",
    threshold="100",
)

check_status(response, 200)
check_text(response, 'data-original-count="2"')
""",

    "minimum_area_filter": """
response = analyse(
    make_image(),
    minimum_area="150",
)

check_status(response, 200)
check_text(response, 'data-original-count="1"')
check_text(response, "Below minimum object area")
""",

    "maximum_area_filter": """
response = analyse(
    make_image(),
    maximum_area="150",
)

check_status(response, 200)
check_text(response, 'data-original-count="1"')
check_text(response, "Above maximum object area")
""",

    "physical_calibration": """
response = analyse(
    make_image(),
    reference_pixels="20",
    reference_length="10",
    calibration_unit="um",
)

check_status(response, 200)
check_text(response, "Scientific scale calibration")
check_text(response, "0.25")
check_text(response, "Physical area")
""",

    "incomplete_calibration": """
response = analyse(
    make_image(),
    reference_pixels="20",
)

check_status(response, 400)
check_text(response, "reference physical length")
""",

    "invalid_calibration": """
response = analyse(
    make_image(),
    reference_pixels="0",
    reference_length="10",
    calibration_unit="um",
)

check_status(response, 400)
check_text(response, "greater than zero")
""",

    "rgb_channel_selection": """
response = analyse(
    make_image("rgb"),
    channel="red",
)

check_status(response, 200)
check_text(response, 'data-original-count="2"')
""",

    "rgb_requires_channel": """
response = analyse(make_image("rgb"))

check_status(response, 400)
check_text(response, "red, green or blue")
""",

    "sixteen_bit_precision": """
response = analyse(make_image("16bit"))

check_status(response, 200)
check_text(response, "50000")
check_text(response, "48530")
check_text(response, 'data-original-count="2"')
""",

    "missing_image": """
response = analyse()

check_status(response, 400)
check_text(response, "Please select a scientific image.")
""",

    "corrupted_image": """
response = analyse(
    BytesIO(b"not a real image"),
    filename="corrupted.png",
)

check_status(response, 400)
check_text(response, "Unable to read the image")
""",

    "unsupported_file_extension": """
response = analyse(
    make_image(),
    filename="unsupported.exe",
)

check_status(response, 400)
""",

    "invalid_threshold": """
response = analyse(
    make_image(),
    method="manual",
    threshold="256",
)

check_status(response, 400)
check_text(response, "Threshold must be between")
""",

    "invalid_connectivity": """
response = analyse(
    make_image(),
    connectivity="6",
)

check_status(response, 400)
check_text(response, "Connectivity must be either 4 or 8")
""",

    "invalid_area_range": """
response = analyse(
    make_image(),
    minimum_area="200",
    maximum_area="100",
)

check_status(response, 400)
check_text(response, "Maximum object area cannot be smaller")
""",

    "oversized_image_file": """
response = analyse(
    BytesIO(b"x" * (5 * 1024 * 1024 + 1)),
    filename="oversized.png",
)

check_status(response, 400)
""",

    "oversized_http_request": """
response = analyse(
    BytesIO(b"x" * (6 * 1024 * 1024 + 1)),
    filename="oversized.png",
)

check_status(response, 413)
check_text(response, "The uploaded request is too large.")
""",

    "workspace_pixel_limit": """
pixels = np.zeros(
    (2100, 2100), dtype=np.uint8
)

buffer = BytesIO()

Image.fromarray(pixels).save(
    buffer, format="PNG"
)

buffer.seek(0)

response = analyse(buffer)

check_status(response, 400)
check_text(response, "4 million pixels")
""",

    "workspace_object_limit": """
pixels = np.full(
    (100, 100), 255, dtype=np.uint8
)

pixels[::2, ::2] = 0

buffer = BytesIO()

Image.fromarray(pixels).save(
    buffer, format="PNG"
)

buffer.seek(0)

response = analyse(buffer)

check_status(response, 400)
check_text(response, "More than 1,000 connected objects")
""",

    "missing_csrf_token": """
response = client.post(
    "/scientific-image/analyse",
    data={
        "image": (make_image(), "test.png")
    },
    content_type="multipart/form-data",
)

check_status(response, 400)
check_text(response, "CSRF")
""",

    "invalid_csrf_token": """
response = analyse(
    make_image(),
    csrf_token="invalid-token",
)

check_status(response, 400)
check_text(response, "CSRF")
""",

    "researcher_review_interface": """
response = analyse(make_image())

check_status(response, 200)
check_text(response, 'id="si-review-confirmed"')
check_text(response, 'id="si-manual-count"')
check_text(response, 'id="si-correction-reason"')
check_text(response, 'id="si-complete-review"')
check_text(response, 'id="si-reset-review"')
check_text(response, 'data-original-count="2"')
""",

    "research_only_disclaimer": """
response = analyse(make_image())

check_status(response, 200)
check_text(response, "Research use only")
check_text(response, "not independently confirmed")
""",

}


@pytest.mark.parametrize(
    "case_name",
    list(TEST_CASES),
)
def test_scientific_image_integration(
    case_name,
    isolated_environment,
):

    script = (
        COMMON_SCRIPT
        + "\n"
        + TEST_CASES[case_name]
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=isolated_environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode == 0, (
        f"\nFailed integration case: {case_name}\n"
        f"{completed.stdout}\n"
        f"{completed.stderr}"
    )
