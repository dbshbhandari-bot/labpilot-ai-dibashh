
import os

from flask import Flask, request, render_template
from flask_wtf.csrf import CSRFProtect
from werkzeug.exceptions import RequestEntityTooLarge

from app.database.db import create_tables


csrf = CSRFProtect()


def create_app():
    app = Flask(__name__)

    # Load the secret key from the environment.
    secret_key = os.environ.get("LABPILOT_SECRET_KEY")

    if not secret_key:
        raise RuntimeError(
            "LABPILOT_SECRET_KEY is not configured. "
            "Set it before starting LabPilot AI."
        )

    app.config["SECRET_KEY"] = secret_key

    # Limit incoming HTTP request sizes to 6 MiB.
    app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024

    # Temporarily protect selected POST endpoints.
    app.config["WTF_CSRF_CHECK_DEFAULT"] = False

    csrf.init_app(app)

    # Register LabPilot AI blueprints.
    from app.routes.dashboard import dashboard_bp
    from app.routes.experiment_planner import experiment_planner_bp
    from app.routes.feedback import feedback_bp
    from app.routes.scientific_data import scientific_data_bp
    from app.routes.scientific_image import scientific_image_bp

    app.register_blueprint(dashboard_bp)
    app.register_blueprint(experiment_planner_bp)
    app.register_blueprint(feedback_bp)
    app.register_blueprint(scientific_data_bp)
    app.register_blueprint(scientific_image_bp)

    @app.before_request
    def protect_selected_forms():

        protected_endpoints = (
            "feedback.feedback_form",
            "experiment_planner.save_serial_dilution",
            "experiment_planner.save_ast",
            "experiment_planner.save_ast_methodology",
            "experiment_planner.add_ast_antibiotic",
            "experiment_planner.analyse_ast_experiment",
            "experiment_planner.update_ast_measurement",
            "scientific_data.upload_dataset",
            "scientific_image.analyse_image",
        )

        scientific_upload_endpoints = (
            "scientific_data.upload_dataset",
            "scientific_image.analyse_image",
        )

        # Reject oversized scientific upload requests
        # before parsing uploaded files or form data.
        if (
            request.method == "POST"
            and request.endpoint in scientific_upload_endpoints
        ):
            maximum_size = app.config["MAX_CONTENT_LENGTH"]

            if (
                request.content_length is not None
                and request.content_length > maximum_size
            ):
                raise RequestEntityTooLarge()

        # Apply CSRF protection to selected forms.
        if (
            request.method == "POST"
            and request.endpoint in protected_endpoints
        ):
            csrf.protect()

    @app.errorhandler(RequestEntityTooLarge)
    def handle_oversized_request(error):

        if request.endpoint == "scientific_data.upload_dataset":

            return render_template(
                "scientific_data_workspace.html",
                error=(
                    "The uploaded request is too large. "
                    "Please upload a CSV or XLSX dataset "
                    "no larger than 5 MiB."
                )
            ), 413

        if request.endpoint == "scientific_image.analyse_image":

            return render_template(
                "scientific_image_workspace.html",
                error=(
                    "The uploaded request is too large. "
                    "Please upload a supported scientific "
                    "image no larger than 5 MiB."
                )
            ), 413

        # Preserve the standard HTTP response for
        # other application endpoints.
        return error.get_response()

    # Create database tables if needed.
    create_tables()

    return app
