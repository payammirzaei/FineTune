from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from pathlib import Path

db = SQLAlchemy()


def create_app(test_config: dict | None = None) -> Flask:
    # Point templates to the project-level `templates/` directory
    app = Flask(
        __name__,
        instance_relative_config=True,
        template_folder="../templates",
    )

    # Default configuration
    app.config.from_mapping(
        SECRET_KEY="dev",  # TODO: override in production
        SQLALCHEMY_DATABASE_URI="sqlite:///" + str(
            Path(app.instance_path) / "app.db"
        ),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        UPLOAD_FOLDER=Path(app.instance_path) / "uploads",
        MODELS_FOLDER=Path(app.instance_path) / "models",
        EXPORTS_FOLDER=Path(app.instance_path) / "exports",
        # Allow larger model uploads (e.g. YOLOv11 .pt checkpoints)
        MAX_CONTENT_LENGTH=200 * 1024 * 1024,  # 200 MB max file size
    )

    # Allow test / local overrides
    if test_config is not None:
        app.config.update(test_config)

    # Ensure instance folder exists (where the SQLite file lives)
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    # Ensure uploads folder exists
    upload_folder = Path(app.config["UPLOAD_FOLDER"])
    upload_folder.mkdir(parents=True, exist_ok=True)
    # Ensure models folder exists
    models_folder = Path(app.config["MODELS_FOLDER"])
    models_folder.mkdir(parents=True, exist_ok=True)
    # Ensure exports folder exists
    exports_folder = Path(app.config["EXPORTS_FOLDER"])
    exports_folder.mkdir(parents=True, exist_ok=True)

    # Initialize extensions
    db.init_app(app)

    # Register blueprints
    from .routes.main import bp as main_bp

    app.register_blueprint(main_bp)

    return app


