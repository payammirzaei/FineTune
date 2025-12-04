from datetime import datetime

from app import db


class Project(db.Model):
    """A labeling workspace/project, similar to a Roboflow project."""

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False, unique=True)
    task = db.Column(db.String(50), nullable=False, default="Object Detection")
    description = db.Column(db.Text, nullable=True)
    status = db.Column(db.String(20), nullable=False, default="Active")
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Project {self.name!r}>"


class Image(db.Model):
    """An uploaded image belonging to a project."""

    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(db.Integer, db.ForeignKey("project.id"), nullable=False)
    batch_id = db.Column(db.Integer, db.ForeignKey("batch.id"), nullable=True)  # Link to batch
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(500), nullable=False)
    width = db.Column(db.Integer, nullable=True)
    height = db.Column(db.Integer, nullable=True)
    file_size = db.Column(db.Integer, nullable=True)  # in bytes
    # Dataset split this image belongs to: train / val / test
    split = db.Column(db.String(10), nullable=False, default="train")
    # For preprocessing: link to source image if this is a preprocessed duplicate
    source_image_id = db.Column(db.Integer, db.ForeignKey("image.id"), nullable=True)
    dataset_version_id = db.Column(db.Integer, db.ForeignKey("dataset_version.id"), nullable=True)  # Which version created this
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    project = db.relationship("Project", backref="images")
    batch = db.relationship("Batch", backref="images")
    source_image = db.relationship("Image", remote_side=[id], backref="preprocessed_images")
    dataset_version = db.relationship("DatasetVersion", backref="generated_images")

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Image {self.original_filename!r} (Project {self.project_id})>"


class ClassLabel(db.Model):
    """Class labels for a project (e.g., 'car', 'person', 'bicycle')."""

    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(db.Integer, db.ForeignKey("project.id"), nullable=False)
    name = db.Column(db.String(100), nullable=False)
    color = db.Column(db.String(7), nullable=False, default="#3b82f6")  # Hex color
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    project = db.relationship("Project", backref="class_labels")

    __table_args__ = (db.UniqueConstraint("project_id", "name", name="unique_project_class"),)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<ClassLabel {self.name!r} (Project {self.project_id})>"


class Annotation(db.Model):
    """Bounding box annotations on images."""

    id = db.Column(db.Integer, primary_key=True)
    image_id = db.Column(db.Integer, db.ForeignKey("image.id"), nullable=False)
    class_label_id = db.Column(db.Integer, db.ForeignKey("class_label.id"), nullable=False)
    # YOLO format: normalized center x, center y, width, height
    x_center = db.Column(db.Float, nullable=False)
    y_center = db.Column(db.Float, nullable=False)
    width = db.Column(db.Float, nullable=False)
    height = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    image = db.relationship("Image", backref="annotations")
    class_label = db.relationship("ClassLabel", backref="annotations")

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Annotation (Image {self.image_id}, Class {self.class_label_id})>"


class Model(db.Model):
    """Uploaded PyTorch model files."""

    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(db.Integer, db.ForeignKey("project.id"), nullable=False)
    name = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text, nullable=True)
    architecture = db.Column(db.String(50), nullable=False, default="yolov8")  # yolov5, yolov8, yolov11, custom
    file_path = db.Column(db.String(500), nullable=False)
    file_size = db.Column(db.Integer, nullable=True)  # in bytes
    is_base = db.Column(db.Boolean, nullable=False, default=True)  # True for uploaded, False for fine-tuned
    parent_model_id = db.Column(db.Integer, db.ForeignKey("model.id"), nullable=True)  # For fine-tuned models
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    project = db.relationship("Project", backref="models")
    parent_model = db.relationship("Model", remote_side=[id], backref="fine_tuned_models")

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Model {self.name!r} (Project {self.project_id})>"


class DatasetVersion(db.Model):
    """A dataset version with augmentation settings."""

    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(db.Integer, db.ForeignKey("project.id"), nullable=False)
    name = db.Column(db.String(100), nullable=False)  # e.g., "v1", "v2"
    description = db.Column(db.Text, nullable=True)
    # Augmentation settings stored as JSON
    augmentation_config = db.Column(db.Text, nullable=True)  # JSON string
    train_split = db.Column(db.Float, nullable=False, default=0.7)
    val_split = db.Column(db.Float, nullable=False, default=0.2)
    test_split = db.Column(db.Float, nullable=False, default=0.1)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    project = db.relationship("Project", backref="dataset_versions")

    __table_args__ = (db.UniqueConstraint("project_id", "name", name="unique_project_version"),)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<DatasetVersion {self.name!r} (Project {self.project_id})>"


class Export(db.Model):
    """Exported dataset files."""

    id = db.Column(db.Integer, primary_key=True)
    dataset_version_id = db.Column(db.Integer, db.ForeignKey("dataset_version.id"), nullable=False)
    format = db.Column(db.String(20), nullable=False)  # yolo_v8, yolo_v11, coco
    file_path = db.Column(db.String(500), nullable=True)  # Path to zip file
    status = db.Column(db.String(20), nullable=False, default="pending")  # pending, processing, completed, failed
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    completed_at = db.Column(db.DateTime, nullable=True)

    dataset_version = db.relationship("DatasetVersion", backref="exports")

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Export {self.format!r} (Version {self.dataset_version_id})>"


class Dataset(db.Model):
    """Minimal example dataset model stored in SQLite."""

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False, unique=True)
    description = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Dataset {self.name!r}>"


class Batch(db.Model):
    """A batch of uploaded images."""

    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(db.Integer, db.ForeignKey("project.id"), nullable=False)
    name = db.Column(db.String(200), nullable=False)
    tags = db.Column(db.String(500), nullable=True)  # Comma-separated tags
    status = db.Column(db.String(20), nullable=False, default="unassigned")  # unassigned, annotating, completed
    labeler_name = db.Column(db.String(100), nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    project = db.relationship("Project", backref="batches")

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Batch {self.name!r} (Project {self.project_id})>"


class AnnotationJob(db.Model):
    """An annotation job linking images to batches and annotators."""

    id = db.Column(db.Integer, primary_key=True)
    batch_id = db.Column(db.Integer, db.ForeignKey("batch.id"), nullable=False)
    image_id = db.Column(db.Integer, db.ForeignKey("image.id"), nullable=False)
    status = db.Column(db.String(20), nullable=False, default="pending")  # pending, in_progress, completed
    labeler_name = db.Column(db.String(100), nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    completed_at = db.Column(db.DateTime, nullable=True)

    batch = db.relationship("Batch", backref="annotation_jobs")
    image = db.relationship("Image", backref="annotation_jobs")

    def __repr__(self) -> str:  # pragma: no cover
        return f"<AnnotationJob (Batch {self.batch_id}, Image {self.image_id})>"
