import os
import json
import re
import colorsys
import zipfile
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from werkzeug.utils import secure_filename
from PIL import Image as PILImage

from flask import render_template, request, redirect, url_for, flash, jsonify, current_app

from app import db
from app.models import (
    Project,
    Image,
    ClassLabel,
    Annotation,
    Model,
    DatasetVersion,
    Export,
    Batch,
    AnnotationJob,
)
from app.routes import bp


def _image_url_from_path(raw_path: str) -> str:
    """Normalize stored image path to a browser-safe URL under /uploads/."""
    p = Path(raw_path)
    parts = list(p.parts)
    # Drop leading "uploads" prefix if present in the stored value
    if parts and parts[0] == "uploads":
        parts = parts[1:]
    rel = Path(*parts)
    return "/uploads/" + rel.as_posix()


@bp.get("/")
def index():
    """Upload landing page."""
    return render_template("upload.html")


@bp.get("/dashboard")
def dashboard():
    """Dashboard page with projects overview."""
    projects = Project.query.order_by(Project.created_at.desc()).all()

    # Get actual image counts and classes from database
    project_cards = []
    for p in projects:
        classes = ClassLabel.query.filter_by(project_id=p.id).order_by(ClassLabel.name).all()
        project_cards.append({
            "id": p.id,
            "name": p.name,
            "task": p.task,
            "images": Image.query.filter_by(project_id=p.id).count(),
            "classes": [c.name for c in classes],
            "status": p.status,
        })

    return render_template("dashboard.html", projects=project_cards)


@bp.post("/projects/<int:project_id>/import-annotations")
def import_annotations(project_id: int):
    """Import annotations from a ZIP file containing images and YOLO-format annotation files."""
    project = Project.query.get_or_404(project_id)
    
    if 'zip_file' not in request.files:
        return jsonify({"error": "No ZIP file provided"}), 400
    
    zip_file = request.files['zip_file']
    if zip_file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    if not zip_file.filename.endswith('.zip'):
        return jsonify({"error": "File must be a ZIP archive"}), 400
    
    # Create temporary directory for extraction
    temp_dir = Path(tempfile.mkdtemp())
    imported_count = 0
    errors = []
    
    try:
        # Save and extract ZIP
        zip_path = temp_dir / zip_file.filename
        zip_file.save(str(zip_path))
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
        
        # Find all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        image_files = []
        for ext in image_extensions:
            image_files.extend(temp_dir.rglob(f'*{ext}'))
            image_files.extend(temp_dir.rglob(f'*{ext.upper()}'))
        
        uploads_folder = Path(current_app.config["UPLOAD_FOLDER"])
        project_upload_dir = uploads_folder / str(project_id)
        project_upload_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path in image_files:
            try:
                # Get corresponding annotation file
                txt_path = img_path.with_suffix('.txt')
                if not txt_path.exists():
                    # Try with different case
                    txt_path = img_path.parent / (img_path.stem + '.txt')
                    if not txt_path.exists():
                        continue  # Skip images without annotations
                
                # Copy image to uploads folder
                filename = secure_filename(img_path.name)
                dest_path = project_upload_dir / filename
                shutil.copy2(img_path, dest_path)
                
                # Check if image already exists
                existing_image = Image.query.filter_by(
                    project_id=project_id,
                    original_filename=filename
                ).first()
                
                if existing_image:
                    image = existing_image
                else:
                    # Create new image record
                    image = Image(
                        project_id=project_id,
                        original_filename=filename,
                        file_path=f"uploads/{project_id}/{filename}",
                        split="train",  # Default to train split
                    )
                    db.session.add(image)
                    db.session.flush()  # Get image.id
                
                # Parse annotation file
                with open(txt_path, 'r') as f:
                    lines = f.readlines()
                
                # Delete existing annotations for this image
                Annotation.query.filter_by(image_id=image.id).delete()
                
                # Get image dimensions for validation
                try:
                    with PILImage.open(dest_path) as pil_img:
                        img_width, img_height = pil_img.size
                except Exception:
                    img_width, img_height = 1, 1  # Fallback
                
                # Parse each annotation line
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    
                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # Validate YOLO format (normalized 0-1)
                        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                                0 <= width <= 1 and 0 <= height <= 1):
                            continue
                        
                        # Get or create class label
                        # For now, use class_id as name if class doesn't exist
                        class_label = ClassLabel.query.filter_by(
                            project_id=project_id,
                            name=f"class_{class_id}"
                        ).first()
                        
                        if not class_label:
                            # Generate a color for the class
                            hue = (class_id * 137.508) % 360 / 360  # Golden angle
                            rgb = colorsys.hsv_to_rgb(hue, 0.7, 0.9)
                            color = f"#{int(rgb[0]*255):02x}{int(rgb[1]*255):02x}{int(rgb[2]*255):02x}"
                            
                            class_label = ClassLabel(
                                project_id=project_id,
                                name=f"class_{class_id}",
                                color=color,
                            )
                            db.session.add(class_label)
                            db.session.flush()
                        
                        # Create annotation
                        annotation = Annotation(
                            image_id=image.id,
                            class_label_id=class_label.id,
                            x_center=x_center,
                            y_center=y_center,
                            width=width,
                            height=height,
                        )
                        db.session.add(annotation)
                        imported_count += 1
                    except (ValueError, IndexError):
                        continue
                
                db.session.commit()
                
            except Exception as e:
                errors.append(f"Error processing {img_path.name}: {str(e)}")
                current_app.logger.exception("Error importing annotation for %s", img_path.name)
                db.session.rollback()
                continue
        
        if imported_count == 0 and not errors:
            return jsonify({"error": "No valid annotations found in ZIP file"}), 400
        
        return jsonify({
            "success": True,
            "imported_count": imported_count,
            "errors": errors[:10] if errors else []  # Limit error messages
        })
        
    except zipfile.BadZipFile:
        return jsonify({"error": "Invalid ZIP file"}), 400
    except Exception as e:
        current_app.logger.exception("Error importing annotations")
        return jsonify({"error": f"Failed to import annotations: {str(e)}"}), 500
    finally:
        # Clean up temporary directory
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


@bp.get("/models")
def models_overview():
    """Simple global models overview page for the sidebar link."""
    from app.models import Model  # local import to avoid circular issues

    models = (
        Model.query.join(Project, Model.project_id == Project.id)
        .order_by(Model.created_at.desc())
        .all()
    )

    rows = [
        {
            "id": m.id,
            "name": m.name,
            "architecture": m.architecture,
            "project_id": m.project_id,
            "project_name": m.project.name if m.project else "Unknown",
            "created_at": m.created_at.isoformat(),
            "is_base": m.is_base,
        }
        for m in models
    ]

    return render_template("models_overview.html", models=rows)


@bp.get("/exports")
def exports_overview():
    """Simple global exports overview page for the sidebar link."""
    from app.models import DatasetVersion, Export  # local import

    exports = (
        Export.query.join(DatasetVersion, Export.dataset_version_id == DatasetVersion.id)
        .join(Project, DatasetVersion.project_id == Project.id)
        .order_by(Export.created_at.desc())
        .all()
    )

    rows = []
    for exp in exports:
        dv = exp.dataset_version
        project = dv.project if dv else None
        rows.append(
            {
                "id": exp.id,
                "format": exp.format,
                "status": exp.status,
                "file_path": exp.file_path,
                "created_at": exp.created_at.isoformat(),
                "project_id": project.id if project else None,
                "project_name": project.name if project else "Unknown",
                "version_name": dv.name if dv else "Unknown",
            }
        )

    return render_template("exports_overview.html", exports=rows)


@bp.route("/projects/new", methods=["GET", "POST"])
def new_project():
    """Create a new labeling project."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        task = request.form.get("task", "Object Detection").strip()
        description = request.form.get("description", "").strip()

        if not name:
            flash("Project name is required.", "error")
            return redirect(url_for("main.new_project"))

        # Basic uniqueness check
        existing = Project.query.filter_by(name=name).first()
        if existing:
            flash("A project with that name already exists.", "error")
            return redirect(url_for("main.new_project"))

        project = Project(name=name, task=task, description=description)
        db.session.add(project)
        db.session.commit()

        flash("Project created.", "success")
        return redirect(url_for("main.project_detail", project_id=project.id))

    return render_template("new_project.html")


@bp.delete("/projects/<int:project_id>")
def delete_project(project_id: int):
    """Delete a project and all its associated files and data."""
    project = Project.query.get_or_404(project_id)
    
    import shutil
    
    # Get all related data before deletion
    images = Image.query.filter_by(project_id=project_id).all()
    models = Model.query.filter_by(project_id=project_id).all()
    dataset_versions = DatasetVersion.query.filter_by(project_id=project_id).all()
    classes = ClassLabel.query.filter_by(project_id=project_id).all()
    batches = Batch.query.filter_by(project_id=project_id).all()
    
    # Delete all images and their files
    for image in images:
        # Delete annotations for this image
        Annotation.query.filter_by(image_id=image.id).delete()
        # Delete annotation jobs for this image
        AnnotationJob.query.filter_by(image_id=image.id).delete()
        # Delete image file
        try:
            path = _resolve_image_disk_path(image)
            if path.exists():
                path.unlink()
        except Exception:
            current_app.logger.exception("Failed to remove image file for image %s", image.id)
        db.session.delete(image)
    
    # Delete all models and their files
    for model in models:
        try:
            path = _resolve_model_disk_path(model)
            if path.exists():
                path.unlink()
        except Exception:
            current_app.logger.exception("Failed to remove model file for model %s", model.id)
        db.session.delete(model)
    
    # Delete all dataset versions and their exports
    for version in dataset_versions:
        exports = Export.query.filter_by(dataset_version_id=version.id).all()
        # Delete export files
        exports_folder = Path(current_app.config["EXPORTS_FOLDER"])
        for export in exports:
            if export.file_path:
                try:
                    export_file_path = exports_folder / export.file_path.replace("\\", "/")
                    if export_file_path.exists():
                        export_file_path.unlink()
                except Exception:
                    current_app.logger.exception("Failed to remove export file for export %s", export.id)
            db.session.delete(export)
        db.session.delete(version)
    
    # Delete all classes (annotations already deleted above)
    for class_label in classes:
        db.session.delete(class_label)
    
    # Delete all batches (annotation jobs already deleted above)
    for batch in batches:
        db.session.delete(batch)
    
    # Delete project directories
    uploads_folder = Path(current_app.config["UPLOAD_FOLDER"])
    models_folder = Path(current_app.config["MODELS_FOLDER"])
    exports_folder = Path(current_app.config["EXPORTS_FOLDER"])
    
    # Delete project uploads directory
    project_uploads_dir = uploads_folder / str(project_id)
    if project_uploads_dir.exists():
        try:
            shutil.rmtree(project_uploads_dir, ignore_errors=True)
        except Exception:
            current_app.logger.exception("Failed to remove project uploads directory")
    
    # Delete project models directory
    project_models_dir = models_folder / str(project_id)
    if project_models_dir.exists():
        try:
            shutil.rmtree(project_models_dir, ignore_errors=True)
        except Exception:
            current_app.logger.exception("Failed to remove project models directory")
    
    # Delete project exports directory
    project_exports_dir = exports_folder / f"project_{project_id}"
    if project_exports_dir.exists():
        try:
            shutil.rmtree(project_exports_dir, ignore_errors=True)
        except Exception:
            current_app.logger.exception("Failed to remove project exports directory")
    
    # Finally, delete the project record
    db.session.delete(project)
    db.session.commit()
    
    return jsonify({"success": True, "message": f"Project '{project.name}' and all associated files deleted."})


@bp.get("/projects/<int:project_id>")
def project_detail(project_id: int):
    """Project detail page with tabs for images, annotation, models, and exports."""
    project = Project.query.get_or_404(project_id)
    images = Image.query.filter_by(project_id=project_id).order_by(Image.created_at.desc()).all()
    classes = ClassLabel.query.filter_by(project_id=project_id).order_by(ClassLabel.name).all()
    models = Model.query.filter_by(project_id=project_id).order_by(Model.created_at.desc()).all()
    dataset_versions = DatasetVersion.query.filter_by(project_id=project_id).order_by(DatasetVersion.created_at.desc()).all()
    
    # Get exports for all versions in this project
    exports = []
    for version in dataset_versions:
        version_exports = Export.query.filter_by(dataset_version_id=version.id).order_by(Export.created_at.desc()).all()
        for exp in version_exports:
            exports.append({
                "id": exp.id,
                "version_id": version.id,
                "version_name": version.name,
                "format": exp.format,
                "file_path": exp.file_path,
                "status": exp.status,
                "created_at": exp.created_at.isoformat(),
            })

    # Compute annotation status per image
    image_annotation_counts = {
        img.id: Annotation.query.filter_by(image_id=img.id).count() for img in images
    }
    annotated_images_count = sum(1 for count in image_annotation_counts.values() if count > 0)

    view_model = {
        "id": project.id,
        "name": project.name,
        "task": project.task,
        "description": project.description or "",
        "images_count": len(images),
        "annotated_images_count": annotated_images_count,
        "unannotated_images_count": len(images) - annotated_images_count,
        "classes": [{"id": c.id, "name": c.name, "color": c.color} for c in classes],
        "images": [
            {
                "id": img.id,
                "filename": img.original_filename,
                "file_path": img.file_path,
                "url": _image_url_from_path(img.file_path),
                "created_at": img.created_at.isoformat(),
                "split": img.split or "train",
                "has_annotations": image_annotation_counts.get(img.id, 0) > 0,
            }
            for img in images
        ],
        "models": [
            {
                "id": m.id,
                "name": m.name,
                "architecture": m.architecture,
                "is_base": m.is_base,
                "created_at": m.created_at.isoformat(),
            }
            for m in models
        ],
        "dataset_versions": [
            {
                "id": dv.id,
                "name": dv.name,
                "description": dv.description,
                "created_at": dv.created_at.isoformat(),
                "train_split": dv.train_split,
                "val_split": dv.val_split,
                "test_split": dv.test_split,
                "augmentation_config": dv.augmentation_config,
            }
            for dv in dataset_versions
        ],
        "exports": exports,
    }

    return render_template("project_detail.html", project=view_model)


@bp.get("/projects/<int:project_id>/dataset")
def project_dataset(project_id: int):
    """Dataset grid page with train/val/test splits."""
    project = Project.query.get_or_404(project_id)

    # Current split filter from query param
    active_split = request.args.get("split", "all").lower()
    valid_splits = {"all", "train", "val", "test"}
    if active_split not in valid_splits:
        active_split = "all"

    # Base query
    query = Image.query.filter_by(project_id=project_id)
    if active_split in {"train", "val", "test"}:
        query = query.filter_by(split=active_split)

    images = query.order_by(Image.created_at.desc()).all()

    # Counts per split
    counts = {
        "train": Image.query.filter_by(project_id=project_id, split="train").count(),
        "val": Image.query.filter_by(project_id=project_id, split="val").count(),
        "test": Image.query.filter_by(project_id=project_id, split="test").count(),
    }

    # Build view model
    image_cards = []
    for img in images:
        has_ann = Annotation.query.filter_by(image_id=img.id).count() > 0
        image_cards.append(
            {
                "id": img.id,
                "filename": img.original_filename,
                "url": _image_url_from_path(img.file_path),
                "split": img.split or "train",
                "has_annotations": has_ann,
            }
        )

    # Get classes for the project
    classes = ClassLabel.query.filter_by(project_id=project_id).order_by(ClassLabel.name).all()
    
    view_model = {
        "project": {
            "id": project.id,
            "name": project.name,
            "task": project.task,
            "classes": [{"id": c.id, "name": c.name, "color": c.color} for c in classes],
        },
        "active_split": active_split,
        "counts": counts,
        "images": image_cards,
    }

    return render_template("dataset.html", data=view_model)


@bp.get("/projects/<int:project_id>/annotate")
def annotate_workflow(project_id: int):
    """Annotation workflow page with Unassigned, Annotating, and Dataset columns."""
    project = Project.query.get_or_404(project_id)
    
    # Get batches grouped by status
    unassigned_batches = Batch.query.filter_by(project_id=project_id, status="unassigned").order_by(Batch.created_at.desc()).all()
    annotating_batches = Batch.query.filter_by(project_id=project_id, status="annotating").order_by(Batch.created_at.desc()).all()
    completed_batches = Batch.query.filter_by(project_id=project_id, status="completed").order_by(Batch.created_at.desc()).all()
    
    # Format batches with image counts
    def format_batch(batch):
        image_count = Image.query.filter_by(batch_id=batch.id).count()
        return {
            "id": batch.id,
            "name": batch.name,
            "labeler": batch.labeler_name or "Unassigned",
            "image_count": image_count,
            "created_at": batch.created_at,
            "tags": batch.tags or "",
        }
    
    view_model = {
        "project": {
            "id": project.id,
            "name": project.name,
            "task": project.task,
        },
        "unassigned": {
            "batches": [format_batch(b) for b in unassigned_batches],
            "count": len(unassigned_batches),
        },
        "annotating": {
            "batches": [format_batch(b) for b in annotating_batches],
            "count": len(annotating_batches),
        },
        "dataset": {
            "batches": [format_batch(b) for b in completed_batches],
            "count": len(completed_batches),
            "total_images": Image.query.filter_by(project_id=project_id).count(),
        },
    }
    
    return render_template("annotate_workflow.html", data=view_model)


@bp.post("/upload/create-project")
def create_project_from_upload():
    """Create a project from the upload page."""
    data = request.get_json()
    name = data.get("name", "").strip()
    tags = data.get("tags", "").strip()

    if not name:
        return jsonify({"error": "Project name is required"}), 400

    # Generate unique name if needed
    base_name = name
    counter = 1
    while Project.query.filter_by(name=name).first():
        name = f"{base_name} ({counter})"
        counter += 1

    project = Project(name=name, task="Object Detection", description=f"Tags: {tags}" if tags else None)
    db.session.add(project)
    db.session.commit()

    return jsonify({"success": True, "project_id": project.id, "project_name": project.name})


@bp.post("/projects/<int:project_id>/upload")
def upload_image(project_id: int):
    """Handle image upload via drag-and-drop or file input."""
    project = Project.query.get_or_404(project_id)

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    # Validate file extension
    allowed_extensions = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        return jsonify({"error": f"File type {file_ext} not allowed"}), 400

    # Get batch name from request or create default
    batch_name = request.form.get("batch_name", "")
    if not batch_name:
        now = datetime.now()
        batch_name = f"Uploaded on {now.strftime('%m/%d/%y')} at {now.strftime('%I:%M %p').lower()}"

    # Get or create batch
    batch = Batch.query.filter_by(project_id=project_id, name=batch_name).first()
    if not batch:
        tags = request.form.get("tags", "")
        batch = Batch(
            project_id=project_id,
            name=batch_name,
            tags=tags,
            status="unassigned"
        )
        db.session.add(batch)
        db.session.flush()

    # Secure filename and create project-specific directory
    original_filename = file.filename
    safe_filename = secure_filename(original_filename)
    upload_folder = Path(current_app.config["UPLOAD_FOLDER"]) / str(project_id)
    upload_folder.mkdir(parents=True, exist_ok=True)

    # Generate unique filename if file already exists
    file_path = upload_folder / safe_filename
    counter = 1
    while file_path.exists():
        stem = Path(safe_filename).stem
        suffix = Path(safe_filename).suffix
        file_path = upload_folder / f"{stem}_{counter}{suffix}"
        counter += 1

    # Save file
    file.save(str(file_path))

    # Get image dimensions
    try:
        with PILImage.open(file_path) as img:
            width, height = img.size
    except Exception:
        width, height = None, None

    # Dataset split (optional, defaults to train)
    split = request.form.get("split", "train").lower()
    if split not in {"train", "val", "test"}:
        split = "train"

    # Store in database; path is relative to the uploads root (use POSIX separators)
    uploads_root = Path(current_app.config["UPLOAD_FOLDER"])
    relative_path = file_path.relative_to(uploads_root).as_posix()

    db_image = Image(
        project_id=project_id,
        batch_id=batch.id,
        filename=file_path.name,
        original_filename=original_filename,
        file_path=relative_path,
        width=width,
        height=height,
        file_size=file_path.stat().st_size,
        split=split,
    )
    db.session.add(db_image)
    db.session.commit()

    return jsonify(
        {
            "success": True,
            "image": {
                "id": db_image.id,
                "filename": db_image.original_filename,
                "file_path": db_image.file_path,
                "url": _image_url_from_path(db_image.file_path),
            },
        }
    )


@bp.delete("/projects/<int:project_id>/images/<int:image_id>")
def delete_image(project_id: int, image_id: int):
    """Delete an image, its annotations, jobs, and underlying file."""
    project = Project.query.get_or_404(project_id)
    image = Image.query.filter_by(id=image_id, project_id=project_id).first_or_404()

    # Delete related annotation jobs
    AnnotationJob.query.filter_by(image_id=image.id).delete()
    # Delete related annotations
    Annotation.query.filter_by(image_id=image.id).delete()

    # Best-effort: remove image file from disk
    try:
        path = _resolve_image_disk_path(image)
        if path.exists():
            path.unlink()
    except Exception:
        current_app.logger.exception("Failed to remove image file for image %s", image.id)

    db.session.delete(image)
    db.session.commit()

    return jsonify({"success": True})

@bp.get("/uploads/<path:filename>")
def serve_upload(filename: str):
    """Serve uploaded images."""
    from flask import send_from_directory

    # filename format: "project_id/image_filename.jpg" or possibly
    # "uploads/project_id/image_filename.jpg" from older rows.
    upload_folder = Path(current_app.config["UPLOAD_FOLDER"])
    path_obj = Path(filename)

    # If the first part is an extra "uploads" prefix, drop it
    if path_obj.parts and path_obj.parts[0] == "uploads":
        path_obj = Path(*path_obj.parts[1:])

    # Split to get directory and file
    parts = path_obj.parts
    if len(parts) == 2:
        project_dir = parts[0]
        image_file = parts[1]
        return send_from_directory(str(upload_folder / project_dir), image_file)
    else:
        # Fallback: try direct file
        return send_from_directory(str(upload_folder), str(path_obj))


@bp.post("/projects/<int:project_id>/models/upload")
def upload_model(project_id: int):
    """Handle model (.pt) file upload."""
    project = Project.query.get_or_404(project_id)

    if "model" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["model"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not file.filename.endswith(".pt"):
        return jsonify({"error": "Only .pt files are allowed"}), 400

    # Get model metadata from form
    model_name = request.form.get("name", file.filename)
    architecture = request.form.get("architecture", "yolov8")
    description = request.form.get("description", "")

    # Save model file
    safe_filename = secure_filename(file.filename)
    models_folder = Path(current_app.config["MODELS_FOLDER"]) / str(project_id)
    models_folder.mkdir(parents=True, exist_ok=True)

    file_path = models_folder / safe_filename
    counter = 1
    while file_path.exists():
        stem = Path(safe_filename).stem
        file_path = models_folder / f"{stem}_{counter}.pt"
        counter += 1

    file.save(str(file_path))

    # Store in database using POSIX separators
    relative_path = file_path.relative_to(
        Path(current_app.config["MODELS_FOLDER"])
    ).as_posix()
    db_model = Model(
        project_id=project_id,
        name=model_name,
        description=description,
        architecture=architecture,
        file_path=relative_path,
        file_size=file_path.stat().st_size,
        is_base=True,
    )
    db.session.add(db_model)
    db.session.commit()

    return jsonify(
        {
            "success": True,
            "model": {
                "id": db_model.id,
                "name": db_model.name,
                "architecture": db_model.architecture,
            },
        }
    )


@bp.delete("/projects/<int:project_id>/models/<int:model_id>")
def delete_model(project_id: int, model_id: int):
    """Delete a model record (and best-effort remove its file from disk)."""
    project = Project.query.get_or_404(project_id)
    model = Model.query.filter_by(id=model_id, project_id=project_id).first_or_404()

    # Best-effort: try removing the model file from disk
    try:
        path = _resolve_model_disk_path(model)
        if path.exists():
            path.unlink()
    except Exception:
        # Don't fail the request if file deletion fails; log if needed
        current_app.logger.exception("Failed to remove model file for model %s", model.id)

    db.session.delete(model)
    db.session.commit()

    return jsonify({"success": True})


def _resolve_image_disk_path(image: Image) -> Path:
    """Return absolute path on disk for an Image row, handling legacy prefixes."""
    uploads_folder = Path(current_app.config["UPLOAD_FOLDER"])
    # image.file_path can be like "1/5.png" or "uploads/1/5.png" or use backslashes
    raw_path = Path(str(image.file_path).replace("\\", "/"))
    parts = list(raw_path.parts)
    if parts and parts[0].lower() == "uploads":
        parts = parts[1:]
    rel_path = Path(*parts)
    return uploads_folder / rel_path


def _resolve_model_disk_path(model: Model) -> Path:
    """Return absolute path on disk for a Model row, with a best-effort fallback."""
    models_root = Path(current_app.config["MODELS_FOLDER"])
    # Database stores path relative to MODELS_FOLDER
    candidate = models_root / Path(str(model.file_path))
    if candidate.exists():
        return candidate

    # Fallback: allow models that were dropped under `app/models/` directly
    app_models_dir = Path(current_app.root_path) / "models"
    alt = app_models_dir / Path(str(model.file_path))
    if alt.exists():
        return alt

    # Last resort: return the primary candidate (even if missing) so callers
    # can surface a clear error message.
    return candidate


# Class management routes
@bp.post("/projects/<int:project_id>/classes")
def create_class(project_id: int):
    """Create a new class label for a project."""
    project = Project.query.get_or_404(project_id)
    data = request.get_json()

    name = data.get("name", "").strip()
    color = data.get("color", "#3b82f6")

    if not name:
        return jsonify({"error": "Class name is required"}), 400

    # Check for duplicate
    existing = ClassLabel.query.filter_by(project_id=project_id, name=name).first()
    if existing:
        return jsonify({"error": "Class with this name already exists"}), 400

    class_label = ClassLabel(project_id=project_id, name=name, color=color)
    db.session.add(class_label)
    db.session.commit()

    return jsonify(
        {
            "success": True,
            "class": {"id": class_label.id, "name": class_label.name, "color": class_label.color},
        }
    )


@bp.get("/projects/<int:project_id>/classes")
def list_classes(project_id: int):
    """List all classes for a project."""
    project = Project.query.get_or_404(project_id)
    classes = ClassLabel.query.filter_by(project_id=project_id).order_by(ClassLabel.name).all()

    return jsonify(
        [
            {"id": c.id, "name": c.name, "color": c.color}
            for c in classes
        ]
    )


@bp.delete("/projects/<int:project_id>/classes/<int:class_id>")
def delete_class(project_id: int, class_id: int):
    """Delete a class label and all its annotations."""
    class_label = ClassLabel.query.filter_by(id=class_id, project_id=project_id).first_or_404()
    
    # Delete all annotations using this class
    annotations = Annotation.query.filter_by(class_label_id=class_id).all()
    annotations_count = len(annotations)
    for annotation in annotations:
        db.session.delete(annotation)
    
    # Delete the class label
    db.session.delete(class_label)
    db.session.commit()

    return jsonify({
        "success": True,
        "deleted_annotations": annotations_count
    })


# Annotation routes
@bp.get("/projects/<int:project_id>/images/<int:image_id>/annotate")
def annotation_editor(project_id: int, image_id: int):
    """Annotation editor page for a specific image."""
    project = Project.query.get_or_404(project_id)
    image = Image.query.filter_by(id=image_id, project_id=project_id).first_or_404()
    classes = ClassLabel.query.filter_by(project_id=project_id).order_by(ClassLabel.name).all()
    annotations = Annotation.query.filter_by(image_id=image_id).all()

    return render_template(
        "annotation_editor.html",
        project=project,
        image=image,
        image_url=_image_url_from_path(image.file_path),
        image_split=image.split or "train",
        classes=[{"id": c.id, "name": c.name, "color": c.color} for c in classes],
        annotations=[
            {
                "id": a.id,
                "class_label_id": a.class_label_id,
                "class_name": a.class_label.name,
                "x_center": a.x_center,
                "y_center": a.y_center,
                "width": a.width,
                "height": a.height,
            }
            for a in annotations
        ],
    )


@bp.post("/projects/<int:project_id>/images/<int:image_id>/auto-annotate")
def auto_annotate_image(project_id: int, image_id: int):
    """Run the latest uploaded model for this project on the image and create annotations.

    This endpoint expects a YOLO-style .pt model (e.g., YOLOv8) uploaded via the Models tab.
    It performs inference, maps detected class names to existing ClassLabel rows by name,
    and creates annotations in normalized YOLO format.
    """
    # Import lazily so the app can still start if ultralytics/torch is not installed.
    try:
        from ultralytics import YOLO  # type: ignore[import]
    except Exception as exc:  # pragma: no cover - environment-specific
        return jsonify({"error": f"ultralytics is not installed: {exc}"}), 500

    project = Project.query.get_or_404(project_id)
    image = Image.query.filter_by(id=image_id, project_id=project_id).first_or_404()

    # Choose the most recently uploaded model for this project
    model_row = (
        Model.query.filter_by(project_id=project_id)
        .order_by(Model.created_at.desc())
        .first()
    )
    if not model_row:
        return jsonify({"error": "No model uploaded for this project yet."}), 400

    model_path = _resolve_model_disk_path(model_row)
    if not model_path.exists():
        return jsonify(
            {
                "error": (
                    "Model file not found on disk. "
                    f"Expected at: {model_path}"
                )
            }
        ), 500

    image_path = _resolve_image_disk_path(image)
    if not image_path.exists():
        return jsonify(
            {"error": f"Image file not found on disk at: {image_path}"}
        ), 404

    # Optional: allow confidence threshold override via JSON body
    # Lower default to 0.25 to catch more detections
    payload = request.get_json(silent=True) or {}
    conf = float(payload.get("confidence", 0.25))

    try:
        yolo_model = YOLO(str(model_path))
    except Exception as exc:  # pragma: no cover - model/env specific
        return jsonify({"error": f"Failed to load model: {exc}"}), 500

    try:
        results = yolo_model(str(image_path), conf=conf, verbose=False)
    except Exception as exc:  # pragma: no cover - inference specific
        return jsonify({"error": f"Inference failed: {exc}"}), 500

    if not results:
        return jsonify({"error": "No inference results returned."}), 500

    result = results[0]
    
    # Get model's class names
    model_class_names = {}
    if hasattr(result, "names"):
        model_class_names = result.names
    elif hasattr(yolo_model, "names"):
        model_class_names = yolo_model.names
    
    # Debug: collect all detected classes
    detected_classes = set()
    unmatched_classes = set()
    
    if result.boxes is None or len(result.boxes) == 0:
        return jsonify({
            "success": True, 
            "annotations": [],
            "debug": {
                "message": "Model did not detect any objects at this confidence threshold.",
                "confidence_threshold": conf,
                "model_class_names": list(model_class_names.values()) if model_class_names else []
            }
        })

    width = float(result.orig_shape[1])
    height = float(result.orig_shape[0])

    # Map detected class names to project ClassLabel rows
    class_labels = ClassLabel.query.filter_by(project_id=project_id).all()
    label_by_name = {c.name.lower().strip(): c for c in class_labels}  # Case-insensitive matching
    project_class_names = [c.name for c in class_labels]
    
    # Track newly created classes
    created_classes = []

    created_annotations = []

    try:
        boxes_xyxy = result.boxes.xyxy.cpu().tolist()
        boxes_cls = result.boxes.cls.cpu().tolist()
        boxes_conf = result.boxes.conf.cpu().tolist()
    except Exception:
        # Fallback if tensors are already plain lists
        boxes_xyxy = result.boxes.xyxy
        boxes_cls = result.boxes.cls
        boxes_conf = getattr(result.boxes, "conf", [None] * len(boxes_xyxy))

    def get_or_create_class_label(class_name: str):
        """Get existing class label or create a new one if it doesn't exist."""
        # Try exact match first (case-insensitive)
        normalized = class_name.lower().strip()
        class_label = label_by_name.get(normalized)
        
        if class_label:
            return class_label
        
        # Try matching by removing common file extensions (e.g., "OUTPUT_JOINED.glb" -> "OUTPUT_JOINED")
        # Remove extensions like .glb, .obj, .fbx, etc.
        name_without_ext = re.sub(r'\.(glb|obj|fbx|dae|3ds|blend|ply|stl)$', '', class_name, flags=re.IGNORECASE).strip()
        if name_without_ext and name_without_ext != class_name:
            normalized_clean = name_without_ext.lower().strip()
            class_label = label_by_name.get(normalized_clean)
            if class_label:
                return class_label
        
        # Try matching by removing the extension part (everything after last dot)
        if '.' in class_name:
            base_name = class_name.rsplit('.', 1)[0].strip()
            normalized_base = base_name.lower().strip()
            class_label = label_by_name.get(normalized_base)
            if class_label:
                return class_label
        
        # No match found - create a new class label
        # Use the cleaned name (without extension) if it looks like a file extension
        final_name = name_without_ext if name_without_ext and name_without_ext != class_name else class_name
        
        # Check if a class with this exact name already exists (case-sensitive check)
        existing = ClassLabel.query.filter_by(project_id=project_id, name=final_name).first()
        if existing:
            label_by_name[final_name.lower().strip()] = existing
            return existing
        
        # Generate a color for the new class (cycle through some nice colors)
        import colorsys
        num_classes = len(class_labels) + len(created_classes)
        hue = (num_classes * 0.618) % 1.0  # Golden ratio for color distribution
        rgb = colorsys.hsv_to_rgb(hue, 0.7, 0.9)
        color = f"#{int(rgb[0]*255):02x}{int(rgb[1]*255):02x}{int(rgb[2]*255):02x}"
        
        new_class = ClassLabel(
            project_id=project_id,
            name=final_name,
            color=color,
        )
        db.session.add(new_class)
        db.session.flush()  # Get the ID
        
        label_by_name[final_name.lower().strip()] = new_class
        created_classes.append(new_class)
        project_class_names.append(final_name)
        
        return new_class

    for (x1, y1, x2, y2), cls_idx, score in zip(
        boxes_xyxy, boxes_cls, boxes_conf
    ):
        try:
            cls_idx_int = int(cls_idx)
        except Exception:
            continue

        class_name = model_class_names.get(cls_idx_int) if model_class_names else None
        if not class_name:
            continue
        
        detected_classes.add(class_name)

        # Get or create the class label (auto-creates if missing)
        class_label = get_or_create_class_label(class_name)

        # Convert xyxy to normalized YOLO (x_center, y_center, w, h)
        x_center_abs = (float(x1) + float(x2)) / 2.0
        y_center_abs = (float(y1) + float(y2)) / 2.0
        w_abs = float(x2) - float(x1)
        h_abs = float(y2) - float(y1)

        if width <= 0 or height <= 0:
            continue

        x_center = x_center_abs / width
        y_center = y_center_abs / height
        w = w_abs / width
        h = h_abs / height

        # Clamp values into [0, 1] just in case
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))

        annotation = Annotation(
            image_id=image.id,
            class_label_id=class_label.id,
            x_center=x_center,
            y_center=y_center,
            width=w,
            height=h,
        )
        db.session.add(annotation)
        db.session.flush()  # Get generated id without full commit yet

        created_annotations.append(
            {
                "id": annotation.id,
                "class_label_id": class_label.id,
                "class_name": class_label.name,
                "x_center": x_center,
                "y_center": y_center,
                "width": w,
                "height": h,
                "confidence": float(score) if score is not None else None,
            }
        )

    db.session.commit()

    # Build debug info
    created_class_names = [c.name for c in created_classes]
    debug_info = {
        "confidence_threshold": conf,
        "total_detections": len(boxes_xyxy),
        "matched_annotations": len(created_annotations),
        "model_class_names": list(model_class_names.values()) if model_class_names else [],
        "project_class_names": project_class_names,
        "detected_classes": list(detected_classes),
        "created_classes": created_class_names,
        "unmatched_classes": list(unmatched_classes),
    }
    
    if len(created_annotations) == 0 and len(boxes_xyxy) > 0:
        # This shouldn't happen now since we auto-create classes, but keep as fallback
        return jsonify({
            "success": False,
            "error": (
                f"Model detected {len(boxes_xyxy)} object(s) but failed to create annotations. "
                f"Detected classes: {list(detected_classes)}."
            ),
            "annotations": [],
            "debug": debug_info
        }), 200
    
    # Success message
    success_msg = f"Created {len(created_annotations)} annotation(s)"
    if created_class_names:
        success_msg += f" and {len(created_class_names)} new class(es): {', '.join(created_class_names)}"
    
    return jsonify({
        "success": True, 
        "annotations": created_annotations,
        "created_classes": [{"id": c.id, "name": c.name, "color": c.color} for c in created_classes],
        "message": success_msg,
        "debug": debug_info
    })


@bp.post("/projects/<int:project_id>/images/<int:image_id>/annotations")
def create_annotation(project_id: int, image_id: int):
    """Create a new annotation."""
    image = Image.query.filter_by(id=image_id, project_id=project_id).first_or_404()
    data = request.get_json()

    class_label_id = data.get("class_label_id")
    x_center = float(data.get("x_center", 0))
    y_center = float(data.get("y_center", 0))
    width = float(data.get("width", 0))
    height = float(data.get("height", 0))

    if not class_label_id:
        return jsonify({"error": "class_label_id is required"}), 400

    # Validate class belongs to project
    class_label = ClassLabel.query.filter_by(id=class_label_id, project_id=project_id).first_or_404()

    annotation = Annotation(
        image_id=image_id,
        class_label_id=class_label_id,
        x_center=x_center,
        y_center=y_center,
        width=width,
        height=height,
    )
    db.session.add(annotation)
    db.session.commit()

    return jsonify(
        {
            "success": True,
            "annotation": {
                "id": annotation.id,
                "class_label_id": annotation.class_label_id,
                "class_name": class_label.name,
                "x_center": annotation.x_center,
                "y_center": annotation.y_center,
                "width": annotation.width,
                "height": annotation.height,
            },
        }
    )


@bp.put("/projects/<int:project_id>/annotations/<int:annotation_id>")
def update_annotation(project_id: int, annotation_id: int):
    """Update an annotation's bounding box coordinates."""
    annotation = Annotation.query.get_or_404(annotation_id)
    
    # Verify it belongs to the project
    if annotation.image.project_id != project_id:
        return jsonify({"error": "Annotation not found"}), 404

    data = request.get_json()
    
    annotation.x_center = float(data.get("x_center", annotation.x_center))
    annotation.y_center = float(data.get("y_center", annotation.y_center))
    annotation.width = float(data.get("width", annotation.width))
    annotation.height = float(data.get("height", annotation.height))
    
    db.session.commit()

    return jsonify(
        {
            "success": True,
            "annotation": {
                "id": annotation.id,
                "x_center": annotation.x_center,
                "y_center": annotation.y_center,
                "width": annotation.width,
                "height": annotation.height,
            },
        }
    )


@bp.delete("/projects/<int:project_id>/annotations/<int:annotation_id>")
def delete_annotation(project_id: int, annotation_id: int):
    """Delete an annotation."""
    annotation = Annotation.query.get_or_404(annotation_id)
    
    # Verify it belongs to the project
    if annotation.image.project_id != project_id:
        return jsonify({"error": "Annotation not found"}), 404

    db.session.delete(annotation)
    db.session.commit()

    return jsonify({"success": True})


@bp.put("/projects/<int:project_id>/images/<int:image_id>/split")
def update_image_split(project_id: int, image_id: int):
    """Update the dataset split (train/val/test) for an image."""
    image = Image.query.filter_by(id=image_id, project_id=project_id).first_or_404()
    data = request.get_json()
    
    split = data.get("split", "train").lower()
    if split not in {"train", "val", "test"}:
        return jsonify({"error": "Invalid split. Must be 'train', 'val', or 'test'"}), 400
    
    image.split = split
    db.session.commit()
    
    return jsonify({"success": True, "split": split})


@bp.post("/projects/<int:project_id>/images/<int:image_id>/augment")
def augment_image(project_id: int, image_id: int):
    """Create an augmented copy of an image."""
    from PIL import ImageEnhance
    
    image = Image.query.filter_by(id=image_id, project_id=project_id).first_or_404()
    data = request.get_json()
    
    rotation = data.get("rotation", 0)
    brightness = data.get("brightness", 1.0)
    horizontal_flip = data.get("horizontal_flip", False)
    
    # Load original image
    uploads_folder = Path(current_app.config["UPLOAD_FOLDER"])
    # image.file_path can be like "1/5.png" or "uploads/1/5.png" or use backslashes
    raw_path = Path(image.file_path.replace("\\", "/"))
    parts = list(raw_path.parts)
    if parts and parts[0] == "uploads":
        parts = parts[1:]
    rel_path = Path(*parts)
    original_path = uploads_folder / rel_path
    
    if not original_path.exists():
        return jsonify({"error": "Original image file not found"}), 404
    
    # Open and apply augmentations
    with PILImage.open(original_path) as img:
        # Rotate
        if rotation != 0:
            img = img.rotate(rotation, expand=True, fillcolor=(0, 0, 0))
        
        # Flip
        if horizontal_flip:
            img = img.transpose(PILImage.FLIP_LEFT_RIGHT)
        
        # Brightness
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(brightness)
        
        # Save augmented copy
        upload_folder = uploads_folder / str(project_id)
        upload_folder.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        stem = Path(image.filename).stem
        suffix = Path(image.filename).suffix
        aug_suffix = f"_aug_r{rotation}_b{brightness:.1f}"
        if horizontal_flip:
            aug_suffix += "_flip"
        aug_filename = f"{stem}{aug_suffix}{suffix}"
        
        file_path = upload_folder / aug_filename
        counter = 1
        while file_path.exists():
            file_path = upload_folder / f"{stem}{aug_suffix}_{counter}{suffix}"
            counter += 1
        
        img.save(str(file_path))
        
        # Get dimensions
        width, height = img.size
        
        # Store in database
        relative_path = str(file_path.relative_to(uploads_folder))
        db_image = Image(
            project_id=project_id,
            filename=file_path.name,
            original_filename=f"{image.original_filename} (augmented)",
            file_path=relative_path,
            width=width,
            height=height,
            file_size=file_path.stat().st_size,
        )
        db.session.add(db_image)
        db.session.commit()
        
        return jsonify(
            {
                "success": True,
                "image": {
                    "id": db_image.id,
                    "filename": db_image.original_filename,
                    "file_path": db_image.file_path,
                },
            }
        )


# Dataset version routes
@bp.post("/projects/<int:project_id>/dataset-versions")
def create_dataset_version(project_id: int):
    """Create a new dataset version."""
    project = Project.query.get_or_404(project_id)
    data = request.get_json()

    name = data.get("name", "").strip()
    description = data.get("description", "")
    augmentation_config = data.get("augmentation_config", {})

    if not name:
        return jsonify({"error": "Version name is required"}), 400

    # Check for duplicate name
    existing = DatasetVersion.query.filter_by(project_id=project_id, name=name).first()
    if existing:
        return jsonify({"error": "Version with this name already exists"}), 400

    # Calculate splits from existing image assignments
    total_images = Image.query.filter_by(project_id=project_id).count()
    train_count = Image.query.filter_by(project_id=project_id, split="train").count()
    val_count = Image.query.filter_by(project_id=project_id, split="val").count()
    test_count = Image.query.filter_by(project_id=project_id, split="test").count()
    
    # Calculate ratios (default to 0.7/0.2/0.1 if no images)
    if total_images > 0:
        train_split = train_count / total_images
        val_split = val_count / total_images
        test_split = test_count / total_images
    else:
        train_split = 0.7
        val_split = 0.2
        test_split = 0.1

    import json as json_lib
    
    # Extract preprocessing config from augmentation_config
    preprocessing_config = augmentation_config.get("preprocessing", {})
    
    # Debug logging
    current_app.logger.info(f"Preprocessing config received: {preprocessing_config}")
    
    # Handle grayscale percentage if specified
    if preprocessing_config.get("grayscale") and preprocessing_config.get("grayscale_percentage"):
        # Convert to dict format for percentage handling
        preprocessing_config["grayscale"] = {
            "enabled": True,
            "percentage": preprocessing_config.get("grayscale_percentage", 15)
        }
    
    db_version = DatasetVersion(
        project_id=project_id,
        name=name,
        description=description,
        augmentation_config=json_lib.dumps(augmentation_config),
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
    )
    db.session.add(db_version)
    db.session.flush()  # Get db_version.id before processing
    
    # Apply preprocessing if configured (RoboFlow-style: create duplicate images)
    if preprocessing_config:
        from app.preprocessing_processor import process_all_images_for_version
        result = process_all_images_for_version(
            project_id,
            db_version.id,
            preprocessing_config
        )
        
        if result["errors"]:
            current_app.logger.warning(
                "Some images failed preprocessing: %s",
                ", ".join(result["errors"][:5])
            )
    
    db.session.commit()

    return jsonify(
        {
            "success": True,
            "version": {
                "id": db_version.id,
                "name": db_version.name,
                "description": db_version.description,
            },
            "preprocessing": {
                "processed": result.get("processed", 0) if preprocessing_config else 0,
                "errors": result.get("errors", []) if preprocessing_config else [],
            } if preprocessing_config else None,
        }
    )


@bp.delete("/projects/<int:project_id>/dataset-versions/<int:version_id>")
def delete_dataset_version(project_id: int, version_id: int):
    """Delete a dataset version, its exports, and their files from disk."""
    project = Project.query.get_or_404(project_id)
    dataset_version = DatasetVersion.query.filter_by(id=version_id, project_id=project_id).first_or_404()

    # Get all exports for this version before deleting
    exports = Export.query.filter_by(dataset_version_id=dataset_version.id).all()
    
    # Delete export files from disk
    exports_folder = Path(current_app.config["EXPORTS_FOLDER"])
    for export in exports:
        if export.file_path:
            try:
                export_file_path = exports_folder / export.file_path.replace("\\", "/")
                if export_file_path.exists():
                    export_file_path.unlink()
            except Exception:
                current_app.logger.exception("Failed to remove export file for export %s", export.id)
    
    # Delete export records from database (satisfies FK constraints)
    Export.query.filter_by(dataset_version_id=dataset_version.id).delete()
    
    # Try to remove version export directory if it exists and is empty
    try:
        version_export_dir = exports_folder / f"project_{project_id}" / f"version_{version_id}"
        if version_export_dir.exists():
            import shutil
            shutil.rmtree(version_export_dir, ignore_errors=True)
    except Exception:
        pass  # Best effort, don't fail if directory removal fails

    db.session.delete(dataset_version)
    db.session.commit()

    return jsonify({"success": True})


# Export routes
@bp.post("/projects/<int:project_id>/dataset-versions/<int:version_id>/export")
def create_export(project_id: int, version_id: int):
    """Generate an export for a dataset version."""
    project = Project.query.get_or_404(project_id)
    dataset_version = DatasetVersion.query.filter_by(id=version_id, project_id=project_id).first_or_404()
    data = request.get_json()

    export_format = data.get("format", "yolo_v8")  # yolo_v8, yolo_v11, coco

    if export_format not in ["yolo_v8", "yolo_v11", "coco"]:
        return jsonify({"error": "Invalid export format"}), 400

    # Create export record
    export = Export(
        dataset_version_id=version_id,
        format=export_format,
        status="pending",
    )
    db.session.add(export)
    db.session.commit()

    # TODO: In a real implementation, this would trigger a background job
    # For now, we'll generate it synchronously (this could be slow for large datasets)
    try:
        from app.export_generator import generate_export
        file_path = generate_export(export.id, project_id, version_id, export_format, current_app)
        
        export.file_path = file_path
        export.status = "completed"
        export.completed_at = datetime.utcnow()
        db.session.commit()

        return jsonify(
            {
                "success": True,
                "export": {
                    "id": export.id,
                    "format": export.format,
                    "file_path": export.file_path,
                    "status": export.status,
                },
            }
        )
    except Exception as e:
        export.status = "failed"
        db.session.commit()
        return jsonify({"error": str(e)}), 500


@bp.delete("/exports/<int:export_id>")
def delete_export(export_id: int):
    """Delete an export record and its file from disk."""
    export = Export.query.get_or_404(export_id)
    
    # Delete export file from disk if it exists
    if export.file_path:
        try:
            exports_folder = Path(current_app.config["EXPORTS_FOLDER"])
            export_file_path = exports_folder / export.file_path.replace("\\", "/")
            if export_file_path.exists():
                export_file_path.unlink()
                # Also try to remove parent directory if empty
                try:
                    export_file_path.parent.rmdir()
                except OSError:
                    pass  # Directory not empty or other error, that's fine
        except Exception:
            current_app.logger.exception("Failed to remove export file for export %s", export.id)
    
    db.session.delete(export)
    db.session.commit()

    return jsonify({"success": True})


@bp.post("/projects/<int:project_id>/dataset-versions/<int:version_id>/fine-tune")
def fine_tune_model(project_id: int, version_id: int):
    """Fine-tune a model on a dataset version using YOLO training."""
    # Import lazily
    try:
        from ultralytics import YOLO
    except Exception as exc:
        return jsonify({"error": f"ultralytics is not installed: {exc}"}), 500

    project = Project.query.get_or_404(project_id)
    dataset_version = DatasetVersion.query.filter_by(id=version_id, project_id=project_id).first_or_404()
    data = request.get_json()

    # Get training parameters
    epochs = int(data.get("epochs", 50))
    imgsz = int(data.get("imgsz", 500))
    batch = int(data.get("batch", 16))
    lr0 = float(data.get("lr0", 0.01))
    model_name = data.get("model_name", f"fine-tuned-{dataset_version.name}").strip()

    if not model_name:
        return jsonify({"error": "Model name is required"}), 400

    # Get the base model (latest uploaded model for this project)
    # OR allow using architecture name directly (e.g., "yolo11m", "yolo8n")
    base_model = (
        Model.query.filter_by(project_id=project_id, is_base=True)
        .order_by(Model.created_at.desc())
        .first()
    )
    
    # Check if user wants to use a pretrained architecture instead
    use_pretrained = data.get("use_pretrained", False)
    pretrained_arch = data.get("pretrained_arch", "").strip().lower()
    
    model_source = None  # Will be either file path or architecture name
    
    if use_pretrained and pretrained_arch:
        # Use pretrained model architecture (e.g., "yolo11m", "yolo8n", "yolo5s")
        # Valid YOLO architectures
        valid_archs = [
            "yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
            "yolo8n", "yolo8s", "yolo8m", "yolo8l", "yolo8x",
            "yolo5n", "yolo5s", "yolo5m", "yolo5l", "yolo5x",
        ]
        if pretrained_arch not in valid_archs:
            return jsonify({
                "error": f"Invalid architecture: {pretrained_arch}",
                "valid_architectures": valid_archs
            }), 400
        model_source = pretrained_arch
    elif base_model:
        # Use uploaded model file
        base_model_path = _resolve_model_disk_path(base_model)
        if not base_model_path.exists():
            return jsonify({"error": f"Base model file not found: {base_model_path}"}), 404
        model_source = str(base_model_path)
    else:
        return jsonify({
            "error": "No base model found. Please upload a model first or specify a pretrained architecture.",
            "suggestion": "Set 'use_pretrained': true and 'pretrained_arch': 'yolo11m' in your request"
        }), 400

    try:
        # Create a temporary training directory
        training_folder = Path(current_app.config["EXPORTS_FOLDER"]) / f"project_{project_id}" / f"version_{version_id}" / "training"
        training_folder.mkdir(parents=True, exist_ok=True)

        # Generate YOLO dataset structure (reuse export generator logic)
        from app.export_generator import generate_yolo_export
        
        # Get images and classes
        images = Image.query.filter_by(project_id=project_id).all()
        annotated_images = [img for img in images if Annotation.query.filter_by(image_id=img.id).count() > 0]
        if not annotated_images:
            return jsonify({"error": "No annotated images found. Please annotate some images first."}), 400

        classes = ClassLabel.query.filter_by(project_id=project_id).order_by(ClassLabel.id).all()
        if not classes:
            return jsonify({"error": "No classes defined. Please create class labels first."}), 400

        class_map = {c.id: idx for idx, c in enumerate(classes)}

        # Split images based on their existing split assignment
        train_images = [img for img in annotated_images if img.split == "train"]
        val_images = [img for img in annotated_images if img.split == "val"]
        test_images = [img for img in annotated_images if img.split == "test"]
        
        # If images don't have split assigned, default to train
        unassigned = [img for img in annotated_images if not img.split or img.split not in ["train", "val", "test"]]
        train_images.extend(unassigned)

        # Validate we have train and val images
        if not train_images:
            return jsonify({"error": "No training images found. Please ensure you have annotated images and check your train/val split ratios."}), 400
        if not val_images:
            return jsonify({"error": "No validation images found. Please adjust your train/val split ratios."}), 400

        # Create dataset structure
        uploads_folder = Path(current_app.config["UPLOAD_FOLDER"])
        import shutil
        
        def normalize_image_path(file_path_str: str) -> Path:
            path_str = file_path_str.replace("\\", "/")
            if path_str.startswith("uploads/"):
                path_str = path_str[8:]
            return Path(path_str)

        # Track successfully copied images
        train_count = 0
        val_count = 0

        # Create train/val directories
        for split_name, split_images in [("train", train_images), ("val", val_images)]:
            if not split_images:
                continue
                
            split_dir = training_folder / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            images_dir = split_dir / "images"
            labels_dir = split_dir / "labels"
            images_dir.mkdir(parents=True, exist_ok=True)
            labels_dir.mkdir(parents=True, exist_ok=True)
            
            for img in split_images:
                # Copy image
                normalized_path = normalize_image_path(img.file_path)
                src_path = uploads_folder / normalized_path
                
                if not src_path.exists():
                    alt_paths = [
                        uploads_folder / img.file_path.replace("\\", "/"),
                        uploads_folder / Path(img.file_path),
                    ]
                    src_path = None
                    for alt in alt_paths:
                        if alt.exists():
                            src_path = alt
                            break
                    if not src_path:
                        continue
                
                dst_path = images_dir / img.filename
                try:
                    shutil.copy2(src_path, dst_path)
                except Exception as copy_err:
                    print(f"Warning: Failed to copy image {img.filename}: {copy_err}")
                    continue
                
                # Create label file
                annotations = Annotation.query.filter_by(image_id=img.id).all()
                label_path = labels_dir / f"{Path(img.filename).stem}.txt"
                
                with open(label_path, "w") as f:
                    for ann in annotations:
                        if ann.class_label_id not in class_map:
                            continue
                        class_idx = class_map[ann.class_label_id]
                        x_center = max(0.0, min(1.0, ann.x_center))
                        y_center = max(0.0, min(1.0, ann.y_center))
                        width = max(0.0, min(1.0, ann.width))
                        height = max(0.0, min(1.0, ann.height))
                        f.write(f"{class_idx} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                
                # Track successful copies
                if split_name == "train":
                    train_count += 1
                elif split_name == "val":
                    val_count += 1

        # Validate we have images in both splits
        if train_count == 0:
            return jsonify({"error": "Failed to copy any training images. Please check image file paths."}), 400
        if val_count == 0:
            return jsonify({"error": "Failed to copy any validation images. Please check image file paths."}), 400

        # Create data.yaml with relative paths (YOLO expects paths relative to the yaml file)
        yaml_path = training_folder / "data.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write("# YOLO Dataset Configuration\n")
            f.write(f"path: {training_folder}\n")
            f.write(f"train: train/images  # train images (relative to 'path')\n")
            f.write(f"val: val/images  # val images (relative to 'path')\n")
            f.write(f"\n# Classes\n")
            f.write(f"nc: {len(classes)}  # number of classes\n")
            f.write(f"names:  # class names\n")
            for idx, cls in enumerate(classes):
                f.write(f"  {idx}: {cls.name}\n")

        # Run YOLO training
        try:
            # model_source can be either a file path or architecture name (e.g., "yolo11m")
            yolo_model = YOLO(model_source)
        except Exception as model_err:
            error_msg = str(model_err)
            if use_pretrained:
                return jsonify({
                    "error": f"Failed to load pretrained model '{pretrained_arch}': {error_msg}",
                    "suggestion": "Make sure you have internet connection to download pretrained weights, or use an uploaded model file."
                }), 500
            else:
                return jsonify({"error": f"Failed to load base model: {error_msg}"}), 500
        
        try:
            # Use absolute path for data.yaml
            results = yolo_model.train(
                data=str(yaml_path.absolute()),
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                lr0=lr0,
                project=str(training_folder.absolute()),
                name="runs",
                exist_ok=True,
                verbose=True,
            )
        except Exception as train_err:
            error_details = str(train_err)
            import traceback
            traceback.print_exc()
            return jsonify({
                "error": f"YOLO training failed: {error_details}",
                "details": "Check that you have enough images, proper annotations, and valid training parameters."
            }), 500

        # Find the best model (YOLO saves in different locations depending on version)
        best_model_path = None
        possible_paths = [
            training_folder / "runs" / "detect" / "train" / "weights" / "best.pt",
            training_folder / "runs" / "train" / "weights" / "best.pt",
            training_folder / "runs" / "detect" / "train2" / "weights" / "best.pt",
            training_folder / "runs" / "train2" / "weights" / "best.pt",
        ]
        
        # Also search recursively
        for pattern in ["**/best.pt", "**/weights/best.pt"]:
            for found_path in training_folder.glob(pattern):
                if found_path.exists():
                    best_model_path = found_path
                    break
            if best_model_path:
                break
        
        # Try the explicit paths
        if not best_model_path:
            for path in possible_paths:
                if path.exists():
                    best_model_path = path
                    break

        if not best_model_path or not best_model_path.exists():
            # List what was actually created for debugging
            created_files = []
            if training_folder.exists():
                for p in training_folder.rglob("*"):
                    if p.is_file():
                        created_files.append(str(p.relative_to(training_folder)))
            return jsonify({
                "error": "Training completed but best.pt not found",
                "debug": {
                    "training_folder": str(training_folder),
                    "created_files": created_files[:20]  # First 20 files
                }
            }), 500

        # Save the trained model to the models folder
        models_folder = Path(current_app.config["MODELS_FOLDER"]) / str(project_id)
        models_folder.mkdir(parents=True, exist_ok=True)
        
        safe_filename = secure_filename(f"{model_name}.pt")
        saved_model_path = models_folder / safe_filename
        counter = 1
        while saved_model_path.exists():
            stem = Path(safe_filename).stem
            saved_model_path = models_folder / f"{stem}_{counter}.pt"
            counter += 1

        import shutil
        shutil.copy2(best_model_path, saved_model_path)

        # Create Model record
        relative_path = saved_model_path.relative_to(Path(current_app.config["MODELS_FOLDER"])).as_posix()
        
        # Determine architecture and parent model
        if use_pretrained:
            model_arch = pretrained_arch
            parent_id = None
            desc = f"Fine-tuned from {pretrained_arch} on {dataset_version.name} (epochs={epochs}, imgsz={imgsz})"
        else:
            model_arch = base_model.architecture
            parent_id = base_model.id
            desc = f"Fine-tuned on {dataset_version.name} (epochs={epochs}, imgsz={imgsz})"
        
        trained_model = Model(
            project_id=project_id,
            name=model_name,
            description=desc,
            architecture=model_arch,
            file_path=relative_path,
            file_size=saved_model_path.stat().st_size,
            is_base=False,
            parent_model_id=parent_id,
        )
        db.session.add(trained_model)
        db.session.commit()

        return jsonify({
            "success": True,
            "model": {
                "id": trained_model.id,
                "name": trained_model.name,
                "file_path": trained_model.file_path,
            },
            "message": f"Training completed! Model saved as '{model_name}'",
        })

    except Exception as e:
        import traceback
        error_msg = str(e)
        error_type = type(e).__name__
        traceback.print_exc()
        
        # Provide more helpful error messages
        if "No module named" in error_msg:
            return jsonify({
                "error": f"Missing dependency: {error_msg}",
                "suggestion": "Make sure ultralytics and PyTorch are installed in your virtual environment."
            }), 500
        elif "CUDA" in error_msg or "cuda" in error_msg:
            return jsonify({
                "error": f"CUDA/GPU error: {error_msg}",
                "suggestion": "Try reducing batch size or check your GPU setup."
            }), 500
        
        return jsonify({
            "error": f"Training failed: {error_msg}",
            "error_type": error_type,
            "suggestion": "Check server logs for detailed error information."
        }), 500


@bp.get("/exports/<path:filename>")
def download_export(filename: str):
    """Download exported dataset files."""
    from flask import send_from_directory

    exports_folder = Path(current_app.config["EXPORTS_FOLDER"])
    path_obj = Path(filename)

    # Handle "project_X/version_Y/format/file.zip" paths
    if len(path_obj.parts) >= 2:
        return send_from_directory(str(exports_folder / path_obj.parent), path_obj.name)
    else:
        return send_from_directory(str(exports_folder), filename)


@bp.get("/models/<path:filename>")
def download_model(filename: str):
    """Download model files."""
    from flask import send_from_directory, abort

    if not filename or filename.strip() == "":
        abort(404)

    models_folder = Path(current_app.config["MODELS_FOLDER"])
    path_obj = Path(filename)

    # Handle "project_X/model.pt" paths
    if len(path_obj.parts) >= 2:
        file_path = models_folder / path_obj.parent / path_obj.name
        if not file_path.exists():
            abort(404)
        return send_from_directory(str(models_folder / path_obj.parent), path_obj.name, as_attachment=True)
    else:
        file_path = models_folder / filename
        if not file_path.exists():
            abort(404)
        return send_from_directory(str(models_folder), filename, as_attachment=True)

