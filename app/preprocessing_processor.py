"""Process images with preprocessing steps and create duplicate images with transformed annotations."""
import json
from pathlib import Path
from PIL import Image as PILImage, ImageOps, ImageFilter
from flask import current_app

from app import db
from app.models import Image, Annotation, ClassLabel
from app.export_generator import apply_auto_orient, transform_annotation_yolo


def apply_resize(img: PILImage.Image, width: int, height: int) -> tuple[PILImage.Image, dict]:
    """Resize image to specified dimensions. Returns (resized_image, transform_info)."""
    original_width, original_height = img.size
    resized = img.resize((width, height), PILImage.Resampling.LANCZOS)
    transform_info = {
        "type": "resize",
        "original_width": original_width,
        "original_height": original_height,
        "new_width": width,
        "new_height": height,
    }
    return resized, transform_info


def apply_grayscale(img: PILImage.Image) -> tuple[PILImage.Image, dict]:
    """Convert image to grayscale. Returns (grayscale_image, transform_info)."""
    if img.mode == 'L':
        return img, {"type": "grayscale", "already_grayscale": True}
    grayscale = img.convert('L')
    # Convert back to RGB for consistency (YOLO typically expects RGB)
    if len(grayscale.getbands()) == 1:
        grayscale = grayscale.convert('RGB')
    transform_info = {"type": "grayscale", "original_mode": img.mode}
    return grayscale, transform_info


def apply_auto_contrast(img: PILImage.Image, contrast_type: str = "autocontrast") -> tuple[PILImage.Image, dict]:
    """
    Apply auto-contrast adjustment based on type.
    
    Args:
        img: Source image
        contrast_type: "autocontrast" (default) or "histogram_equalization"
    
    Returns:
        (contrasted_image, transform_info)
    """
    if contrast_type == "histogram_equalization":
        contrasted = ImageOps.equalize(img)
    else:  # Default to autocontrast
        contrasted = ImageOps.autocontrast(img)
    transform_info = {"type": "auto_contrast", "contrast_type": contrast_type}
    return contrasted, transform_info


def apply_blur(img: PILImage.Image, blur_intensity: float = 2.5) -> tuple[PILImage.Image, dict]:
    """
    Apply Gaussian blur to an image.
    
    Args:
        img: Source image
        blur_intensity: Blur radius in pixels (default: 2.5)
    
    Returns:
        (blurred_image, transform_info)
    """
    # PIL's GaussianBlur filter takes a radius parameter
    # The radius should be a positive number
    blurred = img.filter(ImageFilter.GaussianBlur(radius=blur_intensity))
    transform_info = {"type": "blur", "blur_intensity": blur_intensity}
    return blurred, transform_info


def apply_rotate_90_clockwise(img: PILImage.Image) -> tuple[PILImage.Image, dict]:
    """Rotate image 90 degrees clockwise. Returns (rotated_image, transform_info)."""
    rotated = img.rotate(-90, expand=True)  # PIL rotate uses counter-clockwise, so -90 is clockwise
    transform_info = {
        "type": "rotate_90",
        "rotation": 90,  # Clockwise
        "original_width": img.size[0],
        "original_height": img.size[1],
    }
    return rotated, transform_info


def apply_rotate_90_counter_clockwise(img: PILImage.Image) -> tuple[PILImage.Image, dict]:
    """Rotate image 90 degrees counter-clockwise. Returns (rotated_image, transform_info)."""
    rotated = img.rotate(90, expand=True)  # PIL rotate uses counter-clockwise
    transform_info = {
        "type": "rotate_90",
        "rotation": -90,  # Counter-clockwise
        "original_width": img.size[0],
        "original_height": img.size[1],
    }
    return rotated, transform_info


def apply_rotate_180(img: PILImage.Image) -> tuple[PILImage.Image, dict]:
    """Rotate image 180 degrees (upside down). Returns (rotated_image, transform_info)."""
    rotated = img.rotate(180, expand=True)
    transform_info = {
        "type": "rotate_90",
        "rotation": 180,  # Upside down
        "original_width": img.size[0],
        "original_height": img.size[1],
    }
    return rotated, transform_info


def isolate_object_from_annotation(
    img: PILImage.Image,
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    padding: float = 0.1
) -> PILImage.Image:
    """
    Extract a bounding box region from an image.
    
    Args:
        img: Source image
        x_center, y_center, width, height: YOLO format normalized coordinates (0-1)
        padding: Additional padding around the box (0.1 = 10% on each side)
    
    Returns:
        Cropped image containing the object
    """
    img_width, img_height = img.size
    
    # Convert normalized YOLO coordinates to pixel coordinates
    box_width = width * img_width
    box_height = height * img_height
    box_x = (x_center * img_width) - (box_width / 2)
    box_y = (y_center * img_height) - (box_height / 2)
    
    # Add padding
    pad_x = box_width * padding
    pad_y = box_height * padding
    
    # Calculate crop coordinates with padding
    x1 = max(0, int(box_x - pad_x))
    y1 = max(0, int(box_y - pad_y))
    x2 = min(img_width, int(box_x + box_width + pad_x))
    y2 = min(img_height, int(box_y + box_height + pad_y))
    
    # Crop the image
    cropped = img.crop((x1, y1, x2, y2))
    return cropped


def transform_annotation_for_resize(
    x_center: float, y_center: float, width: float, height: float,
    original_width: int, original_height: int,
    new_width: int, new_height: int
) -> tuple[float, float, float, float]:
    """
    Transform YOLO annotation for resize operation.
    Since YOLO uses normalized coordinates (0-1), resize doesn't change the coordinates!
    But we need to ensure they're still valid.
    """
    # YOLO format is normalized, so resize doesn't change the coordinates
    # Just return them as-is (they're already normalized)
    return x_center, y_center, width, height


def process_image_with_preprocessing(
    source_image: Image,
    preprocessing_config: dict,
    dataset_version_id: int,
    upload_folder: Path
) -> Image:
    """
    Process a source image with preprocessing steps and create a new Image record.
    
    Args:
        source_image: The original Image model instance
        preprocessing_config: Dict with preprocessing steps (e.g., {"resize": {"width": 1224, "height": 1024}, "grayscale": True, "auto_contrast": True, "auto_orient": True})
        dataset_version_id: ID of the dataset version creating this image
        upload_folder: Path to the uploads folder for this project
    
    Returns:
        New Image model instance with preprocessed image saved
    """
    # Load source image - resolve path correctly
    uploads_base = Path(current_app.config["UPLOAD_FOLDER"])
    # Try different path resolution strategies
    source_path = uploads_base / str(source_image.project_id) / source_image.filename
    if not source_path.exists():
        # Try with file_path directly
        if source_image.file_path.startswith("uploads/"):
            source_path = uploads_base / source_image.file_path.replace("uploads/", "")
        else:
            source_path = uploads_base / source_image.file_path
        if not source_path.exists():
            raise FileNotFoundError(f"Source image not found: {source_image.file_path} (tried: {uploads_base / str(source_image.project_id) / source_image.filename})")
    
    img = PILImage.open(source_path)
    original_width, original_height = img.size
    
    # Track cumulative transformations
    current_img = img
    current_width, current_height = original_width, original_height
    transform_history = []
    
    # Apply preprocessing steps in order
    if preprocessing_config.get("auto_orient", False):
        current_img, orient_info = apply_auto_orient(current_img)
        transform_history.append(orient_info)
        current_width, current_height = current_img.size
    
    if preprocessing_config.get("resize"):
        resize_config = preprocessing_config["resize"]
        new_width = resize_config.get("width", current_width)
        new_height = resize_config.get("height", current_height)
        current_img, resize_info = apply_resize(current_img, new_width, new_height)
        transform_history.append(resize_info)
        current_width, current_height = new_width, new_height
    
    # Apply grayscale if enabled (percentage is handled at batch level)
    if preprocessing_config.get("grayscale", False):
        current_img, gray_info = apply_grayscale(current_img)
        transform_history.append(gray_info)
    
    if preprocessing_config.get("auto_contrast", False):
        contrast_type = preprocessing_config.get("auto_contrast_type", "autocontrast")
        current_img, contrast_info = apply_auto_contrast(current_img, contrast_type)
        transform_history.append(contrast_info)
    
    # Apply blur if enabled
    if preprocessing_config.get("blur", False):
        blur_intensity = preprocessing_config.get("blur_intensity", 2.5)
        current_img, blur_info = apply_blur(current_img, blur_intensity)
        transform_history.append(blur_info)
    
    # Generate filename for preprocessed image
    source_name = Path(source_image.original_filename).stem
    source_ext = Path(source_image.original_filename).suffix
    preprocessing_suffix = "_preprocessed"
    new_filename = f"{source_name}{preprocessing_suffix}{source_ext}"
    
    # Save preprocessed image
    project_upload_dir = upload_folder / str(source_image.project_id)
    project_upload_dir.mkdir(parents=True, exist_ok=True)
    new_file_path = project_upload_dir / new_filename
    
    # Ensure unique filename
    counter = 1
    while new_file_path.exists():
        new_filename = f"{source_name}{preprocessing_suffix}_{counter}{source_ext}"
        new_file_path = project_upload_dir / new_filename
        counter += 1
    
    current_img.save(new_file_path)
    
    # Create new Image record
    new_image = Image(
        project_id=source_image.project_id,
        batch_id=source_image.batch_id,
        filename=new_filename,
        original_filename=new_filename,
        file_path=f"uploads/{source_image.project_id}/{new_filename}",
        width=current_width,
        height=current_height,
        file_size=new_file_path.stat().st_size,
        split=source_image.split,  # Keep same split as source
        source_image_id=source_image.id,
        dataset_version_id=dataset_version_id,
    )
    db.session.add(new_image)
    db.session.flush()  # Get new_image.id
    
    # Copy and transform annotations
    source_annotations = Annotation.query.filter_by(image_id=source_image.id).all()
    for source_ann in source_annotations:
        # Start with original annotation coordinates (normalized 0-1)
        x_center = source_ann.x_center
        y_center = source_ann.y_center
        width = source_ann.width
        height = source_ann.height
        
        # Apply transformations in reverse order (last transformation first)
        for transform in reversed(transform_history):
            if transform.get("type") == "resize":
                # Resize doesn't change normalized coordinates in YOLO format
                pass
            elif transform.get("rotation") or transform.get("flip_horizontal") or transform.get("flip_vertical"):
                # Apply orientation transformations
                x_center, y_center, width, height = transform_annotation_yolo(
                    x_center, y_center, width, height,
                    transform.get("original_width", original_width),
                    transform.get("original_height", original_height),
                    transform
                )
        
        # Create new annotation
        new_annotation = Annotation(
            image_id=new_image.id,
            class_label_id=source_ann.class_label_id,
            x_center=x_center,
            y_center=y_center,
            width=width,
            height=height,
        )
        db.session.add(new_annotation)
    
    return new_image


def process_image_with_rotation(
    source_image: Image,
    rotation_type: str,  # "clockwise", "counter_clockwise", "upside_down"
    base_config: dict,
    dataset_version_id: int,
    upload_folder: Path
) -> Image:
    """
    Create a rotated version of an already preprocessed image.
    
    Args:
        source_image: The preprocessed Image model instance to rotate
        rotation_type: Type of rotation ("clockwise", "counter_clockwise", "upside_down")
        base_config: Base preprocessing config (without rotation)
        dataset_version_id: ID of the dataset version
        upload_folder: Path to uploads folder
    
    Returns:
        New Image model instance with rotated image
    """
    # Load the source image
    uploads_base = Path(current_app.config["UPLOAD_FOLDER"])
    source_path = uploads_base / str(source_image.project_id) / source_image.filename
    if not source_path.exists():
        if source_image.file_path.startswith("uploads/"):
            source_path = uploads_base / source_image.file_path.replace("uploads/", "")
        else:
            source_path = uploads_base / source_image.file_path
        if not source_path.exists():
            raise FileNotFoundError(f"Source image not found: {source_image.file_path}")
    
    img = PILImage.open(source_path)
    original_width, original_height = img.size
    
    # Apply rotation
    if rotation_type == "clockwise":
        rotated_img, transform_info = apply_rotate_90_clockwise(img)
        suffix = "_rot90cw"
    elif rotation_type == "counter_clockwise":
        rotated_img, transform_info = apply_rotate_90_counter_clockwise(img)
        suffix = "_rot90ccw"
    elif rotation_type == "upside_down":
        rotated_img, transform_info = apply_rotate_180(img)
        suffix = "_rot180"
    else:
        raise ValueError(f"Unknown rotation type: {rotation_type}")
    
    new_width, new_height = rotated_img.size
    
    # Generate filename
    source_name = Path(source_image.original_filename).stem
    source_ext = Path(source_image.original_filename).suffix
    new_filename = f"{source_name}{suffix}{source_ext}"
    
    # Save rotated image
    project_upload_dir = upload_folder / str(source_image.project_id)
    project_upload_dir.mkdir(parents=True, exist_ok=True)
    new_file_path = project_upload_dir / new_filename
    
    # Ensure unique filename
    counter = 1
    while new_file_path.exists():
        new_filename = f"{source_name}{suffix}_{counter}{source_ext}"
        new_file_path = project_upload_dir / new_filename
        counter += 1
    
    rotated_img.save(new_file_path)
    
    # Create new Image record
    new_image = Image(
        project_id=source_image.project_id,
        batch_id=source_image.batch_id,
        filename=new_filename,
        original_filename=new_filename,
        file_path=f"uploads/{source_image.project_id}/{new_filename}",
        width=new_width,
        height=new_height,
        file_size=new_file_path.stat().st_size,
        split=source_image.split,
        source_image_id=source_image.source_image_id or source_image.id,  # Link to original, not the preprocessed
        dataset_version_id=dataset_version_id,
    )
    db.session.add(new_image)
    db.session.flush()
    
    # Copy and transform annotations from the source (preprocessed) image
    source_annotations = Annotation.query.filter_by(image_id=source_image.id).all()
    for source_ann in source_annotations:
        x_center = source_ann.x_center
        y_center = source_ann.y_center
        width = source_ann.width
        height = source_ann.height
        
        # Transform annotation for rotation
        x_center, y_center, width, height = transform_annotation_yolo(
            x_center, y_center, width, height,
            original_width,
            original_height,
            transform_info
        )
        
        # Create new annotation
        new_annotation = Annotation(
            image_id=new_image.id,
            class_label_id=source_ann.class_label_id,
            x_center=x_center,
            y_center=y_center,
            width=width,
            height=height,
        )
        db.session.add(new_annotation)
    
    return new_image


def process_all_images_for_version(
    project_id: int,
    dataset_version_id: int,
    preprocessing_config: dict
) -> dict:
    """
    Process all original images (non-preprocessed) in a project with preprocessing.
    
    For grayscale with percentage, probabilistically applies grayscale to X% of images.
    
    Returns:
        Dict with counts: {"processed": N, "errors": [...]}
    """
    import random
    
    # Get only original images (not preprocessed duplicates)
    original_images = Image.query.filter_by(
        project_id=project_id,
        source_image_id=None
    ).all()
    
    upload_folder = Path(current_app.config["UPLOAD_FOLDER"])
    processed_count = 0
    errors = []
    
    # Handle grayscale percentage if specified
    grayscale_percentage = None
    if preprocessing_config.get("grayscale"):
        if isinstance(preprocessing_config["grayscale"], dict):
            grayscale_percentage = preprocessing_config["grayscale"].get("percentage")
        elif isinstance(preprocessing_config["grayscale"], bool):
            # If it's just True, apply to all (100%)
            grayscale_percentage = 100 if preprocessing_config["grayscale"] else 0
        else:
            # Check if there's a separate grayscale_percentage key
            grayscale_percentage = preprocessing_config.get("grayscale_percentage", 100)
    
    # Shuffle images for random grayscale application
    if grayscale_percentage and grayscale_percentage < 100:
        random.seed(42)  # For reproducibility
        image_list = list(original_images)
        random.shuffle(image_list)
        num_grayscale = int(len(image_list) * (grayscale_percentage / 100))
        grayscale_images = set(image_list[:num_grayscale])
    else:
        grayscale_images = set(original_images) if grayscale_percentage == 100 else set()
    
    # Handle 90° rotations - create multiple rotated versions
    rotate_90_config = preprocessing_config.get("rotate_90")
    rotate_90_enabled = preprocessing_config.get("rotate_90_enabled", False)
    
    # Debug logging
    current_app.logger.info(f"Rotation config - enabled: {rotate_90_enabled}, config: {rotate_90_config}")
    
    for source_image in original_images:
        try:
            # First, process base preprocessing (without rotations)
            base_config = preprocessing_config.copy()
            # Remove rotation config from base processing
            base_config.pop("rotate_90", None)
            base_config.pop("rotate_90_enabled", None)
            
            # Apply grayscale probabilistically
            if grayscale_percentage is not None:
                if source_image in grayscale_images:
                    base_config["grayscale"] = True
                else:
                    base_config["grayscale"] = False
            
            # Process base image (with all preprocessing except rotations)
            # Only create base if there's actual preprocessing to do, or if rotations are disabled
            base_processed = None
            has_base_preprocessing = any([
                base_config.get("auto_orient", False),
                base_config.get("auto_contrast", False),
                base_config.get("grayscale", False),
                base_config.get("resize")
            ])
            
            if has_base_preprocessing or not rotate_90_enabled:
                # Create base preprocessed image
                base_processed = process_image_with_preprocessing(
                    source_image,
                    base_config,
                    dataset_version_id,
                    upload_folder
                )
                processed_count += 1
            else:
                # No base preprocessing, use original as base for rotations
                base_processed = source_image
            
            # Now create rotated versions if enabled
            if rotate_90_enabled and rotate_90_config:
                # Use the base processed image as source for rotations
                rotation_config = base_config.copy()
                
                if rotate_90_config.get("clockwise", False):
                    rotation_config["rotate_90_clockwise"] = True
                    process_image_with_rotation(
                        base_processed,
                        "clockwise",
                        rotation_config,
                        dataset_version_id,
                        upload_folder
                    )
                    processed_count += 1
                
                if rotate_90_config.get("counter_clockwise", False):
                    rotation_config["rotate_90_counter_clockwise"] = True
                    process_image_with_rotation(
                        base_processed,
                        "counter_clockwise",
                        rotation_config,
                        dataset_version_id,
                        upload_folder
                    )
                    processed_count += 1
                
                if rotate_90_config.get("upside_down", False):
                    rotation_config["rotate_180"] = True
                    process_image_with_rotation(
                        base_processed,
                        "upside_down",
                        rotation_config,
                        dataset_version_id,
                        upload_folder
                    )
                    processed_count += 1
            
            # Handle isolate objects - extract each annotation as a separate image
            if preprocessing_config.get("isolate_objects", False):
                # Get annotations for the source image
                source_annotations = Annotation.query.filter_by(image_id=source_image.id).all()
                
                if source_annotations:
                    # Load the source image (or use base_processed if it exists)
                    if base_processed:
                        isolate_source = base_processed
                    else:
                        isolate_source = source_image
                    
                    # Load the image file
                    uploads_base = Path(current_app.config["UPLOAD_FOLDER"])
                    isolate_source_path = uploads_base / str(isolate_source.project_id) / isolate_source.filename
                    if not isolate_source_path.exists():
                        if isolate_source.file_path.startswith("uploads/"):
                            isolate_source_path = uploads_base / isolate_source.file_path.replace("uploads/", "")
                        else:
                            isolate_source_path = uploads_base / isolate_source.file_path
                    
                    if isolate_source_path.exists():
                        isolate_img = PILImage.open(isolate_source_path)
                        
                        # Extract each annotation as a separate image
                        for idx, ann in enumerate(source_annotations):
                            try:
                                # Get class label for naming
                                class_label = ClassLabel.query.get(ann.class_label_id)
                                class_name = class_label.name if class_label else f"class_{ann.class_label_id}"
                                
                                # Extract the bounding box region
                                cropped = isolate_object_from_annotation(
                                    isolate_img,
                                    ann.x_center,
                                    ann.y_center,
                                    ann.width,
                                    ann.height
                                )
                                
                                # Generate filename
                                source_name = Path(source_image.original_filename).stem
                                source_ext = Path(source_image.original_filename).suffix
                                new_filename = f"{source_name}_{class_name}_{idx+1}{source_ext}"
                                
                                # Save cropped image
                                project_upload_dir = upload_folder / str(source_image.project_id)
                                project_upload_dir.mkdir(parents=True, exist_ok=True)
                                new_file_path = project_upload_dir / new_filename
                                
                                # Ensure unique filename
                                counter = 1
                                while new_file_path.exists():
                                    new_filename = f"{source_name}_{class_name}_{idx+1}_{counter}{source_ext}"
                                    new_file_path = project_upload_dir / new_filename
                                    counter += 1
                                
                                cropped.save(new_file_path)
                                
                                # Create new Image record (classification dataset - no annotations)
                                isolated_image = Image(
                                    project_id=source_image.project_id,
                                    batch_id=source_image.batch_id,
                                    filename=new_filename,
                                    original_filename=new_filename,
                                    file_path=f"uploads/{source_image.project_id}/{new_filename}",
                                    width=cropped.size[0],
                                    height=cropped.size[1],
                                    file_size=new_file_path.stat().st_size,
                                    split=source_image.split,
                                    source_image_id=source_image.source_image_id or source_image.id,
                                    dataset_version_id=dataset_version_id,
                                )
                                db.session.add(isolated_image)
                                processed_count += 1
                                
                            except Exception as e:
                                errors.append(f"Error isolating object {idx+1} from {source_image.original_filename}: {str(e)}")
                                current_app.logger.exception("Error isolating object")
                                continue
                    
        except Exception as e:
            errors.append(f"Error processing {source_image.original_filename}: {str(e)}")
            current_app.logger.exception("Error preprocessing image %s", source_image.id)
            db.session.rollback()
            continue
    
    db.session.commit()
    
    return {
        "processed": processed_count,
        "errors": errors
    }

