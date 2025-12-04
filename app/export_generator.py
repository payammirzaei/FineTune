"""Generate dataset exports in YOLO and COCO formats."""
import json
import shutil
import zipfile
from pathlib import Path
from datetime import datetime
from PIL import Image as PILImage, ImageOps, ImageEnhance, ExifTags

from app import db
from app.models import Image, Annotation, ClassLabel, DatasetVersion, Export


def get_exif_orientation(img: PILImage.Image) -> int:
    """Get EXIF orientation tag if present."""
    try:
        exif = img._getexif()
        if exif is not None:
            for tag, value in exif.items():
                if tag in ExifTags.TAGS and ExifTags.TAGS[tag] == 'Orientation':
                    return value
    except (AttributeError, KeyError, TypeError):
        pass
    return 1  # Default: normal orientation


def apply_auto_orient(img: PILImage.Image):
    """
    Apply auto-orient based on EXIF data.
    Returns (transformed_image, transform_info) where transform_info contains:
    - rotation: degrees rotated (0, 90, 180, 270)
    - flip_horizontal: bool
    - flip_vertical: bool
    """
    orientation = get_exif_orientation(img)
    transform_info = {"rotation": 0, "flip_horizontal": False, "flip_vertical": False}
    
    # EXIF orientation values: 1=normal, 3=180°, 6=90°CW, 8=90°CCW, etc.
    if orientation == 1:
        # Normal - no transformation
        return img, transform_info
    elif orientation == 2:
        # Flipped horizontally
        transform_info["flip_horizontal"] = True
        return img.transpose(PILImage.FLIP_LEFT_RIGHT), transform_info
    elif orientation == 3:
        # Rotated 180°
        transform_info["rotation"] = 180
        return img.rotate(180, expand=True), transform_info
    elif orientation == 4:
        # Flipped vertically
        transform_info["flip_vertical"] = True
        return img.transpose(PILImage.FLIP_TOP_BOTTOM), transform_info
    elif orientation == 5:
        # Rotated 90° CCW and flipped horizontally
        transform_info["rotation"] = -90
        transform_info["flip_horizontal"] = True
        img = img.rotate(90, expand=True)
        return img.transpose(PILImage.FLIP_LEFT_RIGHT), transform_info
    elif orientation == 6:
        # Rotated 90° CW
        transform_info["rotation"] = 90
        return img.rotate(-90, expand=True), transform_info
    elif orientation == 7:
        # Rotated 90° CW and flipped horizontally
        transform_info["rotation"] = 90
        transform_info["flip_horizontal"] = True
        img = img.rotate(-90, expand=True)
        return img.transpose(PILImage.FLIP_LEFT_RIGHT), transform_info
    elif orientation == 8:
        # Rotated 90° CCW
        transform_info["rotation"] = -90
        return img.rotate(90, expand=True), transform_info
    
    return img, transform_info


def apply_auto_contrast(img: PILImage.Image) -> PILImage.Image:
    """Apply auto-contrast adjustment."""
    return ImageOps.autocontrast(img)


def transform_annotation_yolo(
    x_center: float, y_center: float, width: float, height: float,
    original_width: int, original_height: int,
    transform_info: dict
) -> tuple[float, float, float, float]:
    """
    Transform YOLO-format annotation (normalized 0-1) based on image transformations.
    original_width/height are the dimensions BEFORE preprocessing.
    Returns (new_x_center, new_y_center, new_width, new_height) in normalized coordinates
    for the processed image.
    """
    # Convert to absolute pixel coordinates in original image
    x_c = x_center * original_width
    y_c = y_center * original_height
    w = width * original_width
    h = height * original_height
    
    # Get bounding box corners in original image
    x_min = x_c - w / 2
    y_min = y_c - h / 2
    x_max = x_c + w / 2
    y_max = y_c + h / 2
    
    # Track current dimensions (will change with rotations)
    current_width = original_width
    current_height = original_height
    
    # Apply transformations
    rotation = transform_info.get("rotation", 0)
    flip_h = transform_info.get("flip_horizontal", False)
    flip_v = transform_info.get("flip_vertical", False)
    
    # Handle rotation (transform coordinates to match rotated image)
    if rotation == 90 or rotation == -270:
        # 90° CW: (x, y) -> (h - y, x), dimensions swap
        x_min, y_min, x_max, y_max = (
            current_height - y_max, x_min,
            current_height - y_min, x_max
        )
        current_width, current_height = current_height, current_width
    elif rotation == -90 or rotation == 270:
        # 90° CCW: (x, y) -> (y, w - x), dimensions swap
        x_min, y_min, x_max, y_max = (
            y_min, current_width - x_max,
            y_max, current_width - x_min
        )
        current_width, current_height = current_height, current_width
    elif rotation == 180 or rotation == -180:
        # 180°: (x, y) -> (w - x, h - y), dimensions stay same
        x_min, y_min, x_max, y_max = (
            current_width - x_max, current_height - y_max,
            current_width - x_min, current_height - y_min
        )
    
    # Handle horizontal flip (applied after rotation)
    if flip_h:
        x_min, x_max = current_width - x_max, current_width - x_min
    
    # Handle vertical flip (applied after rotation)
    if flip_v:
        y_min, y_max = current_height - y_max, current_height - y_min
    
    # Ensure bbox is valid (min < max)
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if y_min > y_max:
        y_min, y_max = y_max, y_min
    
    # Convert back to normalized YOLO format using final dimensions
    new_x_center = ((x_min + x_max) / 2) / current_width
    new_y_center = ((y_min + y_max) / 2) / current_height
    new_width = (x_max - x_min) / current_width
    new_height = (y_max - y_min) / current_height
    
    # Clamp to valid range [0, 1]
    new_x_center = max(0.0, min(1.0, new_x_center))
    new_y_center = max(0.0, min(1.0, new_y_center))
    new_width = max(0.0, min(1.0, new_width))
    new_height = max(0.0, min(1.0, new_height))
    
    return new_x_center, new_y_center, new_width, new_height


def process_image_with_preprocessing(
    src_path: Path, dst_path: Path, preprocessing_config: dict
):
    """
    Load image, apply preprocessing, save, and return (processed_image, transform_info).
    transform_info is used to transform annotations correctly.
    """
    img = PILImage.open(src_path)
    original_size = img.size
    transform_info = {"rotation": 0, "flip_horizontal": False, "flip_vertical": False}
    
    # Apply auto-orient if enabled
    if preprocessing_config.get("auto_orient", False):
        img, transform_info = apply_auto_orient(img)
    
    # Apply auto-contrast if enabled (doesn't affect geometry, so no transform_info update)
    if preprocessing_config.get("auto_contrast", False):
        img = apply_auto_contrast(img)
    
    # Save processed image
    img.save(dst_path, quality=95)
    
    return img, transform_info


def generate_export(export_id: int, project_id: int, version_id: int, format_type: str, app) -> str:
    """Generate a dataset export and return the file path."""
    export = Export.query.get(export_id)
    dataset_version = DatasetVersion.query.get(version_id)
    
    # Get all images for this project
    images = Image.query.filter_by(project_id=project_id).all()
    
    # Prefer annotated images, but allow export even if none are annotated
    annotated_images = [img for img in images if Annotation.query.filter_by(image_id=img.id).count() > 0]
    if not annotated_images:
        # Fall back to all images; label files will be empty
        annotated_images = images
    
    # Get classes
    classes = ClassLabel.query.filter_by(project_id=project_id).order_by(ClassLabel.id).all()
    class_map = {c.id: idx for idx, c in enumerate(classes)}
    
    # Create export directory
    exports_folder = Path(app.config["EXPORTS_FOLDER"])
    export_dir = exports_folder / f"project_{project_id}" / f"version_{version_id}" / format_type
    export_dir.mkdir(parents=True, exist_ok=True)
    
    # Split images based on their existing split assignment
    train_images = [img for img in annotated_images if img.split == "train"]
    val_images = [img for img in annotated_images if img.split == "val"]
    test_images = [img for img in annotated_images if img.split == "test"]
    
    # If images don't have split assigned, default to train
    unassigned = [img for img in annotated_images if not img.split or img.split not in ["train", "val", "test"]]
    train_images.extend(unassigned)
    
    if format_type.startswith("yolo"):
        return generate_yolo_export(
            export_dir, train_images, val_images, test_images, classes, class_map, project_id, app, dataset_version
        )
    elif format_type == "coco":
        return generate_coco_export(
            export_dir, train_images, val_images, test_images, classes, class_map, project_id, app, dataset_version
        )
    else:
        raise ValueError(f"Unsupported format: {format_type}")


def generate_yolo_export(
    export_dir: Path,
    train_images: list,
    val_images: list,
    test_images: list,
    classes: list,
    class_map: dict,
    project_id: int,
    app,
    dataset_version: DatasetVersion,
) -> str:
    """Generate YOLO format export with preprocessing and annotation transformation."""
    uploads_folder = Path(app.config["UPLOAD_FOLDER"])
    
    # Parse preprocessing and augmentation config
    import json as json_lib
    config = json_lib.loads(dataset_version.augmentation_config) if dataset_version.augmentation_config else {}
    preprocessing_config = config.get("preprocessing", {})
    
    # Helper to normalize file path (handle backslashes and extra "uploads" prefix)
    def normalize_image_path(file_path_str: str) -> Path:
        path_str = file_path_str.replace("\\", "/")
        # Remove "uploads/" prefix if present
        if path_str.startswith("uploads/"):
            path_str = path_str[8:]
        return Path(path_str)
    
    # Create dataset structure
    for split_name, split_images in [("train", train_images), ("val", val_images), ("test", test_images)]:
        if not split_images:  # Skip empty splits
            continue
            
        split_dir = export_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        for img in split_images:
            # Normalize the path
            normalized_path = normalize_image_path(img.file_path)
            src_path = uploads_folder / normalized_path
            
            if not src_path.exists():
                # Try alternative path formats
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
                    print(f"Warning: Image file not found: {img.file_path}")
                    continue
            
            dst_path = images_dir / img.filename
            
            # Apply preprocessing and get transformation info for annotations
            try:
                processed_img, transform_info = process_image_with_preprocessing(
                    src_path, dst_path, preprocessing_config
                )
                processed_width, processed_height = processed_img.size
            except Exception as e:
                print(f"Warning: Failed to process image {img.filename}: {e}")
                # Fallback: just copy the image
                try:
                    shutil.copy2(src_path, dst_path)
                    processed_width = img.width or 1
                    processed_height = img.height or 1
                    transform_info = {"rotation": 0, "flip_horizontal": False, "flip_vertical": False}
                except Exception as e2:
                    print(f"Warning: Failed to copy image {img.filename}: {e2}")
                    continue
            
            # Create label file with transformed annotations
            annotations = Annotation.query.filter_by(image_id=img.id).all()
            if not annotations:
                # Create empty label file if no annotations
                label_path = labels_dir / f"{Path(img.filename).stem}.txt"
                label_path.touch()
                continue
            
            label_path = labels_dir / f"{Path(img.filename).stem}.txt"
            
            with open(label_path, "w") as f:
                for ann in annotations:
                    if ann.class_label_id not in class_map:
                        print(f"Warning: Class {ann.class_label_id} not found in class_map")
                        continue
                    class_idx = class_map[ann.class_label_id]
                    
                    # Transform annotation coordinates based on preprocessing
                    # Use original image dimensions (annotations are relative to original)
                    original_width = img.width or processed_width
                    original_height = img.height or processed_height
                    x_center, y_center, width, height = transform_annotation_yolo(
                        ann.x_center, ann.y_center, ann.width, ann.height,
                        original_width, original_height,
                        transform_info
                    )
                    
                    # YOLO format: class_id x_center y_center width height (all normalized 0-1)
                    f.write(
                        f"{class_idx} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
                    )
    
    # Create data.yaml (YOLOv8/v11 compatible format)
    yaml_path = export_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        # Path should be relative to where the dataset will be used
        f.write("# YOLO Dataset Configuration\n")
        f.write(f"path: .  # dataset root dir\n")
        f.write(f"train: train/images  # train images (relative to 'path')\n")
        f.write(f"val: val/images  # val images (relative to 'path')\n")
        if test_images:
            f.write(f"test: test/images  # test images (optional, relative to 'path')\n")
        f.write(f"\n# Classes\n")
        f.write(f"nc: {len(classes)}  # number of classes\n")
        f.write(f"names:  # class names\n")
        for idx, cls in enumerate(classes):
            f.write(f"  {idx}: {cls.name}\n")
    
    # Create zip file with proper structure
    zip_path = export_dir.parent / f"yolo_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        # Add all files, preserving the directory structure relative to export_dir
        for file_path in export_dir.rglob("*"):
            if file_path.is_file():
                # Archive path should be relative to export_dir (dataset root)
                archive_path = file_path.relative_to(export_dir)
                zipf.write(file_path, archive_path)
    
    return str(zip_path.relative_to(Path(app.config["EXPORTS_FOLDER"])))


def generate_coco_export(
    export_dir: Path,
    train_images: list,
    val_images: list,
    test_images: list,
    classes: list,
    class_map: dict,
    project_id: int,
    app,
    dataset_version: DatasetVersion,
) -> str:
    """Generate COCO format export with preprocessing and annotation transformation."""
    uploads_folder = Path(app.config["UPLOAD_FOLDER"])
    
    # Parse preprocessing config
    import json as json_lib
    config = json_lib.loads(dataset_version.augmentation_config) if dataset_version.augmentation_config else {}
    preprocessing_config = config.get("preprocessing", {})
    
    # Helper to normalize file path
    def normalize_image_path(file_path_str: str) -> Path:
        path_str = file_path_str.replace("\\", "/")
        if path_str.startswith("uploads/"):
            path_str = path_str[8:]
        return Path(path_str)
    
    coco_data = {
        "info": {
            "description": "RoboFlowClone Export",
            "version": "1.0",
            "year": datetime.now().year,
        },
        "licenses": [],
        "categories": [
            {"id": idx, "name": cls.name, "supercategory": "object"}
            for idx, cls in enumerate(classes)
        ],
    }
    
    # Process each split
    for split_name, split_images in [("train", train_images), ("val", val_images), ("test", test_images)]:
        split_dir = export_dir / split_name
        split_dir.mkdir(exist_ok=True)
        images_dir = split_dir / "images"
        images_dir.mkdir(exist_ok=True)
        
        coco_data["images"] = []
        coco_data["annotations"] = []
        
        image_id_counter = 1
        annotation_id_counter = 1
        
        for img in split_images:
            # Normalize the path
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
                    print(f"Warning: Image file not found: {img.file_path}")
                    continue
            
            dst_path = images_dir / img.filename
            
            # Apply preprocessing and get transformation info
            try:
                processed_img, transform_info = process_image_with_preprocessing(
                    src_path, dst_path, preprocessing_config
                )
                processed_width, processed_height = processed_img.size
            except Exception as e:
                print(f"Warning: Failed to process image {img.filename}: {e}")
                try:
                    shutil.copy2(src_path, dst_path)
                    processed_width = img.width or 1
                    processed_height = img.height or 1
                    transform_info = {"rotation": 0, "flip_horizontal": False, "flip_vertical": False}
                except Exception as e2:
                    print(f"Warning: Failed to copy image {img.filename}: {e2}")
                    continue
            
            # Add image to COCO (use processed dimensions)
            coco_data["images"].append({
                "id": image_id_counter,
                "file_name": img.filename,
                "width": processed_width,
                "height": processed_height,
            })
            
            # Add annotations with transformations
            annotations = Annotation.query.filter_by(image_id=img.id).all()
            for ann in annotations:
                if ann.class_label_id not in class_map:
                    continue
                
                # Transform annotation coordinates
                # Use original image dimensions (annotations are relative to original)
                original_width = img.width or processed_width
                original_height = img.height or processed_height
                x_center, y_center, width, height = transform_annotation_yolo(
                    ann.x_center, ann.y_center, ann.width, ann.height,
                    original_width, original_height,
                    transform_info
                )
                
                # Convert YOLO format to COCO bbox format [x, y, width, height] (absolute pixels)
                x_c = x_center * processed_width
                y_c = y_center * processed_height
                bbox_width = width * processed_width
                bbox_height = height * processed_height
                
                x = x_c - bbox_width / 2
                y = y_c - bbox_height / 2
                
                coco_data["annotations"].append({
                    "id": annotation_id_counter,
                    "image_id": image_id_counter,
                    "category_id": class_map[ann.class_label_id],
                    "bbox": [x, y, bbox_width, bbox_height],
                    "area": bbox_width * bbox_height,
                    "iscrowd": 0,
                })
                annotation_id_counter += 1
            
            image_id_counter += 1
        
        # Save COCO JSON for this split
        json_path = split_dir / "annotations.json"
        with open(json_path, "w") as f:
            json.dump(coco_data, f, indent=2)
    
    # Create zip file
    zip_path = export_dir.parent / f"coco_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for file_path in export_dir.rglob("*"):
            if file_path.is_file():
                zipf.write(file_path, file_path.relative_to(export_dir.parent))
    
    return str(zip_path.relative_to(Path(app.config["EXPORTS_FOLDER"])))

