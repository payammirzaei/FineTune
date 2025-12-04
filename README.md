# RoboFlowClone

A full-featured computer vision annotation and training platform inspired by Roboflow. Upload images, annotate objects, train YOLO models, and export datasets in multiple formats.

## Features

### 🖼️ Image Management
- Drag-and-drop image upload
- Support for multiple image formats (PNG, JPG, JPEG, GIF, BMP, WEBP)
- Image augmentation (rotation, brightness, horizontal flip)
- Image organization by project

### ✏️ Annotation Studio
- Interactive bounding box annotation
- Class label management with custom colors
- Auto-annotation using uploaded YOLO models
- Real-time canvas editing with resize handles
- YOLO format annotations (normalized coordinates)

### 🤖 AI-Assisted Annotation
- Upload PyTorch (.pt) models for inference
- Automatic object detection and annotation
- Smart class name matching (case-insensitive)
- Auto-creation of missing class labels

### 📊 Dataset Versions
- Create dataset versions with augmentation settings
- Configurable train/val/test splits
- Export in multiple formats:
  - YOLOv8 format
  - YOLOv11 format
  - COCO JSON format

### 🎯 Model Fine-Tuning
- Fine-tune YOLO models on your datasets
- Configurable training parameters:
  - Epochs
  - Image size
  - Batch size
  - Learning rate
- Automatic model saving and versioning
- Download trained models

### 📦 Export & Download
- Export datasets in standard formats
- Download trained models
- Download dataset exports as ZIP files

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd RoboFlowClone
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv .venv
   
   # On Windows
   .venv\Scripts\activate
   
   # On Linux/Mac
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   python app.py
   ```

5. **Access the application**
   Open your browser and navigate to `http://localhost:5000`

## Usage

### Creating a Project

1. Click "New Project" on the dashboard
2. Enter project name, task type, and description
3. Click "Create Project"

### Uploading Images

1. Go to your project
2. Click "Upload" or drag-and-drop images
3. Images are automatically organized by project

### Annotating Images

1. Go to the "Annotation studio" tab
2. Click on an image to open the annotation editor
3. Create class labels if needed
4. Select a class and draw bounding boxes
5. Annotations are saved automatically

### Auto-Annotation with Models

1. Upload a YOLO model (.pt file) in the "Models" tab
2. Go to the annotation editor for an image
3. Click "⚙️ Auto annotate with model"
4. The model will detect objects and create annotations automatically

### Fine-Tuning Models

1. Create a dataset version with your desired splits
2. Click "🎯 Fine tune" on the dataset version
3. Configure training parameters:
   - **Epochs**: Number of training epochs (default: 50)
   - **Image Size**: Training image size in pixels (default: 500)
   - **Batch Size**: Batch size for training (default: 16)
   - **Learning Rate**: Initial learning rate (default: 0.01)
4. Enter a name for the fine-tuned model
5. Click "🚀 Start Training"
6. The trained model will appear in the Models tab when complete

### Exporting Datasets

1. Create a dataset version
2. Click "Export" on the dataset version
3. Choose export format (YOLOv8, YOLOv11, or COCO)
4. Download the generated ZIP file

## Project Structure

```
RoboFlowClone/
├── app/
│   ├── __init__.py          # Flask app factory
│   ├── config.py            # Configuration
│   ├── models.py            # Database models
│   ├── routes/
│   │   └── main.py          # Main routes
│   └── export_generator.py  # Dataset export logic
├── templates/               # HTML templates
├── instance/                # Instance folder (database, uploads, models, exports)
├── app.py                   # Application entry point
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Configuration

The application uses Flask's instance folder for:
- **Database**: `instance/app.db` (SQLite)
- **Uploads**: `instance/uploads/`
- **Models**: `instance/models/`
- **Exports**: `instance/exports/`

## Dependencies

- **Flask**: Web framework
- **Flask-SQLAlchemy**: Database ORM
- **Pillow**: Image processing
- **ultralytics**: YOLO model training and inference
- **PyTorch**: Deep learning framework (installed with ultralytics)

## API Endpoints

### Projects
- `GET /` - Dashboard
- `GET /projects/new` - New project form
- `POST /projects/new` - Create project
- `GET /projects/<id>` - Project detail

### Images
- `POST /projects/<id>/upload` - Upload image
- `GET /uploads/<path>` - Serve uploaded image
- `GET /projects/<id>/images/<image_id>/annotate` - Annotation editor

### Annotations
- `POST /projects/<id>/images/<image_id>/annotations` - Create annotation
- `PUT /projects/<id>/annotations/<annotation_id>` - Update annotation
- `DELETE /projects/<id>/annotations/<annotation_id>` - Delete annotation
- `POST /projects/<id>/images/<image_id>/auto-annotate` - Auto-annotate with model

### Classes
- `POST /projects/<id>/classes` - Create class label
- `GET /projects/<id>/classes` - List classes
- `DELETE /projects/<id>/classes/<class_id>` - Delete class

### Models
- `POST /projects/<id>/models/upload` - Upload model
- `GET /models/<path>` - Download model

### Dataset Versions
- `POST /projects/<id>/dataset-versions` - Create dataset version
- `POST /projects/<id>/dataset-versions/<version_id>/export` - Export dataset
- `POST /projects/<id>/dataset-versions/<version_id>/fine-tune` - Fine-tune model

### Exports
- `GET /exports/<path>` - Download export

## Development

### Running in Development Mode

```bash
export FLASK_ENV=development
export FLASK_DEBUG=1
python app.py
```

### Database Migrations

The application uses SQLite by default. To reset the database:
1. Delete `instance/app.db`
2. Restart the application (it will create a new database)

## Troubleshooting

### Model Training Fails
- Ensure you have enough annotated images (at least some in train and val splits)
- Check that class names match between your annotations and model
- Verify the base model file exists and is valid
- Check server logs for detailed error messages

### Auto-Annotation Not Working
- Ensure ultralytics is installed: `pip install ultralytics`
- Verify the model file is a valid YOLO model (.pt)
- Check that class names in your project match the model's class names
- Lower the confidence threshold if no objects are detected

### Images Not Loading
- Check that image files exist in `instance/uploads/`
- Verify file permissions
- Check the browser console for errors

## License

This project is open source and available for use and modification.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

Inspired by [Roboflow](https://roboflow.com/) - a platform for computer vision datasets and model training.

