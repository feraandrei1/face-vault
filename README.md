# FaceVault

A facial recognition framework built on DeepFace with live webcam support.

## Features

- Real-time face detection via webcam
- Face verification (compare two faces)
- Face recognition against a registered database
- Facial analysis (age, gender, emotion, ethnicity)
- Support for multiple detection backends (OpenCV, MTCNN, RetinaFace, etc.)
- Support for multiple recognition models (VGG-Face, Facenet, ArcFace, etc.)

## Installation

```bash
# Clone the repository
git clone https://github.com/feraandrei1/face-vault.git
cd face-vault

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Live Demo (Webcam)

```bash
python main.py
```

**Controls:**
- `q` - Quit
- `r` - Register the detected face
- `s` - Save screenshot
- `d` - Delete all registered faces

### Process Images

```bash
# Single image
python main.py --image photo.jpg

# Folder of images
python main.py --folder ./photos/
```

## Python API

```python
from src import FaceVault

fv = FaceVault()

# Verify if two images contain the same person
result = fv.verify("image1.jpg", "image2.jpg")
print(f"Same person: {result['verified']}")
print(f"Confidence: {result['confidence']:.0%}")

# Register a face
fv.register_face("John", "john.jpg")

# Recognize faces
result = fv.recognize("unknown.jpg")
print(f"Identified: {result['name']}")

# Analyze facial attributes
analysis = fv.analyze("photo.jpg")
print(f"Age: {analysis['age']}")
print(f"Gender: {analysis['gender']}")
print(f"Emotion: {analysis['dominant_emotion']}")

# List registered faces
print(fv.list_registered_faces())

# Remove a face
fv.remove_face("John")
```

## Configuration

```python
fv = FaceVault(
    model_name='VGG-Face',      # Recognition model
    detector_backend='opencv',   # Face detector
    distance_metric='cosine',    # Distance metric
    enforce_detection=True,      # Raise error if no face found
    db_path='./face_database'    # Database storage path
)
```

**Available Models:** VGG-Face, Facenet, Facenet512, OpenFace, DeepFace, DeepID, ArcFace

**Available Detectors:** opencv, ssd, dlib, mtcnn, retinaface

## Running Tests

```bash
pytest tests/ -v
```

## License

MIT License - see [LICENSE](LICENSE) for details.
