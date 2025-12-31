#!/usr/bin/env python3
"""
FaceVault - Live Face Detection & Recognition Demo
Run: python main.py
     python main.py --image path/to/image.jpg
Press 'q' to quit, 'r' to register a face, 's' for screenshot
"""

import cv2
import sys
import os
import argparse

sys.path.insert(0, 'src')
from facevault import FaceVault, DEEPFACE_AVAILABLE

# Create screenshots directory
SCREENSHOTS_DIR = "screenshots"
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

# More lenient threshold for cross-environment recognition (webcam vs photos)
RECOGNITION_THRESHOLD = 0.55

# Even more lenient threshold for duplicate detection (same person, different captures)
DUPLICATE_THRESHOLD = 0.65

# Padding around detected face (as fraction of face size) for better recognition
FACE_PADDING = 0.5


def process_image(image_path, fv, face_cascade):
    """Process a single image file."""
    print(f"\nProcessing image: {image_path}")

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"ERROR: Cannot load image: {image_path}")
        return

    display_frame = frame.copy()

    # Face detection with OpenCV
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    print(f"Detected {len(faces)} face(s)")

    for i, (x, y, w, h) in enumerate(faces):
        # Draw box
        cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        label = f"Face {i+1}"

        # Try recognition if deepface available and faces registered
        if DEEPFACE_AVAILABLE and fv.list_registered_faces():
            try:
                # Add padding around face crop for better recognition
                padding = int(max(w, h) * FACE_PADDING)
                y1 = max(0, y - padding)
                y2 = min(frame.shape[0], y + h + padding)
                x1 = max(0, x - padding)
                x2 = min(frame.shape[1], x + w + padding)
                face_crop = frame[y1:y2, x1:x2]
                result = fv.recognize(face_crop, threshold=RECOGNITION_THRESHOLD)
                if result.get('name') != 'Unknown':
                    label = f"{result['name']} ({result['confidence']:.0%})"
                    print(f"  Face {i+1}: {result['name']} (confidence: {result['confidence']:.0%}, distance: {result.get('distance', 0):.3f})")
                else:
                    closest = result.get('closest_match', 'none')
                    distance = result.get('distance', 0)
                    print(f"  Face {i+1}: Unknown (closest: {closest}, distance: {distance:.3f}, threshold: {RECOGNITION_THRESHOLD})")
            except Exception as e:
                print(f"  Face {i+1}: Recognition error - {e}")
        else:
            print(f"  Face {i+1}: Detected at ({x}, {y}) size {w}x{h}")

        cv2.putText(display_frame, label, (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Show result
    cv2.putText(display_frame, f"FaceVault - {os.path.basename(image_path)}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow('FaceVault - Image Analysis', display_frame)
    print("\nPress any key to continue, 'r' to register a face, 'q' to quit...")

    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            return False
        elif key == ord('r') and len(faces) > 0 and DEEPFACE_AVAILABLE:
            name = input("Enter name for the first face: ").strip()
            if name:
                x, y, w, h = faces[0]
                # Add padding around face crop for better registration
                padding = int(max(w, h) * FACE_PADDING)
                y1 = max(0, y - padding)
                y2 = min(frame.shape[0], y + h + padding)
                x1 = max(0, x - padding)
                x2 = min(frame.shape[1], x + w + padding)
                face_crop = frame[y1:y2, x1:x2]
                try:
                    result = fv.register_face(name, face_crop, threshold=DUPLICATE_THRESHOLD)
                    if result.get("success"):
                        print(f"Face registered: {name}")
                    else:
                        existing = result.get("existing_name", "unknown")
                        confidence = result.get("confidence", 0)
                        print(f"Duplicate detected! This face is already registered as '{existing}' ({confidence:.0%} match)")
                except Exception as e:
                    print(f"Registration error: {e}")
        else:
            break

    return True


def run_webcam(fv, face_cascade):
    """Run live webcam detection."""
    print("Starting webcam...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Cannot access webcam!")
        print("Check if webcam is connected and not used by another application.")
        return

    print()
    print("Controls:")
    print("  q - Quit")
    print("  r - Register current face")
    print("  s - Screenshot")
    print("  d - Delete all registered faces")
    print()
    print("Webcam started! Show your face to the camera...")
    print()

    frame_count = 0
    last_recognition_result = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        display_frame = frame.copy()

        # Face detection with OpenCV (fast, for every frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        for (x, y, w, h) in faces:
            # Draw box
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            label = "Face detected"

            # Try recognition if we have registered faces (every 10 frames for better responsiveness)
            if DEEPFACE_AVAILABLE and fv.list_registered_faces() and frame_count % 10 == 0:
                try:
                    # Add padding around face crop for better recognition
                    padding = int(max(w, h) * FACE_PADDING)
                    y1 = max(0, y - padding)
                    y2 = min(frame.shape[0], y + h + padding)
                    x1 = max(0, x - padding)
                    x2 = min(frame.shape[1], x + w + padding)
                    face_crop = frame[y1:y2, x1:x2]
                    result = fv.recognize(face_crop, threshold=RECOGNITION_THRESHOLD)
                    last_recognition_result = result
                    if result.get('name') != 'Unknown':
                        label = f"{result['name']} ({result['confidence']:.0%})"
                except Exception:
                    pass
            elif last_recognition_result.get('name') and last_recognition_result.get('name') != 'Unknown':
                label = f"{last_recognition_result['name']} ({last_recognition_result['confidence']:.0%})"

            # Display label
            cv2.putText(display_frame, label, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Info on screen
        deepface_status = "Ready" if DEEPFACE_AVAILABLE else "Not available (install: pip install deepface)"
        cv2.putText(display_frame, "FaceVault Demo", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(display_frame, f"Registered: {len(fv.list_registered_faces())} | DeepFace: {'OK' if DEEPFACE_AVAILABLE else 'NO'}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display_frame, "q=quit, r=register, s=screenshot, d=delete", (10, display_frame.shape[0]-20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Display
        cv2.imshow('FaceVault - Live Demo', display_frame)

        # Keys
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Exiting...")
            break

        elif key == ord('r'):
            # Register face
            if len(faces) > 0:
                if not DEEPFACE_AVAILABLE:
                    print("ERROR: DeepFace is not available!")
                    print("Install with: pip install deepface tensorflow")
                    print("Then restart the application.")
                else:
                    name = input("Enter name for this face: ").strip()
                    if name:
                        x, y, w, h = faces[0]
                        # Add padding around face crop for better registration
                        padding = int(max(w, h) * FACE_PADDING)
                        y1 = max(0, y - padding)
                        y2 = min(frame.shape[0], y + h + padding)
                        x1 = max(0, x - padding)
                        x2 = min(frame.shape[1], x + w + padding)
                        face_crop = frame[y1:y2, x1:x2]
                        try:
                            result = fv.register_face(name, face_crop, threshold=DUPLICATE_THRESHOLD)
                            if result.get("success"):
                                print(f"Face registered: {name}")
                            else:
                                existing = result.get("existing_name", "unknown")
                                confidence = result.get("confidence", 0)
                                print(f"Duplicate detected! This face is already registered as '{existing}' ({confidence:.0%} match)")
                        except Exception as e:
                            print(f"Registration error: {e}")
            else:
                print("No face detected!")

        elif key == ord('s'):
            # Screenshot - save to screenshots folder
            filename = os.path.join(SCREENSHOTS_DIR, f"screenshot_{frame_count}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Screenshot saved: {filename}")

        elif key == ord('d'):
            # Delete faces
            for name in fv.list_registered_faces():
                fv.remove_face(name)
            last_recognition_result = {}
            print("All faces deleted!")

    cap.release()
    cv2.destroyAllWindows()
    print("Demo closed.")


def main():
    parser = argparse.ArgumentParser(description='FaceVault - Face Detection & Recognition')
    parser.add_argument('--image', '-i', type=str, help='Path to image file to process')
    parser.add_argument('--folder', '-f', type=str, help='Path to folder with images to process')
    args = parser.parse_args()

    print("=" * 50)
    print("  FaceVault - Face Detection & Recognition")
    print("=" * 50)
    print()

    if not DEEPFACE_AVAILABLE:
        print("WARNING: DeepFace is not properly installed!")
        print("Face detection works, but registration/recognition requires DeepFace.")
        print("Install with: pip install deepface tensorflow opencv-python")
        print()
    else:
        print("DeepFace: Available")

    # Initialize
    print("Initializing FaceVault...")
    fv = FaceVault(
        model_name='VGG-Face',
        detector_backend='opencv',
        enforce_detection=False
    )
    print(f"  Model: {fv.model_name}")
    print(f"  Detector: {fv.detector_backend}")
    print(f"  Registered faces: {fv.list_registered_faces()}")
    print(f"  Screenshots folder: {SCREENSHOTS_DIR}/")
    print()

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    if args.image:
        # Process single image
        process_image(args.image, fv, face_cascade)
        cv2.destroyAllWindows()
    elif args.folder:
        # Process folder of images
        print(f"Processing images from: {args.folder}")
        extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
        files = [f for f in os.listdir(args.folder) if f.lower().endswith(extensions)]

        for filename in sorted(files):
            filepath = os.path.join(args.folder, filename)
            if not process_image(filepath, fv, face_cascade):
                break
        cv2.destroyAllWindows()
    else:
        # Run webcam mode
        run_webcam(fv, face_cascade)


if __name__ == "__main__":
    main()
