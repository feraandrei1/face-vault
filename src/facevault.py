"""
FaceVault - Main facial recognition class
"""

import os
import pickle
from typing import Dict, List, Optional, Union, Any
import numpy as np
import cv2

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except (ImportError, ValueError, Exception) as e:
    DEEPFACE_AVAILABLE = False
    DeepFace = None
    _DEEPFACE_ERROR = str(e)


class FaceVault:
    """
    A unified facial recognition framework with support for multiple backends.

    Attributes:
        model_name: Recognition model to use
        detector_backend: Face detection backend
        distance_metric: Distance metric for comparison
        enforce_detection: Raise error if no face detected
        align: Align faces before processing
    """

    MODELS = ["VGG-Face", "Facenet", "Facenet512", "OpenFace", "DeepFace", "DeepID", "ArcFace"]
    DETECTORS = ["opencv", "ssd", "dlib", "mtcnn", "retinaface"]
    METRICS = ["cosine", "euclidean", "euclidean_l2"]

    def __init__(
        self,
        model_name: str = "VGG-Face",
        detector_backend: str = "opencv",
        distance_metric: str = "cosine",
        enforce_detection: bool = True,
        align: bool = True,
        db_path: str = "./face_database"
    ):
        """
        Initialize FaceVault.

        Args:
            model_name: Recognition model (VGG-Face, Facenet, etc.)
            detector_backend: Face detector (opencv, mtcnn, retinaface, etc.)
            distance_metric: Distance metric (cosine, euclidean, euclidean_l2)
            enforce_detection: Raise error if no face detected
            align: Align faces before processing
            db_path: Path to face database directory
        """
        if model_name not in self.MODELS:
            raise ValueError(f"Invalid model. Choose from: {self.MODELS}")
        if detector_backend not in self.DETECTORS:
            raise ValueError(f"Invalid detector. Choose from: {self.DETECTORS}")
        if distance_metric not in self.METRICS:
            raise ValueError(f"Invalid metric. Choose from: {self.METRICS}")

        self.model_name = model_name
        self.detector_backend = detector_backend
        self.distance_metric = distance_metric
        self.enforce_detection = enforce_detection
        self.align = align
        self.db_path = db_path

        self._face_db: Dict[str, np.ndarray] = {}
        self._load_database()

        if not DEEPFACE_AVAILABLE:
            print("Warning: deepface not installed. Install with: pip install deepface")

    def _load_database(self) -> None:
        """Load face database from disk."""
        db_file = os.path.join(self.db_path, "faces.pkl")
        if os.path.exists(db_file):
            with open(db_file, "rb") as f:
                self._face_db = pickle.load(f)

    def _save_database(self) -> None:
        """Save face database to disk."""
        os.makedirs(self.db_path, exist_ok=True)
        db_file = os.path.join(self.db_path, "faces.pkl")
        with open(db_file, "wb") as f:
            pickle.dump(self._face_db, f)

    def _check_deepface(self) -> None:
        """Check if DeepFace is available."""
        if not DEEPFACE_AVAILABLE:
            raise ImportError(
                "deepface is required for this operation. "
                "Install with: pip install deepface"
            )

    def verify(
        self,
        img1: Union[str, np.ndarray],
        img2: Union[str, np.ndarray]
    ) -> Dict[str, Any]:
        """
        Verify if two images contain the same person.

        Args:
            img1: First image (path or numpy array)
            img2: Second image (path or numpy array)

        Returns:
            Dictionary with verification result and confidence
        """
        self._check_deepface()
        result = DeepFace.verify(
            img1_path=img1,
            img2_path=img2,
            model_name=self.model_name,
            detector_backend=self.detector_backend,
            distance_metric=self.distance_metric,
            enforce_detection=self.enforce_detection,
            align=self.align
        )

        return {
            "verified": result["verified"],
            "confidence": 1 - result["distance"],
            "distance": result["distance"],
            "threshold": result["threshold"],
            "model": self.model_name,
            "detector": self.detector_backend
        }

    def analyze(
        self,
        img: Union[str, np.ndarray],
        actions: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Analyze facial attributes.

        Args:
            img: Image path or numpy array
            actions: List of actions (age, gender, emotion, race)

        Returns:
            Dictionary with facial analysis results
        """
        self._check_deepface()
        if actions is None:
            actions = ["age", "gender", "emotion", "race"]

        result = DeepFace.analyze(
            img_path=img,
            actions=actions,
            detector_backend=self.detector_backend,
            enforce_detection=self.enforce_detection,
            align=self.align
        )

        if isinstance(result, list):
            result = result[0]

        return {
            "age": result.get("age"),
            "gender": result.get("dominant_gender"),
            "gender_confidence": result.get("gender", {}).get(result.get("dominant_gender"), 0),
            "dominant_emotion": result.get("dominant_emotion"),
            "emotions": result.get("emotion", {}),
            "dominant_ethnicity": result.get("dominant_race"),
            "ethnicities": result.get("race", {}),
            "face_region": result.get("region", {})
        }

    def detect_faces(
        self,
        img: Union[str, np.ndarray]
    ) -> List[Dict[str, Any]]:
        """
        Detect all faces in an image.

        Args:
            img: Image path or numpy array

        Returns:
            List of detected faces with bounding boxes
        """
        self._check_deepface()
        faces = DeepFace.extract_faces(
            img_path=img,
            detector_backend=self.detector_backend,
            enforce_detection=self.enforce_detection,
            align=self.align
        )

        results = []
        for face in faces:
            results.append({
                "face": face["face"],
                "region": face["facial_area"],
                "confidence": face.get("confidence", 1.0)
            })

        return results

    def get_embedding(
        self,
        img: Union[str, np.ndarray]
    ) -> np.ndarray:
        """
        Get face embedding vector.

        Args:
            img: Image path or numpy array

        Returns:
            Face embedding as numpy array
        """
        self._check_deepface()
        embedding = DeepFace.represent(
            img_path=img,
            model_name=self.model_name,
            detector_backend=self.detector_backend,
            enforce_detection=self.enforce_detection,
            align=self.align
        )

        if isinstance(embedding, list):
            embedding = embedding[0]

        return np.array(embedding["embedding"])

    def find_similar_face(
        self,
        img: Union[str, np.ndarray],
        threshold: Optional[float] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Check if a similar face already exists in the database.

        Args:
            img: Image path or numpy array
            threshold: Custom distance threshold for similarity

        Returns:
            Dict with match info if similar face found, None otherwise
        """
        if not self._face_db:
            return None

        embedding = self.get_embedding(img)

        # Default thresholds based on model
        default_thresholds = {
            "VGG-Face": 0.40,
            "Facenet": 0.40,
            "Facenet512": 0.30,
            "OpenFace": 0.10,
            "DeepFace": 0.23,
            "DeepID": 0.015,
            "ArcFace": 0.68
        }

        if threshold is None:
            threshold = default_thresholds.get(self.model_name, 0.40)

        for name, db_embedding in self._face_db.items():
            if self.distance_metric == "cosine":
                distance = 1 - np.dot(embedding, db_embedding) / (
                    np.linalg.norm(embedding) * np.linalg.norm(db_embedding)
                )
            elif self.distance_metric == "euclidean":
                distance = np.linalg.norm(embedding - db_embedding)
            else:  # euclidean_l2
                distance = np.linalg.norm(
                    embedding / np.linalg.norm(embedding) -
                    db_embedding / np.linalg.norm(db_embedding)
                )

            if distance <= threshold:
                return {
                    "name": name,
                    "distance": distance,
                    "confidence": 1 - distance
                }

        return None

    def register_face(
        self,
        name: str,
        img: Union[str, np.ndarray],
        check_duplicate: bool = True,
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Register a face to the database.

        Args:
            name: Name/ID for the face
            img: Image path or numpy array
            check_duplicate: If True, check for similar faces before registering
            threshold: Custom distance threshold for duplicate detection

        Returns:
            Dict with status and info (success, duplicate detected, etc.)
        """
        if check_duplicate:
            similar = self.find_similar_face(img, threshold=threshold)
            if similar:
                return {
                    "success": False,
                    "reason": "duplicate",
                    "existing_name": similar["name"],
                    "confidence": similar["confidence"]
                }

        embedding = self.get_embedding(img)
        self._face_db[name] = embedding
        self._save_database()
        return {"success": True, "name": name}

    def remove_face(self, name: str) -> bool:
        """
        Remove a face from the database.

        Args:
            name: Name/ID to remove

        Returns:
            True if removal successful
        """
        if name in self._face_db:
            del self._face_db[name]
            self._save_database()
            return True
        return False

    def recognize(
        self,
        img: Union[str, np.ndarray],
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Recognize a face against registered database.

        Args:
            img: Image path or numpy array
            threshold: Custom distance threshold

        Returns:
            Dictionary with recognition result
        """
        if not self._face_db:
            return {"name": "Unknown", "confidence": 0.0, "error": "Empty database"}

        embedding = self.get_embedding(img)

        best_match = None
        best_distance = float("inf")

        for name, db_embedding in self._face_db.items():
            if self.distance_metric == "cosine":
                distance = 1 - np.dot(embedding, db_embedding) / (
                    np.linalg.norm(embedding) * np.linalg.norm(db_embedding)
                )
            elif self.distance_metric == "euclidean":
                distance = np.linalg.norm(embedding - db_embedding)
            else:  # euclidean_l2
                distance = np.linalg.norm(
                    embedding / np.linalg.norm(embedding) -
                    db_embedding / np.linalg.norm(db_embedding)
                )

            if distance < best_distance:
                best_distance = distance
                best_match = name

        # Default thresholds based on model
        default_thresholds = {
            "VGG-Face": 0.40,
            "Facenet": 0.40,
            "Facenet512": 0.30,
            "OpenFace": 0.10,
            "DeepFace": 0.23,
            "DeepID": 0.015,
            "ArcFace": 0.68
        }

        if threshold is None:
            threshold = default_thresholds.get(self.model_name, 0.40)

        if best_distance <= threshold:
            return {
                "name": best_match,
                "confidence": 1 - best_distance,
                "distance": best_distance,
                "threshold": threshold
            }
        else:
            return {
                "name": "Unknown",
                "confidence": 0.0,
                "distance": best_distance,
                "threshold": threshold,
                "closest_match": best_match
            }

    def list_registered_faces(self) -> List[str]:
        """
        List all registered faces in the database.

        Returns:
            List of registered names/IDs
        """
        return list(self._face_db.keys())

    @staticmethod
    def draw_box(
        frame: np.ndarray,
        face: Dict[str, Any],
        color: tuple = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """
        Draw bounding box on frame.

        Args:
            frame: Image frame
            face: Face detection result with region
            color: Box color (BGR)
            thickness: Line thickness

        Returns:
            Frame with drawn bounding box
        """
        region = face.get("region", face.get("facial_area", {}))
        x = region.get("x", 0)
        y = region.get("y", 0)
        w = region.get("w", 0)
        h = region.get("h", 0)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        return frame

    @staticmethod
    def draw_label(
        frame: np.ndarray,
        face: Dict[str, Any],
        label: str,
        color: tuple = (0, 255, 0)
    ) -> np.ndarray:
        """
        Draw label above bounding box.

        Args:
            frame: Image frame
            face: Face detection result with region
            label: Text label
            color: Text color (BGR)

        Returns:
            Frame with drawn label
        """
        region = face.get("region", face.get("facial_area", {}))
        x = region.get("x", 0)
        y = region.get("y", 0)

        cv2.putText(
            frame, label, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2
        )
        return frame
