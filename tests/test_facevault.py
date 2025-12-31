"""
Unit tests for FaceVault.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from facevault import FaceVault, DEEPFACE_AVAILABLE


class TestInitialization:
    """Test FaceVault initialization."""

    def test_default_init(self):
        """Test default initialization."""
        fv = FaceVault()
        assert fv.model_name == 'VGG-Face'
        assert fv.detector_backend == 'opencv'
        assert fv.distance_metric == 'cosine'

    def test_custom_init(self):
        """Test custom initialization."""
        fv = FaceVault(
            model_name='Facenet',
            detector_backend='mtcnn',
            distance_metric='euclidean'
        )
        assert fv.model_name == 'Facenet'
        assert fv.detector_backend == 'mtcnn'
        assert fv.distance_metric == 'euclidean'

    def test_invalid_model(self):
        """Test invalid model raises error."""
        with pytest.raises(ValueError):
            FaceVault(model_name='InvalidModel')

    def test_invalid_detector(self):
        """Test invalid detector raises error."""
        with pytest.raises(ValueError):
            FaceVault(detector_backend='invalid_detector')

    def test_invalid_metric(self):
        """Test invalid metric raises error."""
        with pytest.raises(ValueError):
            FaceVault(distance_metric='invalid_metric')


class TestConstants:
    """Test class constants."""

    def test_models_defined(self):
        """Test models list is defined."""
        assert len(FaceVault.MODELS) > 0
        assert 'VGG-Face' in FaceVault.MODELS
        assert 'Facenet' in FaceVault.MODELS

    def test_detectors_defined(self):
        """Test detectors list is defined."""
        assert len(FaceVault.DETECTORS) > 0
        assert 'opencv' in FaceVault.DETECTORS
        assert 'mtcnn' in FaceVault.DETECTORS

    def test_metrics_defined(self):
        """Test metrics list is defined."""
        assert len(FaceVault.METRICS) > 0
        assert 'cosine' in FaceVault.METRICS
        assert 'euclidean' in FaceVault.METRICS


class TestDatabase:
    """Test face database operations."""

    def test_empty_database(self, tmp_path):
        """Test empty database."""
        fv = FaceVault(db_path=str(tmp_path / "face_db"))
        assert fv.list_registered_faces() == []

    def test_remove_nonexistent(self, tmp_path):
        """Test removing non-existent face."""
        fv = FaceVault(db_path=str(tmp_path / "face_db"))
        result = fv.remove_face('nonexistent')
        assert result is False


class TestDrawingMethods:
    """Test static drawing methods."""

    def setup_method(self):
        """Set up test fixtures."""
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.face = {'region': {'x': 100, 'y': 100, 'w': 150, 'h': 150}}

    def test_draw_box(self):
        """Test draw_box method."""
        result = FaceVault.draw_box(self.frame, self.face)
        assert result.shape == self.frame.shape
        # Check that something was drawn (not all zeros)
        assert np.any(result != 0)

    def test_draw_box_custom_color(self):
        """Test draw_box with custom color."""
        result = FaceVault.draw_box(self.frame, self.face, color=(255, 0, 0))
        assert result.shape == self.frame.shape

    def test_draw_label(self):
        """Test draw_label method."""
        result = FaceVault.draw_label(self.frame, self.face, 'Test Person')
        assert result.shape == self.frame.shape

    def test_draw_box_facial_area_format(self):
        """Test draw_box with facial_area format."""
        face = {'facial_area': {'x': 100, 'y': 100, 'w': 150, 'h': 150}}
        result = FaceVault.draw_box(self.frame, face)
        assert result.shape == self.frame.shape


class TestDeepFaceIntegration:
    """Test DeepFace integration (requires deepface)."""

    @pytest.mark.skipif(not DEEPFACE_AVAILABLE, reason="DeepFace not installed")
    def test_verify_requires_images(self):
        """Test verify method exists."""
        fv = FaceVault()
        assert hasattr(fv, 'verify')

    @pytest.mark.skipif(not DEEPFACE_AVAILABLE, reason="DeepFace not installed")
    def test_analyze_requires_images(self):
        """Test analyze method exists."""
        fv = FaceVault()
        assert hasattr(fv, 'analyze')

    def test_deepface_check_without_lib(self):
        """Test _check_deepface raises error when not available."""
        if not DEEPFACE_AVAILABLE:
            fv = FaceVault()
            with pytest.raises(ImportError):
                fv._check_deepface()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
