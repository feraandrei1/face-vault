"""
FaceVault - Video stream processing utilities
"""

import cv2
import numpy as np
from typing import Iterator, Optional, Union


class VideoStream:
    """
    Video stream handler for real-time face processing.

    Supports webcams, video files, and IP cameras.
    """

    def __init__(
        self,
        source: Union[int, str] = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None
    ):
        """
        Initialize video stream.

        Args:
            source: Video source (0 for webcam, path for file, URL for IP camera)
            width: Frame width (optional)
            height: Frame height (optional)
            fps: Frames per second (optional)
        """
        self.source = source
        self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self.cap.set(cv2.CAP_PROP_FPS, fps)

        self._window_name = "FaceVault Stream"
        self._running = True

    @property
    def width(self) -> int:
        """Get frame width."""
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        """Get frame height."""
        return int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def fps(self) -> float:
        """Get frames per second."""
        return self.cap.get(cv2.CAP_PROP_FPS)

    @property
    def frame_count(self) -> int:
        """Get total frame count (for video files)."""
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read(self) -> Optional[np.ndarray]:
        """
        Read a single frame.

        Returns:
            Frame as numpy array or None if failed
        """
        ret, frame = self.cap.read()
        return frame if ret else None

    def __iter__(self) -> Iterator[np.ndarray]:
        """
        Iterate over video frames.

        Yields:
            Video frames as numpy arrays
        """
        while self._running:
            frame = self.read()
            if frame is None:
                break
            yield frame

            # Check for 'q' key to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    def show(
        self,
        frame: np.ndarray,
        window_name: Optional[str] = None
    ) -> None:
        """
        Display a frame in a window.

        Args:
            frame: Frame to display
            window_name: Window name (optional)
        """
        name = window_name or self._window_name
        cv2.imshow(name, frame)

    def stop(self) -> None:
        """Stop the video stream."""
        self._running = False

    def release(self) -> None:
        """Release video capture and close windows."""
        self._running = False
        self.cap.release()
        cv2.destroyAllWindows()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
        return False

    def save_frame(
        self,
        frame: np.ndarray,
        path: str
    ) -> bool:
        """
        Save a frame to disk.

        Args:
            frame: Frame to save
            path: Output file path

        Returns:
            True if successful
        """
        return cv2.imwrite(path, frame)


class VideoWriter:
    """
    Video writer for saving processed frames.
    """

    def __init__(
        self,
        path: str,
        width: int,
        height: int,
        fps: float = 30.0,
        codec: str = "mp4v"
    ):
        """
        Initialize video writer.

        Args:
            path: Output file path
            width: Frame width
            height: Frame height
            fps: Frames per second
            codec: Video codec (mp4v, XVID, etc.)
        """
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(path, fourcc, fps, (width, height))

        if not self.writer.isOpened():
            raise RuntimeError(f"Cannot create video writer: {path}")

    def write(self, frame: np.ndarray) -> None:
        """
        Write a frame to the video.

        Args:
            frame: Frame to write
        """
        self.writer.write(frame)

    def release(self) -> None:
        """Release video writer."""
        self.writer.release()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
        return False
