"""Reusable OpenCV frame validation, resizing, color conversion, and FPS utilities."""

import time
from typing import Tuple

import cv2
import numpy as np


class FrameProcessor:
    """Stateless/lightweight frame processing utilities for camera and image streams."""

    def __init__(
        self,
        target_width: int = 640,
        target_height: int = 640,
        frame_skip: int = 0,
    ) -> None:
        if target_width <= 0 or target_height <= 0:
            raise ValueError("target_width and target_height must be positive integers.")
        if frame_skip < 0:
            raise ValueError("frame_skip must be >= 0.")
        self.target_width = target_width
        self.target_height = target_height
        self.frame_skip = frame_skip
        self._frame_counter = 0
        self._last_tick: float | None = None
        self._fps: float = 0.0

    @staticmethod
    def validate_frame(frame: np.ndarray | None) -> bool:
        """Return True if frame is a non-empty 3-channel uint8/numeric image."""
        if frame is None or not isinstance(frame, np.ndarray):
            return False
        if frame.ndim != 3 or frame.shape[0] <= 0 or frame.shape[1] <= 0 or frame.shape[2] != 3:
            return False
        return True

    @staticmethod
    def get_dimensions(frame: np.ndarray) -> Tuple[int, int, int]:
        """Return (width, height, channels) for a validated frame."""
        if not FrameProcessor.validate_frame(frame):
            raise ValueError("Invalid frame provided to get_dimensions.")
        height, width, channels = frame.shape
        return int(width), int(height), int(channels)

    def resize_frame(
        self,
        frame: np.ndarray,
        size: Tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Resize a validated BGR/RGB frame to (width, height)."""
        if not self.validate_frame(frame):
            raise ValueError("Cannot resize an invalid or empty frame.")
        target = size if size is not None else (self.target_width, self.target_height)
        return cv2.resize(frame, target, interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
        """Convert OpenCV BGR frame to RGB."""
        if not FrameProcessor.validate_frame(frame):
            raise ValueError("Invalid frame for BGR->RGB conversion.")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    @staticmethod
    def rgb_to_bgr(frame: np.ndarray) -> np.ndarray:
        """Convert RGB frame to OpenCV BGR."""
        if not FrameProcessor.validate_frame(frame):
            raise ValueError("Invalid frame for RGB->BGR conversion.")
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def should_process_frame(self) -> bool:
        """Apply configurable frame skipping (0 = process every frame)."""
        idx = self._frame_counter
        self._frame_counter += 1
        if self.frame_skip == 0:
            return True
        return idx % (self.frame_skip + 1) == 0

    def tick_fps(self) -> float:
        """Update and return instantaneous smoothed FPS."""
        now = time.perf_counter()
        if self._last_tick is not None:
            dt = now - self._last_tick
            if dt > 0:
                instant_fps = 1.0 / dt
                self._fps = instant_fps if self._fps == 0.0 else (0.8 * self._fps + 0.2 * instant_fps)
        self._last_tick = now
        return round(self._fps, 2)
