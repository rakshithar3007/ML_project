"""Local OpenCV webcam capture prototype for CV-1."""

import argparse
from dataclasses import dataclass
import platform
from typing import List

import cv2
import numpy as np

from computer_vision.camera.frame_processor import FrameProcessor


@dataclass
class CameraConfig:
    """Configuration for local OpenCV VideoCapture."""

    camera_index: int = 0
    width: int = 640
    height: int = 480
    buffer_size: int = 1
    window_name: str = "E-Waste Vision - Local Camera Test"


def detect_available_cameras(max_index: int = 3) -> List[int]:
    """Probe camera indices 0..max_index and return indices that open and read a frame."""
    available: List[int] = []
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, backend)
        try:
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    available.append(idx)
        finally:
            cap.release()
    return available


class CameraCapture:
    """Context-managed OpenCV VideoCapture wrapper with graceful resource cleanup."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        """Open the configured camera and apply dimension and buffer settings."""
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.config.camera_index, backend)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Unable to open camera at index {self.config.camera_index}. "
                "Verify that a webcam is connected and camera permissions are enabled."
            )
        cap.set(cv2.CAP_PROP_BUFFERSIZE, self.config.buffer_size)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self._cap = cap

    def read_frame(self) -> np.ndarray:
        """Capture a single frame from the opened camera."""
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("Camera is not opened. Call open() first.")
        ret, frame = self._cap.read()
        if not ret or frame is None:
            raise RuntimeError("Failed to read frame from camera.")
        return frame

    def release(self) -> None:
        """Release camera handle cleanly."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()


def run_camera_preview(
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
    max_frames: int = 0,
    no_window: bool = False,
) -> None:
    """Run local camera capture loop (press 'q' or ESC to exit)."""
    processor = FrameProcessor(target_width=width, target_height=height)
    cfg = CameraConfig(camera_index=camera_index, width=width, height=height)

    with CameraCapture(cfg) as cam:
        captured = 0
        try:
            while True:
                frame = cam.read_frame()
                if not processor.should_process_frame():
                    continue
                resized = processor.resize_frame(frame)
                fps = processor.tick_fps()
                captured += 1

                if not no_window:
                    try:
                        cv2.putText(
                            resized,
                            f"FPS: {fps:.1f} (Press q to quit)",
                            (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                        )
                        cv2.imshow(cfg.window_name, resized)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break
                    except cv2.error:
                        # Headless OpenCV fallback
                        no_window = True

                if max_frames > 0 and captured >= max_frames:
                    break
        finally:
            if not no_window:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
    print(f"Captured {captured} frames cleanly.")


def main() -> None:
    """CLI entry point for local camera capture prototype."""
    parser = argparse.ArgumentParser(description="Test local OpenCV camera capture.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = until quit).")
    parser.add_argument("--probe", action="store_true", help="List available camera indices and exit.")
    parser.add_argument("--no-window", action="store_true", help="Disable GUI preview window.")
    args = parser.parse_args()

    if args.probe:
        cams = detect_available_cameras()
        print(f"Available cameras: {cams}")
        return

    run_camera_preview(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        max_frames=args.max_frames,
        no_window=args.no_window,
    )


if __name__ == "__main__":
    main()
