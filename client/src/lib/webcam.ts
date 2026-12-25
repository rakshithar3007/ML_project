export function getCameraErrorMessage(err: unknown): string {
  if (err instanceof DOMException) {
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      return "Camera permission was denied. Please allow webcam access in your browser settings.";
    }
    if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
      return "No laptop webcam was found. Connect a camera or switch to Upload Image.";
    }
    if (err.name === "NotReadableError" || err.name === "TrackStartError") {
      return "The webcam is currently in use by another application.";
    }
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return "Unable to access the laptop webcam.";
}

export function stopMediaStream(stream: MediaStream | null): void {
  if (!stream) return;
  for (const track of stream.getTracks()) {
    track.stop();
  }
}

export async function captureVideoFrameAsFile(
  video: HTMLVideoElement,
  targetSize = 256,
  quality = 0.85
): Promise<File | null> {
  if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
    return null;
  }

  const canvas = document.createElement("canvas");
  canvas.width = targetSize;
  canvas.height = targetSize;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  // Center-crop to square before resizing so aspect ratio is preserved cleanly
  const srcSize = Math.min(video.videoWidth, video.videoHeight);
  const sx = Math.floor((video.videoWidth - srcSize) / 2);
  const sy = Math.floor((video.videoHeight - srcSize) / 2);

  ctx.drawImage(video, sx, sy, srcSize, srcSize, 0, 0, targetSize, targetSize);

  return new Promise<File | null>((resolve) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          resolve(null);
          return;
        }
        resolve(new File([blob], "webcam_frame.jpg", { type: "image/jpeg" }));
      },
      "image/jpeg",
      quality
    );
  });
}
