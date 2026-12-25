import { describe, expect, it, vi } from "vitest";
import { getCameraErrorMessage, stopMediaStream } from "./webcam";

describe("webcam utilities", () => {
  it("maps permission and missing-device DOMExceptions to clear user messages", () => {
    const denied = new DOMException("Denied", "NotAllowedError");
    expect(getCameraErrorMessage(denied)).toContain("permission was denied");

    const notFound = new DOMException("No camera", "NotFoundError");
    expect(getCameraErrorMessage(notFound)).toContain("No laptop webcam was found");

    const inUse = new DOMException("Busy", "NotReadableError");
    expect(getCameraErrorMessage(inUse)).toContain("in use by another application");
  });

  it("stops all MediaStream tracks cleanly to prevent camera resource leaks", () => {
    const stopA = vi.fn();
    const stopB = vi.fn();
    const fakeStream = {
      getTracks: () => [{ stop: stopA }, { stop: stopB }],
    } as unknown as MediaStream;

    stopMediaStream(fakeStream);
    expect(stopA).toHaveBeenCalledTimes(1);
    expect(stopB).toHaveBeenCalledTimes(1);

    // Null stream is a safe no-op
    expect(() => stopMediaStream(null)).not.toThrow();
  });
});
