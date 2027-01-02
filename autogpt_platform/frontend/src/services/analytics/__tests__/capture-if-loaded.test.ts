import posthog from "posthog-js";
import { afterEach, describe, expect, test, vi } from "vitest";
import { HireFlowEvent } from "../posthog-events";
import { captureIfLoaded } from "../capture-if-loaded";

const event = Object.values(HireFlowEvent)[0];

describe("captureIfLoaded", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    posthog.__loaded = false;
  });

  test("drops an event before PostHog's init without a console error", () => {
    const consoleError = vi.spyOn(console, "error").mockReturnValue();
    const capture = vi.spyOn(posthog, "capture");

    captureIfLoaded(posthog, event);

    expect(capture).not.toHaveBeenCalled();
    expect(consoleError).not.toHaveBeenCalled();
  });

  test("passes the event on once PostHog has loaded", () => {
    const capture = vi.spyOn(posthog, "capture").mockReturnValue(undefined);
    posthog.__loaded = true;

    captureIfLoaded(posthog, event, { surface: "marketplace" });

    expect(capture).toHaveBeenCalledWith(event, { surface: "marketplace" });
  });

  test("does nothing without a client", () => {
    expect(() => captureIfLoaded(undefined, event)).not.toThrow();
  });
});
