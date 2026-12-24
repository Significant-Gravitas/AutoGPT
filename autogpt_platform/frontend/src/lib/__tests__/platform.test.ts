import { afterEach, describe, expect, it, vi } from "vitest";
import { isAndroidPhone } from "../platform";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("isAndroidPhone", () => {
  it.each([
    [
      "Chrome on a phone",
      "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Mobile Safari/537.36",
      true,
    ],
    [
      "an app's own browser",
      "Mozilla/5.0 (Linux; Android 16; 25010PN30G; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/158.0.0.0 Mobile Safari/537.36",
      true,
    ],
    [
      "Firefox on a phone",
      "Mozilla/5.0 (Android 16; Mobile; rv:160.0) Gecko/160.0 Firefox/160.0",
      true,
    ],
    [
      "an Android tablet",
      "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36",
      false,
    ],
    [
      "an iPhone",
      "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Mobile/15E148 Safari/604.1",
      false,
    ],
    [
      "a computer",
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36",
      false,
    ],
  ])("reads %s", (_, userAgent, expected) => {
    vi.spyOn(navigator, "userAgent", "get").mockReturnValue(userAgent);
    expect(isAndroidPhone()).toBe(expected);
  });
});
