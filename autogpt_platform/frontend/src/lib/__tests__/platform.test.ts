import { afterEach, describe, expect, it, vi } from "vitest";
import { isAndroidPhone, isPhone } from "../platform";

afterEach(() => {
  vi.restoreAllMocks();
});

const DEVICES = [
  {
    name: "Chrome on an Android phone",
    userAgent:
      "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Mobile Safari/537.36",
    androidPhone: true,
    phone: true,
  },
  {
    name: "an app's own browser on an Android phone",
    userAgent:
      "Mozilla/5.0 (Linux; Android 16; 25010PN30G; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/158.0.0.0 Mobile Safari/537.36",
    androidPhone: true,
    phone: true,
  },
  {
    name: "Firefox on an Android phone",
    userAgent:
      "Mozilla/5.0 (Android 16; Mobile; rv:160.0) Gecko/160.0 Firefox/160.0",
    androidPhone: true,
    phone: true,
  },
  {
    name: "an Android tablet",
    userAgent:
      "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36",
    androidPhone: false,
    phone: false,
  },
  {
    name: "an iPhone",
    userAgent:
      "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Mobile/15E148 Safari/604.1",
    androidPhone: false,
    phone: true,
  },
  {
    name: "an iPad asking for mobile sites",
    userAgent:
      "Mozilla/5.0 (iPad; CPU OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Mobile/15E148 Safari/604.1",
    androidPhone: false,
    phone: false,
  },
  {
    name: "a computer, as an iPad also calls itself",
    userAgent:
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Safari/605.1.15",
    androidPhone: false,
    phone: false,
  },
];

describe("telling phones from other devices", () => {
  it.each(DEVICES)("reads $name", ({ userAgent, androidPhone, phone }) => {
    vi.spyOn(navigator, "userAgent", "get").mockReturnValue(userAgent);
    expect(isAndroidPhone()).toBe(androidPhone);
    expect(isPhone()).toBe(phone);
  });
});
