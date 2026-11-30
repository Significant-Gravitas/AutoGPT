// @vitest-environment node
import { describe, expect, it } from "vitest";
import { creditsAreOn } from "../credits";

// creditsAreOn reads the backend's ENABLE_CREDIT as the backend's settings
// read a boolean, so it agrees with the stack on every value the backend
// takes.

describe("creditsAreOn", () => {
  it.each(["true", "True", "TRUE", "1", "yes", "on", "t", "y"])(
    "reads ENABLE_CREDIT=%s as on",
    (value) => {
      expect(creditsAreOn({ ENABLE_CREDIT: value })).toBe(true);
    },
  );

  it.each(["false", "False", "0", "no", "off", "f", "n"])(
    "reads ENABLE_CREDIT=%s as off",
    (value) => {
      expect(creditsAreOn({ ENABLE_CREDIT: value })).toBe(false);
    },
  );

  it("reads a backend with no ENABLE_CREDIT as off, its default", () => {
    expect(creditsAreOn({})).toBe(false);
  });
});
