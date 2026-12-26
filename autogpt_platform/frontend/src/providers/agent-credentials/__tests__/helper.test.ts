import { describe, expect, it } from "vitest";
import { toDisplayName } from "../helper";

describe("toDisplayName", () => {
  it.each([
    ["sam_gov", "SAM.gov"],
    ["callrail", "CallRail"],
    ["e2b", "E2B"],
    ["google_maps", "Google Maps"],
  ])("shows %s as %s", (provider, name) => {
    expect(toDisplayName(provider)).toBe(name);
  });
});
