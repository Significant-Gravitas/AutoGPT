import { describe, expect, it } from "vitest";
import { toDisplayName } from "../helper";

describe("toDisplayName", () => {
  it.each([
    ["sam_gov", "SAM.gov"],
    ["callrail", "CallRail"],
    ["shipstation", "ShipStation"],
    ["postonce", "PostOnce"],
    ["e2b", "E2B"],
    ["google_maps", "Google Maps"],
  ])("shows %s as %s", (provider, name) => {
    expect(toDisplayName(provider)).toBe(name);
  });

  it("keeps OpenAI and Codex apart when shown together", () => {
    expect(toDisplayName("openai", { distinct: true })).toBe("OpenAI");
    expect(toDisplayName("codex", { distinct: true })).toBe("OpenAI Codex");
    expect(toDisplayName("anthropic", { distinct: true })).toBe("Anthropic");
  });
});
