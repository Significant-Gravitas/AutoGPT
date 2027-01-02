import { describe, expect, it } from "vitest";

import { beautifyString } from "@/lib/utils";

describe("beautifyString", () => {
  it.each([
    ["PostToLinkedInBlock", "Post To LinkedIn Block"],
    ["PostToTikTokBlock", "Post To TikTok Block"],
    ["Post To LinkedIn", "Post To LinkedIn"],
    ["Post To TikTok", "Post To TikTok"],
  ])("preserves social platform spelling in %s", (name, expected) => {
    expect(beautifyString(name)).toBe(expected);
  });

  it("keeps brand names that the camel-case split would break apart", () => {
    expect(beautifyString("AnySearchExtractBlock")).toBe(
      "AnySearch Extract Block",
    );
    expect(beautifyString("AllQuietGetOnCallBlock")).toBe(
      "AllQuiet Get On Call Block",
    );
    expect(beautifyString("CallRailFindCallsBlock")).toBe(
      "CallRail Find Calls Block",
    );
    expect(beautifyString("ShipStationBuyLabelBlock")).toBe(
      "ShipStation Buy Label Block",
    );
  });

  it("keeps a plural acronym whole", () => {
    expect(beautifyString("FindIndiaGSTINsByPANBlock")).toBe(
      "Find India GSTINs By PAN Block",
    );
  });

  it("splits ordinary camel case into words", () => {
    expect(beautifyString("CompanySearchBlock")).toBe("Company Search Block");
  });
});
