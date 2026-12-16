import type { StoreAgentDetails } from "@/app/api/__generated__/models/storeAgentDetails";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import {
  buildSoftwareApplication,
  serializeStructuredData,
} from "../structured-data";

const PATH = "/marketplace/agent/autogpt/lead-finder";

function listing(overrides: Partial<StoreAgentDetails> = {}) {
  return {
    agent_name: "Lead Finder",
    creator: "autogpt",
    sub_heading: "Auto-Prospect Like a Pro",
    description: "Finds local businesses on Google Maps.",
    categories: ["business"],
    rating: 4.5,
    runs: 624,
    ...overrides,
  } as StoreAgentDetails;
}

describe("buildSoftwareApplication", () => {
  beforeEach(() => {
    vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "https://platform.agpt.co");
  });

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  test("describes the listing as free, without the rating its page doesn't show", () => {
    expect(buildSoftwareApplication(listing(), PATH)).toEqual({
      "@context": "https://schema.org",
      "@type": "SoftwareApplication",
      name: "Lead Finder",
      description: "Finds local businesses on Google Maps.",
      url: "https://platform.agpt.co/marketplace/agent/autogpt/lead-finder",
      applicationCategory: ["business"],
      operatingSystem: "Web",
      offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
      author: {
        "@type": "Person",
        name: "autogpt",
        url: "https://platform.agpt.co/marketplace/creator/autogpt",
      },
    });
  });

  test.each([
    ["empty", ""],
    ["whitespace-only", "  \n "],
  ])(
    "falls back to the sub-heading when the description is %s",
    (_label, description) => {
      const node = buildSoftwareApplication(listing({ description }), PATH);

      expect(node.description).toBe("Auto-Prospect Like a Pro");
    },
  );

  test("leaves out the description when the listing has none", () => {
    const node = buildSoftwareApplication(
      listing({ description: "", sub_heading: " " }),
      PATH,
    );

    expect(node).not.toHaveProperty("description");
  });

  test.each([
    ["no categories", []],
    ["only blank categories", ["", "  "]],
  ])("leaves out the category given %s", (_label, categories) => {
    const node = buildSoftwareApplication(listing({ categories }), PATH);

    expect(node).not.toHaveProperty("applicationCategory");
  });
});

describe("serializeStructuredData", () => {
  test("keeps a value from closing the script element", () => {
    const data = { description: "Ends with </script> and <b>tags</b>" };

    const serialized = serializeStructuredData(data);

    expect(serialized).not.toContain("<");
    expect(JSON.parse(serialized)).toEqual(data);
  });
});
