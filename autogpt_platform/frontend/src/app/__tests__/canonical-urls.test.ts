import type { Metadata } from "next";
import { describe, expect, it, vi } from "vitest";

// Only each route's metadata is under test, not what the page renders.
vi.mock("@/app/(public)/tour/components/TourHero/TourHero", () => ({
  TourHero: () => null,
}));
vi.mock("@/app/(public)/tour/chat/TourCopilot", () => ({
  TourCopilot: () => null,
}));

// Links reach these pages with ?next=, ?plan= and UTM parameters. Naming the
// bare path as canonical keeps every variant one page in search results.
const ROUTES: [string, () => Promise<{ metadata: Metadata }>][] = [
  ["/login", () => import("../(no-navbar)/login/layout")],
  ["/signup", () => import("../(no-navbar)/signup/layout")],
  ["/tour", () => import("../(public)/tour/page")],
  ["/tour/chat", () => import("../(public)/tour/chat/page")],
];

describe("canonical URLs of public entry pages", () => {
  it.each(ROUTES)("%s names its own path as canonical", async (path, load) => {
    const { metadata } = await load();
    expect(metadata.alternates?.canonical).toBe(path);
  });
});
