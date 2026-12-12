import { describe, expect, test } from "vitest";
import { REFRESH_MS, WORKING_REFRESH_MS, feedRefreshMs } from "../helpers";
import { homeFeed } from "../__fixtures__/feeds";

function feedWith(working: number) {
  const feed = homeFeed();
  return { ...feed, summary: { ...feed.summary, working } };
}

describe("how often Home reads the feed", () => {
  test("every 15 seconds while someone works", () => {
    expect(WORKING_REFRESH_MS).toBe(15_000);
    expect(feedRefreshMs(feedWith(1))).toBe(WORKING_REFRESH_MS);
    expect(feedRefreshMs(feedWith(3))).toBe(WORKING_REFRESH_MS);
  });

  test("every minute when nobody works or before the first read", () => {
    expect(REFRESH_MS).toBe(60_000);
    expect(feedRefreshMs(feedWith(0))).toBe(REFRESH_MS);
    expect(feedRefreshMs(null)).toBe(REFRESH_MS);
    expect(feedRefreshMs(undefined)).toBe(REFRESH_MS);
  });
});
