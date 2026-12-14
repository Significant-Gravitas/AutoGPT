import { describe, expect, it } from "vitest";
import { isJourneyKeyName, leftoverJourneyKeys } from "../journey-keys";

const HOUR = 60 * 60 * 1000;
const NOW = Date.parse("2026-11-29T12:00:00Z");

function key(name: string, ageMs: number, status = "ACTIVE") {
  return {
    id: name,
    name,
    status,
    created_at: new Date(NOW - ageMs).toISOString(),
  };
}

describe("isJourneyKeyName", () => {
  it("matches the names the API key journey gives its keys", () => {
    expect(isJourneyKeyName("Journey reader 1795946326123-a1b2c3")).toBe(true);
    expect(isJourneyKeyName("Journey MCP client 1795946326123-0f9e8d")).toBe(
      true,
    );
  });

  it("leaves alone a key a person named Journey by hand", () => {
    for (const name of [
      "Journey keys",
      "Journey reader",
      "Journey reader 1795946326123",
      "Journey reader 1795946326123-A1B2C3",
      // The credentials journey's stamp, which no key carries.
      "Journey reader 17959463261230a1b",
      "My Journey reader 1795946326123-a1b2c3",
    ]) {
      expect(isJourneyKeyName(name), name).toBe(false);
    }
  });
});

describe("leftoverJourneyKeys", () => {
  it("takes the journey's active keys over the age, and nothing else", () => {
    const left = key("Journey reader 1795946326123-a1b2c3", 2 * HOUR);
    const running = key("Journey kept 1795946326124-b2c3d4", 10 * 60 * 1000);
    const revoked = key(
      "Journey revoked 1795946326125-c3d4e5",
      2 * HOUR,
      "REVOKED",
    );
    const handMade = key("Journey keys", 2 * HOUR);

    expect(
      leftoverJourneyKeys([left, running, revoked, handMade], NOW, HOUR),
    ).toEqual([left]);
  });
});
