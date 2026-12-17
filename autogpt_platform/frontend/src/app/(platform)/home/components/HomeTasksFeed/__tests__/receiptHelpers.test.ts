import { afterEach, describe, expect, it } from "vitest";
import { receipt } from "../__fixtures__/feedReceipt";
import { cadenceText } from "../cadenceHelpers";
import { toReceiptView } from "../receiptHelpers";

// Deleting TZ leaves Node on the last zone set, so restore the zone by name.
const realTimeZone =
  process.env.TZ ?? Intl.DateTimeFormat().resolvedOptions().timeZone;
afterEach(() => {
  process.env.TZ = realTimeZone;
});

const HOUR = 60 * 60 * 1000;

/** A no-break space keeps "9:00 AM" on one line; read it as a space. */
function spaced(text: string | null) {
  return text?.replace(/\u00a0/g, " ") ?? null;
}

describe("when the receipt says the trial ends", () => {
  it("names the date when a clock change puts the end two days out", () => {
    process.env.TZ = "America/New_York";
    // Saturday 11:30 PM, the night the clocks go forward: 23 hours and 40
    // minutes later is Monday 12:10 AM.
    const now = new Date(2026, 2, 7, 23, 30);
    const endsAt = new Date(2026, 2, 9, 0, 10);
    expect(endsAt.getTime() - now.getTime()).toBeLessThan(24 * HOUR);

    const view = toReceiptView(receipt({ ends_at: endsAt }), now);

    expect(view?.endsDay).toBeNull();
    expect(view?.endsDate).toBe("Mon, Mar 9");
  });

  it.each([
    [new Date(2026, 11, 4, 21, 30), "today"],
    [new Date(2026, 11, 5, 9, 0), "tomorrow"],
  ])("reads %s as %s", (endsAt, day) => {
    const now = new Date(2026, 11, 4, 15, 0);
    expect(toReceiptView(receipt({ ends_at: endsAt }), now)?.endsDay).toBe(day);
  });
});

describe("cadenceText", () => {
  it.each([
    ["0 9 * * 1-5", "Every weekday at 9:00 AM"],
    ["0 9 * * mon-fri", "Every weekday at 9:00 AM"],
    ["30 8 * * *", "Every day at 8:30 AM"],
    ["0 10 * * 5", "Every Friday at 10:00 AM"],
    ["0 17 * * 1,4", "Every Monday and Thursday at 5:00 PM"],
    ["0 9 * * 0,6", "Every Saturday and Sunday at 9:00 AM"],
    ["*/30 * * * *", "Every 30 minutes"],
  ])("reads %s as %s", (cron, words) => {
    expect(spaced(cadenceText([cron], "UTC"))).toBe(words);
  });

  it("names the zone when it isn't the person's own", () => {
    expect(spaced(cadenceText(["0 9 * * 1-5"], "America/New_York"))).toBe(
      "Every weekday at 9:00 AM, New York time",
    );
  });

  it.each([
    [[], "no cron"],
    [["0 9 * * 1-5", "0 13 * * 1-5"], "two crons"],
    [["0 9 1-7 * 1"], "a form with no plain words"],
    [["not a cron"], "something else"],
  ])("says nothing for %j (%s)", (crons) => {
    expect(cadenceText(crons, "UTC")).toBeNull();
  });
});
