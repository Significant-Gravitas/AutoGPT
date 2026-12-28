import { act, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { getKeptScheduleNote, useSavedCron } from "./useSavedCron";

describe("getKeptScheduleNote", () => {
  it("says nothing when nothing is kept", () => {
    expect(getKeptScheduleNote(undefined, "0 9 * * *")).toBeUndefined();
  });

  it("says nothing when the fields describe the kept schedule", () => {
    expect(
      getKeptScheduleNote("0 8 * * 1-5", "0 8 * * 1,2,3,4,5"),
    ).toBeUndefined();
  });

  it.each([
    ["0 9 * * 5,1", "0 9 * * 1,5"],
    ["0 9 * * 5-1", "0 9 * * 0,1,5,6"],
    ["0 9 * * 7,1", "0 9 * * 0,1"],
  ])(
    "says nothing when %s lists the days of %s in another order",
    (kept, fields) => {
      expect(getKeptScheduleNote(kept, fields)).toBeUndefined();
    },
  );

  it.each([
    ["0-59 * * * *", "0 * * * *", "Every minute"],
    ["0 9,17 * * *", "0 9 * * *", "Every day at 09:00, 17:00"],
    ["*/45 * * * *", "", "At minutes 00 and 45 of every hour"],
  ])("says what %s runs when the fields show %j", (kept, fields, label) => {
    expect(getKeptScheduleNote(kept, fields)).toBe(
      `Keeps your current schedule: ${label}`,
    );
  });
});

describe("useSavedCron", () => {
  it("keeps any supported schedule by default", () => {
    const { result } = renderHook(() => useSavedCron("* 9 * * 1-5"));
    expect(result.current.preservedCron).toBe("* 9 * * 1-5");
  });

  it.each(["* 9 * * 1-5", "0 0-23/5 * * *"])(
    "when asked, keeps only a schedule it can describe exactly, not %s",
    (cron) => {
      const { result } = renderHook(() =>
        useSavedCron(cron, { onlyWhenDescribed: true }),
      );
      expect(result.current.preservedCron).toBeUndefined();
    },
  );

  it("keeps a describable schedule until a field is edited", () => {
    const { result } = renderHook(() =>
      useSavedCron("0 9,17 * * *", { onlyWhenDescribed: true }),
    );
    expect(result.current.preservedCron).toBe("0 9,17 * * *");
    act(() => result.current.edit<number>(() => {})(1));
    expect(result.current.preservedCron).toBeUndefined();
  });
});
