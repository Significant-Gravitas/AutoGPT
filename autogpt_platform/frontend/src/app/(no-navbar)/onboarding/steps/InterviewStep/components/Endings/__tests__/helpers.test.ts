import { describe, expect, it } from "vitest";
import {
  changedSlotKeys,
  coveredCount,
  endsInPanel,
  meterCopy,
  panelStateOf,
  profileCorrections,
  profileSlotsOf,
  screenEndingOf,
  typedEndingOf,
  typedStartBody,
} from "../helpers";

describe("the coverage meter's line", () => {
  it("says all five are covered once nothing is left", () => {
    const all = ["work", "team", "week", "first_task", "tools"];
    expect(meterCopy(all, false)).toBe("All five covered");
    expect(meterCopy(all, true)).toBe("All five covered");
  });

  it("names both topics left when two are", () => {
    expect(meterCopy(["work", "team", "week"], false)).toBe(
      "2 to go: a first task, your tools",
    );
  });

  it("names the one topic left", () => {
    expect(meterCopy(["work", "team", "week", "tools"], false)).toBe(
      "1 to go: a first task",
    );
  });

  it("names only the next topic when three or more are left", () => {
    expect(meterCopy(["work"], false)).toBe("4 to go, next: who you work with");
    expect(meterCopy([], false)).toBe("5 to go, next: your work");
  });

  it("says how many were covered when the interview ended early", () => {
    expect(meterCopy(["work", "team"], true)).toBe("2 of 5 covered");
    expect(meterCopy([], true)).toBe("0 of 5 covered");
  });

  it("never counts a topic the meter does not know", () => {
    expect(coveredCount(["work", "pricing", "work"])).toBe(1);
    expect(meterCopy(["work", "pricing"], true)).toBe("1 of 5 covered");
  });
});

describe("the typed ending by screen size", () => {
  it("gives a phone the meter and a wide screen the card", () => {
    expect(screenEndingOf(true)).toBe("06-coverage-ring");
    expect(screenEndingOf(false)).toBe("02-profile-card");
  });

  it("lets a tester's pick win over the screen", () => {
    expect(typedEndingOf("02-profile-card", true)).toBe("02-profile-card");
    expect(typedEndingOf(null, true)).toBe("06-coverage-ring");
  });

  it("sends the screen's ending with every typed start", () => {
    expect(typedStartBody(null, "06-coverage-ring", null)).toEqual({
      screen_ending: "06-coverage-ring",
    });
    expect(
      typedStartBody("02-profile-card", "06-coverage-ring", "session-1"),
    ).toEqual({
      ending_pick: "02-profile-card",
      screen_ending: "06-coverage-ring",
      start_over: true,
      start_over_from: "session-1",
    });
  });
});

describe("the panel's slots", () => {
  it("are always the five, in order, empty until filled", () => {
    expect(profileSlotsOf(null).map((slot) => [slot.key, slot.value])).toEqual([
      ["work", ""],
      ["customers", ""],
      ["team", ""],
      ["time", ""],
      ["tools", ""],
    ]);
  });

  it("marks a slot new or changed since the read before, never an emptied one", () => {
    const before = profileSlotsOf({ business: "Juniper", team: "two" });
    const after = profileSlotsOf({ business: "Juniper", tools: ["Sheets"] });
    expect(changedSlotKeys(before, after)).toEqual(["tools"]);
    expect(changedSlotKeys([], before)).toEqual(["work", "team"]);
  });

  it("adds to a slot that was empty without calling it wrong", () => {
    const slots = profileSlotsOf({ business: "Juniper" });
    const edited = slots.map((slot) =>
      slot.key === "tools"
        ? { ...slot, value: "Sheets" }
        : slot.key === "work"
          ? { ...slot, value: "Juniper Press" }
          : slot,
    );
    expect(profileCorrections(slots, edited)).toBe(
      "Not right: Your work: Juniper\nAlso: Your work: Juniper Press\nAlso: Your tools: Sheets",
    );
  });
});

describe("the panel's state", () => {
  it("fills in while the interview runs", () => {
    expect(panelStateOf(false, false, null)).toBe("live");
  });

  it("asks to confirm at the end once something was heard", () => {
    expect(panelStateOf(true, false, { team: "two" })).toBe("confirm");
    expect(panelStateOf(true, false, null)).toBe("empty");
  });

  it("shows a handed-off interview read-only when its details can be read", () => {
    expect(panelStateOf(true, true, { team: "two" })).toBe("settled");
    expect(panelStateOf(true, true, null)).toBe("empty");
  });

  it("holds the ending's button only when there is something to confirm or settle", () => {
    expect(endsInPanel("confirm")).toBe(true);
    expect(endsInPanel("settled")).toBe(true);
    expect(endsInPanel("empty")).toBe(false);
    expect(endsInPanel("live")).toBe(false);
    expect(endsInPanel(null)).toBe(false);
  });
});
