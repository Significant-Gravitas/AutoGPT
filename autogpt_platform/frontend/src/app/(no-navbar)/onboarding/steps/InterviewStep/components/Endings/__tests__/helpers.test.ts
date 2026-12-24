import { describe, expect, it } from "vitest";
import {
  changedSlotKeys,
  confirmedSlotsOf,
  coveredCount,
  endsInPanel,
  finishBodyOf,
  meterCopy,
  panelStateOf,
  profileCorrections,
  profileEditsOf,
  profileSlotsOf,
  screenEndingOf,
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

  it("sends the screen's ending with every typed start", () => {
    expect(typedStartBody("06-coverage-ring", null)).toEqual({
      screen_ending: "06-coverage-ring",
    });
    expect(typedStartBody("06-coverage-ring", "session-1")).toEqual({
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

describe("what That's me sends for a profile already confirmed", () => {
  const heard = profileSlotsOf({ business: "Juniper Print Shop", team: "two" });
  const confirmed = {
    work: "Juniper Print Shop",
    customers: "",
    team: "three",
    time: "",
    tools: "",
  };
  const shown = confirmedSlotsOf(
    { business: "Juniper Print Shop", team: "two" },
    confirmed,
  );

  function withValue(key: string, value: string) {
    return shown.map((slot) => (slot.key === key ? { ...slot, value } : slot));
  }

  it("shows the confirmed value in place of what Otto heard", () => {
    expect(shown.find((slot) => slot.key === "team")?.value).toBe("three");
  });

  it("keeps what Otto heard for a row the confirmation does not name", () => {
    const slots = confirmedSlotsOf({ business: "Juniper Print Shop" }, {});
    expect(slots[0].value).toBe("Juniper Print Shop");
  });

  it("sends nothing when no row changed since the last confirmation", () => {
    expect(profileEditsOf({ heard, shown, edited: shown })).toBeNull();
  });

  it("sends every difference from what Otto heard, and the rows, after a further edit", () => {
    const edited = withValue("tools", "Square");

    expect(profileEditsOf({ heard, shown, edited })).toEqual({
      corrections:
        "Not right: Who you work with: two\nAlso: Who you work with: three\nAlso: Your tools: Square",
      profile: { ...confirmed, tools: "Square" },
    });
  });

  it("sends a row set back to what Otto heard, away from the confirmed one", () => {
    const heardPartners = profileSlotsOf({ team: "two partners" });
    const shownPartners = confirmedSlotsOf(
      { team: "two partners" },
      { team: "three partners" },
    );
    const edited = shownPartners.map((slot) =>
      slot.key === "team" ? { ...slot, value: "two partners" } : slot,
    );

    const edits = profileEditsOf({
      heard: heardPartners,
      shown: shownPartners,
      edited,
    });

    expect(edits).not.toBeNull();
    expect(edits?.profile.team).toBe("two partners");
    expect(edits?.corrections).toBe(
      "Not right: Who you work with: three partners\nAlso: Who you work with: two partners",
    );
  });

  it("matches rows by slot, whatever order or subset is edited", () => {
    const edited = [
      { key: "team" as const, label: "Who you work with", value: "four" },
    ];

    expect(profileCorrections(heard, edited)).toBe(
      "Not right: Who you work with: two\nAlso: Who you work with: four",
    );
  });
});

describe("what a finish sends", () => {
  const edits = {
    corrections: "Also: Your tools: Square",
    profile: { work: "", customers: "", team: "", time: "", tools: "Square" },
  };

  it("sends nothing for a way on that neither edits nor confirms", () => {
    expect(finishBodyOf(null, false)).toBeUndefined();
  });

  it("says the profile was confirmed when nothing on it changed", () => {
    expect(finishBodyOf(null, true)).toEqual({ confirmed: true });
  });

  it("sends the edits with the confirmation", () => {
    expect(finishBodyOf(edits, true)).toEqual({ ...edits, confirmed: true });
  });

  it("sends edits alone when they come without a confirmation", () => {
    expect(finishBodyOf(edits, false)).toEqual(edits);
  });
});
