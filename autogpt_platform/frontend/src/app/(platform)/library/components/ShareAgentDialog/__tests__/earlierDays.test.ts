import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { describe, expect, it } from "vitest";

import { listEarlierDays } from "../earlierDays";
import { describeKept } from "../keptVersion";

const NOW = new Date(2026, 11, 23, 18);

type Save = [version: number, savedAt: Date, by?: string];

const at = (month: number, date: number, hour = 9) =>
  new Date(2026, month - 1, date, hour);

/** The first is the workflow as it is now, unless told otherwise. */
const saves = (list: Save[], active = list[0][0]) =>
  list.map(([version, created_at, by]) => ({
    version,
    created_at,
    is_active: version === active,
    created_by_user_id: by ?? null,
  }));

const shared = (version: number, created_at: Date, follow_latest = false) => ({
  agent_graph_version: version,
  created_at,
  follow_latest,
});

const people = (...names: [string, string | null][]) =>
  names.map(([user_id, name]) => ({
    user_id,
    name,
    email: `${user_id}@acme.test`,
  })) as OrgMemberResponse[];

const list = (
  terms: ReturnType<typeof shared>,
  versions: ReturnType<typeof saves>,
  members: OrgMemberResponse[] = [],
  now = NOW,
) => listEarlierDays({ terms, versions, members, now });

const shown = (result: ReturnType<typeof list>) =>
  result?.days.map(({ label, version, isKept }) =>
    [label, version, isKept && "kept"].filter(Boolean).join(" "),
  );

describe("the days a team can be put back to", () => {
  it("names the state from the day of sharing by that day, whatever the team has now", () => {
    const versions = saves([
      [4, at(12, 20)],
      [3, at(12, 11)],
      [2, at(11, 28)],
      [1, at(11, 14)],
    ]);
    // Shared on Dec 1 with what was saved on Nov 28, then sent the changes.
    expect(shown(list(shared(3, at(12, 1)), versions))).toEqual([
      "Today",
      "Dec 11 3 kept",
      "Dec 1 2",
      "Nov 14 1",
    ]);
  });

  it("has one row a day, for the last time it was saved", () => {
    const versions = saves([
      [5, at(12, 20)],
      [4, at(12, 3, 17)],
      [3, at(12, 3, 11)],
      [2, at(12, 3, 9)],
      [1, at(11, 2)],
    ]);
    expect(shown(list(shared(1, at(11, 2, 10)), versions))).toEqual([
      "Today",
      "Dec 3 4",
      "Nov 2 1 kept",
    ]);
  });

  it("gives the day's row to what the team has now, over a later save that day", () => {
    const versions = saves([
      [4, at(12, 20)],
      [3, at(12, 11, 17)],
      [2, at(12, 11, 9)],
      [1, at(11, 2)],
    ]);
    expect(shown(list(shared(2, at(12, 11, 12)), versions))).toEqual([
      "Today",
      "Dec 11 2 kept",
      "Nov 2 1",
    ]);
  });

  it("keeps the state it was shared with within reach, over a later save that day", () => {
    const versions = saves([
      [5, at(12, 20)],
      [4, at(12, 15)],
      [3, at(12, 11, 17)],
      [2, at(12, 11, 9)],
      [1, at(11, 2)],
    ]);
    // Shared at noon, and sent the changes on Dec 15.
    expect(shown(list(shared(4, at(12, 11, 12)), versions))).toEqual([
      "Today",
      "Dec 15 4 kept",
      "Dec 11 2",
      "Nov 2 1",
    ]);
    // What it has now comes first.
    expect(shown(list(shared(3, at(12, 11, 12)), versions))).toEqual([
      "Today",
      "Dec 15 4",
      "Dec 11 3 kept",
      "Nov 2 1",
    ]);
  });

  it("says earlier today only for what the team has", () => {
    const versions = saves([
      [5, at(12, 23, 17)],
      [4, at(12, 23, 14)],
      [3, at(12, 23, 9)],
      [2, at(12, 22)],
      [1, at(12, 3)],
    ]);
    expect(shown(list(shared(3, at(12, 23, 10)), versions))).toEqual([
      "Today",
      "Earlier today 3 kept",
      "Yesterday 2",
      "Dec 3 1",
    ]);
    expect(shown(list(shared(5, at(12, 23, 10), true), versions))).toEqual([
      "Today kept",
      "Yesterday 2",
      "Dec 3 1",
    ]);
  });

  it("doesn't list the day of the state that is today's a second time", () => {
    // Somebody went back to version 2, so that is the workflow now.
    const versions = saves(
      [
        [3, at(12, 11)],
        [2, at(12, 3)],
        [1, at(11, 2)],
      ],
      2,
    );
    expect(shown(list(shared(2, at(12, 3)), versions))).toEqual([
      "Today kept",
      "Dec 11 3",
      "Nov 2 1",
    ]);
  });

  it("marks no row for a state older than the list", () => {
    const versions = saves([
      [60, at(12, 20)],
      [59, at(12, 3)],
    ]);
    expect(shown(list(shared(2, at(6, 1)), versions))).toEqual([
      "Today",
      "Dec 3 59",
    ]);
  });

  it("is nothing without an earlier day, or a known history", () => {
    const versions = saves([
      [2, at(12, 20)],
      [1, at(12, 3)],
    ]);
    expect(list(shared(1, at(12, 3)), versions)).toBeNull();
    expect(list(shared(1, at(12, 3)), saves([[1, at(12, 3)]]))).toBeNull();
    expect(list(shared(1, at(12, 3)), [])).toBeNull();
    // Saved since the list was read.
    expect(list(shared(3, at(12, 3)), versions)).toBeNull();
  });

  it("adds the year to a day of another one", () => {
    const versions = saves([
      [2, new Date(2027, 0, 2, 9)],
      [1, at(12, 3)],
    ]);
    const result = list(
      shared(2, new Date(2027, 0, 2, 10)),
      versions,
      [],
      new Date(2027, 0, 3, 9),
    );
    expect(shown(result)).toEqual(["Today kept", "Dec 3, 2026 1"]);
  });

  it("says for each day what the team's row will say once it is on it", () => {
    const versions = saves([
      [6, at(12, 23, 12)],
      [5, at(12, 22, 9)],
      [4, at(12, 11, 17)],
      [3, at(12, 11, 9)],
      [2, at(11, 28)],
      [1, at(11, 14)],
    ]);
    const terms = shared(4, at(12, 1));
    const days = list(terms, versions)?.days.slice(1) ?? [];
    expect(days.map(({ label }) => label)).toEqual([
      "Yesterday",
      "Dec 11",
      "Dec 1",
      "Nov 14",
    ]);
    for (const { version, words, label } of days) {
      const row = describeKept(
        { ...terms, agent_graph_version: version ?? 0 },
        versions,
        NOW,
      );
      expect(row.words).toBe(words);
      expect(words.toLowerCase()).toContain(label.toLowerCase());
    }
  });
});

describe("who saved a day", () => {
  const versions = saves([
    [5, at(12, 20)],
    [4, at(12, 4), "lee"],
    [3, at(12, 3), "mo"],
    [2, at(12, 2), "nameless"],
    [1, at(12, 1), "gone"],
  ]);

  it("goes by the first name, or the full one where two share it", () => {
    const members = people(
      ["lee", "Lee Chen"],
      ["other", "Lee Brown"],
      ["mo", "Mo Haddad"],
      ["nameless", null],
    );
    const result = list(shared(5, at(12, 20)), versions, members);
    expect(result?.days.map(({ savedBy }) => savedBy)).toEqual([
      null,
      "Lee Chen",
      "Mo",
      "nameless",
      null,
    ]);
  });
});

describe("the end of the list", () => {
  const many = (count: number, oldest: number) =>
    saves(
      Array.from(
        { length: count },
        (_, i): Save => [oldest + count - 1 - i, new Date(2026, 11, 20 - i, 9)],
      ),
    );

  it("is cut only where the workflow has older saves than the server lists", () => {
    const isCut = (count: number, oldest: number) =>
      list(shared(oldest, at(6, 1)), many(count, oldest))?.isCut;
    expect(isCut(50, 2)).toBe(true);
    expect(isCut(50, 1)).toBe(false);
    expect(isCut(49, 1)).toBe(false);
  });
});
