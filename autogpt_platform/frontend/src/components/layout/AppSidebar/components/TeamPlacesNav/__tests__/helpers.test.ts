import { describe, expect, it } from "vitest";

import { getTeamHref } from "@/app/(platform)/teams/helpers";
import type { Team } from "@/services/org-team/store";

import { ALL_TEAMS_ROW, getActiveTeamRow, getAllTeamsLabel } from "../helpers";

function team(id: string): Team {
  return {
    id,
    name: id,
    slug: null,
    isDefault: false,
    joinPolicy: "OPEN",
    orgId: "org-acme",
    lastUsedAt: null,
  };
}

describe("getActiveTeamRow", () => {
  it("lights a listed team on its place, whose path encodes its id", () => {
    const listed = team("team one");

    expect(getActiveTeamRow(getTeamHref(listed.id), [listed])).toBe(listed.id);
  });

  it("lights All teams on a place whose path doesn't decode", () => {
    expect(getActiveTeamRow("/teams/%E0%A4%A", [team("team one")])).toBe(
      ALL_TEAMS_ROW,
    );
  });
});

describe("getAllTeamsLabel", () => {
  it.each([
    [null, undefined],
    [1, "All teams, 1 team"],
    [10, "All teams, 10 teams"],
  ])("for %s teams says %s", (count, label) => {
    expect(getAllTeamsLabel(count)).toBe(label);
  });
});
