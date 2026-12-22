import { describe, expect, it } from "vitest";

import { canPickCreateTeam } from "../createTeamPicker";

describe("canPickCreateTeam", () => {
  it("offers the picker for a plain new chat", () => {
    expect(canPickCreateTeam(null, null)).toBe(true);
  });

  it("hides it in an expert's chat", () => {
    expect(canPickCreateTeam("expert-1", null)).toBe(false);
  });

  it("hides it when a link names the organization or team", () => {
    expect(
      canPickCreateTeam(null, { organizationId: "org-2", teamId: "team-9" }),
    ).toBe(false);
    expect(
      canPickCreateTeam(null, { organizationId: "org-2", teamId: null }),
    ).toBe(false);
  });
});
