import type { Org } from "@/services/org-team/store";
import { describe, expect, it } from "vitest";
import { chooseOrg } from "../workspace-lookup";

function org(id: string, isPersonal = false): Org {
  return {
    id,
    name: id,
    slug: id,
    avatarUrl: null,
    isPersonal,
    memberCount: 1,
  };
}

const ORGS = [org("personal", true), org("company"), org("other")];

describe("chooseOrg", () => {
  it("keeps the organization already open, whatever is saved or covers them", () => {
    expect(chooseOrg(ORGS, "other", "personal", "company")).toBe("other");
  });

  it("opens the saved organization before the one whose plan covers them", () => {
    expect(chooseOrg(ORGS, null, "personal", "company")).toBe("personal");
  });

  it("opens the one whose plan covers them when nothing open or saved is listed", () => {
    expect(chooseOrg(ORGS, "gone", "gone-too", "company")).toBe("company");
  });

  it("opens the personal one when the covering one isn't listed either", () => {
    expect(chooseOrg(ORGS, null, null, "left-since")).toBe("personal");
  });

  it("opens the caller's own personal organization, as the server names it, not the first personal one listed", () => {
    const listed = [org("someone-elses", true), ...ORGS];

    expect(chooseOrg(listed, null, null, null, "personal")).toBe("personal");
  });
});
