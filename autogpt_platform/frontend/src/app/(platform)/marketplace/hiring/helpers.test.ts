import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { describe, expect, it } from "vitest";

import {
  describeFailed,
  describeHire,
  describeOutcome,
  describeOwners,
  hireLabel,
  type HireOutcome,
} from "./helpers";
import type { HireTargets } from "./useHireFor";
import type { HiringTeam } from "./useHiringTeams";

function team(name: string, over: Partial<HiringTeam> = {}): HiringTeam {
  return {
    mayHire: true,
    hasExpert: false,
    isLoading: false,
    isFailed: false,
    canChat: false,
    ...over,
    team: {
      id: name,
      name,
      slug: null,
      isDefault: false,
      joinPolicy: "OPEN",
      orgId: "org-acme",
      memberCount: 4,
    },
  };
}

const DESIGN = team("Design");
const PLATFORM = team("Platform");
const LONG = team("Customer onboarding and renewals");

function who(isYou: boolean, ...teams: HiringTeam[]): HireTargets {
  return { isYou, teams };
}

describe("hireLabel", () => {
  it.each([
    [who(true), "Hire"],
    [who(false), "Hire"],
    [who(false, PLATFORM), "Hire for Platform"],
    [who(false, LONG), "Hire for this team"],
    [who(false, DESIGN, PLATFORM), "Hire for 2 teams"],
    [who(true, PLATFORM), "Hire for you and Platform"],
    [who(true, DESIGN, PLATFORM), "Hire for you and 2 teams"],
  ])("%#: %o", (targets, label) => {
    expect(hireLabel(targets)).toBe(label);
  });
});

describe("describeHire", () => {
  it.each([
    [who(false), null],
    [who(true), "Only you can use Remy. Remy uses your connections."],
    [
      who(false, DESIGN),
      "All 4 members of Design will see Remy. Chat with a team's expert is not ready yet. Remy uses Design's connections.",
    ],
    [
      who(false, team("Design", { canChat: true })),
      "All 4 members of Design can use Remy. Remy uses Design's connections.",
    ],
    [
      who(false, DESIGN, PLATFORM),
      "Design and Platform each get their own Remy, with their own connections and weekly limit.",
    ],
    [
      who(false, DESIGN, PLATFORM, LONG),
      "Each team gets its own Remy, with its own connections and weekly limit.",
    ],
    [
      who(true, DESIGN),
      "You and Design each get your own Remy: yours with your connections, Design's with the team's. Each has its own weekly limit.",
    ],
    [
      who(true, DESIGN, PLATFORM),
      "You and 2 teams each get your own Remy: yours with your connections, each team's with its own. Each has its own weekly limit.",
    ],
  ])("%#", (targets, line) => {
    expect(describeHire("Remy", targets)).toBe(line);
  });
});

describe("describeOwners", () => {
  it.each([
    [[], true, "Yours"],
    [[PLATFORM], false, "Platform's"],
    [[PLATFORM], true, "Yours and Platform's"],
    [[DESIGN, PLATFORM], false, "2 teams'"],
    [[DESIGN, PLATFORM], true, "Yours and 2 teams'"],
  ])("%#", (teams, isYours, mark) => {
    expect(
      describeOwners(
        teams.map((option) => option.team),
        isYours,
      ),
    ).toBe(mark);
  });
});

describe("describeFailed", () => {
  it.each([
    [[PLATFORM], "Platform"],
    [[LONG], "this team"],
    [[PLATFORM, DESIGN], "Platform and Design"],
    [[PLATFORM, DESIGN, LONG], "3 of these teams"],
  ])("%#", (failed, who) => {
    expect(describeFailed(failed)).toBe(
      `We couldn't check whether you can hire for ${who}.`,
    );
  });
});

describe("describeOutcome", () => {
  function outcome(
    targets: HireTargets,
    status: HireOutcome["status"],
    failures: string[] = [],
    limit = status === "full" ? 35 : null,
  ): HireOutcome {
    return { targets, status, failures, limit };
  }

  it("says who couldn't take the expert, and tries only them again", () => {
    const { title, retry } = describeOutcome("Remy", [
      outcome(who(true), "failed"),
      outcome(who(false, DESIGN), "joined"),
      outcome(who(false, PLATFORM), "failed"),
    ]);
    expect(title).toBe(
      "Remy joined Design. Hiring for you and Platform didn't work.",
    );
    expect(retry).toEqual(who(true, PLATFORM));
  });

  it.each([
    [[DESIGN], "You and Design each have your own Remy now."],
    [[DESIGN, PLATFORM], "You and 2 teams each have your own Remy now."],
  ])("counts the person in (%#)", (teams, title) => {
    expect(
      describeOutcome("Remy", [
        outcome(who(true), "joined"),
        ...teams.map((option) => outcome(who(false, option), "joined")),
      ]).title,
    ).toBe(title);
  });

  it("says when only the person got the expert", () => {
    expect(
      describeOutcome("Remy", [
        outcome(who(true), "joined"),
        outcome(who(false, PLATFORM), "failed"),
      ]).title,
    ).toBe("Remy joined as your expert. Hiring for Platform didn't work.");
  });

  it("names a full team, and doesn't try it again", () => {
    const { title, detail, retry } = describeOutcome("Remy", [
      outcome(who(false, DESIGN), "joined"),
      outcome(who(false, LONG), "full"),
    ]);
    expect(title).toBe(
      "Remy joined Design. The team can't add another expert yet",
    );
    expect(detail).toBe(
      "A team can have 35 experts at work. Fire one of the team's on the Experts page first.",
    );
    expect(retry).toBeNull();
  });

  it("leaves out how many a team can have when the server doesn't say", () => {
    expect(
      describeOutcome("Remy", [outcome(who(false, PLATFORM), "full", [], null)])
        .detail,
    ).toBe("Fire one of Platform's on the Experts page first.");
  });

  it("says that the person has as many as they can, and doesn't try that again", () => {
    const LIMIT =
      "You have as many experts as you can have. Fire one on the Experts page first.";
    expect(
      describeOutcome("Remy", [
        outcome(who(true), "full"),
        outcome(who(false, PLATFORM), "joined"),
      ]),
    ).toEqual({
      title: "Remy joined Platform. Hiring for you didn't work.",
      detail: LIMIT,
      isGood: false,
      retry: null,
    });

    const both = describeOutcome("Remy", [
      outcome(who(true), "full"),
      outcome(who(false, PLATFORM), "full"),
      outcome(who(false, DESIGN), "failed"),
    ]);
    expect(both.title).toBe("Hiring for you, Design and Platform didn't work.");
    expect(both.detail).toBe(
      `${LIMIT} A team can have 35 experts at work. Fire one of Platform's on the Experts page first.`,
    );
    expect(both.retry).toEqual(who(false, DESIGN));
  });

  it("says why the plan refused one of them, and doesn't try that again", () => {
    const reason =
      "This organization needs an active plan to use this feature.";
    expect(
      describeOutcome("Remy", [
        outcome(who(false, DESIGN), "joined"),
        {
          ...outcome(who(false, PLATFORM), "planless"),
          error: new ApiError(reason, 402, { detail: reason }),
        },
      ]),
    ).toEqual({
      title: "Remy joined Design. Hiring for Platform didn't work.",
      detail: reason,
      isGood: false,
      retry: null,
    });
  });

  it("lists workflows that didn't install, and offers to finish", () => {
    const { title, detail, retry } = describeOutcome("Remy", [
      outcome(who(false, DESIGN), "unfinished", ["Calendar", "Digest"]),
      outcome(who(false, PLATFORM), "joined"),
    ]);
    expect(title).toBe(
      "Remy joined Design and Platform, but some workflows didn't install",
    );
    expect(detail).toBe("Calendar, Digest");
    expect(retry).toEqual(who(false, DESIGN));
  });

  it.each([
    ["failed" as const, who(false, DESIGN, PLATFORM), /^Some workflows/],
    ["full" as const, who(false, DESIGN), /^A team can have 35 .* Some/],
  ])(
    "also finishes a setup beside a team that %s",
    (status, again, sentences) => {
      const { title, detail, retry } = describeOutcome("Remy", [
        outcome(who(false, DESIGN), "unfinished", ["Calendar"]),
        outcome(who(false, PLATFORM), status),
      ]);
      expect(title).toMatch(/^Remy joined Design\. /);
      expect(detail).toMatch(sentences);
      expect(detail).toContain("Some workflows didn't install: Calendar.");
      expect(retry).toEqual(again);
    },
  );
});
