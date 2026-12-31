import { getGetV2GetOrganizationPlanMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { server } from "@/mocks/mock-server";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  day,
  DESIGN,
  GENERAL,
  grant,
  inTeam,
  NOW,
  openBox,
  openTerms,
  PLATFORM,
  rowOf,
  seedPerson,
  sharedWith,
  ShareServer,
  version,
  WORKFLOW,
} from "./share-place";

vi.mock("@/components/molecules/Dialog/Dialog", async () => ({
  Dialog: (await import("./mock-dialog")).MockDialog,
}));

let acme: ShareServer;

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  seedPerson("mo");
  acme = new ShareServer();
  acme.listen();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllEnvs();
  Reflect.deleteProperty(navigator, "clipboard");
});

/** The clipboard alone; the rest of the browser stays as it is. */
function stubClipboard() {
  const writeText = vi.fn();
  Object.defineProperty(navigator, "clipboard", {
    value: { writeText },
    configurable: true,
  });
  return writeText;
}

const inBox = () => within(screen.getByRole("dialog"));
const people = () =>
  inBox()
    .getAllByRole("listitem")
    .map((row) => row.textContent);

function offersNoSharing() {
  expect(inBox().queryAllByRole("region")).toHaveLength(0);
  expect(
    inBox().queryByRole("button", { name: /^(Add|Share|Stop)/ }),
  ).toBeNull();
}

describe("a member the server lets neither share nor see who has it", () => {
  beforeEach(() => {
    acme.listing = { failsWith: 403 };
  });

  it("reads who can, by name and why", async () => {
    openBox();

    expect(
      await screen.findByRole("heading", {
        name: "Lee or Nicholas can share this",
      }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "It is Platform's workflow, so they choose which other teams get it.",
      ),
    ).toBeDefined();
    expect(people()).toEqual([
      "Lee ChenTeam admin of Platform · made this workflow",
      "NicholasOwner of Acme, in Platform",
    ]);
    offersNoSharing();
  });

  it("isn't told that its maker can, when the maker is a plain member", async () => {
    acme.versions = [
      version(1, day(11, 2), { is_active: true, created_by_user_id: "mo" }),
    ];
    openBox();

    await screen.findByRole("heading", {
      name: "Lee or Nicholas can share this",
    });
    expect(people().join()).not.toContain("Mo Haddad");
    expect(people().join()).not.toContain("made this workflow");
  });

  it.each([
    ["only one", [inTeam("lee", "Lee Chen", true)], "Lee can share this"],
    [
      "two with the same first name",
      [inTeam("lee", "Lee Chen", true), inTeam("lee-b", "Lee Brown", true)],
      "Lee Chen or Lee Brown can share this",
    ],
    [
      "three",
      [
        inTeam("lee", "Lee Chen", true),
        inTeam("nicholas", "Nicholas"),
        inTeam("nadia", "Nadia Rahman"),
      ],
      "Lee, Nicholas or 1 other can share this",
    ],
    [
      "four",
      [
        inTeam("lee", "Lee Chen", true),
        inTeam("sam", "Sam Okafor", true),
        inTeam("nicholas", "Nicholas"),
        inTeam("nadia", "Nadia Rahman"),
      ],
      "Lee, Sam or 2 others can share this",
    ],
  ])("names %s", async (_who, members, words) => {
    acme.teamMembers = members;
    openBox();
    expect(await screen.findByRole("heading", { name: words })).toBeDefined();
  });

  it("calls somebody without a name by the start of their email", async () => {
    acme.teamMembers = [
      inTeam("lee", null, true),
      inTeam("nicholas", "Nicholas"),
    ];
    openBox();

    expect(
      await screen.findByRole("heading", {
        name: "lee or Nicholas can share this",
      }),
    ).toBeDefined();
    expect(people()[0]).toContain("lee@acme.com");
  });

  it("calls the organization's owner and admins by their role in General", async () => {
    acme.teams = [{ ...GENERAL, id: "platform" }];
    acme.teamMembers = [
      inTeam("nicholas", "Nicholas", true),
      inTeam("nadia", "Nadia Rahman", true),
    ];
    openBox();

    await screen.findByRole("heading", {
      name: "Nicholas or Nadia can share this",
    });
    expect(people()).toEqual([
      "NicholasOwner of Acme, in General",
      "Nadia RahmanAdmin of Acme, in General",
    ]);
  });

  it("tells two people with the same name apart by their addresses", async () => {
    acme.teamMembers = [
      inTeam("lee", "Lee Chen", true),
      inTeam("lee-b", "Lee Chen", true),
    ];
    openBox();

    await screen.findByRole("heading", {
      name: "lee@acme.com or lee-b@acme.com can share this",
    });
    expect(people()).toEqual([
      "Lee Chenlee@acme.com · Team admin of Platform · made this workflow",
      "Lee Chenlee-b@acme.com · Team admin of Platform",
    ]);
  });

  it("leaves out a team admin who is no longer in the organization", async () => {
    acme.teamMembers = [
      inTeam("lee", "Lee Chen", true),
      inTeam("gone", "Gil Ortega", true),
    ];
    openBox();

    expect(
      await screen.findByRole("heading", { name: "Lee can share this" }),
    ).toBeDefined();
    expect(people()).toHaveLength(1);
  });

  it.each([
    ["the organization's", () => (acme.members = { failsWith: 500 })],
    ["the team's", () => (acme.teamMembers = { failsWith: 500 })],
  ])(
    "names nobody from an older list once %s members can't be read again",
    async (_whose, fails) => {
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });
      openBox(WORKFLOW, queryClient);
      await screen.findByRole("heading", {
        name: "Lee or Nicholas can share this",
      });

      fails();
      await act(() => queryClient.invalidateQueries());

      expect(
        await screen.findByRole("heading", {
          name: /^A team admin of Platform/,
        }),
      ).toBeDefined();
      expect(inBox().queryAllByRole("listitem")).toHaveLength(0);
    },
  );

  it.each([
    [
      "the team's members can't be read",
      () => (acme.teamMembers = { failsWith: 403 }),
    ],
    [
      "the organization's can't, so its owner and admins would be missing",
      () => (acme.members = { failsWith: 500 }),
    ],
    ["the team has no admin", () => (acme.teamMembers = [inTeam("mo", "Mo")])],
  ])("names nobody when %s", async (_why, arrange) => {
    arrange();
    openBox();

    expect(
      await screen.findByRole("heading", {
        name: "A team admin of Platform can share this, and Acme's owner and admins in that team",
      }),
    ).toBeDefined();
    expect(inBox().queryAllByRole("listitem")).toHaveLength(0);
  });

  it("copies a link that opens the workflow in its team", async () => {
    const writeText = stubClipboard().mockResolvedValue(undefined);
    openBox();
    fireEvent.click(
      await screen.findByRole("button", { name: "Copy a link to send them" }),
    );

    expect(
      await screen.findByRole("button", { name: "Link copied" }),
    ).toBeDefined();
    const url = new URL(writeText.mock.calls[0][0]);
    expect(Object.fromEntries(url.searchParams)).toEqual({
      flowID: "graph-1",
      organizationId: "org-1",
      teamId: "platform",
    });
  });

  it("says when the link couldn't be copied", async () => {
    stubClipboard().mockRejectedValue(new Error("refused"));
    openBox();
    fireEvent.click(
      await screen.findByRole("button", { name: "Copy a link to send them" }),
    );

    expect(await screen.findByText("Couldn't copy link")).toBeDefined();
    expect(screen.queryByRole("button", { name: "Link copied" })).toBeNull();
  });
});

describe("a person refused after the box had loaded", () => {
  it.each([
    ["while the box stays open", false],
    ["on opening the box again", true],
  ])(
    "doesn't see who has it when a refresh after the refusal only fails, %s",
    async (_when, opensAgain) => {
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });
      acme.grants = [grant("sales")];
      const view = openBox(WORKFLOW, queryClient);
      await rowOf("Sales");

      acme.listing = { failsWith: 403 };
      await act(() => queryClient.invalidateQueries());
      await screen.findByRole("heading", { name: /can share this$/ });

      acme.listing = { failsWith: 500 };
      if (opensAgain) {
        view.unmount();
        openBox(WORKFLOW, queryClient);
      } else {
        await act(() => queryClient.invalidateQueries());
      }
      expect(
        await screen.findByText("We couldn't load who has this."),
      ).toBeDefined();
      offersNoSharing();
    },
  );
});

describe("an owner or admin outside the workflow's team", () => {
  beforeEach(() => {
    seedPerson("nadia");
    acme.versions = { failsWith: 404 };
    acme.teams = [
      GENERAL,
      { ...PLATFORM, is_member: false },
      ...acme.teams.slice(2),
    ];
    acme.grants = [grant("sales")];
    acme.standing = {
      may_share: false,
      cannot_share_reason: "join_team",
      team_to_join: { id: "platform", name: "Platform", can_join: true },
    };
  });

  it("sees who has it, may stop a share, and joins to make one", async () => {
    let hasJoined = false;
    server.use(
      http.post("*/workspaces/platform/join", () => {
        hasJoined = true;
        acme.standing = {};
        acme.teams = acme.teams.map((team) => ({ ...team, is_member: true }));
        return HttpResponse.json({ ...PLATFORM, is_member: true });
      }),
    );
    openBox();

    expect(await screen.findByText("Platform's workflow")).toBeDefined();
    expect((await rowOf("Sales")).textContent).toContain(
      "4 members · can view",
    );
    expect(
      screen.getByText("Join Platform to share its workflows"),
    ).toBeDefined();
    expect(
      screen.getByText(
        "It is Platform's workflow. You can still stop sharing with the teams above.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Add a team" })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Join Platform" }));
    expect(
      await screen.findByRole("region", { name: "Add a team" }),
    ).toBeDefined();
    expect(hasJoined).toBe(true);
    await waitFor(() =>
      expect(useOrgTeamStore.getState().teams.map(({ id }) => id)).toContain(
        "platform",
      ),
    );
  });

  it("keeps the way to join when joining fails", async () => {
    server.use(
      http.post("*/workspaces/platform/join", () =>
        HttpResponse.json({ detail: "error" }, { status: 400 }),
      ),
    );
    openBox();
    fireEvent.click(
      await screen.findByRole("button", { name: "Join Platform" }),
    );

    expect(await screen.findByText("Couldn't join team")).toBeDefined();
    expect(screen.getByRole("button", { name: "Join Platform" })).toBeDefined();
    expect(screen.queryByRole("region", { name: "Add a team" })).toBeNull();
  });

  it("is told a team admin needs to add them to a private team", async () => {
    acme.standing = {
      may_share: false,
      cannot_share_reason: "join_team",
      team_to_join: { id: "platform", name: "Platform", can_join: false },
    };
    openBox();

    expect(
      await screen.findByText(
        "Platform is private, so one of its team admins needs to add you. You can still stop sharing with the teams above.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Join/ })).toBeNull();
  });

  it("isn't told of teams above when there are none", async () => {
    acme.grants = [];
    openBox();

    await sharedWith();
    expect(screen.getByText("It is Platform's workflow.")).toBeDefined();
    expect(screen.queryByText(/still stop sharing/)).toBeNull();
  });
});

describe("a workflow nobody can share", () => {
  it.each([
    [
      [grant("sales")],
      "This workflow's team was deleted, so it can't be shared. You can still stop sharing with the teams above.",
    ],
    [[], "This workflow's team was deleted, so it can't be shared."],
  ])("says its team was deleted", async (grants, words) => {
    acme.versions = { failsWith: 404 };
    acme.grants = grants;
    acme.standing = { may_share: false, cannot_share_reason: "team_deleted" };
    openBox();

    expect(await screen.findByText(words)).toBeDefined();
    expect(screen.queryByRole("region", { name: "Add a team" })).toBeNull();
    expect(
      screen.queryAllByRole("button", { name: /^Stop sharing with/ }),
    ).toHaveLength(grants.length);
  });

  describe("because it belongs to the whole organization", () => {
    beforeEach(() => {
      acme.versions = [
        version(1, day(11, 2), {
          is_active: true,
          owner_type: "ORG",
          team_id: null,
        }),
      ];
    });

    const WHOSE = "It belongs to all of Acme, not to one team.";

    async function saysEveryoneHasIt(whose = WHOSE) {
      expect(
        await screen.findByText("Everyone at Acme can already use this."),
      ).toBeDefined();
      expect(await screen.findByText(whose)).toBeDefined();
    }

    it.each([
      ["its owner, when no team has it beside that", null],
      ["a member, whom the server refuses the list", { failsWith: 403 }],
    ])("says everyone has it, and no more, to %s", async (_who, listing) => {
      if (listing) acme.grants = [grant("sales")];
      acme.listing = listing;
      openBox();

      await saysEveryoneHasIt();
      offersNoSharing();
    });

    it("lists a team it was shared with before, so that can still be stopped", async () => {
      acme.grants = [grant("sales", { agent_graph_version: 1 })];
      openBox();

      await saysEveryoneHasIt(
        `${WHOSE} You can still stop sharing with the teams above.`,
      );
      expect(
        (await rowOf("Sales")).compareDocumentPosition(
          screen.getByText("Everyone at Acme can already use this."),
        ) & Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
      expect(screen.queryByRole("region", { name: "Add a team" })).toBeNull();

      await openTerms("Sales");
      fireEvent.click(
        await screen.findByRole("menuitem", {
          name: "Stop sharing with Sales",
        }),
      );
      await waitFor(async () =>
        expect((await rowOf("Sales")).textContent).toContain(
          "No longer has this workflow",
        ),
      );
      expect(acme.stops).toEqual(["grant-sales"]);
      await saysEveryoneHasIt();
    });

    it("doesn't say a team lost it when the server refused the stop, and then the list", async () => {
      acme.grants = [grant("sales", { agent_graph_version: 1 })];
      openBox();
      await openTerms("Sales");
      acme.stop = { failsWith: 403 };
      acme.listing = { failsWith: 403 };
      fireEvent.click(
        await screen.findByRole("menuitem", {
          name: "Stop sharing with Sales",
        }),
      );

      await waitFor(() =>
        expect(
          screen.queryByRole("region", { name: "Shared with" }),
        ).toBeNull(),
      );
      await saysEveryoneHasIt();
      expect(screen.queryByText(/No longer has this workflow/)).toBeNull();
      expect(screen.getByRole("alert").textContent).toBe(
        "We couldn't change who has this. Only Acme's owner and admins can.",
      );
      expect(acme.stops).toEqual(["grant-sales"]);
    });

    it("says so when it can't tell whether a team has it beside that", async () => {
      acme.listing = { failsWith: 500 };
      openBox();

      expect(
        await screen.findByText("We couldn't load who has this."),
      ).toBeDefined();
      expect(screen.queryByText(/^Everyone at Acme/)).toBeNull();
    });
  });

  it("says that only its owner can, for a person's own workflow", async () => {
    acme.listing = { failsWith: 403 };
    acme.versions = { failsWith: 404 };
    openBox({ ...WORKFLOW, owner_type: "USER" } as LibraryAgent);

    expect(
      await screen.findByText(
        "Only this workflow's owner, or an organization owner or admin, can share it.",
      ),
    ).toBeDefined();
    offersNoSharing();
  });

  it("says who can in general when the workflow's team isn't one they see", async () => {
    acme.listing = { failsWith: 403 };
    acme.versions = [
      version(1, day(11, 2), { is_active: true, team_id: "legal" }),
    ];
    openBox();

    expect(
      await screen.findByText(
        "Only an admin of the team this workflow belongs to, or an organization owner or admin in that team, can share it.",
      ),
    ).toBeDefined();
    offersNoSharing();
  });

  const FROM_MARKETPLACE = {
    ...WORKFLOW,
    owner_type: "USER",
    can_access_graph: false,
    store_listing_version_id: "listing-version-1",
  } as LibraryAgent;

  it.each([
    [
      "the person's own",
      FROM_MARKETPLACE,
      "It's your own copy of a Marketplace workflow, so it can't be shared. To give one of your teams its own copy, duplicate it. A duplicate doesn't get updates from the Marketplace.",
    ],
    [
      "one a team keeps",
      { ...FROM_MARKETPLACE, owner_type: "TEAM" } as LibraryAgent,
      "It's Platform's copy of a Marketplace workflow, so it can't be shared. To give another of your teams its own copy, duplicate it. A duplicate doesn't get updates from the Marketplace.",
    ],
    [
      "one kept by a team they don't see",
      {
        ...FROM_MARKETPLACE,
        owner_type: "TEAM",
        team_id: "legal",
      } as LibraryAgent,
      "It's a team's copy of a Marketplace workflow, so it can't be shared. To give another of your teams its own copy, duplicate it. A duplicate doesn't get updates from the Marketplace.",
    ],
  ])("says it came from the Marketplace: %s", async (_whose, agent, words) => {
    acme.listing = { failsWith: 404 };
    acme.versions = { failsWith: 404 };
    openBox(agent);

    expect(await screen.findByText(words)).toBeDefined();
    expect(screen.getByText("From the Marketplace")).toBeDefined();
    offersNoSharing();
  });

  it("opens the card's dialog to duplicate one from the Marketplace, in place of the box", async () => {
    acme.listing = { failsWith: 404 };
    acme.versions = { failsWith: 404 };
    const teams = [GENERAL, DESIGN].map(({ id, name, is_default }) => ({
      id,
      name,
      slug: id,
      isDefault: is_default,
      joinPolicy: "OPEN",
      orgId: "org-1",
    }));
    useOrgTeamStore.setState({ teams });
    const sentTo: (string | null)[] = [];
    let answer = 500;
    server.use(
      http.post("*/api/library/agents/library-1/fork", ({ request }) => {
        sentTo.push(request.headers.get("X-Team-Id"));
        return HttpResponse.json(
          {
            ...FROM_MARKETPLACE,
            owner_type: "TEAM",
            organization_id: "org-1",
            team_id: GENERAL.id,
          },
          { status: answer },
        );
      }),
    );
    openBox(FROM_MARKETPLACE);

    fireEvent.click(
      await screen.findByRole("button", { name: "Duplicate workflow" }),
    );
    const duplicate = await screen.findByRole("button", {
      name: "Duplicate to General",
    });
    expect(screen.getAllByRole("dialog")).toHaveLength(1);
    expect(screen.queryByText("From the Marketplace")).toBeNull();
    expect(sentTo).toEqual([]);

    fireEvent.click(duplicate);
    expect(
      await screen.findByText("Failed to duplicate workflow"),
    ).toBeDefined();
    expect(screen.getAllByRole("dialog")).toHaveLength(1);

    answer = 200;
    fireEvent.click(
      await screen.findByRole("button", { name: "Duplicate to General" }),
    );
    expect(await screen.findByText("Duplicated to General")).toBeDefined();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(sentTo).toEqual([GENERAL.id, GENERAL.id]);
  });

  // A link opens a workflow of any organization of theirs, whichever is open.
  it.each([
    [
      "the person's own",
      FROM_MARKETPLACE,
      "It's your own copy of a Marketplace workflow, so it can't be shared.",
    ],
    [
      "one a team keeps",
      { ...FROM_MARKETPLACE, owner_type: "TEAM", team_id: "elsewhere" },
      "It's a team's copy of a Marketplace workflow, so it can't be shared.",
    ],
  ])(
    "offers no copy of one in an organization that isn't open: %s",
    async (_whose, agent, words) => {
      acme.listing = { failsWith: 404 };
      acme.versions = { failsWith: 404 };
      openBox({ ...agent, organization_id: "org-2" } as LibraryAgent);

      expect(await screen.findByText(words)).toBeDefined();
      expect(
        screen.queryByRole("button", { name: "Duplicate workflow" }),
      ).toBeNull();
    },
  );

  it("takes one without an organization for one of the open organization", async () => {
    acme.listing = { failsWith: 404 };
    acme.versions = { failsWith: 404 };
    openBox({ ...FROM_MARKETPLACE, organization_id: null } as LibraryAgent);

    expect(await screen.findByText(/duplicate it/)).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Duplicate workflow" }),
    ).toBeDefined();
  });

  it("offers no copy in the person's own organization, which has no teams", async () => {
    acme.listing = { failsWith: 404 };
    acme.versions = { failsWith: 404 };
    useOrgTeamStore.setState(({ orgs }) => ({
      orgs: orgs.map((org) => ({ ...org, isPersonal: true })),
    }));
    openBox(FROM_MARKETPLACE);

    expect(
      await screen.findByText(
        "It's your own copy of a Marketplace workflow, so it can't be shared.",
      ),
    ).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Duplicate workflow" }),
    ).toBeNull();
  });

  it("duplicates nothing once the plan has ended, and says why", async () => {
    acme.listing = { failsWith: 404 };
    acme.versions = { failsWith: 404 };
    server.use(
      getGetV2GetOrganizationPlanMockHandler({
        org_id: "org-1",
        state: "ended",
        tier: "BUSINESS",
        ends_at: new Date("2026-12-21T00:00:00Z"),
        full_access_until: new Date("2026-12-21T00:00:00Z"),
        seats: null,
        seats_in_use: null,
        owner_name: "Nicholas",
        can_renew: false,
      }),
    );
    openBox(FROM_MARKETPLACE);

    const off = await screen.findByTestId("read-only-reason");
    const button = within(off).getByRole<HTMLButtonElement>("button", {
      name: "Duplicate workflow",
    });
    expect(button.disabled).toBe(true);
    await userEvent.hover(off);
    expect((await screen.findByRole("tooltip")).textContent).toContain(
      "Read-only until Acme's plan is renewed",
    );
  });

  it("knows one from the Marketplace by its listing too, as its own page has it", async () => {
    acme.listing = { failsWith: 404 };
    acme.versions = { failsWith: 404 };
    openBox({
      ...FROM_MARKETPLACE,
      store_listing_version_id: null,
      marketplace_listing: { id: "listing-1" },
    } as LibraryAgent);

    expect(await screen.findByText("From the Marketplace")).toBeDefined();
  });

  it.each([
    ["their own", WORKFLOW],
    [
      "a team's, which isn't theirs to change",
      { ...WORKFLOW, can_access_graph: false } as LibraryAgent,
    ],
  ])(
    "doesn't call one deleted meanwhile a Marketplace one: %s",
    async (_whose, agent) => {
      acme.listing = { failsWith: 404 };
      acme.versions = { failsWith: 404 };
      openBox(agent);

      expect(
        await screen.findByText(
          "This workflow can't be shared. It may have been deleted or taken off the Marketplace.",
        ),
      ).toBeDefined();
      expect(screen.queryByText("From the Marketplace")).toBeNull();
      offersNoSharing();
    },
  );
});
