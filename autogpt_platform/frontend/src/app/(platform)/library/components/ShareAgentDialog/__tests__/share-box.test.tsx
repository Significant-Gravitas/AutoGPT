import { server } from "@/mocks/mock-server";
import { QueryClient } from "@tanstack/react-query";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import type { ReactNode } from "react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ShareAgentDialog } from "../ShareAgentDialog";
import {
  day,
  DESIGN,
  FINANCE,
  GENERAL,
  grant,
  NOW,
  openBox,
  PLATFORM,
  SALES,
  seedPerson,
  ShareServer,
  team,
  version,
  WORKFLOW,
} from "./share-place";

// happy-dom can't render Radix Dialog portals: an open dialog's body renders
// inline, a closed one shows nothing.
function MockDialog({
  children,
  controlled,
  title,
}: {
  children: ReactNode;
  controlled?: { isOpen: boolean };
  title?: ReactNode;
}) {
  if (controlled && !controlled.isOpen) return null;
  return (
    <div role="dialog">
      <h2>{title}</h2>
      {children}
    </div>
  );
}
function MockDialogPart({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
MockDialog.Content = MockDialogPart;
MockDialog.Footer = MockDialogPart;
vi.mock("@/components/molecules/Dialog/Dialog", () => ({ Dialog: MockDialog }));

const CONNECTIONS =
  "They run it with their own connections, their team's or Acme's. Never yours.";

let acme: ShareServer;

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  seedPerson();
  acme = new ShareServer();
  acme.listen();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

const sharedWith = () => screen.findByRole("region", { name: "Shared with" });
const addATeam = () => screen.findByRole("region", { name: "Add a team" });
const regionsInBox = () =>
  within(screen.getByRole("dialog")).queryAllByRole("region");
const rows = async () =>
  within(await sharedWith())
    .getAllByRole("listitem")
    .map((row) => row.textContent ?? "");
const pillNames = async () =>
  within(await addATeam())
    .getAllByRole("button")
    .map((pill) => pill.getAttribute("aria-label") ?? pill.textContent);

async function pick(name: RegExp) {
  fireEvent.click(within(await addATeam()).getByRole("button", { name }));
  return screen.findByTestId("share-picked-team");
}

describe("the share box, first", () => {
  it("starts with whose it is and who has it, then the teams that don't", async () => {
    acme.grants = [grant("sales")];
    openBox();

    const [owner, sales] = await rows();
    expect(
      screen.getByRole("heading", { name: "Share “Release notes draft”" }),
    ).toBeDefined();
    expect(
      await screen.findByText("Platform's workflow, made by Lee Chen"),
    ).toBeDefined();
    expect(owner).toContain("Platform's workflow · 4 members");
    expect(owner).toContain("Can change it");
    expect(sales).toContain("4 members · as it was on Dec 11");
    expect(sales).toContain("Can view");
    expect(await pillNames()).toEqual([
      "Add Design, 5 members",
      "Add Finance, private, 3 members",
      "Add General, everyone, 12 members",
    ]);
    expect(
      (await sharedWith()).compareDocumentPosition(await addATeam()) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(screen.getByText(CONNECTIONS)).toBeDefined();
  });

  it("marks a private team with a padlock, on its pill and in the list", async () => {
    acme.grants = [grant("finance")];
    acme.teams = [
      GENERAL,
      PLATFORM,
      FINANCE,
      { ...SALES, join_policy: "PRIVATE" },
    ];
    openBox();

    const list = await sharedWith();
    expect(list.textContent).toContain("Private · 3 members");
    expect(
      list.querySelectorAll('[data-slot="team-private-mark"]'),
    ).toHaveLength(1);
    expect(
      (await addATeam()).querySelectorAll('[data-slot="team-private-mark"]'),
    ).toHaveLength(1);
  });

  it.each([
    ["the version it has now", { agent_graph_version: 3 }, "as it is today"],
    ["every change", { follow_latest: true }, "gets every change"],
    [
      "changes sent after it was shared",
      { agent_graph_version: 2, created_at: day(11, 5) },
      "as it was on Dec 1",
    ],
    [
      "an older version shared again after the workflow changed",
      { agent_graph_version: 2, created_at: day(12, 22) },
      "as it was on Dec 1",
    ],
  ])("says what a team keeps: %s", async (_what, kept, words) => {
    acme.grants = [grant("sales", kept)];
    openBox();

    await waitFor(async () =>
      expect((await rows())[1]).toContain(`4 members · ${words}`),
    );
  });

  describe("when the history leaves out the oldest versions", () => {
    beforeEach(() => {
      // An older version was made the current one again; it isn't listed.
      acme.versions = [version(9, day(12, 20)), version(8, day(12, 1))];
    });

    it.each([
      ["the newest one listed", 9, day(12, 21), "as it was yesterday"],
      ["one saved before that", 8, day(12, 22), "as it was on Dec 1"],
      ["one that isn't listed", 2, day(11, 5), "as it was earlier"],
      ["one saved since the list was read", 10, day(12, 22), ""],
    ])(
      "never takes %s for today's, nor names a wrong day",
      async (_which, kept, sharedAt, words) => {
        acme.grants = [
          grant("sales", { agent_graph_version: kept, created_at: sharedAt }),
        ];
        openBox();

        await waitFor(async () =>
          expect((await rows())[1]).toContain(
            `4 members${words && ` · ${words}`}Can view`,
          ),
        );
      },
    );
  });

  it.each([
    [day(12, 21), "as it was yesterday"],
    [day(12, 22), "as it was earlier today"],
  ])("names a day close by: shared %s", async (sharedAt, words) => {
    acme.versions = [
      version(3, day(12, 22, 11), { is_active: true }),
      version(2, day(12, 1)),
    ];
    acme.grants = [grant("sales", { created_at: sharedAt })];
    openBox();

    await waitFor(async () => expect((await rows())[1]).toContain(words));
  });

  it("leaves out what it can't know, and still shares, without the history", async () => {
    acme.versions = { failsWith: 404 };
    acme.grants = [grant("sales")];
    openBox();

    const [sales] = await rows();
    expect(sales).toContain("4 members");
    expect(sales).not.toContain("as it");
    expect(screen.queryByText(/'s workflow/)).toBeNull();
    expect(await pillNames()).toContain("Add Design, 5 members");
  });

  it("offers no team until it knows whose workflow it is, and tries again", async () => {
    const history = acme.versions;
    acme.versions = { failsWith: 500 };
    openBox();

    expect(
      await screen.findByText("We couldn't load who has this."),
    ).toBeDefined();
    expect(regionsInBox()).toHaveLength(0);

    acme.versions = history;
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await pillNames()).not.toContain("Add Platform, 4 members");
    expect((await rows())[0]).toContain("Platform's workflow");
  });

  it("shows a workflow that is yours alone as yours", async () => {
    acme.versions = [
      version(1, day(11, 2), {
        is_active: true,
        owner_type: "USER",
        user_id: "nicholas",
        team_id: null,
      }),
    ];
    openBox();

    expect(await screen.findByText("Your own workflow")).toBeDefined();
    const [you] = await rows();
    expect(you).toContain("your own workflow");
    expect(you).toContain("Can change it");
    expect(await pillNames()).toHaveLength(5);
  });

  it("shows a private team the person can't see without its name, square or size", async () => {
    acme.grants = [grant("legal")];
    openBox();

    const list = await sharedWith();
    const hidden = within(list).getAllByRole("listitem")[1];
    expect(hidden.textContent).toMatch(/^A private team/);
    expect(hidden.textContent).not.toMatch(/member/);
    expect(hidden.querySelector('[data-slot="team-tile"]')).toBeNull();
    expect(
      within(hidden).getByRole("button", {
        name: "Stop sharing with a private team",
      }),
    ).toBeDefined();
  });

  it("counts the teams once more than three have it", async () => {
    acme.grants = [grant("sales"), grant("design")];
    const { unmount } = openBox();
    await sharedWith();
    expect(screen.queryByText(/^\d+ teams$/)).toBeNull();
    unmount();

    acme.grants = [...acme.grants, grant("finance")];
    openBox();
    expect(await screen.findByText("4 teams")).toBeDefined();
  });

  it("offers no team once every team has it", async () => {
    acme.teams = [PLATFORM, DESIGN];
    acme.grants = [grant("design")];
    openBox();

    await sharedWith();
    expect(screen.queryByRole("region", { name: "Add a team" })).toBeNull();
  });

  it("waits with grey rows and pills, and offers nothing to press", async () => {
    let answer = () => {};
    acme.holdListing = new Promise((resolve) => (answer = resolve));
    openBox();

    try {
      const waiting = await screen.findByTestId("share-box-loading");
      expect(within(waiting).queryAllByRole("button")).toHaveLength(0);
    } finally {
      answer();
    }
    expect(await pillNames()).toHaveLength(4);
    expect(screen.queryByTestId("share-box-loading")).toBeNull();
  });

  it("offers no team when it can't load who has it, and tries again", async () => {
    acme.listing = { failsWith: 500 };
    openBox();

    expect(
      await screen.findByText("We couldn't load who has this."),
    ).toBeDefined();
    expect(regionsInBox()).toHaveLength(0);

    acme.listing = null;
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await pillNames()).toContain("Add Design, 5 members");
  });
});

describe("whose connections a run uses", () => {
  it.each([
    ["Northwind Trading Company", "the organization's"],
    ["Northwind Trading Compan", "Northwind Trading Compan's"],
  ])("names %s as %s", async (name, words) => {
    useOrgTeamStore.setState((state) => ({
      orgs: state.orgs.map((org) => ({ ...org, name })),
    }));
    openBox();

    expect(
      await screen.findByText(
        `They run it with their own connections, their team's or ${words}. Never yours.`,
      ),
    ).toBeDefined();
  });
});

describe("the share box, with many teams", () => {
  const MANY = [
    GENERAL,
    PLATFORM,
    ...["brand", "data", "events", "hiring", "legal"].map((id) => team(id)),
    team("growth", { last_used_at: day(12, 20) }),
    team("design", { member_count: 5, last_used_at: day(12, 21) }),
  ];

  it("offers the three used last and General, and finds the rest", async () => {
    acme.teams = MANY;
    openBox();

    expect(await pillNames()).toEqual([
      "Add Design, 5 members",
      "Add Growth, 4 members",
      "Add Brand, 4 members",
      "Add General, everyone, 12 members",
      "4 more teams",
    ]);

    fireEvent.click(screen.getByRole("button", { name: "4 more teams" }));
    const search = await screen.findByRole("searchbox", {
      name: "Search teams",
    });
    fireEvent.change(search, { target: { value: "zebra" } });
    expect(screen.getByText("No team matches “zebra”.")).toBeDefined();
    fireEvent.change(search, { target: { value: "HIR" } });
    fireEvent.click(screen.getByRole("button", { name: /^Hiring/ }));

    expect(
      within(await screen.findByTestId("share-picked-team")).getByText(
        "Hiring",
      ),
    ).toBeDefined();
  });

  it("offers every one of six", async () => {
    acme.teams = MANY.slice(0, 7);
    openBox();

    expect(await pillNames()).toHaveLength(6);
    expect(screen.queryByRole("button", { name: /more team/ })).toBeNull();
  });
});

describe("sharing with a team", () => {
  it("says who gets it and what they can do, and sends nothing before the button", async () => {
    openBox();
    const card = await pick(/^Add General/);

    expect(card.textContent).toContain("General");
    expect(card.textContent).toContain("Everyone at Acme · 12 members");
    expect(
      within(card).getByText(
        "They run it and look inside. They can't change it.",
      ),
    ).toBeDefined();
    expect(
      within(card).getByRole("radio", {
        name: /^General keeps it as it is today/,
        checked: true,
      }),
    ).toBeDefined();
    expect(screen.getByText(CONNECTIONS)).toBeDefined();
    expect(await sharedWith()).toBeDefined();
    expect(acme.shares).toEqual([]);

    fireEvent.click(within(card).getByRole("button", { name: "Change team" }));
    expect(await pillNames()).toHaveLength(4);
    expect(acme.shares).toEqual([]);
  });

  it("shares it as it is today, to run, unless told otherwise", async () => {
    openBox();
    const card = await pick(/^Add Design/);
    fireEvent.click(
      within(card).getByRole("button", { name: "Share with Design" }),
    );

    expect(
      await screen.findByText("Design can run it now. Nobody has been told."),
    ).toBeDefined();
    expect(acme.shares).toEqual([
      {
        principal_type: "TEAM",
        principal_id: "design",
        capability: "EXECUTE",
        follow_latest: false,
        graph_version: null,
      },
    ]);
    expect((await rows())[1]).toContain("5 members · as it is today");
    expect(await pillNames()).not.toContain("Add Design, 5 members");
  });

  it("moves between keeping it and every change with the arrow keys", async () => {
    openBox();
    const card = await pick(/^Add Design/);
    const choice = (name: RegExp) => within(card).getByRole("radio", { name });
    const keeps = /^Design keeps it as it is today/;
    const gets = /^Design gets every change/;
    expect(choice(keeps).tabIndex).toBe(0);
    expect(choice(gets).tabIndex).toBe(-1);

    choice(keeps).focus();
    for (const [key, name] of [
      ["ArrowDown", gets],
      ["ArrowDown", keeps],
      ["ArrowUp", gets],
      ["ArrowLeft", keeps],
      ["ArrowRight", gets],
    ] as const) {
      fireEvent.keyDown(document.activeElement as Element, { key });
      expect(document.activeElement).toBe(choice(name));
      expect(choice(name).getAttribute("aria-checked")).toBe("true");
      expect(choice(name).tabIndex).toBe(0);
    }
    expect(acme.shares).toEqual([]);

    fireEvent.click(
      within(card).getByRole("button", { name: "Share with Design" }),
    );
    await waitFor(() => expect(acme.shares).toHaveLength(1));
    expect(acme.shares[0]).toMatchObject({ follow_latest: true });
  });

  it("shares to view, with every change, when that is chosen", async () => {
    openBox();
    const card = await pick(/^Add Design/);
    const view = within(card).getByRole("tab", { name: "Can view" });
    fireEvent.mouseDown(view, { button: 0 });
    fireEvent.click(view);
    expect(
      within(card).getByText(
        "They look inside. They can't run it or change it.",
      ),
    ).toBeDefined();
    fireEvent.click(
      within(card).getByRole("radio", { name: /^Design gets every change/ }),
    );
    fireEvent.click(
      within(card).getByRole("button", { name: "Share with Design" }),
    );

    expect(
      await screen.findByText("Design can view it now. Nobody has been told."),
    ).toBeDefined();
    expect(acme.shares[0]).toMatchObject({
      capability: "VIEW",
      follow_latest: true,
    });
    expect((await rows())[1]).toContain("5 members · gets every change");
  });

  it("never offers or sends the sharer's own connections", async () => {
    openBox();
    const card = await pick(/^Add Design/);
    fireEvent.click(
      within(card).getByRole("button", { name: "Share with Design" }),
    );

    await waitFor(() => expect(acme.shares).toHaveLength(1));
    expect(acme.shares[0]).not.toHaveProperty("credential_mode");
  });

  it("copies a link that opens it in the team that got it", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
    openBox();
    const card = await pick(/^Add Design/);
    fireEvent.click(
      within(card).getByRole("button", { name: "Share with Design" }),
    );
    fireEvent.click(
      await screen.findByRole("button", { name: "Copy a link for them" }),
    );

    expect(
      await screen.findByRole("button", { name: "Link copied" }),
    ).toBeDefined();
    const url = new URL(writeText.mock.calls[0][0]);
    expect(url.pathname).toBe("/build");
    expect(Object.fromEntries(url.searchParams)).toEqual({
      flowID: "graph-1",
      flowVersion: "3",
      organizationId: "org-1",
      teamId: "design",
    });
  });

  it("undoes a share by stopping it", async () => {
    openBox();
    const card = await pick(/^Add Design/);
    fireEvent.click(
      within(card).getByRole("button", { name: "Share with Design" }),
    );
    fireEvent.click(await screen.findByRole("button", { name: "Undo" }));

    await waitFor(() => expect(acme.stops).toEqual(["grant-design"]));
    await waitFor(async () =>
      expect(await pillNames()).toContain("Add Design, 5 members"),
    );
    expect(await rows()).toHaveLength(1);
    expect(screen.queryByText(/Nobody has been told/)).toBeNull();
  });

  it("lets nothing else be pressed while it shares", async () => {
    acme.grants = [grant("sales")];
    let letGo = () => {};
    acme.hold = new Promise((resolve) => (letGo = resolve));
    openBox();
    const card = await pick(/^Add Design/);
    try {
      fireEvent.click(
        within(card).getByRole("button", { name: "Share with Design" }),
      );
      await waitFor(() => expect(acme.shares).toHaveLength(1));
      expect(card.hasAttribute("disabled")).toBe(true);
      expect(
        within(card).getByRole("radio", {
          name: /^Design keeps it as it is today/,
          checked: true,
        }),
      ).toBeDefined();
      expect(
        screen
          .getByRole("button", { name: "Stop sharing with Sales" })
          .hasAttribute("disabled"),
      ).toBe(true);
      expect(screen.queryByText(/Nobody has been told/)).toBeNull();
    } finally {
      letGo();
    }
    expect(await screen.findByText(/Nobody has been told/)).toBeDefined();
    expect(acme.shares).toHaveLength(1);
  });

  it("shortens the button for a long name, which the card spells out", async () => {
    const name = "Customer Success and Onboarding, Europe";
    acme.teams = [PLATFORM, { ...DESIGN, name }];
    openBox();
    const card = await pick(/^Add Customer/);

    expect(within(card).getByText(name)).toBeDefined();
    expect(
      within(card).getByRole("button", { name: "Share with this team" }),
    ).toBeDefined();
  });
});

describe("when sharing fails", () => {
  const FAILED = "We couldn't share it. Try again.";

  async function shareWithDesign() {
    const card = await pick(/^Add Design/);
    fireEvent.click(
      within(card).getByRole("button", { name: "Share with Design" }),
    );
  }

  it("says so, keeps what was chosen, and shares on the next try", async () => {
    acme.share = { failsWith: 500 };
    openBox();
    await shareWithDesign();

    expect(await screen.findByText(FAILED)).toBeDefined();
    expect(screen.queryByText(/Nobody has been told/)).toBeNull();
    expect(await rows()).toHaveLength(1);

    acme.share = null;
    fireEvent.click(screen.getByRole("button", { name: "Share with Design" }));
    expect(await screen.findByText(/Nobody has been told/)).toBeDefined();
    expect(screen.queryByText(FAILED)).toBeNull();
  });

  it("still says so when the team is gone, and no longer offers it", async () => {
    openBox();
    const card = await pick(/^Add Design/);
    acme.share = { failsWith: 404 };
    acme.teams = [GENERAL, PLATFORM, SALES];
    fireEvent.click(
      within(card).getByRole("button", { name: "Share with Design" }),
    );

    await waitFor(async () =>
      expect(await pillNames()).toEqual([
        "Add Sales, 4 members",
        "Add General, everyone, 12 members",
      ]),
    );
    expect(screen.getByText(FAILED)).toBeDefined();
  });

  it("shows what is true when only the answer got lost", async () => {
    acme.share = "lost";
    openBox();
    await shareWithDesign();

    await waitFor(async () => expect(await rows()).toHaveLength(2));
    expect((await rows())[1]).toContain("Design");
    expect(screen.queryByText(FAILED)).toBeNull();
    expect(screen.queryByText(/Nobody has been told/)).toBeNull();
  });

  it("shows the team to join when that is why it was refused", async () => {
    openBox();
    const card = await pick(/^Add Design/);
    acme.share = { failsWith: 403 };
    acme.standing = {
      may_share: false,
      cannot_share_reason: "join_team",
      team_to_join: { id: "platform", name: "Platform", can_join: true },
    };
    fireEvent.click(
      within(card).getByRole("button", { name: "Share with Design" }),
    );

    expect(
      await screen.findByText("Join Platform to share its workflows"),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Add a team" })).toBeNull();
  });
});

async function openPillsShare() {
  const card = await pick(/^Add Design/);
  return within(card).getByRole("button", { name: "Share with Design" });
}

describe("stopping", () => {
  it("stops one team's access and offers the team again", async () => {
    acme.grants = [grant("sales"), grant("design")];
    openBox();
    fireEvent.click(
      await screen.findByRole("button", { name: "Stop sharing with Sales" }),
    );

    await waitFor(async () => expect(await rows()).toHaveLength(2));
    expect(acme.stops).toEqual(["grant-sales"]);
    expect(await pillNames()).toContain("Add Sales, 4 members");
  });

  it("says on the team's row when it couldn't, and keeps the row", async () => {
    acme.grants = [grant("sales")];
    acme.stop = { failsWith: 500 };
    openBox();
    fireEvent.click(
      await screen.findByRole("button", { name: "Stop sharing with Sales" }),
    );

    expect(
      await screen.findByText("We couldn't stop sharing. Try again."),
    ).toBeDefined();
    expect(await rows()).toHaveLength(2);

    fireEvent.click(await openPillsShare());
    expect(await screen.findByText(/Nobody has been told/)).toBeDefined();
    expect(screen.queryByText(/couldn't stop sharing/)).toBeNull();
  });

  it("shows it stopped when only the answer got lost", async () => {
    acme.grants = [grant("sales")];
    acme.stop = "lost";
    openBox();
    fireEvent.click(
      await screen.findByRole("button", { name: "Stop sharing with Sales" }),
    );

    await waitFor(async () => expect(await rows()).toHaveLength(1));
    expect(screen.queryByText(/couldn't stop sharing/)).toBeNull();
  });
});

describe("who may not share", () => {
  it.each([
    ["TEAM", /Only an admin of the team this workflow belongs to/],
    ["ORG", /Only an organization owner or admin can share/],
    ["USER", /Only this workflow's owner/],
  ])(
    "offers a person the server refuses nothing to press: %s",
    async (owner, words) => {
      acme.listing = { failsWith: 403 };
      openBox({ ...WORKFLOW, owner_type: owner } as typeof WORKFLOW);

      expect(await screen.findByText(words)).toBeDefined();
      expect(regionsInBox()).toHaveLength(0);
      expect(
        within(screen.getByRole("dialog")).queryAllByRole("button"),
      ).toHaveLength(0);
    },
  );

  it.each([
    ["while the box stays open", false],
    ["on opening the box again", true],
  ])(
    "doesn't show who has it when a refresh after the refusal only fails, %s",
    async (_when, opensAgain) => {
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });
      acme.grants = [grant("sales")];
      const view = openBox(WORKFLOW, queryClient);
      await rows();

      acme.listing = { failsWith: 403 };
      await act(() => queryClient.invalidateQueries());
      await screen.findByText(/Only an admin of the team/);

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
      expect(regionsInBox()).toHaveLength(0);
    },
  );

  it("lets an owner or admin outside the team stop a share, not make one", async () => {
    acme.versions = { failsWith: 404 };
    acme.grants = [grant("sales")];
    acme.standing = {
      may_share: false,
      cannot_share_reason: "join_team",
      team_to_join: { id: "platform", name: "Platform", can_join: true },
    };
    openBox();

    expect(
      await screen.findByRole("button", { name: "Join Platform" }),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Add a team" })).toBeNull();
    expect((await rows())[0]).toContain("Platform's workflow");
    fireEvent.click(
      screen.getByRole("button", { name: "Stop sharing with Sales" }),
    );
    await waitFor(() => expect(acme.stops).toEqual(["grant-sales"]));
  });

  it("joins the team from the box, and then offers teams", async () => {
    let answer = 400;
    server.use(
      http.post("*/workspaces/platform/join", () => {
        if (answer === 200) acme.standing = {};
        return HttpResponse.json(PLATFORM, { status: answer });
      }),
    );
    acme.teams = [GENERAL, { ...PLATFORM, is_member: false }, DESIGN];
    acme.standing = {
      may_share: false,
      cannot_share_reason: "join_team",
      team_to_join: { id: "platform", name: "Platform", can_join: true },
    };
    openBox();

    fireEvent.click(
      await screen.findByRole("button", { name: "Join Platform" }),
    );
    expect(await screen.findByText("Couldn't join team")).toBeDefined();
    expect(screen.queryByRole("region", { name: "Add a team" })).toBeNull();

    answer = 200;
    acme.teams = [GENERAL, PLATFORM, DESIGN];
    fireEvent.click(screen.getByRole("button", { name: "Join Platform" }));
    expect(await pillNames()).toContain("Add Design, 5 members");
    expect(screen.queryByRole("button", { name: "Join Platform" })).toBeNull();
    await waitFor(() =>
      expect(useOrgTeamStore.getState().teams.map(({ id }) => id)).toContain(
        "platform",
      ),
    );
  });

  it("says a private team's admin needs to add them, with no way to join", async () => {
    acme.standing = {
      may_share: false,
      cannot_share_reason: "join_team",
      team_to_join: { id: "platform", name: "Platform", can_join: false },
    };
    openBox();

    expect(
      await screen.findByText(
        /^Platform is private, so one of its team admins needs to add you\./,
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Join/ })).toBeNull();
  });

  it("offers no team when the workflow's team was deleted", async () => {
    acme.versions = { failsWith: 404 };
    acme.grants = [grant("sales")];
    acme.standing = { may_share: false, cannot_share_reason: "team_deleted" };
    openBox();

    expect(
      await screen.findByText(
        "This workflow's team was deleted, so it can't be shared. You can still stop sharing with the teams above.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Add a team" })).toBeNull();
    expect(
      screen.getByRole("button", { name: "Stop sharing with Sales" }),
    ).toBeDefined();
  });
});

describe("with organizations off", () => {
  it("closes, shows nothing and asks the server nothing", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
    const setIsOpen = vi.fn();
    render(<ShareAgentDialog agent={WORKFLOW} isOpen setIsOpen={setIsOpen} />);

    expect(screen.queryByRole("dialog")).toBeNull();
    expect(setIsOpen).toHaveBeenCalledWith(false);
    expect(acme.requests).toEqual([]);
  });

  it("shows nothing without an organization", () => {
    useOrgTeamStore.setState({ activeOrgID: null });
    openBox();
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});
