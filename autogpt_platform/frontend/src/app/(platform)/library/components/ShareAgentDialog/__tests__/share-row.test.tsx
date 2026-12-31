import { QueryClient } from "@tanstack/react-query";
import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  addATeam,
  day,
  grant,
  NOW,
  openBox,
  openTerms,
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

const WIDE = window.innerWidth;
let acme: ShareServer;
/** Lets go of the requests a test holds back. */
let letGo = () => {};

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  seedPerson();
  acme = new ShareServer();
  acme.grants = [grant("sales")];
  acme.listen();
});

afterEach(() => {
  letGo();
  window.innerWidth = WIDE;
  vi.useRealTimers();
  vi.unstubAllEnvs();
});

const SALES_AS_SHARED = {
  principal_type: "TEAM",
  principal_id: "sales",
  capability: "VIEW",
  follow_latest: false,
  graph_version: 2,
};

/** Opens a team's menu, or its drawer on a phone, and takes one line of it. */
async function choose(name: RegExp, teamName = "Sales") {
  await openTerms(teamName);
  const role =
    window.innerWidth < 1024
      ? /^(Stop|Send)/.test(name.source.replace("^", ""))
        ? "button"
        : "radio"
      : /^(Stop|Send)/.test(name.source.replace("^", ""))
        ? "menuitem"
        : "menuitemradio";
  fireEvent.click(await screen.findByRole(role, { name }));
}

const noRetries = () =>
  new QueryClient({ defaultOptions: { queries: { retry: false } } });

const salesSays = (words: string) =>
  waitFor(async () =>
    expect((await rowOf("Sales")).textContent).toContain(words),
  );

describe.each([
  ["the menu", 1280],
  ["the drawer on a phone", 390],
])("%s", (_where, width) => {
  beforeEach(() => {
    window.innerWidth = width;
  });

  it("changes the level and keeps the team on the version it has", async () => {
    openBox();
    await choose(/^Can run/);

    await salesSays("Can run");
    expect(acme.shares).toEqual([
      { ...SALES_AS_SHARED, capability: "EXECUTE" },
    ]);
    await salesSays("as it was on Dec 11");
  });

  it("changes the level of a team that gets every change, and nothing else", async () => {
    acme.grants = [grant("sales", { follow_latest: true })];
    openBox();
    await choose(/^Can run/);

    await salesSays("Can run");
    expect(acme.shares).toEqual([
      {
        ...SALES_AS_SHARED,
        capability: "EXECUTE",
        follow_latest: true,
        graph_version: null,
      },
    ]);
  });

  it("gives every change, and says the next choice keeps it as it is today", async () => {
    openBox();
    await choose(/^Sales gets every change/);
    await salesSays("gets every change");
    expect(acme.shares).toEqual([
      { ...SALES_AS_SHARED, follow_latest: true, graph_version: null },
    ]);

    await choose(/^Sales keeps it as it is today/);
    await salesSays("as it is today");
    expect(acme.shares[1]).toEqual({ ...SALES_AS_SHARED, graph_version: null });
  });

  it("sends the changes and takes them back", async () => {
    openBox();
    await choose(/^Send them the changes since Dec 11/);

    expect(
      await screen.findByText("Sales now has it as it is today."),
    ).toBeDefined();
    expect(acme.shares).toEqual([{ ...SALES_AS_SHARED, graph_version: null }]);
    await salesSays("4 members · as it is today");

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await salesSays("4 members · as it was on Dec 11");
    expect(acme.shares[1]).toEqual(SALES_AS_SHARED);
    expect(screen.queryByText("Sales now has it as it is today.")).toBeNull();
  });

  it("stops, keeps the greyed row, and shares again on the same terms", async () => {
    acme.grants = [
      grant("sales", { capability: "EXECUTE" }),
      grant("design", { created_at: day(12, 12) }),
    ];
    openBox();
    await choose(/^Stop sharing with Sales/);

    await salesSays("No longer has this workflow");
    expect(
      screen
        .getByRole("group", { name: "Sales" })
        .getAttribute("aria-disabled"),
    ).toBe("true");
    expect(acme.stops).toEqual(["grant-sales"]);
    await waitFor(() =>
      expect(document.activeElement?.getAttribute("aria-label")).toBe(
        "Undo. Share with Sales again",
      ),
    );
    expect((await addATeam()).textContent).not.toContain("Sales");

    fireEvent.click(
      within(await rowOf("Sales")).getByRole("button", { name: /^Undo/ }),
    );
    await salesSays("Can run");
    expect(acme.shares).toEqual([
      { ...SALES_AS_SHARED, capability: "EXECUTE" },
    ]);
    // A new share to the server; the row reads as it did before.
    await salesSays("as it was on Dec 11");
    const names = within(await sharedWith())
      .getAllByRole("listitem")
      .map((row) => row.textContent?.slice(1, 7));
    expect(names).toEqual(["Platfo", "Sales4", "Design"]);
  });

  it("asks nothing of the server for the choice it already has", async () => {
    openBox();
    await choose(/^Can view/);
    await choose(/^Sales keeps it as it was on Dec 11/);

    await sharedWith();
    expect(acme.shares).toEqual([]);
  });
});

describe("what the menu offers", () => {
  it("offers no changes to send to a team that has them", async () => {
    acme.grants = [grant("sales", { agent_graph_version: 3 })];
    openBox();
    await openTerms("Sales");

    expect(
      await screen.findByRole("menuitemradio", {
        name: "Sales keeps it as it is today",
        checked: true,
      }),
    ).toBeDefined();
    expect(screen.queryByRole("menuitem", { name: /^Send them/ })).toBeNull();
  });

  it("still lists and stops a share that opens nothing any more", async () => {
    acme.grants = [grant("sales", { follow_latest: true })];
    acme.versions = [version(3, day(12, 20)), version(2, day(12, 1))];
    openBox();
    await salesSays("gets every change");

    await choose(/^Stop sharing with Sales/);
    await salesSays("No longer has this workflow");
    expect(acme.stops).toEqual(["grant-sales"]);
  });

  it("leaves out what it keeps when the workflow's history isn't known", async () => {
    acme.versions = { failsWith: 404 };
    openBox();
    await openTerms("Sales");

    expect(
      await screen.findByRole("menuitem", { name: "Stop sharing with Sales" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("menuitemradio", { name: /^Sales (keeps|gets)/ }),
    ).toBeNull();
    fireEvent.click(screen.getByRole("menuitemradio", { name: "Can run" }));
    await waitFor(() => expect(acme.shares).toHaveLength(1));
    expect(acme.shares[0]).toMatchObject({ graph_version: 2 });
  });

  it("names no day for a version too old for the workflow's history", async () => {
    acme.versions = [version(60, day(12, 20), { is_active: true })];
    openBox();
    await openTerms("Sales");

    expect(
      await screen.findByRole("menuitemradio", {
        name: "Sales keeps it as it was earlier",
        checked: true,
      }),
    ).toBeDefined();
    expect(
      screen.getByRole("menuitem", { name: "Send them the changes" }),
    ).toBeDefined();
  });

  it("only moves with the arrow keys on a phone, where a choice acts at once", async () => {
    window.innerWidth = 390;
    openBox();
    await openTerms("Sales");
    const picked = await screen.findByRole("radio", { name: /^Can view/ });
    const other = screen.getByRole("radio", { name: /^Can run/ });

    picked.focus();
    fireEvent.keyDown(picked, { key: "ArrowUp" });
    expect(document.activeElement).toBe(other);
    expect(acme.shares).toEqual([]);

    fireEvent.click(other);
    await waitFor(() => expect(acme.shares).toHaveLength(1));
  });

  it("doesn't name a private team the person can't see", async () => {
    acme.grants = [grant("legal")];
    openBox();
    await openTerms("A private team");

    expect(
      await screen.findByRole("menuitem", {
        name: "Stop sharing with this team",
      }),
    ).toBeDefined();
    expect(
      screen.getByRole("menuitemradio", {
        name: "This team keeps it as it was on Dec 11",
      }),
    ).toBeDefined();
  });

  it("says on a phone since when the team has it", async () => {
    window.innerWidth = 390;
    openBox();
    await openTerms("Sales");

    expect(
      await screen.findByRole("heading", { name: "What Sales gets" }),
    ).toBeDefined();
    expect(screen.getByText("4 members · shared on Dec 11")).toBeDefined();
    expect(screen.getByText("Look inside. No running.")).toBeDefined();
  });
});

describe("when it doesn't work", () => {
  it.each([
    ["a new level", /^Can run/, "Can view"],
    ["every change", /^Sales gets every change/, "as it was on Dec 11"],
    ["the changes", /^Send them the changes/, "as it was on Dec 11"],
  ])(
    "says so and shows what the team still has: %s",
    async (_what, line, still) => {
      acme.share = { failsWith: 500 };
      openBox();
      await choose(line);

      await salesSays("We couldn't change it. Try again.");
      await salesSays(still);
      expect(screen.queryByText("Sales now has it as it is today.")).toBeNull();
    },
  );

  it("shows a change that worked while its answer got lost, not a failure", async () => {
    acme.share = "lost";
    openBox();
    await choose(/^Can run/);

    await salesSays("Can run");
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  });

  it("offers Undo for changes that were sent while the answer got lost", async () => {
    acme.share = "lost";
    openBox();
    await choose(/^Send them the changes/);

    expect(
      await screen.findByText("Sales now has it as it is today."),
    ).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();

    acme.share = null;
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await salesSays("as it was on Dec 11");
    expect(acme.shares[1]).toEqual(SALES_AS_SHARED);
  });

  it.each([
    ["is gone when they were, and only the answer got lost", "lost" as const],
    ["stays when they weren't", { failsWith: 500 }],
  ])("the notice of sent changes, taken back, %s", async (_what, answer) => {
    openBox();
    await choose(/^Send them the changes/);
    await screen.findByText("Sales now has it as it is today.");

    acme.share = answer;
    const undo = screen.getByRole("button", { name: "Undo" });
    await waitFor(() => expect(undo).toHaveProperty("disabled", false));
    fireEvent.click(undo);

    if (answer === "lost") {
      await salesSays("as it was on Dec 11");
      expect(screen.queryByText(/^Sales now has it/)).toBeNull();
      expect(screen.queryByRole("alert")).toBeNull();
      return;
    }
    await salesSays("We couldn't change it. Try again.");
    expect(
      await screen.findByText("Sales now has it as it is today."),
    ).toBeDefined();
    expect(await screen.findByRole("button", { name: "Undo" })).toBeDefined();
  });

  it("never says access is gone when neither the stop nor the list worked", async () => {
    const queryClient = noRetries();
    acme.stop = { failsWith: 500 };
    openBox(WORKFLOW, queryClient);
    const trigger = await openTerms("Sales");
    acme.listing = { failsWith: 500 };
    fireEvent.click(
      await screen.findByRole("menuitem", { name: "Stop sharing with Sales" }),
    );

    await salesSays("We couldn't stop sharing. Try again.");
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    await salesSays("We couldn't stop sharing. Try again.");
    await salesSays("as it was on Dec 11");
    expect(trigger).toHaveProperty("disabled", false);
    expect(screen.queryByText(/No longer has this workflow/)).toBeNull();
  });

  it("keeps the place and day of a team it stopped, shared again and couldn't stop", async () => {
    const queryClient = noRetries();
    acme.grants = [
      grant("sales"),
      grant("design", { created_at: day(12, 12) }),
    ];
    openBox(WORKFLOW, queryClient);
    await choose(/^Stop sharing with Sales/);
    await salesSays("No longer has this workflow");
    fireEvent.click(
      within(await rowOf("Sales")).getByRole("button", { name: /^Undo/ }),
    );
    await salesSays("as it was on Dec 11");
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));

    acme.stop = { failsWith: 500 };
    await choose(/^Stop sharing with Sales/);
    await salesSays("We couldn't stop sharing. Try again.");
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    await salesSays("as it was on Dec 11");
    const design = await rowOf("Design");
    expect(
      (await rowOf("Sales")).compareDocumentPosition(design) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("keeps the Undo of a second try that starts before the first is cleared up", async () => {
    const queryClient = noRetries();
    openBox(WORKFLOW, queryClient);
    const trigger = await openTerms("Sales");
    let answerList = () => {};
    acme.holdListing = new Promise((resolve) => (answerList = resolve));
    acme.share = { failsWith: 500 };
    fireEvent.click(
      await screen.findByRole("menuitem", { name: /^Send them/ }),
    );
    await salesSays("We couldn't change it. Try again.");

    acme.share = null;
    acme.hold = new Promise((resolve) => (letGo = resolve));
    await waitFor(() => expect(trigger).toHaveProperty("disabled", false));
    await choose(/^Send them the changes/);
    await waitFor(() => expect(acme.shares).toHaveLength(2));
    answerList();
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));

    letGo();
    expect(
      await screen.findByText("Sales now has it as it is today."),
    ).toBeDefined();
    expect(await screen.findByRole("button", { name: "Undo" })).toBeDefined();
  });

  it("offers no Undo for changes it couldn't send, once somebody else does", async () => {
    const queryClient = noRetries();
    acme.share = { failsWith: 500 };
    openBox(WORKFLOW, queryClient);
    await choose(/^Send them the changes/);
    await salesSays("We couldn't change it. Try again.");
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));

    acme.grants = [grant("sales", { agent_graph_version: 3 })];
    await act(() => queryClient.invalidateQueries());

    await salesSays("as it is today");
    expect(screen.queryByText(/^Sales now has it/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Undo" })).toBeNull();
  });

  it("offers no Undo when somebody else stops what this person couldn't", async () => {
    const queryClient = noRetries();
    acme.grants = [grant("sales"), grant("design")];
    acme.stop = { failsWith: 500 };
    openBox(WORKFLOW, queryClient);
    await choose(/^Stop sharing with Sales/);
    await salesSays("We couldn't stop sharing. Try again.");
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));

    acme.grants = [grant("design")];
    await act(() => queryClient.invalidateQueries());

    await waitFor(async () => expect(await rowOf("Sales")).toBeUndefined());
    expect(await rowOf("Design")).toBeDefined();
  });

  it("says it couldn't stop, and the team keeps its row", async () => {
    acme.stop = { failsWith: 500 };
    openBox();
    await choose(/^Stop sharing with Sales/);

    await salesSays("We couldn't stop sharing. Try again.");
    await salesSays("as it was on Dec 11");
  });

  it("greys the row when it stopped and only the answer got lost", async () => {
    acme.stop = "lost";
    openBox();
    await choose(/^Stop sharing with Sales/);

    await salesSays("No longer has this workflow");
    expect(screen.queryByText(/couldn't stop/)).toBeNull();
  });

  it("says it couldn't share again, and the row stays greyed", async () => {
    openBox();
    await choose(/^Stop sharing with Sales/);
    await salesSays("No longer has this workflow");

    acme.share = { failsWith: 500 };
    fireEvent.click(
      within(await rowOf("Sales")).getByRole("button", { name: /^Undo/ }),
    );
    await salesSays("We couldn't share it. Try again.");
    await salesSays("No longer has this workflow");
  });
});

describe("while a team's access is being changed", () => {
  it("shares with no other team, so nothing can overtake the change", async () => {
    acme.hold = new Promise((resolve) => (letGo = resolve));
    openBox();
    fireEvent.click(
      within(await addATeam()).getByRole("button", { name: /^Add Design/ }),
    );
    const share = await screen.findByRole("button", {
      name: "Share with Design",
    });
    await choose(/^Can run/);
    await waitFor(() => expect(acme.shares).toHaveLength(1));

    fireEvent.click(share);
    expect(share).toHaveProperty("disabled", true);
    expect(
      within(await rowOf("Sales"))
        .getAllByRole("button")
        .every((button) => (button as HTMLButtonElement).disabled),
    ).toBe(true);

    letGo();
    await salesSays("Can run");
    await waitFor(() => expect(share).toHaveProperty("disabled", false));
    expect(acme.shares).toEqual([
      { ...SALES_AS_SHARED, capability: "EXECUTE" },
    ]);

    fireEvent.click(share);
    await waitFor(async () => expect(await rowOf("Design")).toBeDefined());
    expect(acme.shares).toHaveLength(2);
  });
});

describe("someone who may stop a share but not make one", () => {
  beforeEach(() => {
    acme.versions = { failsWith: 404 };
    acme.standing = {
      may_share: false,
      cannot_share_reason: "join_team",
      team_to_join: { id: "platform", name: "Platform", can_join: true },
    };
  });

  it("gets no menu, and no Undo the server would refuse", async () => {
    openBox();
    await salesSays("4 members · can view");
    expect(
      screen.queryByRole("button", {
        name: /^Can (run|view)\. What Sales gets$/,
      }),
    ).toBeNull();

    fireEvent.click(
      screen.getByRole("button", { name: "Stop sharing with Sales" }),
    );
    await salesSays(
      "No longer has this workflow · A team admin of Platform can share it again.",
    );
    expect(screen.queryByRole("button", { name: /^Undo/ })).toBeNull();
    expect(acme.shares).toEqual([]);
  });

  it("reads that nobody can share it again once its team was deleted", async () => {
    acme.standing = { may_share: false, cannot_share_reason: "team_deleted" };
    openBox();
    fireEvent.click(
      await screen.findByRole("button", { name: "Stop sharing with Sales" }),
    );

    await salesSays("No longer has this workflow · It can't be shared again.");
    expect(screen.queryByRole("button", { name: /^Undo/ })).toBeNull();
  });
});
