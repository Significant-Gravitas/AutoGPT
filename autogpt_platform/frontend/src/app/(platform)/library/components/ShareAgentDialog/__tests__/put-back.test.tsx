import { useOrgTeamStore } from "@/services/org-team/store";
import { Toaster } from "@/components/molecules/Toast/toaster";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { closePutBack, sayPutBack } from "../components/ShareBox/sayPutBack";
import {
  day,
  grant,
  NOW,
  openBox,
  openTerms,
  rowOf,
  seedPerson,
  sharedWith,
  ShareServer,
  team,
  version,
} from "./share-place";

vi.mock("@/components/molecules/Dialog/Dialog", async () => ({
  Dialog: (await import("./mock-dialog")).MockDialog,
}));

const WIDE = window.innerWidth;
let acme: ShareServer;

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  seedPerson();
  acme = new ShareServer();
  acme.active = 5;
  // Sales has version 3, saved on Dec 11.
  acme.grants = [grant("sales", { agent_graph_version: 3 })];
  acme.versions = [
    version(5, day(12, 20), { is_active: true }),
    version(4, day(12, 18), { created_by_user_id: "nicholas" }),
    version(3, day(12, 11), { created_by_user_id: "mo" }),
    version(2, day(12, 3), { created_by_user_id: "mo" }),
    version(1, day(11, 14), { created_by_user_id: null }),
  ];
  acme.listen();
});

afterEach(() => {
  window.innerWidth = WIDE;
  vi.useRealTimers();
  vi.unstubAllEnvs();
});

const SALES_AS_SHARED = {
  principal_type: "TEAM",
  principal_id: "sales",
  capability: "VIEW",
  follow_latest: false,
  graph_version: 3,
};

const isPhone = () => window.innerWidth < 1024;
const findInTerms = (name: string | RegExp) =>
  screen.findByRole(isPhone() ? "button" : "menuitem", { name });

async function openDays(teamName = "Sales", inside = teamName) {
  await openTerms(teamName);
  fireEvent.click(await findInTerms(`Put ${inside} back to an earlier day…`));
  return screen.findByRole("radiogroup", { name: `Put ${inside} back to` });
}

const rowsOf = (list: HTMLElement) =>
  within(list)
    .getAllByRole("radio")
    .map((row) => row.textContent);

const pick = (name: RegExp) =>
  fireEvent.click(screen.getByRole("radio", { name }));

const salesSays = (words: string) =>
  waitFor(async () =>
    expect((await rowOf("Sales")).textContent).toContain(words),
  );

const manySaves = (count: number, oldest = 1) =>
  Array.from({ length: count }, (_, i) => {
    const number = oldest + count - 1 - i;
    return version(number, new Date(2026, 11, 20 - i, 9).toISOString(), {
      is_active: i === 0,
    });
  });

describe.each([
  ["on a computer", 1280],
  ["on a phone", 390],
])("putting a team back %s", (_where, width) => {
  beforeEach(() => {
    window.innerWidth = width;
  });

  it("lists the days with who saved them, puts the team on one, and undoes it", async () => {
    openBox();
    const list = await openDays();

    // The keyboard is on what the team has now, and stays there as the menu
    // goes.
    const now = within(list).getByRole("radio", { checked: true });
    await waitFor(() => expect(document.activeElement).toBe(now));
    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
    await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
    expect(document.activeElement).toBe(now);
    expect(now.textContent).toContain("Dec 11");
    expect(rowsOf(list)).toEqual([
      "TodayAs it is now",
      "Dec 18Saved by Nicholas",
      "Dec 11What Sales has now",
      "Dec 3Saved by Mo",
      "Nov 14",
    ]);
    expect(
      screen.getByText("Sales then has the workflow as it was that day."),
    ).toBeDefined();
    expect(screen.queryByText(/stops getting every change/)).toBeNull();
    expect(screen.queryByText(/is older than the days/)).toBeNull();
    expect(acme.shares).toEqual([]);

    pick(/^Dec 3/);
    await salesSays("4 members · as it was on Dec 3");
    expect(acme.shares).toEqual([{ ...SALES_AS_SHARED, graph_version: 2 }]);
    expect(
      await screen.findByText("Sales now has it as it was on Dec 3."),
    ).toBeDefined();
    expect(screen.queryByRole("radiogroup", { name: /back to/ })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await salesSays("as it was on Dec 11");
    expect(acme.shares[1]).toEqual(SALES_AS_SHARED);
    await waitFor(() =>
      expect(screen.queryByText(/^Sales now has it/)).toBeNull(),
    );
  });

  it("stops every change for a team that had it, and gives it back on Undo", async () => {
    acme.grants = [
      grant("sales", { capability: "EXECUTE", follow_latest: true }),
    ];
    openBox();
    const list = await openDays();

    expect(
      screen.getByText(
        "Sales stops getting every change, or the next save would move it on again.",
      ),
    ).toBeDefined();
    expect(rowsOf(list)[0]).toBe("TodayWhat Sales has now");

    pick(/^Dec 18/);
    await salesSays("as it was on Dec 18");
    expect(acme.shares).toEqual([
      { ...SALES_AS_SHARED, capability: "EXECUTE", graph_version: 4 },
    ]);

    fireEvent.click(await screen.findByRole("button", { name: "Undo" }));
    await salesSays("gets every change");
    expect(acme.shares[1]).toEqual({
      ...SALES_AS_SHARED,
      capability: "EXECUTE",
      follow_latest: true,
      graph_version: null,
    });
  });

  it("gives a team the workflow as it is today", async () => {
    openBox();
    await openDays();
    pick(/^Today/);

    expect(
      await screen.findByText("Sales now has it as it is today."),
    ).toBeDefined();
    expect(acme.shares).toEqual([{ ...SALES_AS_SHARED, graph_version: null }]);
  });

  it("changes nothing for what the team has already", async () => {
    acme.grants = [grant("sales", { follow_latest: true })];
    openBox();
    await openDays();
    pick(/^Today/);

    await waitFor(() =>
      expect(screen.queryByRole("radiogroup", { name: /back to/ })).toBeNull(),
    );
    expect(acme.shares).toEqual([]);
    await salesSays("gets every change");
  });

  it("shows five more days at a time, and goes back to the choices", async () => {
    acme.versions = manySaves(12);
    openBox();
    const list = await openDays();
    expect(rowsOf(list)).toHaveLength(5);

    fireEvent.click(screen.getByRole("button", { name: "Show earlier days" }));
    expect(rowsOf(list)).toHaveLength(10);
    await waitFor(() =>
      expect(document.activeElement).toBe(
        within(list).getAllByRole("radio")[5],
      ),
    );
    fireEvent.click(screen.getByRole("button", { name: "Show earlier days" }));
    // Every save it had: nothing takes the link's place.
    expect(rowsOf(list)).toHaveLength(12);
    expect(
      screen.queryByRole("button", { name: "Show earlier days" }),
    ).toBeNull();
    expect(screen.queryByText(/Older days/)).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    const back = await findInTerms("Put Sales back to an earlier day…");
    if (isPhone()) expect(document.activeElement).toBe(back);
    expect(screen.queryByRole("radiogroup", { name: /back to/ })).toBeNull();
    expect(acme.shares).toEqual([]);
  });

  it("says so where the workflow has older days than the list", async () => {
    acme.versions = manySaves(50, 11);
    openBox();
    await openDays();
    for (let press = 0; press < 9; press += 1)
      fireEvent.click(
        screen.getByRole("button", { name: "Show earlier days" }),
      );

    expect(
      screen.getByText("Older days aren't kept in this list."),
    ).toBeDefined();
  });

  it("says why no day is marked for a team on an older one than the list has", async () => {
    acme.versions = manySaves(50, 11);
    openBox();
    const list = await openDays();

    expect(
      screen.getByText(
        "What Sales has now is older than the days in this list.",
      ),
    ).toBeDefined();
    expect(within(list).queryByRole("radio", { checked: true })).toBeNull();
  });

  it("leaves the row out when there is no earlier day to go to", async () => {
    acme.versions = [
      version(5, day(12, 20), { is_active: true }),
      version(3, day(12, 10)),
    ];
    openBox();
    await openTerms("Sales");

    await findInTerms("Stop sharing with Sales");
    expect(screen.queryByText(/back to an earlier day/)).toBeNull();
  });

  it("calls a team the person can't see, or with a long name, this team", async () => {
    acme.teams = [
      ...acme.teams,
      team("success", { name: "Customer Success and Onboarding" }),
    ];
    acme.grants = [
      grant("legal", { agent_graph_version: 3 }),
      grant("success", { agent_graph_version: 3 }),
    ];
    openBox();
    await openDays("A private team", "this team");
    expect(
      screen.getByText("This team then has the workflow as it was that day."),
    ).toBeDefined();
    pick(/^Dec 3/);
    expect(
      await screen.findByText("This team now has it as it was on Dec 3."),
    ).toBeDefined();

    await openDays("Customer Success", "this team");
  });
});

describe("the message after putting a team back", () => {
  async function putSalesBack() {
    openBox();
    await openDays();
    pick(/^Dec 3/);
  }

  it("goes once something else is changed, which its Undo would take back", async () => {
    await putSalesBack();
    await screen.findByText("Sales now has it as it was on Dec 3.");
    await openTerms("Sales");
    fireEvent.click(
      await screen.findByRole("menuitemradio", { name: "Can run" }),
    );

    await salesSays("Can run");
    await waitFor(() =>
      expect(screen.queryByText(/^Sales now has it/)).toBeNull(),
    );
  });

  it("stays when the answer comes before the last one has closed", async () => {
    render(<Toaster />);
    const say = (words: string) =>
      sayPutBack({ teamName: "Sales", words, onUndo: vi.fn() });
    act(() => say("as it was on Dec 3"));
    await screen.findByText("Sales now has it as it was on Dec 3.");
    // Sonner closes one in two steps, a frame apart. The answer comes between.
    await act(async () => {
      closePutBack();
      await new Promise((resolve) => requestAnimationFrame(resolve));
      say("as it was on Nov 14");
    });

    await waitFor(() => expect(screen.queryByText(/Dec 3/)).toBeNull());
    await act(() => new Promise((resolve) => setTimeout(resolve, 300)));
    expect(
      screen.getByText("Sales now has it as it was on Nov 14."),
    ).toBeDefined();
    act(() => closePutBack());
  });

  it("goes with the box", async () => {
    await putSalesBack();
    await screen.findByText("Sales now has it as it was on Dec 3.");
    act(() => useOrgTeamStore.setState({ activeOrgID: null }));

    await waitFor(() =>
      expect(screen.queryByText(/^Sales now has it/)).toBeNull(),
    );
  });

  it("gives way to the row's own words when it couldn't be changed", async () => {
    acme.share = { failsWith: 500 };
    await putSalesBack();

    await salesSays("We couldn't change it. Try again.");
    await salesSays("as it was on Dec 11");
    expect(screen.queryByText(/now has it/)).toBeNull();
  });

  it("doesn't take somebody else's change for its own when Today fails", async () => {
    openBox();
    await openDays();
    // Another manager puts the team on version 4 before this one is refused.
    acme.share = { failsWith: 500 };
    acme.grants = [grant("sales", { agent_graph_version: 4 })];
    pick(/^Today/);

    await salesSays("as it was on Dec 18");
    expect(screen.queryByText(/now has it/)).toBeNull();
  });

  it("offers Undo for Today too when only the answer got lost", async () => {
    acme.share = "lost";
    openBox();
    await openDays();
    pick(/^Today/);

    expect(
      await screen.findByText("Sales now has it as it is today."),
    ).toBeDefined();
    expect(acme.shares).toEqual([{ ...SALES_AS_SHARED, graph_version: null }]);
  });

  it("says nothing once the box was closed before the answer", async () => {
    let answer = () => {};
    acme.hold = new Promise((resolve) => (answer = resolve));
    await putSalesBack();
    await waitFor(() => expect(acme.shares).toHaveLength(1));
    act(() => useOrgTeamStore.setState({ activeOrgID: null }));
    render(<Toaster />);
    answer();

    await waitFor(() => expect(acme.grants[0].agent_graph_version).toBe(2));
    await act(() => new Promise((resolve) => setTimeout(resolve, 100)));
    expect(screen.queryByText(/now has it/)).toBeNull();
  });

  it.each([1280, 390])(
    "leaves the keyboard on the team's button once it is done, at %i",
    async (width) => {
      window.innerWidth = width;
      let answer = () => {};
      acme.hold = new Promise((resolve) => (answer = resolve));
      await putSalesBack();
      const button = async () =>
        within(await rowOf("Sales")).getByRole("button", { name: /^Can view/ });
      await waitFor(async () =>
        expect((await button()).hasAttribute("disabled")).toBe(true),
      );
      act(() => (document.activeElement as HTMLElement | null)?.blur());

      answer();
      await waitFor(async () =>
        expect(document.activeElement).toBe(await button()),
      );
    },
  );

  it("doesn't open the days again when a narrow window widens", async () => {
    window.innerWidth = 1280;
    openBox();
    await openDays();
    for (const width of [390, 1280])
      act(() => {
        window.innerWidth = width;
        window.dispatchEvent(new Event("resize"));
      });

    await sharedWith();
    expect(screen.queryByRole("radiogroup", { name: /back to/ })).toBeNull();
  });

  it("still offers Undo when it worked and only the answer got lost", async () => {
    acme.share = "lost";
    await putSalesBack();

    expect(
      await screen.findByText("Sales now has it as it was on Dec 3."),
    ).toBeDefined();
    expect((await rowOf("Sales")).textContent).not.toContain("We couldn't");
    expect(acme.shares).toEqual([{ ...SALES_AS_SHARED, graph_version: 2 }]);

    acme.share = null;
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await salesSays("as it was on Dec 11");
    expect(acme.shares[1]).toEqual(SALES_AS_SHARED);
  });
});
