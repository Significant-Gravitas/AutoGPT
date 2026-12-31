import { server } from "@/mocks/mock-server";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import {
  accounts,
  customers,
  findDialog,
  findRow,
  listed,
  openRecord,
  ORGANIZATION,
  press,
  SETUP,
  SETUPS,
  waiting,
} from "./setups";

const COBALT = listed("Cobalt Press", {
  tier: "PRO",
  seats: 6,
  seats_in_use: 6,
  ends_at: "2026-12-13T00:00:00Z",
  state: "ended",
});
const JUNIPER = listed("Juniper Travel", {
  tier: "MAX",
  seats: 8,
  seats_in_use: 7,
  ends_at: "2027-01-01T00:00:00Z",
  state: "ending",
});
const ACME = listed("Acme");
const WHITFIELD = listed("Whitfield", {
  tier: "ENTERPRISE",
  seats: 200,
  seats_in_use: 142,
  ends_at: null,
});
const OAKLINE = listed("Oakline", {
  ends_at: "2026-11-01T00:00:00Z",
  state: "canceled",
});
const GRACE = listed("Pinecrest", {
  ends_at: "2026-12-21T00:00:00Z",
  full_access_until: "2027-01-08T00:00:00Z",
  state: "grace",
});
const ALL = [WHITFIELD, ACME, JUNIPER, COBALT, OAKLINE, GRACE];
const SALTMARSH = {
  ...SETUP,
  id: "setup-salt",
  organization_name: "Saltmarsh",
  email: "paula@saltmarsh.test",
  ends_at: "2027-03-01T00:00:00Z",
};
const OSPREY = {
  ...SETUP,
  id: "setup-osprey",
  organization_name: "Osprey",
  email: "joan@osprey.test",
  state: "name_taken",
};

function rowNames() {
  return screen
    .queryAllByRole("button", { name: /^Open / })
    .map((button) => button.getAttribute("aria-label")?.replace("Open ", ""));
}

function openTab(name: string) {
  fireEvent.mouseDown(screen.getByRole("tab", { name }), { button: 0 });
}

function search(value: string) {
  fireEvent.change(screen.getByRole("searchbox", { name: "Find a company" }), {
    target: { value },
  });
}

beforeEach(() => {
  window.history.replaceState(null, "", "/admin/organizations");
  vi.useFakeTimers({
    now: new Date("2026-12-23T15:00:00Z"),
    toFake: ["Date"],
  });
});

afterEach(() => {
  vi.useRealTimers();
});

describe("Every customer in the list", () => {
  it("puts what is stuck first, then everybody by their last day, with the counts of each tab", async () => {
    waiting(() => [SALTMARSH, OSPREY]);
    customers(() => ALL);
    render(<TeamCustomers />);
    await findRow("Acme");

    // The setups, the customers and the counts each come on their own.
    await waitFor(() => expect(rowNames()).toHaveLength(8));
    expect(rowNames()).toEqual([
      "Osprey",
      "Oakline",
      "Cobalt Press",
      "Pinecrest",
      "Juniper Travel",
      "Saltmarsh",
      "Acme",
      "Whitfield",
    ]);
    await screen.findByRole("tab", { name: "All 8" });
    expect(
      screen.getAllByRole("tab").map(({ textContent }) => textContent),
    ).toEqual([
      "All 8",
      "Needs you 1",
      "Waiting 1",
      "Ending soon 1",
      "Ended 3",
      "No plan",
    ]);
  });

  it.each([
    ["Active", "Business, 14 of 15 seats", "Jun 30, 2027", false, ACME],
    ["Active", "Enterprise, 142 of 200 seats", "No last day", false, WHITFIELD],
    [
      "Active, ends in 8 days",
      "Max, 7 of 8 seats",
      "Dec 31, 2026",
      true,
      JUNIPER,
    ],
    [
      "Active, ends tomorrow",
      "Max, 7 of 8 seats",
      "Dec 24, 2026",
      true,
      { ...JUNIPER, ends_at: "2026-12-25T00:00:00Z" },
    ],
    [
      "Active, ends today",
      "Max, 7 of 8 seats",
      "Dec 23, 2026",
      true,
      { ...JUNIPER, ends_at: "2026-12-24T00:00:00Z" },
    ],
    [
      // The server lists it as ending from tomorrow on.
      "Active",
      "Max, 7 of 8 seats",
      "Jan 22, 2027",
      true,
      { ...JUNIPER, ends_at: "2027-01-23T00:00:00Z", state: "active" },
    ],
    ["Ended, read-only", "Pro, 6 of 6 seats", "Dec 12, 2026", true, COBALT],
    [
      "Ended, works until Jan 7",
      "Business, 14 of 15 seats",
      "Dec 20, 2026",
      true,
      GRACE,
    ],
    ["Canceled", "Business, 14 of 15 seats", "Oct 31, 2026", false, OAKLINE],
  ])(
    "shows one as '%s', with %s and %s",
    async (state, plan, lastDay, canRenew, customer) => {
      waiting(() => []);
      customers(() => [customer]);
      render(<TeamCustomers />);
      const row = await findRow(customer.name);

      expect(row.getAllByText(state)).not.toHaveLength(0);
      // In its column, and in the line that a phone has for it.
      expect(row.getAllByText(plan)).toHaveLength(2);
      expect(row.getAllByText(lastDay)).toHaveLength(2);
      expect(row.getByText(customer.owner_email)).toBeDefined();
      expect(
        row.queryAllByRole("button", { name: `Renew ${customer.name}` }),
      ).toHaveLength(canRenew ? 1 : 0);
    },
  );

  it("holds those that end soon and those that ended in tabs of their own", async () => {
    waiting(() => [SALTMARSH]);
    const asked = customers(() => ALL);
    render(<TeamCustomers />);
    await findRow("Acme");

    openTab("Ending soon 1");
    await waitFor(() => expect(rowNames()).toEqual(["Juniper Travel"]));
    expect(
      screen.getByText(
        "Renew adds one year to the last day. You see now beside after before it is saved.",
      ),
    ).toBeDefined();
    openTab("Ended 3");
    await waitFor(() =>
      expect(rowNames()).toEqual(["Pinecrest", "Cobalt Press", "Oakline"]),
    );
    expect(asked.at(-1)).toMatchObject({
      states: ["ended", "grace", "canceled"],
      latest_first: true,
    });
  });

  it("says when no plan ends soon and none has ended", async () => {
    waiting(() => []);
    customers(() => [ACME]);
    render(<TeamCustomers />);
    await findRow("Acme");
    openTab("Ending soon 0");
    expect(
      await screen.findByText("No plan ends in the next 30 days."),
    ).toBeDefined();
    openTab("Ended 0");
    expect(await screen.findByText("No plan has ended.")).toBeDefined();
  });

  it("asks the server for what is typed, once, and keeps the tabs' counts", async () => {
    waiting(() => [SALTMARSH]);
    const asked = customers(() => ALL);
    render(<TeamCustomers />);
    await findRow("Acme");
    const before = asked.length;

    search("j");
    search("juni");
    // The setups wait with the customers for what is typed to settle.
    expect(rowNames()).toContain("Saltmarsh");
    await waitFor(() => expect(rowNames()).toEqual(["Juniper Travel"]));
    expect(asked.slice(before)).toEqual([
      { name_or_email: "juni", page: 1, page_size: 25 },
    ]);
    expect(screen.getByRole("tab", { name: "All 7" })).toBeDefined();
    search("Acne");
    expect(await screen.findByText("No company matches that.")).toBeDefined();
    // Nothing of a search goes into the page's own address.
    expect(window.location.search).toBe("");
  });

  it("finds an address's organizations that the list has under another owner or without a plan", async () => {
    const org = (name: string, plan: object | null) => ({
      ...ORGANIZATION,
      org_id: `org-${name}`,
      name,
      owner_email: "boss@elsewhere.test",
      plan: plan as null,
    });
    waiting(() => []);
    customers(() => ALL);
    accounts({
      email: "mia@acme.test",
      organizations: [
        org("Bare", null),
        org("Hers", {
          tier: "PRO",
          seats: 4,
          status: "active",
          ends_at: "2027-01-10T00:00:00Z",
          in_effect: true,
          note: null,
        }),
        { ...org("Own", null), owner_email: "Mia@acme.test" },
        // In its days of grace, which the server counts as in effect.
        org("Late", {
          tier: "PRO",
          seats: 4,
          status: "active",
          ends_at: "2026-12-21T00:00:00Z",
          in_effect: true,
          note: null,
        }),
      ],
    });
    window.history.replaceState(
      null,
      "",
      "/admin/organizations?account=user-1",
    );
    render(<TeamCustomers />);

    const bare = await findRow("Bare");
    expect(bare.getAllByText("No plan")).not.toHaveLength(0);
    expect(bare.queryByText("No last day")).toBeNull();
    expect(
      (await findRow("Hers")).getAllByText("Active, ends in 17 days"),
    ).not.toHaveLength(0);
    expect(
      (await findRow("Late")).getAllByText("Ended, still works"),
    ).not.toHaveLength(0);
    expect(rowNames()).toHaveLength(4);
    // Why a row is there that the search doesn't explain.
    expect(bare.getByText("mia@acme.test is a member")).toBeDefined();
    expect((await findRow("Own")).queryByText(/is a member/)).toBeNull();
    expect(window.location.search).toBe("");
    expect(
      screen.getByRole("searchbox", { name: "Find a company" }),
    ).toHaveProperty("value", "mia@acme.test");
  });

  it("finds nobody by an address that no account can have", async () => {
    waiting(() => []);
    customers(() => ALL);
    server.use(
      http.post(`${SETUPS}/check-address`, () =>
        HttpResponse.json({ detail: "No" }, { status: 422 }),
      ),
    );
    render(<TeamCustomers />);
    await findRow("Acme");
    search("j;@acme.test");

    expect(
      await screen.findByText("No account signs in with j;@acme.test."),
    ).toBeDefined();
    expect(screen.queryByText(/^Couldn't load/)).toBeNull();
  });

  it("looks an address up once it is whole, not at each pause before", async () => {
    waiting(() => []);
    customers(() => ALL);
    const checked = accounts();
    render(<TeamCustomers />);
    await findRow("Acme");
    // No real time from here on: a slow machine can't make a pause longer.
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date"] });
    for (const typed of ["mia@", "mia@acme.t", "mia@acme.te"]) {
      search(typed);
      // Longer than the list waits, and shorter than a whole address does.
      await act(() => vi.advanceTimersByTimeAsync(500));
    }
    search("mia@acme.test");

    const nobody = "No account signs in with mia@acme.test.";
    while (!screen.queryByText(nobody)) {
      await act(async () => {
        await new Promise((resolve) => setImmediate(resolve));
        await vi.advanceTimersByTimeAsync(10);
      });
    }
    expect(checked).toEqual(["mia@acme.test"]);
  });

  it.each([
    [
      409,
      {
        detail: "More than one account signs in with this address.",
        code: "several_accounts",
      },
      "More than one account signs in with this address.",
    ],
    [
      422,
      {
        detail: [
          {
            type: "character_in_address",
            loc: ["body", "email"],
            msg: "Value error, email has a character that isn't a plain letter.",
          },
        ],
      },
      "Email has a character that isn't a plain letter.",
    ],
  ])(
    "gives the server's own reason when it doesn't look an address up (%i)",
    async (status, body, why) => {
      waiting(() => []);
      customers(() => ALL);
      server.use(
        http.post(`${SETUPS}/check-address`, () =>
          HttpResponse.json(body, { status }),
        ),
      );
      render(<TeamCustomers />);
      await findRow("Acme");
      search("mia@acme.test");

      expect(await screen.findByText(why)).toBeDefined();
      expect(screen.queryByText("Couldn't load the customers.")).toBeNull();
      expect(screen.queryByText("No company matches that.")).toBeNull();
      // Asking again would get the same answer.
      expect(screen.queryByRole("button", { name: "Retry" })).toBeNull();
    },
  );

  it.each([
    ["typed", ["juni"], "juni", ["Juniper Travel"]],
    ["cleared", ["juni", ""], "", [...ALL].map(({ name }) => name)],
  ])(
    "keeps what staff %s while the account of a link was loading",
    async (_, typed, value, names) => {
      let answer = () => {};
      const isHeld = new Promise<void>((resolve) => {
        answer = resolve;
      });
      waiting(() => []);
      customers(() => ALL);
      accounts({ email: "mia@acme.test" });
      let isAsked = false;
      let isAnswered = false;
      server.use(
        http.get("*/api/auth/admin/get-user", async () => {
          isAsked = true;
          await isHeld;
          isAnswered = true;
          return HttpResponse.json({
            id: "user-1",
            email: "mia@acme.test",
            name: "",
            emailVerified: true,
            createdAt: "2025-03-04T10:00:00Z",
          });
        }),
      );
      window.history.replaceState(
        null,
        "",
        "/admin/organizations?account=user-1",
      );
      render(<TeamCustomers />);
      try {
        await waitFor(() => expect(isAsked).toBe(true));
        typed.forEach(search);
      } finally {
        answer();
      }

      await waitFor(() => expect(isAnswered).toBe(true));
      await waitFor(() =>
        expect(rowNames().toSorted()).toEqual(names.toSorted()),
      );
      // Nor once a later request has its answer too.
      openTab("Ending soon 1");
      await screen.findByText(/^Renew adds one year/);
      expect(
        screen.getByRole("searchbox", { name: "Find a company" }),
      ).toHaveProperty("value", value);
    },
  );

  it("searches for the address of an older link, and asks for no account by it", async () => {
    waiting(() => []);
    customers(() => ALL);
    const checked = accounts();
    window.history.replaceState(
      null,
      "",
      "/admin/organizations?account=owner%40acme.test",
    );
    render(<TeamCustomers />);

    await waitFor(() => expect(checked).toEqual(["owner@acme.test"]));
    expect(rowNames()).toEqual(["Acme"]);
    expect(window.location.search).toBe("");
    expect(
      screen.getByRole("searchbox", { name: "Find a company" }),
    ).toHaveProperty("value", "owner@acme.test");
  });

  it("isn't loading once an address is cleared", async () => {
    waiting(() => []);
    customers(() => ALL);
    accounts();
    render(<TeamCustomers />);
    await findRow("Acme");
    search("mia@acme.test");
    await screen.findByText("No account signs in with mia@acme.test.");
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date"] });
    search("");
    // The list's own wait, and not the one for an address.
    await act(() => vi.advanceTimersByTimeAsync(310));

    expect(rowNames()).toHaveLength(6);
    expect(document.querySelector('[data-slot="skeleton"]')).toBeNull();
  });

  it("shows 25 at a time, and never a setup before customers that come first", async () => {
    const many = Array.from({ length: 60 }, (_, index) =>
      listed(`Company ${index}`, {
        ends_at: new Date(Date.UTC(2027, 1, index + 1)).toISOString(),
      }),
    );
    // Between the 40th and the 41st of them.
    const late = { ...SALTMARSH, ends_at: "2027-03-12T12:00:00Z" };
    waiting(() => [late]);
    customers(() => many);
    render(<TeamCustomers />);
    await findRow("Company 0");
    expect(rowNames()).toHaveLength(25);
    expect(rowNames()).not.toContain("Saltmarsh");

    fireEvent.click(screen.getByRole("button", { name: "Show 25 more" }));
    // The next customers are still to come.
    expect(rowNames()).not.toContain("Saltmarsh");
    await waitFor(() => expect(rowNames()).toHaveLength(50));
    expect(rowNames()[40]).toBe("Saltmarsh");
    fireEvent.click(screen.getByRole("button", { name: "Show 11 more" }));
    await waitFor(() => expect(rowNames()).toHaveLength(61));
    expect(screen.queryByRole("button", { name: /^Show/ })).toBeNull();
  });

  it("says when a customer may be missing, as another was renewed while they loaded", async () => {
    let all = Array.from({ length: 26 }, (_, index) =>
      listed(`Company ${index}`, {
        ends_at: new Date(Date.UTC(2027, 1, index + 1)).toISOString(),
      }),
    );
    waiting(() => []);
    customers(() => all);
    render(<TeamCustomers />);
    await findRow("Company 0");
    expect(rowNames()).toHaveLength(25);
    // Now after all others, so the 26th is on the page that is loaded already.
    all = [{ ...all[0], ends_at: "2028-02-01T00:00:00Z" }, ...all.slice(1)];
    fireEvent.click(await screen.findByRole("button", { name: "Show 1 more" }));

    const sentence =
      "The list changed while it loaded, so a customer may be missing.";
    const failed = (await screen.findByText(sentence)).closest("li");
    expect(rowNames()).not.toContain("Company 25");
    fireEvent.click(within(failed as HTMLElement).getByRole("button"));
    await findRow("Company 25");
    expect(rowNames()).toHaveLength(26);
    await waitFor(() => expect(screen.queryByText(sentence)).toBeNull());
  });

  it("counts an account's organizations once, loaded or not", async () => {
    const theirs = Array.from({ length: 30 }, (_, index) =>
      listed(`Branch ${index}`, {
        owner_email: "mia@acme.test",
        ends_at: new Date(Date.UTC(2027, 1, index + 1)).toISOString(),
      }),
    );
    waiting(() => []);
    customers(() => theirs);
    accounts({
      email: "mia@acme.test",
      organizations: theirs.map(({ org_id, name, ends_at }) => ({
        ...ORGANIZATION,
        org_id,
        name,
        owner_email: "mia@acme.test",
        plan: {
          tier: "BUSINESS",
          seats: 15,
          status: "active",
          ends_at,
          in_effect: true,
          note: null,
        },
      })),
    });
    render(<TeamCustomers />);
    await findRow("Branch 0");
    search("mia@acme.test");

    fireEvent.click(await screen.findByRole("button", { name: "Show 5 more" }));
    await waitFor(() => expect(rowNames()).toHaveLength(30));
    expect(screen.queryByRole("button", { name: /^Show/ })).toBeNull();
  });

  it("says when only the counts couldn't be loaded, and loads them again", async () => {
    let isDown = true;
    waiting(() => []);
    customers(() => [ACME]);
    server.use(
      http.post("*/api/admin/org-plans/search", async ({ request }) => {
        const ask = (await request.clone().json()) as { page_size: number };
        return isDown && ask.page_size === 1
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : undefined;
      }),
    );
    render(<TeamCustomers />);
    const sentence = "Couldn't load how many customers there are.";
    expect(await screen.findByText(sentence)).toBeDefined();
    await findRow("Acme");
    isDown = false;
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(await screen.findByRole("tab", { name: "All 1" })).toBeDefined();
    expect(screen.queryByText(sentence)).toBeNull();
  });

  it("keeps the customers' failure out of the tabs that have none", async () => {
    waiting(() => []);
    server.use(
      http.post("*/api/admin/org-plans/search", () =>
        HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    render(<TeamCustomers />);
    const failure = "Couldn't load the customers.";
    await screen.findByText(failure);
    openTab("Waiting 0");

    expect(await screen.findByText("Nobody is waiting.")).toBeDefined();
    expect(screen.queryByText(failure)).toBeNull();
  });

  it("keeps the setups when the customers can't be loaded, and loads them again", async () => {
    let isDown = true;
    waiting(() => [SALTMARSH]);
    customers(() => [ACME]);
    server.use(
      http.post("*/api/admin/org-plans/search", () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : undefined,
      ),
    );
    render(<TeamCustomers />);
    expect(
      await screen.findByText("Couldn't load the customers."),
    ).toBeDefined();
    expect(rowNames()).toEqual(["Saltmarsh"]);
    // It isn't known how many there are.
    expect(screen.getByRole("tab", { name: "All" })).toBeDefined();
    isDown = false;
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    await findRow("Acme");
    expect(await screen.findByRole("tab", { name: "All 2" })).toBeDefined();
  });

  it("renews from the row, and shows the new last day there", async () => {
    let customer = JUNIPER;
    const plan = () => ({
      tier: "MAX",
      seats: 8,
      status: "active",
      in_effect: true,
      ends_at: customer.ends_at,
      note: "Paid by card",
      updated_at: "2026-01-01T00:00:00Z",
    });
    const org = () => ({
      ...ORGANIZATION,
      org_id: customer.org_id,
      name: customer.name,
      plan: plan(),
    });
    waiting(() => []);
    customers(() => [customer]);
    const sent: unknown[] = [];
    server.use(
      http.get("*/api/admin/org-plans/orgs/:id", () =>
        HttpResponse.json(org()),
      ),
      http.put("*/api/admin/org-plans/orgs/:id", async ({ request }) => {
        sent.push(await request.json());
        customer = {
          ...JUNIPER,
          ends_at: "2028-01-01T00:00:00Z",
          state: "active",
        };
        return HttpResponse.json(org());
      }),
    );
    render(<TeamCustomers />);
    const row = await findRow("Juniper Travel");
    fireEvent.click(row.getByRole("button", { name: "Renew Juniper Travel" }));
    const dialog = await findDialog("Renew Juniper Travel for a year?");
    expect(sent).toEqual([]);
    press(dialog, "Renew to Dec 31, 2027");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({ note: "Paid by card", status: "active" });
    await waitFor(() =>
      expect(screen.getAllByText("Dec 31, 2027").length).toBeGreaterThan(1),
    );
  });

  it("opens a customer's record from their row", async () => {
    waiting(() => []);
    customers(() => [ACME]);
    server.use(
      http.get("*/api/admin/org-plans/orgs/:id", () =>
        HttpResponse.json({ ...ORGANIZATION, org_id: "org-acme" }),
      ),
    );
    render(<TeamCustomers />);
    const record = await openRecord("Acme");
    expect(await record.findByText("Balance")).toBeDefined();
  });
});

describe("The row of tabs where it doesn't fit", () => {
  it("fades only the sides that have more, and neither end's last tab", async () => {
    waiting(() => []);
    customers(() => ALL);
    render(<TeamCustomers />);
    await screen.findByRole("tab", { name: "All 6" });
    const row = screen.getByTestId("customer-tabs");
    expect(row.dataset.more).toBe("none");

    // The tests have no layout of their own.
    Object.defineProperty(row, "scrollWidth", { value: 600 });
    Object.defineProperty(row, "clientWidth", { value: 350 });
    for (const [left, more] of [
      [0, "after"],
      [100, "both"],
      [250, "before"],
    ] as const) {
      row.scrollLeft = left;
      fireEvent.scroll(row);
      await waitFor(() => expect(row.dataset.more).toBe(more));
    }
  });
});
