import { server } from "@/mocks/mock-server";
import {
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
  answers,
  customers,
  EMAIL,
  expectPrivate,
  findDialog,
  listed,
  openRecord,
  ORGANIZATION,
  press,
  SETUP,
  type,
  waiting,
} from "./setups";

const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: expectPrivate(mockToast) }),
}));

const ORGS = "*/api/admin/org-plans/orgs";
const ACME = `${ORGS}/org-acme`;
const ACCESS = "*/api/admin/org-access";

const PLAN = {
  tier: "BUSINESS",
  seats: 15,
  status: "active",
  ends_at: "2027-07-01T00:00:00Z" as string | null,
  note: "Annual plan" as string | null,
  updated_at: "2026-11-01T10:00:00Z",
  in_effect: true,
};
/** What a save that changes nothing would send. */
const KEPT = {
  tier: "BUSINESS",
  seats: 15,
  status: "active",
  ends_at: "2027-07-01T00:00:00.000Z",
  note: "Annual plan",
};

function acme(
  plan: Partial<typeof PLAN> | null = {},
  rest: Partial<typeof ORGANIZATION> = {},
) {
  return {
    ...ORGANIZATION,
    members: 12,
    pending_invitations: 2,
    seats_in_use: 14,
    balance: 217_440,
    ...rest,
    plan: plan && { ...PLAN, ...plan },
  };
}

function serve(
  org: () => ReturnType<typeof acme>,
  setups = [] as (typeof SETUP)[],
) {
  waiting(() => setups);
  server.use(
    http.get(ORGS, () => HttpResponse.json([org()])),
    http.get(ACME, () => HttpResponse.json(org())),
  );
}

function renderPage(account?: string) {
  const query = account ? `?${new URLSearchParams({ account })}` : "";
  window.history.replaceState(null, "", `/admin/organizations${query}`);
  render(<TeamCustomers />);
}

async function openAcme(org = acme(), setups: (typeof SETUP)[] = []) {
  serve(() => org, setups);
  accounts({ email: EMAIL, organizations: [org] });
  renderPage("user-1");
  const record = await openRecord("Acme");
  await record.findByText("Balance");
  return record;
}

type Record_ = Awaited<ReturnType<typeof openAcme>>;

async function choose(record: Record_, item: string) {
  fireEvent.pointerDown(record.getByRole("button", { name: "More" }), {
    button: 0,
    pointerType: "mouse",
  });
  fireEvent.click(await screen.findByRole("menuitem", { name: item }));
}

function facts(record: Record_) {
  return record
    .getAllByRole("term")
    .map((term) => [term.textContent, term.nextElementSibling?.textContent]);
}

function savingPlan(...given: Parameters<typeof answers>) {
  const { sent, handler } = answers(...given);
  server.use(http.put(ACME, handler));
  return sent;
}

beforeEach(() => {
  mockToast.mockReset();
  vi.useFakeTimers({
    now: new Date("2026-12-23T14:14:00Z"),
    toFake: ["Date"],
  });
});

afterEach(() => {
  vi.useRealTimers();
});

describe("A customer's record", () => {
  it("shows the plan, the seats, the last day, the balance and the note", async () => {
    const record = await openAcme();

    expect(record.getByText("In effect")).toBeDefined();
    expect(facts(record)).toEqual([
      ["Plan", "Business"],
      ["Seats", "14 of 15 in use"],
      ["Last day", "Jun 30, 2027"],
      ["Balance", "$2,174.40"],
      ["Note", "Annual plan"],
    ]);
    expect(record.queryByRole("button", { name: "Renew" })).toBeNull();
  });

  it.each([
    [
      { in_effect: false, ends_at: "2026-12-13T00:00:00Z" },
      "The plan ended on Dec 12, 2026, so Acme is read-only and nobody can be invited.",
      ["Renew", "Change plan"],
    ],
    [
      { in_effect: false, status: "canceled" },
      "The plan is canceled, so nothing new starts in Acme and nobody can be invited.",
      ["Start the plan again"],
    ],
    [
      null,
      "There's no plan, so nothing new starts in Acme and nobody can be invited.",
      ["Set up their plan"],
    ],
  ])(
    "says why a plan isn't in effect, and what helps",
    async (plan, why, buttons) => {
      const record = await openAcme(acme(plan));

      expect(record.getByText("Not in effect")).toBeDefined();
      expect(record.getByText(why)).toBeDefined();
      for (const name of buttons) {
        expect(record.getByRole("button", { name })).toBeDefined();
      }
    },
  );

  it("sets a customer without a plan up, with the owner's address checked", async () => {
    const record = await openAcme(acme(null));
    accounts({ email: EMAIL, organizations: [ORGANIZATION] });
    press(record, "Set up their plan");
    const panel = await findDialog("Set up a customer");

    expect(panel.getByLabelText("Buyer's email")).toHaveProperty(
      "value",
      EMAIL,
    );
    expect(
      await panel.findByText("Is this the buyer's account?"),
    ).toBeDefined();
  });

  it("takes the owner out of the tab No plan once only a plan is set", async () => {
    let grants = [{ user_id: "user-1", email: EMAIL, name: null }];
    serve(() => acme(null));
    accounts({ email: EMAIL, organizations: [acme(null)] });
    server.use(
      http.get(ACCESS, () =>
        HttpResponse.json({
          grants: grants.map((grant) => ({
            ...grant,
            granted_at: "2026-12-08T10:00:00Z",
            granted_by_user_id: "admin-1",
            granted_by_email: null,
            note: null,
          })),
          total: grants.length,
          page: 1,
          page_size: 200,
        }),
      ),
      http.put(ACME, () => {
        grants = [];
        return HttpResponse.json(acme());
      }),
    );
    renderPage("user-1");
    function openTab(name: RegExp) {
      fireEvent.mouseDown(screen.getByRole("tab", { name }), { button: 0 });
    }
    await screen.findByRole("tab", { name: /^All \d/ });
    openTab(/^No plan/);
    await screen.findByRole("tab", { name: "No plan 1" });
    openTab(/^All/);
    const record = await openRecord("Acme");
    await record.findByText("Balance");
    await choose(record, "Set only a plan…");
    const dialog = await findDialog("Set a plan for Acme");
    fireEvent.click(dialog.getByRole("combobox", { name: "Tier" }));
    fireEvent.click(await screen.findByRole("option", { name: "Pro" }));
    fireEvent.click(dialog.getByRole("checkbox", { name: "No last day" }));
    press(dialog, "Set Acme's plan");

    expect(
      await screen.findByRole("tab", { name: "No plan 0", hidden: true }),
    ).toBeDefined();
  });

  it("sets only a plan, for an organization that a setup can't go on", async () => {
    const sent = savingPlan({ body: acme() });
    const record = await openAcme(acme(null));
    await choose(record, "Set only a plan…");
    const dialog = await findDialog("Set a plan for Acme");
    expect(
      dialog.getByText(
        "Use this only when “Set up their plan” can't put a setup on Acme, because somebody other than its owner created it. It sets the plan alone: no credits are added, and there is no message for the buyer.",
      ),
    ).toBeDefined();
    const set = dialog.getByRole("button", { name: "Set Acme's plan" });
    expect(set).toHaveProperty("disabled", true);
    fireEvent.click(dialog.getByRole("combobox", { name: "Tier" }));
    const missing = "Choose the last day, or tick No last day.";
    expect(dialog.queryByText(missing)).toBeNull();
    fireEvent.click(await screen.findByRole("option", { name: "Pro" }));
    expect(dialog.getByText(missing)).toBeDefined();
    expect(set).toHaveProperty("disabled", true);
    fireEvent.click(dialog.getByRole("checkbox", { name: "No last day" }));
    fireEvent.click(set);

    await waitFor(() =>
      expect(sent).toEqual([
        { tier: "PRO", seats: 14, ends_at: null, status: "active", note: null },
      ]),
    );
    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Acme has the Pro plan now." }),
      ),
    );
  });

  it("says when the record can't be loaded", async () => {
    serve(() => acme());
    server.use(http.get(ACME, answers({ status: 500, body: {} }).handler));
    customers(() => [listed("Acme")]);
    renderPage();
    const record = await openRecord("Acme");

    expect(
      await record.findByText("Couldn't load this customer."),
    ).toBeDefined();
    expect(record.queryByRole("button", { name: "More" })).toBeNull();
  });
});

describe("A record that can't be read again after a save", () => {
  it("doesn't show the plan from before as what it is now, until a read works", async () => {
    let isDown = false;
    let plan = acme();
    savingPlan({ body: acme() });
    const record = await openAcme();
    server.use(
      http.get(ACME, () =>
        isDown
          ? HttpResponse.json({}, { status: 500 })
          : HttpResponse.json(plan),
      ),
    );
    await choose(record, "Cancel this plan…");
    const dialog = await findDialog("Cancel Acme's plan?");
    type(dialog, "Type Acme to cancel its plan", "Acme");
    isDown = true;
    plan = acme({ status: "canceled", in_effect: false });
    press(dialog, "Cancel Acme's plan");

    expect(
      await record.findByText("We couldn't refresh this customer."),
    ).toBeDefined();
    expect(record.queryByText("In effect")).toBeNull();
    for (const name of ["Change plan", "Add credits", "More"]) {
      expect(record.queryByRole("button", { name })).toBeNull();
    }
    expect(facts(record)).toHaveLength(5);

    isDown = false;
    press(record, "Try again");
    expect(await record.findByText("Not in effect")).toBeDefined();
    expect(
      record.getByRole("button", { name: "Start the plan again" }),
    ).toBeDefined();
    expect(record.queryByText("We couldn't refresh this customer.")).toBeNull();
  });

  it("keeps a dialog that is open, with what isn't known yet", async () => {
    const record = await openAcme();
    server.use(
      http.post(`${ACME}/credits`, answers({ status: 0 }).handler),
      http.get(ACME, () => HttpResponse.json({}, { status: 500 })),
    );
    press(record, "Add credits");
    const dialog = await findDialog("Add credits to Acme");
    type(dialog, "Credits ($)", "500");
    type(dialog, "Invoice", "INV-1050");
    press(dialog, "Add $500.00 to Acme");

    await dialog.findByText(/^No answer came/);
    await record.findByText("We couldn't refresh this customer.");
    expect(dialog.getByLabelText("Invoice")).toHaveProperty(
      "value",
      "INV-1050",
    );
    expect(dialog.getByRole("button", { name: "Try again" })).toBeDefined();
  });
});

describe("Changing a plan", () => {
  it("sends the note and the status back as they are with every change", async () => {
    const sent = savingPlan({ body: acme() });
    const record = await openAcme();
    press(record, "Change plan");
    const dialog = await findDialog("Change Acme's plan");
    expect(dialog.getByRole("button", { name: "Save changes" })).toHaveProperty(
      "disabled",
      true,
    );
    type(dialog, "Last day", "2028-06-30");
    expect(
      dialog.getByText(
        "One change: the last day moves a year on. Tier and seats stay as they are.",
      ),
    ).toBeDefined();
    expect(
      dialog.getByRole("button", { name: "Keep Jun 30, 2027" }),
    ).toBeDefined();
    press(dialog, "Extend Acme to Jun 30, 2028");

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Changed Acme's plan." }),
      ),
    );
    expect(sent).toEqual([{ ...KEPT, ends_at: "2028-07-01T00:00:00.000Z" }]);
  });

  it("writes two changes out, and saves them together", async () => {
    const sent = savingPlan({ body: acme() });
    const record = await openAcme();
    press(record, "Change plan");
    const dialog = await findDialog("Change Acme's plan");
    fireEvent.click(dialog.getByRole("combobox", { name: "Tier" }));
    fireEvent.click(await screen.findByRole("option", { name: "Enterprise" }));
    type(dialog, "Seats", "20");
    expect(
      dialog.getByText(
        "Two changes: Enterprise instead of Business, and 5 more seats. The last day stays as it is.",
      ),
    ).toBeDefined();
    press(dialog, "Save 2 changes to Acme");

    await waitFor(() =>
      expect(sent).toEqual([{ ...KEPT, tier: "ENTERPRISE", seats: 20 }]),
    );
  });

  it("warns about fewer seats than are in use", async () => {
    const record = await openAcme();
    press(record, "Change plan");
    const dialog = await findDialog("Change Acme's plan");
    type(dialog, "Seats", "12");

    expect(
      dialog.getByText(
        "12 seats is fewer than the 14 in use: 12 members and 2 pending invitations. Nobody is removed, but new invitations and acceptances are refused until fewer seats are in use.",
      ),
    ).toBeDefined();
    expect(
      dialog.getByRole("button", { name: "Change Acme to 12 seats" }),
    ).toBeDefined();
    expect(dialog.getByRole("button", { name: "Keep 15 seats" })).toBeDefined();
  });

  it("starts a canceled plan again only when staff ask for that", async () => {
    const sent = savingPlan({ body: acme() });
    const record = await openAcme(
      acme({ status: "canceled", in_effect: false }),
    );
    press(record, "Start the plan again");
    const dialog = await findDialog("Change Acme's plan");
    expect(dialog.getByRole("group", { name: "Plan" }).textContent).toBe(
      "PlanCanceledActive",
    );
    press(dialog, "Start the plan again");

    await waitFor(() => expect(sent).toEqual([KEPT]));
  });

  it("renews for a year, with the rest as it was", async () => {
    const sent = savingPlan({ body: acme() });
    const record = await openAcme(
      acme({ in_effect: false, ends_at: "2026-12-13T00:00:00Z" }),
    );
    press(record, "Renew");
    const dialog = await findDialog("Renew Acme for a year?");
    expect(dialog.getByText("11 days ago")).toBeDefined();
    press(dialog, "Renew to Dec 12, 2027");

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith({
        title: "Renewed Acme to Dec 12, 2027.",
        description: "It works again for its members within five minutes.",
        variant: "success",
      }),
    );
    expect(sent).toEqual([{ ...KEPT, ends_at: "2027-12-13T00:00:00.000Z" }]);
  });

  it("still says that a renewal wasn't answered when the record shows that it was made", async () => {
    let org = acme({ ends_at: "2027-01-01T00:00:00Z" });
    serve(() => org);
    savingPlan({ status: 0 });
    customers(() => [listed("Acme")]);
    renderPage();
    const record = await openRecord("Acme");
    fireEvent.click(await record.findByRole("button", { name: "Renew" }));
    const dialog = await findDialog("Renew Acme for a year?");
    org = acme({ ends_at: "2028-01-01T00:00:00Z" });
    press(dialog, "Renew to Dec 31, 2027");

    expect(
      await dialog.findByText(/^No answer came, so it isn't known/),
    ).toBeDefined();
    await waitFor(() => expect(dialog.queryByText("Dec 31, 2026")).toBeNull());
    expect(
      screen.getByRole("dialog", { name: "Renew Acme for a year?" }),
    ).toBeDefined();
  });

  it("cancels a plan once its name is typed, and keeps the note", async () => {
    const sent = savingPlan({ body: acme() });
    const record = await openAcme();
    await choose(record, "Cancel this plan…");
    const dialog = await findDialog("Cancel Acme's plan?");
    const cancel = dialog.getByRole("button", { name: "Cancel Acme's plan" });
    expect(dialog.getByText("1 seat free")).toBeDefined();
    expect(cancel).toHaveProperty("disabled", true);
    type(dialog, "Type Acme to cancel its plan", "Acne");
    expect(cancel).toHaveProperty("disabled", true);
    type(dialog, "Type Acme to cancel its plan", "Acme");
    fireEvent.click(cancel);

    await waitFor(() =>
      expect(sent).toEqual([{ ...KEPT, status: "canceled" }]),
    );
  });

  it.each([
    [{ status: 400, body: { detail: "No such tier" } }, "No such tier"],
    [{ status: 0 }, /it isn't known whether this was saved/],
  ])("keeps the dialog open when it isn't saved", async (answer, why) => {
    savingPlan(answer);
    const record = await openAcme();
    press(record, "Change plan");
    const dialog = await findDialog("Change Acme's plan");
    type(dialog, "Seats", "20");
    press(dialog, "Change Acme to 20 seats");

    expect(await dialog.findByText(why)).toBeDefined();
    expect(mockToast).not.toHaveBeenCalled();
  });
});

describe("Adding credits", () => {
  const GRANT = {
    org_id: "org-acme",
    reference: "INV-1050",
    granted: true,
    balance: 267_440,
  };

  async function openAdd(...given: Parameters<typeof answers>) {
    const { sent, handler } = answers(...given);
    server.use(http.post(`${ACME}/credits`, handler));
    const record = await openAcme();
    press(record, "Add credits");
    const dialog = await findDialog("Add credits to Acme");
    type(dialog, "Credits ($)", "500");
    type(dialog, "Invoice", " INV-1050 ");
    return { sent, dialog };
  }

  it("shows what it has, gets and will have, and adds it once however often it is pressed", async () => {
    const { sent, dialog } = await openAdd({ body: GRANT });
    expect(facts(dialog)).toEqual([
      ["Acme has now", "$2,174.40"],
      ["You add", "$500.00"],
      ["Acme will have", "$2,674.40"],
    ]);
    const add = dialog.getByRole("button", { name: "Add $500.00 to Acme" });
    fireEvent.click(add);
    fireEvent.click(add);
    fireEvent.submit(add.closest("form") as HTMLFormElement);

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith({
        title: "Added $500.00 to Acme",
        description: "Acme has $2,674.40 now.",
        variant: "success",
      }),
    );
    expect(sent).toEqual([{ amount: 50_000, reference: "INV-1050" }]);
  });

  it("says that nothing changed when the invoice was used there before", async () => {
    const { dialog } = await openAdd({
      body: { ...GRANT, granted: false, balance: 217_440 },
    });
    press(dialog, "Add $500.00 to Acme");

    expect(
      await dialog.findByText(
        "Credits for INV-1050 were already added, so nothing changed. Acme has $2,174.40.",
      ),
    ).toBeDefined();
    // Nothing is added now.
    expect(facts(dialog)).toEqual([["Acme has now", "$2,174.40"]]);
    expect(mockToast).not.toHaveBeenCalled();
    type(dialog, "Invoice", "INV-1051");
    expect(facts(dialog)).toHaveLength(3);
  });

  it("says that it isn't known when no answer comes, and finds out with the same invoice and amount", async () => {
    const { sent, dialog } = await openAdd(
      { status: 0 },
      { body: { ...GRANT, granted: false } },
    );
    press(dialog, "Add $500.00 to Acme");

    expect(
      await dialog.findByText(
        /^No answer came, so it isn't known whether the \$500\.00 was added\./,
      ),
    ).toBeDefined();
    for (const label of ["Credits ($)", "Invoice"]) {
      expect(dialog.getByLabelText(label)).toHaveProperty("disabled", true);
    }
    expect(facts(dialog)).toEqual([["Acme has now", "$2,174.40"]]);
    press(dialog, "Try again");
    expect(await dialog.findByText(/were already added/)).toBeDefined();
    expect(sent[1]).toEqual(sent[0]);
  });

  it("still doesn't know after a refusal that says nothing of the invoice, until an answer does", async () => {
    const { sent, dialog } = await openAdd(
      { status: 0 },
      { status: 401, body: { detail: "Not authenticated" } },
      { body: { ...GRANT, granted: false } },
    );
    press(dialog, "Add $500.00 to Acme");
    await dialog.findByText(/^No answer came/);
    press(dialog, "Try again");

    expect(
      await dialog.findByText(
        "No answer came, so it isn't known whether the $500.00 was added. Try again finds out: INV-1050 adds its credits once, so nothing is added twice. The last try was refused, which doesn't settle it: Not authenticated",
      ),
    ).toBeDefined();
    for (const label of ["Credits ($)", "Invoice"]) {
      expect(dialog.getByLabelText(label)).toHaveProperty("disabled", true);
    }
    press(dialog, "Try again");
    expect(await dialog.findByText(/were already added/)).toBeDefined();
    expect(sent).toEqual([sent[0], sent[0], sent[0]]);
    expect(dialog.getByLabelText("Invoice")).toHaveProperty("disabled", false);
  });

  it("knows again once the server says that the invoice's credits are elsewhere", async () => {
    const { dialog } = await openAdd(
      { status: 0 },
      {
        status: 409,
        body: {
          detail:
            "This payment reference was already used: its credits went to Pinecrest.",
          code: "invoice_used",
        },
      },
    );
    press(dialog, "Add $500.00 to Acme");
    await dialog.findByText(/^No answer came/);
    press(dialog, "Try again");

    expect(
      await dialog.findByText(
        "This invoice was already used: its credits went to Pinecrest.",
      ),
    ).toBeDefined();
    expect(dialog.getByLabelText("Invoice")).toHaveProperty("disabled", false);
  });

  it("leaves the fields open when the first try is refused", async () => {
    const { dialog } = await openAdd({
      status: 401,
      body: { detail: "Not authenticated" },
    });
    press(dialog, "Add $500.00 to Acme");
    expect(await dialog.findByText("Not authenticated")).toBeDefined();
    expect(dialog.getByLabelText("Invoice")).toHaveProperty("disabled", false);
  });

  it("shows why the server refuses an invoice", async () => {
    const detail =
      "This payment reference was already used: its credits went to Pinecrest.";
    const { dialog } = await openAdd({ status: 409, body: { detail } });
    press(dialog, "Add $500.00 to Acme");

    expect(
      await dialog.findByText(
        "This invoice was already used: its credits went to Pinecrest.",
      ),
    ).toBeDefined();
    expect(dialog.getByLabelText("Invoice")).toHaveProperty("disabled", false);
  });
});

describe("Taking a setup back", () => {
  function status(
    owned: string[] = ["Acme"],
    { hasGrant = false, through = [] as string[] } = {},
  ) {
    return {
      user_id: "user-1",
      email: EMAIL,
      grant: hasGrant
        ? {
            user_id: "user-1",
            email: EMAIL,
            name: null,
            granted_at: "2026-12-23T10:00:00Z",
            granted_by_user_id: "admin-1",
            granted_by_email: null,
            note: null,
            from_setup: true,
          }
        : null,
      inherited_from: through.map((name) => ({
        org_id: `org-${name.toLowerCase()}`,
        org_name: name,
        via: "membership",
      })),
      owned_organizations: owned.map((name) => ({
        org_id: `org-${name.toLowerCase()}`,
        org_name: name,
        enabled: true,
      })),
      setup_keeps_waiting: false,
      has_access: hasGrant || through.length > 0,
    };
  }

  /** What the server says once it has decided about the owner's access. */
  function decided(
    outcome: "turned_off" | "kept" | "was_off",
    kept_because: string[] = [],
    now = status(["Acme"], { hasGrant: outcome === "kept" }),
  ) {
    return { outcome, kept_because, status: now };
  }

  // The steps in the order they were taken.
  function serveSteps(
    failing: { step?: string; status?: number } = {},
    decision = decided("turned_off"),
  ) {
    const steps: string[] = [];
    const sent: Record<string, unknown[]> = {};
    function step(name: string, body: object = {}) {
      return async ({ request }: { request: Request }) => {
        steps.push(name);
        const text = await request.text();
        (sent[name] ??= []).push(text ? JSON.parse(text) : null);
        if (failing.step === name) {
          return failing.status
            ? HttpResponse.json({ detail: "No" }, { status: failing.status })
            : HttpResponse.error();
        }
        return HttpResponse.json(body);
      };
    }
    server.use(
      http.get(`${ACCESS}/users/user-1`, () =>
        HttpResponse.json(status(["Acme"], { hasGrant: true })),
      ),
      http.put(ACME, step("plan")),
      http.delete(`${ACCESS}/orgs/org-acme`, step("organization")),
      http.post(`${ACCESS}/users/user-1/take-back`, step("account", decision)),
    );
    return { steps, sent };
  }

  async function openTakeBack() {
    const record = await openAcme();
    await choose(record, "Take back this setup…");
    return findDialog("Take back Acme's setup?");
  }

  async function takeBack(dialog: Record_) {
    const button = dialog.getByRole("button", {
      name: "Take back Acme's setup",
    });
    expect(button).toHaveProperty("disabled", true);
    type(dialog, "Type Acme to take it back", "Acme");
    await waitFor(() => expect(button).toHaveProperty("disabled", false));
    fireEvent.click(button);
  }

  it("says plan instead of setup for one that no setup made", async () => {
    serveSteps({}, decided("kept", ["turned_on_by_admin"]));
    const record = await openAcme(acme({}, { from_setup: false }));
    await choose(record, "Take back this plan…");
    const dialog = await findDialog("Take back Acme's plan?");
    type(dialog, "Type Acme to take it back", "Acme");
    press(dialog, "Take back Acme's plan");

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Took back Acme's plan.",
          description: expect.stringContaining(
            `${EMAIL} keeps organizations: staff turned them on.`,
          ),
        }),
      ),
    );
  });

  it("cancels the plan, turns the organization off, and leaves its owner to the server", async () => {
    const { steps, sent } = serveSteps();
    const dialog = await openTakeBack();
    expect(
      dialog.getByText(
        `Turns organizations off for Acme, within a minute. For ${EMAIL} too, if nothing else needs them. Its members stop seeing it, unless they have organizations another way.`,
      ),
    ).toBeDefined();
    expect(
      dialog.getByText(
        "Take back credits. Acme's balance stays as it is, $2,174.40.",
      ),
    ).toBeDefined();
    // No setup may have made this plan, so none is said to have paid for it.
    expect(dialog.queryByText(/invoice|it gave/)).toBeNull();
    await takeBack(dialog);

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith({
        title: "Took back Acme's setup.",
        description: `Its plan is canceled. Organizations are off for Acme and for ${EMAIL}. $2,174.40 of credits are still in its balance.`,
        variant: "success",
      }),
    );
    expect(steps).toEqual(["plan", "organization", "account"]);
    expect(sent.plan).toEqual([{ ...KEPT, status: "canceled" }]);
    expect(sent.account).toEqual([{ org_id: "org-acme" }]);
  });

  const OFF = "Organizations are off for Acme.";

  it.each([
    [
      "had none of their own",
      decided("was_off"),
      `${OFF} They were off for ${EMAIL} already.`,
    ],
    [
      "had none of their own, and has them another way",
      decided("was_off", [], status([], { through: ["Birch"] })),
      `${OFF} ${EMAIL} still has them through Birch.`,
    ],
    [
      "loses theirs, and has them two other ways",
      decided(
        "turned_off",
        [],
        status(["Acme"], { through: ["Birch", "Cedar"] }),
      ),
      `${OFF} ${EMAIL} still has them through Birch and Cedar.`,
    ],
    [
      "loses theirs, and has them many other ways",
      decided(
        "turned_off",
        [],
        status(["Acme"], { through: ["Birch", "Cedar", "Elm"] }),
      ),
      `${OFF} ${EMAIL} still has them through Birch and 2 others.`,
    ],
    [
      "owns another one",
      decided(
        "kept",
        ["other_organization"],
        status(["Acme", "Cleaning"], { hasGrant: true }),
      ),
      `${OFF} ${EMAIL} keeps organizations: they own Cleaning too.`,
    ],
    [
      "has a setup waiting",
      decided("kept", ["setup_waiting"]),
      `${OFF} ${EMAIL} keeps organizations: another setup is waiting for them.`,
    ],
    [
      "was turned on by staff",
      decided("kept", ["turned_on_by_admin"]),
      `${OFF} ${EMAIL} keeps organizations: staff turned them on, not this setup.`,
    ],
    [
      "has two reasons",
      decided(
        "kept",
        ["other_organization", "setup_waiting"],
        status(["Acme", "Cleaning", "Birch"], { hasGrant: true }),
      ),
      `${OFF} ${EMAIL} keeps organizations: they own Cleaning, Birch too, and another setup is waiting for them.`,
    ],
    [
      "has every reason",
      decided(
        "kept",
        ["other_organization", "setup_waiting", "turned_on_by_admin"],
        status(["Acme", "Cleaning"], { hasGrant: true }),
      ),
      `${OFF} ${EMAIL} keeps organizations: they own Cleaning too, another setup is waiting for them and staff turned them on, not this setup.`,
    ],
    [
      "owns another one that isn't named",
      decided("kept", ["other_organization"]),
      `${OFF} ${EMAIL} keeps organizations: they own another organization too.`,
    ],
    [
      "is on again, turned on by somebody after the decision",
      decided(
        "turned_off",
        [],
        status(["Acme"], { hasGrant: true, through: ["Acme"] }),
      ),
      `Organizations were turned off for Acme and for ${EMAIL}, but somebody turned them on again meanwhile. Its record shows how it is now.`,
    ],
    [
      "had none of their own, and is on with the organization now",
      decided(
        "was_off",
        [],
        status(["Acme"], { hasGrant: true, through: ["Acme"] }),
      ),
      "Organizations were turned off for Acme, but somebody turned them on again meanwhile. Its record shows how it is now.",
    ],
    [
      "is kept, and the organization is on again",
      decided(
        "kept",
        ["setup_waiting"],
        status(["Acme"], { hasGrant: true, through: ["Acme"] }),
      ),
      "Organizations were turned off for Acme, but somebody turned them on again meanwhile. Its record shows how it is now.",
    ],
    [
      "is kept without a reason",
      decided("kept"),
      `${OFF} ${EMAIL} keeps organizations: something else needs them.`,
    ],
    [
      "has one of their own that is on by its own switch",
      decided(
        "was_off",
        [],
        status(["Acme", "Cleaning"], { through: ["Cleaning"] }),
      ),
      `${OFF} ${EMAIL} still has them through Cleaning.`,
    ],
    [
      "is kept for a reason that this page doesn't know",
      decided("kept", ["something_newer"]),
      `${OFF} ${EMAIL} keeps organizations: something else needs them.`,
    ],
  ])(
    "says what came of the owner's access: %s",
    async (_, decision, sentence) => {
      serveSteps({}, decision);
      await takeBack(await openTakeBack());

      await waitFor(() =>
        expect(mockToast).toHaveBeenCalledWith(
          expect.objectContaining({
            description: `Its plan is canceled. ${sentence} $2,174.40 of credits are still in its balance.`,
          }),
        ),
      );
    },
  );

  it.each([
    [
      "turned_off" as const,
      `Organizations were turned off for ${EMAIL}, but somebody turned them on again meanwhile.`,
    ],
    [
      "was_off" as const,
      `They were off for ${EMAIL} already, but somebody turned them on meanwhile.`,
    ],
  ])(
    "links to the owner's account when only their own access is on now (%s)",
    async (outcome, sentence) => {
      serveSteps(
        {},
        decided(outcome, [], status(["Acme"], { hasGrant: true })),
      );
      await takeBack(await openTakeBack());
      await waitFor(() => expect(mockToast).toHaveBeenCalled());
      const { description, duration } = mockToast.mock.lastCall?.[0];
      const message = render(<p>{description}</p>).container;

      expect(message.textContent).toBe(
        `Its plan is canceled. ${OFF} ${sentence} Admin > Users shows how it is now. $2,174.40 of credits are still in its balance.`,
      );
      // By the account's id, and long enough to be pressed.
      expect(
        within(message)
          .getByRole("link", { name: "Admin > Users" })
          .getAttribute("href"),
      ).toBe("/admin/users?user=user-1");
      expect(duration).toBe(10_000);
    },
  );

  it("asks nothing about an owner when there is none", async () => {
    const { steps } = serveSteps();
    const record = await openAcme(
      acme({}, { owner_user_id: null, owner_email: null } as object),
    );
    await choose(record, "Take back this setup…");
    const dialog = await findDialog("Take back Acme's setup?");
    expect(dialog.queryByText(/if nothing else needs them/)).toBeNull();
    await takeBack(dialog);

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          description: expect.stringContaining(`canceled. ${OFF} $`),
        }),
      ),
    );
    expect(steps).toEqual(["plan", "organization"]);
  });

  it("leaves a plan that is canceled already as it is", async () => {
    const { steps } = serveSteps();
    const record = await openAcme(
      acme({ status: "canceled", in_effect: false }),
    );
    await choose(record, "Take back this setup…");
    const dialog = await findDialog("Take back Acme's setup?");
    expect(dialog.queryByText(/^Cancels the/)).toBeNull();
    await takeBack(dialog);

    await waitFor(() => expect(mockToast).toHaveBeenCalled());
    expect(steps).toEqual(["organization", "account"]);
  });

  it("finishes what is left when it is tried again after a failed step", async () => {
    const failing: { step?: string; status?: number } = {
      step: "organization",
      status: 500,
    };
    const { steps } = serveSteps(failing);
    const dialog = await openTakeBack();
    await takeBack(dialog);
    await dialog.findByText(/^The plan is canceled, but organizations/);
    failing.step = undefined;
    press(dialog, "Try again");

    await waitFor(() => expect(mockToast).toHaveBeenCalled());
    expect(steps.slice(2)).toEqual(["plan", "organization", "account"]);
  });

  it.each([
    ["plan", 409, "No"],
    ["plan", 0, /it isn't known whether the plan was canceled/],
    [
      "organization",
      409,
      "The plan is canceled, but organizations are still on for Acme.",
    ],
    [
      "organization",
      0,
      "The plan is canceled, but organizations may still be on for Acme.",
    ],
    [
      "account",
      409,
      `The plan is canceled and organizations are off for Acme, but they are still on for ${EMAIL}.`,
    ],
    [
      "account",
      0,
      `The plan is canceled and organizations are off for Acme. No answer came, so it isn't known whether ${EMAIL} keeps them. Try again finds out.`,
    ],
  ])(
    "says how far it came when the step %s fails with %i",
    async (step, code, why) => {
      serveSteps({ step, status: code });
      const dialog = await openTakeBack();
      await takeBack(dialog);

      expect(await dialog.findByText(why)).toBeDefined();
      expect(dialog.getByRole("button", { name: "Try again" })).toBeDefined();
      expect(mockToast).not.toHaveBeenCalled();
    },
  );

  // The first answer to *step* is lost, and the next try is refused.
  async function loseThenRefuse(
    step: string,
    lost: string | RegExp,
    onRetry: () => void = () => {},
  ) {
    const failing: { step?: string; status?: number } = { step };
    const served = serveSteps(failing);
    const dialog = await openTakeBack();
    onRetry();
    await takeBack(dialog);
    await dialog.findByText(lost);
    failing.status = 429;
    const before = served.steps.length;
    press(dialog, "Try again");
    await waitFor(() => expect(served.steps.length).toBeGreaterThan(before));
    return { dialog, ...served };
  }

  function failReads() {
    server.use(http.get(ACME, () => HttpResponse.error()));
  }

  it("doesn't say that access is still on when a try after a lost answer is refused", async () => {
    const lost =
      "The plan is canceled, but organizations may still be on for Acme.";
    const { dialog } = await loseThenRefuse("organization", lost, failReads);

    await waitFor(() =>
      expect(dialog.getByRole("button", { name: "Try again" })).toHaveProperty(
        "disabled",
        false,
      ),
    );
    expect(dialog.getByText(lost)).toBeDefined();
    expect(dialog.queryByText(/are still on/)).toBeNull();
    expect(mockToast).not.toHaveBeenCalled();
  });

  it.each([
    ["plan", acme({ status: "canceled" })],
    ["organization", acme({ status: "canceled" }, { access_enabled: false })],
  ])(
    "goes on when the step %s reads as done, though its answer was lost",
    async (step, now) => {
      const { steps } = serveSteps({ step });
      const dialog = await openTakeBack();
      server.use(http.get(ACME, () => HttpResponse.json(now)));
      await takeBack(dialog);

      await waitFor(() => expect(mockToast).toHaveBeenCalled());
      expect(steps).toEqual(["plan", "organization", "account"]);
    },
  );

  it("stops when the plan was started again meanwhile", async () => {
    const { steps } = serveSteps({
      step: "organization",
    });
    const dialog = await openTakeBack();
    server.use(
      http.get(ACME, () =>
        HttpResponse.json(acme({}, { access_enabled: false })),
      ),
    );
    await takeBack(dialog);

    expect(
      await dialog.findByText(
        "Organizations are off for Acme, but its plan isn't canceled any more. Somebody may have started it again.",
      ),
    ).toBeDefined();
    expect(steps).toEqual(["plan", "organization"]);
    expect(mockToast).not.toHaveBeenCalled();
  });

  it("counts the account as off when it reads as off, though its answer was lost", async () => {
    const { steps } = serveSteps({ step: "account" });
    const dialog = await openTakeBack();
    server.use(
      http.get(`${ACCESS}/users/user-1`, () => HttpResponse.json(status())),
    );
    await takeBack(dialog);

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          description: expect.stringContaining(
            `Organizations are off for Acme and for ${EMAIL}.`,
          ),
        }),
      ),
    );
    expect(steps).toEqual(["plan", "organization", "account"]);
  });

  it("doesn't say that the account is still on when a try after a lost answer is refused", async () => {
    const lost = `The plan is canceled and organizations are off for Acme. No answer came, so it isn't known whether ${EMAIL} keeps them. Try again finds out.`;
    const failing: { step: string; status?: number } = { step: "account" };
    const { steps } = serveSteps(failing);
    function countTries() {
      return steps.filter((step) => step === "account").length;
    }
    server.use(
      http.get(`${ACCESS}/users/user-1`, () =>
        countTries() === 2
          ? HttpResponse.error()
          : HttpResponse.json(status(["Acme"], { hasGrant: true })),
      ),
    );
    const dialog = await openTakeBack();
    await takeBack(dialog);
    await dialog.findByText(lost);
    failing.status = 429;
    press(dialog, "Try again");
    await waitFor(() => expect(countTries()).toBe(2));

    expect(await dialog.findByText(lost)).toBeDefined();
    expect(dialog.queryByText(/are still on/)).toBeNull();
  });

  it("says that the plan may be canceled when a try after a lost answer is refused", async () => {
    const { dialog } = await loseThenRefuse(
      "plan",
      /it isn't known whether the plan was canceled/,
      failReads,
    );

    expect(
      await dialog.findByText(
        "No It isn't known whether the try before it canceled the plan.",
      ),
    ).toBeDefined();
  });
});

describe("Turning an organization off and on", () => {
  it.each([
    ["the record loads again", false],
    ["the record doesn't load again either", true],
  ])(
    "says that it isn't known when no answer came and %s",
    async (_, isDown) => {
      const record = await openAcme(acme({}, { access_enabled: false }));
      server.use(
        http.put(`${ACCESS}/orgs/org-acme`, () => {
          if (isDown) {
            server.use(
              http.get(ACME, () => HttpResponse.json({}, { status: 500 })),
            );
          }
          return HttpResponse.json({}, { status: 500 });
        }),
      );
      await choose(record, "Turn organizations on");

      const why =
        "No answer came, so it isn't known whether organizations are on for Acme. Its record shows it once it loads again.";
      expect(await record.findByText(why)).toBeDefined();
      expect(mockToast).not.toHaveBeenCalled();
      if (!isDown) return;
      await record.findByText("We couldn't refresh this customer.");
      expect(record.getByText(why)).toBeDefined();

      server.use(http.get(ACME, () => HttpResponse.json(acme())));
      press(record, "Try again");
      await waitFor(() => expect(record.queryByText(why)).toBeNull());
      expect(record.getByText("In effect")).toBeDefined();

      // Off again, on purpose: the old question isn't asked anew.
      server.use(
        http.delete(`${ACCESS}/orgs/org-acme`, () => {
          server.use(
            http.get(ACME, () =>
              HttpResponse.json(acme({}, { access_enabled: false })),
            ),
          );
          return HttpResponse.json({});
        }),
      );
      await choose(record, "Turn organizations off…");
      press(await findDialog("Turn organizations off for Acme?"), "Turn off");
      expect(
        await record.findByText("Organizations are off for Acme."),
      ).toBeDefined();
      expect(record.queryByText(why)).toBeNull();
    },
  );

  it("asks before it turns one off, and turns one on at once", async () => {
    let isOn = true;
    serve(() => acme({}, { access_enabled: isOn }));
    server.use(
      http.delete(`${ACCESS}/orgs/org-acme`, () => {
        isOn = false;
        return HttpResponse.json({});
      }),
      http.put(`${ACCESS}/orgs/org-acme`, () => {
        isOn = true;
        return HttpResponse.json({});
      }),
    );
    customers(() => [listed("Acme")]);
    renderPage();
    const record = await openRecord("Acme");
    await record.findByText("Balance");
    await choose(record, "Turn organizations off…");
    const dialog = await findDialog("Turn organizations off for Acme?");
    expect(isOn).toBe(true);
    press(dialog, "Turn off");

    expect(
      await record.findByText("Organizations are off for Acme."),
    ).toBeDefined();
    await choose(record, "Turn organizations on");
    await waitFor(() =>
      expect(record.queryByText("Organizations are off for Acme.")).toBeNull(),
    );
  });
});
