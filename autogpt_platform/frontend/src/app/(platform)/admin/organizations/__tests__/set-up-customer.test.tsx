import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { http } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import {
  ACCOUNT,
  accounts,
  answers,
  EMAIL,
  expectPrivate,
  findDialog,
  findRow,
  ORGANIZATION,
  press,
  SETUP,
  SETUPS,
  type,
  UNCHANGED,
  waiting,
} from "./setups";

const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: expectPrivate(mockToast) }),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { user_metadata: { name: "Dana Whitlock" } } }),
}));

type Panel = Awaited<ReturnType<typeof findDialog>>;

const OWN = { ...ORGANIZATION, org_id: "org-own", name: "Acme Cleaning" };
const GIVEN = {
  ...ORGANIZATION,
  plan: {
    tier: "BUSINESS",
    seats: 15,
    status: "active",
    in_effect: true,
    ends_at: "2027-07-01T00:00:00Z",
    note: null,
    updated_at: "2026-12-23T14:14:00Z",
  },
};

function saving(...given: Parameters<typeof answers>) {
  const { sent, handler } = answers(...given);
  server.use(http.post(SETUPS, handler));
  return sent;
}

async function openPanel() {
  render(<TeamCustomers />);
  fireEvent.click(screen.getByRole("button", { name: "Set up a customer" }));
  return findDialog("Set up a customer");
}

function check(panel: Panel, address = EMAIL) {
  type(panel, "Buyer's email", address);
  press(panel, "Check");
}

async function fillIn(panel: Panel, organization: string | null = "Acme") {
  if (organization) type(panel, "Organization", organization);
  fireEvent.click(await panel.findByRole("combobox", { name: "Tier" }));
  fireEvent.click(await screen.findByRole("option", { name: "Business" }));
  type(panel, "Seats", "15");
  type(panel, "Last day", "2027-06-30");
  type(panel, "Credits ($)", "2500");
  type(panel, "Invoice", " INV-1042 ");
}

// Steps 1 and 2 for a buyer without an account.
async function goToReview(panel: Panel) {
  check(panel);
  await panel.findByText(`No account uses ${EMAIL} yet`);
  press(panel, "Continue");
  await fillIn(panel);
  press(panel, "Review");
}

function step(name: string) {
  return within(screen.getByRole("region", { name }));
}

function lines(panel: Panel) {
  return panel
    .getAllByRole("term")
    .map((term) => [
      term.textContent,
      ...Array.from(term.nextElementSibling?.children ?? []).map(
        (child) => child.textContent,
      ),
    ]);
}

beforeEach(() => {
  mockToast.mockReset();
  vi.useFakeTimers({
    now: new Date("2026-12-23T14:14:00Z"),
    toFake: ["Date"],
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("Setting a customer up", () => {
  it("checks the address, takes the sale, reads it back, and saves it with the last button", async () => {
    accounts();
    const sent = saving({ body: { pending: SETUP } });
    waiting(() => (sent.length ? [SETUP] : []));
    const panel = await openPanel();
    expect(
      panel.getByText("Nothing is saved until the last step."),
    ).toBeDefined();
    expect(panel.getByRole("button", { name: "Check" })).toHaveProperty(
      "disabled",
      true,
    );
    check(panel);
    expect(
      await panel.findByText(
        "The setup waits for exactly this address. Check the spelling.",
      ),
    ).toBeDefined();
    press(panel, "Continue");
    expect(
      step("Buyer").getByText(`${EMAIL} · no account yet, so it waits`),
    ).toBeDefined();

    await fillIn(panel);
    expect(panel.getByText("Buyers see this as Team plan")).toBeDefined();
    expect(panel.getByText("189 days from today")).toBeDefined();
    expect(panel.getByText("= 250,000 credits")).toBeDefined();
    const about = "They bake bread for forty cafes.";
    await expectTypingKept(panel.getByLabelText("About the company"), about);
    press(panel, "Add a note");
    type(panel, "Note", "Annual plan");
    press(panel, "Review");

    expect(
      step("Plan").getByText("Acme · Business, 15 seats · $2,500.00"),
    ).toBeDefined();
    expect(lines(panel)).toEqual([
      [
        "For",
        EMAIL,
        "No account yet. It waits until they sign up with this address and verify it.",
      ],
      ["Organization", "Acme", "Created for them when they sign in."],
      ["About", about, "The buyer reads it and can change it."],
      [
        "Plan",
        "Business, 15 seats",
        "The buyer takes one, so 14 are left to invite.",
      ],
      ["Last day", "Jun 30, 2027", "189 days from today."],
      [
        "Credits",
        "$2,500.00, which is 250,000 credits",
        "For INV-1042. Can't be taken back here.",
      ],
    ]);
    expect(
      panel.getByText(
        "AutoGPT sends the buyer nothing about the plan. You get a message to send.",
      ),
    ).toBeDefined();
    expect(sent).toEqual([]);
    press(panel, "Set up Acme");

    const receipt = await findDialog(
      `Saved. Acme waits for ${EMAIL} to sign up.`,
    );
    expect(sent).toEqual([
      { ...UNCHANGED, about, email: EMAIL, create_another: false },
    ]);
    expect(
      receipt.getByText(
        "Saved today at 2:14 PM by Dana. Its row stays in the list and turns to Active when they have their plan.",
      ),
    ).toBeDefined();
    expect(
      receipt.getByText(/Your AutoGPT Team plan is ready: 15 seats/),
    ).toBeDefined();
    expect(receipt.getByText("$2,500.00 for INV-1042")).toBeDefined();
    expect(
      screen
        .getByRole("tab", { name: "Waiting 1", hidden: true })
        .getAttribute("aria-selected"),
    ).toBe("true");
  });

  it("asks whose account it is, for every account that has the address", async () => {
    accounts({ email: EMAIL, organizations: [{ ...OWN, plan: GIVEN.plan }] });
    const sent = saving({
      body: { organization: GIVEN, organization_created: true },
    });
    waiting(() => []);
    const panel = await openPanel();
    check(panel, ` ${EMAIL.toUpperCase()} `);
    expect(
      await panel.findByText("Is this the buyer's account?"),
    ).toBeDefined();
    expect(panel.getByText("Mar 4, 2025")).toBeDefined();
    expect(panel.getByText("Owns Acme Cleaning")).toBeDefined();
    expect(panel.queryByRole("button", { name: "Continue" })).toBeNull();
    press(panel, "Yes, it's theirs");
    expect(
      step("Buyer").getByText(`${EMAIL} · their account, made Mar 4, 2025`),
    ).toBeDefined();
    await fillIn(panel);
    press(panel, "Review");
    expect(
      panel.getByText(`May be created at once, with ${EMAIL} as its owner.`),
    ).toBeDefined();
    expect(
      panel.getByText(
        "For INV-1042. May go in at once, and can't be taken back here.",
      ),
    ).toBeDefined();
    press(panel, "Set up Acme");

    const receipt = await findDialog(`Acme is ready for ${EMAIL}`);
    expect(sent[0]).toMatchObject({
      email: EMAIL,
      confirmed_account_id: "user-1",
    });
    expect(
      receipt.getByText(
        "It was created with its plan, seats and credits. Saved today at 2:14 PM by Dana.",
      ),
    ).toBeDefined();
    expect(receipt.getByText(/Home asks who is joining you\./)).toBeDefined();
  });

  it("says that an account which hasn't verified the address waits, and doesn't ask about its organizations", async () => {
    accounts({ email: EMAIL, emailVerified: false, organizations: [OWN] });
    waiting(() => []);
    const panel = await openPanel();
    check(panel);
    fireEvent.click(
      await panel.findByRole("button", { name: "Yes, it's theirs" }),
    );
    expect(
      step("Buyer").getByText(
        `${EMAIL} · their account, not verified yet, so it waits`,
      ),
    ).toBeDefined();
    expect(panel.queryByText("Which organization?")).toBeNull();
    await fillIn(panel);
    press(panel, "Review");
    expect(
      panel.getByText(
        "Their account. It waits until they verify this address.",
      ),
    ).toBeDefined();
  });

  it("asks which of their organizations it is for, and needs an answer", async () => {
    accounts({
      email: EMAIL,
      organizations: [OWN, { ...OWN, org_id: "org-two", name: "Acme Two" }],
    });
    const sent = saving({
      body: {
        organization: GIVEN,
        organization_created: false,
        credits_skipped: true,
      },
    });
    waiting(() => []);
    const panel = await openPanel();
    check(panel);
    fireEvent.click(
      await panel.findByRole("button", { name: "Yes, it's theirs" }),
    );
    expect(
      panel.getByText("They already made two that have no plan."),
    ).toBeDefined();
    await fillIn(panel, null);
    const review = panel.getByRole("button", { name: "Review" });
    expect(review).toHaveProperty("disabled", true);
    fireEvent.click(panel.getByRole("radio", { name: /^A new one/ }));
    expect(review).toHaveProperty("disabled", true);
    type(panel, "Organization", "Acme Three");
    expect(review).toHaveProperty("disabled", false);
    fireEvent.click(panel.getByRole("radio", { name: /^Acme Two/ }));
    press(panel, "Review");
    expect(
      panel.getByText("It has no plan yet. This one may go on it at once."),
    ).toBeDefined();
    press(panel, "Set up Acme Two");

    const receipt = await findDialog(`Acme is ready for ${EMAIL}`);
    expect(sent[0]).toMatchObject({
      organization_id: "org-two",
      organization_name: null,
      create_another: false,
    });
    // The invoice was used there before, so nothing says credits went in.
    expect(
      receipt.getByText(
        /^It has its plan and seats\. No credits were added: INV-1042 was already used there\./,
      ),
    ).toBeDefined();
    expect(receipt.getByText("None")).toBeDefined();
    expect(
      receipt.getByText(/the Team plan and 15 seats, through/),
    ).toBeDefined();
  });

  it("says that the plan went on one they had made, and doesn't promise a welcome there", async () => {
    accounts({ email: EMAIL });
    saving({ body: { organization: GIVEN, organization_created: false } });
    waiting(() => []);
    const panel = await openPanel();
    check(panel);
    fireEvent.click(
      await panel.findByRole("button", { name: "Yes, it's theirs" }),
    );
    await fillIn(panel);
    press(panel, "Review");
    press(panel, "Set up Acme");

    const receipt = await findDialog(`Acme is ready for ${EMAIL}`);
    expect(
      receipt.getByText(
        "They had already created it without a plan, so the plan, seats and credits went there. Saved today at 2:14 PM by Dana.",
      ),
    ).toBeDefined();
    expect(receipt.queryByText(/Home asks who is joining you/)).toBeNull();
  });

  // A last day is one UTC day, for staff ahead of UTC and behind it.
  it.each(["Pacific/Kiritimati", "Pacific/Pago_Pago"])(
    "saves and shows the day that was chosen in %s",
    async (timeZone) => {
      vi.stubEnv("TZ", timeZone);
      try {
        accounts();
        const sent = saving({ body: { pending: SETUP } });
        waiting(() => (sent.length ? [SETUP] : []));
        const panel = await openPanel();
        await goToReview(panel);
        expect(panel.getByText("Jun 30, 2027")).toBeDefined();
        expect(panel.getByText("189 days from today.")).toBeDefined();
        press(panel, "Set up Acme");

        const receipt = await findDialog(/^Saved\. Acme waits/);
        expect(sent[0]).toMatchObject({ ends_at: "2027-07-01T00:00:00.000Z" });
        expect(receipt.getByText("Jun 30, 2027")).toBeDefined();
        expect(receipt.getByText(/through Jun 30, 2027/)).toBeDefined();
        press(receipt, "Change it");
        const change = await findDialog("Change this setup");
        expect(change.getByLabelText("Last day")).toHaveProperty(
          "value",
          "2027-06-30",
        );
      } finally {
        vi.unstubAllEnvs();
      }
    },
  );

  it("moves the focus into the step that opens", async () => {
    accounts();
    waiting(() => []);
    const panel = await openPanel();
    await goToReview(panel);

    expect(document.activeElement).toBe(
      screen.getByRole("region", { name: "Review" }),
    );
    press(panel, "Change Plan");
    expect(document.activeElement).toBe(
      screen.getByRole("region", { name: "Plan" }),
    );
  });

  it("shows the setup that waits for the address already, instead of a second one", async () => {
    accounts();
    waiting(() => [SETUP]);
    render(<TeamCustomers />);
    await findRow("Acme");
    fireEvent.click(screen.getByRole("button", { name: "Set up a customer" }));
    const panel = await findDialog("Set up a customer");
    check(panel);
    expect(
      await panel.findByText(/A setup for this address is already waiting/),
    ).toBeDefined();
    expect(
      await panel.findByRole("button", { name: "Continue" }),
    ).toHaveProperty("disabled", true);
    press(panel, "Show that setup");

    expect(await findDialog("Acme")).toBeDefined();
  });

  it("gives the server's own reason when an address can't be checked", async () => {
    const detail =
      "More than one account signs in with this address, in different capitals, so nothing says which one is the customer's.";
    server.use(
      http.post(
        `${SETUPS}/check-address`,
        answers({ status: 409, body: { detail, code: "several_accounts" } })
          .handler,
      ),
    );
    waiting(() => []);
    const panel = await openPanel();
    check(panel);

    expect(await panel.findByText(detail)).toBeDefined();
    expect(panel.queryByRole("button", { name: "Continue" })).toBeNull();
    expect(panel.queryByRole("button", { name: "Try again" })).toBeNull();
  });

  it("says when the address couldn't be checked, and what is wrong with a banned account", async () => {
    accounts({ email: EMAIL, banned: true });
    server.use(
      http.get(
        "*/api/admin/org-plans/orgs",
        answers({ status: 500, body: { detail: "Down" } }, { body: [] })
          .handler,
      ),
    );
    waiting(() => []);
    const panel = await openPanel();
    check(panel);
    expect(
      await panel.findByText("Couldn't check this address."),
    ).toBeDefined();
    expect(panel.queryByRole("button", { name: "Continue" })).toBeNull();
    press(panel, "Try again");
    expect(
      await panel.findByText(
        "This account is banned, so nothing is given while it is.",
      ),
    ).toBeDefined();
    press(panel, "Yes, it's theirs");
    expect(
      step("Buyer").getByText(
        `${EMAIL} · their account, banned, so nothing is given while it is`,
      ),
    ).toBeDefined();
  });

  it("names each mistake under its field, and doesn't go on with one", async () => {
    accounts();
    waiting(() => []);
    const panel = await openPanel();
    check(panel);
    fireEvent.click(await panel.findByRole("button", { name: "Continue" }));
    await fillIn(panel);
    const review = panel.getByRole("button", { name: "Review" });
    expect(review).toHaveProperty("disabled", false);
    for (const [label, value, problem] of [
      ["Seats", "0", "Enter a whole number from 1 to 100,000."],
      ["Last day", "", "Choose the last day, or tick No last day."],
      ["Last day", "2026-12-22", "The plan's last day has already passed"],
      ["Invoice", "", "Credits need the invoice they're for."],
      [
        "Credits ($)",
        "",
        "Enter the credits this invoice paid for, or clear the invoice.",
      ],
      ["Credits ($)", "0", "Enter from $0.01 to $1,000,000.00."],
    ]) {
      const field = panel.getByLabelText<HTMLInputElement>(label);
      const before = label === "Credits ($)" ? "2500" : field.value;
      type(panel, label, value);
      fireEvent.blur(field);
      expect(panel.getByText(problem)).toBeDefined();
      expect(review).toHaveProperty("disabled", true);
      type(panel, label, before);
      expect(panel.queryByText(problem)).toBeNull();
    }
    type(panel, "Last day", "");
    fireEvent.click(panel.getByRole("checkbox", { name: "No last day" }));
    type(panel, "Credits ($)", "");
    type(panel, "Invoice", "");
    expect(review).toHaveProperty("disabled", false);
    press(panel, "Review");
    expect(lines(panel).at(-1)).toEqual(["Credits", "None"]);
    expect(
      panel.getByText("The plan lasts until someone cancels it."),
    ).toBeDefined();
  });

  const USED =
    "This payment reference was already used: its credits went to Pinecrest.";

  it.each([
    ["invoice_used", USED, "Plan"],
    ["last_day_passed", "The plan's last day has already passed", "Plan"],
    ["owns_that_name", "This account already owns Acme, with a plan.", "Plan"],
    [
      "owns_one_with_a_plan",
      "This account owns Pinecrest, which already has a plan.",
      "Plan",
    ],
    ["several_accounts", "More than one account signs in with it.", "Buyer"],
    // By the code alone: the words can change, or hold a company's name.
    ["organization_unavailable", "This account is being erased.", "Plan"],
    ["a_newer_code", "Something new that no step knows.", "Review"],
    [undefined, USED, "Review"],
  ])("opens the step that %s is about", async (code, detail, name) => {
    accounts();
    saving({ status: 409, body: { detail, code } });
    waiting(() => []);
    const panel = await openPanel();
    await goToReview(panel);
    press(panel, "Set up Acme");

    // The field is called "Invoice" here.
    const why = detail.replace("payment reference", "invoice");
    expect(await panel.findByText(why)).toBeDefined();
    expect(step(name).getByText(why)).toBeDefined();
    // Nothing that was typed is lost.
    if (name === "Buyer") press(panel, "Continue");
    if (name === "Review") press(panel, "Change Plan");
    expect(panel.getByLabelText("Seats")).toHaveProperty("value", "15");
    expect(screen.queryByText(/^Saved/)).toBeNull();
  });

  it("opens the address for a character that it can't have", async () => {
    accounts();
    saving({
      status: 422,
      body: {
        detail: [
          {
            type: "character_in_address",
            loc: ["body", "email"],
            msg: "Value error, email has a character that isn't a plain letter.",
          },
        ],
      },
    });
    waiting(() => []);
    const panel = await openPanel();
    await goToReview(panel);
    press(panel, "Set up Acme");

    expect(
      await step("Buyer").findByText(
        "Email has a character that isn't a plain letter.",
      ),
    ).toBeDefined();
  });

  it.each([
    ["Invoice", USED, "invoice_used"],
    ["Last day", "The plan's last day has already passed", "last_day_passed"],
  ])(
    "puts a refusal under the field it is about: %s",
    async (label, detail, code) => {
      accounts();
      saving({ status: 409, body: { detail, code } });
      waiting(() => []);
      const panel = await openPanel();
      await goToReview(panel);
      press(panel, "Set up Acme");

      const why = detail.replace("payment reference", "invoice");
      const field = await panel.findByLabelText(label);
      await waitFor(() => expect(document.activeElement).toBe(field));
      expect(field.closest('[data-slot="input"]')?.textContent).toContain(why);
      expect(panel.queryByRole("alert")).toBeNull();
      type(panel, label, label === "Invoice" ? "INV-1043" : "2027-07-31");
      expect(panel.queryByText(why)).toBeNull();
    },
  );

  it("checks the address again when the account changed meanwhile", async () => {
    const checked = accounts();
    saving({
      status: 409,
      body: {
        detail:
          "The account that signs in with this address changed meanwhile, so nothing was saved. Save it again to check the account it is now.",
        code: "account_changed",
      },
    });
    waiting(() => []);
    const panel = await openPanel();
    await goToReview(panel);
    press(panel, "Set up Acme");

    expect(await panel.findByText(/changed meanwhile/)).toBeDefined();
    await waitFor(() => expect(checked).toEqual([EMAIL, EMAIL]));
  });

  it("forgets the organizations of the account before when it checks the address again", async () => {
    accounts();
    saving(
      {
        body: {
          choice: {
            without_plan: [{ id: "org-own", name: "Acme Cleaning" }],
            named: "Acme",
          },
        },
      },
      {
        status: 409,
        body: {
          detail:
            "The account that signs in with this address changed meanwhile, so nothing was saved. Save it again to check the account it is now.",
          code: "account_changed",
        },
      },
    );
    waiting(() => []);
    const panel = await openPanel();
    await goToReview(panel);
    press(panel, "Set up Acme");
    fireEvent.click(
      await panel.findByRole("radio", { name: /^Acme Cleaning/ }),
    );
    press(panel, "Review");
    press(panel, "Set up Acme Cleaning");

    await panel.findByText(/changed meanwhile/);
    fireEvent.click(await panel.findByRole("button", { name: "Continue" }));
    expect(panel.queryByText("Which organization?")).toBeNull();
    expect(panel.getByLabelText("Organization")).toHaveProperty(
      "value",
      "Acme",
    );
  });

  it("shows a refusal, and a setup that waits already, beside the account that the server named", async () => {
    accounts();
    const erased =
      "This account is being erased, so nothing was saved. Save it again once that is done.";
    const already =
      "A setup for this address is already waiting. Change that one instead.";
    const sent = saving(
      { body: { choice: { account: ACCOUNT } } },
      { status: 409, body: { detail: erased, code: "account_being_erased" } },
      { status: 409, body: { detail: already, code: "setup_already_waiting" } },
    );
    waiting(() => (sent.length > 2 ? [SETUP] : []));
    const panel = await openPanel();
    await goToReview(panel);
    press(panel, "Set up Acme");
    await panel.findByText("Is this the buyer's account?");
    press(panel, "Yes, it's theirs");
    press(panel, "Set up Acme");

    expect(await step("Buyer").findByText(erased)).toBeDefined();
    expect(panel.getByText("A password")).toBeDefined();
    press(panel, "Continue");
    press(panel, "Review");
    press(panel, "Set up Acme");

    fireEvent.click(
      await panel.findByRole("button", { name: "Show that setup" }),
    );
    expect(await findDialog("Acme")).toBeDefined();
  });

  it("describes the account that the server names, and nothing of the one the check found", async () => {
    accounts({
      email: EMAIL,
      id: "user-old",
      organizations: [{ ...OWN, owner_user_id: "user-old" }],
    });
    const sent = saving(
      { body: { choice: { account: { ...ACCOUNT, id: "user-new" } } } },
      { body: { pending: SETUP } },
    );
    waiting(() => []);
    const panel = await openPanel();
    check(panel);
    fireEvent.click(
      await panel.findByRole("button", { name: "Yes, it's theirs" }),
    );
    fireEvent.click(panel.getByRole("radio", { name: /^Acme Cleaning/ }));
    await fillIn(panel, null);
    press(panel, "Review");
    press(panel, "Set up Acme Cleaning");

    await panel.findByText("A password");
    expect(panel.queryByText("Owns Acme Cleaning")).toBeNull();
    press(panel, "Yes, it's theirs");
    expect(
      step("Buyer").getByText(`${EMAIL} · their account, made Mar 4, 2025`),
    ).toBeDefined();
    expect(lines(panel).slice(0, 2)).toEqual([
      ["For", EMAIL, "Their account, made Mar 4, 2025."],
      [
        "Organization",
        "They name it",
        "The plan goes on the organization they made, or waits for the one they create.",
      ],
    ]);
    press(panel, "Set up this customer");
    await findDialog(/^Saved\. Acme waits/);
    expect(sent[1]).toMatchObject({
      confirmed_account_id: "user-new",
      organization_id: null,
      organization_name: null,
    });
  });

  it.each([
    ["that the check found", [{ email: EMAIL }], []],
    ["that the server named", [], [{ body: { choice: { account: ACCOUNT } } }]],
  ])(
    "forgets that an account is theirs when the address changes: one %s",
    async (_, known, before) => {
      accounts(...known);
      const sent = saving(...before, { body: { pending: SETUP } });
      waiting(() => []);
      const panel = await openPanel();
      if (known.length === 0) {
        await goToReview(panel);
        press(panel, "Set up Acme");
      } else {
        check(panel);
      }
      fireEvent.click(
        await panel.findByRole("button", { name: "Yes, it's theirs" }),
      );
      if (known.length > 0) await fillIn(panel);

      press(panel, "Change Buyer");
      type(panel, "Buyer's email", "sam@globex.test");
      expect(panel.queryByText("Mar 4, 2025")).toBeNull();
      if (known.length > 0) {
        // Also when it changes back.
        check(panel);
        await panel.findByText("Is this the buyer's account?");
      }
      check(panel, "sam@globex.test");
      await panel.findByText("No account uses sam@globex.test yet");
      press(panel, "Continue");
      press(panel, "Review");
      press(panel, "Set up Acme");
      await findDialog(/^Saved\. Acme waits/);
      expect(sent.at(-1)).toMatchObject({
        email: "sam@globex.test",
        confirmed_account_id: null,
      });
    },
  );

  it.each([
    [
      "waits",
      { body: { pending: SETUP } },
      `Hello,

Your AutoGPT Team plan is ready: 15 seats, through Jun 30, 2027, with $2,500.00 of credits.

1. Sign up at ${window.location.host} with exactly this address: ${EMAIL}
2. Verify it from the email we send you.

Acme will be there when you sign in, with all of it.

Dana, AutoGPT`,
    ],
    [
      "was given at once",
      { body: { organization: GIVEN, organization_created: true } },
      `Hello,

Your AutoGPT Team plan is ready. Sign in at ${window.location.host} with ${EMAIL}.

Acme is there, with the Team plan, 15 seats and $2,500.00 of credits, through Jun 30, 2027. Home asks who is joining you.

Dana, AutoGPT`,
    ],
  ])("copies the message of a plan that %s", async (_, answer, message) => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
    accounts();
    saving(answer);
    waiting(() => []);
    const panel = await openPanel();
    await goToReview(panel);
    press(panel, "Set up Acme");
    const receipt = await findDialog(/^(Saved\. Acme waits|Acme is ready)/);
    press(receipt, "Copy message");

    await waitFor(() => expect(writeText).toHaveBeenCalledWith(message));
    expect(mockToast).toHaveBeenCalledWith({
      title: `Copied the message for ${EMAIL}`,
      variant: "success",
    });
  });

  it("doesn't call a save that wasn't answered a failure or a success", async () => {
    accounts();
    const sent = saving({ status: 0 });
    waiting(() => []);
    const panel = await openPanel();
    await goToReview(panel);
    press(panel, "Set up Acme");

    expect(
      await panel.findByText(
        "No answer came, so it isn't known whether this was saved. Look for it in the list before you try again.",
      ),
    ).toBeDefined();
    expect(sent).toHaveLength(1);
  });

  it("goes back to whose account it is when the server asks, also of an account the check doesn't see", async () => {
    // It sees nobody, before and after.
    const checked = accounts();
    const sent = saving(
      { body: { choice: { account: ACCOUNT } } },
      {
        body: {
          choice: {
            without_plan: [{ id: "org-own", name: "Acme Cleaning" }],
            named: "Acme",
          },
        },
      },
      { body: { organization: GIVEN, organization_created: true } },
    );
    waiting(() => []);
    const panel = await openPanel();
    await goToReview(panel);
    press(panel, "Set up Acme");

    expect(
      await panel.findByText("Is this the buyer's account?"),
    ).toBeDefined();
    expect(panel.queryByText(/^No account uses/)).toBeNull();
    expect(panel.getByText("A password")).toBeDefined();
    expect(panel.getByText("Aug 9, 2025")).toBeDefined();
    press(panel, "Yes, it's theirs");
    // The sale is read back again, as it now says whose account it is.
    expect(panel.getByText("Their account, made Mar 4, 2025.")).toBeDefined();
    expect(
      panel.getByText(
        "May be created at once if they have verified this address, and otherwise when they sign in.",
      ),
    ).toBeDefined();
    expect(
      panel.getByText(
        "For INV-1042. May go in at once, and can't be taken back here.",
      ),
    ).toBeDefined();
    press(panel, "Set up Acme");
    expect(await panel.findByText("Which organization?")).toBeDefined();
    // The name that was typed is no answer to it.
    expect(panel.getByRole("button", { name: "Review" })).toHaveProperty(
      "disabled",
      true,
    );
    fireEvent.click(panel.getByRole("radio", { name: /^A new one/ }));
    expect(
      panel.getByLabelText("Organization", { selector: "input" }),
    ).toHaveProperty("value", "Acme");
    press(panel, "Review");
    press(panel, "Set up Acme");

    await findDialog(`Acme is ready for ${EMAIL}`);
    expect(sent.map((body) => body.confirmed_account_id)).toEqual([
      null,
      "user-1",
      "user-1",
    ]);
    expect(checked).toEqual([EMAIL]);
    expect(sent[2]).toMatchObject({
      organization_name: "Acme",
      organization_id: null,
      create_another: true,
    });
  });

  it("changes and cancels from the receipt", async () => {
    accounts();
    let isCanceled = false;
    const sent = saving({ body: { pending: SETUP } });
    waiting(() => (sent.length && !isCanceled ? [SETUP] : []));
    server.use(
      http.delete(`${SETUPS}/setup-1`, () => {
        isCanceled = true;
        return new Response(null, { status: 204 });
      }),
    );
    const panel = await openPanel();
    await goToReview(panel);
    press(panel, "Set up Acme");
    const receipt = await findDialog(/^Saved\. Acme waits/);
    press(receipt, "Change it");
    const change = await findDialog("Change this setup");
    fireEvent.click(
      // Not the ✕, which has the same name.
      change.getByText("Close", { selector: '[data-slot="button-label"]' }),
    );
    press(receipt, "Cancel setup");
    press(await findDialog("Cancel this setup?"), "Cancel setup");

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(await screen.findByText(/Nobody is waiting/)).toBeDefined();
  });

  it("offers nothing to do about a setup that has left the list, and says which day it was saved", async () => {
    accounts();
    let isThere = true;
    const sent = saving({ body: { pending: SETUP } });
    waiting(() => (sent.length && isThere ? [SETUP] : []));
    const panel = await openPanel();
    await goToReview(panel);
    press(panel, "Set up Acme");
    const receipt = await findDialog(/^Saved\. Acme waits/);
    await findRowBehind("Acme");

    vi.setSystemTime(new Date("2026-12-24T09:00:00Z"));
    lookAtThePageAgain();
    expect(
      await receipt.findByText(
        "Saved Dec 23 at 2:14 PM by Dana. Its row stays in the list and turns to Active when they have their plan.",
      ),
    ).toBeDefined();
    expect(receipt.getByRole("button", { name: "Change it" })).toBeDefined();

    isThere = false;
    vi.setSystemTime(new Date("2026-12-24T10:00:00Z"));
    lookAtThePageAgain();
    const gone = await findDialog(`Saved, for ${EMAIL}.`);
    expect(
      gone.getByText(
        "Saved Dec 23 at 2:14 PM by Dana. This setup isn't waiting any more: it was applied or canceled.",
      ),
    ).toBeDefined();
    for (const name of ["Change it", "Cancel setup", "Copy message"]) {
      expect(gone.queryByRole("button", { name })).toBeNull();
    }
    expect(gone.queryByText("Something wrong?")).toBeNull();
    expect(gone.getByText("Business, 15 seats")).toBeDefined();
  });
});

function findRowBehind(name: string) {
  return screen.findByRole("button", { name: `Open ${name}`, hidden: true });
}

function lookAtThePageAgain() {
  fireEvent(window, new Event("visibilitychange"));
}
