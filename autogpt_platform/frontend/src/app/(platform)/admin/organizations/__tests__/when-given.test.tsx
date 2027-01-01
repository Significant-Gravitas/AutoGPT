import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import { http } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import {
  accounts,
  ACCOUNT,
  answers,
  EMAIL,
  findDialog,
  findRow,
  ORGANIZATION,
  press,
  SETUP,
  SETUPS,
  type,
  waiting,
} from "./setups";

type Known = Omit<Parameters<typeof accounts>[0], "email">;
type Dialog = Awaited<ReturnType<typeof findDialog>>;

const PLAN = { tier: "PRO", seats: 2, status: "active" };

function owned(name: string, plan: typeof PLAN | null = null) {
  return { ...ORGANIZATION, org_id: `org-${name}`, name, plan };
}

const BANNED = "This account is banned, so nothing is given while it is.";
const CLOSED =
  "The owner of this account asked to delete it, so nothing is given while it is closed.";

/** The account with the address, or null for none. */
function know(account: Known | null) {
  accounts(...(account ? [{ email: EMAIL, ...account }] : []));
}

beforeEach(() => {
  vi.useFakeTimers({
    now: new Date("2026-12-23T15:00:00Z"),
    toFake: ["Date"],
  });
});

afterEach(() => {
  vi.useRealTimers();
});

describe("Setting up a customer", () => {
  async function review(account: Known | null, name: string | null) {
    know(account);
    waiting(() => []);
    render(<TeamCustomers />);
    fireEvent.click(screen.getByRole("button", { name: "Set up a customer" }));
    const panel = await findDialog("Set up a customer");
    type(panel, "Buyer's email", EMAIL);
    press(panel, "Check");
    fireEvent.click(
      await panel.findByRole("button", {
        name: account ? "Yes, it's theirs" : "Continue",
      }),
    );
    const one = panel.queryByRole("radio", { name: /^Lab/ });
    if (one) fireEvent.click(one);
    else if (name) type(panel, "Organization", name);
    fireEvent.click(panel.getByRole("combobox", { name: "Tier" }));
    fireEvent.click(await screen.findByRole("option", { name: "Business" }));
    type(panel, "Seats", "15");
    type(panel, "Last day", "2027-06-30");
    type(panel, "Credits ($)", "2500");
    type(panel, "Invoice", "INV-1042");
    press(panel, "Review");
    return panel;
  }

  function getNote(panel: Dialog, term: string) {
    const line = panel
      .getAllByRole("term")
      .find(({ textContent }) => textContent === term);
    return line?.nextElementSibling?.lastElementChild?.textContent;
  }

  const MAY = `May be created at once, with ${EMAIL} as its owner.`;
  const LATER = "Created for them when they sign in.";
  const THEIRS = "The plan waits for the organization they create.";
  const CREDITS_MAY =
    "For INV-1042. May go in at once, and can't be taken back here.";
  const CREDITS = "For INV-1042. Can't be taken back here.";
  const MADE = "Their account, made Mar 4, 2025.";

  it.each<[string, Known | null, string | null, string, string, string]>([
    ["who has proved the address", {}, "Acme", MADE, MAY, CREDITS_MAY],
    // The server refuses it, unless that one is archived.
    [
      "who owns one of that name",
      { organizations: [owned("Acme", PLAN)] },
      "Acme",
      MADE,
      MAY,
      CREDITS_MAY,
    ],
    // It goes on that one if they created it, and otherwise is refused.
    [
      "for one of theirs",
      { organizations: [owned("Lab")] },
      null,
      MADE,
      "It has no plan yet. This one may go on it at once.",
      CREDITS_MAY,
    ],
    ["who names it", {}, null, MADE, THEIRS, CREDITS],
    // The server asks for a name.
    [
      "who names it, and owns one with a plan",
      { organizations: [owned("Lab", PLAN)] },
      null,
      MADE,
      "They have an organization with a plan already, so this one may need a name.",
      CREDITS,
    ],
    [
      "who names it, and is banned",
      { banned: true },
      null,
      BANNED,
      "Nothing is given while the account is banned.",
      CREDITS,
    ],
    [
      "who names it, and whose account is closed",
      { closed: true },
      null,
      CLOSED,
      "Nothing is given while the account is closed.",
      CREDITS,
    ],
    [
      "who hasn't proved the address",
      { emailVerified: false },
      "Acme",
      "Their account. It waits until they verify this address.",
      LATER,
      CREDITS,
    ],
    [
      "without an account",
      null,
      "Acme",
      "No account yet. It waits until they sign up with this address and verify it.",
      LATER,
      CREDITS,
    ],
    [
      "who is banned",
      { banned: true },
      "Acme",
      BANNED,
      "Not created while the account is banned.",
      CREDITS,
    ],
    [
      "whose account is closed",
      { closed: true },
      "Acme",
      CLOSED,
      "Not created while the account is closed.",
      CREDITS,
    ],
    [
      "whose account is closed, for one of theirs",
      { closed: true, organizations: [owned("Lab")] },
      null,
      CLOSED,
      "It has no plan yet.",
      CREDITS,
    ],
  ])(
    "says what a buyer gets at once: one %s",
    async (_, account, name, whose, organization, credits) => {
      const panel = await review(account, name);
      expect(getNote(panel, "For")).toBe(whose);
      expect(getNote(panel, "Organization")).toBe(organization);
      expect(getNote(panel, "Credits")).toBe(credits);
    },
  );

  it("says on the folded line that nothing is given to a closed account", async () => {
    await review({ closed: true }, "Acme");
    expect(
      within(screen.getByRole("region", { name: "Buyer" })).getByText(
        `${EMAIL} · their account, closed, so nothing is given while it is`,
      ),
    ).toBeDefined();
  });
});

describe("Saving a waiting setup again", () => {
  const NAMED = {};
  const CHOSEN = { organization_id: "org-Acme" };
  const UNNAMED = { organization_name: null };
  const BACK = "It goes back to waiting: Acme starts when they";

  const CASES: [string, object, Known | null, string, boolean][] = [
    [
      "a new one",
      NAMED,
      {},
      "Acme may be created at once, with everything above.",
      true,
    ],
    [
      "a new one, whose name they use",
      NAMED,
      { organizations: [owned("acme")] },
      "They have an organization called Acme already, so this may need another name next.",
      true,
    ],
    [
      "one of theirs",
      CHOSEN,
      { organizations: [owned("Acme")] },
      "Acme may get its plan at once, with everything above.",
      true,
    ],
    [
      "no one, who owns none",
      UNNAMED,
      {},
      "The plan waits for the organization they create.",
      true,
    ],
    [
      "no one, who owns one",
      UNNAMED,
      { organizations: [owned("Lab")] },
      "Lab may get its plan at once, with everything above.",
      true,
    ],
    [
      "no one, who owns two",
      UNNAMED,
      { organizations: [owned("Lab"), owned("Shop")] },
      "You may be asked which of their organizations it is for.",
      true,
    ],
    [
      "no one, who has a plan",
      UNNAMED,
      { organizations: [owned("Lab", PLAN)] },
      "The plan waits for the organization they create.",
      true,
    ],
    // The account that had it before can have another address by now.
    [
      "no account",
      NAMED,
      null,
      `${BACK} sign up and verify this address. If somebody had it already, it may be given at once.`,
      false,
    ],
    [
      "an address not proved",
      NAMED,
      { emailVerified: false },
      `${BACK} verify this address. If they had it already, it may be given at once.`,
      false,
    ],
    ["a banned account", NAMED, { banned: true }, BANNED, false],
    ["a closed account", NAMED, { closed: true }, CLOSED, false],
  ];

  async function openFix(state: string, fix: string, rest: object) {
    const setup = { ...SETUP, state, ...rest };
    waiting(() => [setup]);
    render(<TeamCustomers />);
    const row = await findRow(setup.organization_name ?? "No name yet");
    fireEvent.click(row.getAllByRole("button", { name: fix })[0]);
  }

  it.each(CASES)(
    "'Give it again' says what follows for %s",
    async (_, rest, account, sentence, isTheirs) => {
      know(account);
      await openFix("access_revoked", "Give it again", rest);
      const dialog = await findDialog(/^Give .* its plan again\?$/);
      expect(await dialog.findByText(sentence)).toBeDefined();
      expect(
        dialog.queryByText("Organizations turn back on for them.") !== null,
      ).toBe(isTheirs);
    },
  );

  it.each(CASES)(
    "'Move the last day' says what follows for %s",
    async (_, rest, account, sentence, isTheirs) => {
      know(account);
      await openFix("ended", "Change last day", {
        ends_at: "2026-12-01T00:00:00Z",
        ...rest,
      });
      const dialog = await findDialog(/^Move .* last day$/);
      expect(
        await dialog.findByText(
          isTheirs ? `They have signed up. ${sentence}` : sentence,
        ),
      ).toBeDefined();
    },
  );

  it("promises nothing of an account that only the server names", async () => {
    know({});
    const { handler } = answers({
      body: { choice: { account: { ...ACCOUNT, id: "user-7" } } },
    });
    server.use(http.put(`${SETUPS}/setup-1`, handler));
    await openFix("access_revoked", "Give it again", NAMED);
    const dialog = await findDialog("Give Acme its plan again?");
    await dialog.findByText("Organizations turn back on for them.");
    press(dialog, "Give it again");

    await dialog.findByText("Is this the buyer's account?");
    expect(
      dialog.getByText(
        "If they have signed up and verified their address, it may be given at once. Otherwise it goes back to waiting.",
      ),
    ).toBeDefined();
    expect(
      dialog.queryByText("Organizations turn back on for them."),
    ).toBeNull();
  });
});
