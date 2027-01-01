import type { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import { server } from "@/mocks/mock-server";
import { fireEvent, render, waitFor } from "@/tests/integrations/test-utils";
import { http } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import {
  accounts,
  ACCOUNT,
  answers,
  findDialog,
  openRecord,
  ORGANIZATION,
  press,
  SETUP,
  SETUPS,
  type,
  waiting,
} from "./setups";

const NEW = "nicholas@acme.example";
const PROVED = `${NEW} has proved this address`;
const MAY =
  "the plan and credits may be given at once. Credits can't be taken back.";
const GIVEN = `${PROVED}, so ${MAY}`;
const WAITS = `${PROVED}, but owns no organization yet. The setup waits until they create one.`;

type Setup = typeof SETUP;
type Account = Omit<Parameters<typeof accounts>[0], "email">;

// Where the setup says that it goes, once it is at the new address.
const NEW_ONE = SETUP;
const ONE_OF_THEIRS = { ...SETUP, organization_id: "org-acme" };
const NOWHERE = { ...SETUP, organization_name: null };

/** One of the new address's account. The page can't see who created it, or
 * that it is archived. */
function owned(name: string, plan: "a plan" | "no plan", org_id = "org-lab") {
  return {
    ...ORGANIZATION,
    org_id,
    name,
    owner_user_id: "user-9",
    plan:
      plan === "a plan" ? { tier: "PRO", seats: 2, status: "active" } : null,
  };
}

const MEMBER = { ...ORGANIZATION, org_id: "org-other", name: "Fernhill" };

async function openFixAddress(
  setup: Setup,
  account?: Account,
  now = () => setup,
) {
  accounts(...(account ? [{ email: NEW, id: "user-9", ...account }] : []));
  waiting(() => [now()]);
  render(<TeamCustomers />);
  press(
    await openRecord(setup.organization_name ?? "No name yet"),
    "Fix the address",
  );
  const dialog = await findDialog("Fix the address");
  type(dialog, "New address", NEW);
  press(dialog, "Check");
  if (account) {
    await dialog.findByText("Is this the buyer's account?");
    // Nothing is said of it before it is known to be the buyer's.
    expect(getSentence(dialog)).toBeNull();
    press(dialog, "Yes, it's theirs");
  }
  await dialog.findByText(/^The setup moves to/);
  return dialog;
}

function getSentence(dialog: Awaited<ReturnType<typeof findDialog>>) {
  const said = dialog.queryAllByText(/proved this address|theirs already/);
  expect(said.length).toBeLessThan(2);
  return said[0]?.textContent ?? null;
}

function moving(...given: Parameters<typeof answers>) {
  const { sent, handler } = answers(...given);
  server.use(http.post(`${SETUPS}/setup-1/move`, handler));
  return sent;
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

describe("what a move to another address gives at once", () => {
  // Read beside place_of and settle in customer_setup_destination.py.
  it.each<[string, Setup, (typeof ORGANIZATION)[], string]>([
    // The server creates the new one.
    ["a new one, who owns none", NEW_ONE, [], GIVEN],
    ["a new one, who is only a member", NEW_ONE, [MEMBER], GIVEN],
    // It asks first which one is meant, if they created that one.
    ["a new one, who owns another", NEW_ONE, [owned("Lab", "no plan")], GIVEN],
    ["a new one, who has a plan", NEW_ONE, [owned("Lab", "a plan")], GIVEN],
    // On that one if they created it, and otherwise refused.
    [
      "a new one, who owns its name",
      NEW_ONE,
      [owned("acme", "no plan")],
      GIVEN,
    ],
    // Refused, unless that one is archived.
    [
      "a new one, whose own has a plan",
      NEW_ONE,
      [owned("Acme", "a plan")],
      GIVEN,
    ],
    // On that one if they created it, and otherwise refused.
    [
      "one that is theirs",
      ONE_OF_THEIRS,
      [owned("Acme", "no plan", "org-acme")],
      GIVEN,
    ],
    // Refused, unless that one is archived.
    [
      "one that is theirs, with a plan",
      ONE_OF_THEIRS,
      [owned("Acme", "a plan", "org-acme")],
      GIVEN,
    ],
    // One of somebody else is dropped, and its name with it.
    ["one not theirs, who owns none", ONE_OF_THEIRS, [], WAITS],
    ["one not theirs, who is only a member", ONE_OF_THEIRS, [MEMBER], WAITS],
    ["no one, who owns none", NOWHERE, [], WAITS],
    // On the only one that fits; it asks among several, and refuses others.
    ["no one, who owns one", NOWHERE, [owned("Lab", "no plan")], GIVEN],
    [
      "no one, who owns two",
      NOWHERE,
      [owned("Lab", "no plan"), owned("Shop", "no plan", "org-shop")],
      GIVEN,
    ],
    ["no one, who has a plan", NOWHERE, [owned("Lab", "a plan")], GIVEN],
  ])("for %s", async (_, setup, organizations, sentence) => {
    const dialog = await openFixAddress(setup, { organizations });
    expect(getSentence(dialog)).toBe(sentence);
  });

  const THEIRS_ALREADY = `If this setup was theirs already, ${MAY}`;
  const STOPPED = `${WAITS} It was stopped, so you may have to give it again too.`;

  type State = Exclude<PendingCustomerSetupState, "ended" | "tier_unknown">;

  // To an account that owns none, for a setup that names a new one, for one
  // that names none, and to an account that hasn't proved the address. The
  // other two states can't be moved, so the dialog doesn't start on them.
  const STATES: Record<State, [string | null, string | null, string | null]> = {
    no_account: [GIVEN, WAITS, null],
    email_not_verified: [GIVEN, WAITS, null],
    // Whoever had it before keeps it without another proof.
    next_sign_in: [GIVEN, WAITS, THEIRS_ALREADY],
    organization: [GIVEN, WAITS, THEIRS_ALREADY],
    organization_unavailable: [GIVEN, WAITS, THEIRS_ALREADY],
    name_taken: [GIVEN, WAITS, THEIRS_ALREADY],
    choice_needed: [GIVEN, WAITS, THEIRS_ALREADY],
    account_unavailable: [GIVEN, WAITS, THEIRS_ALREADY],
    // The stop stays for some of those who have an account.
    access_revoked: [GIVEN, STOPPED, null],
  };

  it.each(
    Object.entries(STATES).flatMap(([state, [named, unnamed, unproved]]) => [
      { state, to: "a new one", setup: NEW_ONE, proved: true, says: named },
      { state, to: "no one", setup: NOWHERE, proved: true, says: unnamed },
      { state, to: "unproved", setup: NEW_ONE, proved: false, says: unproved },
    ]),
  )("in the state $state, $to", async ({ state, setup, proved, says }) => {
    const dialog = await openFixAddress(
      { ...setup, state },
      { emailVerified: proved },
    );
    expect(getSentence(dialog)).toBe(says);
  });

  it.each<[string, Partial<Setup>, Account | undefined, string | null]>([
    ["no account", {}, undefined, null],
    // The card says why.
    ["a banned account", {}, { banned: true }, null],
    ["a closed account", {}, { closed: true }, null],
    [
      "a setup without credits",
      { credits: null, credit_reference: null },
      {},
      `${PROVED}, so the plan may be given at once.`,
    ],
  ])("for %s", async (_, more, account, sentence) => {
    const dialog = await openFixAddress({ ...SETUP, ...more }, account);
    expect(getSentence(dialog)).toBe(sentence);
  });

  it.each([
    [
      { banned: true },
      "This account is banned, so nothing is given while it is.",
    ],
    [
      { closed: true },
      "The owner of this account asked to delete it, so nothing is given while it is closed.",
    ],
  ])(
    "says on the account's card why it gets nothing: %o",
    async (account, why) => {
      const dialog = await openFixAddress(SETUP, account);
      expect(dialog.getByText(why)).toBeDefined();
    },
  );

  it.each([
    ["a new one", NEW_ONE],
    ["one of theirs", ONE_OF_THEIRS],
    ["no one", NOWHERE],
    ["a stopped one", { ...SETUP, state: "access_revoked" }],
  ])("for an account that only the server names, and %s", async (_, setup) => {
    moving({ body: { choice: { account: { ...ACCOUNT, id: "user-7" } } } });
    const dialog = await openFixAddress(setup);
    press(dialog, "Move it");
    await dialog.findByText("Is this the buyer's account?");
    expect(getSentence(dialog)).toBe(
      `If they have proved this address, ${MAY}`,
    );
  });

  it("for a name that staff type after a refusal", async () => {
    moving({
      status: 409,
      body: { detail: "Give a name.", code: "owns_one_with_a_plan" },
    });
    // It was theirs already, and they left the only one that they had.
    const dialog = await openFixAddress(NOWHERE, {});
    expect(getSentence(dialog)).toBe(WAITS);
    press(dialog, "Move it");
    await dialog.findByLabelText("Organization");
    type(dialog, "Organization", "Acme Bakery");
    expect(getSentence(dialog)).toBe(GIVEN);
  });

  it("for the one that staff choose among theirs", async () => {
    const lab = { id: "org-lab", name: "Lab" };
    moving({ body: { choice: { without_plan: [lab], named: null } } });
    // They made it after the check.
    const dialog = await openFixAddress(NOWHERE, {});
    press(dialog, "Move it");
    await dialog.findByText("Which organization?");
    fireEvent.click(dialog.getByRole("radio", { name: /^Lab/ }));
    expect(getSentence(dialog)).toBe(GIVEN);
  });

  // Found out after a try that wasn't answered.
  it.each([
    ["it is at that address", { email: NEW }],
    ["its last day has passed", { ends_at: "2026-12-01T00:00:00Z" }],
    ["its plan isn't known to this page", { tier: null }],
  ])("is nothing any more once %s", async (_, change) => {
    const sent = moving({ status: 0 });
    const dialog = await openFixAddress(SETUP, {}, () =>
      sent.length > 0 ? { ...SETUP, ...change } : SETUP,
    );
    expect(getSentence(dialog)).toBe(GIVEN);
    press(dialog, "Move it");
    await dialog.findByText(/^No answer came/);
    await waitFor(() => expect(getSentence(dialog)).toBeNull());
  });
});
