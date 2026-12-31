import { server } from "@/mocks/mock-server";
import { fireEvent, render, waitFor } from "@/tests/integrations/test-utils";
import { http } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import {
  ACCOUNT,
  accounts,
  answers,
  EMAIL,
  findDialog,
  findRow,
  ORGANIZATION,
  press,
  SETUP,
  SETUPS,
  type,
  UNCHANGED,
  waiting,
  expectPrivate,
} from "./setups";

const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: expectPrivate(mockToast) }),
}));

const GIVEN = {
  body: { organization: ORGANIZATION, organization_created: true },
};
const PLANNED = { tier: "PRO", seats: 2, status: "active", in_effect: true };

function owned(name: string, plan: Record<string, unknown> | null = null) {
  return {
    ...ORGANIZATION,
    org_id: `org-${name.toLowerCase().replace(/\s/g, "-")}`,
    name,
    plan,
  };
}

async function openFix(state: string, fix: string, rest = {}) {
  const setup = { ...SETUP, state, ...rest };
  waiting(() => [setup]);
  render(<TeamCustomers />);
  const row = await findRow(setup.organization_name ?? "No name yet");
  fireEvent.click(row.getAllByRole("button", { name: fix })[0]);
}

function saving(...given: Parameters<typeof answers>) {
  const { sent, handler } = answers(...given);
  server.use(http.put(`${SETUPS}/setup-1`, handler));
  return sent;
}

beforeEach(() => {
  mockToast.mockReset();
  vi.useFakeTimers({
    now: new Date("2026-12-23T15:00:00Z"),
    toFake: ["Date"],
  });
});

afterEach(() => {
  vi.useRealTimers();
});

describe("Fixing a stuck setup", () => {
  it("gives a taken name another one, with everything else as it was", async () => {
    const sent = saving(GIVEN);
    await openFix("name_taken", "Rename");
    const dialog = await findDialog("Another name for Acme");
    expect(
      dialog.getByText(/^Business · 15 seats · through Jun 30, 2027/)
        .textContent,
    ).toBe(
      "Business · 15 seats · through Jun 30, 2027 · $2,500.00 for INV-1042",
    );
    expect(
      dialog.getByText(
        "May be created at once, with everything above. The $2,500.00 can't be taken back here.",
      ),
    ).toBeDefined();
    expect(
      dialog.getByRole("button", { name: "Create organization" }),
    ).toHaveProperty("disabled", true);
    type(dialog, "Organization", "Acme Group");
    press(dialog, "Create Acme Group");

    const receipt = await findDialog(`Acme is ready for ${EMAIL}`);
    expect(sent).toEqual([
      { ...UNCHANGED, organization_name: "Acme Group", create_another: true },
    ]);
    expect(
      receipt.getByText(/^It was created with its plan, seats and credits\./),
    ).toBeDefined();
  });

  it("offers theirs that have no plan without saving anything, and sends the one that is chosen", async () => {
    accounts({
      email: EMAIL,
      organizations: [
        owned("Redbrick"),
        owned("Redbrick Homes"),
        owned("Redbrick Labs", PLANNED),
        { ...owned("Not theirs"), owner_user_id: "user-9" },
      ],
    });
    const sent = saving(GIVEN);
    await openFix("choice_needed", "Choose", { organization_name: null });
    const dialog = await findDialog("Which one gets this customer's plan?");
    fireEvent.click(
      await dialog.findByRole("radio", { name: /^Redbrick Homes/ }),
    );
    expect(
      dialog
        .getAllByRole("radio")
        .map((radio) => radio.closest("label")?.textContent),
    ).toEqual([
      "RedbrickThey made this one. It has no plan.",
      "Redbrick HomesThey made this one too. It has no plan.",
      "A new oneThey keep what they have, and get another.",
    ]);
    expect(sent).toEqual([]);
    press(dialog, "Give it to Redbrick Homes");

    await findDialog(`Acme is ready for ${EMAIL}`);
    expect(sent).toEqual([
      {
        ...UNCHANGED,
        organization_id: "org-redbrick-homes",
        organization_name: null,
      },
    ]);
  });

  it("needs a name for a new one while they own another, which the plan would go on otherwise", async () => {
    accounts({ email: EMAIL, organizations: [owned("Corvid Studio")] });
    const sent = saving(GIVEN);
    await openFix("organization_unavailable", "Choose another", {
      organization_id: "org-gone",
      organization_name: "Corvid Labs",
    });
    const dialog = await findDialog("Where does Corvid Labs' plan go?");
    expect(
      dialog.getByText(
        "Corvid Labs has a plan now, or isn't theirs any more, so this can't go on it.",
      ),
    ).toBeDefined();
    fireEvent.click(await dialog.findByRole("radio", { name: /^A new one/ }));
    expect(dialog.getByRole("button", { name: "Choose" })).toHaveProperty(
      "disabled",
      true,
    );
    type(dialog, "Organization", "Corvid Two");
    press(dialog, "Create Corvid Two");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({
      organization_id: null,
      organization_name: "Corvid Two",
      create_another: true,
    });
  });

  it("can leave the name to a buyer who owns none", async () => {
    accounts({ email: EMAIL });
    const sent = saving({ body: { pending: SETUP } });
    await openFix("organization_unavailable", "Choose another", {
      organization_id: "org-gone",
      organization_name: null,
    });
    const dialog = await findDialog("Where does this customer's plan go?");
    fireEvent.click(
      await dialog.findByRole("radio", {
        name: "A new one You name it, or leave it to them.",
      }),
    );
    press(dialog, "Leave it to them");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({
      organization_id: null,
      organization_name: null,
      create_another: false,
    });
  });

  it("moves a last day that passed, to one that hasn't", async () => {
    accounts();
    const sent = saving({ body: { pending: SETUP } });
    await openFix("ended", "Change last day", {
      ends_at: "2026-12-01T00:00:00Z",
    });
    const dialog = await findDialog("Move Acme's last day");
    expect(dialog.getByText("Nov 30, 2026")).toBeDefined();
    expect(dialog.getByText("Passed 23 days ago")).toBeDefined();
    expect(
      await dialog.findByText(
        "It goes back to waiting: Acme starts when they sign up and verify this address. If somebody had it already, it may be given at once.",
      ),
    ).toBeDefined();
    type(dialog, "Last day", "2026-12-22");
    expect(
      dialog.getByText("The plan's last day has already passed"),
    ).toBeDefined();
    expect(
      dialog.getByRole("button", { name: "Move the last day" }),
    ).toHaveProperty("disabled", true);
    type(dialog, "Last day", "2027-11-30");
    press(dialog, "Move it to Nov 30, 2027");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toEqual({
      ...UNCHANGED,
      ends_at: "2027-12-01T00:00:00.000Z",
    });
  });

  it("says that a buyer who signed up meanwhile may get it at once", async () => {
    accounts({ email: EMAIL });
    await openFix("ended", "Change last day", {
      ends_at: "2026-12-01T00:00:00Z",
    });
    const dialog = await findDialog("Move Acme's last day");

    expect(
      await dialog.findByText(
        "They have signed up. Acme may be created at once, with everything above.",
      ),
    ).toBeDefined();
  });

  it("doesn't promise an organization whose name they use by now", async () => {
    accounts({ email: EMAIL, organizations: [owned("ACME", PLANNED)] });
    await openFix("ended", "Change last day", {
      ends_at: "2026-12-01T00:00:00Z",
    });
    const dialog = await findDialog("Move Acme's last day");

    expect(
      await dialog.findByText(
        "They have signed up. They have an organization called Acme already, so this may need another name next.",
      ),
    ).toBeDefined();
  });

  it("gives a setup again as it is", async () => {
    accounts({ email: EMAIL });
    const sent = saving(GIVEN);
    await openFix("access_revoked", "Give it again");
    const dialog = await findDialog("Give Acme its plan again?");
    expect(
      await dialog.findByText("Organizations turn back on for them."),
    ).toBeDefined();
    expect(
      dialog.getByText("Acme may be created at once, with everything above."),
    ).toBeDefined();
    expect(
      dialog.getByText("The $2,500.00 can't be taken back here."),
    ).toBeDefined();
    press(dialog, "Give it again");

    await waitFor(() => expect(sent).toEqual([UNCHANGED]));
  });

  it("asks whose account it is when the server does, and sends the answer with the same terms", async () => {
    accounts({ email: EMAIL });
    const sent = saving(
      { body: { choice: { account: ACCOUNT } } },
      {
        body: {
          choice: {
            without_plan: [{ id: "org-old", name: "Acme Old" }],
            named: "Acme",
          },
        },
      },
      GIVEN,
    );
    await openFix("access_revoked", "Give it again");
    const dialog = await findDialog("Give Acme its plan again?");
    await dialog.findByText("Organizations turn back on for them.");
    press(dialog, "Give it again");

    expect(
      await dialog.findByText("Is this the buyer's account?"),
    ).toBeDefined();
    expect(dialog.getByText("Mar 4, 2025")).toBeDefined();
    expect(dialog.getByText("A password")).toBeDefined();
    expect(dialog.getByText("Aug 9, 2025")).toBeDefined();
    expect(mockToast).not.toHaveBeenCalled();
    expect(
      dialog.getByRole("button", { name: "Give it again" }),
    ).toHaveProperty("disabled", true);
    press(dialog, "Yes, it's theirs");
    fireEvent.click(await dialog.findByRole("radio", { name: /^A new one/ }));
    press(dialog, "Create Acme");

    await findDialog(`Acme is ready for ${EMAIL}`);
    expect(sent).toEqual([
      UNCHANGED,
      { ...UNCHANGED, confirmed_account_id: "user-1" },
      {
        ...UNCHANGED,
        confirmed_account_id: "user-1",
        organization_name: "Acme",
        create_another: true,
      },
    ]);
  });

  it("shows the address that an account uses now, when it changed since", async () => {
    accounts({ email: EMAIL });
    const now = "nicholas@acme.example";
    saving({ body: { choice: { account: { ...ACCOUNT, email_now: now } } } });
    await openFix("access_revoked", "Give it again");
    const dialog = await findDialog("Give Acme its plan again?");
    await dialog.findByText("Organizations turn back on for them.");
    press(dialog, "Give it again");

    expect(await dialog.findByText(now)).toBeDefined();
    expect(
      dialog.getByText(
        `They signed in with ${EMAIL} before, and changed their address since.`,
      ),
    ).toBeDefined();
  });

  it.each([
    [
      "the server refuses",
      { status: 404, body: { detail: "This setup isn't waiting any more." } },
      "This setup isn't waiting any more.",
    ],
    [
      "no answer comes",
      { status: 0 },
      /^No answer came, so it isn't known whether this was saved\./,
    ],
    [
      "a gateway gives up",
      { status: 504, body: { detail: "Gateway Timeout" } },
      /^No answer came, so it isn't known whether this was saved\./,
    ],
  ])("never looks like a success when %s", async (_, answer, why) => {
    accounts({ email: EMAIL });
    saving(answer);
    await openFix("access_revoked", "Give it again");
    const dialog = await findDialog("Give Acme its plan again?");
    await dialog.findByText("Organizations turn back on for them.");
    press(dialog, "Give it again");

    expect(await dialog.findByText(why)).toBeDefined();
    expect(mockToast).not.toHaveBeenCalled();
  });
});
