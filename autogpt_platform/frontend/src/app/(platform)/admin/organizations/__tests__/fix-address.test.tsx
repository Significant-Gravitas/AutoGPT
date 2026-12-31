import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { http } from "msw";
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
  SETUPS,
  type,
  waiting,
} from "./setups";

const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: expectPrivate(mockToast) }),
}));

const NEW = "nicholas@acme.example";
const MOVED = { ...SETUP, email: NEW };
const OTHER = {
  ...SETUP,
  id: "setup-2",
  email: "paula@saltmarsh.test",
  organization_name: "Saltmarsh",
};
const PLAIN = {
  email: NEW,
  confirmed_account_id: null,
  organization_name: null,
};
const OWNS = {
  status: 409,
  body: {
    detail:
      "This account already owns Acme, with a plan. Open its record to change its plan, or give another name.",
    code: "owns_that_name",
  },
};

type Dialog = Awaited<ReturnType<typeof findDialog>>;

function moving(...given: Parameters<typeof answers>) {
  const { sent, handler } = answers(...given);
  server.use(http.post(`${SETUPS}/setup-1/move`, handler));
  return sent;
}

async function openFixAddress(
  setup = SETUP,
  now: () => (typeof SETUP)[] = () => [setup, OTHER],
) {
  waiting(now);
  render(<TeamCustomers />);
  press(await openRecord("Acme"), "Fix the address");
  return findDialog("Fix the address");
}

async function check(dialog: Dialog, address = NEW) {
  type(dialog, "New address", address);
  press(dialog, "Check");
  await dialog.findByText(/^The setup moves to/);
}

function isOff(dialog: Dialog) {
  return dialog
    .getByRole("button", { name: /^(Move it|Try again)$/ })
    .matches(":disabled");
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

describe("Fix the address", () => {
  it("moves the setup with one request, and shows the message for the new address", async () => {
    const checked = accounts();
    const sent = moving({ body: { pending: MOVED } });
    // The list still has the old address when the receipt opens.
    const dialog = await openFixAddress({ ...SETUP, gave_access: true });
    expect(dialog.getByText(EMAIL)).toBeDefined();
    expect(isOff(dialog)).toBe(true);
    await expectTypingKept(dialog.getByLabelText("New address"), NEW);
    press(dialog, "Check");
    expect(await dialog.findByText(`No account uses ${NEW} yet`)).toBeDefined();
    expect(checked).toEqual([NEW]);
    expect(
      dialog.getByText(
        `The setup moves to ${NEW}, with the same plan, seats, last day and credits. Organizations turn off for ${EMAIL}, except one that has a plan. An account that only changed its address keeps them.`,
      ),
    ).toBeDefined();
    expect(sent).toEqual([]);
    press(dialog, "Move it");

    const receipt = await findDialog(
      `Saved. Acme waits for ${NEW} to sign up.`,
    );
    expect(sent).toEqual([PLAIN]);
    // In the title and in the message.
    expect(receipt.getAllByText(new RegExp(NEW))).toHaveLength(2);
    expect(receipt.queryByText(new RegExp(EMAIL))).toBeNull();
    expect(mockToast).toHaveBeenCalledWith({
      title: `Moved the setup to ${NEW}.`,
      variant: "success",
    });
    expect(screen.queryByText("Fix the address")).toBeNull();
  });

  it("shows what was given when the buyer at the new address gets it at once", async () => {
    accounts({ email: NEW, id: "user-9" });
    moving({
      body: {
        organization: {
          ...ORGANIZATION,
          plan: {
            tier: "BUSINESS",
            seats: 15,
            status: "active",
            in_effect: true,
            ends_at: "2027-07-01T00:00:00Z",
            note: null,
            updated_at: "2026-12-23T15:00:00Z",
          },
        },
        organization_created: true,
      },
    });
    const dialog = await openFixAddress();
    type(dialog, "New address", NEW);
    press(dialog, "Check");
    await dialog.findByText("Is this the buyer's account?");
    press(dialog, "Yes, it's theirs");
    press(dialog, "Move it");

    const receipt = await findDialog(`Acme is ready for ${NEW}`);
    expect(receipt.getByText("$2,500.00 for INV-1042")).toBeDefined();
  });

  it("asks whose account has the new address, names it to the server, and has the new address in the row", async () => {
    accounts({ email: NEW, id: "user-9" });
    const sent = moving({ body: { pending: MOVED } });
    const dialog = await openFixAddress(SETUP, () => [
      sent.length > 0 ? MOVED : SETUP,
    ]);
    type(dialog, "New address", NEW);
    press(dialog, "Check");
    await dialog.findByText("Is this the buyer's account?");
    expect(isOff(dialog)).toBe(true);
    press(dialog, "Yes, it's theirs");
    press(dialog, "Move it");

    await waitFor(() =>
      expect(sent).toEqual([{ ...PLAIN, confirmed_account_id: "user-9" }]),
    );
    await waitFor(() =>
      expect(screen.getByTestId("customer-row").textContent).toContain(NEW),
    );
    expect(screen.queryByText(EMAIL)).toBeNull();
  });

  it("asks what the server asks back, one thing after the other, and says that nothing moved", async () => {
    accounts();
    const sent = moving(
      {
        body: {
          choice: {
            account: {
              id: "user-7",
              created_at: "2026-11-02T10:00:00Z",
              sign_in_methods: ["credential"],
              last_signed_in_at: null,
            },
          },
        },
      },
      {
        body: {
          choice: {
            without_plan: [{ id: "org-lab", name: "Acme Lab" }],
            named: "Acme",
          },
        },
      },
      { body: { pending: MOVED } },
    );
    const dialog = await openFixAddress();
    await check(dialog);
    press(dialog, "Move it");
    await dialog.findByText("Is this the buyer's account?");
    expect(isOff(dialog)).toBe(true);
    press(dialog, "Yes, it's theirs");
    await dialog.findByText("Which organization?");
    // One button does it, as soon as one is chosen.
    expect(isOff(dialog)).toBe(true);
    expect(dialog.queryByRole("button", { name: /^Give it to/ })).toBeNull();
    expect(dialog.getByText("Nothing moves until you choose.")).toBeDefined();
    fireEvent.click(dialog.getByRole("radio", { name: /^Acme Lab/ }));
    expect(dialog.queryByText("Nothing moves until you choose.")).toBeNull();
    press(dialog, "Move it");

    await waitFor(() => expect(sent).toHaveLength(3));
    expect(sent[1]).toEqual({ ...PLAIN, confirmed_account_id: "user-7" });
    expect(sent[2]).toEqual({
      ...PLAIN,
      confirmed_account_id: "user-7",
      organization_id: "org-lab",
    });
  });

  it("asks for another name when the account there owns one of that name", async () => {
    accounts();
    const sent = moving(OWNS, { body: { pending: MOVED } });
    const dialog = await openFixAddress();
    await check(dialog);
    expect(dialog.queryByLabelText("Organization")).toBeNull();
    press(dialog, "Move it");

    const why =
      "This account already owns Acme, with a plan. Open its record to change its plan, or give another name.";
    expect(await dialog.findByText(why)).toBeDefined();
    expect(dialog.getByLabelText("Organization")).toHaveProperty(
      "value",
      "Acme",
    );
    // The name that was refused would be refused again.
    expect(isOff(dialog)).toBe(true);
    type(dialog, "Organization", "acme ");
    expect(isOff(dialog)).toBe(true);
    type(dialog, "Organization", " ");
    expect(isOff(dialog)).toBe(true);
    type(dialog, "Organization", "Acme Bakery");
    expect(dialog.queryByText(why)).toBeNull();
    press(dialog, "Move it");

    await waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1]).toEqual({ ...PLAIN, organization_name: "Acme Bakery" });
  });

  it("asks again after an answer that was refused, instead of sending it again", async () => {
    accounts();
    const choice = {
      without_plan: [{ id: "org-lab", name: "Acme Lab" }],
      named: "Acme",
    };
    const refusal =
      "That organization can't take this setup any more: it has a plan now, or isn't theirs. Choose again.";
    const sent = moving(
      { body: { choice } },
      {
        status: 409,
        body: { detail: refusal, code: "organization_unavailable" },
      },
      { body: { choice } },
    );
    const dialog = await openFixAddress();
    await check(dialog);
    press(dialog, "Move it");
    await dialog.findByText("Which organization?");
    fireEvent.click(dialog.getByRole("radio", { name: /^Acme Lab/ }));
    press(dialog, "Move it");
    expect(await dialog.findByText(refusal)).toBeDefined();
    press(dialog, "Try again");

    await dialog.findByText("Which organization?");
    expect(sent[2]).toEqual(PLAIN);
  });

  it("leaves everything as it was when the server refuses, and tries again", async () => {
    accounts();
    const refusal =
      "This account is being erased, so nothing was saved. Save it again once that is done.";
    const sent = moving(
      {
        status: 409,
        body: { detail: refusal, code: "account_being_erased" },
      },
      { body: { pending: MOVED } },
    );
    const dialog = await openFixAddress();
    await check(dialog);
    press(dialog, "Move it");

    expect(await dialog.findByText(refusal)).toBeDefined();
    expect(dialog.getByLabelText("New address")).toHaveProperty("value", NEW);
    expect(dialog.queryByLabelText("Organization")).toBeNull();
    expect(dialog.queryByRole("button", { name: "Keep it" })).toBeNull();
    expect(mockToast).not.toHaveBeenCalled();
    press(dialog, "Try again");
    await waitFor(() => expect(sent).toHaveLength(2));
  });

  const TOO_LATE =
    "The plan's last day has already passed. Change the last day first, then fix the address.";

  it("has nothing to try for a plan whose last day has passed, also when that is found out on the way", async () => {
    accounts();
    moving({
      status: 400,
      body: {
        detail: "The plan's last day has already passed",
        code: "last_day_passed",
      },
    });
    const dialog = await openFixAddress();
    await check(dialog);
    press(dialog, "Move it");

    expect(await dialog.findByText(TOO_LATE)).toBeDefined();
    expect(
      dialog.queryByRole("button", { name: /^(Move it|Try again)$/ }),
    ).toBeNull();
  });

  it("doesn't start on a plan whose last day has passed", async () => {
    const dialog = await openFixAddress({
      ...SETUP,
      ends_at: "2026-12-01T00:00:00Z",
    });
    expect(dialog.getByText(TOO_LATE)).toBeDefined();
    expect(dialog.queryByLabelText("New address")).toBeNull();
  });

  it("finds out with a second try whether a move that wasn't answered was made", async () => {
    accounts();
    const sent = moving(
      { status: 0 },
      {
        status: 409,
        body: {
          detail: "This setup is for that address already.",
          code: "setup_has_that_address",
        },
      },
    );
    const dialog = await openFixAddress(SETUP, () => [
      sent.length > 0 ? MOVED : SETUP,
    ]);
    await check(dialog);
    press(dialog, "Move it");

    expect(
      await dialog.findByText(
        "No answer came, so it isn't known whether the setup was moved. Try again finds out: a setup that has moved isn't moved twice.",
      ),
    ).toBeDefined();
    expect(dialog.queryByRole("button", { name: "Keep it" })).toBeNull();
    expect(mockToast).not.toHaveBeenCalled();
    expect(await screen.findAllByText(NEW)).not.toHaveLength(0);
    press(dialog, "Try again");

    // It was, so the receipt shows, with the message for the new address.
    const receipt = await findDialog(
      `Saved. Acme waits for ${NEW} to sign up.`,
    );
    expect(receipt.getAllByText(new RegExp(NEW))).toHaveLength(2);
    expect(sent[1]).toEqual(sent[0]);
  });

  const GONE = "This setup isn't waiting any more: it was applied or canceled.";

  it("leads to the new address when the setup is gone after a move that wasn't answered", async () => {
    accounts({ email: NEW, id: "user-9" });
    const sent = moving(
      { status: 0 },
      // Signed out meanwhile, which settles nothing.
      { status: 401, body: { detail: "Not authenticated" } },
      { status: 404, body: { detail: GONE, code: "setup_gone" } },
    );
    const dialog = await openFixAddress(SETUP, () =>
      sent.length > 0 ? [OTHER] : [SETUP, OTHER],
    );
    customers(() => [listed("Acme", { owner_email: NEW }), listed("Fernhill")]);
    type(dialog, "New address", NEW);
    press(dialog, "Check");
    await dialog.findByText(/Nothing has moved yet\.$/);
    press(dialog, "Yes, it's theirs");
    press(dialog, "Move it");
    await dialog.findByText(/^No answer came/);
    press(dialog, "Try again");
    await dialog.findByText("Not authenticated");
    press(dialog, "Try again");

    const gone = await findDialog("Fix the address");
    expect(
      await gone.findByText(
        `This setup isn't waiting any more. Either the move went through and ${NEW} has the plan and credits now, or it was canceled meanwhile. Look ${NEW} up to see.`,
      ),
    ).toBeDefined();
    expect(gone.getAllByRole("button", { name: "Close" })).not.toHaveLength(0);
    press(gone, `Look up ${NEW}`);

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(
      screen.getByRole("searchbox", { name: "Find a company" }),
    ).toHaveProperty("value", NEW);
    await waitFor(() =>
      expect(
        screen.getByTestId("customer-row").textContent?.startsWith("AAcme"),
      ).toBe(true),
    );
    expect(screen.queryByText("Fernhill")).toBeNull();
  });

  const ASKED = {
    body: {
      choice: {
        account: {
          id: "user-7",
          created_at: "2026-11-02T10:00:00Z",
          sign_in_methods: ["credential"],
          last_signed_in_at: null,
        },
      },
    },
  };
  const THIRD = "nicholas@acme.test.example";

  it("keeps an address in mind whose move wasn't answered, while another is asked about", async () => {
    accounts();
    const sent = moving({ status: 0 }, ASKED, {
      status: 404,
      body: { detail: GONE, code: "setup_gone" },
    });
    const dialog = await openFixAddress(SETUP, () =>
      sent.length > 2 ? [OTHER] : [SETUP, OTHER],
    );
    await check(dialog);
    press(dialog, "Move it");
    await dialog.findByText(/^No answer came/);
    await check(dialog, THIRD);
    press(dialog, "Try again");

    // The question is about the third address, and says nothing of the second.
    await dialog.findByText("Is this the buyer's account?");
    expect(
      dialog.getByText(
        `If it isn't, their plan and credits go to someone else. It isn't known yet whether the setup was moved to ${NEW}.`,
      ),
    ).toBeDefined();
    expect(dialog.queryByText(/Nothing has moved yet/)).toBeNull();
    expect(dialog.queryByRole("button", { name: "Keep it" })).toBeNull();
    press(dialog, "Yes, it's theirs");

    const gone = await findDialog("Fix the address");
    expect(
      await gone.findByText(
        `This setup isn't waiting any more. Either the move went through and ${NEW} has the plan and credits now, or it was canceled meanwhile. Look ${NEW} up to see.`,
      ),
    ).toBeDefined();
    expect(gone.getByRole("button", { name: `Look up ${NEW}` })).toBeDefined();
  });

  it("forgets it once the server asks about that same address", async () => {
    accounts();
    moving({ status: 0 }, ASKED);
    const dialog = await openFixAddress();
    await check(dialog);
    press(dialog, "Move it");
    await dialog.findByText(/^No answer came/);
    press(dialog, "Try again");

    expect(
      await dialog.findByText(
        "If it isn't, their plan and credits go to someone else. Nothing has moved yet.",
      ),
    ).toBeDefined();
  });

  it("names both addresses when neither move was answered", async () => {
    accounts();
    moving(
      { status: 0 },
      { status: 0 },
      {
        status: 404,
        body: { detail: GONE, code: "setup_gone" },
      },
    );
    const dialog = await openFixAddress();
    await check(dialog);
    press(dialog, "Move it");
    await dialog.findByText(/^No answer came/);
    await check(dialog, THIRD);
    press(dialog, "Try again");
    await dialog.findByText(/^No answer came/);
    press(dialog, "Try again");

    expect(
      await dialog.findByText(
        `This setup isn't waiting any more. Either the move went through and ${NEW} or ${THIRD} has the plan and credits now, or it was canceled meanwhile. Look ${NEW} or ${THIRD} up to see.`,
      ),
    ).toBeDefined();
  });

  it("goes by the server's word that it was moved, before the list is loaded again", async () => {
    accounts();
    const sent = moving(
      { status: 0 },
      {
        status: 409,
        body: {
          detail: "This setup is for that address already.",
          code: "setup_has_that_address",
        },
      },
    );
    const dialog = await openFixAddress(SETUP, () => [SETUP]);
    await check(dialog);
    press(dialog, "Move it");
    await dialog.findByText(/^No answer came/);
    press(dialog, "Try again");

    expect(
      await findDialog(`Saved. Acme waits for ${NEW} to sign up.`),
    ).toBeDefined();
    expect(sent).toHaveLength(2);
  });

  it.each([
    [
      SETUP,
      "If they have proved this address, the plan and credits are given at once. Credits can't be taken back.",
    ],
    [
      { ...SETUP, credits: null, credit_reference: null },
      "If they have proved this address, the plan is given at once.",
    ],
    [
      { ...SETUP, organization_id: "org-acme" },
      "If they have proved this address, the plan and credits may be given at once. Credits can't be taken back.",
    ],
  ])(
    "says what can follow at once before staff confirm an account that only the server named",
    async (setup, sentence) => {
      accounts();
      moving(ASKED);
      const dialog = await openFixAddress(setup);
      await check(dialog);
      expect(dialog.queryByText(sentence)).toBeNull();
      press(dialog, "Move it");

      await dialog.findByText("Is this the buyer's account?");
      expect(dialog.getByText(sentence)).toBeDefined();
    },
  );

  it("moves it back to the address before when somebody else moved it meanwhile", async () => {
    accounts();
    const before = { ...SETUP, gave_access: true };
    const sent = moving({ body: { pending: before } });
    let now = [before];
    const dialog = await openFixAddress(before, () => now);
    now = [{ ...before, email: THIRD }];
    fireEvent(window, new Event("visibilitychange"));
    expect(await dialog.findByText(THIRD)).toBeDefined();
    type(dialog, "New address", EMAIL);
    press(dialog, "Check");

    // Off for whoever has it now, and not for whom it goes back to.
    expect(
      await dialog.findByText(
        `The setup moves to ${EMAIL}, with the same plan, seats, last day and credits. Organizations turn off for ${THIRD}, except one that has a plan. An account that only changed its address keeps them.`,
      ),
    ).toBeDefined();
    press(dialog, "Move it");
    await waitFor(() => expect(sent).toEqual([{ ...PLAIN, email: EMAIL }]));
  });

  it("doesn't say that organizations turn off for the address that it moves to", async () => {
    accounts();
    const before = { ...SETUP, gave_access: true };
    const sent = moving({ status: 0 });
    const dialog = await openFixAddress(before, () => [
      sent.length > 0 ? { ...before, email: NEW } : before,
    ]);
    await check(dialog);
    expect(dialog.getByText(/Organizations turn off for/)).toBeDefined();
    press(dialog, "Move it");
    await dialog.findByText(/^No answer came/);

    // The move was made after all, as the list says now.
    await waitFor(() =>
      expect(dialog.queryByText(/Organizations turn off for/)).toBeNull(),
    );
    expect(dialog.getByText(/^The setup moves to/)).toBeDefined();
  });

  it("has nothing to move for the address that the setup is for", async () => {
    accounts();
    const dialog = await openFixAddress();
    type(dialog, "New address", EMAIL.toUpperCase());
    press(dialog, "Check");

    // Until the check is through, nothing can be moved anyway.
    await dialog.findByText(`No account uses ${EMAIL} yet`);
    expect(
      dialog.getByText("The setup waits for this address already."),
    ).toBeDefined();
    expect(dialog.queryByText(/^The setup moves to/)).toBeNull();
    expect(isOff(dialog)).toBe(true);
  });

  it("shows in the receipt where somebody else moved it afterwards", async () => {
    accounts();
    let now = [SETUP];
    moving({ body: { pending: MOVED } });
    const dialog = await openFixAddress(SETUP, () => now);
    await check(dialog);
    press(dialog, "Move it");
    await findDialog(`Saved. Acme waits for ${NEW} to sign up.`);

    now = [{ ...SETUP, email: THIRD }];
    vi.setSystemTime(new Date("2026-12-23T16:00:00Z"));
    fireEvent(window, new Event("visibilitychange"));
    const receipt = await findDialog(
      `Saved. Acme waits for ${THIRD} to sign up.`,
    );
    expect(receipt.queryByText(new RegExp(NEW))).toBeNull();
    press(receipt, "Change it");
    const change = await findDialog("Change this setup");
    expect(change.getByText(THIRD)).toBeDefined();
  });

  it("only closes when the setup was gone before the first try", async () => {
    accounts();
    moving({ status: 404, body: { detail: GONE, code: "setup_gone" } });
    const dialog = await openFixAddress();
    await check(dialog);
    press(dialog, "Move it");

    expect(await dialog.findByText(GONE)).toBeDefined();
    expect(
      dialog.queryByRole("button", { name: /^(Move it|Try again|Look up)/ }),
    ).toBeNull();
  });

  // For an organization of whoever has the setup now.
  const FOR_THEIRS = { ...SETUP, organization_id: "org-acme" };

  function owned(org_id: string, hasPlan: boolean) {
    return {
      ...ORGANIZATION,
      org_id,
      owner_user_id: "user-9",
      plan: hasPlan ? { tier: "PRO", seats: 2, status: "active" } : null,
    };
  }

  it.each([
    [
      "an account that proved it",
      {},
      SETUP,
      `${NEW} has proved this address, so the plan and credits are given at once. Credits can't be taken back.`,
    ],
    [
      "a setup without credits",
      {},
      { ...SETUP, credits: null, credit_reference: null },
      `${NEW} has proved this address, so the plan is given at once.`,
    ],
    [
      "a setup that was stopped",
      {},
      { ...SETUP, state: "access_revoked" },
      `${NEW} has proved this address, so the plan and credits may be given at once. Credits can't be taken back.`,
    ],
    [
      "a setup for one of the account before, to one that owns none",
      {},
      FOR_THEIRS,
      `${NEW} has proved this address, and has no organization yet. The setup waits until they create an organization.`,
    ],
    [
      "a setup for one that is theirs too",
      { organizations: [owned("org-acme", false), owned("org-lab", true)] },
      FOR_THEIRS,
      `${NEW} has proved this address, so the plan and credits may be given at once. Credits can't be taken back.`,
    ],
    [
      // The server refuses it, and takes no other one instead.
      "a setup for one that is theirs too and has a plan",
      { organizations: [owned("org-acme", true), owned("org-lab", false)] },
      FOR_THEIRS,
      null,
    ],
    [
      "one that owns another of the name, with a plan",
      { organizations: [{ ...owned("org-lab", true), name: " acme" }] },
      SETUP,
      null,
    ],
    [
      "one that owns another of the name, without a plan",
      { organizations: [owned("org-lab", false)] },
      SETUP,
      `${NEW} has proved this address, so the plan and credits may be given at once. Credits can't be taken back.`,
    ],
    [
      "one that owns another without a plan",
      { organizations: [owned("org-lab", false)] },
      FOR_THEIRS,
      `${NEW} has proved this address, so the plan and credits may be given at once. Credits can't be taken back.`,
    ],
    [
      // The server asks for a name first.
      "one whose other organization has a plan",
      { organizations: [owned("org-lab", true)] },
      FOR_THEIRS,
      null,
    ],
    ["one that hasn't", { emailVerified: false }, SETUP, null],
    ["a banned one", { banned: true }, SETUP, null],
  ])(
    "says when the move gives it at once: %s",
    async (_, account, setup, sentence) => {
      accounts({ email: NEW, id: "user-9", ...account });
      const dialog = await openFixAddress(setup as typeof SETUP);
      type(dialog, "New address", NEW);
      press(dialog, "Check");
      await dialog.findByText("Is this the buyer's account?");
      expect(dialog.queryByText(/has proved this address/)).toBeNull();
      press(dialog, "Yes, it's theirs");

      await dialog.findByText(/^The setup moves to/);
      expect(
        dialog.queryByText(/has proved this address/)?.textContent ?? null,
      ).toBe(sentence);
    },
  );

  it("says at once only after another name is typed, where theirs has a plan", async () => {
    accounts({
      email: NEW,
      id: "user-9",
      organizations: [owned("org-lab", true)],
    });
    moving({
      status: 409,
      body: { detail: "Give a name.", code: "owns_one_with_a_plan" },
    });
    const dialog = await openFixAddress(FOR_THEIRS);
    type(dialog, "New address", NEW);
    press(dialog, "Check");
    await dialog.findByText("Is this the buyer's account?");
    press(dialog, "Yes, it's theirs");
    press(dialog, "Move it");
    const field = await dialog.findByLabelText("Organization");
    expect(dialog.queryByText(/given at once/)).toBeNull();
    fireEvent.change(field, { target: { value: "Acme Bakery" } });

    expect(
      dialog.getByText(
        `${NEW} has proved this address, so the plan and credits are given at once. Credits can't be taken back.`,
      ),
    ).toBeDefined();
  });

  it("leads to the setup that waits for the new address already", async () => {
    accounts();
    const sent = moving({ body: { pending: MOVED } });
    const dialog = await openFixAddress();
    type(dialog, "New address", OTHER.email);
    press(dialog, "Check");
    await dialog.findByText(/A setup for this address is already waiting/);
    expect(isOff(dialog)).toBe(true);
    press(dialog, "Show that setup");

    expect(await findDialog("Saltmarsh")).toBeDefined();
    expect(sent).toEqual([]);
  });
});
