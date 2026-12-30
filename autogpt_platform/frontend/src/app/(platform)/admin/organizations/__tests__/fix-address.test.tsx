import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { http } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import {
  accounts,
  answers,
  EMAIL,
  expectPrivate,
  findDialog,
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
      "This account already owns Acme, with a plan. Change it under Team plans, or give another name.",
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
  return dialog.getByRole("button", { name: "Move it" }).matches(":disabled");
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

  it("asks whose account has the new address, and names it to the server", async () => {
    accounts({ email: NEW, id: "user-9" });
    const sent = moving({ body: { pending: MOVED } });
    const dialog = await openFixAddress();
    type(dialog, "New address", NEW);
    press(dialog, "Check");
    await dialog.findByText("Is this the buyer's account?");
    expect(isOff(dialog)).toBe(true);
    press(dialog, "Yes, it's theirs");
    press(dialog, "Move it");

    await waitFor(() =>
      expect(sent).toEqual([{ ...PLAIN, confirmed_account_id: "user-9" }]),
    );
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
    await dialog.findByText("Nothing moves until you answer this.");
    expect(isOff(dialog)).toBe(true);
    press(dialog, "Yes, it's theirs");
    await dialog.findByText("Which organization?");
    dialog.getByRole("radio", { name: /^Acme Lab/ }).click();
    press(dialog, await findAnswer(dialog, "Give it to Acme Lab"));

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

    expect(await dialog.findByText(OWNS.body.detail)).toBeDefined();
    expect(dialog.getByLabelText("Organization")).toHaveProperty(
      "value",
      "Acme",
    );
    type(dialog, "Organization", " ");
    expect(isOff(dialog)).toBe(true);
    type(dialog, "Organization", "Acme Bakery");
    expect(dialog.queryByText(OWNS.body.detail)).toBeNull();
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
      { status: 409, body: { detail: refusal } },
      { body: { choice } },
    );
    const dialog = await openFixAddress();
    await check(dialog);
    press(dialog, "Move it");
    await dialog.findByText("Which organization?");
    dialog.getByRole("radio", { name: /^Acme Lab/ }).click();
    press(dialog, await findAnswer(dialog, "Give it to Acme Lab"));
    expect(await dialog.findByText(refusal)).toBeDefined();
    press(dialog, "Move it");

    await dialog.findByText("Which organization?");
    expect(sent[2]).toEqual(PLAIN);
  });

  it("leaves everything as it was when the server refuses", async () => {
    accounts();
    const refusal = "The plan's last day has already passed";
    moving({ status: 422, body: { detail: refusal } });
    const dialog = await openFixAddress();
    await check(dialog);
    press(dialog, "Move it");

    expect(await dialog.findByText(refusal)).toBeDefined();
    expect(dialog.getByLabelText("New address")).toHaveProperty("value", NEW);
    expect(dialog.queryByLabelText("Organization")).toBeNull();
    expect(isOff(dialog)).toBe(false);
    expect(mockToast).not.toHaveBeenCalled();
  });

  it("doesn't claim to know what became of a move that wasn't answered, and shows where the setup is", async () => {
    accounts();
    const sent = moving({ status: 0 });
    const dialog = await openFixAddress(SETUP, () => [
      sent.length > 0 ? MOVED : SETUP,
    ]);
    await check(dialog);
    press(dialog, "Move it");

    expect(
      await dialog.findByText(
        "No answer came, so it isn't known whether the setup was moved. Close this and look at the list before you try again.",
      ),
    ).toBeDefined();
    expect(mockToast).not.toHaveBeenCalled();
    // It did move: the list has it under the new address, and a second press
    // can't send it.
    expect(
      await dialog.findByText(/A setup for this address is already waiting/),
    ).toBeDefined();
    expect(isOff(dialog)).toBe(true);
    expect(sent).toHaveLength(1);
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

async function findAnswer(dialog: Dialog, name: string) {
  await dialog.findByRole("button", { name });
  return name;
}
