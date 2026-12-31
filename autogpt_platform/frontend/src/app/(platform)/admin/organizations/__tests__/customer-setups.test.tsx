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
  ACCOUNT,
  answers,
  EMAIL,
  findDialog,
  openRecord,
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

type Form = Awaited<ReturnType<typeof findDialog>>;

async function openForm() {
  render(<TeamCustomers />);
  fireEvent.click(screen.getByRole("button", { name: "Set up a customer" }));
  return findDialog("Set up a customer");
}

async function fillIn(form: Form) {
  type(form, "Customer email", EMAIL);
  fireEvent.click(form.getByRole("combobox", { name: "Tier" }));
  fireEvent.click(await screen.findByRole("option", { name: "Business" }));
  type(form, "Seats", "15");
}

function submitButton(form: Form) {
  return form.getByRole("button", { name: "Set up customer" });
}

async function openChange(setup = SETUP) {
  waiting(() => [setup]);
  render(<TeamCustomers />);
  press(await openRecord(String(setup.organization_name)), "Change");
  return findDialog("Change this setup");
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

describe("Set up a customer", () => {
  it("saves everything at once, closes, and shows the setup under Waiting", async () => {
    const { sent, handler } = answers({ body: { pending: SETUP } });
    waiting(() => (sent.length ? [SETUP] : []));
    server.use(http.post(SETUPS, handler));
    const form = await openForm();
    expect(submitButton(form)).toHaveProperty("disabled", true);
    await fillIn(form);
    type(form, "Organization name", "Acme");
    type(form, "Credits", "250000");
    type(form, "Payment reference", " INV-1042 ");
    type(form, "Last day", "2027-06-30");
    type(form, "Internal note", "Annual plan");
    const about = "They bake bread for forty cafes.";
    await expectTypingKept(form.getByLabelText("About the company"), about);
    fireEvent.click(submitButton(form));

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(sent).toEqual([{ ...UNCHANGED, email: EMAIL, about }]);
    const tab = await screen.findByRole("tab", { name: "Waiting 1" });
    expect(tab.getAttribute("aria-selected")).toBe("true");
    expect(mockToast).toHaveBeenCalledWith({
      title: `Saved the setup for ${EMAIL} (Acme)`,
      description:
        "Nothing is given until they sign up with this address and verify it.",
      variant: "success",
    });
  });

  it("opens Needs you when what was saved is stuck", async () => {
    const stuck = { ...SETUP, state: "account_unavailable" };
    const { sent, handler } = answers({ body: { pending: stuck } });
    waiting(() => (sent.length ? [stuck] : []));
    server.use(http.post(SETUPS, handler));
    const form = await openForm();
    await fillIn(form);
    fireEvent.click(submitButton(form));

    const tab = await screen.findByRole("tab", { name: "Needs you 1" });
    await waitFor(() => expect(tab.getAttribute("aria-selected")).toBe("true"));
  });

  it.each([
    [
      { credits_skipped: true, organization_created: false },
      "It has its plan and seats. No credits were added: this payment reference was already used there.",
    ],
    [
      { organization_created: false },
      "They had already created it without a plan, so the plan and seats went there.",
    ],
  ])("says where it went when it is given at once", async (result, detail) => {
    waiting(() => []);
    server.use(
      http.post(
        SETUPS,
        answers({ body: { organization: ORGANIZATION, ...result } }).handler,
      ),
    );
    const form = await openForm();
    await fillIn(form);
    fireEvent.click(submitButton(form));

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith({
        title: `Acme is ready for ${EMAIL}`,
        description: detail,
        variant: "success",
      }),
    );
  });

  it.each([
    [
      { status: 409, body: { detail: "This account owns Acme." } },
      "This account owns Acme.",
    ],
    [{ status: 0 }, /it isn't known whether this was saved/],
  ])("keeps the form and says why it wasn't saved", async (answer, why) => {
    waiting(() => []);
    server.use(http.post(SETUPS, answers(answer).handler));
    const form = await openForm();
    await fillIn(form);
    fireEvent.click(submitButton(form));

    expect(await form.findByText(why)).toBeDefined();
    expect(form.getByLabelText("Seats")).toHaveProperty("value", "15");
    expect(mockToast).not.toHaveBeenCalled();
    type(form, "Organization name", "Acme Labs");
    expect(form.queryByText(why)).toBeNull();
  });

  it("asks for the credits and their reference together, and clears the last day", async () => {
    waiting(() => []);
    const form = await openForm();
    await fillIn(form);
    expect(submitButton(form)).toHaveProperty("disabled", false);
    type(form, "Credits", "50000");
    expect(submitButton(form)).toHaveProperty("disabled", true);
    expect(
      form.getByText("Credits need the payment reference they're for."),
    ).toBeDefined();
    type(form, "Payment reference", "INV-1042");
    expect(submitButton(form)).toHaveProperty("disabled", false);

    type(form, "Last day", "2027-01-31");
    press(form, "Clear last day");
    expect(form.getByLabelText("Last day")).toHaveProperty("value", "");
  });

  it("asks about the account once for one address, then which organization is meant", async () => {
    const { sent, handler } = answers(
      { body: { choice: { account: ACCOUNT } } },
      {
        body: { choice: { without_plan: [{ id: "org-acme", name: "Acme" }] } },
      },
      { body: { organization: ORGANIZATION, organization_created: false } },
    );
    waiting(() => []);
    server.use(http.post(SETUPS, handler));
    const form = await openForm();
    await fillIn(form);
    fireEvent.click(submitButton(form));
    fireEvent.click(
      await form.findByRole("button", { name: "Yes, it's theirs" }),
    );
    fireEvent.click(await form.findByRole("radio", { name: /^Acme/ }));
    press(form, "Give it to Acme");

    await waitFor(() => expect(mockToast).toHaveBeenCalledTimes(1));
    expect(sent.map((body) => body.confirmed_account_id)).toEqual([
      null,
      ACCOUNT.id,
      ACCOUNT.id,
    ]);
    expect(sent[2]).toMatchObject({ organization_id: "org-acme" });
  });

  it("forgets who was confirmed when the address changes", async () => {
    const { sent, handler } = answers({
      body: { choice: { account: ACCOUNT } },
    });
    waiting(() => []);
    server.use(http.post(SETUPS, handler));
    const form = await openForm();
    await fillIn(form);
    fireEvent.click(submitButton(form));
    fireEvent.click(
      await form.findByRole("button", { name: "Yes, it's theirs" }),
    );
    await waitFor(() => expect(sent).toHaveLength(2));
    await waitFor(() =>
      expect(form.getByLabelText("Customer email")).toHaveProperty(
        "disabled",
        false,
      ),
    );
    type(form, "Customer email", "sam@globex.test");
    fireEvent.click(submitButton(form));

    await waitFor(() => expect(sent).toHaveLength(3));
    expect(sent[2]).toMatchObject({
      email: "sam@globex.test",
      confirmed_account_id: null,
    });
  });
});

describe("Change this setup", () => {
  it("sends what changed, and everything else as it was", async () => {
    const { sent, handler } = answers({ body: { pending: SETUP } });
    server.use(http.put(`${SETUPS}/setup-1`, handler));
    const setup = { ...SETUP, about: "They bake bread." };
    const dialog = await openChange(setup);
    expect(dialog.getByText(EMAIL)).toBeDefined();
    type(dialog, "Seats", "20");
    press(dialog, "Save setup");

    await waitFor(() =>
      expect(screen.queryByText("Change this setup")).toBeNull(),
    );
    expect(sent).toEqual([
      { ...UNCHANGED, about: "They bake bread.", seats: 20 },
    ]);
  });

  it("holds the form and stays open while it is saved", async () => {
    let release = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    const { handler } = answers({ body: { pending: SETUP } });
    server.use(
      http.put(`${SETUPS}/setup-1`, async (info) => {
        await held;
        return handler(info);
      }),
    );
    const dialog = await openChange();
    press(dialog, "Save setup");
    try {
      await waitFor(() =>
        expect(
          dialog.getByLabelText("Seats").closest("fieldset"),
        ).toHaveProperty("disabled", true),
      );
      fireEvent.keyDown(document.body, { key: "Escape" });
      expect(await findDialog("Change this setup")).toBeDefined();
    } finally {
      release();
    }
    await waitFor(() =>
      expect(screen.queryByText("Change this setup")).toBeNull(),
    );
  });

  it("keeps texts that look like times, and the end it was saved with until another day is chosen", async () => {
    const at = "2027-02-01T00:00:00Z";
    const { sent, handler } = answers({ body: { pending: SETUP } });
    server.use(http.put(`${SETUPS}/setup-1`, handler));
    const setup = {
      ...SETUP,
      ends_at: "2027-02-01T12:00:00Z",
      credit_reference: at,
      organization_name: at,
      note: at,
    };
    const dialog = await openChange(setup);
    press(dialog, "Save setup");
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({
      ends_at: "2027-02-01T12:00:00.000Z",
      credit_reference: at,
      organization_name: at,
      note: at,
    });
  });

  it("keeps the organization that was chosen until staff choose again", async () => {
    const { sent, handler } = answers({ body: { pending: SETUP } });
    server.use(http.put(`${SETUPS}/setup-1`, handler));
    const dialog = await openChange({ ...SETUP, organization_id: "org-acme" });
    expect(dialog.getByLabelText("Their organization")).toHaveProperty(
      "value",
      "Acme",
    );
    press(dialog, "Choose again");
    type(dialog, "Organization name", "Acme Labs");
    press(dialog, "Save setup");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({
      organization_id: null,
      organization_name: "Acme Labs",
    });
  });
});

it("shows the last day as the same day in every time zone", async () => {
  vi.stubEnv("TZ", "Pacific/Kiritimati");
  try {
    waiting(() => [SETUP]);
    render(<TeamCustomers />);
    const record = await openRecord("Acme");
    expect(record.getByText("Jun 30, 2027")).toBeDefined();
  } finally {
    vi.unstubAllEnvs();
  }
});
