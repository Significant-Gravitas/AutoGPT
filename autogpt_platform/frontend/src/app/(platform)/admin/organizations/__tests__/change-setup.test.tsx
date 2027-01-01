import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { http } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import {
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
  UNCHANGED,
  waiting,
} from "./setups";

const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: expectPrivate(mockToast) }),
}));

async function openChange(setup = SETUP) {
  waiting(() => [setup]);
  render(<TeamCustomers />);
  press(await openRecord(String(setup.organization_name)), "Change");
  return findDialog("Change this setup");
}

function changing(...given: Parameters<typeof answers>) {
  const { sent, handler } = answers(...given);
  server.use(http.put(`${SETUPS}/setup-1`, handler));
  return sent;
}

beforeEach(() => {
  mockToast.mockReset();
  // Before the last days that these tests save.
  vi.useFakeTimers({
    now: new Date("2026-12-23T14:14:00Z"),
    toFake: ["Date"],
  });
});

afterEach(() => {
  vi.useRealTimers();
});

describe("Change this setup", () => {
  it("shows what it was beside what it becomes, and sends the rest as it was", async () => {
    const sent = changing({ body: { pending: SETUP } });
    const dialog = await openChange({ ...SETUP, about: "They bake bread." });
    expect(dialog.getByText(EMAIL)).toBeDefined();
    expect(dialog.queryByText(/^It was/)).toBeNull();
    type(dialog, "Seats", "20");
    type(dialog, "Last day", "2027-12-31");
    type(dialog, "Credits ($)", "300.5");

    expect(dialog.getByText("Business, 20 seats")).toBeDefined();
    expect(
      dialog.getByText("It was 15. That leaves 19 to invite."),
    ).toBeDefined();
    expect(dialog.getByText("It was Jun 30, 2027.")).toBeDefined();
    expect(
      dialog.getByText("$300.50 (30,050 credits) for INV-1042"),
    ).toBeDefined();
    expect(
      dialog.getByText("It was $2,500.00 (250,000 credits) for INV-1042."),
    ).toBeDefined();
    press(dialog, "Save setup");

    await waitFor(() =>
      expect(screen.queryByText("Change this setup")).toBeNull(),
    );
    expect(sent).toEqual([
      {
        ...UNCHANGED,
        about: "They bake bread.",
        seats: 20,
        ends_at: "2028-01-01T00:00:00.000Z",
        credits: 30_050,
      },
    ]);
    expect(mockToast).toHaveBeenCalledWith({
      title: `Saved the setup for ${EMAIL} (Acme)`,
      description:
        "Nothing is given until they sign up with this address and verify it.",
      variant: "success",
    });
  });

  it("shows the receipt when the change gives it at once", async () => {
    changing({
      body: { organization: ORGANIZATION, organization_created: true },
    });
    const dialog = await openChange();
    press(dialog, "Save setup");

    const receipt = await findDialog(`Acme is ready for ${EMAIL}`);
    expect(
      receipt.getByText(/^It was created with its plan, seats and credits\./),
    ).toBeDefined();
  });

  it("keeps texts that look like times, and the end it was saved with until another day is chosen", async () => {
    const at = "2027-02-01T00:00:00Z";
    const sent = changing({ body: { pending: SETUP } });
    const dialog = await openChange({
      ...SETUP,
      ends_at: "2027-02-01T12:00:00Z",
      credit_reference: at,
      organization_name: at,
      note: at,
    });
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
    const sent = changing({ body: { pending: SETUP } });
    const dialog = await openChange({ ...SETUP, organization_id: "org-acme" });
    expect(dialog.getByLabelText("Their organization")).toHaveProperty(
      "value",
      "Acme",
    );
    press(dialog, "Choose again");
    type(dialog, "Organization", "Acme Labs");
    press(dialog, "Save setup");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({
      organization_id: null,
      organization_name: "Acme Labs",
    });
  });

  it("holds the form and stays open while it is saved", async () => {
    let release = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    const { sent, handler } = answers({ body: { pending: SETUP } });
    server.use(
      http.put(`${SETUPS}/setup-1`, async (info) => {
        await held;
        return handler(info);
      }),
    );
    const dialog = await openChange();
    const save = dialog.getByRole("button", { name: "Save setup" });
    fireEvent.click(save);
    fireEvent.click(save);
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
    // Pressed twice, sent once.
    expect(sent).toHaveLength(1);
  });
});
