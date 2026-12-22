import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { OrgAccessView } from "../components/OrgAccessView/OrgAccessView";

const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: mockToast }),
}));

const EMAIL = "maya@acme.test";
const SETUPS = "*/api/admin/org-customer-setups";

const SETUP = {
  id: "setup-1",
  email: EMAIL,
  state: "no_account",
  tier: "BUSINESS",
  seats: 10,
  // Last day 31 Jan 2027: the plan stops when 1 Feb begins (UTC).
  ends_at: "2027-02-01T00:00:00Z" as string | null,
  note: "Annual plan" as string | null,
  credits: 50_000 as number | null,
  credit_reference: "INV-1042" as string | null,
  organization_name: null as string | null,
  created_at: "2026-12-22T10:00:00Z",
};

const ORGANIZATION = {
  org_id: "org-acme",
  name: "Acme",
  slug: "acme",
  owner_user_id: "user-1",
  owner_email: EMAIL,
  plan: null,
  members: 1,
  pending_invitations: 0,
  seats_in_use: 1,
  balance: 50_000,
  access_enabled: true,
};

function waiting(setups: () => (typeof SETUP)[]) {
  server.use(
    http.get("*/api/admin/org-access", () =>
      HttpResponse.json({ grants: [], total: 0, page: 1, page_size: 25 }),
    ),
    http.get(SETUPS, () => HttpResponse.json(setups())),
  );
}

function renderPage() {
  return render(
    <NuqsTestingAdapter hasMemory>
      <OrgAccessView />
    </NuqsTestingAdapter>,
  );
}

function form() {
  return within(screen.getByRole("region", { name: "Set up a customer" }));
}

function type(scope: ReturnType<typeof within>, label: string, value: string) {
  fireEvent.change(scope.getByLabelText(label), { target: { value } });
}

async function fillIn() {
  type(form(), "Customer email", ` ${EMAIL} `);
  fireEvent.click(form().getByRole("combobox", { name: /tier/i }));
  fireEvent.click(await screen.findByRole("option", { name: "Business" }));
  type(form(), "Seats", "10");
}

function submitButton() {
  return form().getByRole("button", { name: "Set up customer" });
}

beforeEach(() => {
  mockToast.mockReset();
});

describe("Set up a customer", () => {
  it("saves everything at once for someone who hasn't signed up, and lists it as waiting", async () => {
    const saved: unknown[] = [];
    waiting(() => (saved.length ? [SETUP] : []));
    server.use(
      http.post(SETUPS, async ({ request }) => {
        saved.push(await request.json());
        return HttpResponse.json({
          organization: null,
          organization_created: false,
          pending: SETUP,
        });
      }),
    );
    renderPage();
    expect(await screen.findByText("Nothing is waiting.")).toBeDefined();
    expect(submitButton()).toHaveProperty("disabled", true);

    await fillIn();
    type(form(), "Credits", "50000");
    type(form(), "Payment reference", " INV-1042 ");
    type(form(), "Last day", "2027-01-31");
    type(form(), "Internal note", "Annual plan");
    fireEvent.click(submitButton());

    await waitFor(() =>
      expect(saved).toEqual([
        {
          email: EMAIL,
          tier: "BUSINESS",
          seats: 10,
          ends_at: "2027-02-01T00:00:00.000Z",
          note: "Annual plan",
          credits: 50_000,
          credit_reference: "INV-1042",
          organization_name: null,
        },
      ]),
    );
    const row = await screen.findByTestId("customer-setup");
    expect(within(row).getByText(EMAIL)).toBeDefined();
    expect(within(row).getByText("Hasn't signed up")).toBeDefined();
    expect(
      within(row).getByText(
        "Business · 10 seats · through 31 Jan 2027 · 50,000 credits ($500.00) for INV-1042 · Annual plan",
      ),
    ).toBeDefined();
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({
        title: `Saved the setup for ${EMAIL}`,
        variant: "success",
      }),
    );
    expect(form().getByLabelText("Customer email")).toHaveProperty("value", "");
  });

  it("says where the plan went for someone who already has an account", async () => {
    waiting(() => []);
    server.use(
      http.post(SETUPS, () =>
        HttpResponse.json({
          organization: ORGANIZATION,
          organization_created: false,
          pending: null,
        }),
      ),
    );
    renderPage();
    await fillIn();
    fireEvent.click(submitButton());

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith({
        title: `Acme is ready for ${EMAIL}`,
        description:
          "They already owned it without a plan, so the plan, seats and credits went there.",
        variant: "success",
      }),
    );
  });

  it("keeps the form and shows why when the server refuses", async () => {
    waiting(() => []);
    server.use(
      http.post(SETUPS, () =>
        HttpResponse.json(
          { detail: "This account owns Acme, which already has a plan." },
          { status: 409 },
        ),
      ),
    );
    renderPage();
    await fillIn();
    fireEvent.click(submitButton());

    expect(
      await screen.findByText(
        "This account owns Acme, which already has a plan.",
      ),
    ).toBeDefined();
    expect(form().getByLabelText("Seats")).toHaveProperty("value", "10");
    expect(mockToast).not.toHaveBeenCalled();
  });

  it("asks for the credits and their reference together, and clears the last day", async () => {
    waiting(() => []);
    renderPage();
    await fillIn();
    expect(submitButton()).toHaveProperty("disabled", false);

    type(form(), "Credits", "50000");
    expect(submitButton()).toHaveProperty("disabled", true);
    expect(
      form().getByText("Credits need the payment reference they're for."),
    ).toBeDefined();
    type(form(), "Payment reference", "INV-1042");
    expect(submitButton()).toHaveProperty("disabled", false);

    expect(form().queryByRole("button", { name: "Clear last day" })).toBeNull();
    type(form(), "Last day", "2027-01-31");
    fireEvent.click(form().getByRole("button", { name: "Clear last day" }));
    expect(form().getByLabelText("Last day")).toHaveProperty("value", "");
  });

  it("changes a waiting setup, keeping what isn't touched", async () => {
    const saved: unknown[] = [];
    waiting(() => [{ ...SETUP, seats: saved.length ? 12 : 10 }]);
    server.use(
      http.put(`${SETUPS}/setup-1`, async ({ request }) => {
        saved.push(await request.json());
        return HttpResponse.json({
          organization: null,
          organization_created: false,
          pending: { ...SETUP, seats: 12 },
        });
      }),
    );
    renderPage();
    const row = await screen.findByTestId("customer-setup");
    fireEvent.click(within(row).getByRole("button", { name: "Change" }));
    const dialog = within(
      await screen.findByRole("dialog", { name: `Setup for ${EMAIL}` }),
    );
    type(dialog, "Seats", "12");
    fireEvent.click(dialog.getByRole("button", { name: "Save setup" }));

    await waitFor(() =>
      expect(saved).toEqual([
        {
          tier: "BUSINESS",
          seats: 12,
          ends_at: "2027-02-01T00:00:00.000Z",
          note: "Annual plan",
          credits: 50_000,
          credit_reference: "INV-1042",
          organization_name: null,
        },
      ]),
    );
    expect(await screen.findByText(/12 seats/)).toBeDefined();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("cancels a waiting setup after saying what the customer loses", async () => {
    let canceled = false;
    waiting(() => (canceled ? [] : [{ ...SETUP, state: "organization" }]));
    server.use(
      http.delete(`${SETUPS}/setup-1`, () => {
        canceled = true;
        return new HttpResponse(null, { status: 204 });
      }),
    );
    renderPage();
    const row = await screen.findByTestId("customer-setup");
    expect(
      within(row).getByText("Waiting for their organization"),
    ).toBeDefined();
    fireEvent.click(within(row).getByRole("button", { name: "Cancel setup" }));
    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getByText(/organizations turn off for them/)).toBeDefined();
    fireEvent.click(dialog.getByRole("button", { name: "Cancel setup" }));

    expect(await screen.findByText("Nothing is waiting.")).toBeDefined();
    expect(mockToast).toHaveBeenCalledWith({
      title: `Canceled the setup for ${EMAIL}`,
      variant: "success",
    });
  });

  it("says when someone signed up without showing the email is theirs", async () => {
    waiting(() => [{ ...SETUP, state: "email_not_verified" }]);
    renderPage();

    const row = await screen.findByTestId("customer-setup");
    expect(within(row).getByText("Email not verified")).toBeDefined();
    expect(within(row).getByText(/sign in with Google/)).toBeDefined();
  });
});
