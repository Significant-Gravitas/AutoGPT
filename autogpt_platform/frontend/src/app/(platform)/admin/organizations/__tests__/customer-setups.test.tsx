import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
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
  about: null as string | null,
  credits: 50_000 as number | null,
  credit_reference: "INV-1042" as string | null,
  organization_id: null as string | null,
  organization_name: null as string | null,
  gave_access: false,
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
    http.get(SETUPS, ({ request }) => {
      const params = new URL(request.url).searchParams;
      const page = Number(params.get("page"));
      const size = Number(params.get("page_size"));
      const all = setups();
      return HttpResponse.json({
        setups: all.slice((page - 1) * size, page * size),
        total: all.length,
        page,
        page_size: size,
      });
    }),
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
  fireEvent.click(form().getByRole("combobox", { name: "Tier" }));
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
  it("sends what the company does, keeps it for a change, and clears it", async () => {
    const about = "They bake bread for forty cafes.";
    const saved: Record<string, unknown>[] = [];
    const setup = { ...SETUP, note: null, about };
    waiting(() => (saved.length ? [setup] : []));
    async function save({ request }: { request: Request }) {
      saved.push(await request.json());
      return HttpResponse.json({
        organization: null,
        organization_created: false,
        pending: setup,
      });
    }
    server.use(http.post(SETUPS, save), http.put(`${SETUPS}/setup-1`, save));
    renderPage();
    await fillIn();
    const box = form().getByLabelText<HTMLTextAreaElement>("About the company");
    expect(
      form().getByRole("textbox", {
        name: "About the company",
        description: /The customer reads this and can change it/,
      }),
    ).toBe(box);
    await expectTypingKept(box, about);
    fireEvent.click(submitButton());

    const row = await screen.findByTestId("customer-setup");
    expect(saved.at(-1)).toMatchObject({ about });
    expect(
      within(row).getByText(/text about the company written/),
    ).toBeDefined();

    fireEvent.click(
      within(row).getByRole("button", {
        name: `Change the setup for ${EMAIL}`,
      }),
    );
    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getByLabelText("About the company")).toHaveProperty(
      "value",
      about,
    );
    type(dialog, "About the company", " ");
    fireEvent.click(dialog.getByRole("button", { name: "Save setup" }));
    await waitFor(() => expect(saved.at(-1)).toMatchObject({ about: null }));
  });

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
          organization_id: null,
          confirmed_account_id: null,
          about: null,
        },
      ]),
    );
    const row = await screen.findByTestId("customer-setup");
    expect(within(row).getByText(EMAIL)).toBeDefined();
    expect(within(row).getByText("Hasn't signed up")).toBeDefined();
    expect(within(row).getByText(/this email and verify it/)).toBeDefined();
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
          "They had already created it without a plan, so the plan and seats went there.",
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
    type(form(), "Organization name", "Acme Labs");
    expect(
      screen.queryByText("This account owns Acme, which already has a plan."),
    ).toBeNull();
  });

  it("takes a setup off the list when changing it finds it was applied", async () => {
    let applied = false;
    waiting(() => (applied ? [] : [SETUP]));
    server.use(
      http.put(`${SETUPS}/setup-1`, () => {
        applied = true;
        return HttpResponse.json(
          { detail: "This setup isn't waiting any more." },
          { status: 404 },
        );
      }),
    );
    renderPage();
    const row = await screen.findByTestId("customer-setup");
    fireEvent.click(
      within(row).getByRole("button", {
        name: `Change the setup for ${EMAIL}`,
      }),
    );
    const dialog = within(await screen.findByRole("dialog"));
    fireEvent.click(dialog.getByRole("button", { name: "Save setup" }));

    expect(await screen.findByText("Nothing is waiting.")).toBeDefined();
    expect(mockToast).toHaveBeenCalledWith({
      title: "Couldn't change the setup",
      description: "This setup isn't waiting any more.",
      variant: "destructive",
    });
  });

  it("says when they came to use the setup's name meanwhile", async () => {
    waiting(() => [
      { ...SETUP, state: "name_taken", organization_name: "Acme" },
    ]);
    renderPage();

    const row = await screen.findByTestId("customer-setup");
    expect(within(row).getByText("Name already in use")).toBeDefined();
    expect(
      within(row).getByText(/already have an organization called Acme/),
    ).toBeDefined();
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
    fireEvent.click(
      within(row).getByRole("button", {
        name: `Change the setup for ${EMAIL}`,
      }),
    );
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
          organization_id: null,
          confirmed_account_id: null,
          about: null,
        },
      ]),
    );
    expect(await screen.findByText(/12 seats/)).toBeDefined();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("cancels a waiting setup after saying what the customer loses", async () => {
    let canceled = false;
    // It ended, and still holds the access it gave.
    waiting(() =>
      canceled ? [] : [{ ...SETUP, state: "ended", gave_access: true }],
    );
    server.use(
      http.delete(`${SETUPS}/setup-1`, () => {
        canceled = true;
        return new HttpResponse(null, { status: 204 });
      }),
    );
    renderPage();
    const row = await screen.findByTestId("customer-setup");
    expect(within(row).getByText("Last day passed")).toBeDefined();
    fireEvent.click(
      within(row).getByRole("button", { name: `Cancel setup for ${EMAIL}` }),
    );
    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getByText(/organizations turn off for them/)).toBeDefined();
    fireEvent.click(dialog.getByRole("button", { name: "Cancel setup" }));

    expect(await screen.findByText("Nothing is waiting.")).toBeDefined();
    expect(mockToast).toHaveBeenCalledWith({
      title: `Canceled the setup for ${EMAIL}`,
      variant: "success",
    });
  });

  const ACCOUNT = {
    id: "user-1",
    created_at: "2025-03-04T10:00:00Z",
    sign_in_methods: ["credential"],
    last_signed_in_at: "2026-11-05T09:00:00Z" as string | null,
  };

  // Asks to confirm the account first, then which organization is meant.
  function askAboutTheAccount(saved: Record<string, unknown>[]) {
    return async (info: { request: Request }) => {
      const body = (await info.request.clone().json()) as Record<
        string,
        unknown
      >;
      if (body.confirmed_account_id === ACCOUNT.id)
        return askFirst(saved)(info);
      saved.push(body);
      return HttpResponse.json({ choice: { account: ACCOUNT } });
    };
  }

  it("asks to check an account that exists already, and doesn't ask twice for one email", async () => {
    const saved: Record<string, unknown>[] = [];
    waiting(() => []);
    server.use(http.post(SETUPS, askAboutTheAccount(saved)));
    renderPage();
    await fillIn();
    type(form(), "Organization name", "Acme Inc");
    fireEvent.click(submitButton());

    expect(
      await screen.findByText(
        "This account already exists. Check that it's the customer's before you set it up.",
      ),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Created 4 Mar 2025. Signs in with a password. Last signed in 5 Nov 2026. Nothing is saved yet.",
      ),
    ).toBeDefined();
    expect(mockToast).not.toHaveBeenCalled();
    fireEvent.click(
      form().getByRole("button", { name: "It's the customer's account" }),
    );

    fireEvent.click(await form().findByRole("button", { name: "Use Acme" }));
    await waitFor(() => expect(mockToast).toHaveBeenCalledTimes(1));
    expect(saved.map((body) => body.confirmed_account_id)).toEqual([
      null,
      ACCOUNT.id,
      ACCOUNT.id,
    ]);
    expect(saved[2]).toMatchObject({ organization_id: "org-acme" });
  });

  it("forgets the confirmation when the email changes", async () => {
    const saved: Record<string, unknown>[] = [];
    waiting(() => []);
    server.use(http.post(SETUPS, askAboutTheAccount(saved)));
    renderPage();
    await fillIn();
    type(form(), "Organization name", "Acme Inc");
    fireEvent.click(submitButton());
    fireEvent.click(
      await form().findByRole("button", {
        name: "It's the customer's account",
      }),
    );
    await form().findByRole("button", { name: "Use Acme" });

    type(form(), "Customer email", "sam@globex.test");
    fireEvent.click(submitButton());

    await waitFor(() => expect(saved).toHaveLength(3));
    expect(saved[2]).toMatchObject({
      email: "sam@globex.test",
      confirmed_account_id: null,
    });
  });

  it("says when someone signed up without showing the email is theirs", async () => {
    waiting(() => [{ ...SETUP, state: "email_not_verified" }]);
    renderPage();

    const row = await screen.findByTestId("customer-setup");
    expect(within(row).getByText("Email not verified")).toBeDefined();
    expect(within(row).getByText(/Once they verify it/)).toBeDefined();
  });

  it("says when an account is closed, and when the credits were there already", async () => {
    waiting(() => [{ ...SETUP, state: "account_unavailable" }]);
    server.use(
      http.post(SETUPS, () =>
        HttpResponse.json({
          organization: ORGANIZATION,
          organization_created: false,
          credits_skipped: true,
          pending: null,
        }),
      ),
    );
    renderPage();
    const row = await screen.findByTestId("customer-setup");
    expect(within(row).getByText("Account closed or banned")).toBeDefined();
    await fillIn();
    fireEvent.click(submitButton());

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          description: expect.stringContaining("No credits were added"),
        }),
      ),
    );
  });

  function askFirst(saved: Record<string, unknown>[]) {
    return async ({ request }: { request: Request }) => {
      const body: Record<string, unknown> = await request.json();
      saved.push(body);
      const isPlain =
        body.organization_id === "org-acme" || body.create_another === true;
      return HttpResponse.json(
        isPlain
          ? { organization: ORGANIZATION, organization_created: false }
          : {
              organization: null,
              pending: null,
              choice: {
                without_plan: [{ id: "org-acme", name: "Acme" }],
                named: "Acme Inc",
              },
            },
      );
    };
  }

  it.each([
    ["Use Acme", { organization_id: "org-acme", organization_name: null }],
    [
      "Create Acme Inc",
      {
        organization_id: null,
        organization_name: "Acme Inc",
        create_another: true,
      },
    ],
  ])(
    "asks which organization is meant when they created another: %s",
    async (button, sent) => {
      const saved: Record<string, unknown>[] = [];
      waiting(() => []);
      server.use(http.post(SETUPS, askFirst(saved)));
      renderPage();
      await fillIn();
      type(form(), "Organization name", "Acme Inc");
      fireEvent.click(submitButton());

      expect(
        await screen.findByText(
          "They already created Acme, which has no plan. Is this for that one, or for a new organization called Acme Inc? Nothing is saved yet.",
        ),
      ).toBeDefined();
      expect(mockToast).not.toHaveBeenCalled();
      fireEvent.click(form().getByRole("button", { name: button }));

      await waitFor(() => expect(mockToast).toHaveBeenCalledTimes(1));
      expect(saved).toHaveLength(2);
      expect(saved[1]).toMatchObject({ ...sent, email: EMAIL, seats: 10 });
      expect(screen.queryByText(/Nothing is saved yet/)).toBeNull();
      expect(form().getByLabelText("Customer email")).toHaveProperty(
        "value",
        "",
      );
    },
  );

  it("asks the same when a waiting setup is changed, and drops the question once the form changes", async () => {
    const saved: Record<string, unknown>[] = [];
    waiting(() => [{ ...SETUP, organization_name: "Acme Inc" }]);
    server.use(http.put(`${SETUPS}/setup-1`, askFirst(saved)));
    renderPage();
    const row = await screen.findByTestId("customer-setup");
    fireEvent.click(
      within(row).getByRole("button", {
        name: `Change the setup for ${EMAIL}`,
      }),
    );
    const dialog = within(await screen.findByRole("dialog"));
    fireEvent.click(dialog.getByRole("button", { name: "Save setup" }));
    expect(
      await dialog.findByRole("button", { name: "Use Acme" }),
    ).toBeDefined();
    type(dialog, "Seats", "12");
    expect(dialog.queryByRole("button", { name: "Use Acme" })).toBeNull();
    fireEvent.click(dialog.getByRole("button", { name: "Save setup" }));
    fireEvent.click(await dialog.findByRole("button", { name: "Use Acme" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(saved[2]).toMatchObject({ organization_id: "org-acme", seats: 12 });
  });

  it("keeps the organization that was chosen until the admin chooses again", async () => {
    const saved: Record<string, unknown>[] = [];
    waiting(() => [
      {
        ...SETUP,
        state: "organization_unavailable",
        organization_id: "org-acme",
        organization_name: "Acme",
      },
    ]);
    server.use(
      http.put(`${SETUPS}/setup-1`, async ({ request }) => {
        saved.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ pending: SETUP });
      }),
    );
    renderPage();
    const row = await screen.findByTestId("customer-setup");
    expect(within(row).getByText("Organization not available")).toBeDefined();
    expect(within(row).getByText(/ for Acme · /)).toBeDefined();

    async function change(edit: (dialog: ReturnType<typeof within>) => void) {
      fireEvent.click(
        within(row).getByRole("button", {
          name: `Change the setup for ${EMAIL}`,
        }),
      );
      const dialog = within(await screen.findByRole("dialog"));
      expect(dialog.getByLabelText("Their organization")).toHaveProperty(
        "value",
        "Acme",
      );
      edit(dialog);
      fireEvent.click(dialog.getByRole("button", { name: "Save setup" }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    }
    await change((dialog) => type(dialog, "Seats", "12"));
    await change((dialog) => {
      fireEvent.click(dialog.getByRole("button", { name: "Choose again" }));
      type(dialog, "Organization name", "Acme Labs");
    });

    expect(saved).toMatchObject([
      { seats: 12, organization_id: "org-acme", organization_name: null },
      { organization_id: null, organization_name: "Acme Labs" },
    ]);
  });

  it("drops an answer to a form that has changed since", async () => {
    let answer = () => {};
    const held = new Promise<void>((resolve) => {
      answer = resolve;
    });
    const asked: Record<string, unknown>[] = [];
    waiting(() => []);
    server.use(
      http.post(SETUPS, async (info) => {
        const response = await askFirst(asked)(info);
        await held;
        return response;
      }),
    );
    renderPage();
    await fillIn();
    type(form(), "Organization name", "Acme Inc");
    fireEvent.click(submitButton());
    try {
      await waitFor(() => expect(asked).toHaveLength(1));
      type(form(), "Organization name", "Globex");
    } finally {
      answer();
    }

    await waitFor(() =>
      expect(submitButton().getAttribute("aria-busy")).not.toBe("true"),
    );
    await waitFor(() =>
      expect(submitButton()).toHaveProperty("disabled", false),
    );
    expect(
      screen.queryByRole("button", { name: "Create Acme Inc" }),
    ).toBeNull();
    expect(form().getByLabelText("Organization name")).toHaveProperty(
      "value",
      "Globex",
    );
  });

  // Holds each save until it is let go, and lets go whatever the test does.
  async function whileSaving(
    method: "post" | "put",
    answer: Record<string, unknown>,
    save: () => Promise<void>,
    edit: () => void,
  ) {
    let release = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    let isAsked = false;
    server.use(
      http[method](
        method === "post" ? SETUPS : `${SETUPS}/setup-1`,
        async () => {
          isAsked = true;
          await held;
          return HttpResponse.json(answer);
        },
      ),
    );
    await save();
    try {
      await waitFor(() => expect(isAsked).toBe(true));
      edit();
    } finally {
      release();
    }
    await waitFor(() => expect(mockToast).toHaveBeenCalledTimes(1));
  }

  it("names what was saved when a new setup was edited meanwhile, and keeps the edits", async () => {
    waiting(() => []);
    renderPage();

    await whileSaving(
      "post",
      { pending: { ...SETUP, organization_name: "Acme" } },
      async () => {
        await fillIn();
        type(form(), "Organization name", "Acme");
        fireEvent.click(submitButton());
      },
      () => {
        type(form(), "Customer email", "sam@globex.test");
        type(form(), "Organization name", "Globex");
        type(form(), "Seats", "99");
      },
    );

    expect(mockToast).toHaveBeenCalledWith({
      title: `Saved the setup for ${EMAIL} (Acme)`,
      description: expect.stringMatching(
        /Acme is created for them.*What you changed after that isn't saved yet\.$/,
      ),
      variant: "success",
    });
    expect(form().getByLabelText("Customer email")).toHaveProperty(
      "value",
      "sam@globex.test",
    );
    expect(form().getByLabelText("Organization name")).toHaveProperty(
      "value",
      "Globex",
    );
    expect(form().getByLabelText("Seats")).toHaveProperty("value", "99");
  });

  it("keeps the change as it is while it is saved, and closes once the setup is applied", async () => {
    let isApplied = false;
    waiting(() => (isApplied ? [] : [SETUP]));
    renderPage();
    const row = await screen.findByTestId("customer-setup");
    fireEvent.click(
      within(row).getByRole("button", {
        name: `Change the setup for ${EMAIL}`,
      }),
    );
    const dialog = within(await screen.findByRole("dialog"));

    await whileSaving(
      "put",
      { organization: ORGANIZATION, organization_created: true },
      async () => {
        type(dialog, "Organization name", "Acme");
        fireEvent.click(dialog.getByRole("button", { name: "Save setup" }));
      },
      () => {
        for (const field of [
          dialog.getByRole("combobox", { name: "Tier" }),
          dialog.getByLabelText("Seats"),
          dialog.getByLabelText("Organization name"),
          dialog.getByLabelText("Internal note"),
          dialog.getByRole("button", { name: "Clear last day" }),
        ]) {
          expect(field.closest("fieldset")).toHaveProperty("disabled", true);
        }
        expect(dialog.getByRole("combobox", { name: "Tier" })).toHaveProperty(
          "disabled",
          true,
        );
        fireEvent.keyDown(document.body, { key: "Escape" });
        expect(screen.getByRole("dialog")).toBeDefined();
        isApplied = true;
      },
    );

    expect(mockToast).toHaveBeenCalledWith({
      title: `Acme is ready for ${EMAIL}`,
      description: expect.not.stringMatching(/isn't saved yet/),
      variant: "success",
    });
    await waitFor(() =>
      expect(screen.queryByTestId("customer-setup")).toBeNull(),
    );
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("lists and changes a setup whose typed texts look like times", async () => {
    const at = "2027-02-01T00:00:00Z";
    const saved: Record<string, unknown>[] = [];
    waiting(() => [
      { ...SETUP, credit_reference: at, organization_name: at, note: at },
    ]);
    server.use(
      http.put(`${SETUPS}/setup-1`, async ({ request }) => {
        saved.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ pending: SETUP });
      }),
    );
    renderPage();
    const row = await screen.findByTestId("customer-setup");
    fireEvent.click(
      within(row).getByRole("button", {
        name: `Change the setup for ${EMAIL}`,
      }),
    );
    const dialog = within(await screen.findByRole("dialog"));
    fireEvent.click(dialog.getByRole("button", { name: "Save setup" }));

    await waitFor(() => expect(saved).toHaveLength(1));
    expect(saved[0]).toMatchObject({
      credit_reference: at,
      organization_name: at,
      note: at,
    });
  });

  it("keeps the end it was saved with until another day is chosen", async () => {
    const saved: Record<string, unknown>[] = [];
    waiting(() => [{ ...SETUP, ends_at: "2027-02-01T12:00:00Z" }]);
    server.use(
      http.put(`${SETUPS}/setup-1`, async ({ request }) => {
        saved.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ pending: SETUP });
      }),
    );
    renderPage();
    const row = await screen.findByTestId("customer-setup");
    for (const [label, value] of [
      ["Seats", "12"],
      ["Last day", "2027-02-03"],
    ]) {
      fireEvent.click(
        within(row).getByRole("button", {
          name: `Change the setup for ${EMAIL}`,
        }),
      );
      const dialog = within(await screen.findByRole("dialog"));
      type(dialog, label, value);
      fireEvent.click(dialog.getByRole("button", { name: "Save setup" }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    }

    expect(saved.map((terms) => terms.ends_at)).toEqual([
      "2027-02-01T12:00:00.000Z",
      "2027-02-04T00:00:00.000Z",
    ]);
  });

  it.each([
    ["choice_needed", "Choose an organization"],
    ["access_revoked", "Access taken back"],
    ["tier_unknown", "Tier not known yet"],
  ])("says what a setup that is %s waits for", async (state, label) => {
    waiting(() => [{ ...SETUP, state }]);
    renderPage();

    const row = await screen.findByTestId("customer-setup");
    expect(within(row).getByText(label)).toBeDefined();
  });

  it("shows the last day as the same day in every time zone", async () => {
    vi.stubEnv("TZ", "Pacific/Kiritimati");
    try {
      waiting(() => [SETUP]);
      renderPage();
      const row = await screen.findByTestId("customer-setup");
      expect(within(row).getByText(/through 31 Jan 2027/)).toBeDefined();
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("pages the setups that are waiting, and leaves a page that emptied", async () => {
    let many = Array.from({ length: 27 }, (_, index) => ({
      ...SETUP,
      id: `setup-${index}`,
      email: `buyer-${index}@acme.test`,
    }));
    waiting(() => many);
    renderPage();

    expect(await screen.findByText("Page 1 of 2")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByText("buyer-26@acme.test")).toBeDefined();
    server.use(
      http.delete(`${SETUPS}/setup-26`, () => {
        many = many.slice(0, 25);
        return new HttpResponse(null, { status: 204 });
      }),
    );
    const last = screen.getAllByTestId("customer-setup")[1];
    fireEvent.click(
      within(last).getByRole("button", {
        name: "Cancel setup for buyer-26@acme.test",
      }),
    );
    const dialog = within(await screen.findByRole("dialog"));
    fireEvent.click(dialog.getByRole("button", { name: "Cancel setup" }));

    expect(await screen.findByText("buyer-0@acme.test")).toBeDefined();
    await waitFor(() => expect(screen.queryByText(/^Page /)).toBeNull());
  });
});
