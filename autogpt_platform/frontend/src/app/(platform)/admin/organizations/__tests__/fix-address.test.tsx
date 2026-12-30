import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import {
  accounts,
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

const NEW = "nicholas@acme.example";
const OTHER = {
  ...SETUP,
  id: "setup-2",
  email: "paula@saltmarsh.test",
  organization_name: "Saltmarsh",
};

function serve(...posts: Parameters<typeof answers>) {
  const steps: string[] = [];
  const canceling = answers({ status: 204 });
  const saving = answers(...posts);
  server.use(
    http.delete(`${SETUPS}/setup-1`, (info) => {
      steps.push("cancel");
      return canceling.handler(info);
    }),
    http.post(SETUPS, (info) => {
      steps.push("save");
      return saving.handler(info);
    }),
  );
  return { steps, sent: saving.sent };
}

const ABOUT = "They bake bread.\nForty cafes buy it.";
const HAD = [
  ["Organization", "Acme"],
  ["Plan", "Business, 15 seats"],
  ["Last day", "Jun 30, 2027"],
  ["Credits", "$2,500.00 for INV-1042"],
  ["Note", "Annual plan"],
  ["About", ABOUT],
];

function had(dialog: Awaited<ReturnType<typeof findDialog>>) {
  return dialog
    .getAllByRole("term")
    .map((term) => [term.textContent, term.nextElementSibling?.textContent]);
}

function owned(name: string, hasPlan = false) {
  return {
    ...ORGANIZATION,
    org_id: `org-${name}`,
    name,
    owner_user_id: "user-9",
    plan: hasPlan
      ? { tier: "PRO", seats: 2, status: "active", in_effect: true }
      : null,
  };
}

async function openFixAddress(setup = SETUP) {
  let isGone = false;
  waiting(() => (isGone ? [OTHER] : [setup, OTHER]));
  server.events.on("response:mocked", ({ request, response }) => {
    if (request.method === "DELETE" && response.ok) isGone = true;
  });
  render(<TeamCustomers />);
  press(
    await openRecord(setup.organization_name ?? "No name yet"),
    "Fix the address",
  );
  return findDialog("Fix the address");
}

async function check(
  dialog: Awaited<ReturnType<typeof findDialog>>,
  address: string,
) {
  type(dialog, "New address", address);
  press(dialog, "Check");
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
  server.events.removeAllListeners();
});

describe("Fix the address", () => {
  it("cancels the setup, then saves the same terms for the new address", async () => {
    const checked = accounts();
    const { steps, sent } = serve({ body: { pending: SETUP } });
    const dialog = await openFixAddress({ ...SETUP, gave_access: true });
    expect(dialog.getByText(EMAIL)).toBeDefined();
    expect(dialog.getByRole("button", { name: "Move it" })).toHaveProperty(
      "disabled",
      true,
    );
    expect(dialog.getByRole("button", { name: "Check" })).toHaveProperty(
      "disabled",
      true,
    );
    await expectTypingKept(dialog.getByLabelText("New address"), NEW);
    press(dialog, "Check");
    expect(await dialog.findByText(`No account uses ${NEW} yet`)).toBeDefined();
    expect(checked).toEqual([NEW]);
    expect(
      dialog.getByText(
        `The setup moves to ${NEW}, with the same plan, seats, last day and credits. Organizations turn off for ${EMAIL}.`,
      ),
    ).toBeDefined();
    expect(steps).toEqual([]);
    press(dialog, "Move it");

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith({
        title: `Moved the setup to ${NEW}.`,
        variant: "success",
      }),
    );
    expect(steps).toEqual(["cancel", "save"]);
    expect(sent).toEqual([{ ...UNCHANGED, email: NEW }]);
  });

  it("asks whose account has the new address, and doesn't carry the old account's organization over", async () => {
    accounts({ email: NEW, id: "user-9" });
    const { sent } = serve({ body: { pending: SETUP } });
    const dialog = await openFixAddress({
      ...SETUP,
      organization_id: "org-acme",
    });
    await check(dialog, NEW);
    expect(
      await dialog.findByText("Is this the buyer's account?"),
    ).toBeDefined();
    expect(dialog.getByRole("button", { name: "Move it" })).toHaveProperty(
      "disabled",
      true,
    );
    press(dialog, "Yes, it's theirs");
    press(dialog, "Move it");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({
      email: NEW,
      organization_id: null,
      organization_name: null,
      confirmed_account_id: "user-9",
    });
  });

  it("moves nothing to an address a setup waits for already, or that couldn't be checked", async () => {
    accounts();
    const { steps } = serve({ body: { pending: SETUP } });
    const dialog = await openFixAddress();
    await check(dialog, OTHER.email);
    expect(
      await dialog.findByText(/A setup for this address is already waiting/),
    ).toBeDefined();
    expect(dialog.getByRole("button", { name: "Move it" })).toHaveProperty(
      "disabled",
      true,
    );

    server.use(
      http.get(
        "*/api/auth/admin/list-users",
        answers({ status: 500, body: { message: "Down" } }).handler,
      ),
    );
    await check(dialog, NEW);
    expect(
      await dialog.findByText("Couldn't check this address."),
    ).toBeDefined();
    expect(dialog.getByRole("button", { name: "Move it" })).toHaveProperty(
      "disabled",
      true,
    );
    expect(steps).toEqual([]);
  });

  it("saves nothing for the new address when the old setup couldn't be canceled", async () => {
    accounts();
    const { sent } = serve({ body: { pending: SETUP } });
    server.use(
      http.delete(
        `${SETUPS}/setup-1`,
        answers({
          status: 409,
          body: {
            detail:
              "The customer signed in while this was being canceled. Reload to see where it stands.",
          },
        }).handler,
      ),
    );
    const dialog = await openFixAddress();
    await check(dialog, NEW);
    await dialog.findByText(`No account uses ${NEW} yet`);
    press(dialog, "Move it");

    expect(
      await dialog.findByText(/The customer signed in while this was/),
    ).toBeDefined();
    expect(sent).toEqual([]);
    expect(dialog.getByRole("button", { name: "Keep it" })).toBeDefined();
  });

  it("says that nothing waits when the new one is refused, keeps what was typed, and tries only that again", async () => {
    accounts();
    const { steps } = serve(
      {
        status: 409,
        body: { detail: "This account is being erased, so nothing was saved." },
      },
      { body: { pending: SETUP } },
    );
    const dialog = await openFixAddress({ ...SETUP, about: ABOUT });
    await check(dialog, NEW);
    await dialog.findByText(`No account uses ${NEW} yet`);
    press(dialog, "Move it");

    expect(
      await dialog.findByText(
        `The setup for ${EMAIL} is canceled, but the new one wasn't saved: This account is being erased, so nothing was saved. Nothing waits for either address now.`,
      ),
    ).toBeDefined();
    expect(dialog.getByLabelText("New address")).toHaveProperty("value", NEW);
    // Nothing else holds what it had, so it is all here, and only the dialog's
    // own buttons close it.
    expect(had(dialog)).toEqual(HAD);
    expect(dialog.getAllByRole("button", { name: "Close" })).toHaveLength(1);
    expect(mockToast).not.toHaveBeenCalled();
    press(dialog, "Try again");
    await waitFor(() =>
      expect(screen.queryByText("Fix the address")).toBeNull(),
    );
    expect(steps).toEqual(["cancel", "save", "save"]);
  });

  it("shows everything the setup had when it isn't known whether it was canceled", async () => {
    accounts();
    const { sent } = serve({ body: { pending: SETUP } });
    server.use(
      http.delete(`${SETUPS}/setup-1`, answers({ status: 0 }).handler),
    );
    const dialog = await openFixAddress({ ...SETUP, about: ABOUT });
    await check(dialog, NEW);
    await dialog.findByText(`No account uses ${NEW} yet`);
    expect(dialog.queryAllByRole("term")).toEqual([]);
    press(dialog, "Move it");

    expect(
      await dialog.findByText(/it isn't known whether the setup was canceled/),
    ).toBeDefined();
    expect(had(dialog)).toEqual(HAD);
    expect(sent).toEqual([]);
  });

  it("goes on with the save when only the cancel's answer was lost", async () => {
    accounts();
    const { sent } = serve({ body: { pending: SETUP } });
    server.use(
      // The page's list notices it as well (openFixAddress).
      http.delete(`${SETUPS}/setup-1`, answers({ status: 0 }).handler),
    );
    const dialog = await openFixAddress();
    server.use(
      http.get(SETUPS, () =>
        HttpResponse.json({
          setups: [OTHER],
          total: 1,
          page: 1,
          page_size: 50,
        }),
      ),
    );
    await check(dialog, NEW);
    await dialog.findByText(`No account uses ${NEW} yet`);
    press(dialog, "Move it");

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith({
        title: `Moved the setup to ${NEW}.`,
        variant: "success",
      }),
    );
    expect(sent).toEqual([{ ...UNCHANGED, email: NEW }]);
  });

  it("looks before it cancels again when it wasn't known, and saves once", async () => {
    accounts();
    const { sent } = serve({ body: { pending: SETUP } });
    const canceling = answers(
      { status: 0 },
      { status: 404, body: { detail: "This setup isn't waiting any more." } },
    );
    let list: "down" | "gone" = "down";
    const dialog = await openFixAddress();
    server.use(
      http.delete(`${SETUPS}/setup-1`, canceling.handler),
      http.get(SETUPS, () =>
        list === "down"
          ? HttpResponse.json({}, { status: 500 })
          : HttpResponse.json({
              setups: [OTHER],
              total: 1,
              page: 1,
              page_size: 50,
            }),
      ),
    );
    await check(dialog, NEW);
    await dialog.findByText(`No account uses ${NEW} yet`);
    press(dialog, "Move it");
    await dialog.findByText(/it isn't known whether the setup was canceled/);
    expect(sent).toEqual([]);
    list = "gone";
    press(dialog, "Move it");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(canceling.sent).toHaveLength(1);
  });

  it("asks which organization it is for before it cancels anything", async () => {
    accounts({
      email: NEW,
      id: "user-9",
      organizations: [owned("Acme"), owned("Lab")],
    });
    const { steps, sent } = serve({ body: { pending: SETUP } });
    const dialog = await openFixAddress();
    await check(dialog, NEW);
    await dialog.findByText("Is this the buyer's account?");
    press(dialog, "Yes, it's theirs");
    const move = dialog.getByRole("button", { name: "Move it" });
    expect(move).toHaveProperty("disabled", true);
    fireEvent.click(dialog.getByRole("radio", { name: /^A new one/ }));
    // The setup's own name, which they use already.
    expect(
      dialog.getByText(
        "They already have an organization called Acme, so this one needs another name.",
      ),
    ).toBeDefined();
    expect(move).toHaveProperty("disabled", true);
    fireEvent.click(dialog.getByRole("radio", { name: /^Lab/ }));
    expect(steps).toEqual([]);
    fireEvent.click(move);

    await waitFor(() => expect(steps).toEqual(["cancel", "save"]));
    expect(sent[0]).toMatchObject({
      email: NEW,
      organization_id: "org-Lab",
      organization_name: null,
    });
  });

  it("asks for another name before it cancels when they have one of that name with a plan", async () => {
    accounts({
      email: NEW,
      id: "user-9",
      organizations: [owned("acme", true)],
    });
    const { steps, sent } = serve({ body: { pending: SETUP } });
    const dialog = await openFixAddress();
    await check(dialog, NEW);
    await dialog.findByText("Is this the buyer's account?");
    press(dialog, "Yes, it's theirs");
    expect(
      dialog.getByText(/^They already have an organization called Acme/),
    ).toBeDefined();
    type(dialog, "Organization", "Acme Two");
    expect(steps).toEqual([]);
    press(dialog, "Move it");

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({
      organization_id: null,
      organization_name: "Acme Two",
      create_another: true,
    });
  });

  it("leads to the setup that waits for the new address already", async () => {
    accounts();
    const dialog = await openFixAddress();
    await check(dialog, OTHER.email);
    fireEvent.click(
      await dialog.findByRole("button", { name: "Show that setup" }),
    );

    expect(await findDialog("Saltmarsh")).toBeDefined();
    expect(
      screen.queryByRole("dialog", { name: "Fix the address" }),
    ).toBeNull();
  });

  it("doesn't claim to know what became of a save that wasn't answered", async () => {
    accounts();
    serve({ status: 0 });
    const dialog = await openFixAddress();
    await check(dialog, NEW);
    await dialog.findByText(`No account uses ${NEW} yet`);
    press(dialog, "Move it");

    expect(
      await dialog.findByText(/it isn't known whether it was saved/),
    ).toBeDefined();
    expect(screen.queryByText(/Nothing waits for either address/)).toBeNull();
  });

  it("asks which of their organizations is meant once the server does", async () => {
    accounts({ email: NEW, id: "user-9" });
    const { steps, sent } = serve(
      {
        body: {
          choice: {
            without_plan: [{ id: "org-lab", name: "Acme Lab" }],
            named: "Acme",
          },
        },
      },
      { body: { organization: ORGANIZATION, organization_created: false } },
    );
    const dialog = await openFixAddress();
    await check(dialog, NEW);
    await dialog.findByText("Is this the buyer's account?");
    press(dialog, "Yes, it's theirs");
    press(dialog, "Move it");
    expect(
      await dialog.findByText(
        `The setup for ${EMAIL} is canceled. Nothing is saved for ${NEW} until you answer this.`,
      ),
    ).toBeDefined();
    fireEvent.click(dialog.getByRole("radio", { name: /^Acme Lab/ }));
    press(dialog, "Give it to Acme Lab");

    await waitFor(() => expect(sent).toHaveLength(2));
    expect(steps).toEqual(["cancel", "save", "save"]);
    expect(sent[1]).toMatchObject({
      email: NEW,
      confirmed_account_id: "user-9",
      organization_id: "org-lab",
      organization_name: null,
    });
  });

  it("doesn't start on a setup whose last day has passed, which the server would refuse once it is canceled", async () => {
    const dialog = await openFixAddress({
      ...SETUP,
      state: "ended",
      ends_at: "2025-12-01T00:00:00Z",
    });

    expect(
      dialog.getByText(/The plan's last day has already passed/),
    ).toBeDefined();
    expect(dialog.queryByLabelText("New address")).toBeNull();
    expect(dialog.getByRole("button", { name: "Move it" })).toHaveProperty(
      "disabled",
      true,
    );
  });
});
