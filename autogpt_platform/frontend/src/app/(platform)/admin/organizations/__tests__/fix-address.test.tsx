import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { http } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";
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
} from "./setups";

const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: mockToast }),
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

async function openFixAddress(setup = SETUP) {
  let isGone = false;
  waiting(() => (isGone ? [OTHER] : [setup, OTHER]));
  server.events.on("response:mocked", ({ request }) => {
    if (request.method === "DELETE") isGone = true;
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
    const dialog = await openFixAddress();
    await check(dialog, NEW);
    await dialog.findByText(`No account uses ${NEW} yet`);
    press(dialog, "Move it");

    expect(
      await dialog.findByText(
        `The setup for ${EMAIL} is canceled, but the new one wasn't saved: This account is being erased, so nothing was saved. Nothing waits for either address now.`,
      ),
    ).toBeDefined();
    expect(dialog.getByLabelText("New address")).toHaveProperty("value", NEW);
    expect(mockToast).not.toHaveBeenCalled();
    press(dialog, "Try again");
    await waitFor(() =>
      expect(screen.queryByText("Fix the address")).toBeNull(),
    );
    expect(steps).toEqual(["cancel", "save", "save"]);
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
    dialog.getByRole("radio", { name: /Acme Lab/ }).click();
    await waitFor(() => press(dialog, "Give it to Acme Lab"));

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
