import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import { expectPrivate } from "./setups";

const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: expectPrivate(mockToast) }),
}));

const GRANT = {
  user_id: "user-1",
  email: "maya@acme.test",
  name: "Maya Chen",
  granted_at: "2026-11-02T10:00:00Z",
  granted_by_user_id: "admin-1",
  granted_by_email: "admin@agpt.co",
  note: "Team plan trial",
};

function page(grants: (typeof GRANT)[]) {
  return { grants, total: grants.length, page: 1, page_size: 25 };
}

function accessStatus(
  hasAccess: boolean,
  owned: { org_name: string; enabled: boolean }[] = [],
) {
  return {
    user_id: GRANT.user_id,
    email: GRANT.email,
    grant: hasAccess ? GRANT : null,
    inherited_from: [],
    owned_organizations: owned.map((org) => ({
      org_id: `org-${org.org_name.toLowerCase()}`,
      ...org,
    })),
    has_access: hasAccess,
  };
}

async function openTurnOffDialog(owned: Parameters<typeof accessStatus>[1]) {
  server.use(
    http.get("*/api/admin/org-access", () => HttpResponse.json(page([GRANT]))),
    http.get("*/api/admin/org-access/users/:userId", () =>
      HttpResponse.json(accessStatus(true, owned)),
    ),
  );
  render(<TeamCustomers />);
  const row = await screen.findByTestId("org-access-row");
  fireEvent.click(within(row).getByRole("button", { name: "Turn off" }));
  return screen.findByRole("dialog");
}

beforeEach(() => {
  mockToast.mockReset();
});

describe("Organization access", () => {
  it("lists the accounts an admin gave organizations", async () => {
    server.use(
      http.get("*/api/admin/org-access", () =>
        HttpResponse.json(page([GRANT])),
      ),
    );

    render(<TeamCustomers />);

    const row = await screen.findByTestId("org-access-row");
    expect(within(row).getByText("maya@acme.test")).toBeDefined();
    expect(within(row).getByText(/Team plan trial/)).toBeDefined();
    expect(within(row).getByText(/by admin@agpt\.co/)).toBeDefined();
  });

  it("turns organizations on for the account an email names", async () => {
    let posted: unknown = null;
    server.use(
      http.get("*/api/admin/org-access", () =>
        HttpResponse.json(page(posted ? [GRANT] : [])),
      ),
      http.post("*/api/admin/org-access/by-email", async ({ request }) => {
        posted = await request.json();
        return HttpResponse.json(accessStatus(true));
      }),
    );

    render(<TeamCustomers />);
    expect(
      await screen.findByText("No account has organizations yet."),
    ).toBeDefined();
    fireEvent.change(screen.getByLabelText("Account email"), {
      target: { value: " maya@acme.test " },
    });
    fireEvent.change(screen.getByLabelText("Note"), {
      target: { value: "Team plan trial" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Turn on" }));

    await waitFor(() =>
      expect(posted).toEqual({
        email: "maya@acme.test",
        note: "Team plan trial",
      }),
    );
    expect(await screen.findByTestId("org-access-row")).toBeDefined();
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({ variant: "success" }),
    );
  });

  it("names the team organizations turning an account on switches on too", async () => {
    server.use(
      http.get("*/api/admin/org-access", () => HttpResponse.json(page([]))),
      http.post("*/api/admin/org-access/by-email", () =>
        HttpResponse.json(
          accessStatus(true, [
            { org_name: "Acme", enabled: true },
            { org_name: "Beta", enabled: true },
          ]),
        ),
      ),
    );

    render(<TeamCustomers />);
    fireEvent.change(await screen.findByLabelText("Account email"), {
      target: { value: "maya@acme.test" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Turn on" }));

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Organizations are on for maya@acme.test",
          description:
            "The team organizations they own are on too: Acme, Beta.",
          variant: "success",
        }),
      ),
    );
  });

  it("shows why an email could not be turned on", async () => {
    server.use(
      http.get("*/api/admin/org-access", () => HttpResponse.json(page([]))),
      http.post("*/api/admin/org-access/by-email", () =>
        HttpResponse.json(
          { detail: "No account uses that email" },
          { status: 404 },
        ),
      ),
    );

    render(<TeamCustomers />);
    fireEvent.change(await screen.findByLabelText("Account email"), {
      target: { value: "nobody@acme.test" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Turn on" }));

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Couldn't turn organizations on",
          variant: "destructive",
        }),
      ),
    );
  });

  it("turns organizations off once the admin confirms", async () => {
    let removed: string | null = null;
    server.use(
      http.get("*/api/admin/org-access", () =>
        HttpResponse.json(page(removed ? [] : [GRANT])),
      ),
      http.delete("*/api/admin/org-access/users/:userId", ({ params }) => {
        removed = String(params.userId);
        return HttpResponse.json(accessStatus(false));
      }),
    );

    render(<TeamCustomers />);
    const row = await screen.findByTestId("org-access-row");
    fireEvent.click(within(row).getByRole("button", { name: "Turn off" }));
    const dialog = await screen.findByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Turn off" }));

    await waitFor(() => expect(removed).toBe("user-1"));
    expect(
      await screen.findByText("No account has organizations yet."),
    ).toBeDefined();
  });

  it("names the team organizations turning an account off also turns off", async () => {
    const dialog = await openTurnOffDialog([
      { org_name: "Acme", enabled: true },
      { org_name: "Beta", enabled: true },
      { org_name: "Gamma", enabled: false },
    ]);

    expect(
      await within(dialog).findByText(
        "This also turns off the team organizations they own: Acme, Beta. " +
          "Organizations they only belong to stay on.",
      ),
    ).toBeDefined();
  });

  it("says that a setup for an address they haven't verified goes on waiting", async () => {
    const waiting = /still waiting for this address.*cancel it/;
    server.use(
      http.get("*/api/admin/org-access", () =>
        HttpResponse.json(page([GRANT])),
      ),
      http.get("*/api/admin/org-access/users/:userId", () =>
        HttpResponse.json({ ...accessStatus(true), setup_keeps_waiting: true }),
      ),
      http.delete("*/api/admin/org-access/users/:userId", () =>
        HttpResponse.json({
          ...accessStatus(false),
          setup_keeps_waiting: true,
        }),
      ),
    );
    render(<TeamCustomers />);
    const row = await screen.findByTestId("org-access-row");
    fireEvent.click(within(row).getByRole("button", { name: "Turn off" }));
    const dialog = await screen.findByRole("dialog");
    expect(await within(dialog).findByText(waiting)).toBeDefined();
    fireEvent.click(within(dialog).getByRole("button", { name: "Turn off" }));

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith({
        title: `Organizations are off for ${GRANT.email}`,
        description: expect.stringMatching(waiting),
        variant: "success",
      }),
    );
  });

  it("says when turning an account off reaches no organization", async () => {
    const dialog = await openTurnOffDialog([
      { org_name: "Gamma", enabled: false },
    ]);

    expect(
      await within(dialog).findByText(
        "They own no team organization that is on.",
      ),
    ).toBeDefined();
  });
});
