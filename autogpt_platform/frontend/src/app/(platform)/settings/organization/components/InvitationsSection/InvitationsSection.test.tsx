import {
  getGetV2ListPendingInvitationsMockHandler,
  getPostV2ResendInvitationMockHandler,
} from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { InvitationCreateResponse } from "@/app/api/__generated__/models/invitationCreateResponse";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { describe, expect, it, vi } from "vitest";
import { InvitationsSection } from "./InvitationsSection";

const toastSpy = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return {
    ...actual,
    toast: (...args: Parameters<typeof actual.toast>) => toastSpy(...args),
  };
});

const NO_FREE_SEATS =
  "All 3 seats on this organization's plan are taken by members and pending invitations. Ask AutoGPT to add seats, or revoke a pending invitation.";

const PENDING_INVITE: InvitationResponse = {
  id: "inv-1",
  email: "pending@acme.test",
  is_admin: false,
  is_billing_manager: false,
  expires_at: new Date("2026-08-01T00:00:00Z"),
  created_at: new Date("2026-07-01T00:00:00Z"),
  team_ids: [],
};

const RESEND_RESPONSE: InvitationCreateResponse = {
  ...PENDING_INVITE,
  token: "tok-new",
};

describe("InvitationsSection", () => {
  it("resends a pending invitation and refreshes the list", async () => {
    let listCalls = 0;
    let resendUrl = "";
    const resendSpy = vi.fn();

    server.use(
      getGetV2ListWorkspacesMockHandler([]),
      getGetV2ListPendingInvitationsMockHandler(() => {
        listCalls += 1;
        return [PENDING_INVITE];
      }),
      getPostV2ResendInvitationMockHandler((info) => {
        resendSpy();
        resendUrl = info.request.url;
        return RESEND_RESPONSE;
      }),
    );

    render(<InvitationsSection orgId="org-1" isAdmin />);

    await screen.findByText("pending@acme.test");
    const listCallsBeforeResend = listCalls;

    await userEvent.click(screen.getByRole("button", { name: "Resend" }));

    await waitFor(() => expect(resendSpy).toHaveBeenCalledTimes(1));
    expect(resendUrl).toContain("/api/orgs/org-1/invitations/inv-1/resend");
    await waitFor(() =>
      expect(listCalls).toBeGreaterThan(listCallsBeforeResend),
    );
  });

  it("disables Revoke while a Resend is in flight so both can't run on one invite", async () => {
    server.use(
      getGetV2ListWorkspacesMockHandler([]),
      getGetV2ListPendingInvitationsMockHandler(() => [PENDING_INVITE]),
      getPostV2ResendInvitationMockHandler(async () => {
        // Keep the resend mutation pending long enough to observe the guard.
        await delay(50);
        return RESEND_RESPONSE;
      }),
    );

    render(<InvitationsSection orgId="org-1" isAdmin />);
    await screen.findByText("pending@acme.test");

    const revokeBefore = screen.getByRole("button", {
      name: "Revoke",
    }) as HTMLButtonElement;
    expect(revokeBefore.disabled).toBe(false);

    await userEvent.click(screen.getByRole("button", { name: "Resend" }));

    // While the resend is in flight, Revoke on the row is disabled, preventing
    // conflicting mutations (and conflicting success toasts) on one invitation.
    await waitFor(() => {
      const revoke = screen.getByRole("button", {
        name: "Revoke",
      }) as HTMLButtonElement;
      expect(revoke.disabled).toBe(true);
    });

    // Once the resend settles, Revoke is interactive again.
    await waitFor(() => {
      const revoke = screen.getByRole("button", {
        name: "Revoke",
      }) as HTMLButtonElement;
      expect(revoke.disabled).toBe(false);
    });
  });

  it("keeps a resend refused for want of a seat on the section, not in a toast", async () => {
    server.use(
      getGetV2ListWorkspacesMockHandler([]),
      getGetV2ListPendingInvitationsMockHandler(() => [PENDING_INVITE]),
      http.post("*/api/orgs/:orgId/invitations/:invitationId/resend", () =>
        HttpResponse.json({ detail: NO_FREE_SEATS }, { status: 409 }),
      ),
    );
    toastSpy.mockClear();

    render(<InvitationsSection orgId="org-1" isAdmin />);
    await screen.findByText("pending@acme.test");

    await userEvent.click(screen.getByRole("button", { name: "Resend" }));

    const refusal = await screen.findByText(NO_FREE_SEATS);
    expect(refusal.getAttribute("role")).toBe("alert");
    expect(toastSpy).not.toHaveBeenCalledWith(
      expect.objectContaining({ variant: "destructive" }),
    );
  });

  it("renders nothing for non-admins", () => {
    render(<InvitationsSection orgId="org-1" isAdmin={false} />);

    expect(screen.queryByTestId("org-invitations-section")).toBeNull();
  });
});
