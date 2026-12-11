import {
  getDeleteV2RevokeInvitationMockHandler,
  getGetV2ListPendingInvitationsMockHandler,
  getPostV2CreateInvitationMockHandler,
  getPostV2ResendInvitationMockHandler,
} from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { InvitationCreateResponse } from "@/app/api/__generated__/models/invitationCreateResponse";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { InvitationsSection } from "../InvitationsSection";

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

const PENDING: InvitationResponse = {
  id: "inv-1",
  email: "pending@acme.test",
  is_admin: false,
  is_billing_manager: false,
  expires_at: new Date("2026-12-17T00:00:00Z"),
  created_at: new Date("2026-12-10T00:00:00Z"),
  team_ids: [],
};

// The server builds the link on the frontend address it emails, which can
// differ from the page's own (a preview, a proxy).
const EMAILED_FRONTEND = "https://platform.example.com";

function created(changes: Partial<InvitationCreateResponse> = {}) {
  return {
    ...PENDING,
    id: "inv-2",
    email: "new@acme.test",
    token: "tok-new",
    email_sent: true,
    join_url: linkFor("tok-new"),
    ...changes,
  };
}

const originalClipboard = Object.getOwnPropertyDescriptor(
  globalThis.navigator,
  "clipboard",
);

function installClipboard(writeText: ReturnType<typeof vi.fn>) {
  Object.defineProperty(globalThis.navigator, "clipboard", {
    configurable: true,
    value: { writeText },
  });
}

function linkFor(token: string) {
  return `${EMAILED_FRONTEND}/org/invite/${token}`;
}

async function invite(email = "new@acme.test") {
  render(<InvitationsSection orgId="org-1" isAdmin />);
  await userEvent.type(
    await screen.findByPlaceholderText("teammate@example.com"),
    email,
  );
  await userEvent.click(screen.getByRole("button", { name: "Invite" }));
  return screen.findByTestId("org-invitation-link");
}

beforeEach(() => {
  toastSpy.mockClear();
  server.use(
    getGetV2ListWorkspacesMockHandler([]),
    getGetV2ListPendingInvitationsMockHandler(() => [PENDING]),
  );
});

afterEach(() => {
  if (originalClipboard) {
    Object.defineProperty(globalThis.navigator, "clipboard", originalClipboard);
  } else {
    // @ts-expect-error: a missing clipboard stays missing across tests
    delete globalThis.navigator.clipboard;
  }
});

describe("InvitationsSection: the invitation's link", () => {
  it("shows the new invitation's link with a copy button, and says it was emailed", async () => {
    server.use(getPostV2CreateInvitationMockHandler(() => created()));

    const notice = await invite();

    expect(within(notice).getByText(linkFor("tok-new"))).toBeDefined();
    expect(
      within(notice).getByText("Invitation link for new@acme.test"),
    ).toBeDefined();
    expect(
      within(notice).getByText(linkFor("tok-new")).closest(".ph-no-capture"),
    ).not.toBeNull();
    expect(toastSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Invitation emailed to new@acme.test",
        variant: "success",
      }),
    );

    const writeText = vi.fn().mockResolvedValue(undefined);
    installClipboard(writeText);
    fireEvent.click(
      within(notice).getByRole("button", { name: "Copy invitation link" }),
    );

    await waitFor(() =>
      expect(writeText).toHaveBeenCalledWith(linkFor("tok-new")),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Invitation link copied" }),
      ),
    );
  });

  it("offers a link on this page's address when the server has no frontend address", async () => {
    server.use(
      getPostV2CreateInvitationMockHandler(() =>
        created({ email_sent: false, join_url: null }),
      ),
    );

    const notice = await invite();

    expect(
      within(notice).getByText(`${window.location.origin}/org/invite/tok-new`),
    ).toBeDefined();
  });

  it("says the email didn't go when it didn't, and asks for the link to be sent by hand", async () => {
    server.use(
      getPostV2CreateInvitationMockHandler(() =>
        created({ email_sent: false }),
      ),
    );

    const notice = await invite();

    expect(
      within(notice).getByText("Send this link to new@acme.test"),
    ).toBeDefined();
    expect(toastSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Invitation made for new@acme.test",
        description:
          "We couldn't email it, so copy its link below and send it yourself.",
      }),
    );
    expect(toastSpy).not.toHaveBeenCalledWith(
      expect.objectContaining({ title: expect.stringMatching(/emailed|sent/) }),
    );
  });

  it("shows the new link after a resend, and says the earlier one stopped working", async () => {
    server.use(
      getPostV2ResendInvitationMockHandler(() => ({
        ...PENDING,
        token: "tok-rotated",
        email_sent: true,
        join_url: linkFor("tok-rotated"),
      })),
    );
    render(<InvitationsSection orgId="org-1" isAdmin />);

    await userEvent.click(
      await screen.findByRole("button", { name: "Resend" }),
    );

    const notice = await screen.findByTestId("org-invitation-link");
    expect(within(notice).getByText(linkFor("tok-rotated"))).toBeDefined();
    expect(toastSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "New invitation emailed to pending@acme.test",
        description:
          "You can also copy its link below. The earlier link no longer works.",
      }),
    );
  });

  it("says when copying fails, so the link can be copied by hand", async () => {
    server.use(getPostV2CreateInvitationMockHandler(() => created()));
    const notice = await invite();
    installClipboard(vi.fn().mockRejectedValue(new Error("denied")));

    fireEvent.click(
      within(notice).getByRole("button", { name: "Copy invitation link" }),
    );

    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Couldn't copy the link",
          variant: "destructive",
        }),
      ),
    );
  });

  it("stops offering the link once it is hidden, or its invitation is revoked", async () => {
    server.use(
      getPostV2CreateInvitationMockHandler(() =>
        created({ email: PENDING.email }),
      ),
      getDeleteV2RevokeInvitationMockHandler(),
    );

    const notice = await invite(PENDING.email);
    fireEvent.click(
      within(notice).getByRole("button", { name: "Hide the invitation link" }),
    );
    expect(screen.queryByTestId("org-invitation-link")).toBeNull();

    await userEvent.type(
      screen.getByPlaceholderText("teammate@example.com"),
      PENDING.email,
    );
    await userEvent.click(screen.getByRole("button", { name: "Invite" }));
    await screen.findByTestId("org-invitation-link");
    fireEvent.click(screen.getByRole("button", { name: "Revoke" }));
    await waitFor(() =>
      expect(screen.queryByTestId("org-invitation-link")).toBeNull(),
    );
  });
});
