import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import {
  DESIGN,
  GENERAL,
  ORG_ID,
} from "@/app/(platform)/teams/__tests__/fixtures";
import {
  NADIA,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { ConnectServiceDialog } from "../ConnectServiceDialog";

const signedIn = vi.hoisted(() => ({
  now: new Promise<{ code: string; state: string }>(() => {}),
}));

vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: () => null,
  openOAuthPopup: () => ({
    promise: signedIn.now,
    cleanup: { abort: vi.fn() },
    popupBlocked: false,
    fallbackBlocked: false,
  }),
}));

beforeEach(() => signInAs(NADIA));
afterEach(signOut);

it("keeps a sign-in that began before anybody asked whose it is the person's own", async () => {
  const { promise, resolve } = Promise.withResolvers<{
    code: string;
    state: string;
  }>();
  signedIn.now = promise;
  const made = { id: "made", provider: "google", type: "oauth2", title: "x" };
  const given = vi.fn();
  serveTeam();
  server.use(
    getGetV1ListProvidersMockHandler([
      {
        name: "google",
        service: "google",
        description: "Mail",
        supported_auth_types: ["oauth2"],
      },
    ]),
    getGetV2ListWorkspacesMockHandler([
      GENERAL,
      { ...DESIGN, is_team_admin: true },
    ]),
    http.get("*/api/integrations/:provider/login", () =>
      HttpResponse.json({ login_url: "https://x.test", state_token: "s" }),
    ),
    http.post("*/api/integrations/:provider/callback", () =>
      HttpResponse.json(made),
    ),
    http.post("*/api/integrations/credentials/:id/give", () => {
      given();
      return HttpResponse.json({});
    }),
  );
  const onConnected = vi.fn();
  const dialogOf = (askWhose?: { orgID: string; preset: null }) => (
    <ConnectServiceDialog
      open
      onOpenChange={vi.fn()}
      initialProviderId="google"
      onConnected={onConnected}
      askWhose={askWhose}
    />
  );
  const { rerender } = render(dialogOf());
  const dialog = within(await screen.findByRole("dialog"));
  await userEvent.click(
    await dialog.findByRole("button", { name: /Google|Sign in|Continue/ }),
  );

  rerender(dialogOf({ orgID: ORG_ID, preset: null }));
  const design = await dialog.findByRole("radio", { name: /^Design/ });
  expect(design.getAttribute("aria-disabled")).toBe("true");

  resolve({ code: "c", state: "s" });
  await waitFor(() => expect(onConnected).toHaveBeenCalledWith(made));
  expect(given).not.toHaveBeenCalled();
});
