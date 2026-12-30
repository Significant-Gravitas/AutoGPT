import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import { useOrgTeamStore } from "@/services/org-team/store";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import OrganizationSettingsPage from "../page";
import {
  OWNER_MEMBER,
  PERSONAL_ORG,
  TEAM_ORG,
  mockOrg,
  seedActiveOrg,
  storeOrg,
} from "./fixtures";

const replace = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), replace, prefetch: vi.fn() }),
  usePathname: () => "/settings/organization",
  useSearchParams: () => new URLSearchParams("tab=invitations"),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

beforeEach(() => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  replace.mockClear();
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

it("opens Home, with the invitation that waits, in your own place", async () => {
  seedActiveOrg(PERSONAL_ORG);
  mockOrg({ org: PERSONAL_ORG, members: [OWNER_MEMBER] });
  render(<OrganizationSettingsPage />);

  await waitFor(() =>
    expect(replace).toHaveBeenCalledWith("/home?invitation=waiting"),
  );
  expect(screen.queryByRole("heading", { name: "Organization" })).toBeNull();
});

it("opens Home alone for whoever leaves the organization from here", async () => {
  seedActiveOrg(TEAM_ORG);
  mockOrg();
  render(<OrganizationSettingsPage />);
  await screen.findByRole("heading", { name: "Organization" });
  expect(replace).not.toHaveBeenCalled();

  act(() =>
    useOrgTeamStore.setState({
      activeOrgID: PERSONAL_ORG.id,
      orgs: [storeOrg(PERSONAL_ORG)],
    }),
  );

  await waitFor(() => expect(replace.mock.calls).toEqual([["/home"]]));
});
