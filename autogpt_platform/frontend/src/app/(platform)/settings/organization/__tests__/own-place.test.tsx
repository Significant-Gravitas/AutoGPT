import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import { useOrgTeamStore } from "@/services/org-team/store";
import userEvent from "@testing-library/user-event";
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
  window.history.replaceState(null, "", "/settings/organization");
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  window.history.replaceState(null, "", "/");
});

// The organization gives way to the person's own place on the page now open.
function openOwnPlace() {
  act(() => {
    const { setActiveOrg, setLoaded, setOrgs } = useOrgTeamStore.getState();
    setOrgs([storeOrg(PERSONAL_ORG)]);
    setActiveOrg(PERSONAL_ORG.id);
    setLoaded(true);
  });
}

it("opens Home, with the invitation that waits, in your own place", async () => {
  seedActiveOrg(PERSONAL_ORG);
  mockOrg({ org: PERSONAL_ORG, members: [OWNER_MEMBER] });
  render(<OrganizationSettingsPage />);

  await waitFor(() =>
    expect(replace).toHaveBeenCalledWith("/home?invitation=waiting"),
  );
  expect(screen.queryByRole("heading", { name: "Organization" })).toBeNull();
});

it.each([
  ["", false],
  [", though the page is mounted anew", true],
])(
  "opens Home alone for whoever leaves the organization from here%s",
  async (_, isMountedAnew) => {
    seedActiveOrg(TEAM_ORG);
    mockOrg();
    const { unmount } = render(<OrganizationSettingsPage />);
    await screen.findByRole("heading", { name: "Organization" });
    expect(replace).not.toHaveBeenCalled();

    if (isMountedAnew) unmount();
    openOwnPlace();
    if (isMountedAnew) render(<OrganizationSettingsPage />);

    await waitFor(() => expect(replace.mock.calls).toEqual([["/home"]]));
  },
);

it.each([
  ["switched on another page", "/library"],
  ["left an organization here", "/settings/organization"],
])(
  "opens Home with the invitation for whoever %s before",
  async (_, leftOn) => {
    seedActiveOrg(TEAM_ORG);
    window.history.replaceState(null, "", leftOn);
    openOwnPlace();
    // Home has opened since, and now they follow an old link.
    act(() => useOrgTeamStore.getState().arriveAt("/home"));
    window.history.replaceState(null, "", "/settings/organization");
    render(<OrganizationSettingsPage />);

    await waitFor(() =>
      expect(replace.mock.calls).toEqual([["/home?invitation=waiting"]]),
    );
  },
);

it("offers to try again when it can't be told whose personal organization is open", async () => {
  seedActiveOrg(PERSONAL_ORG);
  const theirs = { ...PERSONAL_ORG, id: "org-theirs" };
  useOrgTeamStore.setState({
    orgs: [storeOrg(PERSONAL_ORG), storeOrg(theirs)],
  });
  mockOrg({ org: PERSONAL_ORG });
  render(<OrganizationSettingsPage />);
  act(() => useOrgTeamStore.getState().stopAwaitingPersonalOrg());

  await userEvent.click(screen.getByRole("button", { name: "Try Again" }));

  expect(useOrgTeamStore.getState().missesPersonalOrg).toBe(true);
  expect(replace).not.toHaveBeenCalled();
});
