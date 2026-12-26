import { getPatchV2UpdateOrganizationMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { UpdateOrgRequest } from "@/app/api/__generated__/models/updateOrgRequest";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import OrganizationSettingsPage from "../page";
import {
  ADMIN_MEMBER,
  PERSONAL_ORG,
  PLAIN_MEMBER,
  TEAM_ORG,
  membersViewedAs,
  mockOrg,
  mockOrgDetails,
  seedActiveOrg,
} from "./fixtures";

// The organization's two switches for its members' own computers. The server
// here keeps them as the real one does: the screens read as off while the
// computers are.

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

const PATCH_URL = "http://localhost:3000/api/proxy/api/orgs/:orgId";
let stored = { computers: true, screens: true };
let saved: UpdateOrgRequest[] = [];

function org(): OrgResponse {
  return {
    ...TEAM_ORG,
    members_computers_allowed: stored.computers,
    members_screens_allowed: stored.computers && stored.screens,
  };
}

function setFlag(name: string, value: "true" | "false") {
  vi.stubEnv(`NEXT_PUBLIC_FORCE_FLAG_${name}`, value);
}

async function openSettings(args: Parameters<typeof mockOrg>[0] = {}) {
  mockOrg({ ...args, org: org() });
  mockOrgDetails(org);
  render(
    <>
      <OrganizationSettingsPage />
      <Toaster />
    </>,
  );
  await screen.findByTestId("org-profile-section");
  return userEvent.setup();
}

const computersSwitch = () =>
  screen.getByRole("switch", { name: "Members can use their own computers" });
const screensSwitch = () =>
  screen.getByRole("switch", {
    name: "Otto can see and control their screens",
  });

function isOn(control: HTMLElement) {
  return control.getAttribute("aria-checked") === "true";
}

function switches() {
  return { computers: isOn(computersSwitch()), screens: isOn(screensSwitch()) };
}

describe("Members' computers in the organization settings", () => {
  beforeEach(() => {
    window.localStorage.clear();
    stored = { computers: true, screens: true };
    saved = [];
    setFlag("SHOW_ORG_SETTINGS", "true");
    setFlag("LOCAL_PC_EXECUTOR", "true");
    seedActiveOrg(TEAM_ORG);
    server.use(
      getPatchV2UpdateOrganizationMockHandler(async ({ request }) => {
        const change = (await request.json()) as UpdateOrgRequest;
        saved.push(change);
        stored = {
          computers: change.members_computers_allowed ?? stored.computers,
          screens: change.members_screens_allowed ?? stored.screens,
        };
        return org();
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("sits between the profile and the danger zone, both switches on until turned off", async () => {
    await openSettings();

    const headings = screen
      .getAllByRole("heading", { level: 2 })
      .map((heading) => heading.textContent);
    expect(headings).toEqual(["Profile", "Members' computers", "Danger zone"]);
    expect(switches()).toEqual({ computers: true, screens: true });
    expect(
      screen.getByText(
        "Otto and their experts can work in a folder on a member's computer, in this organization's chats.",
      ),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Only after the member says yes, and only where the computer allows it.",
      ),
    ).toBeDefined();
  });

  it("saves as it is toggled, and takes the screens along with the computers", async () => {
    const user = await openSettings();

    await user.click(computersSwitch());

    await waitFor(() =>
      expect(switches()).toEqual({ computers: false, screens: false }),
    );
    expect(screensSwitch()).toHaveProperty("disabled", true);
    await waitFor(() =>
      expect(saved).toEqual([{ members_computers_allowed: false }]),
    );

    // On again, the screens are as they were: that switch was never touched.
    await waitFor(() => expect(stored.computers).toBe(false));
    await user.click(computersSwitch());
    await waitFor(() =>
      expect(switches()).toEqual({ computers: true, screens: true }),
    );
  });

  it("turns off only the screens", async () => {
    const user = await openSettings();

    await user.click(screensSwitch());

    await waitFor(() =>
      expect(switches()).toEqual({ computers: true, screens: false }),
    );
    await waitFor(() =>
      expect(saved).toEqual([{ members_screens_allowed: false }]),
    );
  });

  it("flips back and says so when it could not be saved", async () => {
    let refuse = () => {};
    const refused = new Promise<void>((resolve) => (refuse = resolve));
    server.use(
      http.patch(PATCH_URL, async () => {
        await refused;
        return HttpResponse.json(
          { detail: "Could not reach the database" },
          { status: 500 },
        );
      }),
    );
    const user = await openSettings();

    await user.click(computersSwitch());
    try {
      await waitFor(() =>
        expect(switches()).toEqual({ computers: false, screens: false }),
      );
    } finally {
      refuse();
    }

    expect(
      await screen.findByText("Failed to update organization"),
    ).toBeDefined();
    expect(screen.getByText("Could not reach the database")).toBeDefined();
    await waitFor(() =>
      expect(switches()).toEqual({ computers: true, screens: true }),
    );
  });

  it("lets an admin change them", async () => {
    const user = await openSettings({ members: membersViewedAs(ADMIN_MEMBER) });

    await user.click(screensSwitch());

    await waitFor(() =>
      expect(saved).toEqual([{ members_screens_allowed: false }]),
    );
  });

  it("shows them to a plain member as it shows the profile, to read only", async () => {
    stored = { computers: true, screens: false };
    const user = await openSettings({ members: membersViewedAs(PLAIN_MEMBER) });

    expect(switches()).toEqual({ computers: true, screens: false });
    for (const control of [
      screen.getByLabelText("Name"),
      computersSwitch(),
      screensSwitch(),
    ]) {
      expect(control).toHaveProperty("disabled", true);
    }
    await user.click(computersSwitch());
    expect(saved).toEqual([]);
  });

  it("isn't there for a viewer without Local PC", async () => {
    setFlag("LOCAL_PC_EXECUTOR", "false");

    await openSettings();

    expect(screen.queryByText("Members' computers")).toBeNull();
    expect(screen.queryByRole("switch")).toBeNull();
  });

  it("isn't there in a personal organization", async () => {
    seedActiveOrg(PERSONAL_ORG);
    mockOrg({ org: PERSONAL_ORG });
    render(<OrganizationSettingsPage />);

    expect(await screen.findByTestId("org-profile-section")).toBeDefined();
    expect(screen.queryByText("Members' computers")).toBeNull();
  });
});
