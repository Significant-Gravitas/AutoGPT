import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import OrganizationSettingsPage from "../page";
import {
  OWNER_MEMBER,
  PENDING_INVITATION_FROM_OTHER_ORG,
  PERSONAL_ORG,
  mockOrg,
  seedActiveOrg,
} from "./fixtures";

const toastSpy = vi.hoisted(() => vi.fn());

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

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

function mockPersonalOrg(canCreateOrganization = true) {
  mockOrg({
    org: PERSONAL_ORG,
    members: [OWNER_MEMBER],
    canCreateOrganization,
  });
}

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

describe("Personal organization settings", () => {
  beforeEach(() => {
    window.localStorage.clear();
    toastSpy.mockClear();
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    seedActiveOrg(PERSONAL_ORG);
  });

  it("shows only General settings, with no members or invitations", async () => {
    mockPersonalOrg();
    render(<OrganizationSettingsPage />);

    expect(await screen.findByTestId("org-profile-section")).toBeDefined();
    expect(screen.queryByRole("tablist")).toBeNull();
    expect(screen.queryByTestId("org-members-section")).toBeNull();
    expect(screen.queryByTestId("org-invitations-section")).toBeNull();
    expect(screen.queryByTestId("org-team-spend-section")).toBeNull();
    expect(screen.queryByText("Members")).toBeNull();
  });

  it("offers to create a team organization", async () => {
    mockPersonalOrg();
    render(<OrganizationSettingsPage />);

    const prompt = await screen.findByTestId("create-team-org-prompt");
    expect(within(prompt).getByText("Want to work with others?")).toBeDefined();
    await userEvent.click(
      within(prompt).getByRole("button", {
        name: "Create a team organization",
      }),
    );

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByPlaceholderText("Acme Inc.")).toBeDefined();
    expect(
      within(dialog).getByRole("button", { name: "Create organization" }),
    ).toBeDefined();
  });

  it("hides creating a team organization from an account that can't create one", async () => {
    mockPersonalOrg(false);
    render(<OrganizationSettingsPage />);

    await screen.findByTestId("org-profile-section");
    await waitFor(() => {
      expect(screen.queryByTestId("create-team-org-prompt")).toBeNull();
    });
  });

  it("still shows pending invitations, each with Accept and Decline", async () => {
    mockOrg({
      org: PERSONAL_ORG,
      members: [OWNER_MEMBER],
      myInvitations: [PENDING_INVITATION_FROM_OTHER_ORG],
    });
    render(<OrganizationSettingsPage />);

    const invitations = await screen.findByTestId("my-invitations-section");
    expect(within(invitations).getByText("Other Corp")).toBeDefined();
    expect(
      within(invitations).getByRole("button", {
        name: "Accept the invitation to Other Corp",
      }),
    ).toBeDefined();
    expect(
      within(invitations).getByRole("button", {
        name: "Decline the invitation to Other Corp",
      }),
    ).toBeDefined();
  });
});
