import { CreateSurface } from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

const mockDuplicate = vi.fn();
let mockCanDuplicate = true;
let mockIsDuplicating = false;
let mockIsCheckingLibrary = false;
const mockUseCreateTeamSelection = vi.fn();

vi.mock("../../../hooks/useDuplicateGraph", () => ({
  useDuplicateGraph: () => ({
    duplicate: mockDuplicate,
    isDuplicating: mockIsDuplicating,
    canDuplicate: mockCanDuplicate,
    isCheckingLibrary: mockIsCheckingLibrary,
  }),
}));

vi.mock("../../../hooks/useBuilderTenantScope", () => ({
  useBuilderTenantScope: () => ({
    organizationId: "org-workflow",
    teamId: null,
    isReady: true,
  }),
}));

vi.mock("@/components/contextual/TeamPicker/useCreateTeamSelection", () => ({
  useCreateTeamSelection: (...args: unknown[]) =>
    mockUseCreateTeamSelection(...args),
}));

import { ReadOnlyBanner } from "../ReadOnlyBanner";

function selection(hasTeams: boolean) {
  return { teamId: null, setTeamId: vi.fn(), hasTeams, isReady: true };
}

describe("ReadOnlyBanner", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockCanDuplicate = true;
    mockIsDuplicating = false;
    mockIsCheckingLibrary = false;
    mockUseCreateTeamSelection.mockReturnValue(selection(false));
  });

  afterEach(() => {
    delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  });

  test("offers teams only from the organization the copy goes to", () => {
    // The selection hook is mocked. The active organization here has a team,
    // so a picker that decided from the store would render; it shows only
    // when the banner passes the selection's hasTeams.
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    useOrgTeamStore.setState({
      activeOrgID: "org-active",
      activeTeamID: null,
      orgs: [
        {
          id: "org-active",
          name: "Active",
          slug: "active",
          avatarUrl: null,
          isPersonal: false,
          memberCount: 2,
        },
      ],
      teams: [
        {
          id: "team-active",
          name: "Growth",
          slug: "growth",
          isDefault: false,
          joinPolicy: "OPEN",
          orgId: "org-active",
        },
      ],
      isLoaded: true,
    });
    const { rerender } = render(<ReadOnlyBanner />);

    expect(mockUseCreateTeamSelection).toHaveBeenCalledWith(
      CreateSurface.BuilderDuplicate,
      "org-workflow",
    );
    expect(screen.queryByRole("combobox")).toBeNull();

    mockUseCreateTeamSelection.mockReturnValue(selection(true));
    rerender(<ReadOnlyBanner />);
    expect(
      screen.getByRole("combobox", { name: "Duplicate into team" }),
    ).toBeDefined();
  });

  test("shows the Duplicate CTA when the agent can be duplicated", () => {
    render(<ReadOnlyBanner />);

    const button = screen.getByRole("button", { name: /duplicate/i });
    expect(button).not.toBeNull();
    expect(screen.getByText(/Duplicate it to make changes/i)).not.toBeNull();

    fireEvent.click(button);
    expect(mockDuplicate).toHaveBeenCalledTimes(1);
  });

  test("explains how to enable duplication and hides the CTA when it cannot duplicate", () => {
    mockCanDuplicate = false;
    render(<ReadOnlyBanner />);

    expect(screen.queryByRole("button", { name: /duplicate/i })).toBeNull();
    expect(
      screen.getByText(/Add it to your library to enable duplication/i),
    ).not.toBeNull();
  });

  test("shows the Duplicate CTA disabled while the library lookup is in flight", () => {
    mockCanDuplicate = false;
    mockIsCheckingLibrary = true;
    render(<ReadOnlyBanner />);

    const button = screen.getByRole("button", {
      name: /duplicate/i,
    }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(screen.getByText(/Duplicate it to make changes/i)).not.toBeNull();
    expect(
      screen.queryByText(/Add it to your library to enable duplication/i),
    ).toBeNull();
  });

  test("announces the read-only state to assistive technology", () => {
    const { container } = render(<ReadOnlyBanner />);

    const banner = container.querySelector('[data-id="read-only-banner"]');
    expect(banner?.getAttribute("role")).toBe("status");
    expect(banner?.getAttribute("aria-live")).toBe("polite");
  });

  test("can be dismissed", () => {
    const { container } = render(<ReadOnlyBanner />);

    expect(
      container.querySelector('[data-id="read-only-banner"]'),
    ).not.toBeNull();

    fireEvent.click(screen.getByRole("button", { name: /dismiss/i }));

    expect(container.querySelector('[data-id="read-only-banner"]')).toBeNull();
  });
});
