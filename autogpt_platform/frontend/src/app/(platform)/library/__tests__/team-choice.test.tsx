import { getGetV2ListLibraryFoldersMockHandler } from "@/app/api/__generated__/endpoints/folders/folders.msw";
import { getGetV1ListAllExecutionsMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2ListFavoriteLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import LibraryPage from "../page";

vi.mock("posthog-js", () => ({ default: { capture: vi.fn() } }));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "team-choice-user", created_at: "2026-10-01T00:00:00Z" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  useOnboarding: () => ({ state: null, completeStep: vi.fn() }),
  default: ({ children }: { children: ReactNode }) => children,
}));

function team(id: string, name: string, isDefault = false) {
  return {
    id,
    name,
    slug: name.toLowerCase(),
    isDefault,
    joinPolicy: "OPEN",
    orgId: "org-1",
  };
}

// Both kinds of organization hold teams here, so a picker that decided from
// the store alone would show in either.
function seedOrganization(isPersonal: boolean) {
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [
      {
        id: "org-1",
        name: "Acme",
        slug: "acme",
        avatarUrl: null,
        isPersonal,
        memberCount: isPersonal ? 1 : 3,
      },
    ],
    teams: [team("team-home", "Default", true), team("team-b", "Research")],
    isLoaded: true,
  });
}

beforeEach(() => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  window.localStorage.clear();
  const page = { total_pages: 1, current_page: 1 };
  server.use(
    getGetV2ListLibraryAgentsMockHandler({
      ...getGetV2ListLibraryAgentsResponseMock(),
      agents: [
        {
          ...getGetV2ListLibraryAgentsResponseMock().agents[0],
          name: "Morning digest",
          organization_id: "org-1",
          team_id: null,
        },
      ],
      pagination: { ...page, total_items: 1, page_size: 20 },
    }),
    getGetV2ListFavoriteLibraryAgentsMockHandler({
      agents: [],
      pagination: { ...page, total_items: 0, page_size: 10 },
    }),
    getGetV2ListLibraryFoldersMockHandler({
      folders: [],
      pagination: { ...page, total_items: 0, page_size: 20 },
    }),
    getGetV1ListAllExecutionsMockHandler([]),
  );
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

async function openImport() {
  render(<LibraryPage />);
  await userEvent.click(screen.getAllByTestId("import-button")[0]);
  const dialog = await screen.findByRole("dialog", { name: "Import" });
  await userEvent.click(
    within(dialog).getByRole("tab", { name: "AutoGPT workflow" }),
  );
  await within(dialog).findByRole("textbox", { name: "Workflow name" });
  return dialog;
}

async function openNewFolder() {
  render(<LibraryPage />);
  await userEvent.click(
    await screen.findByRole("button", { name: "Create folder" }),
  );
  const dialog = await screen.findByRole("dialog", { name: "Create Folder" });
  await within(dialog).findByText("Folder name");
  return dialog;
}

describe.each([
  { where: "a team organization", isPersonal: false, offered: true },
  { where: "a personal workspace", isPersonal: true, offered: false },
])("Library create dialogs in $where", ({ isPersonal, offered }) => {
  beforeEach(() => seedOrganization(isPersonal));

  test(`importing a workflow ${offered ? "offers" : "offers no"} team`, async () => {
    const dialog = await openImport();

    expect(
      within(dialog).queryByRole("button", { name: "Change the team" }) !==
        null,
    ).toBe(offered);
  });

  test(`a new folder ${offered ? "offers" : "offers no"} team`, async () => {
    const dialog = await openNewFolder();

    expect(
      within(dialog).queryByRole("button", { name: "Change the team" }) !==
        null,
    ).toBe(offered);
  });
});
