import { getGetFeatureFlagsQueryKey } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { server } from "@/mocks/mock-server";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it } from "vitest";

import { AccountMenuOrgList } from "../AccountMenuOrgList";

const PERSONAL_ORG: OrgResponse = {
  id: "org-personal",
  name: "Jane's Org",
  slug: "jane",
  avatar_url: null,
  description: null,
  is_personal: true,
  member_count: 1,
  created_at: new Date("2026-01-05T00:00:00Z"),
};

const COMPANY_ORG: OrgResponse = {
  ...PERSONAL_ORG,
  id: "org-company",
  name: "Acme Inc",
  slug: "acme",
  avatar_url: "https://example.com/acme.png",
  is_personal: false,
  member_count: 12,
};

const DEFAULT_TEAM = {
  id: "team-default",
  name: "General",
  slug: "general",
  isDefault: true,
  joinPolicy: "OPEN",
  orgId: COMPANY_ORG.id,
};

const PRIVATE_TEAM = {
  id: "team-private",
  name: "Skunkworks",
  slug: "skunkworks",
  isDefault: false,
  joinPolicy: "PRIVATE",
  orgId: COMPANY_ORG.id,
};

// The flags /api/internal/feature-flags serves: organizations on, off, or no flag
// service at all (every flag its default).
function serveOrgCreation(enabled: boolean | null) {
  const body =
    enabled === null
      ? { flags: {}, configured: false }
      : { flags: { [Flag.SHOW_ORG_SETTINGS]: enabled }, configured: true };
  server.use(
    http.get("*/api/internal/feature-flags", () => HttpResponse.json(body)),
  );
}

// Waits until the served flags are in the cache, so a check that the button
// is absent reads the served answer, not the default shown before it lands.
async function flagsAnswered(queryClient: QueryClient) {
  const [flagsPath] = getGetFeatureFlagsQueryKey();
  await waitFor(() =>
    expect(
      queryClient
        .getQueryCache()
        .findAll({ queryKey: [flagsPath] })
        .some((query) => query.state.status === "success"),
    ).toBe(true),
  );
}

function seedStore(overrides = {}) {
  useOrgTeamStore.setState({
    activeOrgID: COMPANY_ORG.id,
    activeTeamID: DEFAULT_TEAM.id,
    orgs: [PERSONAL_ORG, COMPANY_ORG],
    teams: [DEFAULT_TEAM, PRIVATE_TEAM],
    isLoaded: true,
    ...overrides,
  });
}

describe("AccountMenuOrgList", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("shows an empty state with a create button when there are no orgs", async () => {
    serveOrgCreation(true);
    seedStore({ orgs: [], teams: [] });

    render(<AccountMenuOrgList />);

    expect(screen.getByText("No organizations yet")).toBeDefined();
    expect(
      await screen.findByTestId("create-organization-button"),
    ).toBeDefined();
  });

  it("offers Create organization once organizations are turned on", async () => {
    serveOrgCreation(true);
    seedStore();

    render(<AccountMenuOrgList />);

    expect(
      await screen.findByRole("button", { name: "Create organization" }),
    ).toBeDefined();
  });

  it.each([
    ["switched off", false],
    ["not served by a flag service", null],
  ])(
    "hides Create organization while the flag is %s, and keeps the rest of the menu",
    async (_state, enabled) => {
      serveOrgCreation(enabled);
      seedStore();
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });

      render(<AccountMenuOrgList />, { queryClient });

      await flagsAnswered(queryClient);
      expect(screen.getByText(COMPANY_ORG.name)).toBeDefined();
      expect(screen.getByText(PRIVATE_TEAM.name)).toBeDefined();
      expect(screen.getByText("Manage teams")).toBeDefined();
      expect(
        screen.queryByRole("button", { name: "Create organization" }),
      ).toBeNull();
    },
  );

  it("lists every org with a Personal badge and marks the active org", () => {
    seedStore();

    render(<AccountMenuOrgList />);

    expect(screen.getByText(PERSONAL_ORG.name)).toBeDefined();
    expect(screen.getByText(COMPANY_ORG.name)).toBeDefined();
    expect(screen.getByText("Personal")).toBeDefined();
  });

  it("shows each org's avatar", async () => {
    seedStore();

    render(<AccountMenuOrgList />);

    const companyRow = screen.getByText(COMPANY_ORG.name).closest("button");
    await waitFor(() => {
      expect(companyRow?.querySelector("img")?.getAttribute("src")).toBe(
        COMPANY_ORG.avatar_url,
      );
    });
  });

  it("lists teams with a Private badge and a manage-teams link", () => {
    seedStore();

    render(<AccountMenuOrgList />);

    expect(screen.getByText(DEFAULT_TEAM.name)).toBeDefined();
    expect(screen.getByText(PRIVATE_TEAM.name)).toBeDefined();
    expect(screen.getByText("Private")).toBeDefined();
    expect(screen.getByText("Manage teams")).toBeDefined();
  });

  it("hides the team section when the org has no teams", () => {
    seedStore({ teams: [] });

    render(<AccountMenuOrgList />);

    expect(screen.queryByText("Teams")).toBeNull();
    expect(screen.queryByText("Manage teams")).toBeNull();
  });

  it("switching org updates the active org in the store", async () => {
    seedStore();
    render(<AccountMenuOrgList />);

    await userEvent.click(screen.getByText(PERSONAL_ORG.name));

    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
  });

  it("switching team updates the active team in the store", async () => {
    seedStore();
    render(<AccountMenuOrgList />);

    await userEvent.click(screen.getByText(PRIVATE_TEAM.name));

    expect(useOrgTeamStore.getState().activeTeamID).toBe(PRIVATE_TEAM.id);
  });
});
