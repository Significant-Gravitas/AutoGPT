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

// React's generated element ids (`_r_1_`) number every id made before them,
// so an unrelated provider's id would move them.
function stableIDs(html: string) {
  return html.replace(/_r_[0-9a-z]+_/g, "_r_id_");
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

  // A personal account's menu, as the org list answers it: its one personal
  // organization. Taken from dev's menu and kept unchanged: organizations
  // reach it only through that answer, so the menu of an account with them
  // off must not change at all.
  it("renders a personal account's organization as it always has", async () => {
    serveOrgCreation(false);
    seedStore({
      activeOrgID: PERSONAL_ORG.id,
      activeTeamID: null,
      orgs: [PERSONAL_ORG],
      teams: [],
    });
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    const { container } = render(<AccountMenuOrgList />, { queryClient });

    await flagsAnswered(queryClient);
    expect(stableIDs(container.innerHTML)).toMatchInlineSnapshot(
      `"<div class="flex flex-col gap-2 p-2"><div class="flex flex-col gap-0.5"><span class="px-2 py-1 text-caption font-medium text-foreground-subtle uppercase">Organizations</span><button type="button" aria-current="true" class="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-body text-foreground-body hover:bg-surface-hover"><div data-slot="avatar" class="relative flex shrink-0 overflow-hidden rounded-full h-5 w-5"><span data-slot="avatar-fallback" aria-hidden="true" class="absolute inset-0 flex items-center justify-center rounded-full bg-transparent text-foreground-secondary [&amp;>svg]:h-full [&amp;>svg]:w-full text-caption"><svg viewBox="0 0 80 80" fill="none" role="img" xmlns="http://www.w3.org/2000/svg" width="40" height="40"><mask id="_r_id_" maskUnits="userSpaceOnUse" x="0" y="0" width="80" height="80"><rect width="80" height="80" rx="160" fill="#FFFFFF"></rect></mask><g mask="url(#_r_id_)"><rect width="80" height="80" fill="#C20D90"></rect><path filter="url(#filter__r_id_)" d="M32.414 59.35L50.376 70.5H72.5v-71H33.728L26.5 13.381l19.057 27.08L32.414 59.35z" fill="#92A1C6" transform="translate(-4 4) rotate(-148 40 40) scale(1.4)"></path><path filter="url(#filter__r_id_)" style="mix-blend-mode: overlay;" d="M22.216 24L0 46.75l14.108 38.129L78 86l-3.081-59.276-22.378 4.005 12.972 20.186-23.35 27.395L22.215 24z" fill="#146A7C" transform="translate(-6 -6) rotate(-222 40 40) scale(1.4)"></path></g><defs><filter id="filter__r_id_" filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB"><feFlood flood-opacity="0" result="BackgroundImageFix"></feFlood><feBlend in="SourceGraphic" in2="BackgroundImageFix" result="shape"></feBlend><feGaussianBlur stdDeviation="7" result="effect1_foregroundBlur"></feGaussianBlur></filter></defs></svg></span></div><span class="flex-1 truncate text-left">Jane's Org</span><span data-slot="text" class="font-sans text-caption font-normal text-foreground-subtle leading-4">Personal</span><svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" color="currentColor" class="text-success" stroke-width="2" stroke="currentColor" data-slot="icon"><path d="M5 14L8.5 17.5L19 6.5" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2"></path></svg></button></div></div>"`,
    );
  });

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
