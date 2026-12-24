import type { Org } from "@/services/org-team/store";
import {
  getGetV2GetPersonalOrganizationContextMockHandler,
  getGetV2GetPersonalOrganizationContextResponseMock,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AccountMenuOrgList } from "../AccountMenuOrgList";

const PERSONAL_ORG: Org = {
  id: "org-personal",
  name: "Jane's Org",
  slug: "jane",
  avatarUrl: null,
  isPersonal: true,
  memberCount: 1,
};

const COMPANY_ORG: Org = {
  ...PERSONAL_ORG,
  id: "org-company",
  name: "Acme Inc",
  slug: "acme",
  avatarUrl: "https://example.com/acme.png",
  isPersonal: false,
  memberCount: 12,
};

// Teams still exist as a product concept (org-settings teams tab, badges,
// filters) but are no longer context switches, so the switcher list must
// ignore them entirely. We seed teams here to prove they never surface.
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

// GET /api/orgs/default: whether this account may create an organization.
function mayCreateOrganizations(allowed: boolean) {
  server.use(
    getGetV2GetPersonalOrganizationContextMockHandler(
      getGetV2GetPersonalOrganizationContextResponseMock({
        can_create_organization: allowed,
      }),
    ),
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
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    window.localStorage.clear();
    mayCreateOrganizations(true);
  });

  afterEach(() => {
    delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  });

  it("renders nothing until the org store has loaded", () => {
    seedStore({ isLoaded: false });

    render(<AccountMenuOrgList />);

    expect(screen.queryByTestId("create-organization-button")).toBeNull();
    expect(screen.queryByText("No organizations yet")).toBeNull();
  });

  it.each(["false", undefined])(
    "hides existing organizations and creation when the flag is %s",
    (flagValue) => {
      if (flagValue === undefined) {
        delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
      } else {
        process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = flagValue;
      }
      seedStore();
      const { container } = render(<AccountMenuOrgList />);

      expect(container.textContent).toBe("");
      expect(screen.queryByTestId("create-organization-button")).toBeNull();
    },
  );

  it("shows an empty state with a create button when there are no orgs", async () => {
    seedStore({ orgs: [], teams: [] });

    render(<AccountMenuOrgList />);

    expect(screen.getByText("No organizations yet")).toBeDefined();
    expect(
      await screen.findByTestId("create-organization-button"),
    ).toBeDefined();
  });

  it("lists every org with a Personal badge and marks the active org", () => {
    seedStore();

    render(<AccountMenuOrgList />);

    expect(screen.getByText(PERSONAL_ORG.name)).toBeDefined();
    expect(screen.getByText(COMPANY_ORG.name)).toBeDefined();
    expect(screen.getByText("Personal")).toBeDefined();

    // The checkmark alone is invisible to screen readers — the active org has
    // to be exposed through aria-current as well.
    expect(
      screen
        .getByRole("button", { name: new RegExp(COMPANY_ORG.name) })
        .getAttribute("aria-current"),
    ).toBe("true");
    expect(
      screen
        .getByRole("button", { name: new RegExp(PERSONAL_ORG.name) })
        .getAttribute("aria-current"),
    ).toBeNull();
  });

  it("shows each org's avatar", async () => {
    seedStore();

    render(<AccountMenuOrgList />);

    const companyRow = screen.getByText(COMPANY_ORG.name).closest("button");
    await waitFor(() => {
      expect(companyRow?.querySelector("img")?.getAttribute("src")).toBe(
        COMPANY_ORG.avatarUrl,
      );
    });
  });

  it("never renders a teams section — teams are managed in org settings, not context switches", () => {
    seedStore();

    render(<AccountMenuOrgList />);

    expect(screen.queryByText("Teams")).toBeNull();
    expect(screen.queryByText("Manage teams")).toBeNull();
    expect(screen.queryByText(DEFAULT_TEAM.name)).toBeNull();
    expect(screen.queryByText(PRIVATE_TEAM.name)).toBeNull();
  });

  it("switching org updates the active org in the store and resets the active team", async () => {
    seedStore();
    render(<AccountMenuOrgList />);

    await userEvent.click(screen.getByText(PERSONAL_ORG.name));

    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
    expect(useOrgTeamStore.getState().activeTeamID).toBeNull();
  });

  it("tells the parent menu to close after an org is picked", async () => {
    const onSelect = vi.fn();
    seedStore();
    render(<AccountMenuOrgList onSelect={onSelect} />);

    await userEvent.click(screen.getByText(PERSONAL_ORG.name));

    expect(onSelect).toHaveBeenCalledTimes(1);
  });

  it("re-selecting the already-active org leaves state untouched", async () => {
    seedStore();
    render(<AccountMenuOrgList />);

    await userEvent.click(
      screen.getByRole("button", { name: new RegExp(COMPANY_ORG.name) }),
    );

    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
    expect(useOrgTeamStore.getState().activeTeamID).toBe(DEFAULT_TEAM.id);
  });

  it("opens the create-organization dialog when the create button is clicked", async () => {
    seedStore();
    render(<AccountMenuOrgList />);

    expect(screen.queryByText("URL slug")).toBeNull();

    await userEvent.click(
      await screen.findByTestId("create-organization-button"),
    );

    expect(await screen.findByText("URL slug")).toBeDefined();
  });

  it("offers no creation to an account that only inherited its organizations", async () => {
    mayCreateOrganizations(false);
    seedStore();

    render(<AccountMenuOrgList />);

    // The organizations stay switchable; only creating one is withheld,
    // which the backend would refuse.
    expect(await screen.findByText(COMPANY_ORG.name)).toBeDefined();
    await waitFor(() =>
      expect(screen.queryByTestId("create-organization-button")).toBeNull(),
    );
  });

  it("leaves the personal organization its answer names to the workspace provider", async () => {
    server.use(
      getGetV2GetPersonalOrganizationContextMockHandler(
        getGetV2GetPersonalOrganizationContextResponseMock({
          id: PERSONAL_ORG.id,
          can_create_organization: true,
        }),
      ),
    );
    seedStore();

    render(<AccountMenuOrgList />);

    // Answered: the create button needs it.
    expect(
      await screen.findByTestId("create-organization-button"),
    ).toBeDefined();
    expect(useOrgTeamStore.getState().personalOrgID).toBeNull();
  });

  it.each([500, 401])(
    "offers no creation when the backend can't say (HTTP %i)",
    async (status) => {
      let answered = false;
      server.use(
        http.get("/api/proxy/api/orgs/default", () => {
          answered = true;
          return HttpResponse.json({ detail: "unavailable" }, { status });
        }),
      );
      seedStore({ orgs: [], teams: [] });

      render(<AccountMenuOrgList />);

      expect(await screen.findByText("No organizations yet")).toBeDefined();
      await waitFor(() => expect(answered).toBe(true));
      expect(screen.queryByTestId("create-organization-button")).toBeNull();
    },
  );
});
