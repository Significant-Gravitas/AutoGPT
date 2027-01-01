import { http, HttpResponse, type RequestHandler } from "msw";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { expect, vi } from "vitest";

import {
  getGetV2GetOrganizationDetailsMockHandler,
  getGetV2GetOrganizationPlanMockHandler,
  getGetV2GetOrganizationPlanStatusMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspacesMockHandler,
  getGetV2SpendByTeamAndPersonMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  ACME,
  PERSONAL,
  planStatus,
} from "@/tests/integrations/org-plan-status";
import {
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import SettingsBillingPage from "../page";

export const TODAY = new Date("2026-12-23T18:00:00Z");
// The plan counts until the day after its last one begins, in UTC.
export const LAST_DAY_JUN_30 = new Date("2027-07-01T00:00:00Z");
export const LAST_DAY_DEC_31 = new Date("2027-01-01T00:00:00Z");
export const LAST_DAY_DEC_20 = new Date("2026-12-21T00:00:00Z");

export function person(
  name: string,
  role: Partial<OrgMemberResponse> = {},
): OrgMemberResponse {
  const id = name.split(" ")[0].toLowerCase();
  return {
    id: `member-${id}`,
    user_id: `user-${id}`,
    email: `${id}@acme.com`,
    name,
    is_owner: false,
    is_admin: false,
    is_billing_manager: false,
    is_you: false,
    joined_at: new Date("2026-03-03T00:00:00Z"),
    ...role,
  };
}

export const NICHOLAS = person("Nicholas Reed", {
  is_owner: true,
  is_admin: true,
});
export const PRIYA = person("Priya Shah", { is_billing_manager: true });
export const JONAS = person("Jonas Weber", {
  is_admin: true,
  is_billing_manager: true,
});
export const NADIA = person("Nadia Rahman", { is_admin: true });
export const SAM = person("Sam Okafor");
export const PEOPLE = [NICHOLAS, PRIYA, JONAS, NADIA, SAM];

export function planOf(
  overrides: Partial<OrgPlanResponse> = {},
): OrgPlanResponse {
  return {
    org_id: ACME.id,
    state: "active",
    tier: "BUSINESS",
    ends_at: LAST_DAY_JUN_30,
    full_access_until: LAST_DAY_JUN_30,
    seats: 15,
    seats_in_use: 14,
    owner_name: "Nicholas Reed",
    can_renew: true,
    ...overrides,
  };
}

// What the server leaves out for someone who can't renew the plan.
export function planForMember(
  overrides: Partial<OrgPlanResponse> = {},
): OrgPlanResponse {
  return planOf({
    ends_at: null,
    full_access_until: null,
    seats: null,
    seats_in_use: null,
    can_renew: false,
    ...overrides,
  });
}

const NO_SPEND: OrgSpend = {
  view: "org",
  total_spent: 0,
  transaction_count: 0,
  teams: [],
};

export function teamOf(
  id: string,
  name: string,
  overrides: Partial<TeamResponse> = {},
): TeamResponse {
  return {
    id,
    name,
    slug: name.toLowerCase(),
    description: null,
    is_default: false,
    join_policy: "OPEN",
    org_id: ACME.id,
    member_count: 4,
    is_member: true,
    is_team_admin: false,
    created_at: new Date("2026-03-03T00:00:00Z"),
    ...overrides,
  };
}

// The members as the server lists them to one of them.
export function asReadBy(viewer: OrgMemberResponse, people = PEOPLE) {
  return people.map((member) => ({
    ...member,
    is_you: member.user_id === viewer.user_id,
  }));
}

function viewOf(viewer: OrgMemberResponse) {
  if (viewer.is_owner || viewer.is_admin) return "org";
  return viewer.is_billing_manager ? "billing" : "own";
}

interface OpenArgs {
  viewer: OrgMemberResponse;
  plan: OrgPlanResponse;
  people?: OrgMemberResponse[];
  spend?: OrgSpend;
  teams?: TeamResponse[];
  // What the plan's end is said to be, beside the plan itself.
  status?: Partial<OrgPlanStatus>;
  search?: string;
  beforeRender?: () => void;
  madeAt?: Date;
  // Answers of the test's own, in place before the page first asks.
  handlers?: RequestHandler[];
  // Billing unless given.
  page?: ReactNode;
}

export const addressChanged = vi.fn<(event: UrlUpdateEvent) => void>();

const { initialize } = useAuthStore.getState();

export function openOrgBilling({
  viewer,
  plan,
  people = PEOPLE,
  spend = NO_SPEND,
  teams = [],
  status = { state: "none", ends_at: null, full_access_until: null },
  search = "",
  beforeRender,
  madeAt = new Date("2026-03-03T00:00:00Z"),
  handlers = [],
  page = <SettingsBillingPage />,
}: OpenArgs) {
  useAuthStore.setState({
    user: { id: viewer.user_id, email: viewer.email } as User,
    isUserLoading: false,
    initialize: async () => {},
  });
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
  server.use(
    getGetV2GetOrganizationPlanMockHandler(plan),
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    getGetV2GetOrganizationPlanStatusMockHandler(planStatus(status)),
    getGetV2ListOrganizationMembersMockHandler(asReadBy(viewer, people)),
    getGetV2SpendByTeamAndPersonMockHandler(spend),
    getGetV2ListWorkspacesMockHandler(teams),
    getGetV2GetOrganizationDetailsMockHandler({
      id: ACME.id,
      name: ACME.name,
      slug: ACME.slug,
      avatar_url: null,
      description: null,
      is_personal: false,
      member_count: people.length,
      created_at: madeAt,
    }),
    http.get("*/api/credits", () =>
      viewer.is_owner || viewer.is_billing_manager
        ? HttpResponse.json({ credits: 217_440 })
        : HttpResponse.json({ detail: "Not allowed" }, { status: 403 }),
    ),
    http.get("*/api/credits/transactions", () =>
      HttpResponse.json({
        transactions: [],
        next_cursor: null,
        view: viewOf(viewer),
      }),
    ),
    http.get("*/api/chat/usage", () =>
      HttpResponse.json({
        tier: plan.tier,
        daily: { percent_used: 34, resets_at: "2026-12-24T03:16:00Z" },
        weekly: { percent_used: 21, resets_at: "2026-12-27T18:00:00Z" },
      }),
    ),
  );
  beforeRender?.();
  server.use(...handlers);
  return render(
    <NuqsTestingAdapter
      searchParams={search}
      onUrlUpdate={addressChanged}
      hasMemory
    >
      {page}
    </NuqsTestingAdapter>,
  );
}

// A card of charges once its rows are here.
export async function findCharges(name: string) {
  const card = await screen.findByRole("region", { name });
  await waitFor(() => expect(card.getAttribute("aria-busy")).toBeNull());
  return within(card);
}

// The address follows a click a moment later.
export async function expectAddress(query: string) {
  await waitFor(() =>
    expect(addressChanged.mock.lastCall?.[0].queryString).toBe(query),
  );
}

export function closeOrgBilling() {
  // First, or resetting the stores shows the open page a personal plan.
  cleanup();
  addressChanged.mockClear();
  vi.restoreAllMocks();
  vi.useRealTimers();
  useAuthStore.setState({ user: null, isUserLoading: false, initialize });
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
}
