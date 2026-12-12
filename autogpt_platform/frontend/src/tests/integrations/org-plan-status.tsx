import { getGetV2GetOrganizationPlanStatusMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { vi } from "vitest";

// A company's team organization, Acme, owned by Dana. Its plan's last day is
// Jan 15, 2027 (it counts until 00:00 UTC on the 16th); tests run on Jan 5.
export const ACME = {
  id: "org-acme",
  name: "Acme",
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 4,
};
const PLAN_ENDS_AT = new Date("2027-01-16T00:00:00Z");
const TODAY = new Date("2027-01-05T12:00:00Z");

export function planStatus(overrides: Partial<OrgPlanStatus>): OrgPlanStatus {
  return {
    state: "ending",
    ends_at: PLAN_ENDS_AT,
    full_access_until: PLAN_ENDS_AT,
    org_id: ACME.id,
    org_name: ACME.name,
    owner_name: "Dana",
    can_renew: false,
    ...overrides,
  };
}

// Payments on, Acme open, and its plan where *status* says. Only Date is
// faked, so timers, React Query and MSW run as usual.
export function workInAcme(status: OrgPlanStatus) {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(TODAY);
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    orgs: [ACME],
    isLoaded: true,
  });
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    getGetV2GetOrganizationPlanStatusMockHandler(status),
  );
}

export const READ_ONLY_REASON =
  "Acme's plan ended on Jan 15. Workflows and chats are read-only until it's renewed.";

// Shows the plan state the app has read, so a test can wait until the status
// has arrived before saying something is not shown or stays on.
export function PlanStateProbe() {
  const { status } = useOrgPlanStatus();
  return <output data-testid="plan-state">{status?.state ?? "unknown"}</output>;
}
