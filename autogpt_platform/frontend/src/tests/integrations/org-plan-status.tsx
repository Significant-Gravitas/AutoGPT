import {
  getGetV2GetOrganizationPlanMockHandler,
  getGetV2GetOrganizationPlanStatusMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";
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
export const TODAY = new Date("2027-01-05T12:00:00Z");
// The same person's own personal organization.
export const PERSONAL = {
  ...ACME,
  id: "org-personal",
  name: "Personal",
  slug: "personal",
  isPersonal: true,
  memberCount: 1,
};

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

// The plan itself, as the server says it beside *status*.
export function planOf(status: OrgPlanStatus): OrgPlanResponse {
  const hasEnded = status.state === "ended" || status.state === "grace";
  return {
    org_id: status.org_id,
    state: hasEnded ? (status.state as "ended" | "grace") : "active",
    tier: "BUSINESS",
    ends_at: hasEnded || status.can_renew ? status.ends_at : null,
    full_access_until:
      hasEnded || status.can_renew ? status.full_access_until : null,
    seats: null,
    seats_in_use: null,
    owner_name: status.owner_name,
    can_renew: status.can_renew,
  };
}

interface WorkInAcmeOptions {
  // The organization open in the app: Acme unless a test says.
  active?: typeof ACME;
  // Fake every timer too, still moving with real time, so a test can jump
  // past the plan's next boundary with `vi.advanceTimersByTimeAsync`.
  // Otherwise only Date is faked, and timers run as usual.
  fakeTimers?: boolean;
}

// Payments on, Acme's plan where *status* says (or answered by a function),
// and the clock on Jan 5.
export function workInAcme(
  status: OrgPlanStatus | (() => OrgPlanStatus),
  { active = ACME, fakeTimers = false }: WorkInAcmeOptions = {},
) {
  vi.useFakeTimers(
    fakeTimers ? { shouldAdvanceTime: true } : { toFake: ["Date"] },
  );
  vi.setSystemTime(TODAY);
  useOrgTeamStore.setState({
    activeOrgID: active.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    getGetV2GetOrganizationPlanStatusMockHandler(status),
    getGetV2ListOrganizationMembersMockHandler([]),
    getGetV2GetOrganizationPlanMockHandler(() =>
      planOf(typeof status === "function" ? status() : status),
    ),
  );
}

export const READ_ONLY_REASON =
  "Acme's plan ended on Jan 15. Workflows and chats are read-only until it's renewed.";

// Shows the plan state the app has read, so a test can wait until it is known
// before saying something is not shown, stays on, or was never asked:
// "unknown" until the install's payment setting is in and no status is on its
// way, then the state, or "none" when there is no status to show. Reads the
// organization open in the app, or `organizationId` when given.
export function PlanStateProbe({
  organizationId,
}: {
  organizationId?: string | null;
}) {
  const { status, isLoading } = useOrgPlanStatus(organizationId);
  const { isResolved } = usePlatformPayment();
  const state =
    isResolved && !isLoading ? (status?.state ?? "none") : "unknown";
  return <output data-testid="plan-state">{state}</output>;
}

// The plan itself, as `useOrgPlan` has it: what switches a control off goes by
// this, so a test that says one stays on waits for it first.
export function OrgPlanProbe() {
  const { plan } = useOrgPlan(ACME.id);
  return <output data-testid="org-plan">{plan?.state ?? "unknown"}</output>;
}
