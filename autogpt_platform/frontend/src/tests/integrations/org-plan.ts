import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";

// Counts until the day after its last one, June 30, begins in UTC.
const ENDS_AT = new Date("2027-07-01T00:00:00Z");

/** Acme's plan as the server gives it to somebody who can renew it: running,
 *  unless `overrides` say otherwise. */
export function planOf(
  overrides: Partial<OrgPlanResponse> = {},
): OrgPlanResponse {
  return {
    org_id: "org-acme",
    state: "active",
    tier: "BUSINESS",
    ends_at: ENDS_AT,
    full_access_until: ENDS_AT,
    seats: 15,
    seats_in_use: 14,
    owner_name: "Nicholas Reed",
    can_renew: true,
    ...overrides,
  };
}
