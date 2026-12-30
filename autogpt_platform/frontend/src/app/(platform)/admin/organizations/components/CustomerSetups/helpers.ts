import {
  getGetAdminListOrganizationAccessQueryKey,
  getGetAdminListWaitingCustomerSetupsQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { QueryClient } from "@tanstack/react-query";
import { getPlanName, pluralize } from "../../../users/helpers";
import { formatLastDay } from "../../dates";
import { formatDollars, refreshTeamOrgs } from "../TeamPlans/helpers";
import { describeState } from "./states";

export const ORGANIZATION_NAME_MAX_LENGTH = 100;

export function describePlan(tier: string | null, seats: number) {
  return `${describeTier(tier)}, ${pluralize(seats, "seat")}`;
}

// A newer server saved a tier that this one doesn't know.
function describeTier(tier: string | null) {
  return tier ? getPlanName(tier) : "Tier not known yet";
}

export function describeEnd(endsAt: Date | string | null) {
  return endsAt ? formatLastDay(endsAt) : "No last day";
}

export function describeCredits(
  credits: number | null,
  invoice: string | null,
) {
  return credits ? `${formatDollars(credits)} for ${invoice}` : "None";
}

/** The setup's terms on one line, for the box that heads a dialog. */
export function describeTerms(setup: PendingCustomerSetup) {
  return [
    describeTier(setup.tier),
    pluralize(setup.seats, "seat"),
    setup.ends_at ? `through ${formatLastDay(setup.ends_at)}` : "no last day",
    setup.credits
      ? describeCredits(setup.credits, setup.credit_reference)
      : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

/** What a save sends to leave the setup as it is; null when this page doesn't
 * know the tier, which has to go with it. */
export function toUnchangedTerms(
  setup: PendingCustomerSetup,
): ChangedCustomerSetup | null {
  if (!setup.tier) return null;
  return {
    tier: setup.tier,
    seats: setup.seats,
    ends_at: setup.ends_at,
    note: setup.note,
    credits: setup.credits,
    credit_reference: setup.credit_reference,
    // Only one of the two: the name beside an id is that organization's.
    organization_name: setup.organization_id ? null : setup.organization_name,
    organization_id: setup.organization_id,
    confirmed_account_id: null,
    about: setup.about,
  };
}

/** For the notice after a waiting setup was saved again. */
export function describeSaved(setup: PendingCustomerSetup) {
  const name = setup.organization_name;
  return {
    title: `Saved the setup for ${setup.email}${name ? ` (${name})` : ""}`,
    description: describeState(setup).sentence,
  };
}

export function refreshSetups(queryClient: QueryClient) {
  void queryClient.invalidateQueries({
    queryKey: getGetAdminListWaitingCustomerSetupsQueryKey().slice(0, 1),
  });
  void queryClient.invalidateQueries({
    queryKey: getGetAdminListOrganizationAccessQueryKey().slice(0, 1),
  });
  refreshTeamOrgs(queryClient);
}
