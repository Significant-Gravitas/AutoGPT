import type { OrgAccessStatus } from "@/app/api/__generated__/models/orgAccessStatus";
import type { OrgAccessTakenBack } from "@/app/api/__generated__/models/orgAccessTakenBack";
import { OrgAccessTakenBackKeptBecauseItem as KeptBecause } from "@/app/api/__generated__/models/orgAccessTakenBackKeptBecauseItem";
import { OrgAccessTakenBackOutcome } from "@/app/api/__generated__/models/orgAccessTakenBackOutcome";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { joinNames } from "../CustomerSetups/names";

/** Whether organizations are off for the owner of *org* too, now that they are
 * off for *org*, and why not if they aren't. */
export function describeOwner(answer: OrgAccessTakenBack, org: OrgPlanSummary) {
  const { outcome, kept_because: reasons, status } = answer;
  if (outcome === OrgAccessTakenBackOutcome.kept) {
    const why = reasons.map((reason) => describeReason(reason, status, org));
    return `${describeOff(org)} ${status.email} keeps organizations: ${why.join(", and ")}.`;
  }
  if (outcome === OrgAccessTakenBackOutcome.was_off && !status.has_access) {
    return `${describeOff(org)} They were off for ${status.email} already.`;
  }
  return describeOwnerOff(status, org);
}

/** For an owner whose own access is off. */
export function describeOwnerOff(status: OrgAccessStatus, org: OrgPlanSummary) {
  const through = status.inherited_from.map(({ org_name }) => org_name);
  return through.length > 0
    ? `${describeOff(org)} ${status.email} still has them through ${joinNames(through)}.`
    : `Organizations are off for ${org.name} and for ${status.email}.`;
}

export function describeOff({ name }: OrgPlanSummary) {
  return `Organizations are off for ${name}.`;
}

function describeReason(
  reason: KeptBecause,
  status: OrgAccessStatus,
  org: OrgPlanSummary,
) {
  switch (reason) {
    case KeptBecause.other_organization: {
      const names = status.owned_organizations
        .filter(({ org_id }) => org_id !== org.org_id)
        .map(({ org_name }) => org_name);
      return `they own ${names.join(", ") || "another organization"} too`;
    }
    case KeptBecause.setup_waiting:
      return "another setup is waiting for them";
    case KeptBecause.turned_on_by_admin:
      return org.from_setup
        ? "staff turned them on, not this setup"
        : "staff turned them on";
    default:
      return "something else needs them";
  }
}
