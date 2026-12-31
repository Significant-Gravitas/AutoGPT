import type { OrgAccessStatus } from "@/app/api/__generated__/models/orgAccessStatus";
import type { OrgAccessTakenBack } from "@/app/api/__generated__/models/orgAccessTakenBack";
import { OrgAccessTakenBackKeptBecauseItem as KeptBecause } from "@/app/api/__generated__/models/orgAccessTakenBackKeptBecauseItem";
import { OrgAccessTakenBackOutcome } from "@/app/api/__generated__/models/orgAccessTakenBackOutcome";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { joinNames } from "../CustomerSetups/names";

const SOMETHING_ELSE = "something else needs them";

/** What to say, and the account to link to when only its own page shows how it
 * stands now. */
export interface TakenBack {
  text: string;
  accountID?: string;
}

/** Whether organizations are off for the owner of *org* too, now that they are
 * off for *org*, and why not if they aren't. */
export function describeOwner(
  answer: OrgAccessTakenBack,
  org: OrgPlanSummary,
): TakenBack {
  const { outcome, kept_because: reasons, status } = answer;
  const isKept = outcome === OrgAccessTakenBackOutcome.kept;
  const wasOff = outcome === OrgAccessTakenBackOutcome.was_off;
  const onAgain = describeOnAgain(
    org,
    status,
    isKept ? "on" : wasOff ? "off" : "turned off",
  );
  if (onAgain) return onAgain;
  if (isKept) {
    const why = reasons.map((reason) => describeReason(reason, status, org));
    return {
      text: `${describeOff(org)} ${status.email} keeps organizations: ${joinReasons(why)}.`,
    };
  }
  if (outcome === OrgAccessTakenBackOutcome.was_off && !status.has_access) {
    return {
      text: `${describeOff(org)} They were off for ${status.email} already.`,
    };
  }
  return describeOwnerOff(status, org);
}

function joinReasons(reasons: string[]) {
  if (reasons.length === 0) return SOMETHING_ELSE;
  if (reasons.length < 3) return reasons.join(", and ");
  return `${reasons.slice(0, -1).join(", ")} and ${reasons.at(-1)}`;
}

/** For an owner whose own access is off. One of theirs that is on by its own
 * switch counts as another way, as they are a member of it. */
export function describeOwnerOff(
  status: OrgAccessStatus,
  org: OrgPlanSummary,
): TakenBack {
  const onAgain = describeOnAgain(org, status);
  if (onAgain) return onAgain;
  const through = status.inherited_from.map(({ org_name }) => org_name);
  return {
    text:
      through.length > 0
        ? `${describeOff(org)} ${status.email} still has them through ${joinNames(through)}.`
        : `Organizations are off for ${org.name} and for ${status.email}.`,
  };
}

/** The status is read after the server has decided, so somebody can have come
 * between. *owner* is how the decision left the owner's own access. */
function describeOnAgain(
  org: OrgPlanSummary,
  status: OrgAccessStatus,
  owner: "on" | "off" | "turned off" = "turned off",
): TakenBack | null {
  const isOrgOn = status.inherited_from.some(
    ({ org_id }) => org_id === org.org_id,
  );
  const isOwnerOn = owner !== "on" && status.grant !== null;
  if (!isOrgOn && !isOwnerOn) return null;
  // Nothing was turned off for an owner who had none of their own.
  if (!isOrgOn && owner === "off") {
    return {
      text: `${describeOff(org)} They were off for ${status.email} already, but somebody turned them on meanwhile.`,
      accountID: status.user_id,
    };
  }
  const isTheirsToo = isOwnerOn && owner === "turned off";
  const forWhom = [isOrgOn && org.name, isTheirsToo && status.email]
    .filter(Boolean)
    .join(" and for ");
  const again = `Organizations were turned off for ${forWhom}, but somebody turned them on again meanwhile.`;
  // The record shows the organization, and that page the account.
  return isOrgOn
    ? { text: `${again} Its record shows how it is now.` }
    : { text: `${describeOff(org)} ${again}`, accountID: status.user_id };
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
      return SOMETHING_ELSE;
  }
}
