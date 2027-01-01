"use client";

import { useIsBillingEnabled } from "@/hooks/useIsBillingEnabled";
import { BillingLink } from "@/services/usageExperience/BillingLink";
import { useBillingOrg } from "@/services/usageExperience/useBillingOrg";
import { toast as sonnerToast } from "sonner";
import { TEAM_ORG_PLAN_REQUIRED } from "./paywall-detail";

export const PAYWALL_TOAST_KEY = "copilot-send-paywall";

interface DescriptionProps {
  recovery: string;
  /** The backend's reason for the refusal, when it gave one. */
  detail?: string;
  /** The chat's own organization; the open one when it isn't given. */
  organizationId?: string | null;
}

// Rendered inside the Toaster, so it can read whether this install bills at
// all and where the person works. Without billing (most self-hosted
// installs) there is no plan to pick and /settings/billing is a 404, so it
// points at whoever runs the server. In a team organization the
// organization's plan decides, so it says what the backend said instead of
// offering a personal plan.
export function PaywallToastDescription({
  recovery,
  detail,
  organizationId,
}: DescriptionProps) {
  const isBillingEnabled = useIsBillingEnabled();
  const { isTeamOrg } = useBillingOrg(organizationId);
  if (isTeamOrg) {
    return `${detail ?? TEAM_ORG_PLAN_REQUIRED} ${asSentence(recovery)}`;
  }
  return isBillingEnabled
    ? `Choose one to keep chatting — ${recovery}.`
    : `Ask whoever runs this server to set one up — ${recovery}.`;
}

interface PlanRequiredProps {
  /** The backend's reason for the refusal, when it gave one. */
  detail?: string;
  /** The organization that refused; null for the person's own place, and the
   *  open one when it isn't given. */
  organizationId?: string | null;
}

export function PlanRequiredDescription({
  detail,
  organizationId,
}: PlanRequiredProps) {
  const isBillingEnabled = useIsBillingEnabled();
  const { org, isTeamOrg, isOpen } = useBillingOrg(organizationId);
  if (org && isTeamOrg) {
    const reason = detail ?? TEAM_ORG_PLAN_REQUIRED;
    // "This organization" would be read as the one that is open.
    return isOpen
      ? reason
      : reason.replace(/^This organization/, () => org.name);
  }
  if (!isBillingEnabled) return "Ask whoever runs this server to set one up.";
  // Until the organizations are loaded, one that is named isn't known to be theirs.
  const isTheirOwn = organizationId === null || org?.isPersonal;
  return isTheirOwn && !isOpen
    ? "Choose one for your personal account to continue."
    : "Choose one to continue.";
}

export function MaxRequiredDescription() {
  const isBillingEnabled = useIsBillingEnabled();
  return isBillingEnabled
    ? "Use your ChatGPT subscription on Max or higher."
    : "Ask whoever runs this server to set one up.";
}

interface ActionProps {
  label?: string;
  href?: string;
  /** The chat's own organization; the open one when it isn't given. */
  organizationId?: string | null;
}

export function PaywallToastAction({
  label = "See plans",
  href,
  organizationId,
}: ActionProps) {
  const isBillingEnabled = useIsBillingEnabled();
  const { isTeamOrg } = useBillingOrg(organizationId);
  if (!isBillingEnabled || isTeamOrg) return null;
  return (
    <BillingLink
      organizationId={organizationId}
      href={href}
      size="small"
      variant="secondary"
      onClick={() => sonnerToast.dismiss(PAYWALL_TOAST_KEY)}
    >
      {label}
    </BillingLink>
  );
}

function asSentence(clause: string) {
  return `${clause.charAt(0).toUpperCase()}${clause.slice(1)}.`;
}
