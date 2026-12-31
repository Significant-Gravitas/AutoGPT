export const TEAMS_TAB = "teams";
// Spend keeps the internal `billing` id, so that ?tab=billing links stay valid.
export const SPEND_TAB = "billing";
const TABS = ["members", TEAMS_TAB, SPEND_TAB] as const;

export const TEAMS_TAB_URL = `/settings/organization?tab=${TEAMS_TAB}`;
export const SPEND_TAB_URL = `/settings/organization?tab=${SPEND_TAB}`;

type OrgSettingsTab = (typeof TABS)[number];

// Old links to General and Invitations open Members, where both are now, and
// so does one to a tab that isn't there: an installation with Billing has no
// Spend here.
export function resolveTab(
  requested: string | null,
  hasSpendTab: boolean,
): OrgSettingsTab {
  if (requested === SPEND_TAB && !hasSpendTab) return "members";
  return TABS.find((tab) => tab === requested) ?? "members";
}
