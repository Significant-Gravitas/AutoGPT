// Spend keeps the internal `billing` id, so that ?tab=billing links stay valid.
const TABS = ["members", "teams", "billing"] as const;

type OrgSettingsTab = (typeof TABS)[number];

// Old links to General and Invitations open Members, where both are now, and
// so does one to a tab that isn't there: an installation with Billing has no
// Spend here.
export function resolveTab(
  requested: string | null,
  hasSpendTab: boolean,
): OrgSettingsTab {
  if (requested === "billing" && !hasSpendTab) return "members";
  return TABS.find((tab) => tab === requested) ?? "members";
}
