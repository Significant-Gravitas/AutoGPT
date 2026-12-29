// Spend keeps the internal `billing` id, so that ?tab=billing links stay valid.
const TABS = ["members", "teams", "billing"] as const;

type OrgSettingsTab = (typeof TABS)[number];

// Old links to General and Invitations open Members, where both are now, and
// so does one to a tab that doesn't exist.
export function resolveTab(requested: string | null): OrgSettingsTab {
  return TABS.find((tab) => tab === requested) ?? "members";
}
