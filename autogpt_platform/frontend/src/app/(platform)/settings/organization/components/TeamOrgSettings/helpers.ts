const TABS = ["members", "teams"] as const;

type OrgSettingsTab = (typeof TABS)[number];

// Spend was a tab here, and old links to it still name it so.
export const SPEND_TAB = "billing";

// Old links to General and Invitations open Members, where both are now, and
// so does one to a tab that isn't there.
export function resolveTab(requested: string | null): OrgSettingsTab {
  return TABS.find((tab) => tab === requested) ?? "members";
}
