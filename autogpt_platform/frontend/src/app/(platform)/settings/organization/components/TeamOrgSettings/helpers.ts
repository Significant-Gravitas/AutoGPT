export const TEAMS_TAB = "teams";
const TABS = ["members", TEAMS_TAB] as const;

export const TEAMS_TAB_URL = `/settings/organization?tab=${TEAMS_TAB}`;

// Spend was a tab here, and old links to it still name it so.
export const SPEND_TAB = "billing";

type OrgSettingsTab = (typeof TABS)[number];

// Old links to General and Invitations open Members, where both are now, and
// so does one to a tab that isn't there.
export function resolveTab(requested: string | null): OrgSettingsTab {
  return TABS.find((tab) => tab === requested) ?? "members";
}
