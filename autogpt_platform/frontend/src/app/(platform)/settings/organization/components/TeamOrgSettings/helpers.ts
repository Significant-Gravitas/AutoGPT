// The "General" tab keeps the internal `profile` id so existing ?tab=profile
// deep links stay valid; only the visible label changed. Spend keeps `billing`
// for the same reason.
export type OrgSettingsTab =
  | "profile"
  | "members"
  | "invitations"
  | "teams"
  | "billing";

interface TabAccess {
  isAdmin: boolean;
}

// Every member has a Spend tab: the server shows each their own share.
export function getAllowedTabs({ isAdmin }: TabAccess): OrgSettingsTab[] {
  const tabs: OrgSettingsTab[] = ["profile", "members"];
  if (isAdmin) tabs.push("invitations");
  tabs.push("teams", "billing");
  return tabs;
}

// A ?tab= deep link (or a tab picked before a role change) that the viewer may
// not open falls back to General rather than an empty panel.
export function resolveTab(
  requested: string | null,
  allowed: OrgSettingsTab[],
): OrgSettingsTab {
  return allowed.find((tab) => tab === requested) ?? "profile";
}
